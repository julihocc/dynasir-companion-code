"""Constrained rate parameterization, edge-case guards, and R0/Reff audit (#9).

Prototypes Stage 1/2 fixes strictly in src/ while leaving vendor/dynasir untouched
until the v1.1.0 backport (#17):
1. Hierarchical stick-breaking transform for removal rates:
   rho = beta + gamma in (eps, 1 - eps), omega = gamma / rho in (eps, 1 - eps),
   with bounded logit and strictly < 1 float64-clipped inverse logit.
2. Unbounded positive log(alpha) vs logit(alpha) ablation.
3. Dust-free cumulative compartment reconstruction (R_+ >= 0 before I_raw,
   relative zero-tolerance guard I = 0 when I_raw <= 1e-9 * max(|C|, 1),
   R_+ = max(C - D, 0) strictly on I == 0 rows) eliminating USA's float64
   cancellation artifacts without injecting artificial early-onset omega spikes.
   Because switching R_+ to C - D on I == 0 rows forces
   (dR + dD) / I(t) = 1 + dC(t) / I(t) >= 1 on every row t with I(t) > 0 and
   I(t + 1) == 0 (a reconstruction artefact, not a data property), removal
   rates on those cohort-exit rows are treated as unobserved.
4. Causal rate missingness (NaN when I <= 0 or S <= 0, and removal rates NaN on
   cohort-exit rows; omega observed only when beta_raw > 1e-9), forward-fill
   limited to the recovery lag L, rejection of near-constant VAR input columns,
   rejection of degenerate forecast origins with I(t_stop) == 0, and forward
   simulation non-negativity/conservation guards.
5. Active-pool (S + I) vs total-population (N) mixing denominator and R0 / Reff
   invariance diagnostics.

Outputs:
- paper/companion_figures/sensitivity/rate_edge_cases_audit.csv
- paper/companion_figures/sensitivity/rate_constraints_ablation.csv
- paper/generated/rate_constraints_metrics.tex
- paper/companion_figures/sensitivity/rate_constraints_diagnostics.png (300 DPI)
"""

from __future__ import annotations

import itertools
import logging
import math
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from benchmark_static_vs_dynamic import _backward_increments, _compute_metrics  # noqa: E402
from frozen_owid_loader import PANEL_CODES, SUBMITTED_END_DATE, load_frozen_owid  # noqa: E402

try:
    from dynasir import DataContainer, Model
    from dynasir.core.constants import FORECASTING_LEVELS
    from dynasir.data.features import _calculate_rates
    from dynasir.data.frequency_handlers import make_forecast_index
    from dynasir.data.preprocessing import preprocess_data
    from dynasir.models.forecasting.var import VARForecaster
except ImportError as exc:  # pragma: no cover
    print("ERROR: dynasir package not installed.")
    raise SystemExit(1) from exc

REPO_ROOT = Path(__file__).resolve().parents[2]
SENS_DIR = REPO_ROOT / "paper" / "companion_figures" / "sensitivity"
AUDIT_CSV_PATH = SENS_DIR / "rate_edge_cases_audit.csv"
ABLATION_CSV_PATH = SENS_DIR / "rate_constraints_ablation.csv"
FIG_PATH = SENS_DIR / "rate_constraints_diagnostics.png"
LATEX_PATH = REPO_ROOT / "paper" / "generated" / "rate_constraints_metrics.tex"

EPS = 1e-10
CLIP_Z_ABS = 0.999 * abs(math.log(EPS / (1.0 - EPS)))
I_ZERO_REL_TOL = 1e-9
BETA_OBS_TOL = 1e-9
SPLIT_RATIO = 0.8
EVAL_STEPS = 12
VAR_MAX_LAG = 3
# Stock-parity tolerance relative to forecast magnitude: C ~ 7.7e8 on OWID_WRL makes
# one float64 ULP ~1.2e-7, so an absolute 1e-7 bound would demand bit-for-bit equality.
PARITY_REL_TOL = 1e-10
# Minimum standard deviation of each latent VAR input column over the fit window.
# Near-constant columns make the residual covariance near-singular (see the
# DynaSIR 1.0.0 near-constant-column issue), so such fits are rejected.
MIN_LATENT_COL_STD = 1e-6

ABLATION_SLICES: list[tuple[str, str, str, str | None, str]] = [
    ("WRL_sub", "OWID_WRL", "raw_daily_full", SUBMITTED_END_DATE, r"\texttt{OWID\_WRL} (sub.\ daily)"),
    ("WRL_ver", "OWID_WRL", "daily_verified", None, r"\texttt{OWID\_WRL} (ver.\ daily)"),
    ("WRL_wk", "OWID_WRL", "weekly_2020_2026", SUBMITTED_END_DATE, r"\texttt{OWID\_WRL} (weekly)"),
    ("GBR_ver", "GBR", "daily_verified", None, r"\texttt{GBR} (ver.\ daily)"),
    ("USA_ver", "USA", "daily_verified", None, r"\texttt{USA} (ver.\ daily)"),
    ("BRA_wk", "BRA", "weekly_2020_2026", SUBMITTED_END_DATE, r"\texttt{BRA} (weekly)"),
]

VARIANTS: list[tuple[str, str]] = [
    ("stock_indep_logit", r"Stock indep.\ $\operatorname{logit}$"),
    ("guarded_indep_logit", r"Guarded indep.\ $\operatorname{logit}$"),
    ("stickbreaking_logit_alpha", r"Stick-break ($\operatorname{logit}\alpha$)"),
    ("stickbreaking_log_alpha", r"Stick-break ($\log\alpha$)"),
    ("stickbreaking_log_alpha_Nmix", r"Stick-break ($\log\alpha$, $N$-mix)"),
]

CADENCE_LABELS = {
    "raw_daily_full": r"Daily (sub.)",
    "daily_verified": r"Daily (ver.)",
    "weekly_2020_2026": r"Weekly",
}


def bounded_logit(x: np.ndarray | pd.Series | float, eps: float = EPS) -> np.ndarray | float:
    """Compute log(x_c / (1 - x_c)) with NaN preservation and [eps, 1 - eps] bounds."""
    is_scalar = np.isscalar(x)
    arr = np.asarray(x, dtype=float)
    clipped = np.where(np.isfinite(arr), np.clip(arr, eps, 1.0 - eps), np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.log(clipped / (1.0 - clipped))
    return float(out) if is_scalar else out


def bounded_inv_logit(z: np.ndarray | pd.Series | float, eps: float = EPS) -> np.ndarray | float:
    """Compute sigmoid(z) strictly clipped to [eps, 1 - eps] in float64."""
    is_scalar = np.isscalar(z)
    arr = np.asarray(z, dtype=float)
    z_safe = np.clip(arr, -500.0, 500.0)
    val = 1.0 / (1.0 + np.exp(-z_safe))
    out = np.where(np.isfinite(arr), np.clip(val, eps, 1.0 - eps), np.nan)
    return float(out) if is_scalar else out


def stick_breaking_forward(
    beta: np.ndarray | pd.Series | float,
    gamma: np.ndarray | pd.Series | float,
    eps: float = EPS,
) -> tuple[np.ndarray | float, np.ndarray | float]:
    """Map admissible (beta, gamma) to unconstrained (z_rho, z_omega)."""
    scalar = np.isscalar(beta) and np.isscalar(gamma)
    b = np.asarray(beta, dtype=float)
    g = np.asarray(gamma, dtype=float)
    rho = b + g
    valid = np.isfinite(rho) & (rho > 0.0) & np.isfinite(b) & np.isfinite(g)
    with np.errstate(divide="ignore", invalid="ignore"):
        omega = np.where(valid, g / rho, np.nan)
    z_rho = bounded_logit(np.where(valid, rho, np.nan), eps=eps)
    z_omega = bounded_logit(omega, eps=eps)
    if scalar:
        return float(z_rho), float(z_omega)
    return z_rho, z_omega


def stick_breaking_inverse(
    z_rho: np.ndarray | pd.Series | float,
    z_omega: np.ndarray | pd.Series | float,
    eps: float = EPS,
) -> tuple[np.ndarray | float, np.ndarray | float]:
    """Map unconstrained (z_rho, z_omega) back to beta > 0, gamma > 0 with beta + gamma < 1.

    beta + gamma = rho * (1 - omega) + rho * omega equals rho <= 1 - eps up to one
    float64 ulp of rounding (at most 0.9999999999000001), and is always < 1.
    """
    scalar = np.isscalar(z_rho) and np.isscalar(z_omega)
    rho = bounded_inv_logit(z_rho, eps=eps)
    omega = bounded_inv_logit(z_omega, eps=eps)
    beta = rho * (1.0 - omega)
    gamma = rho * omega
    if scalar:
        return float(beta), float(gamma)
    return np.asarray(beta, dtype=float), np.asarray(gamma, dtype=float)


def simulate_sird_guarded(
    s0: float,
    i0: float,
    r0: float,
    d0: float,
    n0: float,
    alpha_seq: np.ndarray,
    beta_seq: np.ndarray,
    gamma_seq: np.ndarray,
    mixing_mode: str = "active_pool",
    guard_nonneg: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Forward discrete SIRD simulator with optional non-negativity & conservation guards."""
    if mixing_mode not in {"active_pool", "total_pop"}:
        raise ValueError(f"Unsupported mixing_mode: {mixing_mode}")

    steps = len(alpha_seq)
    S = np.zeros(steps + 1, dtype=float)
    I = np.zeros(steps + 1, dtype=float)
    R = np.zeros(steps + 1, dtype=float)
    D = np.zeros(steps + 1, dtype=float)
    S[0], I[0], R[0], D[0] = float(s0), float(i0), float(r0), float(d0)

    for t in range(steps):
        s, i, r, d = S[t], I[t], R[t], D[t]
        a = float(alpha_seq[t])
        b = float(beta_seq[t])
        g = float(gamma_seq[t])

        if guard_nonneg:
            a = max(0.0, a)
            b = max(0.0, b)
            g = max(0.0, g)
            if b + g > 1.0:
                scale = 1.0 / (b + g)
                b *= scale
                g *= scale
            if i <= 0.0:
                new_inf = 0.0
                rem_r = 0.0
                rem_d = 0.0
            else:
                denom = float(n0) if mixing_mode == "total_pop" else (s + i)
                if s > 0.0 and denom > 0.0:
                    raw_inf = a * s * i / denom
                    new_inf = float(np.clip(raw_inf, 0.0, max(s, 0.0)))
                else:
                    new_inf = 0.0
                rem_r = b * i
                rem_d = g * i
                rem_sum = rem_r + rem_d
                if rem_sum > i:
                    f = i / rem_sum
                    rem_r *= f
                    rem_d *= f
            S[t + 1] = max(0.0, s - new_inf)
            i_next = (i - rem_r - rem_d) + new_inf
            if i_next < 0.0:
                i_next = 0.0
            I[t + 1] = i_next
            R[t + 1] = r + rem_r
            D[t + 1] = d + rem_d
        else:
            denom = float(n0) if mixing_mode == "total_pop" else (s + i)
            new_inf = (a * s * i / denom) if denom != 0.0 else 0.0
            rem_r = b * i
            rem_d = g * i
            S[t + 1] = s - new_inf
            I[t + 1] = i + new_inf - rem_r - rem_d
            R[t + 1] = r + rem_r
            D[t + 1] = d + rem_d

    return S[1:], I[1:], R[1:], D[1:]


def reconstruct_compartments_and_rates(
    raw_df: pd.DataFrame,
    cadence: str,
    variant: str,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]:
    """Build preprocessed compartments, raw rates, and latent VAR columns for a variant."""
    is_weekly = cadence == "weekly_2020_2026"
    win = 3 if is_weekly else 7
    lag = 2 if is_weekly else 14
    freq = "W-SUN" if is_weekly else "D"

    df = preprocess_data(raw_df, window=win, frequency=freq).copy()
    c_lag = df["C"].shift(lag).fillna(0.0)

    if variant == "stock_indep_logit":
        df["R"] = c_lag - df["D"]
        df["I"] = df["C"] - df["R"] - df["D"]
    else:
        r_hat = (c_lag - df["D"]).clip(lower=0.0)
        i_raw = df["C"] - r_hat - df["D"]
        zero_tol = I_ZERO_REL_TOL * df["C"].abs().clip(lower=1.0)
        i_hat = i_raw.where(i_raw > zero_tol, 0.0)
        r_hat = pd.Series(
            np.where(i_hat == 0.0, np.maximum(df["C"] - df["D"], 0.0), r_hat),
            index=df.index,
        )
        df["R"] = r_hat
        df["I"] = i_hat

    df["S"] = df["N"] - df["C"]
    df["A"] = df["S"] + df["I"]
    for col in ("C", "A", "S", "I", "R", "D"):
        df[f"d{col}"] = -df[col].diff(periods=-1)

    nmix = variant == "stickbreaking_log_alpha_Nmix"
    denom = df["N"] if nmix else (df["S"] + df["I"])

    if variant == "stock_indep_logit":
        with np.errstate(divide="ignore", invalid="ignore"):
            a_raw = (denom * df["dC"]) / (df["S"] * df["I"])
            b_raw = df["dR"] / df["I"]
            g_raw = df["dD"] / df["I"]
        z = pd.DataFrame(
            {
                "alpha": bounded_logit(a_raw.replace([np.inf, -np.inf], np.nan)),
                "beta": bounded_logit(b_raw.replace([np.inf, -np.inf], np.nan)),
                "gamma": bounded_logit(g_raw.replace([np.inf, -np.inf], np.nan)),
            },
            index=df.index,
        )
        meta = {
            "window": float(win),
            "lag": float(lag),
            "omega_unobs": 0.0,
        }
        return df, z, meta

    valid_i = (df["I"] > 0.0) & (df["S"] > 0.0) & (denom > 0.0)
    # Cohort-exit rows: I(t) > 0 and I(t + 1) == 0. The guarded reconstruction sets
    # R_+(t + 1) = C(t + 1) - D(t + 1) there, so dR + dD = dC + I(t) and the raw
    # removal fraction equals 1 + dC / I(t) >= 1 by construction. Treat removal
    # rates on these rows as unobserved instead of feeding a saturated value.
    exit_row = (df["I"] > 0.0) & (df["I"].shift(-1) == 0.0)
    valid_rem = (df["I"] > 0.0) & ~exit_row
    with np.errstate(divide="ignore", invalid="ignore"):
        a_raw = ((denom * df["dC"]) / (df["S"] * df["I"])).where(valid_i)
        b_raw = (df["dR"] / df["I"]).where(valid_rem)
        g_raw = (df["dD"] / df["I"]).where(valid_rem)

    a_clean = a_raw.replace([np.inf, -np.inf], np.nan)
    b_clean = b_raw.replace([np.inf, -np.inf], np.nan)
    g_clean = g_raw.replace([np.inf, -np.inf], np.nan)

    if variant == "guarded_indep_logit":
        z = pd.DataFrame(
            {
                "alpha": bounded_logit(a_clean),
                "beta": bounded_logit(b_clean),
                "gamma": bounded_logit(g_clean),
            },
            index=df.index,
        )
        omega_unobs = 0
    else:
        b_pos = b_clean.clip(lower=0.0)
        g_pos = g_clean.clip(lower=0.0)
        rho_raw = (b_pos + g_pos).where(valid_rem)
        obs_omega_mask = valid_rem & (b_clean > BETA_OBS_TOL) & ((b_pos + g_pos) > 0.0)
        omega_unobs = int((valid_rem & ~obs_omega_mask).iloc[:-1].sum())
        with np.errstate(divide="ignore", invalid="ignore"):
            omega_raw = (g_pos / (b_pos + g_pos)).where(obs_omega_mask)
        z_rho = bounded_logit(rho_raw)
        z_omega = bounded_logit(omega_raw)
        if variant == "stickbreaking_logit_alpha":
            z = pd.DataFrame(
                {
                    "alpha": bounded_logit(a_clean),
                    "rho": z_rho,
                    "omega": z_omega,
                },
                index=df.index,
            )
        else:
            z = pd.DataFrame(
                {
                    "log_alpha": np.log(np.clip(a_clean, EPS, None)),
                    "rho": z_rho,
                    "omega": z_omega,
                },
                index=df.index,
            )

    with np.errstate(divide="ignore", invalid="ignore"):
        df["rho_raw"] = (b_clean.clip(lower=0.0) + g_clean.clip(lower=0.0)).where(valid_rem)
    meta = {
        "window": float(win),
        "lag": float(lag),
        "omega_unobs": float(omega_unobs),
        "exit_rows": float(exit_row.iloc[:-1].sum()),
        "freq": freq,
    }
    return df, z, meta


def _invert_forecast_levels(
    lvl_map: dict[str, pd.DataFrame],
    l1: str,
    l2: str,
    l3: str,
    variant: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if variant in ("stock_indep_logit", "guarded_indep_logit"):
        a = bounded_inv_logit(lvl_map[l1]["alpha"])
        b = bounded_inv_logit(lvl_map[l2]["beta"])
        g = bounded_inv_logit(lvl_map[l3]["gamma"])
    elif variant == "stickbreaking_logit_alpha":
        a = bounded_inv_logit(lvl_map[l1]["alpha"])
        b, g = stick_breaking_inverse(lvl_map[l2]["rho"], lvl_map[l3]["omega"])
    else:
        a = np.exp(np.clip(lvl_map[l1]["log_alpha"].to_numpy(dtype=float), -50.0, 20.0))
        b, g = stick_breaking_inverse(lvl_map[l2]["rho"], lvl_map[l3]["omega"])
    return np.asarray(a, dtype=float), np.asarray(b, dtype=float), np.asarray(g, dtype=float)


def audit_panel_edge_cases() -> pd.DataFrame:
    """Audit all 24 frozen OWID (entity x cadence) series before and after guards."""
    rows: list[dict[str, object]] = []
    for code in PANEL_CODES:
        for cad in ["raw_daily_full", "daily_verified", "weekly_2020_2026"]:
            end_d = SUBMITTED_END_DATE if cad != "daily_verified" else None
            raw_df = load_frozen_owid(iso_code=code, cadence=cad, end_date=end_d, verify=True)

            dc_stock = DataContainer(raw_df)
            df_stock_raw, _, _ = reconstruct_compartments_and_rates(raw_df, cad, "stock_indep_logit")
            with np.errstate(divide="ignore", invalid="ignore"):
                df_raw_rates = _calculate_rates(df_stock_raw.copy(), has_vaccination=False, cohort=False, offset=0.0)
            hist_rates = df_raw_rates.iloc[:-1]
            stock_bg_raw = (hist_rates["beta"] + hist_rates["gamma"]).replace([np.inf, -np.inf], np.nan)
            stock_bg_dc = dc_stock.data["beta"] + dc_stock.data["gamma"]

            df_guard, z_guard, meta = reconstruct_compartments_and_rates(raw_df, cad, "stickbreaking_log_alpha")
            lag = int(meta["lag"])
            rho_inv = bounded_inv_logit(z_guard["rho"])
            b_guard, g_guard = stick_breaking_inverse(z_guard["rho"], z_guard["omega"])
            valid_g = np.isfinite(b_guard) & np.isfinite(g_guard)

            # Raw guarded removal rate prior to logit clipping (cohort-exit rows masked)
            rho_raw_hist = df_guard["rho_raw"].iloc[:-1]

            # Active-pool vs total-population mixing diagnostics on positive prevalence rows
            mask_active = (df_guard["I"] > 0.0) & (df_guard["S"] > 0.0)
            s_act = df_guard.loc[mask_active, "S"]
            i_act = df_guard.loc[mask_active, "I"]
            n_act = df_guard.loc[mask_active, "N"]
            min_s_si = float((s_act / (s_act + i_act)).min())
            max_i_si_pct = 100.0 * (1.0 - min_s_si)
            max_n_s = float((n_act / s_act).max())
            max_n_si = float((n_act / (s_act + i_act)).max())

            rows.append(
                {
                    "iso_code": code,
                    "cadence": cad,
                    "n_rows": int(len(df_guard)),
                    "recovery_lag": lag,
                    "stock_neg_r": int((df_stock_raw["R"] < 0.0).sum()),
                    "stock_neg_i": int((df_stock_raw["I"] < 0.0).sum()),
                    "stock_min_i": float(df_stock_raw["I"].min()),
                    "stock_raw_bg_ge1": int((stock_bg_raw >= 1.0).sum()),
                    "stock_raw_bg_gt1": int((stock_bg_raw > 1.0).sum()),
                    "stock_raw_max_bg": float(stock_bg_raw.max()),
                    "stock_dc_bg_ge1": int((stock_bg_dc >= 1.0).sum()),
                    "guarded_neg_r": int((df_guard["R"] < 0.0).sum()),
                    "guarded_neg_i": int((df_guard["I"] < 0.0).sum()),
                    "guarded_exit_rows": int(meta["exit_rows"]),
                    "guarded_bg_ge1_raw": int((rho_raw_hist >= 1.0).sum()),
                    "guarded_raw_max_bg": float(rho_raw_hist.max()),
                    # By construction of the clipped inverse logit; a sanity check, not evidence.
                    "guarded_bg_ge1_inv_bycons": int(((b_guard[valid_g] + g_guard[valid_g]) >= 1.0).sum()),
                    "guarded_max_bg_inv": float(np.nanmax(b_guard[valid_g] + g_guard[valid_g])),
                    "guarded_max_rho_inv": float(np.nanmax(rho_inv)),
                    "guarded_omega_unobs": int(meta["omega_unobs"]),
                    "min_s_over_s_plus_i": min_s_si,
                    "max_i_over_s_plus_i_pct": max_i_si_pct,
                    "max_n_over_s": max_n_s,
                    "max_n_over_s_plus_i": max_n_si,
                }
            )
    return pd.DataFrame(rows)


def run_ablation_benchmark() -> pd.DataFrame:
    """Evaluate all 5 modeling variants across the 7 representative OWID slices."""
    rows: list[dict[str, object]] = []

    for slice_id, code, cad, end_d, _ in ABLATION_SLICES:
        raw_df = load_frozen_owid(iso_code=code, cadence=cad, end_date=end_d, verify=True)
        dc_stock = DataContainer(raw_df)
        core = dc_stock.data[["C", "D", "I", "R", "N"]].dropna()
        n_train = int(len(core) * SPLIT_RATIO)
        t_stop_ts = core.index[n_train - 1]
        t_stop_str = t_stop_ts.strftime("%Y-%m-%d")
        test_ref = core.iloc[n_train : n_train + EVAL_STEPS]
        anchor_c = float(core["C"].iloc[n_train - 1])
        anchor_d = float(core["D"].iloc[n_train - 1])
        obs_inc_c = _backward_increments(test_ref["C"].to_numpy(dtype=float), anchor_c)
        obs_inc_d = _backward_increments(test_ref["D"].to_numpy(dtype=float), anchor_d)

        # Reference stock Model run for strict parity verification
        ref_model = Model(dc_stock, stop=t_stop_str)
        ref_model.create_model()
        ref_model.fit_model(max_lag=VAR_MAX_LAG)
        ref_model.forecast(steps=EVAL_STEPS)
        ref_model.run_simulations(n_jobs=1)
        ref_model.generate_result()
        ref_c = ref_model.results["C"]["point|point|point"].to_numpy(dtype=float)[:EVAL_STEPS]
        ref_d = ref_model.results["D"]["point|point|point"].to_numpy(dtype=float)[:EVAL_STEPS]

        raw_train = raw_df.loc[raw_df.index <= t_stop_ts].copy()
        freq = "W-SUN" if cad == "weekly_2020_2026" else "D"

        for variant_id, _ in VARIANTS:
            df_tr, z_raw, meta = reconstruct_compartments_and_rates(raw_train, cad, variant_id)
            lag = int(meta["lag"])
            # Stock: raw rows, parity-locked to stock dynasir 1.0.0. Other variants:
            # the first L rows of the smoothed series, where C(t - L) is not observed.
            if variant_id == "stock_indep_logit":
                warmup_end = raw_train.index[lag - 1]
            else:
                warmup_end = df_tr.index[lag - 1]

            row0 = df_tr.loc[t_stop_ts]
            if not float(row0["I"]) > 0.0:
                raise RuntimeError(
                    f"Degenerate forecast origin on {slice_id}/{variant_id}: I(t_stop) = {row0['I']}; "
                    "every variant would forecast flat C and D."
                )

            if variant_id == "stock_indep_logit":
                # Parity-locked to stock dynasir (unlimited forward fill).
                z_filled = z_raw.ffill().fillna(0.0)
                fit_df = z_filled.loc[z_filled.index > warmup_end].iloc[:-1]
                n_filled = int(z_raw.loc[fit_df.index].isna().any(axis=1).sum())
            else:
                window_raw = z_raw.loc[z_raw.index > warmup_end].iloc[:-1]
                fit_df = window_raw.ffill(limit=lag).dropna()
                n_filled = int(window_raw.loc[fit_df.index].isna().any(axis=1).sum())
            col_std = fit_df.std(axis=0)
            min_col_std = float(col_std.min())
            if variant_id != "stock_indep_logit" and min_col_std < MIN_LATENT_COL_STD:
                raise RuntimeError(
                    f"Near-constant VAR input column on {slice_id}/{variant_id}: {col_std.idxmin()} std={min_col_std}"
                )
            gap_steps = int((np.diff(fit_df.index.asi8) > np.diff(df_tr.index.asi8).min()).sum())

            # Fit-window conditioning diagnostics: forward-filled stretches and logit/log
            # clipping (|z| ~ 23) feed constant columns into the VAR, which pushes the
            # residual covariance toward singularity and makes results platform-sensitive.
            z_window = z_raw.loc[fit_df.index]
            fit_filled_frac = float(z_window.isna().any(axis=1).mean())
            fit_clipped_frac = float((fit_df.abs() >= CLIP_Z_ABS).any(axis=1).mean())
            fit_min_col_std = float(fit_df.std(ddof=1).min())
            if not np.isfinite(fit_min_col_std) or fit_min_col_std <= 0.0:
                raise RuntimeError(
                    f"Constant VAR input column on {slice_id}/{variant_id}: "
                    f"std={fit_df.std(ddof=1).to_dict()}"
                )

            vf = VARForecaster(fit_df)
            vf.create_model()
            try:
                vf.fit(max_lag=VAR_MAX_LAG, ic="aic")
            except np.linalg.LinAlgError as exc:
                raise RuntimeError(
                    f"VAR fit failed on {slice_id}/{variant_id} "
                    f"(filled={fit_filled_frac:.3f}, clipped={fit_clipped_frac:.3f}): {exc}"
                ) from exc
            resid_cov = np.asarray(vf.fitted_model.sigma_u, dtype=float)
            fit_resid_cov_cond = float(np.linalg.cond(resid_cov))
            selected_lag = int(getattr(vf.fitted_model, "k_ar", 0))

            f_idx = make_forecast_index(df_tr.index, steps=EVAL_STEPS, frequency=freq)
            lo_arr, pt_arr, hi_arr = vf.forecast_interval(steps=EVAL_STEPS, alpha=0.05)
            cols = list(fit_df.columns)
            lvl_map = {
                lvl: pd.DataFrame(arr, index=f_idx, columns=cols)
                for lvl, arr in zip(FORECASTING_LEVELS, (lo_arr, pt_arr, hi_arr))
            }

            mixing_mode = "total_pop" if variant_id == "stickbreaking_log_alpha_Nmix" else "active_pool"
            guard = variant_id != "stock_indep_logit"

            a_pt, b_pt, g_pt = _invert_forecast_levels(lvl_map, "point", "point", "point", variant_id)
            _, i_pt, r_pt, d_pt = simulate_sird_guarded(
                row0["S"],
                row0["I"],
                row0["R"],
                row0["D"],
                row0["N"],
                a_pt,
                b_pt,
                g_pt,
                mixing_mode=mixing_mode,
                guard_nonneg=guard,
            )
            c_pt = i_pt + r_pt + d_pt

            parity_diff = np.nan
            parity_rel_diff = np.nan
            if variant_id == "stock_indep_logit":
                parity_diff = max(float(np.max(np.abs(c_pt - ref_c))), float(np.max(np.abs(d_pt - ref_d))))
                parity_rel_diff = max(
                    float(np.max(np.abs(c_pt - ref_c) / np.maximum(np.abs(ref_c), 1.0))),
                    float(np.max(np.abs(d_pt - ref_d) / np.maximum(np.abs(ref_d), 1.0))),
                )
                if parity_rel_diff > PARITY_REL_TOL:
                    raise RuntimeError(
                        f"stock_indep_logit diverged from stock Model on {slice_id}: "
                        f"rel={parity_rel_diff:.3e}, abs={parity_diff:.3e}"
                    )

            max_bg_27 = 0.0
            min_sim_i_27 = np.inf
            max_mass_err_27 = 0.0
            for l1, l2, l3 in itertools.product(FORECASTING_LEVELS, repeat=3):
                a_s, b_s, g_s = _invert_forecast_levels(lvl_map, l1, l2, l3, variant_id)
                max_bg_27 = max(max_bg_27, float(np.max(b_s + g_s)))
                s_k, i_k, r_k, d_k = simulate_sird_guarded(
                    row0["S"],
                    row0["I"],
                    row0["R"],
                    row0["D"],
                    row0["N"],
                    a_s,
                    b_s,
                    g_s,
                    mixing_mode=mixing_mode,
                    guard_nonneg=guard,
                )
                min_sim_i_27 = min(min_sim_i_27, float(np.min(i_k)))
                mass_err = float(np.max(np.abs((s_k + i_k + r_k + d_k) - float(row0["N"]))))
                max_mass_err_27 = max(max_mass_err_27, mass_err)

            if variant_id.startswith("stickbreaking_") and max_bg_27 >= 1.0:
                raise RuntimeError(
                    f"Stick-breaking violated beta + gamma < 1 on {slice_id}/{variant_id}: {max_bg_27}"
                )
            if guard and min_sim_i_27 < 0.0:
                raise RuntimeError(
                    f"Guarded simulator produced negative I on {slice_id}/{variant_id}: {min_sim_i_27}"
                )

            pred_inc_c = _backward_increments(c_pt, anchor_c)
            pred_inc_d = _backward_increments(d_pt, anchor_d)
            mc = _compute_metrics(obs_inc_c, pred_inc_c)
            md = _compute_metrics(obs_inc_d, pred_inc_d)

            rows.append(
                {
                    "slice_id": slice_id,
                    "iso_code": code,
                    "cadence": cad,
                    "variant": variant_id,
                    "t_stop": t_stop_str,
                    "test_start": test_ref.index[0].strftime("%Y-%m-%d"),
                    "test_end": test_ref.index[-1].strftime("%Y-%m-%d"),
                    "selected_var_lag": selected_lag,
                    "n_filled_rows": n_filled,
                    "n_gap_steps": gap_steps,
                    "min_latent_col_std": min_col_std,
                    "parity_diff_vs_stock": parity_diff,
                    "parity_rel_diff_vs_stock": parity_rel_diff,
                    "fit_rows": int(len(fit_df)),
                    "fit_filled_frac": fit_filled_frac,
                    "fit_clipped_frac": fit_clipped_frac,
                    "fit_min_col_std": fit_min_col_std,
                    "fit_resid_cov_cond": fit_resid_cov_cond,
                    "max_forecast_bg_27": max_bg_27,
                    "min_sim_i_27": min_sim_i_27,
                    "max_mass_err_27": max_mass_err_27,
                    "mae_inc_cases": mc["mae"],
                    "mape_inc_cases": mc["mape"],
                    "smape_inc_cases": mc["smape"],
                    "mae_inc_deaths": md["mae"],
                    "mape_inc_deaths": md["mape"],
                    "smape_inc_deaths": md["smape"],
                }
            )
    return pd.DataFrame(rows)


def _fmt_bg_val(val: float) -> str:
    if 0.999 <= val < 1.0:
        gap = 1.0 - val
        sci = f"{gap:.1e}"
        mant, exp_str = sci.split("e")
        return f"$1 - {mant}\\times 10^{{{int(exp_str)}}}$"
    return f"{val:.4f}"


def _fmt_min_i(val: float) -> str:
    if -0.05 < val < 0.0:
        return f"{val:.1e}"
    return f"{val:,.1f}"


def _format_audit_si_rows(audit_df: pd.DataFrame) -> str:
    lines: list[str] = []
    for _, row in audit_df.iterrows():
        iso = str(row["iso_code"]).replace("_", r"\_")
        cad = CADENCE_LABELS[str(row["cadence"])]
        stock_ir = f"{int(row['stock_neg_i'])} / {int(row['stock_neg_r'])}"
        guard_ir = f"{int(row['guarded_neg_i'])} / {int(row['guarded_neg_r'])}"
        guard_bg = f"{int(row['guarded_exit_rows'])} / {int(row['guarded_bg_ge1_raw'])}"
        raw_max_bg = f"{float(row['stock_raw_max_bg']):.4f}" if np.isfinite(row["stock_raw_max_bg"]) else "inf"
        guard_max = (
            _fmt_bg_val(float(row["guarded_raw_max_bg"])) if np.isfinite(row["guarded_raw_max_bg"]) else "--"
        )
        lines.append(
            f"\\texttt{{{iso}}} & {cad} & {stock_ir} & "
            f"{int(row['stock_raw_bg_ge1']):,} & {raw_max_bg} & {int(row['stock_dc_bg_ge1']):,} & "
            f"{guard_ir} & {guard_bg} & {guard_max} & "
            f"{float(row['min_s_over_s_plus_i']):.4f} & {float(row['max_n_over_s']):.2f} \\\\"
        )
    return "\n".join(lines)


def _format_ablation_si_rows(ablation_df: pd.DataFrame) -> str:
    slice_label_map = {sid: lbl for sid, _, _, _, lbl in ABLATION_SLICES}
    variant_label_map = {vid: lbl for vid, lbl in VARIANTS}
    lines: list[str] = []
    prev_slice: str | None = None
    for _, row in ablation_df.iterrows():
        sid = str(row["slice_id"])
        if prev_slice is not None and sid != prev_slice:
            lines.append(r"\midrule")
        prev_slice = sid
        s_lbl = slice_label_map[sid]
        v_lbl = variant_label_map[str(row["variant"])]
        max_bg = _fmt_bg_val(float(row["max_forecast_bg_27"]))
        min_i = _fmt_min_i(float(row["min_sim_i_27"]))
        lines.append(
            f"{s_lbl} & {v_lbl} & {int(row['selected_var_lag'])} & "
            f"{max_bg} & {min_i} & "
            f"{float(row['mape_inc_cases']):.1f} & {float(row['smape_inc_cases']):.1f} & "
            f"{float(row['mape_inc_deaths']):.1f} & {float(row['smape_inc_deaths']):.1f} \\\\"
        )
    return "\n".join(lines)


def render_rate_constraints_latex(audit_df: pd.DataFrame, ablation_df: pd.DataFrame) -> str:
    """Render deterministic LaTeX macros and Table S9(a)-(b) rows."""
    audit_idx = audit_df.set_index(["iso_code", "cadence"])
    ab_idx = ablation_df.set_index(["slice_id", "variant"])

    usa_sub_a = audit_idx.loc[("USA", "raw_daily_full")]
    usa_wk_a = audit_idx.loc[("USA", "weekly_2020_2026")]
    wrl_sub_a = audit_idx.loc[("OWID_WRL", "raw_daily_full")]
    gbr_sub_a = audit_idx.loc[("GBR", "raw_daily_full")]
    bra_wk_a = audit_idx.loc[("BRA", "weekly_2020_2026")]

    audit_rows = _format_audit_si_rows(audit_df)
    ablation_rows = _format_ablation_si_rows(ablation_df)

    def ab_macro(sid: str, var: str, col: str, fmt: str) -> str:
        val = float(ab_idx.loc[(sid, var), col])
        return format(val, fmt)

    lines = [
        "% Auto-generated by src/scripts/rate_constraints_ablation.py; do not edit manually.",
        f"\\newcommand{{\\EdgeUsaSubStockNegI}}{{{int(usa_sub_a['stock_neg_i'])}}}",
        f"\\newcommand{{\\EdgeUsaSubStockRawBgGeOne}}{{{int(usa_sub_a['stock_raw_bg_ge1'])}}}",
        f"\\newcommand{{\\EdgeUsaSubStockRawBgGtOne}}{{{int(usa_sub_a['stock_raw_bg_gt1'])}}}",
        f"\\newcommand{{\\EdgeUsaSubStockRawMaxBg}}{{{float(usa_sub_a['stock_raw_max_bg']):.4f}}}",
        f"\\newcommand{{\\EdgeUsaSubStockDcBgGeOne}}{{{int(usa_sub_a['stock_dc_bg_ge1']):,}}}",
        f"\\newcommand{{\\EdgeUsaSubGuardedNegI}}{{{int(usa_sub_a['guarded_neg_i'])}}}",
        f"\\newcommand{{\\EdgeUsaSubGuardedBgGeOne}}{{{int(usa_sub_a['guarded_bg_ge1_raw'])}}}",
        f"\\newcommand{{\\EdgeUsaSubGuardedExitRows}}{{{int(usa_sub_a['guarded_exit_rows'])}}}",
        f"\\newcommand{{\\EdgeAllGuardedNegI}}{{{int(audit_df['guarded_neg_i'].sum())}}}",
        f"\\newcommand{{\\EdgeAllGuardedNegR}}{{{int(audit_df['guarded_neg_r'].sum())}}}",
        f"\\newcommand{{\\EdgeAllGuardedRawBgGeOne}}{{{int(audit_df['guarded_bg_ge1_raw'].sum())}}}",
        f"\\newcommand{{\\EdgeAllGuardedExitRows}}{{{int(audit_df['guarded_exit_rows'].sum())}}}",
        f"\\newcommand{{\\EdgeAllStockRawBgGeOne}}{{{int(audit_df['stock_raw_bg_ge1'].sum()):,}}}",
        f"\\newcommand{{\\EdgeAllStockNegI}}{{{int(audit_df['stock_neg_i'].sum())}}}",
        f"\\newcommand{{\\EdgeUsaWkStockNegI}}{{{int(usa_wk_a['stock_neg_i'])}}}",
        f"\\newcommand{{\\EdgeUsaWkStockRawBgGeOne}}{{{int(usa_wk_a['stock_raw_bg_ge1'])}}}",
        f"\\newcommand{{\\EdgeBraWkRawBgGeOne}}{{{int(bra_wk_a['stock_raw_bg_ge1'])}}}",
        f"\\newcommand{{\\EdgeWrlMaxNS}}{{{float(wrl_sub_a['max_n_over_s']):.2f}}}",
        f"\\newcommand{{\\EdgeUsaMaxNS}}{{{float(usa_sub_a['max_n_over_s']):.2f}}}",
        f"\\newcommand{{\\EdgeGbrMaxNS}}{{{float(gbr_sub_a['max_n_over_s']):.2f}}}",
        f"\\newcommand{{\\EdgeWrlMinRatioSI}}{{{float(wrl_sub_a['min_s_over_s_plus_i']):.4f}}}",
        f"\\newcommand{{\\EdgeUsaMinRatioSI}}{{{float(usa_sub_a['min_s_over_s_plus_i']):.4f}}}",
        f"\\newcommand{{\\EdgeGbrMinRatioSI}}{{{float(gbr_sub_a['min_s_over_s_plus_i']):.4f}}}",
        f"\\newcommand{{\\EdgeWrlMaxIOverSIPct}}{{{float(wrl_sub_a['max_i_over_s_plus_i_pct']):.2f}}}",
        f"\\newcommand{{\\EdgeUsaMaxIOverSIPct}}{{{float(usa_sub_a['max_i_over_s_plus_i_pct']):.2f}}}",
        f"\\newcommand{{\\EdgeGbrMaxIOverSIPct}}{{{float(gbr_sub_a['max_i_over_s_plus_i_pct']):.2f}}}",
        f"\\newcommand{{\\EdgeBraWkStockMaxFTwentySeven}}{{{ab_macro('BRA_wk', 'stock_indep_logit', 'max_forecast_bg_27', '.4f')}}}",
        f"\\newcommand{{\\EdgeBraWkGuardMaxFTwentySeven}}{{{ab_macro('BRA_wk', 'guarded_indep_logit', 'max_forecast_bg_27', '.4f')}}}",
        f"\\newcommand{{\\EdgeBraWkStockMinI}}{{{float(ab_idx.loc[('BRA_wk', 'stock_indep_logit'), 'min_sim_i_27']):,.1f}}}",
        f"\\newcommand{{\\EdgeGbrVerStockMaxFTwentySeven}}{{{ab_macro('GBR_ver', 'stock_indep_logit', 'max_forecast_bg_27', '.4f')}}}",
        f"\\newcommand{{\\EdgeGbrVerStickMaxFTwentySeven}}{{{ab_macro('GBR_ver', 'stickbreaking_log_alpha', 'max_forecast_bg_27', '.4f')}}}",
        f"\\newcommand{{\\RateWrlSubStockCaseMAPE}}{{{ab_macro('WRL_sub', 'stock_indep_logit', 'mape_inc_cases', '.1f')}}}",
        f"\\newcommand{{\\RateWrlSubStockDeathMAPE}}{{{ab_macro('WRL_sub', 'stock_indep_logit', 'mape_inc_deaths', '.1f')}}}",
        f"\\newcommand{{\\RateWrlSubStickLogCaseMAPE}}{{{ab_macro('WRL_sub', 'stickbreaking_log_alpha', 'mape_inc_cases', '.1f')}}}",
        f"\\newcommand{{\\RateWrlSubStickLogDeathMAPE}}{{{ab_macro('WRL_sub', 'stickbreaking_log_alpha', 'mape_inc_deaths', '.1f')}}}",
        f"\\newcommand{{\\RateWrlSubStickNmixCaseMAPE}}{{{ab_macro('WRL_sub', 'stickbreaking_log_alpha_Nmix', 'mape_inc_cases', '.1f')}}}",
        f"\\newcommand{{\\RateWrlSubStickNmixDeathMAPE}}{{{ab_macro('WRL_sub', 'stickbreaking_log_alpha_Nmix', 'mape_inc_deaths', '.1f')}}}",
        f"\\newcommand{{\\RateWrlVerStockCaseMAPE}}{{{ab_macro('WRL_ver', 'stock_indep_logit', 'mape_inc_cases', '.1f')}}}",
        f"\\newcommand{{\\RateWrlVerStockDeathMAPE}}{{{ab_macro('WRL_ver', 'stock_indep_logit', 'mape_inc_deaths', '.1f')}}}",
        f"\\newcommand{{\\RateWrlVerStickLogCaseMAPE}}{{{ab_macro('WRL_ver', 'stickbreaking_log_alpha', 'mape_inc_cases', '.1f')}}}",
        f"\\newcommand{{\\RateWrlVerStickLogDeathMAPE}}{{{ab_macro('WRL_ver', 'stickbreaking_log_alpha', 'mape_inc_deaths', '.1f')}}}",
        f"\\newcommand{{\\RateWrlWkStockCaseSMAPE}}{{{ab_macro('WRL_wk', 'stock_indep_logit', 'smape_inc_cases', '.1f')}}}",
        f"\\newcommand{{\\RateWrlWkStockDeathSMAPE}}{{{ab_macro('WRL_wk', 'stock_indep_logit', 'smape_inc_deaths', '.1f')}}}",
        f"\\newcommand{{\\RateWrlWkStickLogitCaseSMAPE}}{{{ab_macro('WRL_wk', 'stickbreaking_logit_alpha', 'smape_inc_cases', '.1f')}}}",
        f"\\newcommand{{\\RateWrlWkStickLogCaseSMAPE}}{{{ab_macro('WRL_wk', 'stickbreaking_log_alpha', 'smape_inc_cases', '.1f')}}}",
        f"\\newcommand{{\\RateWrlWkStickLogDeathSMAPE}}{{{ab_macro('WRL_wk', 'stickbreaking_log_alpha', 'smape_inc_deaths', '.1f')}}}",
        f"\\newcommand{{\\RateWrlWkStickNmixCaseSMAPE}}{{{ab_macro('WRL_wk', 'stickbreaking_log_alpha_Nmix', 'smape_inc_cases', '.1f')}}}",
        f"\\newcommand{{\\RateWrlWkStickNmixDeathSMAPE}}{{{ab_macro('WRL_wk', 'stickbreaking_log_alpha_Nmix', 'smape_inc_deaths', '.1f')}}}",
        f"\\newcommand{{\\RateWrlWkStockCaseMAPE}}{{{float(ab_idx.loc[('WRL_wk', 'stock_indep_logit'), 'mape_inc_cases']):,.1f}}}",
        f"\\newcommand{{\\RateWrlWkStickLogCaseMAPE}}{{{ab_macro('WRL_wk', 'stickbreaking_log_alpha', 'mape_inc_cases', '.1f')}}}",
        f"\\newcommand{{\\RateGbrVerStockCaseMAPE}}{{{ab_macro('GBR_ver', 'stock_indep_logit', 'mape_inc_cases', '.1f')}}}",
        f"\\newcommand{{\\RateGbrVerStockDeathMAPE}}{{{ab_macro('GBR_ver', 'stock_indep_logit', 'mape_inc_deaths', '.1f')}}}",
        f"\\newcommand{{\\RateGbrVerStickLogCaseMAPE}}{{{ab_macro('GBR_ver', 'stickbreaking_log_alpha', 'mape_inc_cases', '.1f')}}}",
        f"\\newcommand{{\\RateGbrVerStickLogDeathMAPE}}{{{ab_macro('GBR_ver', 'stickbreaking_log_alpha', 'mape_inc_deaths', '.1f')}}}",
        f"\\newcommand{{\\RateGbrVerStickNmixCaseMAPE}}{{{ab_macro('GBR_ver', 'stickbreaking_log_alpha_Nmix', 'mape_inc_cases', '.1f')}}}",
        f"\\newcommand{{\\RateGbrVerStickNmixDeathMAPE}}{{{ab_macro('GBR_ver', 'stickbreaking_log_alpha_Nmix', 'mape_inc_deaths', '.1f')}}}",
        f"\\newcommand{{\\RateUsaVerStockCaseMAPE}}{{{ab_macro('USA_ver', 'stock_indep_logit', 'mape_inc_cases', '.1f')}}}",
        f"\\newcommand{{\\RateUsaVerStockDeathMAPE}}{{{ab_macro('USA_ver', 'stock_indep_logit', 'mape_inc_deaths', '.1f')}}}",
        f"\\newcommand{{\\RateUsaVerStickLogCaseMAPE}}{{{ab_macro('USA_ver', 'stickbreaking_log_alpha', 'mape_inc_cases', '.1f')}}}",
        f"\\newcommand{{\\RateUsaVerStickLogDeathMAPE}}{{{ab_macro('USA_ver', 'stickbreaking_log_alpha', 'mape_inc_deaths', '.1f')}}}",
        f"\\newcommand{{\\RateUsaVerStickNmixCaseMAPE}}{{{ab_macro('USA_ver', 'stickbreaking_log_alpha_Nmix', 'mape_inc_cases', '.1f')}}}",
        f"\\newcommand{{\\RateUsaVerStickNmixDeathMAPE}}{{{ab_macro('USA_ver', 'stickbreaking_log_alpha_Nmix', 'mape_inc_deaths', '.1f')}}}",
        f"\\newcommand{{\\RateEdgeCasesAuditRows}}{{{audit_rows}}}",
        f"\\newcommand{{\\RateConstraintsAblationRows}}{{{ablation_rows}}}",
        "",
    ]
    return "\n".join(lines)


def plot_rate_constraints_diagnostics(
    audit_df: pd.DataFrame,
    ablation_df: pd.DataFrame,
    out_path: Path = FIG_PATH,
) -> None:
    """Render 2x2 Supplementary Fig. S8 covering constraints, edge cases, mixing, and ablation."""
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.5))
    fig.suptitle(
        "Admissibility Constraints, Edge-Case Guards, Mixing Denominators, and Parameterization Ablation",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    # Panel (a): Stock edge cases eliminated by dust-free guarded reconstruction
    ax_a = axes[0, 0]
    flagged = audit_df[
        (audit_df["stock_neg_i"] > 0)
        | (audit_df["stock_raw_bg_ge1"] > 0)
        | (audit_df["stock_neg_r"] > 0)
    ].copy()
    short_cad = {"raw_daily_full": "sub", "daily_verified": "ver", "weekly_2020_2026": "wk"}
    flagged["lbl"] = [
        f"{r['iso_code'].replace('OWID_', '')}\n({short_cad[r['cadence']]})"
        for _, r in flagged.iterrows()
    ]
    keep_order = [
        ("OWID_WRL", "raw_daily_full"),
        ("GBR", "raw_daily_full"),
        ("BRA", "raw_daily_full"),
        ("IND", "raw_daily_full"),
        ("ZAF", "raw_daily_full"),
        ("USA", "weekly_2020_2026"),
        ("USA", "raw_daily_full"),
    ]
    flag_idx = flagged.set_index(["iso_code", "cadence"])
    # Representative flagged series only; Supplementary Table S9(a) lists all 24 series.
    ordered = [k for k in keep_order if k in flag_idx.index]
    sub_flag = flag_idx.loc[ordered].reset_index()
    bar_max = float(sub_flag[["stock_neg_r", "stock_neg_i", "stock_raw_bg_ge1"]].to_numpy().max()) if len(sub_flag) else 1.0
    x_a = np.arange(len(sub_flag))
    w = 0.27
    ax_a.bar(x_a - w, sub_flag["stock_neg_r"], width=w, color="#64748B", label=r"Stock $\hat{R}<0$ rows")
    ax_a.bar(x_a, sub_flag["stock_neg_i"], width=w, color="#DC2626", label=r"Stock $\hat{I}<0$ rows")
    ax_a.bar(x_a + w, sub_flag["stock_raw_bg_ge1"], width=w, color="#F59E0B", label=r"Stock raw $\beta+\gamma \geq 1$ rows")
    for idx_i, (_, row) in enumerate(sub_flag.iterrows()):
        top = max(row["stock_neg_r"], row["stock_neg_i"], row["stock_raw_bg_ge1"])
        g_cnt = int(row["guarded_bg_ge1_raw"])
        ax_a.text(idx_i, top + 0.025 * max(bar_max, 1.0), f"G:{int(row['guarded_neg_i'])}/{g_cnt}\nexit:{int(row['guarded_exit_rows'])}", ha="center", fontsize=8, color="#047857", fontweight="bold")
    ax_a.set_xticks(x_a)
    ax_a.set_xticklabels(sub_flag["lbl"], fontsize=9)
    ax_a.set_ylim(0, max(bar_max, 1.0) * 1.14)
    ax_a.set_ylabel("Row count", fontsize=10.5)
    ax_a.set_title(r"(a) Stage 1 Edge Cases (Stock vs. Guarded G: $I<0$ / $\beta+\gamma\geq 1$)", fontsize=11.5, fontweight="bold")
    ax_a.legend(loc="upper left", fontsize=8.5)
    ax_a.grid(True, axis="y", alpha=0.3)

    # Panel (b): Max 27-scenario beta+gamma across all ablation slices
    ax_b = axes[0, 1]
    slice_ids = [s[0] for s in ABLATION_SLICES]
    short_map = {"sub": "sub", "ver": "ver", "wk": "wk"}
    slice_short = [f"{sid.split('_')[0]}\n({short_map[sid.split('_')[1]]})" for sid in slice_ids]
    var_plot = [
        ("stock_indep_logit", "Stock indep. logit", "#64748B"),
        ("guarded_indep_logit", "Guarded indep. logit", "#F59E0B"),
        ("stickbreaking_logit_alpha", r"Stick-break ($\operatorname{logit}\alpha$)", "#0EA5E9"),
        ("stickbreaking_log_alpha", r"Stick-break ($\log\alpha$)", "#1D4ED8"),
    ]
    ab_mat = ablation_df.pivot(index="slice_id", columns="variant", values="max_forecast_bg_27").loc[slice_ids]
    x_b = np.arange(len(slice_ids))
    wb = 0.2
    for j, (vid, vlabel, color) in enumerate(var_plot):
        ax_b.bar(x_b + (j - 1.5) * wb, ab_mat[vid].to_numpy(), width=wb, color=color, label=vlabel)
    ax_b.axhline(1.0, color="#DC2626", linestyle="--", linewidth=1.8, label=r"Admissibility bound $\beta+\gamma=1$")
    ax_b.set_xticks(x_b)
    ax_b.set_xticklabels(slice_short, fontsize=9)
    ax_b.set_ylim(0, 2.25)
    ax_b.set_ylabel(r"$\max_{27\;\mathrm{scenarios}}(\beta + \gamma)$", fontsize=10.5)
    ax_b.set_title(r"(b) 27-Scenario Upper Bound on Removal Fraction $\beta(t)+\gamma(t)$", fontsize=11.5, fontweight="bold")
    ax_b.legend(loc="upper left", fontsize=8.2, ncol=2)
    ax_b.grid(True, axis="y", alpha=0.3)

    # Panel (c): N(t)/S(t) scaling trajectories showing R0_std / R0_active divergence
    ax_c = axes[1, 0]
    series_cfg = [
        ("OWID_WRL", "OWID_WRL (world)", "#1D4ED8", "-"),
        ("USA", "USA", "#059669", "--"),
        ("GBR", "GBR", "#DC2626", "-."),
    ]
    for code, lbl, col, ls in series_cfg:
        raw_c = load_frozen_owid(iso_code=code, cadence="raw_daily_full", end_date=SUBMITTED_END_DATE, verify=False)
        df_c, _, _ = reconstruct_compartments_and_rates(raw_c, "raw_daily_full", "stickbreaking_log_alpha")
        ratio_ns = df_c["N"] / df_c["S"]
        ratio_ssi = df_c["S"] / (df_c["S"] + df_c["I"])
        ax_c.plot(ratio_ns.index, ratio_ns.to_numpy(), color=col, linestyle=ls, linewidth=2.0, label=f"{lbl}: max $N/\\hat{{S}}={ratio_ns.max():.2f}$x")
        ax_c.plot(ratio_ssi.index, ratio_ssi.to_numpy(), color=col, linestyle=":", linewidth=1.3, alpha=0.75)
    ax_c.axhline(1.0, color="#334155", linestyle="--", linewidth=1.2, alpha=0.7)
    ax_c.set_ylabel(r"Mixing ratio ($N/\hat{S}$ solid/dash; $\hat{S}/(\hat{S}+\hat{I})$ dotted)", fontsize=10)
    ax_c.set_title(r"(c) $N/\hat{S}$ Scaling ($R_0^{\mathrm{std}}/R_{\mathrm{eff}}$) vs. $\hat{S}/(\hat{S}+\hat{I})$ Gap", fontsize=11.5, fontweight="bold")
    ax_c.set_ylim(0.90, 1.68)
    ax_c.legend(loc="upper left", fontsize=8.8)
    ax_c.grid(True, alpha=0.3)

    # Panel (d): Incident forecast sMAPE comparison across active forecasting slices
    ax_d = axes[1, 1]
    active_slices = [s[0] for s in ABLATION_SLICES]
    active_labels = [f"{sid.split('_')[0]} ({sid.split('_')[1]})" for sid in active_slices]
    smape_c = ablation_df.pivot(index="slice_id", columns="variant", values="smape_inc_cases").loc[active_slices]
    smape_d = ablation_df.pivot(index="slice_id", columns="variant", values="smape_inc_deaths").loc[active_slices]
    x_d = np.arange(len(active_slices))
    wd = 0.25
    bars_cfg = [
        ("stock_indep_logit", "Stock indep.", "#64748B"),
        ("stickbreaking_log_alpha", r"Stick-break ($\log\alpha$, $S+I$)", "#1D4ED8"),
        ("stickbreaking_log_alpha_Nmix", r"Stick-break ($\log\alpha$, $N$-mix)", "#0EA5E9"),
    ]
    for j, (vid, lbl, col) in enumerate(bars_cfg):
        mean_smape = 0.5 * (smape_c[vid].to_numpy() + smape_d[vid].to_numpy())
        ax_d.bar(x_d + (j - 1) * wd, mean_smape, width=wd, color=col, label=lbl)
    ax_d.set_xticks(x_d)
    ax_d.set_xticklabels(active_labels, fontsize=9)
    ax_d.set_ylim(0, 175)
    ax_d.set_ylabel("Mean incident sMAPE Cases/Deaths (%)", fontsize=10.5)
    ax_d.set_title(r"(d) Forecasting sMAPE: $\log\alpha$ & Active-Pool vs. $N$-Mix Ablation", fontsize=11.5, fontweight="bold")
    ax_d.legend(loc="upper left", fontsize=8.5)
    ax_d.grid(True, axis="y", alpha=0.3)

    plt.tight_layout(rect=[0, 0.01, 1, 0.95])
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    SENS_DIR.mkdir(parents=True, exist_ok=True)
    LATEX_PATH.parent.mkdir(parents=True, exist_ok=True)

    # Compute and render everything before touching any output, so a failure in a later
    # stage (ablation guards, LaTeX, figure) never leaves outputs from mixed runs on disk.
    audit_df = audit_panel_edge_cases()
    ablation_df = run_ablation_benchmark()
    latex_tex = render_rate_constraints_latex(audit_df, ablation_df)
    tmp_fig = FIG_PATH.with_name(FIG_PATH.stem + ".tmp" + FIG_PATH.suffix)
    plot_rate_constraints_diagnostics(audit_df, ablation_df, tmp_fig)

    audit_df.to_csv(AUDIT_CSV_PATH, index=False)
    ablation_df.to_csv(ABLATION_CSV_PATH, index=False)
    LATEX_PATH.write_text(latex_tex, encoding="utf-8")
    tmp_fig.replace(FIG_PATH)

    print(f"[OK] Saved {AUDIT_CSV_PATH} ({len(audit_df)} rows)")
    print(f"[OK] Saved {ABLATION_CSV_PATH} ({len(ablation_df)} rows)")
    print(f"[OK] Saved {LATEX_PATH}")
    print(f"[OK] Saved {FIG_PATH}")


if __name__ == "__main__":
    main()

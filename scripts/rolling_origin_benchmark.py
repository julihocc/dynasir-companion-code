"""Leak-free dual-cadence rolling-origin evaluation harness (#10).

Implements expanding-window rolling-origin validation and out-of-sample testing
across the full held-out spans of both clean frozen OWID_WRL cadences:
1. Verified pre-PHEIC daily series (2020-01-04 to 2023-04-30; h = 1..14 days,
   7-day origin stride):
   - Initial train: <= 2022-01-02 (60%)
   - Pre-test validation: 2022-01-03..2022-08-31 (33 weekly-spaced origins)
   - Held-out test: 2022-09-01..2023-04-30 (33 weekly-spaced origins,
     2022-08-31..2023-04-12; last target 2023-04-26; 462 horizon steps)
2. Native complete-week (W-SUN) weekly series through the submitted cutoff
   (2020-01-12 to 2026-05-17; h = 1..4 weeks, 1-week origin stride):
   - Initial train: <= 2023-11-05 (60%)
   - Pre-test validation: 2023-11-12..2025-02-09 (63 origins)
   - Held-out test: 2025-02-16..2026-05-17 (63 weekly origins covering the
     exact 464-day post-2025-02-07 span of R2.3, 2025-02-09..2026-04-19;
     last target 2026-05-17; 252 horizon steps)

At every origin t_0, all preprocessing, smoothing, compartment reconstruction,
rate transformation, VAR AIC lag selection, and baseline fits observe only raw
observations at or before t_0. Hyperparameters (smoothing window w and VAR
max_lag) are selected strictly on pre-test validation origins scored against
target-neutral raw validation incidence. Held-out forecasts are scored against
both canonical causally smoothed and raw incident targets, summarized across
origins and horizons, and compared with two-sided Wilcoxon signed-rank tests,
overlap-adjusted Bartlett-HAC modified Diebold-Mariano tests, and moving-block
bootstrap 95% confidence intervals.

Outputs:
- paper/companion_figures/rolling_origin/rolling_origin_validation_grid.csv
- paper/companion_figures/rolling_origin/rolling_origin_per_origin.csv
- paper/companion_figures/rolling_origin/rolling_origin_summary.csv
- paper/companion_figures/rolling_origin/rolling_origin_by_horizon.csv
- paper/companion_figures/rolling_origin/rolling_origin_paired_tests.csv
- paper/companion_figures/rolling_origin/rolling_origin_evaluation.png (300 DPI)
- paper/generated/rolling_origin_metrics.tex
"""

from __future__ import annotations

import os

for _env_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_env_var, "1")

import argparse
import concurrent.futures
import logging
import math
import pickle
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import mean_absolute_error, mean_squared_error

warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from benchmark_static_vs_dynamic import (  # noqa: E402
    _backward_increments,
    _compute_metrics,
    _fit_best_arima_incidence,
    _safe_mape,
    _smape,
    simulate_static_sird,
)
from frozen_owid_loader import SUBMITTED_END_DATE, load_frozen_owid  # noqa: E402
from rate_constraints_ablation import (  # noqa: E402
    BETA_OBS_TOL,
    EPS,
    I_ZERO_REL_TOL,
    MIN_LATENT_COL_STD,
    PARITY_REL_TOL,
    _invert_forecast_levels,
    bounded_logit,
    simulate_sird_guarded,
)
from scipy.optimize import differential_evolution  # noqa: E402

try:
    from dynasir import DataContainer, Model
    from dynasir.core.constants import FORECASTING_LEVELS
    from dynasir.data.frequency_handlers import make_forecast_index
    from dynasir.data.preprocessing import preprocess_data
    from dynasir.models.forecasting.var import VARForecaster
    from statsmodels.tsa.ar_model import AutoReg
except ImportError as exc:  # pragma: no cover
    print("ERROR: dynasir and statsmodels are required.")
    raise SystemExit(1) from exc


REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "paper" / "companion_figures" / "rolling_origin"
VAL_CSV_PATH = OUT_DIR / "rolling_origin_validation_grid.csv"
ORIGIN_CSV_PATH = OUT_DIR / "rolling_origin_per_origin.csv"
SUMMARY_CSV_PATH = OUT_DIR / "rolling_origin_summary.csv"
HORIZON_CSV_PATH = OUT_DIR / "rolling_origin_by_horizon.csv"
PAIRED_CSV_PATH = OUT_DIR / "rolling_origin_paired_tests.csv"
FIG_PATH = OUT_DIR / "rolling_origin_evaluation.png"
LATEX_PATH = REPO_ROOT / "paper" / "generated" / "rolling_origin_metrics.tex"

BOOTSTRAP_REPS = 10000
BOOTSTRAP_SEED = 20261206
DEFAULT_MAX_LAG = 3


@dataclass(frozen=True)
class CadenceSpec:
    """Chronological 60/20/20 split and rolling-origin configuration."""

    cadence_id: str
    iso_code: str
    loader_cadence: str
    end_date: str | None
    freq: str
    w_ref: int
    recovery_lag: int
    horizon: int
    stride_steps: int
    overlap_lag_q: int
    block_boot_len: int
    train_end: str
    val_end: str
    w_grid: tuple[int, ...]
    max_lag_grid: tuple[int, ...]
    label: str
    horizon_unit: str


CADENCE_CONFIGS: dict[str, CadenceSpec] = {
    "daily_verified": CadenceSpec(
        cadence_id="daily_verified",
        iso_code="OWID_WRL",
        loader_cadence="daily_verified",
        end_date=None,
        freq="D",
        w_ref=7,
        recovery_lag=14,
        horizon=14,
        stride_steps=7,
        overlap_lag_q=1,
        block_boot_len=2,
        train_end="2022-01-02",
        val_end="2022-08-31",
        w_grid=(3, 5, 7, 10, 14),
        max_lag_grid=(1, 2, 3, 6, 12),
        label="Verified Daily (pre-PHEIC)",
        horizon_unit="d",
    ),
    "weekly_2020_2026": CadenceSpec(
        cadence_id="weekly_2020_2026",
        iso_code="OWID_WRL",
        loader_cadence="weekly_2020_2026",
        end_date=SUBMITTED_END_DATE,
        freq="W-SUN",
        w_ref=3,
        recovery_lag=2,
        horizon=4,
        stride_steps=1,
        overlap_lag_q=3,
        block_boot_len=4,
        train_end="2023-11-05",
        val_end="2025-02-09",
        w_grid=(1, 2, 3),
        max_lag_grid=(1, 2, 3, 4, 6),
        label="Native Weekly (W-SUN)",
        horizon_unit="w",
    ),
}


MODEL_SPECS: list[tuple[str, str]] = [
    ("dynasir_stick_default", "Dynamic SIRD (stick-break, default)"),
    ("dynasir_stick_tuned", "Dynamic SIRD (stick-break, val-tuned)"),
    ("dynasir_stock_default", "Dynamic SIRD (stock v1.0.0, default)"),
    ("dynasir_stock_tuned", "Dynamic SIRD (stock v1.0.0, val-tuned)"),
    ("arima", "ARIMA Incidence"),
    ("static_sird", "Static SIRD"),
    ("naive", "Naive Persistence"),
    ("linear_trend", "Linear Trend"),
]

MODEL_LABEL_MAP: dict[str, str] = dict(MODEL_SPECS)

MODEL_TEX_LABELS: dict[str, str] = {
    "dynasir_stick_default": r"Dynamic SIRD (stick-break, default)",
    "dynasir_stick_tuned": r"Dynamic SIRD (stick-break, val-tuned)",
    "dynasir_stock_default": r"Dynamic SIRD (stock \texttt{v1.0.0}, default)",
    "dynasir_stock_tuned": r"Dynamic SIRD (stock \texttt{v1.0.0}, val-tuned)",
    "arima": r"ARIMA Incidence",
    "static_sird": r"Static SIRD",
    "naive": r"Naive Persistence",
    "linear_trend": r"Linear Trend",
}

TARGET_TEX_LABELS: dict[str, str] = {
    "smooth": "Smoothed",
    "raw": "Raw OWID",
}


# ---------------------------------------------------------------------------
# Split & Origin Builders
# ---------------------------------------------------------------------------


def build_origins(
    ref_index: pd.DatetimeIndex,
    spec: CadenceSpec,
) -> tuple[list[pd.Timestamp], list[pd.Timestamp]]:
    """Build leakage-free validation and held-out test origin lists."""
    train_ts = pd.Timestamp(spec.train_end)
    val_ts = pd.Timestamp(spec.val_end)

    val_candidates = ref_index[(ref_index >= train_ts) & (ref_index <= val_ts)]
    val_origins: list[pd.Timestamp] = []
    for t0 in val_candidates[:: spec.stride_steps]:
        loc = int(ref_index.get_loc(t0))
        if loc + spec.horizon < len(ref_index) and ref_index[loc + spec.horizon] <= val_ts:
            val_origins.append(pd.Timestamp(t0))

    test_candidates = ref_index[ref_index >= val_ts]
    test_origins: list[pd.Timestamp] = []
    for t0 in test_candidates[:: spec.stride_steps]:
        loc = int(ref_index.get_loc(t0))
        if loc + spec.horizon < len(ref_index):
            test_origins.append(pd.Timestamp(t0))

    if not val_origins or not test_origins:
        raise RuntimeError(
            f"Empty origin list on {spec.cadence_id}: "
            f"val={len(val_origins)}, test={len(test_origins)}"
        )
    return val_origins, test_origins


# ---------------------------------------------------------------------------
# Causal Stage 1 Reconstruction & Stage 2 Forecasters
# ---------------------------------------------------------------------------


def reconstruct_stage1_custom(
    raw_train_df: pd.DataFrame,
    spec: CadenceSpec,
    variant: str,
    window: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run strictly causal Stage 1 compartment and latent rate reconstruction."""
    if variant not in {"stock_indep_logit", "stickbreaking_log_alpha"}:
        raise ValueError(f"Unsupported variant: {variant}")

    df = preprocess_data(raw_train_df, window=window, frequency=spec.freq).copy()
    lag = spec.recovery_lag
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
    for col in ("C", "S", "I", "R", "D"):
        df[f"d{col}"] = -df[col].diff(periods=-1)

    denom = df["S"] + df["I"]
    if variant == "stock_indep_logit":
        with np.errstate(divide="ignore", invalid="ignore"):
            a_raw = (denom * df["dC"]) / (df["S"] * df["I"])
            b_raw = df["dR"] / df["I"]
            g_raw = df["dD"] / df["I"]
        z_raw = pd.DataFrame(
            {
                "alpha": bounded_logit(a_raw.replace([np.inf, -np.inf], np.nan)),
                "beta": bounded_logit(b_raw.replace([np.inf, -np.inf], np.nan)),
                "gamma": bounded_logit(g_raw.replace([np.inf, -np.inf], np.nan)),
            },
            index=df.index,
        )
        warmup_end = raw_train_df.index[lag - 1]
        fit_df = z_raw.ffill().fillna(0.0).loc[z_raw.index > warmup_end].iloc[:-1]
    else:
        valid_i = (df["I"] > 0.0) & (df["S"] > 0.0) & (denom > 0.0)
        exit_row = (df["I"] > 0.0) & (df["I"].shift(-1) == 0.0)
        valid_rem = (df["I"] > 0.0) & ~exit_row
        with np.errstate(divide="ignore", invalid="ignore"):
            a_clean = ((denom * df["dC"]) / (df["S"] * df["I"])).where(valid_i)
            b_clean = (df["dR"] / df["I"]).where(valid_rem)
            g_clean = (df["dD"] / df["I"]).where(valid_rem)
        a_clean = a_clean.replace([np.inf, -np.inf], np.nan)
        b_clean = b_clean.replace([np.inf, -np.inf], np.nan)
        g_clean = g_clean.replace([np.inf, -np.inf], np.nan)

        b_pos = b_clean.clip(lower=0.0)
        g_pos = g_clean.clip(lower=0.0)
        rho_raw = (b_pos + g_pos).where(valid_rem)
        obs_omega_mask = valid_rem & (b_clean > BETA_OBS_TOL) & ((b_pos + g_pos) > 0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            omega_raw = (g_pos / (b_pos + g_pos)).where(obs_omega_mask)

        z_raw = pd.DataFrame(
            {
                "log_alpha": np.log(np.clip(a_clean, EPS, None)),
                "rho": bounded_logit(rho_raw),
                "omega": bounded_logit(omega_raw),
            },
            index=df.index,
        )
        warmup_end = raw_train_df.index[lag - 1]
        fit_df = z_raw.loc[z_raw.index > warmup_end].iloc[:-1].ffill(limit=lag).dropna()

    return df, fit_df


def forecast_var_from_stage1(
    df_tr: pd.DataFrame,
    fit_df: pd.DataFrame,
    spec: CadenceSpec,
    variant: str,
    max_lag: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Fit Stage 2 VAR (with constant-column fallback) and integrate SIRD forward."""
    t0 = df_tr.index[-1]
    row0 = df_tr.loc[t0]
    if variant != "stock_indep_logit" and not float(row0["I"]) > 0.0:
        raise RuntimeError(f"Degenerate forecast origin at {t0}: I(t0) = {row0['I']}")

    cols = list(fit_df.columns)
    col_std = fit_df.std(ddof=1)
    varying_cols = [c for c in cols if np.isfinite(col_std[c]) and col_std[c] >= 1e-10]
    const_cols = [c for c in cols if c not in varying_cols]

    f_idx = make_forecast_index(df_tr.index, steps=spec.horizon, frequency=spec.freq)
    eff_max_lag = min(int(max_lag), max(1, (len(fit_df) - 3) // max(1, len(varying_cols))))

    if len(varying_cols) == len(cols):
        if variant != "stock_indep_logit" and float(col_std.min()) < MIN_LATENT_COL_STD:
            raise RuntimeError(
                f"Near-constant VAR column at {t0}: min std = {float(col_std.min()):.3e}"
            )
        vf = VARForecaster(fit_df)
        vf.create_model()
        vf.fit(max_lag=eff_max_lag, ic="aic")
        selected_lag = int(getattr(vf.fitted_model, "k_ar", 0))
        lo_arr, pt_arr, hi_arr = vf.forecast_interval(steps=spec.horizon, alpha=0.05)
        lvl_map = {
            lvl: pd.DataFrame(arr, index=f_idx, columns=cols)
            for lvl, arr in zip(FORECASTING_LEVELS, (lo_arr, pt_arr, hi_arr))
        }
    elif len(varying_cols) >= 2:
        vf = VARForecaster(fit_df[varying_cols])
        vf.create_model()
        vf.fit(max_lag=eff_max_lag, ic="aic")
        selected_lag = int(getattr(vf.fitted_model, "k_ar", 0))
        lo_arr, pt_arr, hi_arr = vf.forecast_interval(steps=spec.horizon, alpha=0.05)
        pt_df = pd.DataFrame(pt_arr, index=f_idx, columns=varying_cols)
        for c in const_cols:
            pt_df[c] = float(fit_df[c].iloc[-1])
        pt_df = pt_df[cols]
        lvl_map = {"point": pt_df, "lower": pt_df, "upper": pt_df}
    elif len(varying_cols) == 1:
        vcol = varying_cols[0]
        ar_fit = AutoReg(fit_df[vcol].to_numpy(dtype=float), lags=min(eff_max_lag, 3)).fit()
        selected_lag = int(len(ar_fit.model._lags)) if hasattr(ar_fit.model, "_lags") else 1
        pred_v = np.asarray(
            ar_fit.predict(start=len(fit_df), end=len(fit_df) + spec.horizon - 1),
            dtype=float,
        )
        pt_df = pd.DataFrame({vcol: pred_v}, index=f_idx)
        for c in const_cols:
            pt_df[c] = float(fit_df[c].iloc[-1])
        pt_df = pt_df[cols]
        lvl_map = {"point": pt_df, "lower": pt_df, "upper": pt_df}
    else:
        selected_lag = 0
        pt_df = pd.DataFrame(
            {c: np.full(spec.horizon, float(fit_df[c].iloc[-1]), dtype=float) for c in cols},
            index=f_idx,
        )
        lvl_map = {"point": pt_df, "lower": pt_df, "upper": pt_df}

    a_pt, b_pt, g_pt = _invert_forecast_levels(lvl_map, "point", "point", "point", variant)
    guard = variant != "stock_indep_logit"
    _, i_pt, r_pt, d_pt = simulate_sird_guarded(
        float(row0["S"]),
        float(row0["I"]),
        float(row0["R"]),
        float(row0["D"]),
        float(row0["N"]),
        a_pt,
        b_pt,
        g_pt,
        mixing_mode="active_pool",
        guard_nonneg=guard,
    )
    c_pt = i_pt + r_pt + d_pt
    pred_inc_c = _backward_increments(c_pt, float(row0["C"]))
    pred_inc_d = _backward_increments(d_pt, float(row0["D"]))
    return c_pt, d_pt, pred_inc_c, pred_inc_d, selected_lag


def forecast_baselines_origin(
    raw_train_df: pd.DataFrame,
    spec: CadenceSpec,
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int | None]]:
    """Run all 4 baseline comparators strictly from raw observations <= t_0."""
    dc_tr = DataContainer(raw_train_df, window=spec.w_ref)
    fit_ref = dc_tr.data[["C", "D", "I", "R", "N"]].dropna()
    c_anchor = float(fit_ref["C"].iloc[-1])
    d_anchor = float(fit_ref["D"].iloc[-1])
    steps = spec.horizon

    out: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int | None]] = {}

    # 1. Naive persistence
    c_naive = np.full(steps, c_anchor, dtype=float)
    d_naive = np.full(steps, d_anchor, dtype=float)
    out["naive"] = (
        c_naive,
        d_naive,
        _backward_increments(c_naive, c_anchor),
        _backward_increments(d_naive, d_anchor),
        None,
    )

    # 2. Endpoint-anchored OLS linear trend
    x_tr = np.arange(len(fit_ref), dtype=float)
    c_slope = max(float(np.polyfit(x_tr, fit_ref["C"].to_numpy(dtype=float), deg=1)[0]), 0.0)
    d_slope = max(float(np.polyfit(x_tr, fit_ref["D"].to_numpy(dtype=float), deg=1)[0]), 0.0)
    k_arr = np.arange(1, steps + 1, dtype=float)
    c_trend = c_anchor + c_slope * k_arr
    d_trend = d_anchor + d_slope * k_arr
    out["linear_trend"] = (
        c_trend,
        d_trend,
        _backward_increments(c_trend, c_anchor),
        _backward_increments(d_trend, d_anchor),
        None,
    )

    # 3. Static SIRD (seeded DE on full training window, ODE initialized at endpoint)
    pop0 = float(fit_ref["N"].iloc[0])
    i0 = float(fit_ref["I"].iloc[0])
    r0 = float(fit_ref["R"].iloc[0])
    d0 = float(fit_ref["D"].iloc[0])
    s0 = float(pop0 - i0 - r0 - d0)
    c_obs = fit_ref["C"].to_numpy(dtype=float)
    d_obs = fit_ref["D"].to_numpy(dtype=float)

    def _de_obj(params):
        beta, gamma, mu = params
        try:
            _, i_sim, r_sim, d_sim = simulate_static_sird(
                s0, i0, r0, d0, pop0, beta, gamma, mu, len(fit_ref)
            )
            c_sim = i_sim + r_sim + d_sim
            return float(np.sum((c_sim - c_obs) ** 2) + np.sum((d_sim - d_obs) ** 2))
        except Exception:
            return 1e18

    de_res = differential_evolution(
        _de_obj,
        [(1e-4, 0.999)] * 3,
        seed=0,
        maxiter=1000,
        tol=1e-9,
        popsize=10,
        mutation=(0.5, 1.0),
        recombination=0.7,
        workers=1,
    )
    beta_fit, gamma_fit, mu_fit = de_res.x
    pop_e = float(fit_ref["N"].iloc[-1])
    i_e = float(fit_ref["I"].iloc[-1])
    r_e = float(fit_ref["R"].iloc[-1])
    d_e = float(fit_ref["D"].iloc[-1])
    s_e = float(pop_e - i_e - r_e - d_e)
    _, i_proj, r_proj, d_proj = simulate_static_sird(
        s_e, i_e, r_e, d_e, pop_e, beta_fit, gamma_fit, mu_fit, steps + 1
    )
    c_proj = i_proj + r_proj + d_proj
    c_static = c_anchor + (c_proj[1:] - c_proj[0])
    d_static = d_anchor + (d_proj[1:] - d_proj[0])
    out["static_sird"] = (
        c_static,
        d_static,
        _backward_increments(c_static, c_anchor),
        _backward_increments(d_static, d_anchor),
        None,
    )

    # 4. ARIMA incidence on smoothed training increments
    def _arima_cum(cum_series: pd.Series) -> np.ndarray:
        cum = cum_series.astype(float).to_numpy()
        inc = np.maximum(np.nan_to_num(np.diff(cum), nan=0.0, posinf=0.0, neginf=0.0), 0.0)
        fit, _, _ = _fit_best_arima_incidence(inc)
        f_inc = np.asarray(fit.forecast(steps=steps), dtype=float).reshape(-1)
        f_inc = np.maximum(np.nan_to_num(f_inc, nan=0.0, posinf=0.0, neginf=0.0), 0.0)
        return cum[-1] + np.cumsum(f_inc)

    c_arima = _arima_cum(fit_ref["C"])
    d_arima = _arima_cum(fit_ref["D"])
    out["arima"] = (
        c_arima,
        d_arima,
        _backward_increments(c_arima, c_anchor),
        _backward_increments(d_arima, d_anchor),
        None,
    )

    return out


# ---------------------------------------------------------------------------
# Pre-Test Validation Hyperparameter Selection
# ---------------------------------------------------------------------------


def run_validation_grid(
    spec: CadenceSpec,
    raw_df: pd.DataFrame,
    df_ref_full: pd.DataFrame,
    val_origins: list[pd.Timestamp],
) -> tuple[pd.DataFrame, dict[str, tuple[int, int]]]:
    """Select (window, max_lag) on pre-test validation origins scored on raw incidence."""
    ref_idx = df_ref_full.index
    raw_idx = raw_df.index

    val_rows: list[dict[str, object]] = []
    best_params: dict[str, tuple[int, int]] = {}

    for variant in ("stickbreaking_log_alpha", "stock_indep_logit"):
        grid_scores: dict[tuple[int, int], list[dict[str, float]]] = {
            (w, ml): [] for w in spec.w_grid for ml in spec.max_lag_grid
        }
        for w in spec.w_grid:
            for t0 in val_origins:
                raw_tr = raw_df.loc[raw_df.index <= t0].copy()
                df_tr, fit_df = reconstruct_stage1_custom(raw_tr, spec, variant, w)

                loc0 = int(ref_idx.get_loc(t0))
                obs_sm_c = _backward_increments(
                    df_ref_full["C"].iloc[loc0 + 1 : loc0 + 1 + spec.horizon].to_numpy(dtype=float),
                    float(df_ref_full["C"].iloc[loc0]),
                )
                obs_sm_d = _backward_increments(
                    df_ref_full["D"].iloc[loc0 + 1 : loc0 + 1 + spec.horizon].to_numpy(dtype=float),
                    float(df_ref_full["D"].iloc[loc0]),
                )

                rloc0 = int(raw_idx.get_loc(t0))
                obs_raw_c = _backward_increments(
                    raw_df["C"].iloc[rloc0 + 1 : rloc0 + 1 + spec.horizon].to_numpy(dtype=float),
                    float(raw_df["C"].iloc[rloc0]),
                )
                obs_raw_d = _backward_increments(
                    raw_df["D"].iloc[rloc0 + 1 : rloc0 + 1 + spec.horizon].to_numpy(dtype=float),
                    float(raw_df["D"].iloc[rloc0]),
                )

                for ml in spec.max_lag_grid:
                    _, _, pred_c, pred_d, sel_lag = forecast_var_from_stage1(
                        df_tr, fit_df, spec, variant, ml
                    )
                    m_raw_c = _compute_metrics(obs_raw_c, pred_c)
                    m_raw_d = _compute_metrics(obs_raw_d, pred_d)
                    m_sm_c = _compute_metrics(obs_sm_c, pred_c)
                    m_sm_d = _compute_metrics(obs_sm_d, pred_d)
                    grid_scores[(w, ml)].append(
                        {
                            "raw_smape_cases": m_raw_c["smape"],
                            "raw_smape_deaths": m_raw_d["smape"],
                            "raw_smape_mean": 0.5 * (m_raw_c["smape"] + m_raw_d["smape"]),
                            "raw_mae_cases": m_raw_c["mae"],
                            "raw_mae_deaths": m_raw_d["mae"],
                            "raw_mape_cases": m_raw_c["mape"],
                            "raw_mape_deaths": m_raw_d["mape"],
                            "smooth_smape_cases": m_sm_c["smape"],
                            "smooth_smape_deaths": m_sm_d["smape"],
                            "smooth_smape_mean": 0.5 * (m_sm_c["smape"] + m_sm_d["smape"]),
                            "smooth_mae_cases": m_sm_c["mae"],
                            "smooth_mae_deaths": m_sm_d["mae"],
                            "smooth_mape_cases": m_sm_c["mape"],
                            "smooth_mape_deaths": m_sm_d["mape"],
                            "selected_lag": float(sel_lag),
                        }
                    )

        cand_df_rows: list[dict[str, object]] = []
        for (w, ml), recs in grid_scores.items():
            rdf = pd.DataFrame(recs)
            row = {
                "cadence": spec.cadence_id,
                "variant": variant,
                "window": int(w),
                "max_lag": int(ml),
                "n_val_origins": int(len(val_origins)),
                "val_start": val_origins[0].strftime("%Y-%m-%d"),
                "val_end": val_origins[-1].strftime("%Y-%m-%d"),
                "val_mean_smape_raw": float(rdf["raw_smape_mean"].mean()),
                "val_mean_smape_raw_cases": float(rdf["raw_smape_cases"].mean()),
                "val_mean_smape_raw_deaths": float(rdf["raw_smape_deaths"].mean()),
                "val_mean_mape_raw_cases": float(rdf["raw_mape_cases"].mean()),
                "val_mean_mape_raw_deaths": float(rdf["raw_mape_deaths"].mean()),
                "val_mean_mae_raw_cases": float(rdf["raw_mae_cases"].mean()),
                "val_mean_mae_raw_deaths": float(rdf["raw_mae_deaths"].mean()),
                "val_mean_smape_smooth": float(rdf["smooth_smape_mean"].mean()),
                "val_mean_smape_smooth_cases": float(rdf["smooth_smape_cases"].mean()),
                "val_mean_smape_smooth_deaths": float(rdf["smooth_smape_deaths"].mean()),
                "val_mean_mape_smooth_cases": float(rdf["smooth_mape_cases"].mean()),
                "val_mean_mape_smooth_deaths": float(rdf["smooth_mape_deaths"].mean()),
                "val_mean_mae_smooth_cases": float(rdf["smooth_mae_cases"].mean()),
                "val_mean_mae_smooth_deaths": float(rdf["smooth_mae_deaths"].mean()),
                "is_selected": False,
                "is_default": bool(w == spec.w_ref and ml == DEFAULT_MAX_LAG),
            }
            cand_df_rows.append(row)

        cand_df = pd.DataFrame(cand_df_rows)
        # Tie-break deterministically: lowest raw validation sMAPE, then smaller max_lag,
        # then proximity to canonical w_ref.
        cand_df["_w_dist"] = (cand_df["window"] - spec.w_ref).abs()
        best_idx = cand_df.sort_values(
            by=["val_mean_smape_raw", "max_lag", "_w_dist", "window"],
            ascending=[True, True, True, True],
        ).index[0]
        sel_w = int(cand_df.loc[best_idx, "window"])
        sel_ml = int(cand_df.loc[best_idx, "max_lag"])
        best_params[variant] = (sel_w, sel_ml)

        for row in cand_df_rows:
            if row["window"] == sel_w and row["max_lag"] == sel_ml:
                row["is_selected"] = True
            val_rows.append(row)

    return pd.DataFrame(val_rows), best_params


# ---------------------------------------------------------------------------
# Held-Out Origin Worker & Parity / Causality Checks
# ---------------------------------------------------------------------------


def _score_horizon_vectors(
    obs: np.ndarray,
    pred: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return elementwise AE, APE (%), and sMAPE (%) arrays across steps 1..H."""
    obs = np.asarray(obs, dtype=float)
    pred = np.asarray(pred, dtype=float)
    ae = np.abs(obs - pred)
    ape = ae / np.maximum(np.abs(obs), 1.0) * 100.0
    denom = np.abs(obs) + np.abs(pred)
    smape = np.where(denom == 0.0, 0.0, 200.0 * ae / denom)
    return ae, ape, smape


def _evaluate_single_test_origin(task: tuple[object, ...]) -> tuple[list[dict], list[dict]]:
    """Evaluate all 8 models at one held-out origin (worker-safe, deterministic)."""
    (
        cadence_id,
        origin_idx,
        t0_str,
        raw_df,
        obs_smooth_c,
        obs_smooth_d,
        obs_raw_c,
        obs_raw_d,
        target_dates,
        best_params,
    ) = task
    spec = CADENCE_CONFIGS[str(cadence_id)]
    t0 = pd.Timestamp(t0_str)
    raw_tr = raw_df.loc[raw_df.index <= t0].copy()

    w_stick, ml_stick = best_params["stickbreaking_log_alpha"]
    w_stock, ml_stock = best_params["stock_indep_logit"]

    preds: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int | None]] = {}

    # Cache Stage 1 if default and tuned share window
    stage1_cache: dict[tuple[str, int], tuple[pd.DataFrame, pd.DataFrame]] = {}
    dynasir_configs = [
        ("dynasir_stick_default", "stickbreaking_log_alpha", spec.w_ref, DEFAULT_MAX_LAG),
        ("dynasir_stick_tuned", "stickbreaking_log_alpha", w_stick, ml_stick),
        ("dynasir_stock_default", "stock_indep_logit", spec.w_ref, DEFAULT_MAX_LAG),
        ("dynasir_stock_tuned", "stock_indep_logit", w_stock, ml_stock),
    ]
    for model_key, variant, win, ml in dynasir_configs:
        cache_key = (variant, int(win))
        if cache_key not in stage1_cache:
            stage1_cache[cache_key] = reconstruct_stage1_custom(raw_tr, spec, variant, int(win))
        df_tr, fit_df = stage1_cache[cache_key]
        preds[model_key] = forecast_var_from_stage1(df_tr, fit_df, spec, variant, int(ml))

    preds.update(forecast_baselines_origin(raw_tr, spec))

    origin_rows: list[dict] = []
    horizon_rows: list[dict] = []

    target_map = {
        "smooth": (obs_smooth_c, obs_smooth_d),
        "raw": (obs_raw_c, obs_raw_d),
    }

    for model_key, _ in MODEL_SPECS:
        c_pt, d_pt, pred_c, pred_d, sel_lag = preds[model_key]
        for target_type, (oc, od) in target_map.items():
            mc = _compute_metrics(oc, pred_c)
            md = _compute_metrics(od, pred_d)
            origin_rows.append(
                {
                    "cadence": spec.cadence_id,
                    "origin_idx": int(origin_idx),
                    "t_stop": t0_str,
                    "target_end": target_dates[-1],
                    "horizon_steps": int(spec.horizon),
                    "target_type": target_type,
                    "model_key": model_key,
                    "model_label": MODEL_LABEL_MAP[model_key],
                    "selected_var_lag": sel_lag,
                    "mae_cases": mc["mae"],
                    "rmse_cases": mc["rmse"],
                    "mape_cases": mc["mape"],
                    "smape_cases": mc["smape"],
                    "mae_deaths": md["mae"],
                    "rmse_deaths": md["rmse"],
                    "mape_deaths": md["mape"],
                    "smape_deaths": md["smape"],
                }
            )

            ae_c, ape_c, sm_c = _score_horizon_vectors(oc, pred_c)
            ae_d, ape_d, sm_d = _score_horizon_vectors(od, pred_d)
            for h_idx in range(spec.horizon):
                horizon_rows.append(
                    {
                        "cadence": spec.cadence_id,
                        "origin_idx": int(origin_idx),
                        "t_stop": t0_str,
                        "target_type": target_type,
                        "model_key": model_key,
                        "horizon_step": h_idx + 1,
                        "target_date": target_dates[h_idx],
                        "ae_cases": float(ae_c[h_idx]),
                        "ape_cases": float(ape_c[h_idx]),
                        "smape_cases": float(sm_c[h_idx]),
                        "ae_deaths": float(ae_d[h_idx]),
                        "ape_deaths": float(ape_d[h_idx]),
                        "smape_deaths": float(sm_d[h_idx]),
                    }
                )

    return origin_rows, horizon_rows


def verify_stock_parity_and_causality(
    spec: CadenceSpec,
    raw_df: pd.DataFrame,
    first_origin: pd.Timestamp,
) -> None:
    """Assert stock dynasir parity (<= 1e-10 rel diff) and zero post-origin leakage."""
    t0_str = first_origin.strftime("%Y-%m-%d")
    dc_full = DataContainer(raw_df, window=spec.w_ref)
    ref_model = Model(dc_full, stop=t0_str)
    ref_model.create_model()
    ref_model.fit_model(max_lag=DEFAULT_MAX_LAG)
    ref_model.forecast(steps=spec.horizon)
    ref_model.run_simulations(n_jobs=1)
    ref_model.generate_result()
    ref_c = ref_model.results["C"]["point|point|point"].to_numpy(dtype=float)[: spec.horizon]
    ref_d = ref_model.results["D"]["point|point|point"].to_numpy(dtype=float)[: spec.horizon]

    raw_tr = raw_df.loc[raw_df.index <= first_origin].copy()
    df_tr, fit_df = reconstruct_stage1_custom(raw_tr, spec, "stock_indep_logit", spec.w_ref)
    c_pt, d_pt, pred_c, pred_d, _ = forecast_var_from_stage1(
        df_tr, fit_df, spec, "stock_indep_logit", DEFAULT_MAX_LAG
    )
    rel_c = float(np.max(np.abs(c_pt - ref_c) / np.maximum(np.abs(ref_c), 1.0)))
    rel_d = float(np.max(np.abs(d_pt - ref_d) / np.maximum(np.abs(ref_d), 1.0)))
    if max(rel_c, rel_d) > PARITY_REL_TOL:
        raise RuntimeError(
            f"Stock dynasir parity failed on {spec.cadence_id} at {t0_str}: "
            f"rel_c={rel_c:.3e}, rel_d={rel_d:.3e}"
        )

    # 10x post-origin increment perturbation causality check
    raw_pert = raw_df.copy()
    mask_post = raw_pert.index > first_origin
    for col in ("C", "D"):
        base_val = float(raw_df.loc[first_origin, col])
        raw_pert.loc[mask_post, col] = base_val + 10.0 * (raw_df.loc[mask_post, col] - base_val)

    raw_pert_tr = raw_pert.loc[raw_pert.index <= first_origin].copy()
    for var in ("stock_indep_logit", "stickbreaking_log_alpha"):
        _, _, pc_orig, pd_orig, _ = forecast_var_from_stage1(
            *reconstruct_stage1_custom(raw_tr, spec, var, spec.w_ref),
            spec,
            var,
            DEFAULT_MAX_LAG,
        )
        _, _, pc_pert, pd_pert, _ = forecast_var_from_stage1(
            *reconstruct_stage1_custom(raw_pert_tr, spec, var, spec.w_ref),
            spec,
            var,
            DEFAULT_MAX_LAG,
        )
        if not (np.array_equal(pc_orig, pc_pert) and np.array_equal(pd_orig, pd_pert)):
            raise RuntimeError(f"Post-origin leakage detected for {var} at {t0_str}")


def _build_cadence_test_tasks(
    cad_id: str,
    spec: CadenceSpec,
    best_params: dict[str, tuple[int, int]],
) -> list[tuple[object, ...]]:
    """Build deterministic held-out evaluation tasks for a single cadence."""
    raw_df = load_frozen_owid(
        iso_code=spec.iso_code,
        cadence=spec.loader_cadence,
        end_date=spec.end_date,
        verify=True,
    )
    df_ref_full = preprocess_data(raw_df, window=spec.w_ref, frequency=spec.freq).copy()
    _, test_origins = build_origins(df_ref_full.index, spec)
    ref_idx = df_ref_full.index
    raw_idx = raw_df.index

    tasks: list[tuple[object, ...]] = []
    for o_idx, t0 in enumerate(test_origins):
        loc0 = int(ref_idx.get_loc(t0))
        rloc0 = int(raw_idx.get_loc(t0))
        t_dates = [
            d.strftime("%Y-%m-%d")
            for d in ref_idx[loc0 + 1 : loc0 + 1 + spec.horizon]
        ]
        obs_sm_c = _backward_increments(
            df_ref_full["C"].iloc[loc0 + 1 : loc0 + 1 + spec.horizon].to_numpy(dtype=float),
            float(df_ref_full["C"].iloc[loc0]),
        )
        obs_sm_d = _backward_increments(
            df_ref_full["D"].iloc[loc0 + 1 : loc0 + 1 + spec.horizon].to_numpy(dtype=float),
            float(df_ref_full["D"].iloc[loc0]),
        )
        obs_raw_c = _backward_increments(
            raw_df["C"].iloc[rloc0 + 1 : rloc0 + 1 + spec.horizon].to_numpy(dtype=float),
            float(raw_df["C"].iloc[rloc0]),
        )
        obs_raw_d = _backward_increments(
            raw_df["D"].iloc[rloc0 + 1 : rloc0 + 1 + spec.horizon].to_numpy(dtype=float),
            float(raw_df["D"].iloc[rloc0]),
        )
        tasks.append(
            (
                cad_id,
                o_idx,
                t0.strftime("%Y-%m-%d"),
                raw_df,
                obs_sm_c,
                obs_sm_d,
                obs_raw_c,
                obs_raw_d,
                t_dates,
                best_params,
            )
        )
    return tasks


def _aggregate_origin_horizon_outputs(
    all_origin_rows: list[dict],
    all_horizon_steps: list[dict],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Assemble deterministically sorted per-origin and horizon DataFrames."""
    model_rank = {k: idx for idx, (k, _) in enumerate(MODEL_SPECS)}
    per_origin_df = pd.DataFrame(all_origin_rows)
    per_origin_df["_mrank"] = per_origin_df["model_key"].map(model_rank)
    per_origin_df = (
        per_origin_df.sort_values(["cadence", "target_type", "_mrank", "origin_idx"])
        .drop(columns=["_mrank"])
        .reset_index(drop=True)
    )

    step_df = pd.DataFrame(all_horizon_steps)
    step_df["_mrank"] = step_df["model_key"].map(model_rank)
    horizon_summary = (
        step_df.groupby(
            ["cadence", "target_type", "model_key", "horizon_step", "_mrank"],
            as_index=False,
        )
        .agg(
            n_origins=("origin_idx", "count"),
            mean_mae_cases=("ae_cases", "mean"),
            median_mae_cases=("ae_cases", "median"),
            mean_mape_cases=("ape_cases", "mean"),
            mean_smape_cases=("smape_cases", "mean"),
            median_smape_cases=("smape_cases", "median"),
            mean_mae_deaths=("ae_deaths", "mean"),
            median_mae_deaths=("ae_deaths", "median"),
            mean_mape_deaths=("ape_deaths", "mean"),
            mean_smape_deaths=("smape_deaths", "mean"),
            median_smape_deaths=("smape_deaths", "median"),
        )
        .sort_values(["cadence", "target_type", "_mrank", "horizon_step"])
        .drop(columns=["_mrank"])
        .reset_index(drop=True)
    )
    return per_origin_df, horizon_summary, step_df.drop(columns=["_mrank"])


def run_heldout_rolling_benchmark(
    configs: dict[str, CadenceSpec] = CADENCE_CONFIGS,
    best_params_by_cadence: dict[str, dict[str, tuple[int, int]]] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run full pre-test validation and leak-free held-out rolling evaluation."""
    val_frames: list[pd.DataFrame] = []
    if best_params_by_cadence is None:
        best_params_by_cadence = {}

    tasks: list[tuple[object, ...]] = []
    for cad_id, spec in configs.items():
        raw_df = load_frozen_owid(
            iso_code=spec.iso_code,
            cadence=spec.loader_cadence,
            end_date=spec.end_date,
            verify=True,
        )
        df_ref_full = preprocess_data(raw_df, window=spec.w_ref, frequency=spec.freq).copy()
        val_origins, test_origins = build_origins(df_ref_full.index, spec)

        # Verify parity & causality before launching workers
        verify_stock_parity_and_causality(spec, raw_df, test_origins[0])

        if cad_id not in best_params_by_cadence:
            val_df, best_params = run_validation_grid(spec, raw_df, df_ref_full, val_origins)
            val_frames.append(val_df)
            best_params_by_cadence[cad_id] = best_params

        tasks.extend(_build_cadence_test_tasks(cad_id, spec, best_params_by_cadence[cad_id]))

    all_origin_rows: list[dict] = []
    all_horizon_steps: list[dict] = []

    with concurrent.futures.ProcessPoolExecutor(max_workers=2) as executor:
        for o_rows, h_rows in executor.map(_evaluate_single_test_origin, tasks):
            all_origin_rows.extend(o_rows)
            all_horizon_steps.extend(h_rows)

    per_origin_df, horizon_summary, step_df = _aggregate_origin_horizon_outputs(
        all_origin_rows, all_horizon_steps
    )
    val_grid_df = pd.concat(val_frames, ignore_index=True) if val_frames else pd.DataFrame()
    return val_grid_df, per_origin_df, horizon_summary, step_df


# ---------------------------------------------------------------------------
# Summary & Paired Statistical Inference
# ---------------------------------------------------------------------------


def summarize_per_origin(per_origin_df: pd.DataFrame) -> pd.DataFrame:
    """Compute across-origin mean, SD, median, Q25, Q75, and IQR for all metrics."""
    model_rank = {k: idx for idx, (k, _) in enumerate(MODEL_SPECS)}
    metrics = (
        "mae_cases",
        "rmse_cases",
        "mape_cases",
        "smape_cases",
        "mae_deaths",
        "rmse_deaths",
        "mape_deaths",
        "smape_deaths",
    )
    rows: list[dict[str, object]] = []
    for (cad, ttype, mkey), grp in per_origin_df.groupby(
        ["cadence", "target_type", "model_key"], sort=False
    ):
        row: dict[str, object] = {
            "cadence": cad,
            "target_type": ttype,
            "model_key": mkey,
            "model_label": MODEL_LABEL_MAP[mkey],
            "n_origins": int(len(grp)),
            "first_origin": str(grp["t_stop"].iloc[0]),
            "last_origin": str(grp["t_stop"].iloc[-1]),
            "_mrank": model_rank[mkey],
        }
        for m in metrics:
            vals = grp[m].to_numpy(dtype=float)
            q25 = float(np.percentile(vals, 25.0))
            q75 = float(np.percentile(vals, 75.0))
            row[f"{m}_mean"] = float(np.mean(vals))
            row[f"{m}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            row[f"{m}_median"] = float(np.median(vals))
            row[f"{m}_q25"] = q25
            row[f"{m}_q75"] = q75
            row[f"{m}_iqr"] = q75 - q25
        rows.append(row)

    out = (
        pd.DataFrame(rows)
        .sort_values(["cadence", "target_type", "_mrank"])
        .drop(columns=["_mrank"])
        .reset_index(drop=True)
    )
    return out


def moving_block_bootstrap_ci(
    diff: np.ndarray,
    block_len: int,
    n_boot: int = BOOTSTRAP_REPS,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[float, float]:
    """Compute moving-block bootstrap 95% confidence interval for mean(diff)."""
    arr = np.asarray(diff, dtype=float)
    m = len(arr)
    if m == 0:
        return np.nan, np.nan
    b = max(1, min(int(block_len), m))
    n_blocks = int(math.ceil(m / b))
    max_start = m - b + 1
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, max_start, size=(n_boot, n_blocks))
    offsets = np.arange(b)
    idx = (starts[:, :, None] + offsets[None, None, :]).reshape(n_boot, -1)[:, :m]
    boots = arr[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(lo), float(hi)


def bartlett_hac_dm_test(diff: np.ndarray, lag_q: int) -> tuple[float, float]:
    """Harvey-Leybourne-Newbold modified Diebold-Mariano test with Bartlett HAC."""
    arr = np.asarray(diff, dtype=float)
    m = len(arr)
    if m < 3:
        return 0.0, 1.0
    d_bar = float(np.mean(arr))
    u = arr - d_bar
    gamma_0 = float(np.dot(u, u) / m)
    q = max(0, min(int(lag_q), m - 2))
    v_hac = gamma_0
    for k in range(1, q + 1):
        gamma_k = float(np.dot(u[k:], u[: m - k]) / m)
        weight = 1.0 - float(k) / float(q + 1)
        v_hac += 2.0 * weight * gamma_k
    if v_hac <= 1e-18:
        v_hac = gamma_0
    if v_hac <= 1e-18:
        return 0.0, 1.0

    dm_raw = d_bar / math.sqrt(v_hac / m)
    h_eff = q + 1
    hln_num = max(m + 1 - 2 * h_eff + (h_eff * (h_eff - 1)) / float(m), 1e-12)
    hln_scale = math.sqrt(hln_num / float(m))
    dm_stat = float(hln_scale * dm_raw)
    p_val = float(2.0 * stats.t.sf(abs(dm_stat), df=m - 1))
    return dm_stat, p_val


def safe_wilcoxon(diff: np.ndarray) -> tuple[float, float]:
    """Two-sided Wilcoxon signed-rank test handling zero differences safely."""
    arr = np.asarray(diff, dtype=float)
    if len(arr) == 0 or np.allclose(arr, 0.0, rtol=0.0, atol=1e-15):
        return 0.0, 1.0
    res = stats.wilcoxon(arr, zero_method="wilcox", alternative="two-sided")
    return float(res.statistic), float(res.pvalue)


PAIRED_COMPARISONS: list[tuple[str, str]] = [
    ("dynasir_stick_default", "arima"),
    ("dynasir_stick_default", "static_sird"),
    ("dynasir_stick_default", "naive"),
    ("dynasir_stick_default", "linear_trend"),
    ("dynasir_stick_default", "dynasir_stock_default"),
    ("dynasir_stick_tuned", "dynasir_stick_default"),
    ("dynasir_stick_tuned", "arima"),
    ("dynasir_stick_tuned", "static_sird"),
    ("dynasir_stick_tuned", "naive"),
    ("dynasir_stock_default", "arima"),
    ("dynasir_stock_default", "static_sird"),
    ("dynasir_stock_default", "naive"),
    ("dynasir_stock_default", "linear_trend"),
]


def compute_paired_tests(per_origin_df: pd.DataFrame) -> pd.DataFrame:
    """Compute paired differences (comparator - ref), CIs, Wilcoxon, and HAC-DM."""
    rows: list[dict[str, object]] = []
    metrics = ("smape_cases", "smape_deaths", "mae_cases", "mae_deaths")

    for cad_id, spec in CADENCE_CONFIGS.items():
        for target_type in ("smooth", "raw"):
            sub = per_origin_df[
                (per_origin_df["cadence"] == cad_id)
                & (per_origin_df["target_type"] == target_type)
            ]
            by_model = {
                mkey: grp.sort_values("origin_idx").reset_index(drop=True)
                for mkey, grp in sub.groupby("model_key")
            }
            for ref_key, comp_key in PAIRED_COMPARISONS:
                ref_df = by_model[ref_key]
                comp_df = by_model[comp_key]
                if not np.array_equal(
                    ref_df["origin_idx"].to_numpy(), comp_df["origin_idx"].to_numpy()
                ):
                    raise RuntimeError("Misaligned origin indices in paired comparison")
                for metric in metrics:
                    diff = (
                        comp_df[metric].to_numpy(dtype=float)
                        - ref_df[metric].to_numpy(dtype=float)
                    )
                    ci_lo, ci_hi = moving_block_bootstrap_ci(
                        diff, block_len=spec.block_boot_len
                    )
                    w_stat, w_p = safe_wilcoxon(diff)
                    dm_stat, dm_p = bartlett_hac_dm_test(diff, lag_q=spec.overlap_lag_q)
                    rows.append(
                        {
                            "cadence": cad_id,
                            "target_type": target_type,
                            "ref_model": ref_key,
                            "comp_model": comp_key,
                            "metric": metric,
                            "n_origins": int(len(diff)),
                            "mean_diff": float(np.mean(diff)),
                            "median_diff": float(np.median(diff)),
                            "ci95_lo": ci_lo,
                            "ci95_hi": ci_hi,
                            "win_rate_pct": float(np.mean(diff > 0.0) * 100.0),
                            "wilcoxon_stat": w_stat,
                            "wilcoxon_p": w_p,
                            "dm_stat": dm_stat,
                            "dm_p": dm_p,
                        }
                    )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Visualization & LaTeX Export
# ---------------------------------------------------------------------------


def plot_rolling_origin_evaluation(
    per_origin_df: pd.DataFrame,
    horizon_df: pd.DataFrame,
    out_path: Path = FIG_PATH,
) -> None:
    """Render 2x2 Supplementary Fig. S9 covering horizon curves and origin distributions."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.5))
    fig.suptitle(
        "Dual-Cadence Leak-Free Rolling-Origin Evaluation Across Held-Out Horizons",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    curve_cfg = [
        ("dynasir_stick_tuned", "Stick-break (val-tuned)", "#1D4ED8", "-", "o"),
        ("dynasir_stick_default", "Stick-break (default)", "#0284C7", "--", "s"),
        ("dynasir_stock_default", "Stock dynasir (default)", "#059669", "-.", "^"),
        ("arima", "ARIMA Incidence", "#D97706", ":", "D"),
        ("static_sird", "Static SIRD", "#7C3AED", "-", "v"),
        ("naive", "Naive Persistence", "#64748B", "--", "x"),
    ]

    # Panel (a): Daily Verified Horizon Curve (Cases solid vs Deaths faded/annotated or two lines per panel -> clean Cases/Deaths mean)
    ax_a = axes[0, 0]
    d_hz = horizon_df[
        (horizon_df["cadence"] == "daily_verified") & (horizon_df["target_type"] == "smooth")
    ]
    for mkey, lbl, col, ls, mk in curve_cfg:
        sub = d_hz[d_hz["model_key"] == mkey].sort_values("horizon_step")
        mean_sm = 0.5 * (sub["mean_smape_cases"].to_numpy() + sub["mean_smape_deaths"].to_numpy())
        ax_a.plot(
            sub["horizon_step"],
            mean_sm,
            color=col,
            linestyle=ls,
            marker=mk,
            markersize=4.5,
            linewidth=2.0,
            label=lbl,
        )
    ax_a.set_title("(a) Verified Daily (33 origins): Mean Incident sMAPE by Horizon", fontsize=11.5, fontweight="bold")
    ax_a.set_xlabel("Forecast horizon h (days)", fontsize=10.5)
    ax_a.set_ylabel("Mean Case/Death sMAPE (%)", fontsize=10.5)
    ax_a.set_xticks(range(1, 15))
    ax_a.set_ylim(0, 210)
    ax_a.grid(True, alpha=0.3)
    ax_a.legend(loc="upper left", fontsize=8.3, ncol=2)

    # Panel (b): Native Weekly Horizon Curve (both smoothed and raw OWID annotated cleanly)
    ax_b = axes[0, 1]
    w_hz_sm = horizon_df[
        (horizon_df["cadence"] == "weekly_2020_2026") & (horizon_df["target_type"] == "smooth")
    ]
    w_hz_rw = horizon_df[
        (horizon_df["cadence"] == "weekly_2020_2026") & (horizon_df["target_type"] == "raw")
    ]
    for mkey, lbl, col, ls, mk in curve_cfg:
        sub_s = w_hz_sm[w_hz_sm["model_key"] == mkey].sort_values("horizon_step")
        sm_mean = 0.5 * (sub_s["mean_smape_cases"].to_numpy() + sub_s["mean_smape_deaths"].to_numpy())
        ax_b.plot(
            sub_s["horizon_step"],
            sm_mean,
            color=col,
            linestyle=ls,
            marker=mk,
            markersize=5.5,
            linewidth=2.0,
            label=f"{lbl} (smooth)",
        )
    # Overlay stick-break tuned raw target for reference
    sub_rw_tuned = w_hz_rw[w_hz_rw["model_key"] == "dynasir_stick_tuned"].sort_values("horizon_step")
    rw_mean = 0.5 * (sub_rw_tuned["mean_smape_cases"].to_numpy() + sub_rw_tuned["mean_smape_deaths"].to_numpy())
    ax_b.plot(
        sub_rw_tuned["horizon_step"],
        rw_mean,
        color="#1E3A8A",
        linestyle=":",
        marker="*",
        markersize=7.0,
        linewidth=2.0,
        label="Stick-break (val-tuned, raw target)",
    )
    ax_b.set_title("(b) Native Weekly (63 origins): Mean Incident sMAPE by Horizon", fontsize=11.5, fontweight="bold")
    ax_b.set_xlabel("Forecast horizon h (weeks)", fontsize=10.5)
    ax_b.set_ylabel("Mean Case/Death sMAPE (%)", fontsize=10.5)
    ax_b.set_xticks([1, 2, 3, 4])
    ax_b.set_ylim(0, 210)
    ax_b.grid(True, alpha=0.3)
    ax_b.legend(loc="upper left", fontsize=8.0, ncol=1)

    box_order = [
        ("dynasir_stick_tuned", "Stick\n(tuned)", "#93C5FD"),
        ("dynasir_stick_default", "Stick\n(def.)", "#BAE6FD"),
        ("dynasir_stock_default", "Stock\n(def.)", "#A7F3D0"),
        ("dynasir_stock_tuned", "Stock\n(tuned)", "#D1FAE5"),
        ("arima", "ARIMA", "#FDE68A"),
        ("static_sird", "Static\nSIRD", "#DDD6FE"),
        ("linear_trend", "Linear\nTrend", "#FECACA"),
    ]

    def _draw_boxpanel(ax, sub_df: pd.DataFrame, title: str) -> None:
        positions = np.arange(len(box_order))
        w_off = 0.18
        data_c = [
            sub_df.loc[sub_df["model_key"] == k, "smape_cases"].to_numpy(dtype=float)
            for k, _, _ in box_order
        ]
        data_d = [
            sub_df.loc[sub_df["model_key"] == k, "smape_deaths"].to_numpy(dtype=float)
            for k, _, _ in box_order
        ]
        bp_c = ax.boxplot(
            data_c,
            positions=positions - w_off,
            widths=0.32,
            patch_artist=True,
            showfliers=True,
            flierprops={"marker": ".", "markersize": 3.5, "alpha": 0.55},
        )
        bp_d = ax.boxplot(
            data_d,
            positions=positions + w_off,
            widths=0.32,
            patch_artist=True,
            showfliers=True,
            flierprops={"marker": ".", "markersize": 3.5, "alpha": 0.55},
        )
        for patch in bp_c["boxes"]:
            patch.set_facecolor("#2563EB")
            patch.set_alpha(0.65)
        for patch in bp_d["boxes"]:
            patch.set_facecolor("#DC2626")
            patch.set_alpha(0.60)
        for med in bp_c["medians"] + bp_d["medians"]:
            med.set_color("#0F172A")
            med.set_linewidth(1.5)

        ax.axhline(200.0, color="#64748B", linestyle="--", linewidth=1.1, label="Naive Persistence (200%)")
        ax.set_xticks(positions)
        ax.set_xticklabels([lbl for _, lbl, _ in box_order], fontsize=8.8)
        ax.set_ylim(-4, 212)
        ax.set_ylabel("Origin-level incident sMAPE (%)", fontsize=10.5)
        ax.set_title(title, fontsize=11.5, fontweight="bold")
        ax.grid(True, axis="y", alpha=0.3)

        from matplotlib.patches import Patch

        handles = [
            Patch(facecolor="#2563EB", alpha=0.65, label="New Cases sMAPE"),
            Patch(facecolor="#DC2626", alpha=0.60, label="New Deaths sMAPE"),
            ax.lines[-1],
        ]
        ax.legend(handles=handles, loc="upper left", fontsize=8.5)

    # Panel (c): Verified Daily origin distribution (smoothed target)
    _draw_boxpanel(
        axes[1, 0],
        per_origin_df[
            (per_origin_df["cadence"] == "daily_verified")
            & (per_origin_df["target_type"] == "smooth")
        ],
        "(c) Verified Daily Origin Distribution (33 origins, Smoothed Target)",
    )

    # Panel (d): Native Weekly origin distribution (raw OWID target)
    _draw_boxpanel(
        axes[1, 1],
        per_origin_df[
            (per_origin_df["cadence"] == "weekly_2020_2026")
            & (per_origin_df["target_type"] == "raw")
        ],
        "(d) Native Weekly Origin Distribution (63 origins, Raw OWID Target)",
    )

    plt.tight_layout(rect=[0, 0.01, 1, 0.95])
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _fmt_num(val: float, decimals: int = 1) -> str:
    v = float(val)
    if abs(v) >= 1000.0 and decimals == 1:
        return f"{int(round(v)):,}"
    if abs(v) >= 1000.0:
        return f"{v:,.{decimals}f}"
    return f"{v:.{decimals}f}"


def _fmt_p(p: float) -> str:
    pv = float(p)
    if pv < 0.001:
        return "$< 0.001$"
    return f"{pv:.3f}"


def _fmt_p_prose(p: float) -> str:
    pv = float(p)
    if pv < 0.001:
        return "$p < 0.001$"
    return f"$p = {pv:.3f}$"


def render_rolling_origin_latex(
    val_grid_df: pd.DataFrame,
    per_origin_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    horizon_df: pd.DataFrame,
    paired_df: pd.DataFrame,
) -> str:
    """Render deterministic LaTeX macros and tables from rolling-origin CSVs."""
    sum_idx = summary_df.set_index(["cadence", "target_type", "model_key"])
    pair_idx = paired_df.set_index(["cadence", "target_type", "ref_model", "comp_model", "metric"])
    hz_idx = horizon_df.set_index(["cadence", "target_type", "model_key", "horizon_step"])

    lines: list[str] = [
        "% Auto-generated by src/scripts/rolling_origin_benchmark.py; do not edit manually.",
    ]

    # Split metadata macros
    for cad_id, prefix in (("daily_verified", "Daily"), ("weekly_2020_2026", "Weekly")):
        spec = CADENCE_CONFIGS[cad_id]
        v_sub = val_grid_df[val_grid_df["cadence"] == cad_id]
        t_sub = summary_df[(summary_df["cadence"] == cad_id) & (summary_df["target_type"] == "smooth")]
        n_val = int(v_sub["n_val_origins"].iloc[0])
        n_test = int(t_sub["n_origins"].iloc[0])
        lines.extend(
            [
                f"\\newcommand{{\\Roll{prefix}ValOrigins}}{{{n_val}}}",
                f"\\newcommand{{\\Roll{prefix}TestOrigins}}{{{n_test}}}",
                f"\\newcommand{{\\Roll{prefix}HorizonSteps}}{{{spec.horizon}}}",
                f"\\newcommand{{\\Roll{prefix}TotalSteps}}{{{n_test * spec.horizon}}}",
                f"\\newcommand{{\\Roll{prefix}ValFirstOrigin}}{{{v_sub['val_start'].iloc[0]}}}",
                f"\\newcommand{{\\Roll{prefix}ValLastOrigin}}{{{v_sub['val_end'].iloc[0]}}}",
                f"\\newcommand{{\\Roll{prefix}TestFirstOrigin}}{{{t_sub['first_origin'].iloc[0]}}}",
                f"\\newcommand{{\\Roll{prefix}TestLastOrigin}}{{{t_sub['last_origin'].iloc[0]}}}",
            ]
        )
        for variant, vtag in (("stickbreaking_log_alpha", "Stick"), ("stock_indep_logit", "Stock")):
            sel_row = v_sub[(v_sub["variant"] == variant) & (v_sub["is_selected"].astype(bool))].iloc[0]
            def_row = v_sub[(v_sub["variant"] == variant) & (v_sub["is_default"].astype(bool))].iloc[0]
            lines.extend(
                [
                    f"\\newcommand{{\\Roll{prefix}{vtag}TunedW}}{{{int(sel_row['window'])}}}",
                    f"\\newcommand{{\\Roll{prefix}{vtag}TunedLag}}{{{int(sel_row['max_lag'])}}}",
                    f"\\newcommand{{\\Roll{prefix}{vtag}TunedValRawSMAPE}}{{{float(sel_row['val_mean_smape_raw']):.1f}}}",
                    f"\\newcommand{{\\Roll{prefix}{vtag}TunedValSmSMAPE}}{{{float(sel_row['val_mean_smape_smooth']):.1f}}}",
                    f"\\newcommand{{\\Roll{prefix}{vtag}DefValRawSMAPE}}{{{float(def_row['val_mean_smape_raw']):.1f}}}",
                    f"\\newcommand{{\\Roll{prefix}{vtag}DefValSmSMAPE}}{{{float(def_row['val_mean_smape_smooth']):.1f}}}",
                ]
            )

    # Summary macros for prose across cadences & targets
    model_short_tags = {
        "dynasir_stick_default": "StickDef",
        "dynasir_stick_tuned": "StickTuned",
        "dynasir_stock_default": "StockDef",
        "dynasir_stock_tuned": "StockTuned",
        "arima": "Arima",
        "static_sird": "Static",
        "naive": "Naive",
        "linear_trend": "Trend",
    }
    for cad_id, ctag in (("daily_verified", "Daily"), ("weekly_2020_2026", "Weekly")):
        for ttype, ttag in (("smooth", "Smooth"), ("raw", "Raw")):
            for mkey, mtag in model_short_tags.items():
                r = sum_idx.loc[(cad_id, ttype, mkey)]
                base = f"Roll{ctag}{ttag}{mtag}"
                for metric, mname in (
                    ("mae_cases", "CaseMAE"),
                    ("mape_cases", "CaseMAPE"),
                    ("smape_cases", "CaseSMAPE"),
                    ("mae_deaths", "DeathMAE"),
                    ("mape_deaths", "DeathMAPE"),
                    ("smape_deaths", "DeathSMAPE"),
                ):
                    lines.append(f"\\newcommand{{\\{base}{mname}Mean}}{{{_fmt_num(r[f'{metric}_mean'], 1)}}}")
                    lines.append(f"\\newcommand{{\\{base}{mname}Med}}{{{_fmt_num(r[f'{metric}_median'], 1)}}}")
                    lines.append(f"\\newcommand{{\\{base}{mname}IQR}}{{{_fmt_num(r[f'{metric}_iqr'], 1)}}}")
                    lines.append(f"\\newcommand{{\\{base}{mname}SD}}{{{_fmt_num(r[f'{metric}_std'], 1)}}}")

    # Horizon step headline macros (h=1 and h=H)
    for cad_id, ctag, h_last in (("daily_verified", "Daily", 14), ("weekly_2020_2026", "Weekly", 4)):
        for ttype, ttag in (("smooth", "Smooth"), ("raw", "Raw")):
            for mkey, mtag in (
                ("dynasir_stick_default", "StickDef"),
                ("dynasir_stick_tuned", "StickTuned"),
                ("dynasir_stock_default", "StockDef"),
                ("arima", "Arima"),
            ):
                r1 = hz_idx.loc[(cad_id, ttype, mkey, 1)]
                rl = hz_idx.loc[(cad_id, ttype, mkey, h_last)]
                lines.append(f"\\newcommand{{\\Roll{ctag}{ttag}{mtag}HzOneCaseSMAPE}}{{{float(r1['mean_smape_cases']):.1f}}}")
                lines.append(f"\\newcommand{{\\Roll{ctag}{ttag}{mtag}HzOneDeathSMAPE}}{{{float(r1['mean_smape_deaths']):.1f}}}")
                lines.append(f"\\newcommand{{\\Roll{ctag}{ttag}{mtag}HzLastCaseSMAPE}}{{{float(rl['mean_smape_cases']):.1f}}}")
                lines.append(f"\\newcommand{{\\Roll{ctag}{ttag}{mtag}HzLastDeathSMAPE}}{{{float(rl['mean_smape_deaths']):.1f}}}")

    # Paired test prose macros
    comp_tags = {
        "arima": "Arima",
        "static_sird": "Static",
        "naive": "Naive",
        "linear_trend": "Trend",
        "dynasir_stock_default": "StockDef",
        "dynasir_stick_default": "StickDef",
    }
    for cad_id, ctag in (("daily_verified", "Daily"), ("weekly_2020_2026", "Weekly")):
        for ttype, ttag in (("smooth", "Smooth"), ("raw", "Raw")):
            for ref_key, rtag in (
                ("dynasir_stick_default", "StickDef"),
                ("dynasir_stick_tuned", "StickTuned"),
                ("dynasir_stock_default", "StockDef"),
            ):
                for comp_key, cmtag in comp_tags.items():
                    if (cad_id, ttype, ref_key, comp_key, "smape_cases") not in pair_idx.index:
                        continue
                    for metric, mname in (("smape_cases", "CaseSMAPE"), ("smape_deaths", "DeathSMAPE")):
                        pr = pair_idx.loc[(cad_id, ttype, ref_key, comp_key, metric)]
                        pbase = f"Roll{ctag}{ttag}{rtag}Vs{cmtag}{mname}"
                        lines.append(f"\\newcommand{{\\{pbase}Win}}{{{float(pr['win_rate_pct']):.1f}}}")
                        lines.append(f"\\newcommand{{\\{pbase}Diff}}{{{float(pr['mean_diff']):.1f}}}")
                        lines.append(f"\\newcommand{{\\{pbase}WilcoxP}}{{{_fmt_p_prose(pr['wilcoxon_p'])}}}")
                        lines.append(f"\\newcommand{{\\{pbase}DmP}}{{{_fmt_p_prose(pr['dm_p'])}}}")

    # ------------------------------------------------------------------
    # Table 2 (main manuscript): Verified Daily (Smoothed) + Native Weekly (Smoothed) + Native Weekly (Raw)
    # ------------------------------------------------------------------
    main_panels = [
        (
            "daily_verified",
            "smooth",
            r"Verified Pre-PHEIC Daily (33 origins, 2022-08-31 to 2023-04-12; $h = 1\text{--}14$\,d; causal $w=7$ target)",
        ),
        (
            "weekly_2020_2026",
            "smooth",
            r"Native \texttt{W-SUN} Weekly (63 origins, 2025-02-09 to 2026-04-19; $h = 1\text{--}4$\,w; causal $w=3$ target)",
        ),
        (
            "weekly_2020_2026",
            "raw",
            r"Native \texttt{W-SUN} Weekly (63 origins, 2025-02-09 to 2026-04-19; $h = 1\text{--}4$\,w; raw OWID target)",
        ),
    ]
    main_models = [
        "dynasir_stick_tuned",
        "dynasir_stick_default",
        "dynasir_stock_default",
        "arima",
        "static_sird",
        "naive",
        "linear_trend",
    ]
    main_rows: list[str] = []
    for p_idx, (cad_id, ttype, p_title) in enumerate(main_panels):
        if p_idx > 0:
            main_rows.append(r"\midrule")
        main_rows.append(f"\\multicolumn{{5}}{{l}}{{\\textbf{{{p_title}}}}} \\\\")
        panel_rows = [sum_idx.loc[(cad_id, ttype, mk)] for mk in main_models]
        best_c_mae = min(float(r["mae_cases_mean"]) for r in panel_rows)
        best_c_sm = min(float(r["smape_cases_mean"]) for r in panel_rows)
        best_d_mae = min(float(r["mae_deaths_mean"]) for r in panel_rows)
        best_d_sm = min(float(r["smape_deaths_mean"]) for r in panel_rows)

        for mk in main_models:
            r = sum_idx.loc[(cad_id, ttype, mk)]
            c_mae_m = _fmt_num(r["mae_cases_mean"], 1)
            c_mae_med = _fmt_num(r["mae_cases_median"], 1)
            c_sm_m = f"{float(r['smape_cases_mean']):.1f}"
            c_sm_med = f"{float(r['smape_cases_median']):.1f}"
            d_mae_m = _fmt_num(r["mae_deaths_mean"], 1)
            d_mae_med = _fmt_num(r["mae_deaths_median"], 1)
            d_sm_m = f"{float(r['smape_deaths_mean']):.1f}"
            d_sm_med = f"{float(r['smape_deaths_median']):.1f}"

            if float(r["mae_cases_mean"]) <= best_c_mae + 1e-12:
                c_mae_m = f"\\textbf{{{c_mae_m}}}"
            if float(r["smape_cases_mean"]) <= best_c_sm + 1e-12:
                c_sm_m = f"\\textbf{{{c_sm_m}}}"
            if float(r["mae_deaths_mean"]) <= best_d_mae + 1e-12:
                d_mae_m = f"\\textbf{{{d_mae_m}}}"
            if float(r["smape_deaths_mean"]) <= best_d_sm + 1e-12:
                d_sm_m = f"\\textbf{{{d_sm_m}}}"

            main_rows.append(
                f"{MODEL_TEX_LABELS[mk]} & "
                f"{c_mae_m} ({c_mae_med}) & "
                f"{c_sm_m} ({c_sm_med}) & "
                f"{d_mae_m} ({d_mae_med}) & "
                f"{d_sm_m} ({d_sm_med}) \\\\"
            )
    lines.append(f"\\newcommand{{\\RollingOriginMainTableRows}}{{{chr(10).join(main_rows)}}}")

    # ------------------------------------------------------------------
    # Supplementary Table S10(a): Pre-test validation hyperparameter summary
    # ------------------------------------------------------------------
    val_rows_tex: list[str] = []
    for cad_id in ("daily_verified", "weekly_2020_2026"):
        spec = CADENCE_CONFIGS[cad_id]
        v_sub = val_grid_df[val_grid_df["cadence"] == cad_id]
        for variant, vlabel in (
            ("stickbreaking_log_alpha", r"Stick-break ($\log\alpha$)"),
            ("stock_indep_logit", r"Stock \texttt{dynasir} (\texttt{v1.0.0})"),
        ):
            def_r = v_sub[(v_sub["variant"] == variant) & (v_sub["is_default"].astype(bool))].iloc[0]
            sel_r = v_sub[(v_sub["variant"] == variant) & (v_sub["is_selected"].astype(bool))].iloc[0]
            val_rows_tex.append(
                f"{spec.label} & {vlabel} & "
                f"$(w={int(def_r['window'])},\\;\\ell={int(def_r['max_lag'])})$ & "
                f"{float(def_r['val_mean_smape_raw']):.1f} & {float(def_r['val_mean_smape_smooth']):.1f} & "
                f"$(w^*={int(sel_r['window'])},\\;\\ell^*={int(sel_r['max_lag'])})$ & "
                f"{float(sel_r['val_mean_smape_raw']):.1f} & {float(sel_r['val_mean_smape_smooth']):.1f} \\\\"
            )
    lines.append(f"\\newcommand{{\\RollingOriginValSummaryRows}}{{{chr(10).join(val_rows_tex)}}}")

    # ------------------------------------------------------------------
    # Supplementary Table S10(b)-(c): Complete across-origin summary
    # ------------------------------------------------------------------
    def _full_summary_rows(cad_id: str) -> str:
        out_r: list[str] = []
        for idx_t, ttype in enumerate(("smooth", "raw")):
            if idx_t > 0:
                out_r.append(r"\midrule")
            for mkey, _ in MODEL_SPECS:
                r = sum_idx.loc[(cad_id, ttype, mkey)]
                out_r.append(
                    f"{TARGET_TEX_LABELS[ttype]} & {MODEL_TEX_LABELS[mkey]} & "
                    f"{_fmt_num(r['mae_cases_mean'], 1)} ({_fmt_num(r['mae_cases_median'], 1)}) & "
                    f"{_fmt_num(r['mape_cases_mean'], 1)} & "
                    f"{float(r['smape_cases_mean']):.1f} $\\pm$ {float(r['smape_cases_std']):.1f} & "
                    f"{float(r['smape_cases_median']):.1f} [{float(r['smape_cases_iqr']):.1f}] & "
                    f"{_fmt_num(r['mae_deaths_mean'], 1)} ({_fmt_num(r['mae_deaths_median'], 1)}) & "
                    f"{_fmt_num(r['mape_deaths_mean'], 1)} & "
                    f"{float(r['smape_deaths_mean']):.1f} $\\pm$ {float(r['smape_deaths_std']):.1f} & "
                    f"{float(r['smape_deaths_median']):.1f} [{float(r['smape_deaths_iqr']):.1f}] \\\\"
                )
        return "\n".join(out_r)

    lines.append(f"\\newcommand{{\\RollingOriginDailyFullRows}}{{{_full_summary_rows('daily_verified')}}}")
    lines.append(f"\\newcommand{{\\RollingOriginWeeklyFullRows}}{{{_full_summary_rows('weekly_2020_2026')}}}")

    # ------------------------------------------------------------------
    # Supplementary Table S11(a): Horizon-by-horizon summary
    # ------------------------------------------------------------------
    hz_models = [
        ("dynasir_stick_tuned", "Stick-break (tuned)"),
        ("dynasir_stick_default", "Stick-break (default)"),
        ("dynasir_stock_default", r"Stock \texttt{v1.0.0} (default)"),
        ("arima", "ARIMA Incidence"),
        ("static_sird", "Static SIRD"),
    ]
    hz_rows_tex: list[str] = []
    for c_idx, (cad_id, ttype, h_list, c_lbl) in enumerate(
        [
            ("daily_verified", "smooth", [1, 3, 7, 10, 14], "Verified Daily (smoothed)"),
            ("weekly_2020_2026", "smooth", [1, 2, 3, 4], "Native Weekly (smoothed)"),
            ("weekly_2020_2026", "raw", [1, 2, 3, 4], "Native Weekly (raw OWID)"),
        ]
    ):
        if c_idx > 0:
            hz_rows_tex.append(r"\midrule")
        for mkey, mlbl in hz_models:
            cells = [c_lbl, mlbl]
            for h_step in h_list:
                hr = hz_idx.loc[(cad_id, ttype, mkey, h_step)]
                cells.append(f"{float(hr['mean_smape_cases']):.1f} / {float(hr['mean_smape_deaths']):.1f}")
            if len(h_list) < 5:
                cells.append("--")
            hz_rows_tex.append(" & ".join(cells) + r" \\")
    lines.append(f"\\newcommand{{\\RollingOriginHorizonSummaryRows}}{{{chr(10).join(hz_rows_tex)}}}")

    # ------------------------------------------------------------------
    # Supplementary Table S11(b): Paired across-origin comparisons
    # ------------------------------------------------------------------
    pair_specs = [
        ("daily_verified", "smooth", "dynasir_stick_default", "arima"),
        ("daily_verified", "smooth", "dynasir_stick_default", "static_sird"),
        ("daily_verified", "smooth", "dynasir_stick_default", "naive"),
        ("daily_verified", "smooth", "dynasir_stick_default", "linear_trend"),
        ("daily_verified", "smooth", "dynasir_stick_default", "dynasir_stock_default"),
        ("daily_verified", "smooth", "dynasir_stick_tuned", "dynasir_stick_default"),
        ("weekly_2020_2026", "smooth", "dynasir_stick_default", "arima"),
        ("weekly_2020_2026", "smooth", "dynasir_stick_default", "static_sird"),
        ("weekly_2020_2026", "smooth", "dynasir_stick_default", "naive"),
        ("weekly_2020_2026", "smooth", "dynasir_stick_default", "dynasir_stock_default"),
        ("weekly_2020_2026", "smooth", "dynasir_stick_tuned", "dynasir_stick_default"),
        ("weekly_2020_2026", "raw", "dynasir_stick_default", "arima"),
        ("weekly_2020_2026", "raw", "dynasir_stick_default", "static_sird"),
        ("weekly_2020_2026", "raw", "dynasir_stick_default", "naive"),
        ("weekly_2020_2026", "raw", "dynasir_stick_default", "dynasir_stock_default"),
        ("weekly_2020_2026", "raw", "dynasir_stick_tuned", "dynasir_stick_default"),
    ]
    short_m = {
        "dynasir_stick_default": "Stick (def.)",
        "dynasir_stick_tuned": "Stick (tuned)",
        "dynasir_stock_default": "Stock (def.)",
        "arima": "ARIMA",
        "static_sird": "Static SIRD",
        "naive": "Naive",
        "linear_trend": "Linear Trend",
    }
    short_cad = {"daily_verified": "Daily (sm.)", "weekly_2020_2026": "Weekly"}
    pair_rows_tex: list[str] = []
    prev_grp = None
    for cad_id, ttype, ref_k, comp_k in pair_specs:
        grp_id = (cad_id, ttype)
        if prev_grp is not None and grp_id != prev_grp:
            pair_rows_tex.append(r"\midrule")
        prev_grp = grp_id
        cad_lbl = "Daily (sm.)" if cad_id == "daily_verified" else f"Weekly ({'sm.' if ttype == 'smooth' else 'raw'})"
        for metric, out_lbl in (("smape_cases", "Cases sMAPE"), ("smape_deaths", "Deaths sMAPE")):
            pr = pair_idx.loc[(cad_id, ttype, ref_k, comp_k, metric)]
            pair_rows_tex.append(
                f"{cad_lbl} & {short_m[comp_k]} vs.\\ {short_m[ref_k]} & {out_lbl} & "
                f"{float(pr['mean_diff']):.1f} & "
                f"[{float(pr['ci95_lo']):.1f}, {float(pr['ci95_hi']):.1f}] & "
                f"{float(pr['win_rate_pct']):.1f} & "
                f"{_fmt_p(pr['wilcoxon_p'])} & "
                f"{float(pr['dm_stat']):.2f} & "
                f"{_fmt_p(pr['dm_p'])} \\\\"
            )
    lines.append(f"\\newcommand{{\\RollingOriginPairedTestsRows}}{{{chr(10).join(pair_rows_tex)}}}")

    return "\n".join(lines) + "\n"


def _write_all_outputs(
    val_grid_df: pd.DataFrame,
    per_origin_df: pd.DataFrame,
    horizon_df: pd.DataFrame,
) -> None:
    """Compute summaries, paired tests, LaTeX macros, and figure, then write all outputs."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    LATEX_PATH.parent.mkdir(parents=True, exist_ok=True)

    summary_df = summarize_per_origin(per_origin_df)
    paired_df = compute_paired_tests(per_origin_df)
    latex_tex = render_rolling_origin_latex(
        val_grid_df, per_origin_df, summary_df, horizon_df, paired_df
    )

    tmp_fig = FIG_PATH.with_name(FIG_PATH.stem + ".tmp" + FIG_PATH.suffix)
    plot_rolling_origin_evaluation(per_origin_df, horizon_df, tmp_fig)

    val_grid_df.to_csv(VAL_CSV_PATH, index=False)
    per_origin_df.to_csv(ORIGIN_CSV_PATH, index=False)
    summary_df.to_csv(SUMMARY_CSV_PATH, index=False)
    horizon_df.to_csv(HORIZON_CSV_PATH, index=False)
    paired_df.to_csv(PAIRED_CSV_PATH, index=False)
    LATEX_PATH.write_text(latex_tex, encoding="utf-8")
    tmp_fig.replace(FIG_PATH)

    print(f"[OK] Saved {VAL_CSV_PATH} ({len(val_grid_df)} rows)", flush=True)
    print(f"[OK] Saved {ORIGIN_CSV_PATH} ({len(per_origin_df)} rows)", flush=True)
    print(f"[OK] Saved {SUMMARY_CSV_PATH} ({len(summary_df)} rows)", flush=True)
    print(f"[OK] Saved {HORIZON_CSV_PATH} ({len(horizon_df)} rows)", flush=True)
    print(f"[OK] Saved {PAIRED_CSV_PATH} ({len(paired_df)} rows)", flush=True)
    print(f"[OK] Saved {LATEX_PATH}", flush=True)
    print(f"[OK] Saved {FIG_PATH}", flush=True)


def _parse_origin_range(spec_str: str | None, total: int) -> tuple[int, int]:
    """Parse START:END inclusive-exclusive origin index slice."""
    if spec_str is None:
        return 0, total
    parts = spec_str.split(":")
    if len(parts) != 2:
        raise ValueError(f"Expected START:END for --origin-range, got '{spec_str}'")
    start = int(parts[0]) if parts[0] else 0
    end = int(parts[1]) if parts[1] else total
    if not (0 <= start <= end <= total):
        raise ValueError(f"Invalid --origin-range '{spec_str}' for total={total}")
    return start, end


def _run_validation_stage(cache_dir: Path) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    val_frames: list[pd.DataFrame] = []
    best_params_by_cadence: dict[str, dict[str, tuple[int, int]]] = {}

    for cad_id, spec in CADENCE_CONFIGS.items():
        raw_df = load_frozen_owid(
            iso_code=spec.iso_code,
            cadence=spec.loader_cadence,
            end_date=spec.end_date,
            verify=True,
        )
        df_ref_full = preprocess_data(raw_df, window=spec.w_ref, frequency=spec.freq).copy()
        val_origins, test_origins = build_origins(df_ref_full.index, spec)
        verify_stock_parity_and_causality(spec, raw_df, test_origins[0])
        val_df, best_params = run_validation_grid(spec, raw_df, df_ref_full, val_origins)
        val_frames.append(val_df)
        best_params_by_cadence[cad_id] = best_params
        print(f"[validation] {cad_id}: best_params={best_params}", flush=True)

    val_grid_df = pd.concat(val_frames, ignore_index=True)
    val_grid_df.to_csv(cache_dir / "validation_grid.csv", index=False)
    tmp_bp = cache_dir / "best_params.tmp.pkl"
    with tmp_bp.open("wb") as fh:
        pickle.dump(best_params_by_cadence, fh)
    tmp_bp.replace(cache_dir / "best_params.pkl")
    print(f"[OK] Saved validation cache to {cache_dir}", flush=True)


def _run_cadence_stage(cad_id: str, cache_dir: Path, origin_range: str | None) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    bp_path = cache_dir / "best_params.pkl"
    if not bp_path.is_file():
        raise FileNotFoundError(f"Missing {bp_path}; run --stage validation first.")
    with bp_path.open("rb") as fh:
        best_params_by_cadence = pickle.load(fh)

    spec = CADENCE_CONFIGS[cad_id]
    tasks = _build_cadence_test_tasks(cad_id, spec, best_params_by_cadence[cad_id])
    start_idx, end_idx = _parse_origin_range(origin_range, len(tasks))
    pending: list[tuple[int, str, tuple[object, ...]]] = []
    for task in tasks[start_idx:end_idx]:
        o_idx = int(task[1])
        t0_str = str(task[2])
        ckpt = cache_dir / f"{cad_id}_{o_idx:03d}.pkl"
        if ckpt.is_file():
            print(f"[skip] {cad_id} origin {o_idx:03d} ({t0_str}) cached", flush=True)
            continue
        pending.append((o_idx, t0_str, task))

    if not pending:
        print(f"[OK] All origins {start_idx}:{end_idx} for {cad_id} already cached", flush=True)
        return

    with concurrent.futures.ProcessPoolExecutor(max_workers=2) as executor:
        fut_map = {
            executor.submit(_evaluate_single_test_origin, task): (o_idx, t0_str)
            for o_idx, t0_str, task in pending
        }
        for fut in concurrent.futures.as_completed(fut_map):
            o_idx, t0_str = fut_map[fut]
            result = fut.result()
            ckpt = cache_dir / f"{cad_id}_{o_idx:03d}.pkl"
            tmp_ckpt = cache_dir / f"{cad_id}_{o_idx:03d}.tmp.pkl"
            with tmp_ckpt.open("wb") as fh:
                pickle.dump(result, fh)
            tmp_ckpt.replace(ckpt)
            print(f"[progress] {cad_id} origin {o_idx:03d} ({t0_str}) done", flush=True)


def _run_finalize_stage(cache_dir: Path) -> None:
    val_path = cache_dir / "validation_grid.csv"
    if not val_path.is_file():
        raise FileNotFoundError(f"Missing {val_path}; run --stage validation first.")
    val_grid_df = pd.read_csv(val_path)

    all_origin_rows: list[dict] = []
    all_horizon_steps: list[dict] = []
    for cad_id, spec in CADENCE_CONFIGS.items():
        raw_df = load_frozen_owid(
            iso_code=spec.iso_code,
            cadence=spec.loader_cadence,
            end_date=spec.end_date,
            verify=True,
        )
        df_ref_full = preprocess_data(raw_df, window=spec.w_ref, frequency=spec.freq).copy()
        _, test_origins = build_origins(df_ref_full.index, spec)
        for o_idx in range(len(test_origins)):
            ckpt = cache_dir / f"{cad_id}_{o_idx:03d}.pkl"
            if not ckpt.is_file():
                raise FileNotFoundError(f"Missing checkpoint {ckpt}")
            with ckpt.open("rb") as fh:
                o_rows, h_rows = pickle.load(fh)
            all_origin_rows.extend(o_rows)
            all_horizon_steps.extend(h_rows)

    per_origin_df, horizon_df, _ = _aggregate_origin_horizon_outputs(
        all_origin_rows, all_horizon_steps
    )
    _write_all_outputs(val_grid_df, per_origin_df, horizon_df)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run leak-free dual-cadence rolling-origin evaluation (#10)."
    )
    parser.add_argument(
        "--stage",
        choices=("all", "validation", "daily", "weekly", "finalize"),
        default="all",
        help="Execution stage for single-shot or checkpointed sub-batch runs.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("/tmp/dynasir_rolling_cache"),
        help="Checkpoint directory for staged execution.",
    )
    parser.add_argument(
        "--origin-range",
        type=str,
        default=None,
        help="Optional START:END origin slice for --stage daily or --stage weekly.",
    )
    args = parser.parse_args()

    if args.stage == "all":
        val_grid_df, per_origin_df, horizon_df, _ = run_heldout_rolling_benchmark()
        _write_all_outputs(val_grid_df, per_origin_df, horizon_df)
    elif args.stage == "validation":
        _run_validation_stage(args.cache_dir)
    elif args.stage == "daily":
        _run_cadence_stage("daily_verified", args.cache_dir, args.origin_range)
    elif args.stage == "weekly":
        _run_cadence_stage("weekly_2020_2026", args.cache_dir, args.origin_range)
    elif args.stage == "finalize":
        _run_finalize_stage(args.cache_dir)


if __name__ == "__main__":
    main()

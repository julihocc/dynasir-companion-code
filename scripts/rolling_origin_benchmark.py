"""Causal dual-cadence rolling-origin evaluation harness (#10, #11).

Implements expanding-window rolling-origin validation and out-of-sample testing
across the full held-out spans of both clean frozen OWID_WRL cadences:
1. Verified pre-PHEIC daily series (2020-01-04 to 2023-04-30; h = 1..14 days,
   7-day origin stride):
   - Initial train: <= 2022-01-02 (60%)
   - Pre-test validation: targets 2022-01-03..2022-08-31 (33 weekly-spaced
     origins, 2022-01-02..2022-08-14)
   - Held-out test: 2022-09-01..2023-04-30 (33 weekly-spaced origins,
     2022-08-31..2023-04-12; last target 2023-04-26; 462 horizon steps)
2. Native complete-week (W-SUN) weekly series through the submitted cutoff
   (2020-01-12 to 2026-05-17; h = 1..4 weeks, 1-week origin stride):
   - Initial train: <= 2023-11-05 (60%)
   - Pre-test validation: targets 2023-11-12..2025-02-09 (63 origins,
     2023-11-05..2025-01-12)
   - Held-out test: targets 2025-02-16..2026-05-17 (63 weekly origins,
     2025-02-09..2026-04-19; 66 complete target weeks = 462 of the 464
     post-2025-02-07 days of R2.3, the other two days belonging to the
     first origin week; 252 horizon steps)

At every origin t_0, all preprocessing, smoothing, compartment reconstruction,
rate transformation, VAR AIC lag selection, and baseline fits observe only raw
observations at or before t_0 (single truncation point: ``truncate_raw``).
Hyperparameters (smoothing window w and VAR max_lag) are selected strictly on
pre-test validation origins scored against raw validation incidence. Held-out
forecasts are scored against both canonical causally smoothed and raw incident
targets, summarized across origins and horizons, and compared with
Harvey-Leybourne-Newbold modified Diebold-Mariano tests (rectangular kernel
truncated at the overlap order, Holm-adjusted within the primary family),
moving-block bootstrap 95% confidence intervals, and descriptive two-sided
Wilcoxon signed-rank statistics.

Issue #11 adds, on the same origins and targets:
- Incidence-persistence baselines computed from raw increments at or before
  t_0: last observed increment, trailing mean (7 days / 4 weeks), and, on the
  daily cadence, the 7-day seasonal naive forecast.
- A constant-rate DynaSIR ablation: Stage 1 rates of the validation-tuned
  stick-breaking configuration held constant over the horizon (last estimated
  rates, or their trailing mean over 7 days / 4 weeks) with no Stage 2 VAR.
  Against the VAR model it isolates Stage 2; against Static SIRD it isolates
  Stage 1 rate tracking.

Outputs:
- paper/companion_figures/rolling_origin/rolling_origin_validation_grid.csv
- paper/companion_figures/rolling_origin/rolling_origin_per_origin.csv
- paper/companion_figures/rolling_origin/rolling_origin_summary.csv
- paper/companion_figures/rolling_origin/rolling_origin_by_horizon.csv
- paper/companion_figures/rolling_origin/rolling_origin_paired_tests.csv
- paper/companion_figures/rolling_origin/rolling_origin_diagnostics.csv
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
import hashlib
import logging
import math
import pickle
import platform
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker  # noqa: F401
import numpy as np
import pandas as pd
from scipy import stats



def silence_third_party_noise() -> None:
    """Silence library warnings/logging for batch runs (CLI and pool workers only).

    Deliberately not executed at import time so that importing this module from
    a test suite does not hide warnings raised by other code.
    """
    warnings.filterwarnings("ignore")
    logging.disable(logging.CRITICAL)


SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from benchmark_static_vs_dynamic import (  # noqa: E402
    ARIMA_LOGDIFF_MAX_ORDER,
    _backward_increments,
    _compute_metrics,
    _fit_best_arima_incidence,
    fit_best_arima_logdiff,
    incidence_persistence_forecasts,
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
DIAG_CSV_PATH = OUT_DIR / "rolling_origin_diagnostics.csv"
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
    train_end: str
    val_end: str
    w_grid: tuple[int, ...]
    max_lag_grid: tuple[int, ...]
    label: str
    horizon_unit: str
    recent_mean_steps: int
    season_steps: int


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
        train_end="2022-01-02",
        val_end="2022-08-31",
        w_grid=(3, 5, 7, 10, 14),
        max_lag_grid=(1, 2, 3, 6, 12),
        label="Verified Daily (pre-PHEIC)",
        horizon_unit="d",
        recent_mean_steps=7,
        season_steps=7,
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
        train_end="2023-11-05",
        val_end="2025-02-09",
        w_grid=(1, 2, 3),
        max_lag_grid=(1, 2, 3, 4, 6),
        label="Native Weekly (W-SUN)",
        horizon_unit="w",
        recent_mean_steps=4,
        season_steps=0,
    ),
}


MODEL_SPECS: list[tuple[str, str]] = [
    ("dynasir_stick_default", "Dynamic SIRD (stick-break, default)"),
    ("dynasir_stick_tuned", "Dynamic SIRD (stick-break, val-tuned)"),
    ("dynasir_stock_default", "Dynamic SIRD (stock v1.0.0, default)"),
    ("dynasir_stock_tuned", "Dynamic SIRD (stock v1.0.0, val-tuned)"),
    ("dynasir_const_last", "Constant-rate DynaSIR (last rates, no VAR)"),
    ("dynasir_const_mean", "Constant-rate DynaSIR (trailing-mean rates, no VAR)"),
    ("arima", "ARIMA Incidence (log, d=1)"),
    ("arma_levels", "ARMA on Levels (Table 1 specification)"),
    ("persist_last", "Incidence Persistence (last observed)"),
    ("persist_mean", "Incidence Persistence (trailing mean)"),
    ("seasonal_naive", "Seasonal Naive Incidence (7-day)"),
    ("static_sird", "Static SIRD"),
    ("naive", "Cumulative Persistence (zero incidence)"),
    ("linear_trend", "Linear Trend"),
]

MODEL_LABEL_MAP: dict[str, str] = dict(MODEL_SPECS)

MODEL_TEX_LABELS: dict[str, str] = {
    "dynasir_stick_default": r"Dynamic SIRD (stick-break, default)",
    "dynasir_stick_tuned": r"Dynamic SIRD (stick-break, val-tuned)",
    "dynasir_stock_default": r"Dynamic SIRD (stock \texttt{v1.0.0}, default)",
    "dynasir_stock_tuned": r"Dynamic SIRD (stock \texttt{v1.0.0}, val-tuned)",
    "dynasir_const_last": r"Constant-rate DynaSIR (last rates, no VAR)",
    "dynasir_const_mean": r"Constant-rate DynaSIR (trailing-mean rates, no VAR)",
    "arima": r"ARIMA Incidence ($\log$, $d=1$)",
    "arma_levels": r"ARMA on Levels (Table~1 specification)",
    "persist_last": r"Incidence Persistence (last observed)",
    "persist_mean": r"Incidence Persistence (trailing mean)",
    "seasonal_naive": r"Seasonal Naive Incidence (7-day)",
    "static_sird": r"Static SIRD",
    "naive": r"Cumulative Persistence (zero incidence)",
    "linear_trend": r"Linear Trend",
}

# Constant-rate ablation of the validation-tuned stick-breaking configuration.
CONST_RATE_MODES: dict[str, str] = {
    "dynasir_const_last": "last",
    "dynasir_const_mean": "mean",
}
CONST_RATE_VARIANT = "stickbreaking_log_alpha"

# Baselines that carry recent raw incidence forward (Issue #11).
PERSISTENCE_MODELS: tuple[str, ...] = ("persist_last", "persist_mean", "seasonal_naive")


def model_keys_for(spec: "CadenceSpec") -> list[str]:
    """Model keys evaluated on a cadence, in ``MODEL_SPECS`` order.

    The seasonal naive forecast needs a within-series season
    (``spec.season_steps >= 2``); on the weekly cadence it would coincide with
    last-observed persistence and is therefore not evaluated.
    """
    return [
        key
        for key, _ in MODEL_SPECS
        if key != "seasonal_naive" or int(spec.season_steps) >= 2
    ]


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


def truncate_raw(raw_df: pd.DataFrame, t0: pd.Timestamp) -> pd.DataFrame:
    """Return raw records with t <= t0.

    This is the single causal truncation point of the harness: validation,
    held-out evaluation, and the perturbation checks all obtain their training
    frame here, so a causality test that passes a full (perturbed) frame through
    the production entry points exercises exactly this line.
    """
    return raw_df.loc[raw_df.index <= pd.Timestamp(t0)].copy()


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
        # Parity-locked to stock dynasir 1.0.0, which counts the recovery
        # warm-up on the raw rows; the stock comparator keeps that rule.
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
        # The recovery warm-up is the first L rows of the smoothed series, where
        # C(t - L) is not observed (shift fills it with 0, so R = 0). Smoothing
        # drops the first `window` raw rows, so count the warm-up on df, not on
        # the raw rows (same rule as dynasir.models.constrained).
        warmup_end = df.index[lag - 1]
        fit_df = z_raw.loc[z_raw.index > warmup_end].iloc[:-1].ffill(limit=lag).dropna()

    return df, fit_df


def forecast_var_from_stage1(
    df_tr: pd.DataFrame,
    fit_df: pd.DataFrame,
    spec: CadenceSpec,
    variant: str,
    max_lag: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, object]]:
    """Fit Stage 2 VAR (with constant-column fallback) and integrate SIRD forward.

    A latent column whose sample standard deviation is below
    ``MIN_LATENT_COL_STD`` (or not finite) is treated as constant for both
    variants and held at its last value; the remaining columns are forecast by a
    VAR (two or more columns) or a fixed-order autoregression (one column). The
    path taken is returned as ``info["var_path"]`` in
    {"full_var", "partial_var", "autoreg", "constant"} together with
    ``info["selected_lag"]`` and ``info["lag_bound"]`` (the effective AIC
    search bound), so that a silent fallback is visible in the per-origin CSV.
    """
    t0 = df_tr.index[-1]
    row0 = df_tr.loc[t0]
    if variant != "stock_indep_logit" and not float(row0["I"]) > 0.0:
        raise RuntimeError(f"Degenerate forecast origin at {t0}: I(t0) = {row0['I']}")

    cols = list(fit_df.columns)
    col_std = fit_df.std(ddof=1)
    varying_cols = [
        c for c in cols if np.isfinite(col_std[c]) and col_std[c] >= MIN_LATENT_COL_STD
    ]
    const_cols = [c for c in cols if c not in varying_cols]

    f_idx = make_forecast_index(df_tr.index, steps=spec.horizon, frequency=spec.freq)
    eff_max_lag = min(int(max_lag), max(1, (len(fit_df) - 3) // max(1, len(varying_cols))))

    if len(varying_cols) == len(cols):
        var_path = "full_var"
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
        var_path = "partial_var"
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
        var_path = "autoreg"
        vcol = varying_cols[0]
        selected_lag = int(eff_max_lag)  # fixed order: no information criterion here
        ar_fit = AutoReg(fit_df[vcol].to_numpy(dtype=float), lags=selected_lag).fit()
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
        var_path = "constant"
        selected_lag = 0
        pt_df = pd.DataFrame(
            {c: np.full(spec.horizon, float(fit_df[c].iloc[-1]), dtype=float) for c in cols},
            index=f_idx,
        )
        lvl_map = {"point": pt_df, "lower": pt_df, "upper": pt_df}

    a_pt, b_pt, g_pt = _invert_forecast_levels(lvl_map, "point", "point", "point", variant)
    c_pt, d_pt, pred_inc_c, pred_inc_d = _integrate_rates_from_origin(
        row0, a_pt, b_pt, g_pt, variant
    )
    info: dict[str, object] = {
        "selected_lag": int(selected_lag),
        "lag_bound": int(eff_max_lag),
        "var_path": var_path,
    }
    return c_pt, d_pt, pred_inc_c, pred_inc_d, info


def _integrate_rates_from_origin(
    row0: pd.Series,
    a_seq: np.ndarray,
    b_seq: np.ndarray,
    g_seq: np.ndarray,
    variant: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Integrate the discrete SIRD system forward from the origin-row state.

    Input: the Stage 1 state at t_0 (S, I, R, D, N, C) and rate paths
    alpha, beta, gamma of length H. Output: cumulative C and D paths and their
    incident increments for steps 1..H.
    """
    _, i_pt, r_pt, d_pt = simulate_sird_guarded(
        float(row0["S"]),
        float(row0["I"]),
        float(row0["R"]),
        float(row0["D"]),
        float(row0["N"]),
        a_seq,
        b_seq,
        g_seq,
        mixing_mode="active_pool",
        guard_nonneg=variant != "stock_indep_logit",
    )
    c_pt = i_pt + r_pt + d_pt
    pred_inc_c = _backward_increments(c_pt, float(row0["C"]))
    pred_inc_d = _backward_increments(d_pt, float(row0["D"]))
    return c_pt, d_pt, pred_inc_c, pred_inc_d


def constant_rates_from_stage1(
    fit_df: pd.DataFrame,
    variant: str,
    mode: str,
    mean_steps: int,
) -> tuple[float, float, float]:
    """Constant (alpha, beta, gamma) for the no-VAR ablation.

    ``fit_df`` holds the latent Stage 1 rates up to t_0 - 1 (the rate at t_0
    needs the observation at t_0 + 1 and is excluded upstream). ``mode="last"``
    returns the last estimated rates; ``mode="mean"`` returns the arithmetic
    mean of the last ``mean_steps`` rates, taken on the natural rate scale so
    that beta + gamma stays admissible (a mean of admissible pairs is
    admissible).
    """
    if mode not in {"last", "mean"}:
        raise ValueError(f"Unsupported constant-rate mode: {mode}")
    n_tail = 1 if mode == "last" else int(mean_steps)
    if n_tail < 1 or len(fit_df) < n_tail:
        raise RuntimeError(
            f"Constant-rate ablation needs {n_tail} latent rows, found {len(fit_df)}"
        )
    tail = fit_df.iloc[-n_tail:]
    a_arr, b_arr, g_arr = _invert_forecast_levels(
        {"point": tail}, "point", "point", "point", variant
    )
    rates = (float(np.mean(a_arr)), float(np.mean(b_arr)), float(np.mean(g_arr)))
    if not all(np.isfinite(v) for v in rates):
        raise RuntimeError(f"Non-finite constant rates: {rates}")
    return rates


def forecast_constant_rates_from_stage1(
    df_tr: pd.DataFrame,
    fit_df: pd.DataFrame,
    spec: CadenceSpec,
    variant: str,
    mode: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, object]]:
    """Constant-rate DynaSIR ablation: Stage 1 rates held over the horizon, no VAR.

    Uses the same Stage 1 reconstruction, origin state, and SIRD integrator as
    ``forecast_var_from_stage1``; only the Stage 2 rate forecast is replaced by
    a constant.
    """
    t0 = df_tr.index[-1]
    row0 = df_tr.loc[t0]
    if variant != "stock_indep_logit" and not float(row0["I"]) > 0.0:
        raise RuntimeError(f"Degenerate forecast origin at {t0}: I(t0) = {row0['I']}")
    a_c, b_c, g_c = constant_rates_from_stage1(fit_df, variant, mode, spec.recent_mean_steps)
    steps = spec.horizon
    c_pt, d_pt, pred_inc_c, pred_inc_d = _integrate_rates_from_origin(
        row0,
        np.full(steps, a_c, dtype=float),
        np.full(steps, b_c, dtype=float),
        np.full(steps, g_c, dtype=float),
        variant,
    )
    return c_pt, d_pt, pred_inc_c, pred_inc_d, {}


def forecast_baselines_origin(
    raw_train_df: pd.DataFrame,
    spec: CadenceSpec,
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, object]]]:
    """Run all baseline comparators strictly from raw observations <= t_0.

    Static SIRD and Linear Trend are full-history constant-parameter fits; the
    cumulative-persistence row predicts zero incidence (sMAPE 200% by
    construction). The incidence-persistence baselines (Issue #11) carry
    recent raw increments forward; the reference ARIMA nests a driftless
    random walk on smoothed log incidence.
    """
    dc_tr = DataContainer(raw_train_df, window=spec.w_ref)
    fit_ref = dc_tr.data[["C", "D", "I", "R", "N"]].dropna()
    c_anchor = float(fit_ref["C"].iloc[-1])
    d_anchor = float(fit_ref["D"].iloc[-1])
    steps = spec.horizon

    out: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, object]]] = {}

    # 1. Cumulative persistence (zero predicted incidence)
    c_naive = np.full(steps, c_anchor, dtype=float)
    d_naive = np.full(steps, d_anchor, dtype=float)
    out["naive"] = (
        c_naive,
        d_naive,
        _backward_increments(c_naive, c_anchor),
        _backward_increments(d_naive, d_anchor),
        {},
    )

    # 1b. Incidence persistence on raw increments observed at or before t_0.
    raw_inc_c = raw_train_df["C"].astype(float).diff().to_numpy()[1:]
    raw_inc_d = raw_train_df["D"].astype(float).diff().to_numpy()[1:]
    pers_c = incidence_persistence_forecasts(
        raw_inc_c, steps, spec.recent_mean_steps, spec.season_steps
    )
    pers_d = incidence_persistence_forecasts(
        raw_inc_d, steps, spec.recent_mean_steps, spec.season_steps
    )
    for pkey in pers_c:
        out[pkey] = (
            c_anchor + np.cumsum(pers_c[pkey]),
            d_anchor + np.cumsum(pers_d[pkey]),
            pers_c[pkey].copy(),
            pers_d[pkey].copy(),
            {},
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
        {},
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
            val = float(np.sum((c_sim - c_obs) ** 2) + np.sum((d_sim - d_obs) ** 2))
            return val if np.isfinite(val) else np.inf
        except Exception:
            # Must exceed every feasible objective value (feasible SSE is ~1e18-1e19).
            return np.inf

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
        {"de_success": bool(de_res.success)},
    )

    # 4. ARIMA incidence on smoothed training increments
    def _train_increments(cum_series: pd.Series) -> tuple[np.ndarray, float]:
        cum = cum_series.astype(float).to_numpy()
        inc = np.maximum(np.nan_to_num(np.diff(cum), nan=0.0, posinf=0.0, neginf=0.0), 0.0)
        return inc, float(cum[-1])

    def _clean_forecast(f_inc: np.ndarray) -> np.ndarray:
        f_inc = np.asarray(f_inc, dtype=float).reshape(-1)
        return np.maximum(np.nan_to_num(f_inc, nan=0.0, posinf=0.0, neginf=0.0), 0.0)

    # 4a. Reference ARIMA: AIC-selected ARIMA(p,1,q) on log1p incidence
    #     (median forecast back-transformed with expm1).
    def _arima_logdiff_cum(
        cum_series: pd.Series,
    ) -> tuple[np.ndarray, int, tuple[int, int, int]]:
        inc, last = _train_increments(cum_series)
        fit, order, _, n_bad = fit_best_arima_logdiff(inc)
        with np.errstate(over="ignore"):
            f_inc = _clean_forecast(np.expm1(np.asarray(fit.forecast(steps=steps), dtype=float)))
        return last + np.cumsum(f_inc), int(n_bad), order

    c_arima, n_bad_c, ord_c = _arima_logdiff_cum(fit_ref["C"])
    d_arima, n_bad_d, ord_d = _arima_logdiff_cum(fit_ref["D"])
    out["arima"] = (
        c_arima,
        d_arima,
        _backward_increments(c_arima, c_anchor),
        _backward_increments(d_arima, d_anchor),
        {
            "arima_nonconverged_candidates": int(n_bad_c + n_bad_d),
            "arima_order_cases": "-".join(str(v) for v in ord_c),
            "arima_order_deaths": "-".join(str(v) for v in ord_d),
        },
    )

    # 4b. Legacy ARMA(p,0,q) + constant on untransformed levels (Table 1 specification).
    def _arma_levels_cum(cum_series: pd.Series) -> np.ndarray:
        inc, last = _train_increments(cum_series)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit, _, _ = _fit_best_arima_incidence(inc)
        return last + np.cumsum(_clean_forecast(fit.forecast(steps=steps)))

    c_arma = _arma_levels_cum(fit_ref["C"])
    d_arma = _arma_levels_cum(fit_ref["D"])
    out["arma_levels"] = (
        c_arma,
        d_arma,
        _backward_increments(c_arma, c_anchor),
        _backward_increments(d_arma, d_anchor),
        {},
    )

    return out


DYNASIR_VARIANTS: dict[str, str] = {
    "dynasir_stick_default": "stickbreaking_log_alpha",
    "dynasir_stick_tuned": "stickbreaking_log_alpha",
    "dynasir_stock_default": "stock_indep_logit",
    "dynasir_stock_tuned": "stock_indep_logit",
}


def forecast_all_models(
    raw_df: pd.DataFrame,
    t0: pd.Timestamp,
    spec: CadenceSpec,
    best_params: dict[str, tuple[int, int]] | None = None,
    include_baselines: bool = True,
) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, object]]]:
    """Production forecast entry point: every model from a (possibly full) raw frame.

    ``raw_df`` may extend beyond ``t0``; the only access to it is through
    ``truncate_raw``. With ``best_params=None`` only the default DynaSIR
    configurations are run (used before validation has selected anything);
    the validation-tuned configurations and the constant-rate ablation, which
    reuses the tuned stick-breaking Stage 1 window, need ``best_params``.
    """
    raw_tr = truncate_raw(raw_df, t0)
    configs: list[tuple[str, str, int, int]] = [
        ("dynasir_stick_default", "stickbreaking_log_alpha", spec.w_ref, DEFAULT_MAX_LAG),
        ("dynasir_stock_default", "stock_indep_logit", spec.w_ref, DEFAULT_MAX_LAG),
    ]
    if best_params is not None:
        w_stick, ml_stick = best_params["stickbreaking_log_alpha"]
        w_stock, ml_stock = best_params["stock_indep_logit"]
        configs += [
            ("dynasir_stick_tuned", "stickbreaking_log_alpha", int(w_stick), int(ml_stick)),
            ("dynasir_stock_tuned", "stock_indep_logit", int(w_stock), int(ml_stock)),
        ]

    preds: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, object]]] = {}
    stage1_cache: dict[tuple[str, int], tuple[pd.DataFrame, pd.DataFrame]] = {}
    for model_key, variant, win, ml in configs:
        cache_key = (variant, int(win))
        if cache_key not in stage1_cache:
            stage1_cache[cache_key] = reconstruct_stage1_custom(raw_tr, spec, variant, int(win))
        df_tr, fit_df = stage1_cache[cache_key]
        preds[model_key] = forecast_var_from_stage1(df_tr, fit_df, spec, variant, int(ml))

    if best_params is not None:
        # No-VAR ablation on the Stage 1 reconstruction of the tuned stick-breaking model.
        w_const = int(best_params[CONST_RATE_VARIANT][0])
        df_tr, fit_df = stage1_cache[(CONST_RATE_VARIANT, w_const)]
        for model_key, mode in CONST_RATE_MODES.items():
            preds[model_key] = forecast_constant_rates_from_stage1(
                df_tr, fit_df, spec, CONST_RATE_VARIANT, mode
            )

    if include_baselines:
        preds.update(forecast_baselines_origin(raw_tr, spec))
    return preds


def perturb_post_origin(
    raw_df: pd.DataFrame, t0: pd.Timestamp, factor: float = 10.0
) -> pd.DataFrame:
    """Return a full-length copy of ``raw_df`` whose post-``t0`` increments are scaled."""
    t0 = pd.Timestamp(t0)
    raw_pert = raw_df.copy()
    mask_post = raw_pert.index > t0
    for col in ("C", "D"):
        base_val = float(raw_df.loc[t0, col])
        raw_pert.loc[mask_post, col] = base_val + factor * (raw_df.loc[mask_post, col] - base_val)
    return raw_pert


def assert_post_origin_invariance(
    spec: CadenceSpec,
    raw_df: pd.DataFrame,
    t0: pd.Timestamp,
    best_params: dict[str, tuple[int, int]] | None = None,
    include_baselines: bool = False,
) -> list[str]:
    """Raise if any forecast changes when only post-origin observations change.

    Both the original and the perturbed frame are passed *untruncated* to
    ``forecast_all_models``, so the check fails if any step of the production
    path reads beyond ``t0`` (see the negative control in the test suite).
    Returns the list of model keys that were checked.
    """
    t0 = pd.Timestamp(t0)
    raw_pert = perturb_post_origin(raw_df, t0)
    if not bool((raw_pert.loc[raw_pert.index > t0, ["C", "D"]].to_numpy()
                 != raw_df.loc[raw_df.index > t0, ["C", "D"]].to_numpy()).any()):
        raise RuntimeError(f"Perturbation at {t0.date()} did not change any post-origin record")
    base = forecast_all_models(raw_df, t0, spec, best_params, include_baselines)
    pert = forecast_all_models(raw_pert, t0, spec, best_params, include_baselines)
    leaking = [
        key
        for key in base
        if not all(np.array_equal(a, b) for a, b in zip(base[key][:4], pert[key][:4]))
    ]
    if leaking:
        raise RuntimeError(
            f"Post-origin leakage detected on {spec.cadence_id} at {t0.date()}: {leaking}"
        )
    return list(base)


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
                raw_tr = truncate_raw(raw_df, t0)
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
                    _, _, pred_c, pred_d, var_info = forecast_var_from_stage1(
                        df_tr, fit_df, spec, variant, ml
                    )
                    sel_lag = int(var_info["selected_lag"])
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
    """Evaluate every model at one held-out origin (worker-safe, deterministic)."""
    silence_third_party_noise()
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
    preds = forecast_all_models(raw_df, t0, spec, best_params, include_baselines=True)

    origin_rows: list[dict] = []
    horizon_rows: list[dict] = []

    target_map = {
        "smooth": (obs_smooth_c, obs_smooth_d),
        "raw": (obs_raw_c, obs_raw_d),
    }

    for model_key in model_keys_for(spec):
        c_pt, d_pt, pred_c, pred_d, info = preds[model_key]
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
                    "selected_var_lag": info.get("selected_lag"),
                    "var_lag_bound": info.get("lag_bound"),
                    "var_path": info.get("var_path", ""),
                    "arima_nonconverged_candidates": info.get(
                        "arima_nonconverged_candidates"
                    ),
                    "arima_order_cases": info.get("arima_order_cases", ""),
                    "arima_order_deaths": info.get("arima_order_deaths", ""),
                    "de_success": info.get("de_success"),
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
    """Assert stock dynasir parity (<= 1e-10 rel diff) and post-origin invariance.

    Parity compares the harness (truncate, then smooth and fit) with the library
    path ``Model(DataContainer(full_series), stop=t0)`` (smooth the full series,
    then stop), so agreement also shows that the smoother is causal at ``t0``.
    """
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

    raw_tr = truncate_raw(raw_df, first_origin)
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

    # 10x post-origin increment perturbation: full original and full perturbed
    # frames go through the production entry point (which owns the truncation).
    assert_post_origin_invariance(spec, raw_df, first_origin, best_params=None, include_baselines=False)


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


def default_block_length(n_origins: int) -> int:
    """Moving-block length ceil(2 K^(1/3)): 7 for K = 33 and 8 for K = 63."""
    return max(1, int(math.ceil(2.0 * float(n_origins) ** (1.0 / 3.0))))


def moving_block_bootstrap_ci(
    diff: np.ndarray,
    block_len: int | None = None,
    n_boot: int = BOOTSTRAP_REPS,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[float, float]:
    """Moving-block bootstrap 95% percentile interval for mean(diff).

    ``block_len=None`` uses ``default_block_length(len(diff))``.
    """
    arr = np.asarray(diff, dtype=float)
    m = len(arr)
    if m == 0:
        return np.nan, np.nan
    if block_len is None:
        block_len = default_block_length(m)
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


def _autocovariances(diff: np.ndarray, max_lag: int) -> np.ndarray:
    """Biased sample autocovariances gamma_0..gamma_max_lag (divisor n)."""
    arr = np.asarray(diff, dtype=float)
    n = len(arr)
    u = arr - float(np.mean(arr))
    return np.array(
        [float(np.dot(u[k:], u[: n - k]) / n) for k in range(0, int(max_lag) + 1)],
        dtype=float,
    )


def hln_dm_test(diff: np.ndarray, lag_q: int) -> tuple[float, float, str]:
    """Harvey-Leybourne-Newbold (1997) modified Diebold-Mariano test.

    Input: loss differentials d_1..d_n (comparator minus reference) and the
    dependence order q = h - 1 implied by the forecast overlap. The long-run
    variance uses the rectangular (truncated) kernel, V = g_0 + 2 sum_{k<=q} g_k,
    for which the HLN factor sqrt((n + 1 - 2h + h(h-1)/n) / n) is the
    small-sample correction; the statistic is referred to Student t_{n-1}.
    The rectangular estimate is not guaranteed positive: if V <= 0 the Bartlett
    estimate with the same truncation is used and the kernel is reported as
    "bartlett_fallback". Output: (statistic, two-sided p-value, kernel).
    """
    arr = np.asarray(diff, dtype=float)
    n = len(arr)
    if n < 3:
        return 0.0, 1.0, "degenerate"
    q = max(0, min(int(lag_q), n - 2))
    gam = _autocovariances(arr, q)
    if gam[0] <= 1e-18:
        return 0.0, 1.0, "degenerate"
    kernel = "rectangular"
    v_lr = float(gam[0] + 2.0 * np.sum(gam[1:]))
    if v_lr <= 0.0:
        weights = 1.0 - np.arange(1, q + 1, dtype=float) / float(q + 1)
        v_lr = float(gam[0] + 2.0 * np.sum(weights * gam[1:]))
        kernel = "bartlett_fallback"
    dm_raw = float(np.mean(arr)) / math.sqrt(v_lr / n)
    h_eff = q + 1
    hln_num = max(n + 1 - 2 * h_eff + (h_eff * (h_eff - 1)) / float(n), 1e-12)
    dm_stat = float(math.sqrt(hln_num / float(n)) * dm_raw)
    p_val = float(2.0 * stats.t.sf(abs(dm_stat), df=n - 1))
    return dm_stat, p_val, kernel


def bartlett_bandwidth(n_origins: int, lag_q: int) -> int:
    """Sensitivity bandwidth q + floor(4 (K/100)^(2/9)) for the Bartlett kernel."""
    return int(lag_q) + int(math.floor(4.0 * (float(n_origins) / 100.0) ** (2.0 / 9.0)))


def bartlett_dm_sensitivity(diff: np.ndarray, lag_q: int) -> tuple[float, float, int]:
    """Diebold-Mariano sensitivity test with a wider Bartlett (Newey-West) window.

    Dependence beyond the nominal order q (observed in the differentials) is
    allowed for by the bandwidth ``bartlett_bandwidth(n, q)``; no HLN factor is
    applied (it belongs to the rectangular estimator) and the statistic is
    referred to Student t_{n-1}. Output: (statistic, two-sided p-value, bandwidth).
    """
    arr = np.asarray(diff, dtype=float)
    n = len(arr)
    if n < 3:
        return 0.0, 1.0, 0
    bw = max(0, min(bartlett_bandwidth(n, lag_q), n - 2))
    gam = _autocovariances(arr, bw)
    if gam[0] <= 1e-18:
        return 0.0, 1.0, bw
    weights = 1.0 - np.arange(1, bw + 1, dtype=float) / float(bw + 1)
    v_lr = float(gam[0] + 2.0 * np.sum(weights * gam[1:]))
    if v_lr <= 0.0:  # cannot occur for the Bartlett kernel; kept as a guard
        return 0.0, 1.0, bw
    stat = float(np.mean(arr)) / math.sqrt(v_lr / n)
    return float(stat), float(2.0 * stats.t.sf(abs(stat), df=n - 1)), bw


def safe_wilcoxon(diff: np.ndarray) -> tuple[float, float]:
    """Two-sided Wilcoxon signed-rank test handling zero differences safely.

    Descriptive only: the test assumes independent differentials, which
    overlapping multi-step forecast losses are not.
    """
    arr = np.asarray(diff, dtype=float)
    if len(arr) == 0 or np.allclose(arr, 0.0, rtol=0.0, atol=1e-15):
        return 0.0, 1.0
    res = stats.wilcoxon(arr, zero_method="wilcox", alternative="two-sided")
    return float(res.statistic), float(res.pvalue)


def holm_adjust(pvals: np.ndarray) -> np.ndarray:
    """Holm (1979) step-down adjusted p-values (family-wise error control)."""
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p, kind="stable")
    adj = np.empty(m, dtype=float)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, float(m - rank) * float(p[idx])))
        adj[idx] = running
    return adj


def lag1_autocorrelation(diff: np.ndarray) -> float:
    gam = _autocovariances(diff, 1)
    return float(gam[1] / gam[0]) if gam[0] > 1e-18 else 0.0


# (reference model, comparator); differentials are comparator loss minus reference loss.
PAIRED_COMPARISONS: list[tuple[str, str]] = [
    ("dynasir_stick_tuned", "arima"),
    ("dynasir_stick_tuned", "static_sird"),
    ("dynasir_stick_tuned", "linear_trend"),
    ("dynasir_stick_tuned", "dynasir_stock_tuned"),
    ("dynasir_stick_tuned", "dynasir_stick_default"),
    ("dynasir_stick_default", "dynasir_stock_default"),
    ("dynasir_stick_default", "arima"),
    ("dynasir_stick_default", "static_sird"),
    ("dynasir_stick_default", "linear_trend"),
    ("dynasir_stick_tuned", "arma_levels"),
    ("dynasir_stock_tuned", "dynasir_stock_default"),
    ("dynasir_stock_default", "arima"),
    ("dynasir_stock_default", "static_sird"),
    ("dynasir_stock_default", "linear_trend"),
    # Issue #11: incidence persistence, the no-VAR ablation (Stage 2), and
    # constant-rate DynaSIR against Static SIRD (Stage 1).
    ("dynasir_stick_tuned", "persist_last"),
    ("dynasir_stick_tuned", "persist_mean"),
    ("dynasir_stick_tuned", "seasonal_naive"),
    ("dynasir_stick_tuned", "dynasir_const_last"),
    ("dynasir_stick_tuned", "dynasir_const_mean"),
    ("dynasir_const_last", "static_sird"),
    ("dynasir_const_mean", "static_sird"),
    ("arima", "persist_mean"),
    ("dynasir_const_mean", "persist_mean"),
]

# Primary family (fixed in code, not pre-registered) for Holm adjustment: the
# comparisons that carry the manuscript's claims, on the three Table 2 panels
# and both sMAPE outcomes. Issue #10 contributed six comparisons (36 tests);
# Issue #11 adds seven (38 tests, the seasonal naive forecast exists on the
# daily cadence only), and the whole family of 74 is adjusted together.
# Everything else in the CSV is exploratory. Comparisons with cumulative
# persistence are omitted: its sMAPE is 200% by construction.
ROLLING_PRIMARY_COMPARISONS: list[tuple[str, str]] = PAIRED_COMPARISONS[:6]
ABLATION_PRIMARY_COMPARISONS: list[tuple[str, str]] = PAIRED_COMPARISONS[14:21]
PRIMARY_COMPARISONS: list[tuple[str, str]] = (
    ROLLING_PRIMARY_COMPARISONS + ABLATION_PRIMARY_COMPARISONS
)
PRIMARY_PANELS: list[tuple[str, str]] = [
    ("daily_verified", "smooth"),
    ("weekly_2020_2026", "smooth"),
    ("weekly_2020_2026", "raw"),
]
PRIMARY_METRICS: tuple[str, ...] = ("smape_cases", "smape_deaths")


def comparisons_for(
    spec: CadenceSpec, comparisons: list[tuple[str, str]] | None = None
) -> list[tuple[str, str]]:
    """Comparisons whose two models are both evaluated on the cadence."""
    available = set(model_keys_for(spec))
    pairs = PAIRED_COMPARISONS if comparisons is None else comparisons
    return [(r, c) for r, c in pairs if r in available and c in available]


def primary_family_size() -> int:
    """Number of Holm-adjusted tests implied by the code-fixed family."""
    return sum(
        len(comparisons_for(CADENCE_CONFIGS[cad_id], PRIMARY_COMPARISONS)) * len(PRIMARY_METRICS)
        for cad_id, _ in PRIMARY_PANELS
    )


def compute_paired_tests(per_origin_df: pd.DataFrame) -> pd.DataFrame:
    """Paired across-origin comparisons (comparator minus reference).

    Per row: mean and median differential, moving-block bootstrap 95% interval
    (block length ``default_block_length(K)``), strict win rate (share of
    origins with comparator loss > reference loss; ties are reported separately
    and count for neither model), HLN-modified DM test (rectangular kernel at
    the overlap order q), a wider-window Bartlett sensitivity p-value, the
    descriptive Wilcoxon signed-rank p-value, and the lag-1 autocorrelation of
    the differentials. ``dm_p_holm`` is the Holm-adjusted HLN-DM p-value within
    the primary family (NaN for exploratory rows).
    """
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
            for ref_key, comp_key in comparisons_for(spec):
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
                    block_len = default_block_length(len(diff))
                    ci_lo, ci_hi = moving_block_bootstrap_ci(diff, block_len=block_len)
                    w_stat, w_p = safe_wilcoxon(diff)
                    dm_stat, dm_p, dm_kernel = hln_dm_test(diff, lag_q=spec.overlap_lag_q)
                    _, bart_p, bart_bw = bartlett_dm_sensitivity(diff, lag_q=spec.overlap_lag_q)
                    is_primary = bool(
                        (ref_key, comp_key) in PRIMARY_COMPARISONS
                        and (cad_id, target_type) in PRIMARY_PANELS
                        and metric in PRIMARY_METRICS
                    )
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
                            "block_len": int(block_len),
                            "ci95_lo": ci_lo,
                            "ci95_hi": ci_hi,
                            "win_rate_pct": float(np.mean(diff > 0.0) * 100.0),
                            "tie_rate_pct": float(np.mean(diff == 0.0) * 100.0),
                            "lag1_autocorr": lag1_autocorrelation(diff),
                            "dm_lag_q": int(spec.overlap_lag_q),
                            "dm_kernel": dm_kernel,
                            "dm_stat": dm_stat,
                            "dm_p": dm_p,
                            "is_primary": is_primary,
                            "dm_p_holm": np.nan,
                            "bartlett_bandwidth": int(bart_bw),
                            "dm_p_bartlett": bart_p,
                            "wilcoxon_stat": w_stat,
                            "wilcoxon_p": w_p,
                        }
                    )
    out = pd.DataFrame(rows)
    prim = out["is_primary"].to_numpy(dtype=bool)
    out.loc[prim, "dm_p_holm"] = holm_adjust(out.loc[prim, "dm_p"].to_numpy(dtype=float))
    return out


# ---------------------------------------------------------------------------
# Run diagnostics (single-sourced caveats for the manuscript)
# ---------------------------------------------------------------------------

DIAG_MODELS: tuple[str, ...] = (
    "dynasir_stick_tuned",
    "dynasir_stick_default",
    "dynasir_stock_default",
    "dynasir_stock_tuned",
    "arima",
    "static_sird",
    "linear_trend",
    "dynasir_const_last",
    "dynasir_const_mean",
    "persist_last",
    "persist_mean",
)


def _smoothed_targets_at(
    spec: CadenceSpec, raw_df: pd.DataFrame, t0: pd.Timestamp
) -> tuple[np.ndarray, np.ndarray]:
    """Canonical causally smoothed incident targets for horizons 1..H after t0."""
    df_ref = preprocess_data(raw_df, window=spec.w_ref, frequency=spec.freq)
    loc0 = int(df_ref.index.get_loc(pd.Timestamp(t0)))
    obs_c = _backward_increments(
        df_ref["C"].iloc[loc0 + 1 : loc0 + 1 + spec.horizon].to_numpy(dtype=float),
        float(df_ref["C"].iloc[loc0]),
    )
    obs_d = _backward_increments(
        df_ref["D"].iloc[loc0 + 1 : loc0 + 1 + spec.horizon].to_numpy(dtype=float),
        float(df_ref["D"].iloc[loc0]),
    )
    return obs_c, obs_d


def compute_diagnostics(val_grid_df: pd.DataFrame, per_origin_df: pd.DataFrame) -> pd.DataFrame:
    """Long-format (cadence, key, value, text) diagnostics behind the caveats.

    Covers: provenance (platform and library versions), how often the AIC lag
    equals its bound, VAR fallback and optimizer-convergence counts, the
    concentration of mean MAE in single origins, and the origin that dominates
    the validation-tuned stock death error (with the raw reporting increment on
    that day and the same-origin error of stick-breaking under the tuned-stock
    hyperparameters).
    """
    import scipy as _scipy
    import statsmodels as _statsmodels

    rows: list[dict[str, object]] = []

    def add(cad: str, key: str, value: float = np.nan, text: str = "") -> None:
        rows.append({"cadence": cad, "key": key, "value": float(value), "text": str(text)})

    add("all", "platform", text=f"{platform.system()} {platform.machine()}")
    add("all", "python_version", text=platform.python_version())
    add("all", "numpy_version", text=np.__version__)
    add("all", "pandas_version", text=pd.__version__)
    add("all", "scipy_version", text=_scipy.__version__)
    add("all", "statsmodels_version", text=_statsmodels.__version__)
    add("all", "bootstrap_reps", BOOTSTRAP_REPS)
    add("all", "primary_family_size", primary_family_size())

    for cad_id, spec in CADENCE_CONFIGS.items():
        sub = per_origin_df[
            (per_origin_df["cadence"] == cad_id) & (per_origin_df["target_type"] == "smooth")
        ]
        n_origins = int(sub["origin_idx"].nunique())
        add(cad_id, "n_test_origins", n_origins)
        add(cad_id, "bootstrap_block_len", default_block_length(n_origins))
        add(cad_id, "dm_lag_q", spec.overlap_lag_q)
        add(cad_id, "bartlett_bandwidth", bartlett_bandwidth(n_origins, spec.overlap_lag_q))
        add(cad_id, "recent_mean_steps", spec.recent_mean_steps)
        add(cad_id, "season_steps", spec.season_steps)

        dyn = sub[sub["model_key"].isin(list(DYNASIR_VARIANTS))]
        at_bound = dyn["selected_var_lag"].astype(float) == dyn["var_lag_bound"].astype(float)
        add(cad_id, "aic_lag_at_bound_share_pct", float(at_bound.mean() * 100.0))
        add(cad_id, "aic_lag_fits", int(len(dyn)))
        add(cad_id, "var_fallback_fits", int((dyn["var_path"] != "full_var").sum()))

        ar = sub[sub["model_key"] == "arima"]
        add(
            cad_id,
            "arima_nonconverged_candidates",
            float(ar["arima_nonconverged_candidates"].astype(float).sum()),
        )
        add(
            cad_id,
            "arima_candidates",
            int(len(ar)) * 2 * (ARIMA_LOGDIFF_MAX_ORDER + 1) ** 2,
        )
        rw = (ar["arima_order_cases"] == "0-1-0").sum() + (ar["arima_order_deaths"] == "0-1-0").sum()
        add(cad_id, "arima_random_walk_selected", int(rw))
        st = sub[sub["model_key"] == "static_sird"]
        add(cad_id, "static_sird_de_not_converged", int((~st["de_success"].astype(bool)).sum()))

        # Concentration of the mean absolute error in a single origin.
        for metric, mtag in (("mae_cases", "case"), ("mae_deaths", "death")):
            shares: list[float] = []
            dates: list[str] = []
            for mk in DIAG_MODELS:
                grp = sub[sub["model_key"] == mk].sort_values("origin_idx")
                vals = grp[metric].to_numpy(dtype=float)
                i_top = int(np.argmax(vals))
                share = float(vals[i_top] / vals.sum() * 100.0) if vals.sum() > 0 else 0.0
                add(cad_id, f"{mtag}_mae_top_origin_share_pct__{mk}", share, str(grp["t_stop"].iloc[i_top]))
                shares.append(share)
                dates.append(str(grp["t_stop"].iloc[i_top]))
            modal = max(sorted(set(dates)), key=dates.count)
            add(cad_id, f"{mtag}_mae_top_origin_share_min_pct", min(shares))
            add(cad_id, f"{mtag}_mae_top_origin_share_max_pct", max(shares))
            add(cad_id, f"{mtag}_mae_top_origin_modal", dates.count(modal), modal)

        # The origin that dominates the validation-tuned stock death error.
        stock = sub[sub["model_key"] == "dynasir_stock_tuned"].sort_values("origin_idx")
        vals = stock["mae_deaths"].to_numpy(dtype=float)
        i_top = int(np.argmax(vals))
        t_top = pd.Timestamp(str(stock["t_stop"].iloc[i_top]))
        top_idx = int(stock["origin_idx"].iloc[i_top])
        add(cad_id, "stock_tuned_top_death_origin_mae", float(vals[i_top]), t_top.strftime("%Y-%m-%d"))
        add(cad_id, "stock_tuned_top_death_origin_share_pct", float(vals[i_top] / vals.sum() * 100.0))
        for mk in DIAG_MODELS:
            grp = sub[sub["model_key"] == mk]
            rest = grp.loc[grp["origin_idx"] != top_idx, "mae_deaths"].to_numpy(dtype=float)
            at = grp.loc[grp["origin_idx"] == top_idx, "mae_deaths"].to_numpy(dtype=float)
            add(cad_id, f"death_mae_mean_excl_stock_top__{mk}", float(np.mean(rest)))
            add(cad_id, f"death_mae_at_stock_top__{mk}", float(at[0]))

        raw_df = load_frozen_owid(
            iso_code=spec.iso_code,
            cadence=spec.loader_cadence,
            end_date=spec.end_date,
            verify=True,
        )
        d_inc = raw_df["D"].astype(float).diff()
        loc_top = int(raw_df.index.get_loc(t_top))
        add(cad_id, "stock_top_origin_raw_death_increment", float(d_inc.iloc[loc_top]))
        add(
            cad_id,
            "stock_top_origin_prev28_raw_death_increment_median",
            float(np.median(d_inc.iloc[max(1, loc_top - 28) : loc_top].to_numpy(dtype=float))),
        )

        v_sub = val_grid_df[val_grid_df["cadence"] == cad_id]
        sel = v_sub[
            (v_sub["variant"] == "stock_indep_logit") & (v_sub["is_selected"].astype(bool))
        ].iloc[0]
        w_stock, ml_stock = int(sel["window"]), int(sel["max_lag"])
        raw_tr = truncate_raw(raw_df, t_top)
        df_tr, fit_df = reconstruct_stage1_custom(raw_tr, spec, "stickbreaking_log_alpha", w_stock)
        _, _, _, pred_d, _ = forecast_var_from_stage1(
            df_tr, fit_df, spec, "stickbreaking_log_alpha", ml_stock
        )
        _, obs_d = _smoothed_targets_at(spec, raw_df, t_top)
        add(
            cad_id,
            "stick_at_stock_tuned_params_death_mae_at_stock_top",
            float(np.mean(np.abs(obs_d - pred_d))),
            f"w={w_stock},max_lag={ml_stock}",
        )

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Visualization & LaTeX Export
# ---------------------------------------------------------------------------


SHORT_MODEL_LABELS: dict[str, str] = {
    "dynasir_stick_tuned": "Stick-break (tuned)",
    "dynasir_stick_default": "Stick-break (default)",
    "dynasir_stock_default": "Stock (default)",
    "dynasir_stock_tuned": "Stock (tuned)",
    "dynasir_const_last": "Constant rates (last)",
    "dynasir_const_mean": "Constant rates (mean)",
    "arima": "ARIMA (log, d=1)",
    "arma_levels": "ARMA on levels",
    "persist_last": "Persistence (last)",
    "persist_mean": "Persistence (mean)",
    "seasonal_naive": "Seasonal naive (7-day)",
    "static_sird": "Static SIRD",
    "naive": "Cumulative persistence",
    "linear_trend": "Linear trend",
}


def _n_test_origins(per_origin_df: pd.DataFrame, cad_id: str) -> int:
    return int(per_origin_df.loc[per_origin_df["cadence"] == cad_id, "origin_idx"].nunique())


def plot_rolling_origin_evaluation(
    per_origin_df: pd.DataFrame,
    horizon_df: pd.DataFrame,
    out_path: Path = FIG_PATH,
) -> None:
    """Render 2x2 Supplementary Fig. S9: horizon curves and origin distributions.

    Panels (a)-(b) plot the mean of case and death sMAPE by horizon step;
    cumulative persistence (200% by construction) is omitted from the curves
    and drawn as a reference line in the box panels. Titles are derived from
    the data (number of origins), not hard-coded.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    k_daily = _n_test_origins(per_origin_df, "daily_verified")
    k_weekly = _n_test_origins(per_origin_df, "weekly_2020_2026")
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 11.5))
    fig.suptitle(
        "Dual-Cadence Expanding-Window Rolling-Origin Evaluation on Held-Out Origins",
        fontsize=14,
        fontweight="bold",
        y=0.985,
    )

    curve_cfg = [
        ("dynasir_stick_tuned", "#1D4ED8", "-", "o"),
        ("dynasir_stick_default", "#0284C7", "--", "s"),
        ("dynasir_stock_default", "#059669", "-.", "^"),
        ("arima", "#D97706", ":", "D"),
        ("static_sird", "#7C3AED", "-", "v"),
        ("linear_trend", "#DC2626", "--", "x"),
        ("dynasir_const_mean", "#0F766E", "-", "P"),
        ("persist_mean", "#DB2777", "-.", "h"),
    ]

    def _mean_curve(hz: pd.DataFrame, mkey: str) -> tuple[np.ndarray, np.ndarray]:
        sub = hz[hz["model_key"] == mkey].sort_values("horizon_step")
        y = 0.5 * (sub["mean_smape_cases"].to_numpy() + sub["mean_smape_deaths"].to_numpy())
        return sub["horizon_step"].to_numpy(), y

    def _draw_curves(ax, cad_id: str, title: str, xlabel: str, xticks: list[int]) -> None:
        hz_sm = horizon_df[
            (horizon_df["cadence"] == cad_id) & (horizon_df["target_type"] == "smooth")
        ]
        hz_rw = horizon_df[
            (horizon_df["cadence"] == cad_id) & (horizon_df["target_type"] == "raw")
        ]
        for mkey, col, ls, mk in curve_cfg:
            x, y = _mean_curve(hz_sm, mkey)
            ax.plot(x, y, color=col, linestyle=ls, marker=mk, markersize=4.5,
                    linewidth=1.9, label=SHORT_MODEL_LABELS[mkey])
        x, y = _mean_curve(hz_rw, "dynasir_stick_tuned")
        ax.plot(x, y, color="#0F172A", linestyle=":", marker="*", markersize=6.5,
                linewidth=1.6, label="Stick-break (tuned), raw target")
        ax.set_title(title, fontsize=11.5, fontweight="bold")
        ax.set_xlabel(xlabel, fontsize=10.5)
        ax.set_ylabel("Mean of case and death sMAPE (%)", fontsize=10.5)
        ax.set_xticks(xticks)
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_yticks([2, 5, 10, 20, 50, 100, 200])
        ax.set_ylim(1.5, 210)
        ax.grid(True, which="major", alpha=0.3)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), fontsize=8.5, ncol=3,
                  frameon=False)

    _draw_curves(
        axes[0, 0],
        "daily_verified",
        f"(a) Verified daily (K = {k_daily} origins): sMAPE by horizon, smoothed target",
        "Forecast horizon h (days)",
        list(range(1, CADENCE_CONFIGS["daily_verified"].horizon + 1)),
    )
    _draw_curves(
        axes[0, 1],
        "weekly_2020_2026",
        f"(b) Native weekly (K = {k_weekly} origins): sMAPE by horizon, smoothed target",
        "Forecast horizon h (weeks)",
        list(range(1, CADENCE_CONFIGS["weekly_2020_2026"].horizon + 1)),
    )

    box_order = [
        ("dynasir_stick_tuned", "Stick\n(tuned)"),
        ("dynasir_stick_default", "Stick\n(def.)"),
        ("dynasir_stock_tuned", "Stock\n(tuned)"),
        ("dynasir_stock_default", "Stock\n(def.)"),
        ("dynasir_const_last", "Const.\n(last)"),
        ("dynasir_const_mean", "Const.\n(mean)"),
        ("arima", "ARIMA\n(log, d=1)"),
        ("persist_last", "Persist.\n(last)"),
        ("persist_mean", "Persist.\n(mean)"),
        ("static_sird", "Static\nSIRD"),
        ("linear_trend", "Linear\ntrend"),
    ]

    def _draw_boxpanel(ax, sub_df: pd.DataFrame, title: str) -> None:
        from matplotlib.patches import Patch

        positions = np.arange(len(box_order))
        w_off = 0.18
        data_c = [
            sub_df.loc[sub_df["model_key"] == k, "smape_cases"].to_numpy(dtype=float)
            for k, _ in box_order
        ]
        data_d = [
            sub_df.loc[sub_df["model_key"] == k, "smape_deaths"].to_numpy(dtype=float)
            for k, _ in box_order
        ]
        flier = {"marker": ".", "markersize": 3.5, "alpha": 0.55}
        bp_c = ax.boxplot(data_c, positions=positions - w_off, widths=0.32,
                          patch_artist=True, showfliers=True, flierprops=flier)
        bp_d = ax.boxplot(data_d, positions=positions + w_off, widths=0.32,
                          patch_artist=True, showfliers=True, flierprops=flier)
        for patch in bp_c["boxes"]:
            patch.set_facecolor("#2563EB")
            patch.set_alpha(0.65)
        for patch in bp_d["boxes"]:
            patch.set_facecolor("#DC2626")
            patch.set_alpha(0.60)
        for med in bp_c["medians"] + bp_d["medians"]:
            med.set_color("#0F172A")
            med.set_linewidth(1.5)

        ref_line = ax.axhline(200.0, color="#64748B", linestyle="--", linewidth=1.1)
        ax.set_xticks(positions)
        ax.set_xticklabels([lbl for _, lbl in box_order], fontsize=7.8)
        ax.set_ylim(-4, 212)
        ax.set_ylabel("Origin-level incident sMAPE (%)", fontsize=10.5)
        ax.set_title(title, fontsize=11.5, fontweight="bold")
        ax.grid(True, axis="y", alpha=0.3)
        handles = [
            Patch(facecolor="#2563EB", alpha=0.65, label="New cases sMAPE"),
            Patch(facecolor="#DC2626", alpha=0.60, label="New deaths sMAPE"),
            ref_line,
        ]
        labels = ["New cases sMAPE", "New deaths sMAPE",
                  "Cumulative persistence (200% by construction)"]
        ax.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.11),
                  fontsize=8.5, ncol=3, frameon=False)

    _draw_boxpanel(
        axes[1, 0],
        per_origin_df[
            (per_origin_df["cadence"] == "daily_verified")
            & (per_origin_df["target_type"] == "smooth")
        ],
        f"(c) Verified daily origin distribution (K = {k_daily}, smoothed target)",
    )
    _draw_boxpanel(
        axes[1, 1],
        per_origin_df[
            (per_origin_df["cadence"] == "weekly_2020_2026")
            & (per_origin_df["target_type"] == "raw")
        ],
        f"(d) Native weekly origin distribution (K = {k_weekly}, raw OWID target)",
    )

    plt.tight_layout(rect=[0, 0.01, 1, 0.96], h_pad=2.5)
    plt.savefig(out_path, dpi=300, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)


def _fmt_num(val: float, decimals: int = 1) -> str:
    v = float(val)
    if abs(v) >= 1000.0 and decimals == 1:
        return f"{int(round(v)):,}"
    if abs(v) >= 1000.0:
        return f"{v:,.{decimals}f}"
    return _fmt_fixed(v, decimals)


def _fmt_p(p: float) -> str:
    pv = float(p)
    if pv < 0.001:
        return "$< 0.001$"
    return f"{pv:.3f}"


def _fmt_p_prose(p: float, sub: str = "") -> str:
    pv = float(p)
    sym = f"p_{{\\text{{{sub}}}}}" if sub else "p"
    if pv < 0.001:
        return f"${sym} < 0.001$"
    return f"${sym} = {pv:.3f}$"


def _fmt_fixed(value: float, dec: int) -> str:
    """Fixed-point text of ``value`` with ``dec`` decimals, never a negative zero.

    Input: a real number and a number of decimals ``dec >= 0``. Output: the
    string that ``f"{value:.{dec}f}"`` gives, except that a value which rounds
    to zero prints without a sign (``-0.004`` with two decimals gives ``0.00``,
    not ``-0.00``). Non-finite values print as Python formats them; a negative
    ``dec`` raises ``ValueError``. This is the one number formatter behind
    ``_fmt_signed``, ``_fmt_ci`` and the short branch of ``_fmt_num`` here and
    in ``probabilistic_rolling_benchmark.py``.
    """
    if int(dec) < 0:
        raise ValueError(f"dec must be a nonnegative integer, got {dec}")
    text = f"{float(value):.{int(dec)}f}"
    if text.startswith("-") and float(text) == 0.0:
        text = text[1:]
    return text


def _fmt_signed(value: float, dec: int) -> str:
    """Signed number in math mode (a text-mode hyphen is not a minus sign).

    Input: a real number and a number of decimals, always given explicitly so
    that no caller inherits another script's default. Output: ``$x$`` with ``x``
    from ``_fmt_fixed``, so a value that rounds to zero prints without a sign
    (``$0.0$`` with one decimal).
    """
    return f"${_fmt_fixed(value, dec)}$"


def _fmt_ci(lo: float, hi: float, dec: int | None = None) -> str:
    """Interval ``$[lo, hi]$`` in math mode, bounds formatted by ``_fmt_fixed``.

    Input: the two bounds and a number of decimals. With ``dec=None`` the
    interval gets one decimal, or two when a bound would print as 0.0. Math
    mode makes negative bounds carry a minus sign, not a hyphen, and a bound
    that rounds to zero prints without a sign.
    """
    if dec is None:
        dec = 2 if abs(float(lo)) < 0.05 or abs(float(hi)) < 0.05 else 1
    return f"$[{_fmt_fixed(lo, dec)}, {_fmt_fixed(hi, dec)}]$"


def _tex_escape(text: str) -> str:
    return str(text).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


def render_rolling_origin_latex(
    val_grid_df: pd.DataFrame,
    per_origin_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    horizon_df: pd.DataFrame,
    paired_df: pd.DataFrame,
    diag_df: pd.DataFrame,
) -> str:
    """Render deterministic LaTeX macros and tables from the rolling-origin frames."""
    sum_idx = summary_df.set_index(["cadence", "target_type", "model_key"])
    pair_idx = paired_df.set_index(["cadence", "target_type", "ref_model", "comp_model", "metric"])
    hz_idx = horizon_df.set_index(["cadence", "target_type", "model_key", "horizon_step"])
    diag_idx = diag_df.set_index(["cadence", "key"])

    def dval(cad: str, key: str) -> float:
        return float(diag_idx.loc[(cad, key), "value"])

    def dtext(cad: str, key: str) -> str:
        return str(diag_idx.loc[(cad, key), "text"])

    lines: list[str] = [
        "% Auto-generated by src/scripts/rolling_origin_benchmark.py; do not edit manually.",
    ]

    def macro(name: str, body: str) -> None:
        lines.append(f"\\newcommand{{\\{name}}}{{{body}}}")

    cad_tags = (("daily_verified", "Daily"), ("weekly_2020_2026", "Weekly"))

    # Split metadata macros
    for cad_id, prefix in cad_tags:
        spec = CADENCE_CONFIGS[cad_id]
        v_sub = val_grid_df[val_grid_df["cadence"] == cad_id]
        t_sub = summary_df[(summary_df["cadence"] == cad_id) & (summary_df["target_type"] == "smooth")]
        n_val = int(v_sub["n_val_origins"].iloc[0])
        n_test = int(t_sub["n_origins"].iloc[0])
        macro(f"Roll{prefix}ValOrigins", str(n_val))
        macro(f"Roll{prefix}TestOrigins", str(n_test))
        macro(f"Roll{prefix}HorizonSteps", str(spec.horizon))
        macro(f"Roll{prefix}TotalSteps", str(n_test * spec.horizon))
        macro(f"Roll{prefix}ValFirstOrigin", str(v_sub["val_start"].iloc[0]))
        macro(f"Roll{prefix}ValLastOrigin", str(v_sub["val_end"].iloc[0]))
        macro(f"Roll{prefix}TestFirstOrigin", str(t_sub["first_origin"].iloc[0]))
        macro(f"Roll{prefix}TestLastOrigin", str(t_sub["last_origin"].iloc[0]))
        for variant, vtag in (("stickbreaking_log_alpha", "Stick"), ("stock_indep_logit", "Stock")):
            vv = v_sub[v_sub["variant"] == variant]
            sel_row = vv[vv["is_selected"].astype(bool)].iloc[0]
            def_row = vv[vv["is_default"].astype(bool)].iloc[0]
            macro(f"Roll{prefix}{vtag}TunedW", str(int(sel_row["window"])))
            macro(f"Roll{prefix}{vtag}TunedLag", str(int(sel_row["max_lag"])))
            macro(f"Roll{prefix}{vtag}TunedValRawSMAPE", f"{float(sel_row['val_mean_smape_raw']):.1f}")
            macro(f"Roll{prefix}{vtag}TunedValSmSMAPE", f"{float(sel_row['val_mean_smape_smooth']):.1f}")
            macro(f"Roll{prefix}{vtag}DefValRawSMAPE", f"{float(def_row['val_mean_smape_raw']):.1f}")
            macro(f"Roll{prefix}{vtag}DefValSmSMAPE", f"{float(def_row['val_mean_smape_smooth']):.1f}")
            macro(f"Roll{prefix}{vtag}GridValRawSMAPEMin", f"{float(vv['val_mean_smape_raw'].min()):.1f}")
            macro(f"Roll{prefix}{vtag}GridValRawSMAPEMax", f"{float(vv['val_mean_smape_raw'].max()):.1f}")

    # Summary macros for prose across cadences & targets
    model_short_tags = {
        "dynasir_stick_default": "StickDef",
        "dynasir_stick_tuned": "StickTuned",
        "dynasir_stock_default": "StockDef",
        "dynasir_stock_tuned": "StockTuned",
        "dynasir_const_last": "ConstLast",
        "dynasir_const_mean": "ConstMean",
        "arima": "Arima",
        "arma_levels": "ArmaLevels",
        "persist_last": "PersistLast",
        "persist_mean": "PersistMean",
        "seasonal_naive": "SeasonalNaive",
        "static_sird": "Static",
        "naive": "Naive",
        "linear_trend": "Trend",
    }
    for cad_id, ctag in cad_tags:
        macro(f"Roll{ctag}RecentMeanSteps", str(int(dval(cad_id, "recent_mean_steps"))))
        if int(dval(cad_id, "season_steps")) >= 2:
            macro(f"Roll{ctag}SeasonSteps", str(int(dval(cad_id, "season_steps"))))
    for cad_id, ctag in cad_tags:
        cad_models = model_keys_for(CADENCE_CONFIGS[cad_id])
        for ttype, ttag in (("smooth", "Smooth"), ("raw", "Raw")):
            for mkey, mtag in model_short_tags.items():
                if mkey not in cad_models:
                    continue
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
                    macro(f"{base}{mname}Mean", _fmt_num(r[f"{metric}_mean"], 1))
                    macro(f"{base}{mname}Med", _fmt_num(r[f"{metric}_median"], 1))
                    macro(f"{base}{mname}IQR", _fmt_num(r[f"{metric}_iqr"], 1))
                    macro(f"{base}{mname}SD", _fmt_num(r[f"{metric}_std"], 1))

    # Horizon step headline macros (h=1 and h=H)
    for cad_id, ctag in cad_tags:
        h_last = CADENCE_CONFIGS[cad_id].horizon
        for ttype, ttag in (("smooth", "Smooth"), ("raw", "Raw")):
            for mkey, mtag in (
                ("dynasir_stick_default", "StickDef"),
                ("dynasir_stick_tuned", "StickTuned"),
                ("dynasir_stock_default", "StockDef"),
                ("arima", "Arima"),
                ("dynasir_const_mean", "ConstMean"),
                ("persist_mean", "PersistMean"),
            ):
                r1 = hz_idx.loc[(cad_id, ttype, mkey, 1)]
                rl = hz_idx.loc[(cad_id, ttype, mkey, h_last)]
                macro(f"Roll{ctag}{ttag}{mtag}HzOneCaseSMAPE", f"{float(r1['mean_smape_cases']):.1f}")
                macro(f"Roll{ctag}{ttag}{mtag}HzOneDeathSMAPE", f"{float(r1['mean_smape_deaths']):.1f}")
                macro(f"Roll{ctag}{ttag}{mtag}HzLastCaseSMAPE", f"{float(rl['mean_smape_cases']):.1f}")
                macro(f"Roll{ctag}{ttag}{mtag}HzLastDeathSMAPE", f"{float(rl['mean_smape_deaths']):.1f}")

    # Paired test prose macros (every comparison in the CSV, sMAPE outcomes)
    for cad_id, ctag in cad_tags:
        for ttype, ttag in (("smooth", "Smooth"), ("raw", "Raw")):
            for ref_key, comp_key in comparisons_for(CADENCE_CONFIGS[cad_id]):
                rtag = model_short_tags[ref_key]
                cmtag = model_short_tags[comp_key]
                for metric, mname in (("smape_cases", "CaseSMAPE"), ("smape_deaths", "DeathSMAPE")):
                    pr = pair_idx.loc[(cad_id, ttype, ref_key, comp_key, metric)]
                    pbase = f"Roll{ctag}{ttag}{rtag}Vs{cmtag}{mname}"
                    macro(f"{pbase}Win", f"{float(pr['win_rate_pct']):.1f}")
                    macro(f"{pbase}Diff", _fmt_signed(pr["mean_diff"], 1))
                    macro(f"{pbase}CI", _fmt_ci(pr["ci95_lo"], pr["ci95_hi"]))
                    macro(f"{pbase}WilcoxP", _fmt_p_prose(pr["wilcoxon_p"]))
                    macro(f"{pbase}DmP", _fmt_p_prose(pr["dm_p"]))
                    macro(f"{pbase}BartP", _fmt_p_prose(pr["dm_p_bartlett"]))
                    if bool(pr["is_primary"]):
                        macro(f"{pbase}HolmP", _fmt_p_prose(pr["dm_p_holm"], "Holm"))

    # Inference-design and diagnostics macros
    prim = paired_df[paired_df["is_primary"].astype(bool)]
    macro("RollPrimaryFamilySize", str(int(len(prim))))
    macro("RollPrimaryHolmSignificant", str(int((prim["dm_p_holm"] < 0.05).sum())))
    macro("RollPrimaryUnadjustedSignificant", str(int((prim["dm_p"] < 0.05).sum())))
    macro("RollPrimaryMaxLagOneAutocorr", _fmt_fixed(prim["lag1_autocorr"].max(), 2))
    macro("RollPrimaryBartlettFallbacks", str(int((prim["dm_kernel"] != "rectangular").sum())))

    def _p_bound(value: float, sub: str, relation: str) -> str:
        sym = f"p_{{\\text{{{sub}}}}}" if sub else "p"
        if float(value) < 0.001:
            return f"${sym} < 0.001$"
        return f"${sym} {relation} {float(value):.3f}$"

    # Groups of the primary family by the claim they carry. The differential is
    # comparator minus reference, so a positive mean favours the reference.
    constant_comps = {"static_sird", "linear_trend"}
    var_refs = set(DYNASIR_VARIANTS)
    const_models = set(CONST_RATE_MODES)
    ref_is_var = prim["ref_model"].isin(var_refs)
    groups = {
        "Const": prim[ref_is_var & prim["comp_model"].isin(constant_comps)],
        "Arima": prim[ref_is_var & (prim["comp_model"] == "arima")],
        "Family": prim[ref_is_var & prim["comp_model"].isin(var_refs)],
        "Persist": prim[ref_is_var & prim["comp_model"].isin(PERSISTENCE_MODELS)],
        "Ablation": prim[ref_is_var & prim["comp_model"].isin(const_models)],
        "StageOne": prim[prim["ref_model"].isin(const_models)],
    }
    if sum(len(g) for g in groups.values()) != len(prim):
        raise RuntimeError("Primary-family groups do not partition the family")
    for gtag, grp in groups.items():
        sig = grp["dm_p_holm"] < 0.05
        macro(f"RollPrimary{gtag}Tests", str(int(len(grp))))
        macro(f"RollPrimary{gtag}HolmSignificant", str(int(sig.sum())))
        macro(f"RollPrimary{gtag}RefBetter", str(int((sig & (grp["mean_diff"] > 0.0)).sum())))
        macro(f"RollPrimary{gtag}CompBetter", str(int((sig & (grp["mean_diff"] < 0.0)).sum())))
        macro(f"RollPrimary{gtag}NotSignificant", str(int((~sig).sum())))
        macro(f"RollPrimary{gtag}MaxHolmP", _p_bound(grp["dm_p_holm"].max(), "Holm", r"\le"))
        macro(f"RollPrimary{gtag}MinHolmP", _p_bound(grp["dm_p_holm"].min(), "Holm", r"\ge"))
        macro(f"RollPrimary{gtag}MinP", _p_bound(grp["dm_p"].min(), "", r"\ge"))
    macro("RollPrimaryRollingTests", str(int(len(groups["Const"]) + len(groups["Arima"]) + len(groups["Family"]))))
    macro("RollPrimaryIssueElevenTests", str(int(len(groups["Persist"]) + len(groups["Ablation"]) + len(groups["StageOne"]))))
    # Number of models covered by the single-origin concentration diagnostics.
    macro("RollDiagModelCount", str(len(DIAG_MODELS)))
    macro("RollPlatform", _tex_escape(dtext("all", "platform")))
    macro("RollStatsmodelsVersion", _tex_escape(dtext("all", "statsmodels_version")))
    for cad_id, ctag in cad_tags:
        macro(f"Roll{ctag}BlockLen", str(int(dval(cad_id, "bootstrap_block_len"))))
        macro(f"Roll{ctag}DmLag", str(int(dval(cad_id, "dm_lag_q"))))
        macro(f"Roll{ctag}BartlettBw", str(int(dval(cad_id, "bartlett_bandwidth"))))
        macro(f"Roll{ctag}AicLagAtBoundPct", f"{dval(cad_id, 'aic_lag_at_bound_share_pct'):.0f}")
        macro(f"Roll{ctag}AicLagFits", str(int(dval(cad_id, "aic_lag_fits"))))
        macro(f"Roll{ctag}VarFallbackFits", str(int(dval(cad_id, "var_fallback_fits"))))
        n_bad = dval(cad_id, "arima_nonconverged_candidates")
        n_all = dval(cad_id, "arima_candidates")
        macro(f"Roll{ctag}ArimaNonconverged", f"{int(n_bad):,}")
        macro(f"Roll{ctag}ArimaCandidates", f"{int(n_all):,}")
        macro(f"Roll{ctag}ArimaNonconvergedPct", f"{100.0 * n_bad / n_all:.1f}")
        for mtag_l, mtag in (("case", "Case"), ("death", "Death")):
            macro(f"Roll{ctag}{mtag}TopShareMin", f"{dval(cad_id, f'{mtag_l}_mae_top_origin_share_min_pct'):.0f}")
            macro(f"Roll{ctag}{mtag}TopShareMax", f"{dval(cad_id, f'{mtag_l}_mae_top_origin_share_max_pct'):.0f}")
            macro(f"Roll{ctag}{mtag}TopOriginModal", dtext(cad_id, f"{mtag_l}_mae_top_origin_modal"))
            macro(f"Roll{ctag}{mtag}TopOriginModalCount", str(int(dval(cad_id, f"{mtag_l}_mae_top_origin_modal"))))
        macro(f"Roll{ctag}StockTopDeathOrigin", dtext(cad_id, "stock_tuned_top_death_origin_mae"))
        macro(f"Roll{ctag}StockTopDeathOriginMAE", _fmt_num(dval(cad_id, "stock_tuned_top_death_origin_mae"), 1))
        macro(f"Roll{ctag}StockTopDeathSharePct", f"{dval(cad_id, 'stock_tuned_top_death_origin_share_pct'):.0f}")
        macro(f"Roll{ctag}StockTopRawDeathInc", f"{int(round(dval(cad_id, 'stock_top_origin_raw_death_increment'))):,}")
        macro(
            f"Roll{ctag}StockTopPrevRawDeathIncMed",
            f"{int(round(dval(cad_id, 'stock_top_origin_prev28_raw_death_increment_median'))):,}",
        )
        macro(
            f"Roll{ctag}StickAtStockParamsDeathMAEAtTop",
            _fmt_num(dval(cad_id, "stick_at_stock_tuned_params_death_mae_at_stock_top"), 1),
        )
        macro(f"Roll{ctag}StaticDeNotConverged", str(int(dval(cad_id, "static_sird_de_not_converged"))))
        for mkey in DIAG_MODELS:
            mtag = model_short_tags[mkey]
            macro(f"Roll{ctag}{mtag}CaseTopSharePct", f"{dval(cad_id, f'case_mae_top_origin_share_pct__{mkey}'):.0f}")
            macro(f"Roll{ctag}{mtag}DeathTopSharePct", f"{dval(cad_id, f'death_mae_top_origin_share_pct__{mkey}'):.0f}")
            macro(f"Roll{ctag}{mtag}DeathMAEExclTop", _fmt_num(dval(cad_id, f"death_mae_mean_excl_stock_top__{mkey}"), 1))
            macro(f"Roll{ctag}{mtag}DeathMAEAtTop", _fmt_num(dval(cad_id, f"death_mae_at_stock_top__{mkey}"), 1))

    # ------------------------------------------------------------------
    # Table 2 (main manuscript): daily smoothed + weekly smoothed + weekly raw
    # ------------------------------------------------------------------
    def _panel_title(cad_id: str, ttype: str) -> str:
        spec = CADENCE_CONFIGS[cad_id]
        t_sub = summary_df[(summary_df["cadence"] == cad_id) & (summary_df["target_type"] == ttype)]
        n_test = int(t_sub["n_origins"].iloc[0])
        unit = "days" if spec.horizon_unit == "d" else "weeks"
        name = (
            "Verified Pre-PHEIC Daily"
            if cad_id == "daily_verified"
            else r"Native \texttt{W-SUN} Weekly"
        )
        target = (
            f"causal $w_{{\\text{{ref}}}}={spec.w_ref}$ smoothed target"
            if ttype == "smooth"
            else "raw OWID target"
        )
        return (
            f"{name} ($K={n_test}$ origins, {t_sub['first_origin'].iloc[0]} to "
            f"{t_sub['last_origin'].iloc[0]}; $h = 1\\text{{--}}{spec.horizon}$ {unit}; {target})"
        )

    main_models = [
        "dynasir_stick_tuned",
        "dynasir_stick_default",
        "dynasir_stock_tuned",
        "dynasir_stock_default",
        "dynasir_const_last",
        "dynasir_const_mean",
        "arima",
        "persist_last",
        "persist_mean",
        "seasonal_naive",
        "static_sird",
        "linear_trend",
        "naive",
    ]
    main_rows: list[str] = []
    for p_idx, (cad_id, ttype) in enumerate(PRIMARY_PANELS):
        if p_idx > 0:
            main_rows.append(r"\midrule")
        main_rows.append(f"\\multicolumn{{5}}{{l}}{{\\textbf{{{_panel_title(cad_id, ttype)}}}}} \\\\")
        panel_models = [mk for mk in main_models if mk in model_keys_for(CADENCE_CONFIGS[cad_id])]
        panel_rows = [sum_idx.loc[(cad_id, ttype, mk)] for mk in panel_models]
        best = {
            col: min(float(r[col]) for r in panel_rows)
            for col in ("mae_cases_mean", "smape_cases_mean", "mae_deaths_mean", "smape_deaths_mean")
        }

        def _cell(r: pd.Series, metric: str, as_num: bool) -> str:
            mean_v = float(r[f"{metric}_mean"])
            mean_s = _fmt_num(mean_v, 1) if as_num else f"{mean_v:.1f}"
            med_s = _fmt_num(r[f"{metric}_median"], 1) if as_num else f"{float(r[f'{metric}_median']):.1f}"
            if mean_v <= best[f"{metric}_mean"] + 1e-12:
                mean_s = f"\\textbf{{{mean_s}}}"
            return f"{mean_s} ({med_s})"

        for mk in panel_models:
            r = sum_idx.loc[(cad_id, ttype, mk)]
            main_rows.append(
                f"{MODEL_TEX_LABELS[mk]} & "
                f"{_cell(r, 'mae_cases', True)} & "
                f"{_cell(r, 'smape_cases', False)} & "
                f"{_cell(r, 'mae_deaths', True)} & "
                f"{_cell(r, 'smape_deaths', False)} \\\\"
            )
    macro("RollingOriginMainTableRows", "\n".join(main_rows))

    # ------------------------------------------------------------------
    # Supplementary Table S10(a): Pre-test validation hyperparameter summary
    # ------------------------------------------------------------------
    val_rows_tex: list[str] = []
    for cad_id, _ in cad_tags:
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
    macro("RollingOriginValSummaryRows", "\n".join(val_rows_tex))

    # ------------------------------------------------------------------
    # Supplementary Table S10(b)-(c): Complete across-origin summary
    # (MAPE stays in the CSV; the table keeps MAE and sMAPE to remain legible)
    # ------------------------------------------------------------------
    def _full_summary_rows(cad_id: str) -> str:
        out_r: list[str] = []
        for idx_t, ttype in enumerate(("smooth", "raw")):
            if idx_t > 0:
                out_r.append(r"\midrule")
            for mkey in model_keys_for(CADENCE_CONFIGS[cad_id]):
                r = sum_idx.loc[(cad_id, ttype, mkey)]
                out_r.append(
                    f"{TARGET_TEX_LABELS[ttype]} & {SHORT_MODEL_LABELS[mkey]} & "
                    f"{_fmt_num(r['mae_cases_mean'], 1)} ({_fmt_num(r['mae_cases_median'], 1)}) & "
                    f"{float(r['smape_cases_mean']):.1f} $\\pm$ {float(r['smape_cases_std']):.1f} & "
                    f"{float(r['smape_cases_median']):.1f} [{float(r['smape_cases_iqr']):.1f}] & "
                    f"{_fmt_num(r['mae_deaths_mean'], 1)} ({_fmt_num(r['mae_deaths_median'], 1)}) & "
                    f"{float(r['smape_deaths_mean']):.1f} $\\pm$ {float(r['smape_deaths_std']):.1f} & "
                    f"{float(r['smape_deaths_median']):.1f} [{float(r['smape_deaths_iqr']):.1f}] \\\\"
                )
        return "\n".join(out_r)

    macro("RollingOriginDailyFullRows", _full_summary_rows("daily_verified"))
    macro("RollingOriginWeeklyFullRows", _full_summary_rows("weekly_2020_2026"))

    # ------------------------------------------------------------------
    # Supplementary Table S11: Horizon-by-horizon summary
    # ------------------------------------------------------------------
    hz_models = [
        "dynasir_stick_tuned",
        "dynasir_stick_default",
        "dynasir_stock_default",
        "dynasir_const_mean",
        "arima",
        "persist_mean",
        "static_sird",
    ]
    hz_rows_tex: list[str] = []
    for c_idx, (cad_id, ttype, h_list, c_lbl) in enumerate(
        [
            ("daily_verified", "smooth", [1, 3, 7, 10, 14], "Verified daily (smoothed)"),
            ("weekly_2020_2026", "smooth", [1, 2, 3, 4], "Native weekly (smoothed)"),
            ("weekly_2020_2026", "raw", [1, 2, 3, 4], "Native weekly (raw OWID)"),
        ]
    ):
        if c_idx > 0:
            hz_rows_tex.append(r"\midrule")
        for mkey in hz_models:
            cells = [c_lbl, SHORT_MODEL_LABELS[mkey]]
            for h_step in h_list:
                hr = hz_idx.loc[(cad_id, ttype, mkey, h_step)]
                cells.append(f"{float(hr['mean_smape_cases']):.1f} / {float(hr['mean_smape_deaths']):.1f}")
            if len(h_list) < 5:
                cells.append("--")
            hz_rows_tex.append(" & ".join(cells) + r" \\")
    macro("RollingOriginHorizonSummaryRows", "\n".join(hz_rows_tex))

    # ------------------------------------------------------------------
    # Supplementary Table S12: Primary-family paired across-origin comparisons
    # ------------------------------------------------------------------
    pair_short = {
        "dynasir_stick_default": "Stick (def.)",
        "dynasir_stick_tuned": "Stick (tuned)",
        "dynasir_stock_default": "Stock (def.)",
        "dynasir_stock_tuned": "Stock (tuned)",
        "arima": "ARIMA",
        "static_sird": "Static SIRD",
        "linear_trend": "Linear trend",
        "dynasir_const_last": "Const. (last)",
        "dynasir_const_mean": "Const. (mean)",
        "persist_last": "Persist. (last)",
        "persist_mean": "Persist. (mean)",
        "seasonal_naive": "Seasonal naive",
    }

    def _paired_rows(comparisons: list[tuple[str, str]]) -> str:
        rows_tex: list[str] = []
        for p_idx, (cad_id, ttype) in enumerate(PRIMARY_PANELS):
            if p_idx > 0:
                rows_tex.append(r"\midrule")
            cad_lbl = ("Daily" if cad_id == "daily_verified" else "Weekly") + (
                " (sm.)" if ttype == "smooth" else " (raw)"
            )
            for ref_k, comp_k in comparisons_for(CADENCE_CONFIGS[cad_id], comparisons):
                for metric, out_lbl in (("smape_cases", "Cases"), ("smape_deaths", "Deaths")):
                    pr = pair_idx.loc[(cad_id, ttype, ref_k, comp_k, metric)]
                    kern = "" if pr["dm_kernel"] == "rectangular" else r"$^{\dagger}$"
                    rows_tex.append(
                        f"{cad_lbl} & {pair_short[comp_k]} vs.\\ {pair_short[ref_k]} & {out_lbl} & "
                        f"{_fmt_signed(pr['mean_diff'], 1)} & "
                        f"{_fmt_ci(pr['ci95_lo'], pr['ci95_hi'])} & "
                        f"{float(pr['win_rate_pct']):.1f} & "
                        f"{_fmt_signed(pr['dm_stat'], 2)}{kern} & "
                        f"{_fmt_p(pr['dm_p'])} & "
                        f"{_fmt_p(pr['dm_p_holm'])} & "
                        f"{_fmt_p(pr['dm_p_bartlett'])} & "
                        f"{_fmt_p(pr['wilcoxon_p'])} \\\\"
                    )
        return "\n".join(rows_tex)

    macro("RollingOriginPairedTestsRows", _paired_rows(ROLLING_PRIMARY_COMPARISONS))
    # Supplementary Table S13: incidence persistence and constant-rate ablation (Issue #11)
    macro("RollingOriginAblationPairedTestsRows", _paired_rows(ABLATION_PRIMARY_COMPARISONS))

    return "\n".join(lines) + "\n"


def _atomic_write(path: Path, writer) -> None:
    """Write through a sibling temporary file and rename it into place."""
    tmp = path.with_name(path.name + ".tmp")
    writer(tmp)
    os.replace(tmp, path)


def _write_all_outputs(
    val_grid_df: pd.DataFrame,
    per_origin_df: pd.DataFrame,
    horizon_df: pd.DataFrame,
) -> None:
    """Compute summaries, paired tests, diagnostics, macros, and figure; write all.

    Every artifact is first rendered to a temporary sibling file; the renames
    happen only after all of them were produced, so an interrupted run never
    leaves a mixture of old and new outputs.
    """
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    LATEX_PATH.parent.mkdir(parents=True, exist_ok=True)

    summary_df = summarize_per_origin(per_origin_df)
    paired_df = compute_paired_tests(per_origin_df)
    diag_df = compute_diagnostics(val_grid_df, per_origin_df)
    latex_tex = render_rolling_origin_latex(
        val_grid_df, per_origin_df, summary_df, horizon_df, paired_df, diag_df
    )

    staged: list[tuple[Path, Path]] = []

    def stage(path: Path, writer) -> None:
        tmp = path.with_name(path.stem + ".tmp" + path.suffix)
        writer(tmp)
        staged.append((tmp, path))

    stage(FIG_PATH, lambda t: plot_rolling_origin_evaluation(per_origin_df, horizon_df, t))
    stage(VAL_CSV_PATH, lambda t: val_grid_df.to_csv(t, index=False))
    stage(ORIGIN_CSV_PATH, lambda t: per_origin_df.to_csv(t, index=False))
    stage(SUMMARY_CSV_PATH, lambda t: summary_df.to_csv(t, index=False))
    stage(HORIZON_CSV_PATH, lambda t: horizon_df.to_csv(t, index=False))
    stage(PAIRED_CSV_PATH, lambda t: paired_df.to_csv(t, index=False))
    stage(DIAG_CSV_PATH, lambda t: diag_df.to_csv(t, index=False))
    stage(LATEX_PATH, lambda t: t.write_text(latex_tex, encoding="utf-8"))
    for tmp, path in staged:
        os.replace(tmp, path)

    for path, n_rows in (
        (VAL_CSV_PATH, len(val_grid_df)),
        (ORIGIN_CSV_PATH, len(per_origin_df)),
        (SUMMARY_CSV_PATH, len(summary_df)),
        (HORIZON_CSV_PATH, len(horizon_df)),
        (PAIRED_CSV_PATH, len(paired_df)),
        (DIAG_CSV_PATH, len(diag_df)),
    ):
        print(f"[OK] Saved {path} ({n_rows} rows)", flush=True)
    print(f"[OK] Saved {LATEX_PATH}", flush=True)
    print(f"[OK] Saved {FIG_PATH}", flush=True)


# ---------------------------------------------------------------------------
# Checkpointed execution (one code path for single-shot and staged runs)
# ---------------------------------------------------------------------------

DEFAULT_CACHE_DIR = SCRIPT_DIR.parent / ".rolling_origin_cache"

_FINGERPRINT_CODE_FILES: tuple[str, ...] = (
    "rolling_origin_benchmark.py",
    "benchmark_static_vs_dynamic.py",
    "rate_constraints_ablation.py",
    "frozen_owid_loader.py",
)


def run_fingerprint() -> str:
    """SHA-256 over everything a cached result depends on.

    Covers the harness and the modules it imports from this directory, the
    installed ``dynasir`` sources, the numerical library versions, and the
    frozen input frames of every cadence. Checkpoints are keyed on this digest
    (and on the tuned hyperparameters), so a change to code, data, or
    environment can never silently reuse a stale result.
    """
    import dynasir as _dynasir
    import scipy as _scipy
    import statsmodels as _statsmodels

    h = hashlib.sha256()
    for name in _FINGERPRINT_CODE_FILES:
        h.update(name.encode())
        h.update((SCRIPT_DIR / name).read_bytes())
    for src in sorted(Path(_dynasir.__file__).resolve().parent.rglob("*.py")):
        h.update(src.name.encode())
        h.update(src.read_bytes())
    for mod in (np, pd, _scipy, _statsmodels):
        h.update(f"{mod.__name__}={mod.__version__};".encode())
    h.update(platform.python_version().encode())
    for cad_id, spec in CADENCE_CONFIGS.items():
        raw_df = load_frozen_owid(
            iso_code=spec.iso_code,
            cadence=spec.loader_cadence,
            end_date=spec.end_date,
            verify=True,
        )
        h.update(cad_id.encode())
        h.update(pd.util.hash_pandas_object(raw_df, index=True).to_numpy().tobytes())
    return h.hexdigest()


def _params_key(fingerprint: str, best_params: dict[str, tuple[int, int]]) -> str:
    payload = fingerprint + repr(sorted((k, tuple(int(v) for v in val)) for k, val in best_params.items()))
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def _validation_cache_path(cache_dir: Path, fingerprint: str) -> Path:
    return cache_dir / f"validation_{fingerprint[:16]}.pkl"


def _checkpoint_path(cache_dir: Path, cad_id: str, o_idx: int, key: str) -> Path:
    return cache_dir / f"{cad_id}_{int(o_idx):03d}_{key}.pkl"


def _pickle_atomic(path: Path, obj: object) -> None:
    def _dump(tmp: Path) -> None:
        with tmp.open("wb") as fh:
            pickle.dump(obj, fh)

    _atomic_write(path, _dump)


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


def _run_validation_stage(cache_dir: Path, fingerprint: str) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    val_path = _validation_cache_path(cache_dir, fingerprint)
    if val_path.is_file():
        print(f"[skip] validation cached for fingerprint {fingerprint[:16]}", flush=True)
        return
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

    # Pickled (not CSV) so that finalize reads back bit-identical floats.
    _pickle_atomic(val_path, (pd.concat(val_frames, ignore_index=True), best_params_by_cadence))
    print(f"[OK] Saved validation cache {val_path}", flush=True)


def _load_validation_cache(
    cache_dir: Path, fingerprint: str
) -> tuple[pd.DataFrame, dict[str, dict[str, tuple[int, int]]]]:
    val_path = _validation_cache_path(cache_dir, fingerprint)
    if not val_path.is_file():
        raise FileNotFoundError(
            f"Missing {val_path}: no validation result for the current code, data, and "
            "environment; run --stage validation first."
        )
    with val_path.open("rb") as fh:
        return pickle.load(fh)


def _run_cadence_stage(
    cad_id: str,
    cache_dir: Path,
    fingerprint: str,
    origin_range: str | None,
    workers: int,
) -> None:
    _, best_params_by_cadence = _load_validation_cache(cache_dir, fingerprint)
    spec = CADENCE_CONFIGS[cad_id]
    best_params = best_params_by_cadence[cad_id]
    key = _params_key(fingerprint, best_params)
    tasks = _build_cadence_test_tasks(cad_id, spec, best_params)
    start_idx, end_idx = _parse_origin_range(origin_range, len(tasks))
    pending: list[tuple[int, str, tuple[object, ...]]] = []
    for task in tasks[start_idx:end_idx]:
        o_idx = int(task[1])
        t0_str = str(task[2])
        if _checkpoint_path(cache_dir, cad_id, o_idx, key).is_file():
            print(f"[skip] {cad_id} origin {o_idx:03d} ({t0_str}) cached", flush=True)
            continue
        pending.append((o_idx, t0_str, task))

    if not pending:
        print(f"[OK] All origins {start_idx}:{end_idx} for {cad_id} already cached", flush=True)
        return

    failures: list[str] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=max(1, int(workers))) as executor:
        fut_map = {
            executor.submit(_evaluate_single_test_origin, task): (o_idx, t0_str)
            for o_idx, t0_str, task in pending
        }
        for fut in concurrent.futures.as_completed(fut_map):
            o_idx, t0_str = fut_map[fut]
            try:
                result = fut.result()
            except Exception as exc:  # keep finished origins; report the failures together
                failures.append(f"{cad_id} origin {o_idx:03d} ({t0_str}): {exc!r}")
                continue
            _pickle_atomic(_checkpoint_path(cache_dir, cad_id, o_idx, key), result)
            print(f"[progress] {cad_id} origin {o_idx:03d} ({t0_str}) done", flush=True)
    if failures:
        raise RuntimeError("Held-out origins failed:\n" + "\n".join(failures))


def _collect_outputs(
    cache_dir: Path, fingerprint: str
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    val_grid_df, best_params_by_cadence = _load_validation_cache(cache_dir, fingerprint)
    all_origin_rows: list[dict] = []
    all_horizon_steps: list[dict] = []
    for cad_id, spec in CADENCE_CONFIGS.items():
        key = _params_key(fingerprint, best_params_by_cadence[cad_id])
        raw_df = load_frozen_owid(
            iso_code=spec.iso_code,
            cadence=spec.loader_cadence,
            end_date=spec.end_date,
            verify=True,
        )
        df_ref_full = preprocess_data(raw_df, window=spec.w_ref, frequency=spec.freq).copy()
        _, test_origins = build_origins(df_ref_full.index, spec)
        for o_idx in range(len(test_origins)):
            ckpt = _checkpoint_path(cache_dir, cad_id, o_idx, key)
            if not ckpt.is_file():
                raise FileNotFoundError(f"Missing checkpoint {ckpt}")
            with ckpt.open("rb") as fh:
                o_rows, h_rows = pickle.load(fh)
            all_origin_rows.extend(o_rows)
            all_horizon_steps.extend(h_rows)

    per_origin_df, horizon_df, _ = _aggregate_origin_horizon_outputs(
        all_origin_rows, all_horizon_steps
    )
    return val_grid_df, per_origin_df, horizon_df


def _run_finalize_stage(cache_dir: Path, fingerprint: str) -> None:
    val_grid_df, per_origin_df, horizon_df = _collect_outputs(cache_dir, fingerprint)
    _write_all_outputs(val_grid_df, per_origin_df, horizon_df)


def _read_committed_csv(path: Path) -> pd.DataFrame:
    """Read a harness CSV with exact float round-tripping."""
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}; run the benchmark first.")
    df = pd.read_csv(path, float_precision="round_trip")
    for col in ("var_path", "arima_order_cases", "arima_order_deaths"):
        if col in df.columns:
            df[col] = df[col].fillna("").astype(str)
    return df


def _run_render_stage() -> None:
    """Rebuild summary, paired tests, diagnostics, macros, and figure from the
    committed validation, per-origin, and by-horizon CSVs (no forecasting)."""
    _write_all_outputs(
        _read_committed_csv(VAL_CSV_PATH),
        _read_committed_csv(ORIGIN_CSV_PATH),
        _read_committed_csv(HORIZON_CSV_PATH),
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run the causal dual-cadence rolling-origin evaluation (#10) with the "
            "incidence-persistence baselines and constant-rate ablation (#11)."
        )
    )
    parser.add_argument(
        "--stage",
        choices=("all", "validation", "daily", "weekly", "finalize", "render"),
        default="all",
        help=(
            "'all' runs validation, daily, weekly, and finalize in sequence through the "
            "same checkpointed code path as the individual stages; 'render' only rebuilds "
            "the derived tables, macros, and figure from the committed CSVs."
        ),
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_CACHE_DIR,
        help=(
            "Checkpoint directory (default: .rolling_origin_cache next to scripts/). "
            "Checkpoints are keyed on a hash of code, data, environment, and tuned "
            "hyperparameters, so stale entries are never reused."
        ),
    )
    parser.add_argument(
        "--origin-range",
        type=str,
        default=None,
        help="Optional START:END origin slice for --stage daily or --stage weekly.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=min(4, os.cpu_count() or 1),
        help="Worker processes for held-out origins (results do not depend on it).",
    )
    args = parser.parse_args()
    if args.origin_range is not None and args.stage not in ("daily", "weekly"):
        parser.error("--origin-range requires --stage daily or --stage weekly")
    silence_third_party_noise()
    if args.stage == "render":
        _run_render_stage()
        return
    fingerprint = run_fingerprint()
    print(f"[fingerprint] {fingerprint[:16]}", flush=True)

    if args.stage in ("all", "validation"):
        _run_validation_stage(args.cache_dir, fingerprint)
    if args.stage in ("all", "daily"):
        _run_cadence_stage("daily_verified", args.cache_dir, fingerprint, args.origin_range, args.workers)
    if args.stage in ("all", "weekly"):
        _run_cadence_stage("weekly_2020_2026", args.cache_dir, fingerprint, args.origin_range, args.workers)
    if args.stage in ("all", "finalize"):
        _run_finalize_stage(args.cache_dir, fingerprint)


if __name__ == "__main__":
    main()

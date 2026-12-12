#!/usr/bin/env python
"""Probabilistic rolling-origin evaluation: VAR Monte Carlo and conformal intervals (#12).

Reviewer comments R2.4 and R3.8 and Editor concern 6 ask for predictive
intervals that (i) come from propagating the VAR innovations through the SIRD
recursion, not from 27 combinations of marginal confidence endpoints, (ii) are
defined on incident outcomes, and (iii) are evaluated over many forecast
origins. This script builds on the causal rolling-origin harness of Issues
`#10` and `#11` (``rolling_origin_benchmark.py``) and does three things.

1. VAR Monte Carlo (VAR-MC). At every origin the Stage 2 VAR of the
   validation-tuned stick-breaking model is simulated forward ``M = 1000``
   times with Gaussian innovations ``u_{t+h} ~ N(0, Sigma_hat_u)`` drawn step
   by step; every latent path is mapped back to admissible rates and
   integrated through the guarded SIRD recursion. Empirical quantiles of the
   simulated incident new cases and new deaths give the predictive intervals.
   Parameter-estimation uncertainty and observation noise are not sampled.

2. Rolling conformal calibration. For a test origin ``t_k`` and horizon ``h``
   the calibration set contains every earlier origin (validation or test)
   whose ``h``-step target date is at or before ``t_k``, so the calibration
   only uses outcomes that were observed when the forecast is issued. Two
   variants are computed on the ``log(1 + y)`` scale: a split-conformal
   interval around a point forecast (absolute log residual scores) and
   conformalized quantile regression (CQR), which widens or narrows a model
   interval by the finite-sample quantile of its signed miscoverage scores.

3. Scoring. Empirical coverage, interval width, the interval (Winkler) score
   and the weighted interval score (WIS) with central 50%, 80%, and 95%
   intervals are computed per origin and summarized over the ``K`` held-out
   origins, with moving-block bootstrap intervals for coverage and paired
   HLN Diebold-Mariano tests on origin-level log-scale WIS.

Panels. Each cadence is scored on the target that the validation-tuned
DynaSIR model reconstructs: the 7-day smoothed incidence on the verified daily
cadence (tuned window 7 equals ``w_ref``) and the raw weekly counts on the
weekly cadence (tuned window 1). The ARIMA comparator is fitted to the same
series, so that every method forecasts the same quantity.

The script also simulates the stock ``dynasir`` configuration of the
single-origin benchmark (Table 1, Figure 4) so that the figure, the tables,
and the text use one definition of the 2.5th to 97.5th percentile band.

Symbols: ``M`` is the number of Monte Carlo replicates, ``K`` the number of
rolling origins, ``H`` the forecast horizon, ``J`` the number of interval
levels in the weighted interval score.

Outputs:
- paper/companion_figures/probabilistic/probabilistic_base_forecasts.csv
  (point forecasts and model quantiles; the only file that needs model fits)
- paper/companion_figures/probabilistic/single_origin_mc_bands.csv
- paper/companion_figures/probabilistic/probabilistic_intervals.csv
- paper/companion_figures/probabilistic/probabilistic_per_origin.csv
- paper/companion_figures/probabilistic/probabilistic_summary.csv
- paper/companion_figures/probabilistic/probabilistic_by_horizon.csv
- paper/companion_figures/probabilistic/probabilistic_paired_tests.csv
- paper/companion_figures/probabilistic/probabilistic_score_shift.csv
- paper/companion_figures/probabilistic/probabilistic_evaluation.png (300 DPI)
- paper/generated/probabilistic_metrics.tex
"""

from __future__ import annotations

import os

# Single-threaded linear algebra: the origins are distributed over worker
# processes, and nested BLAS threads oversubscribe the cores. This must run
# before numpy is imported.
for _env_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_env_var, "1")

import argparse  # noqa: E402
import dataclasses  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import warnings  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import norm  # noqa: E402

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from benchmark_static_vs_dynamic import (  # noqa: E402
    _backward_increments,
    arima_optimizer_converged,
    fit_best_arima_logdiff,
    incidence_persistence_forecasts,
)
from frozen_owid_loader import SUBMITTED_END_DATE, load_frozen_owid  # noqa: E402
from rate_constraints_ablation import (  # noqa: E402
    MIN_LATENT_COL_STD,
    _invert_forecast_levels,
    simulate_sird_guarded,
)
from rolling_origin_benchmark import (  # noqa: E402
    CADENCE_CONFIGS,
    DEFAULT_MAX_LAG,
    VAL_CSV_PATH,
    CadenceSpec,
    _atomic_write,
    _read_committed_csv,
    build_origins,
    default_block_length,
    forecast_var_from_stage1,
    hln_dm_test,
    holm_adjust,
    moving_block_bootstrap_ci,
    reconstruct_stage1_custom,
    silence_third_party_noise,
    truncate_raw,
)

from dynasir import DataContainer  # noqa: E402
from dynasir.data.preprocessing import preprocess_data  # noqa: E402
from dynasir.models.forecasting.var import VARForecaster  # noqa: E402
from statsmodels.tsa.ar_model import AutoReg  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "paper" / "companion_figures" / "probabilistic"
BASE_CSV_PATH = OUT_DIR / "probabilistic_base_forecasts.csv"
INTERVAL_CSV_PATH = OUT_DIR / "probabilistic_intervals.csv"
ORIGIN_CSV_PATH = OUT_DIR / "probabilistic_per_origin.csv"
SUMMARY_CSV_PATH = OUT_DIR / "probabilistic_summary.csv"
HORIZON_CSV_PATH = OUT_DIR / "probabilistic_by_horizon.csv"
PAIRED_CSV_PATH = OUT_DIR / "probabilistic_paired_tests.csv"
SHIFT_CSV_PATH = OUT_DIR / "probabilistic_score_shift.csv"
SINGLE_CSV_PATH = OUT_DIR / "single_origin_mc_bands.csv"
FIG_PATH = OUT_DIR / "probabilistic_evaluation.png"
LATEX_PATH = REPO_ROOT / "paper" / "generated" / "probabilistic_metrics.tex"

# Monte Carlo replicate count M (Issue #12) and the base seed of every stream.
M_REPLICATES = 1000
MC_BASE_SEED = 20261209

# Central prediction intervals 1 - alpha that enter the weighted interval score.
INTERVAL_ALPHAS: tuple[float, ...] = (0.05, 0.2, 0.5)
PRIMARY_ALPHA = 0.05
QUANTILE_LEVELS: tuple[float, ...] = (0.025, 0.1, 0.25, 0.5, 0.75, 0.9, 0.975)

TUNED_VARIANT = "stickbreaking_log_alpha"
OUTCOMES: tuple[str, ...] = ("cases", "deaths")
SPLITS: tuple[str, ...] = ("validation", "test")

# Zero-noise Monte Carlo path against the harness point forecast (relative).
MC_PARITY_REL_TOL = 1e-8


def _qname(level: float) -> str:
    """Column suffix of a quantile level, e.g. 0.025 -> 'q025', 0.5 -> 'q500'."""
    return f"q{int(round(level * 1000)):03d}"


def _alpha_tag(alpha: float) -> str:
    """Nominal coverage in percent, e.g. 0.05 -> '95'."""
    return f"{int(round((1.0 - alpha) * 100)):d}"


# ---------------------------------------------------------------------------
# Stage 2 process: fit, zero-noise forecast, and innovation simulation
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class LatentProcess:
    """Fitted Stage 2 process for the latent rate transforms.

    ``y_t = intercept + sum_i coefs[i-1] y_{t-i} + u_t`` with
    ``u_t ~ N(0, sigma_u)`` on the ``varying_cols``; every other column is
    held at ``const_values``. ``history`` holds the last ``k_ar`` observations
    (oldest first).
    """

    cols: tuple[str, ...]
    varying_cols: tuple[str, ...]
    const_values: dict[str, float]
    intercept: np.ndarray
    coefs: np.ndarray
    sigma_u: np.ndarray
    history: np.ndarray
    var_path: str

    @property
    def k_ar(self) -> int:
        return int(self.coefs.shape[0])


def fit_latent_process(fit_df: pd.DataFrame, max_lag: int) -> LatentProcess:
    """Fit the Stage 2 process exactly as ``forecast_var_from_stage1`` does.

    Input: the causal latent frame of Stage 1 and the lag bound. Output: the
    coefficients, innovation covariance, and last observations needed to
    simulate the process. The branch structure (full VAR, partial VAR,
    univariate autoregression, constant) mirrors the harness, and
    ``simulate_incident_paths`` checks at every origin that the zero-noise path
    reproduces the harness point forecast.
    """
    cols = tuple(fit_df.columns)
    col_std = fit_df.std(ddof=1)
    varying = tuple(
        c for c in cols if np.isfinite(col_std[c]) and col_std[c] >= MIN_LATENT_COL_STD
    )
    const_values = {c: float(fit_df[c].iloc[-1]) for c in cols if c not in varying}
    eff_max_lag = min(int(max_lag), max(1, (len(fit_df) - 3) // max(1, len(varying))))

    if len(varying) >= 2:
        vf = VARForecaster(fit_df[list(varying)] if len(varying) < len(cols) else fit_df)
        vf.create_model()
        vf.fit(max_lag=eff_max_lag, ic="aic")
        res = vf.fitted_model
        k_ar = int(res.k_ar)
        coefs = np.asarray(res.coefs, dtype=float).reshape(k_ar, len(varying), len(varying))
        intercept = np.asarray(res.intercept, dtype=float).reshape(-1)
        sigma_u = np.asarray(res.sigma_u, dtype=float)
        values = fit_df[list(varying)].to_numpy(dtype=float)
        history = values[len(values) - k_ar :] if k_ar > 0 else np.empty((0, len(varying)))
        var_path = "full_var" if len(varying) == len(cols) else "partial_var"
    elif len(varying) == 1:
        vcol = varying[0]
        series = fit_df[vcol].to_numpy(dtype=float)
        ar_fit = AutoReg(series, lags=int(eff_max_lag)).fit()
        params = np.asarray(ar_fit.params, dtype=float)
        k_ar = int(eff_max_lag)
        intercept = params[:1]
        coefs = params[1:].reshape(k_ar, 1, 1)
        sigma_u = np.array([[float(ar_fit.sigma2)]])
        history = series[len(series) - k_ar :].reshape(k_ar, 1)
        var_path = "autoreg"
    else:
        intercept = np.empty(0)
        coefs = np.empty((0, 0, 0))
        sigma_u = np.empty((0, 0))
        history = np.empty((0, 0))
        var_path = "constant"

    return LatentProcess(
        cols=cols,
        varying_cols=varying,
        const_values=const_values,
        intercept=intercept,
        coefs=coefs,
        sigma_u=sigma_u,
        history=history,
        var_path=var_path,
    )


def covariance_uses_psd_fallback(sigma_u: np.ndarray) -> bool:
    """Whether ``_covariance_factor`` must leave Cholesky for the eigen fallback.

    Input: an innovation covariance (possibly empty). Output: ``True`` when the
    matrix is not strictly positive definite, so that the Monte Carlo draws use
    the clamped eigendecomposition. An empty matrix (no varying column) needs no
    factor and gives ``False``.
    """
    arr = np.asarray(sigma_u, dtype=float)
    if arr.size == 0:
        return False
    try:
        np.linalg.cholesky(arr)
    except np.linalg.LinAlgError:
        return True
    return False


def _covariance_factor(sigma_u: np.ndarray) -> np.ndarray:
    """Matrix factor ``L`` with ``L @ L.T == sigma_u`` for Gaussian draws.

    Uses ``np.linalg.cholesky`` directly when ``sigma_u`` is strictly positive
    definite (preserving bit-identical draws) and falls back to a clamped
    symmetric eigendecomposition when near-collinear rate columns make
    ``sigma_u`` positive semidefinite.
    """
    arr = np.asarray(sigma_u, dtype=float)
    try:
        return np.linalg.cholesky(arr)
    except np.linalg.LinAlgError:
        sym = 0.5 * (arr + arr.T)
        eigvals, eigvecs = np.linalg.eigh(sym)
        scale = max(float(np.max(np.abs(eigvals))), 1.0)
        if float(np.min(eigvals)) < -1e-8 * scale:
            raise ValueError(f"Innovation covariance is not positive semidefinite: {eigvals}")
        return eigvecs * np.sqrt(np.maximum(eigvals, 0.0))[None, :]


def simulate_latent_paths(
    proc: LatentProcess,
    steps: int,
    n_paths: int,
    rng: np.random.Generator | None,
) -> np.ndarray:
    """Simulate the latent process forward, one innovation per step and path.

    Input: a fitted process, the horizon ``H``, the number of paths, and a
    random generator (``None`` gives the zero-noise path, which is the VAR
    point forecast). Output: an array of shape ``(n_paths, H, len(proc.cols))``
    in the column order of ``proc.cols``.
    """
    k = len(proc.varying_cols)
    out = np.empty((n_paths, steps, len(proc.cols)), dtype=float)
    col_pos = {c: i for i, c in enumerate(proc.cols)}
    for c, val in proc.const_values.items():
        out[:, :, col_pos[c]] = val
    if k == 0:
        return out

    p = proc.k_ar
    if rng is None:
        chol = np.zeros((k, k))
    else:
        chol = _covariance_factor(proc.sigma_u)
    hist = np.repeat(proc.history[None, :, :], n_paths, axis=0)  # (n_paths, p, k)
    var_pos = [col_pos[c] for c in proc.varying_cols]
    for h in range(steps):
        mean = np.repeat(proc.intercept[None, :], n_paths, axis=0)
        for lag in range(1, p + 1):
            mean = mean + hist[:, p - lag, :] @ proc.coefs[lag - 1].T
        if rng is None:
            y_new = mean
        else:
            y_new = mean + rng.standard_normal((n_paths, k)) @ chol.T
        out[:, h, var_pos] = y_new
        if p > 0:
            hist = np.concatenate([hist[:, 1:, :], y_new[:, None, :]], axis=1)
    return out


def _latent_paths_to_rates(
    z_paths: np.ndarray, cols: tuple[str, ...], variant: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Map latent paths (n_paths, H, d) to rate paths alpha, beta, gamma (n_paths, H)."""
    n_paths, steps, _ = z_paths.shape
    flat = pd.DataFrame(z_paths.reshape(n_paths * steps, len(cols)), columns=list(cols))
    a, b, g = _invert_forecast_levels({"point": flat}, "point", "point", "point", variant)
    shape = (n_paths, steps)
    return a.reshape(shape), b.reshape(shape), g.reshape(shape)


def _integrate_paths(
    row0: pd.Series,
    a: np.ndarray,
    b: np.ndarray,
    g: np.ndarray,
    variant: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Integrate each rate path through the SIRD recursion.

    Output: incident new cases, incident new deaths, and active infections,
    each of shape (n_paths, H).
    """
    n_paths, steps = a.shape
    inc_c = np.empty((n_paths, steps), dtype=float)
    inc_d = np.empty((n_paths, steps), dtype=float)
    act_i = np.empty((n_paths, steps), dtype=float)
    s0, i0, r0, d0, n0, c0 = (float(row0[k]) for k in ("S", "I", "R", "D", "N", "C"))
    for j in range(n_paths):
        _, i_pt, r_pt, d_pt = simulate_sird_guarded(
            s0,
            i0,
            r0,
            d0,
            n0,
            a[j],
            b[j],
            g[j],
            mixing_mode="active_pool",
            guard_nonneg=variant != "stock_indep_logit",
        )
        c_pt = i_pt + r_pt + d_pt
        inc_c[j] = _backward_increments(c_pt, c0)
        inc_d[j] = _backward_increments(d_pt, d0)
        act_i[j] = i_pt
    return inc_c, inc_d, act_i


def simulate_incident_paths(
    df_tr: pd.DataFrame,
    fit_df: pd.DataFrame,
    spec: CadenceSpec,
    variant: str,
    max_lag: int,
    n_paths: int,
    rng: np.random.Generator,
) -> dict[str, np.ndarray]:
    """VAR-MC predictive sample of incident outcomes at one origin.

    Input: the Stage 1 frames at the origin, the cadence, the rate
    parameterization, the lag bound, the number of replicates ``M``, and a
    random generator. Output: ``point_cases`` / ``point_deaths`` (the
    deterministic harness forecast, shape (H,)), and ``paths_cases`` /
    ``paths_deaths`` / ``paths_active`` (shape (M, H)).

    The zero-noise path of the simulated process is required to reproduce the
    harness point forecast; a mismatch raises, so the Monte Carlo sample cannot
    silently come from a different Stage 2 fit.
    """
    row0 = df_tr.loc[df_tr.index[-1]]
    _, _, pt_c, pt_d, info = forecast_var_from_stage1(df_tr, fit_df, spec, variant, max_lag)
    proc = fit_latent_process(fit_df, max_lag)
    if proc.var_path != info["var_path"]:
        raise RuntimeError(
            f"Stage 2 path mismatch: {proc.var_path} (simulation) vs {info['var_path']} (harness)"
        )

    z0 = simulate_latent_paths(proc, spec.horizon, 1, rng=None)
    a0, b0, g0 = _latent_paths_to_rates(z0, proc.cols, variant)
    c0, d0, act0 = _integrate_paths(row0, a0, b0, g0, variant)
    for name, sim, ref in (("cases", c0[0], pt_c), ("deaths", d0[0], pt_d)):
        rel = float(np.max(np.abs(sim - ref) / np.maximum(np.abs(ref), 1.0)))
        if rel > MC_PARITY_REL_TOL:
            raise RuntimeError(
                f"Zero-noise Monte Carlo path differs from the harness forecast ({name}): "
                f"max relative difference {rel:.3e}"
            )

    z = simulate_latent_paths(proc, spec.horizon, n_paths, rng)
    a, b, g = _latent_paths_to_rates(z, proc.cols, variant)
    inc_c, inc_d, act_i = _integrate_paths(row0, a, b, g, variant)
    return {
        "point_cases": np.asarray(pt_c, dtype=float),
        "point_deaths": np.asarray(pt_d, dtype=float),
        "point_active": np.asarray(act0[0], dtype=float),
        "paths_cases": inc_c,
        "paths_deaths": inc_d,
        "paths_active": act_i,
        "var_path": info["var_path"],
        "selected_lag": info["selected_lag"],
        "cov_psd_fallback": covariance_uses_psd_fallback(proc.sigma_u),
    }


# ---------------------------------------------------------------------------
# Comparators with native or no intervals
# ---------------------------------------------------------------------------


def arima_native_quantiles(
    increments: np.ndarray,
    steps: int,
    levels: tuple[float, ...] = QUANTILE_LEVELS,
    fit_info: dict[str, object] | None = None,
) -> tuple[np.ndarray, dict[float, np.ndarray], tuple[int, int, int]]:
    """Point forecast and Gaussian predictive quantiles of ARIMA(p,1,q) on log incidence.

    Input: non-negative training increments. Output: the back-transformed
    point forecast ``expm1(mean)`` (shape (H,)), a dictionary from quantile
    level to ``expm1(mean + z se)`` clipped at zero, and the selected order.
    The quantiles are exact for the fitted Gaussian model on the
    ``log(1 + y)`` scale, because quantiles are equivariant under monotone maps.
    If ``fit_info`` is a dictionary, it receives the selected order
    (``order``, as "p-d-q"), whether the optimizer of the selected fit reports
    convergence (``converged``), and the number of candidate orders whose
    optimizer did not converge (``nonconverged_candidates``); the forecasts do
    not depend on it.
    """
    fit, order, _, n_nonconverged = fit_best_arima_logdiff(increments)
    if fit_info is not None:
        fit_info["order"] = "-".join(str(int(v)) for v in order)
        fit_info["converged"] = arima_optimizer_converged(fit)
        fit_info["nonconverged_candidates"] = int(n_nonconverged)
    fc = fit.get_forecast(steps=steps)
    mean = np.asarray(fc.predicted_mean, dtype=float).reshape(-1)
    se = np.asarray(fc.se_mean, dtype=float).reshape(-1)

    def _back(arr: np.ndarray) -> np.ndarray:
        with np.errstate(over="ignore"):
            val = np.expm1(arr)
        return np.maximum(np.nan_to_num(val, nan=0.0, posinf=np.finfo(float).max, neginf=0.0), 0.0)

    quantiles = {float(lv): _back(mean + float(norm.ppf(lv)) * se) for lv in levels}
    return _back(mean), quantiles, order


def native_target(spec: CadenceSpec, tuned_window: int) -> str:
    """Target on which the tuned model and the observations use the same window.

    Output: "smooth" when the tuned window equals ``w_ref`` and "raw" when it
    is 1 (no smoothing). Any other window has no matching observed target.
    """
    if int(tuned_window) == int(spec.w_ref):
        return "smooth"
    if int(tuned_window) == 1:
        return "raw"
    raise NotImplementedError(
        f"{spec.cadence_id}: tuned window {tuned_window} matches neither w_ref "
        f"({spec.w_ref}) nor 1; no native target is defined."
    )


def forecast_origin_probabilistic(
    raw_df: pd.DataFrame,
    t0: pd.Timestamp,
    spec: CadenceSpec,
    tuned: tuple[int, int],
    n_paths: int,
    rng: np.random.Generator,
    comparator_window: int | None = None,
    diagnostics: dict[str, object] | None = None,
) -> dict[str, dict[str, np.ndarray]]:
    """All base forecasts of one origin from a (possibly full) raw frame.

    The only access to ``raw_df`` is through ``truncate_raw``. Output: for each
    outcome, the DynaSIR point forecast and VAR-MC quantiles, the ARIMA point
    forecast and native quantiles, and the two incidence-persistence point
    forecasts, each of shape (H,). The ARIMA comparator is fitted to the
    series smoothed with ``comparator_window``; ``None`` (the default) uses
    the tuned DynaSIR window, so that both forecast the same series.

    If ``diagnostics`` is a dictionary, it receives the fit status of the
    origin: the Stage 2 path (``var_path``), whether the Monte Carlo draws used
    the eigen fallback for the innovation covariance (``cov_psd_fallback``),
    and, under each outcome key, the ARIMA fit information of
    ``arima_native_quantiles``. The forecasts do not depend on it.
    """
    raw_tr = truncate_raw(raw_df, t0)
    window, max_lag = int(tuned[0]), int(tuned[1])
    cmp_window = window if comparator_window is None else int(comparator_window)
    df_tr, fit_df = reconstruct_stage1_custom(raw_tr, spec, TUNED_VARIANT, window)
    sim = simulate_incident_paths(df_tr, fit_df, spec, TUNED_VARIANT, max_lag, n_paths, rng)
    if diagnostics is not None:
        diagnostics["var_path"] = str(sim["var_path"])
        diagnostics["cov_psd_fallback"] = bool(sim["cov_psd_fallback"])

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        fit_ref = DataContainer(raw_tr, window=cmp_window).data[["C", "D", "I", "R", "N"]].dropna()

    raw_inc = {
        "cases": raw_tr["C"].astype(float).diff().to_numpy()[1:],
        "deaths": raw_tr["D"].astype(float).diff().to_numpy()[1:],
    }
    out: dict[str, dict[str, np.ndarray]] = {}
    for outcome, col in (("cases", "C"), ("deaths", "D")):
        res: dict[str, np.ndarray] = {}
        res["dynasir_point"] = sim[f"point_{outcome}"]
        qs = np.quantile(sim[f"paths_{outcome}"], QUANTILE_LEVELS, axis=0)
        for lv, arr in zip(QUANTILE_LEVELS, qs):
            res[f"dynasir_mc_{_qname(lv)}"] = np.asarray(arr, dtype=float)

        cum = fit_ref[col].astype(float).to_numpy()
        train_inc = np.maximum(np.nan_to_num(np.diff(cum), nan=0.0, posinf=0.0, neginf=0.0), 0.0)
        arima_info: dict[str, object] = {}
        a_point, a_q, _ = arima_native_quantiles(train_inc, spec.horizon, fit_info=arima_info)
        if diagnostics is not None:
            diagnostics[outcome] = arima_info
        res["arima_point"] = a_point
        for lv in QUANTILE_LEVELS:
            res[f"arima_{_qname(lv)}"] = a_q[lv]

        pers = incidence_persistence_forecasts(
            raw_inc[outcome], spec.horizon, spec.recent_mean_steps, spec.season_steps
        )
        res["persist_last_point"] = np.asarray(pers["persist_last"], dtype=float)
        res["persist_mean_point"] = np.asarray(pers["persist_mean"], dtype=float)
        out[outcome] = res
    return out


# ---------------------------------------------------------------------------
# Rolling base-forecast run (validation and test origins)
# ---------------------------------------------------------------------------


def load_tuned_params() -> dict[str, tuple[int, int]]:
    """Validation-selected (window, max_lag) of the stick-breaking model per cadence.

    Read from the committed validation grid of the rolling-origin harness, so
    this script cannot select hyperparameters of its own.
    """
    grid = _read_committed_csv(VAL_CSV_PATH)
    sel = grid[(grid["variant"] == TUNED_VARIANT) & (grid["is_selected"].astype(bool))]
    out: dict[str, tuple[int, int]] = {}
    for cad_id in CADENCE_CONFIGS:
        row = sel[sel["cadence"] == cad_id]
        if len(row) != 1:
            raise RuntimeError(f"Expected one selected {TUNED_VARIANT} row for {cad_id}")
        out[cad_id] = (int(row["window"].iloc[0]), int(row["max_lag"].iloc[0]))
    return out


def _observed_increments(
    raw_df: pd.DataFrame, spec: CadenceSpec, target: str
) -> tuple[pd.DatetimeIndex, pd.DataFrame]:
    """Reference index and cumulative series whose increments are the target."""
    df_ref = preprocess_data(raw_df, window=spec.w_ref, frequency=spec.freq).copy()
    if target == "smooth":
        return df_ref.index, df_ref[["C", "D"]]
    return df_ref.index, raw_df[["C", "D"]].astype(float)


def _origin_seed(cad_id: str, split: str, origin_idx: int) -> list[int]:
    return [
        MC_BASE_SEED,
        list(CADENCE_CONFIGS).index(cad_id),
        SPLITS.index(split),
        int(origin_idx),
    ]


def _run_origin_task(task: tuple[object, ...]) -> list[dict[str, object]]:
    """Worker: base forecasts of one origin as long-format rows (deterministic)."""
    silence_third_party_noise()
    cad_id, split, origin_idx, t0_str, raw_df, obs, target_dates, tuned, n_paths, target = task
    spec = CADENCE_CONFIGS[str(cad_id)]
    rng = np.random.default_rng(_origin_seed(str(cad_id), str(split), int(origin_idx)))
    fc = forecast_origin_probabilistic(
        raw_df, pd.Timestamp(t0_str), spec, tuned, int(n_paths), rng
    )
    rows: list[dict[str, object]] = []
    for outcome in OUTCOMES:
        for h_idx in range(spec.horizon):
            row: dict[str, object] = {
                "cadence": cad_id,
                "target_type": target,
                "split": split,
                "origin_idx": int(origin_idx),
                "t_stop": t0_str,
                "horizon_step": h_idx + 1,
                "target_date": target_dates[h_idx],
                "outcome": outcome,
                "y_obs": float(obs[outcome][h_idx]),
            }
            for key, arr in fc[outcome].items():
                row[key] = float(arr[h_idx])
            rows.append(row)
    return rows


def build_tasks(
    tuned: dict[str, tuple[int, int]], n_paths: int = M_REPLICATES
) -> list[tuple[object, ...]]:
    """Deterministic task list over both cadences and both splits."""
    tasks: list[tuple[object, ...]] = []
    for cad_id, spec in CADENCE_CONFIGS.items():
        raw_df = load_frozen_owid(
            iso_code=spec.iso_code,
            cadence=spec.loader_cadence,
            end_date=spec.end_date,
            verify=True,
        )
        target = native_target(spec, tuned[cad_id][0])
        ref_idx, cum = _observed_increments(raw_df, spec, target)
        val_origins, test_origins = build_origins(ref_idx, spec)
        for split, origins in (("validation", val_origins), ("test", test_origins)):
            for o_idx, t0 in enumerate(origins):
                loc0 = int(cum.index.get_loc(t0))
                sl = slice(loc0 + 1, loc0 + 1 + spec.horizon)
                obs = {
                    "cases": _backward_increments(
                        cum["C"].iloc[sl].to_numpy(dtype=float), float(cum["C"].iloc[loc0])
                    ),
                    "deaths": _backward_increments(
                        cum["D"].iloc[sl].to_numpy(dtype=float), float(cum["D"].iloc[loc0])
                    ),
                }
                t_dates = [d.strftime("%Y-%m-%d") for d in cum.index[sl]]
                tasks.append(
                    (
                        cad_id,
                        split,
                        o_idx,
                        t0.strftime("%Y-%m-%d"),
                        raw_df,
                        obs,
                        t_dates,
                        tuned[cad_id],
                        n_paths,
                        target,
                    )
                )
    return tasks


def run_base_forecasts(workers: int, n_paths: int = M_REPLICATES) -> pd.DataFrame:
    """Base forecasts at every validation and test origin of both cadences."""
    tuned = load_tuned_params()
    tasks = build_tasks(tuned, n_paths)
    rows: list[dict[str, object]] = []
    if workers <= 1:
        for i, task in enumerate(tasks):
            rows.extend(_run_origin_task(task))
            print(f"[progress] {i + 1}/{len(tasks)} origins", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for i, res in enumerate(pool.map(_run_origin_task, tasks, chunksize=1)):
                rows.extend(res)
                if (i + 1) % 16 == 0 or i + 1 == len(tasks):
                    print(f"[progress] {i + 1}/{len(tasks)} origins", flush=True)
    df = pd.DataFrame(rows)
    return df.sort_values(
        ["cadence", "outcome", "split", "origin_idx", "horizon_step"], kind="stable"
    ).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Rolling conformal calibration (log(1 + y) scale)
# ---------------------------------------------------------------------------

# (method key, label, base model, kind). kind: "model" uses the model
# quantiles as they are; "cqr" conformalizes them; "point" builds a
# split-conformal interval around the point forecast.
METHOD_SPECS: list[tuple[str, str, str, str]] = [
    ("dynasir_mc", "DynaSIR VAR-MC (uncalibrated)", "dynasir", "model"),
    ("dynasir_mc_cqr", "DynaSIR VAR-MC + CQR", "dynasir", "cqr"),
    ("dynasir_conformal", "DynaSIR point + conformal", "dynasir", "point"),
    ("arima_native", "ARIMA native (uncalibrated)", "arima", "model"),
    ("arima_cqr", "ARIMA native + CQR", "arima", "cqr"),
    ("arima_conformal", "ARIMA point + conformal", "arima", "point"),
    ("persist_last_conformal", "Persistence (last observed) + conformal", "persist_last", "point"),
    ("persist_mean_conformal", "Persistence (trailing mean) + conformal", "persist_mean", "point"),
]
METHOD_LABELS: dict[str, str] = {k: lbl for k, lbl, _, _ in METHOD_SPECS}
METHOD_KEYS: tuple[str, ...] = tuple(k for k, _, _, _ in METHOD_SPECS)
# Base-forecast column prefix of the model quantiles for each base model.
_QUANTILE_PREFIX: dict[str, str] = {"dynasir": "dynasir_mc", "arima": "arima"}


def _log1p_pos(x: np.ndarray | float) -> np.ndarray:
    return np.log1p(np.maximum(np.asarray(x, dtype=float), 0.0))


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Finite-sample conformal quantile of calibration scores.

    Input: ``n`` calibration scores and the miscoverage level ``alpha``.
    Output: the ``ceil((n + 1)(1 - alpha))``-th smallest score, or ``+inf``
    when that rank exceeds ``n`` (fewer than ``1/alpha - 1`` scores), in which
    case no finite interval has the nominal guarantee.
    """
    s = np.sort(np.asarray(scores, dtype=float))
    n = len(s)
    tol = 12.0 * float(np.finfo(float).eps) * float(n + 1)
    rank = int(math.ceil((n + 1) * (1.0 - float(alpha)) - tol))
    if n == 0 or rank > n:
        return math.inf
    return float(s[max(rank, 1) - 1])


def split_conformal_interval(
    point: float, calib_point: np.ndarray, calib_obs: np.ndarray, alpha: float
) -> tuple[float, float]:
    """Split-conformal interval around a point forecast on the log(1 + y) scale.

    Scores are ``|log1p(y_j) - log1p(point_j)|`` over the calibration pairs;
    the interval is ``expm1(log1p(point) -/+ q)`` with the lower bound clipped
    at zero.
    """
    scores = np.abs(_log1p_pos(calib_obs) - _log1p_pos(calib_point))
    q = conformal_quantile(scores, alpha)
    center = float(_log1p_pos(point))
    if not math.isfinite(q):
        return 0.0, math.inf
    return max(float(np.expm1(center - q)), 0.0), float(np.expm1(center + q))


def cqr_interval(
    lower: float,
    upper: float,
    calib_lower: np.ndarray,
    calib_upper: np.ndarray,
    calib_obs: np.ndarray,
    alpha: float,
) -> tuple[float, float]:
    """Conformalized quantile regression on the log(1 + y) scale.

    Scores are ``max(log1p(L_j) - log1p(y_j), log1p(y_j) - log1p(U_j))``; a
    positive conformal quantile widens the model interval and a negative one
    narrows it. If narrowing makes the bounds cross, the interval collapses to
    their log-scale midpoint.
    """
    ly = _log1p_pos(calib_obs)
    scores = np.maximum(_log1p_pos(calib_lower) - ly, ly - _log1p_pos(calib_upper))
    q = conformal_quantile(scores, alpha)
    if not math.isfinite(q):
        return 0.0, math.inf
    lo_log = float(_log1p_pos(lower)) - q
    hi_log = float(_log1p_pos(upper)) + q
    if lo_log > hi_log:
        lo_log = hi_log = 0.5 * (lo_log + hi_log)
    return max(float(np.expm1(lo_log)), 0.0), max(float(np.expm1(hi_log)), 0.0)


def build_intervals(base_df: pd.DataFrame) -> pd.DataFrame:
    """Prediction intervals of every method at every test origin and horizon.

    Input: the base forecasts of the validation and test origins. Output: one
    row per (cadence, outcome, test origin, horizon, method) with the median,
    the point forecast, the bounds of the 50%, 80%, and 95% intervals, and the
    calibration-set size. For a test origin ``t_k`` and horizon ``h`` the
    calibration set is every base row with the same cadence, outcome, and
    horizon whose target date is at or before ``t_k``.
    The three central intervals of a row are nested: where separate
    calibration of the levels leaves an outer interval narrower than an inner
    one, the outer interval is extended to contain it.
    """
    rows: list[dict[str, object]] = []
    base = base_df.copy()
    base["_target_ts"] = pd.to_datetime(base["target_date"])
    base["_stop_ts"] = pd.to_datetime(base["t_stop"])
    group_cols = ["cadence", "outcome", "horizon_step"]
    for (cad_id, outcome, h_step), grp in base.groupby(group_cols, sort=True):
        grp = grp.sort_values(["_stop_ts"], kind="stable")
        test = grp[grp["split"] == "test"]
        target_ts = grp["_target_ts"].to_numpy()
        y_all = grp["y_obs"].to_numpy(dtype=float)
        for _, row in test.iterrows():
            calib_mask = target_ts <= row["_stop_ts"].to_datetime64()
            n_calib = int(calib_mask.sum())
            y_cal = y_all[calib_mask]
            for mkey, _, base_model, kind in METHOD_SPECS:
                rec: dict[str, object] = {
                    "cadence": cad_id,
                    "target_type": row["target_type"],
                    "origin_idx": int(row["origin_idx"]),
                    "t_stop": row["t_stop"],
                    "horizon_step": int(h_step),
                    "target_date": row["target_date"],
                    "outcome": outcome,
                    "method": mkey,
                    "y_obs": float(row["y_obs"]),
                    "point": float(row[f"{base_model}_point"]),
                    "n_calib": n_calib if kind != "model" else 0,
                }
                if kind == "point":
                    rec["median"] = float(row[f"{base_model}_point"])
                    pt_cal = grp[f"{base_model}_point"].to_numpy(dtype=float)[calib_mask]
                else:
                    prefix = _QUANTILE_PREFIX[base_model]
                    rec["median"] = float(row[f"{prefix}_{_qname(0.5)}"])
                for alpha in INTERVAL_ALPHAS:
                    tag = _alpha_tag(alpha)
                    if kind == "point":
                        lo, hi = split_conformal_interval(
                            float(row[f"{base_model}_point"]), pt_cal, y_cal, alpha
                        )
                    else:
                        prefix = _QUANTILE_PREFIX[base_model]
                        lo_col = f"{prefix}_{_qname(alpha / 2.0)}"
                        hi_col = f"{prefix}_{_qname(1.0 - alpha / 2.0)}"
                        lo, hi = float(row[lo_col]), float(row[hi_col])
                        if kind == "cqr":
                            lo, hi = cqr_interval(
                                lo,
                                hi,
                                grp[lo_col].to_numpy(dtype=float)[calib_mask],
                                grp[hi_col].to_numpy(dtype=float)[calib_mask],
                                y_cal,
                                alpha,
                            )
                    rec[f"lower_{tag}"] = lo
                    rec[f"upper_{tag}"] = hi
                # Each level is calibrated on its own, so a wider nominal level can
                # come out narrower. Anchor at the predictive median and nest from the
                # inside out so lower_95 <= lower_80 <= lower_50 <= median <= upper_50
                # <= upper_80 <= upper_95 always holds, even when negative CQR scores
                # narrow an asymmetric [q250, q750] interval.
                med_val = float(rec["median"])
                inner_lo, inner_hi = med_val, med_val
                for alpha in sorted(INTERVAL_ALPHAS, reverse=True):
                    tag = _alpha_tag(alpha)
                    inner_lo = min(float(rec[f"lower_{tag}"]), inner_lo)
                    inner_hi = max(float(rec[f"upper_{tag}"]), inner_hi)
                    rec[f"lower_{tag}"] = inner_lo
                    rec[f"upper_{tag}"] = inner_hi
                rows.append(rec)
    out = pd.DataFrame(rows)
    out["method"] = pd.Categorical(out["method"], categories=list(METHOD_KEYS), ordered=True)
    out = out.sort_values(
        ["cadence", "outcome", "method", "origin_idx", "horizon_step"], kind="stable"
    ).reset_index(drop=True)
    out["method"] = out["method"].astype(str)
    return out


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


def interval_score(lower: np.ndarray, upper: np.ndarray, obs: np.ndarray, alpha: float) -> np.ndarray:
    """Interval (Winkler) score of a central 1 - alpha interval; lower is better.

    ``IS_alpha = (U - L) + (2 / alpha) (L - y)_+ + (2 / alpha) (y - U)_+``.
    """
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    obs = np.asarray(obs, dtype=float)
    return (
        (upper - lower)
        + (2.0 / alpha) * np.maximum(lower - obs, 0.0)
        + (2.0 / alpha) * np.maximum(obs - upper, 0.0)
    )


def weighted_interval_score(
    median: np.ndarray,
    bounds: dict[float, tuple[np.ndarray, np.ndarray]],
    obs: np.ndarray,
) -> np.ndarray:
    """Weighted interval score with the median and J central intervals.

    ``WIS = (0.5 |y - m| + sum_j (alpha_j / 2) IS_{alpha_j}) / (J + 0.5)``,
    where ``bounds`` maps each ``alpha_j`` to its (lower, upper) arrays. (The
    number of intervals is written J because K denotes the rolling origins.)
    """
    obs = np.asarray(obs, dtype=float)
    total = 0.5 * np.abs(obs - np.asarray(median, dtype=float))
    for alpha, (lo, hi) in bounds.items():
        total = total + (alpha / 2.0) * interval_score(lo, hi, obs, alpha)
    return total / (len(bounds) + 0.5)


def score_intervals(interval_df: pd.DataFrame) -> pd.DataFrame:
    """Add elementwise coverage, width, interval-score, and WIS columns."""
    df = interval_df.copy()
    y = df["y_obs"].to_numpy(dtype=float)
    med = df["median"].to_numpy(dtype=float)
    bounds: dict[float, tuple[np.ndarray, np.ndarray]] = {}
    log_bounds: dict[float, tuple[np.ndarray, np.ndarray]] = {}
    for alpha in INTERVAL_ALPHAS:
        tag = _alpha_tag(alpha)
        lo = df[f"lower_{tag}"].to_numpy(dtype=float)
        hi = df[f"upper_{tag}"].to_numpy(dtype=float)
        bounds[alpha] = (lo, hi)
        log_bounds[alpha] = (_log1p_pos(lo), _log1p_pos(hi))
        df[f"covered_{tag}"] = ((y >= lo) & (y <= hi)).astype(float)
    tag = _alpha_tag(PRIMARY_ALPHA)
    lo, hi = bounds[PRIMARY_ALPHA]
    df[f"width_{tag}"] = hi - lo
    df[f"rel_width_{tag}"] = (hi - lo) / np.maximum(med, 1.0)
    df[f"log_width_{tag}"] = log_bounds[PRIMARY_ALPHA][1] - log_bounds[PRIMARY_ALPHA][0]
    df[f"interval_score_{tag}"] = interval_score(lo, hi, y, PRIMARY_ALPHA)
    df["wis"] = weighted_interval_score(med, bounds, y)
    df["wis_log"] = weighted_interval_score(_log1p_pos(med), log_bounds, _log1p_pos(y))
    df["abs_error_median"] = np.abs(y - med)
    return df


SCORE_COLS: tuple[str, ...] = (
    "covered_95",
    "covered_80",
    "covered_50",
    "width_95",
    "rel_width_95",
    "log_width_95",
    "interval_score_95",
    "wis",
    "wis_log",
    "abs_error_median",
)


def aggregate_per_origin(scored_df: pd.DataFrame) -> pd.DataFrame:
    """Mean of every score over the horizon steps of each origin."""
    keys = ["cadence", "target_type", "outcome", "method", "origin_idx", "t_stop"]
    agg = scored_df.groupby(keys, sort=False)[list(SCORE_COLS)].mean().reset_index()
    ncal = scored_df.groupby(keys, sort=False)["n_calib"].min().reset_index(name="n_calib_min")
    out = agg.merge(ncal, on=keys, how="left")
    order = {m: i for i, m in enumerate(METHOD_KEYS)}
    out["_m"] = out["method"].map(order)
    out = out.sort_values(["cadence", "outcome", "_m", "origin_idx"], kind="stable")
    return out.drop(columns="_m").reset_index(drop=True)


def summarize_scores(per_origin_df: pd.DataFrame) -> pd.DataFrame:
    """Across-origin summary per cadence, outcome, and method.

    Coverage is the mean over origins of the origin-level coverage (all
    origins have ``H`` steps, so this equals the pooled share); its 95%
    interval is a moving-block bootstrap over origins.
    """
    rows: list[dict[str, object]] = []
    keys = ["cadence", "target_type", "outcome", "method"]
    for (cad_id, target, outcome, method), grp in per_origin_df.groupby(keys, sort=False):
        grp = grp.sort_values("origin_idx")
        cov = grp["covered_95"].to_numpy(dtype=float)
        lo, hi = moving_block_bootstrap_ci(cov)
        row: dict[str, object] = {
            "cadence": cad_id,
            "target_type": target,
            "outcome": outcome,
            "method": method,
            "method_label": METHOD_LABELS[method],
            "n_origins": int(len(grp)),
            "block_len": int(default_block_length(len(grp))),
            "coverage_95": float(cov.mean() * 100.0),
            "coverage_95_ci_lo": float(lo * 100.0),
            "coverage_95_ci_hi": float(hi * 100.0),
            "coverage_80": float(grp["covered_80"].mean() * 100.0),
            "coverage_50": float(grp["covered_50"].mean() * 100.0),
            "mean_width_95": float(grp["width_95"].mean()),
            "mean_rel_width_95": float(grp["rel_width_95"].mean()),
            "median_rel_width_95": float(grp["rel_width_95"].median()),
            "mean_log_width_95": float(grp["log_width_95"].mean()),
            "mean_interval_score_95": float(grp["interval_score_95"].mean()),
            "mean_wis": float(grp["wis"].mean()),
            "median_wis": float(grp["wis"].median()),
            "mean_wis_log": float(grp["wis_log"].mean()),
            "median_wis_log": float(grp["wis_log"].median()),
            "mean_abs_error_median": float(grp["abs_error_median"].mean()),
            "n_calib_min": int(grp["n_calib_min"].min()),
        }
        rows.append(row)
    return pd.DataFrame(rows)


def summarize_by_horizon(scored_df: pd.DataFrame) -> pd.DataFrame:
    """Coverage, log-scale width, and log-scale WIS by horizon step."""
    keys = ["cadence", "target_type", "outcome", "method", "horizon_step"]
    out = (
        scored_df.groupby(keys, sort=False)
        .agg(
            n_origins=("covered_95", "size"),
            coverage_95=("covered_95", lambda s: float(s.mean() * 100.0)),
            coverage_50=("covered_50", lambda s: float(s.mean() * 100.0)),
            mean_log_width_95=("log_width_95", "mean"),
            mean_wis_log=("wis_log", "mean"),
        )
        .reset_index()
    )
    order = {m: i for i, m in enumerate(METHOD_KEYS)}
    out["_m"] = out["method"].map(order)
    out = out.sort_values(["cadence", "outcome", "_m", "horizon_step"], kind="stable")
    return out.drop(columns="_m").reset_index(drop=True)


# Paired comparisons on origin-level log-scale WIS: (reference, comparator).
# The family is fixed here in code; it was not pre-registered.
PAIRED_REFERENCE = "dynasir_mc_cqr"
PAIRED_COMPARATORS: tuple[str, ...] = (
    "dynasir_mc",
    "arima_cqr",
    "persist_last_conformal",
    "persist_mean_conformal",
)
PAIRED_METRIC = "wis_log"


def compute_paired_tests(per_origin_df: pd.DataFrame) -> pd.DataFrame:
    """HLN Diebold-Mariano tests of the reference method against each comparator.

    Differentials are comparator minus reference, so a positive mean favours
    the reference. Holm adjustment is applied within this family of tests.
    """
    rows: list[dict[str, object]] = []
    for cad_id, spec in CADENCE_CONFIGS.items():
        sub = per_origin_df[per_origin_df["cadence"] == cad_id]
        for outcome in OUTCOMES:
            piv = (
                sub[sub["outcome"] == outcome]
                .pivot(index="origin_idx", columns="method", values=PAIRED_METRIC)
                .sort_index()
            )
            for comp in PAIRED_COMPARATORS:
                diff = (piv[comp] - piv[PAIRED_REFERENCE]).to_numpy(dtype=float)
                stat, pval, kernel = hln_dm_test(diff, spec.overlap_lag_q)
                lo, hi = moving_block_bootstrap_ci(diff)
                nonzero = diff != 0.0
                rows.append(
                    {
                        "cadence": cad_id,
                        "outcome": outcome,
                        "ref_method": PAIRED_REFERENCE,
                        "comp_method": comp,
                        "metric": PAIRED_METRIC,
                        "n_origins": int(len(diff)),
                        "mean_diff": float(diff.mean()),
                        "ci95_lo": float(lo),
                        "ci95_hi": float(hi),
                        "win_rate_pct": float((diff > 0.0).mean() * 100.0),
                        "tie_rate_pct": float((~nonzero).mean() * 100.0),
                        "dm_lag_q": int(spec.overlap_lag_q),
                        "dm_kernel": kernel,
                        "dm_stat": float(stat),
                        "dm_p": float(pval),
                    }
                )
    out = pd.DataFrame(rows)
    out["dm_p_holm"] = holm_adjust(out["dm_p"].to_numpy(dtype=float))
    return out


# Point forecasts whose absolute log residuals are the split-conformal scores.
SHIFT_MODELS: tuple[str, ...] = ("dynasir", "arima", "persist_last", "persist_mean")
SHIFT_LEVELS: tuple[float, ...] = (0.5, 0.9, 0.95)


def calibration_score_shift(base_df: pd.DataFrame) -> pd.DataFrame:
    """Quantiles of the split-conformal and CQR scores on validation and on test origins.

    The split-conformal score is ``|log1p(y) - log1p(point)|`` and the 95% CQR
    score is ``max(log1p(q025) - log1p(y), log1p(y) - log1p(q975))`` pooled
    over horizon steps (falling back to the split-conformal score with
    ``raw_log_width_95_mean = 0.0`` for point-only models). Conformal coverage
    relies on calibration and test scores being exchangeable; this table shows
    how far the two periods are from that.
    """
    rows: list[dict[str, object]] = []
    for (cad_id, outcome), grp in base_df.groupby(["cadence", "outcome"], sort=True):
        ly = _log1p_pos(grp["y_obs"].to_numpy(dtype=float))
        for model in SHIFT_MODELS:
            lpt = _log1p_pos(grp[f"{model}_point"].to_numpy(dtype=float))
            score = np.abs(ly - lpt)
            if model in _QUANTILE_PREFIX:
                prefix = _QUANTILE_PREFIX[model]
                lo95 = _log1p_pos(grp[f"{prefix}_{_qname(0.025)}"].to_numpy(dtype=float))
                hi95 = _log1p_pos(grp[f"{prefix}_{_qname(0.975)}"].to_numpy(dtype=float))
                raw_log_w95 = hi95 - lo95
                cqr95_score = np.maximum(lo95 - ly, ly - hi95)
            else:
                raw_log_w95 = np.zeros(len(grp), dtype=float)
                cqr95_score = score
            for split in SPLITS:
                mask = (grp["split"] == split).to_numpy()
                vals = score[mask]
                row: dict[str, object] = {
                    "cadence": cad_id,
                    "outcome": outcome,
                    "model": model,
                    "split": split,
                    "n_scores": int(len(vals)),
                }
                for lv in SHIFT_LEVELS:
                    row[f"abs_log_residual_{_qname(lv)}"] = float(np.quantile(vals, lv))
                row["raw_log_width_95_mean"] = float(np.mean(raw_log_w95[mask]))
                row["cqr95_score_q950"] = float(np.quantile(cqr95_score[mask], 0.95))
                rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Single-origin benchmark (Table 1 / Figure 4): VAR-MC bands of stock dynasir
# ---------------------------------------------------------------------------

SINGLE_LEVELS: tuple[float, ...] = (0.025, 0.25, 0.5, 0.75, 0.975)
SINGLE_HORIZON = 12
SINGLE_WINDOW = 7
SINGLE_SPLIT_RATIO = 0.8


def run_single_origin_mc(n_paths: int = M_REPLICATES) -> pd.DataFrame:
    """VAR-MC percentile bands for the single-origin benchmark of Table 1.

    The stock ``dynasir`` configuration (independent logit rates, window 7,
    lag bound 3) is simulated at the 80% split of the submitted daily series.
    Output: one row per horizon step with the observed smoothed increments,
    the deterministic central forecast, and the 2.5th, 25th, 50th, 75th, and
    97.5th percentiles of the simulated incident cases, incident deaths, and
    active infections.
    """
    raw_df = load_frozen_owid("OWID_WRL", cadence="raw_daily_full", end_date=SUBMITTED_END_DATE)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        container = DataContainer(raw_df, window=SINGLE_WINDOW)
    data_fit = container.data[["C", "D", "I", "R", "N"]].dropna()
    n_train = int(len(data_fit) * SINGLE_SPLIT_RATIO)
    t_stop = data_fit.index[n_train - 1]
    test = data_fit.iloc[n_train : n_train + SINGLE_HORIZON]

    spec = dataclasses.replace(
        CADENCE_CONFIGS["daily_verified"],
        cadence_id="submitted_daily_single_origin",
        loader_cadence="raw_daily_full",
        end_date=SUBMITTED_END_DATE,
        horizon=SINGLE_HORIZON,
    )
    raw_tr = truncate_raw(raw_df, t_stop)
    variant = "stock_indep_logit"
    df_tr, fit_df = reconstruct_stage1_custom(raw_tr, spec, variant, SINGLE_WINDOW)
    rng = np.random.default_rng([MC_BASE_SEED, 9001])
    sim = simulate_incident_paths(df_tr, fit_df, spec, variant, DEFAULT_MAX_LAG, n_paths, rng)

    out = pd.DataFrame(
        {
            "step": np.arange(1, SINGLE_HORIZON + 1),
            "date": [d.strftime("%Y-%m-%d") for d in test.index],
            "t_stop": t_stop.strftime("%Y-%m-%d"),
            "n_paths": int(n_paths),
            "selected_var_lag": int(sim["selected_lag"]),
            "obs_inc_cases": _backward_increments(
                test["C"].to_numpy(dtype=float), float(data_fit["C"].iloc[n_train - 1])
            ),
            "obs_inc_deaths": _backward_increments(
                test["D"].to_numpy(dtype=float), float(data_fit["D"].iloc[n_train - 1])
            ),
            "obs_active_I": test["I"].to_numpy(dtype=float),
            "central_inc_cases": sim["point_cases"],
            "central_inc_deaths": sim["point_deaths"],
            "central_active_I": sim["point_active"],
        }
    )
    for name, key in (("inc_cases", "paths_cases"), ("inc_deaths", "paths_deaths"), ("active_I", "paths_active")):
        qs = np.quantile(sim[key], SINGLE_LEVELS, axis=0)
        for lv, arr in zip(SINGLE_LEVELS, qs):
            out[f"mc_{name}_{_qname(lv)}"] = np.asarray(arr, dtype=float)
    return out


def single_origin_coverage(single_df: pd.DataFrame) -> dict[str, float]:
    """Share (%) of the single-origin observations inside the VAR-MC bands."""
    out: dict[str, float] = {}
    for name, obs_col in (
        ("inc_cases", "obs_inc_cases"),
        ("inc_deaths", "obs_inc_deaths"),
        ("active_I", "obs_active_I"),
    ):
        y = single_df[obs_col].to_numpy(dtype=float)
        for tag, lo_lv, hi_lv in (("95", 0.025, 0.975), ("50", 0.25, 0.75)):
            lo = single_df[f"mc_{name}_{_qname(lo_lv)}"].to_numpy(dtype=float)
            hi = single_df[f"mc_{name}_{_qname(hi_lv)}"].to_numpy(dtype=float)
            out[f"{name}_{tag}"] = float(((y >= lo) & (y <= hi)).mean() * 100.0)
    return out


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------

FIG_METHODS: list[tuple[str, str, str, str]] = [
    ("dynasir_mc", "#1D4ED8", "o", "DynaSIR VAR-MC"),
    ("dynasir_mc_cqr", "#0F766E", "s", "DynaSIR VAR-MC + CQR"),
    ("dynasir_conformal", "#0284C7", "^", "DynaSIR point + conformal"),
    ("arima_native", "#D97706", "D", "ARIMA native"),
    ("arima_cqr", "#B45309", "v", "ARIMA native + CQR"),
    ("persist_mean_conformal", "#DB2777", "h", "Persistence (mean) + conformal"),
]

CADENCE_FIG_LABELS: dict[str, str] = {
    "daily_verified": "Verified daily, 7-day smoothed incidence",
    "weekly_2020_2026": "Native weekly, raw weekly counts",
}


def plot_probabilistic_evaluation(
    summary_df: pd.DataFrame, horizon_df: pd.DataFrame, out_path: Path = FIG_PATH
) -> None:
    """Render the 2x3 probabilistic evaluation figure.

    Rows are the two cadences. Columns: empirical against nominal coverage of
    the central 50%, 80%, and 95% intervals; empirical coverage of the 95%
    interval by horizon step; mean log-scale weighted interval score by
    method. Solid lines and filled bars are new cases, dashed lines and
    hatched bars new deaths.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 3, figsize=(17.0, 10.5))
    fig.suptitle(
        "Predictive-Interval Evaluation on Held-Out Rolling Origins (Incident Outcomes)",
        fontsize=14,
        fontweight="bold",
        y=0.99,
    )
    nominal = [int(_alpha_tag(a)) for a in sorted(INTERVAL_ALPHAS, reverse=True)]
    letters = iter("abcdef")
    for r_idx, cad_id in enumerate(CADENCE_CONFIGS):
        spec = CADENCE_CONFIGS[cad_id]
        s_sub = summary_df[summary_df["cadence"] == cad_id]
        h_sub = horizon_df[horizon_df["cadence"] == cad_id]
        k_origins = int(s_sub["n_origins"].iloc[0])
        unit = "days" if spec.freq == "D" else "weeks"

        ax = axes[r_idx, 0]
        ax.plot([40, 100], [40, 100], color="#64748B", linestyle=":", linewidth=1.2)
        for mkey, col, mk, _ in FIG_METHODS:
            for outcome, ls in (("cases", "-"), ("deaths", "--")):
                row = s_sub[(s_sub["method"] == mkey) & (s_sub["outcome"] == outcome)].iloc[0]
                emp = [float(row[f"coverage_{n}"]) for n in nominal]
                ax.plot(nominal, emp, color=col, linestyle=ls, marker=mk, markersize=5,
                        linewidth=1.7)
        ax.set_xticks(nominal)
        ax.set_xlim(45, 100)
        ax.set_ylim(0, 102)
        ax.set_xlabel("Nominal central coverage (%)", fontsize=10.5)
        ax.set_ylabel("Empirical coverage (%)", fontsize=10.5)
        ax.set_title(
            f"({next(letters)}) {CADENCE_FIG_LABELS[cad_id]} (K = {k_origins}):\n"
            "empirical against nominal coverage",
            fontsize=11,
            fontweight="bold",
        )
        ax.grid(True, alpha=0.3)

        ax = axes[r_idx, 1]
        ax.axhline(95.0, color="#64748B", linestyle=":", linewidth=1.2)
        for mkey, col, mk, _ in FIG_METHODS:
            for outcome, ls in (("cases", "-"), ("deaths", "--")):
                sub = h_sub[(h_sub["method"] == mkey) & (h_sub["outcome"] == outcome)]
                sub = sub.sort_values("horizon_step")
                ax.plot(sub["horizon_step"], sub["coverage_95"], color=col, linestyle=ls,
                        marker=mk, markersize=4.5, linewidth=1.6)
        ax.set_xticks(list(range(1, spec.horizon + 1)))
        ax.set_ylim(0, 102)
        ax.set_xlabel(f"Forecast horizon h ({unit})", fontsize=10.5)
        ax.set_ylabel("Empirical coverage of the 95% interval (%)", fontsize=10.5)
        ax.set_title(
            f"({next(letters)}) Coverage of the nominal 95% interval by horizon",
            fontsize=11,
            fontweight="bold",
        )
        ax.grid(True, alpha=0.3)

        ax = axes[r_idx, 2]
        ypos = np.arange(len(FIG_METHODS))[::-1].astype(float)
        for off, outcome, hatch, alpha_face in ((0.19, "cases", None, 0.85), (-0.19, "deaths", "//", 0.45)):
            vals = [
                float(
                    s_sub[(s_sub["method"] == mkey) & (s_sub["outcome"] == outcome)][
                        "mean_wis_log"
                    ].iloc[0]
                )
                for mkey, _, _, _ in FIG_METHODS
            ]
            ax.barh(ypos + off, vals, height=0.36, color=[c for _, c, _, _ in FIG_METHODS],
                    alpha=alpha_face, hatch=hatch, edgecolor="#0F172A", linewidth=0.6)
        ax.set_yticks(ypos)
        ax.set_yticklabels([lbl for _, _, _, lbl in FIG_METHODS], fontsize=8.8)
        ax.set_xlabel("Mean weighted interval score on the log(1 + y) scale", fontsize=10.5)
        ax.set_title(
            f"({next(letters)}) Weighted interval score (lower is better)",
            fontsize=11,
            fontweight="bold",
        )
        ax.grid(True, axis="x", alpha=0.3)

    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    handles = [
        Line2D([0], [0], color=col, marker=mk, linewidth=1.8, markersize=5.5, label=lbl)
        for _, col, mk, lbl in FIG_METHODS
    ]
    handles += [
        Line2D([0], [0], color="#0F172A", linestyle="-", linewidth=1.6, label="New cases (solid, filled)"),
        Line2D([0], [0], color="#0F172A", linestyle="--", linewidth=1.6, label="New deaths (dashed, hatched)"),
        Patch(facecolor="white", edgecolor="#0F172A", hatch="//", label="New deaths (bars)"),
        Line2D([0], [0], color="#64748B", linestyle=":", linewidth=1.2, label="Nominal level"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=9.2, frameon=False,
               bbox_to_anchor=(0.5, 0.0))
    plt.tight_layout(rect=[0, 0.06, 1, 0.965], h_pad=2.2)
    plt.savefig(out_path, dpi=300, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)


# ---------------------------------------------------------------------------
# LaTeX macros and tables
# ---------------------------------------------------------------------------

METHOD_TAGS: dict[str, str] = {
    "dynasir_mc": "McRaw",
    "dynasir_mc_cqr": "McCqr",
    "dynasir_conformal": "DynConf",
    "arima_native": "ArimaRaw",
    "arima_cqr": "ArimaCqr",
    "arima_conformal": "ArimaConf",
    "persist_last_conformal": "PersLastConf",
    "persist_mean_conformal": "PersMeanConf",
}
METHOD_TEX_LABELS: dict[str, str] = {
    "dynasir_mc": "DynaSIR VAR-MC (uncalibrated)",
    "dynasir_mc_cqr": "DynaSIR VAR-MC + CQR",
    "dynasir_conformal": "DynaSIR point + conformal",
    "arima_native": "ARIMA native (uncalibrated)",
    "arima_cqr": "ARIMA native + CQR",
    "arima_conformal": "ARIMA point + conformal",
    "persist_last_conformal": "Persistence (last) + conformal",
    "persist_mean_conformal": "Persistence (mean) + conformal",
}
CADENCE_TAGS: tuple[tuple[str, str], ...] = (
    ("daily_verified", "Daily"),
    ("weekly_2020_2026", "Weekly"),
)
CADENCE_TEX_LABELS: dict[str, str] = {
    "daily_verified": "Verified daily (7-day smoothed incidence)",
    "weekly_2020_2026": "Native weekly (raw weekly counts)",
}
OUTCOME_TAGS: dict[str, str] = {"cases": "Cases", "deaths": "Deaths"}
OUTCOME_TEX_LABELS: dict[str, str] = {"cases": "New cases", "deaths": "New deaths"}


def _fmt_num(val: float, decimals: int = 1) -> str:
    v = float(val)
    if not math.isfinite(v):
        return "$\\infty$"
    if abs(v) >= 1000.0:
        return f"{int(round(v)):,}"
    return f"{v:.{decimals}f}"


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


def _fmt_signed(value: float, dec: int = 3) -> str:
    """Signed number in math mode (a text-mode hyphen is not a minus sign)."""
    rounded = round(float(value), dec)
    if rounded == 0.0:
        rounded = 0.0
    return f"${rounded:.{dec}f}$"


def _fmt_ci(lo: float, hi: float, dec: int = 1) -> str:
    return f"$[{float(lo):.{dec}f}, {float(hi):.{dec}f}]$"


def _horizon_picks(spec: CadenceSpec) -> tuple[int, int, int]:
    """First, middle, and last horizon step of a cadence."""
    return 1, int(math.ceil(spec.horizon / 2)), int(spec.horizon)


def render_probabilistic_latex(
    summary_df: pd.DataFrame,
    horizon_df: pd.DataFrame,
    paired_df: pd.DataFrame,
    shift_df: pd.DataFrame,
    single_df: pd.DataFrame,
) -> str:
    """Render deterministic LaTeX macros and table rows from the derived frames."""
    shift_idx = shift_df.set_index(["cadence", "outcome", "model", "split"])
    sum_idx = summary_df.set_index(["cadence", "outcome", "method"])
    hz_idx = horizon_df.set_index(["cadence", "outcome", "method", "horizon_step"])
    pair_idx = paired_df.set_index(["cadence", "outcome", "comp_method"])

    lines: list[str] = [
        "% Auto-generated by src/scripts/probabilistic_rolling_benchmark.py; do not edit manually.",
    ]

    def macro(name: str, body: str) -> None:
        lines.append(f"\\newcommand{{\\{name}}}{{{body}}}")

    macro("ProbMCReplicates", str(int(single_df["n_paths"].iloc[0])))
    macro("ProbIntervalCount", str(len(INTERVAL_ALPHAS)))

    # Per-cadence metadata
    for cad_id, prefix in CADENCE_TAGS:
        spec = CADENCE_CONFIGS[cad_id]
        s_sub = summary_df[summary_df["cadence"] == cad_id]
        conf = s_sub[s_sub["n_calib_min"] > 0]
        macro(f"Prob{prefix}TestOrigins", str(int(s_sub["n_origins"].iloc[0])))
        macro(f"Prob{prefix}TotalSteps", str(int(s_sub["n_origins"].iloc[0]) * spec.horizon))
        macro(f"Prob{prefix}CalibMin", str(int(conf["n_calib_min"].min())))
        macro(f"Prob{prefix}BlockLen", str(int(s_sub["block_len"].iloc[0])))

    # Per cadence, outcome, and method summary macros
    for cad_id, prefix in CADENCE_TAGS:
        for outcome, otag in OUTCOME_TAGS.items():
            for mkey, mtag in METHOD_TAGS.items():
                row = sum_idx.loc[(cad_id, outcome, mkey)]
                base = f"Prob{prefix}{otag}{mtag}"
                macro(f"{base}Cov", f"{float(row['coverage_95']):.1f}")
                macro(f"{base}CovLo", f"{float(row['coverage_95_ci_lo']):.1f}")
                macro(f"{base}CovHi", f"{float(row['coverage_95_ci_hi']):.1f}")
                macro(f"{base}CovEighty", f"{float(row['coverage_80']):.1f}")
                macro(f"{base}CovFifty", f"{float(row['coverage_50']):.1f}")
                macro(f"{base}RelWidth", f"{float(row['median_rel_width_95']):.2f}")
                macro(f"{base}LogWidth", f"{float(row['mean_log_width_95']):.2f}")
                macro(f"{base}WisLog", f"{float(row['mean_wis_log']):.3f}")
                macro(f"{base}Wis", _fmt_num(float(row["mean_wis"]), 1))

    # Range of the CQR-calibrated DynaSIR coverage over the four panels
    cqr = summary_df[summary_df["method"] == "dynasir_mc_cqr"]
    macro("ProbPanelCount", str(int(len(cqr))))
    macro("ProbMcCqrCovMin", f"{float(cqr['coverage_95'].min()):.1f}")
    macro("ProbMcCqrCovMax", f"{float(cqr['coverage_95'].max()):.1f}")
    nominal_pct = (1.0 - PRIMARY_ALPHA) * 100.0
    inside = (cqr["coverage_95_ci_lo"] <= nominal_pct) & (cqr["coverage_95_ci_hi"] >= nominal_pct)
    macro("ProbMcCqrCiCoverNominal", str(int(inside.sum())))

    # Calibration-score shift between validation and test origins (DynaSIR point forecast and CQR)
    q_col = f"abs_log_residual_{_qname(0.95)}"
    for cad_id, prefix in CADENCE_TAGS:
        for outcome, otag in OUTCOME_TAGS.items():
            for split, stag in (("validation", "Val"), ("test", "Test")):
                srow = shift_idx.loc[(cad_id, outcome, "dynasir", split)]
                val = float(srow[q_col])
                macro(f"Prob{prefix}{otag}Score{stag}", f"{val:.2f}")
                macro(
                    f"Prob{prefix}{otag}CqrScore{stag}",
                    _fmt_signed(float(srow["cqr95_score_q950"]), 2),
                )
                macro(
                    f"Prob{prefix}{otag}RawLogWidth{stag}",
                    f"{float(srow['raw_log_width_95_mean']):.2f}",
                )

    # Paired-test macros
    comp_tags = {m: METHOD_TAGS[m] for m in PAIRED_COMPARATORS}
    macro("ProbPairedFamilySize", str(int(len(paired_df))))
    macro("ProbPairedSignificant", str(int((paired_df["dm_p_holm"] < 0.05).sum())))
    macro(
        "ProbPairedSignificantFavourRef",
        str(int(((paired_df["dm_p_holm"] < 0.05) & (paired_df["mean_diff"] > 0.0)).sum())),
    )
    for cad_id, prefix in CADENCE_TAGS:
        for outcome, otag in OUTCOME_TAGS.items():
            for comp, ctag in comp_tags.items():
                row = pair_idx.loc[(cad_id, outcome, comp)]
                base = f"ProbPair{prefix}{otag}{ctag}"
                macro(f"{base}Diff", _fmt_signed(float(row["mean_diff"]), 3))
                macro(f"{base}P", _fmt_p(float(row["dm_p"])))
                macro(f"{base}PHolm", _fmt_p(float(row["dm_p_holm"])))
                macro(f"{base}PHolmProse", _fmt_p_prose(float(row["dm_p_holm"]), "Holm"))

    # Single-origin macros (Table 1 origin, Figure 4)
    cov = single_origin_coverage(single_df)
    macro("ProbSingleHorizon", str(int(len(single_df))))
    macro("ProbSingleTStop", str(single_df["t_stop"].iloc[0]))
    for name, tag in (("inc_cases", "Cases"), ("inc_deaths", "Deaths"), ("active_I", "Active")):
        macro(f"ProbSingleCov{tag}", f"{cov[f'{name}_95']:.1f}")
        macro(f"ProbSingleCovFifty{tag}", f"{cov[f'{name}_50']:.1f}")
        inside = int(round(cov[f"{name}_95"] / 100.0 * len(single_df)))
        macro(f"ProbSingleInside{tag}", str(inside))
    last = single_df.iloc[-1]
    for name, tag in (("inc_cases", "Cases"), ("inc_deaths", "Deaths")):
        lo = float(last[f"mc_{name}_{_qname(0.025)}"])
        hi = float(last[f"mc_{name}_{_qname(0.975)}"])
        med = float(last[f"mc_{name}_{_qname(0.5)}"])
        macro(f"ProbSingleLast{tag}Lo", _fmt_num(lo, 1))
        macro(f"ProbSingleLast{tag}Hi", _fmt_num(hi, 1))
        macro(f"ProbSingleLast{tag}Median", _fmt_num(med, 1))
        macro(f"ProbSingleLast{tag}RelWidth", f"{(hi - lo) / max(med, 1.0) * 100.0:.1f}")

    # Main-text table: coverage, relative width, and log-scale WIS for both outcomes
    main_rows: list[str] = []
    for c_idx, (cad_id, _) in enumerate(CADENCE_TAGS):
        k_origins = int(sum_idx.loc[(cad_id, "cases", METHOD_KEYS[0]), "n_origins"])
        if c_idx > 0:
            main_rows.append("\\midrule")
        main_rows.append(
            f"\\multicolumn{{7}}{{l}}{{\\textit{{{CADENCE_TEX_LABELS[cad_id]}, $K = {k_origins}$}}}} \\\\"
        )
        best = {
            outcome: min(
                METHOD_KEYS, key=lambda m, o=outcome: float(sum_idx.loc[(cad_id, o, m), "mean_wis_log"])
            )
            for outcome in OUTCOMES
        }
        for mkey in METHOD_KEYS:
            cells = [METHOD_TEX_LABELS[mkey]]
            for outcome in OUTCOMES:
                row = sum_idx.loc[(cad_id, outcome, mkey)]
                wis = f"{float(row['mean_wis_log']):.3f}"
                if best[outcome] == mkey:
                    wis = f"\\textbf{{{wis}}}"
                cells += [
                    f"{float(row['coverage_95']):.1f}",
                    f"{float(row['median_rel_width_95']):.2f}",
                    wis,
                ]
            main_rows.append(" & ".join(cells) + " \\\\")
    lines.append("\\newcommand{\\ProbMainTableRows}{%")
    lines.extend(main_rows)
    lines.append("}")

    # Supplementary full table
    full_rows: list[str] = []
    first = True
    for cad_id, _ in CADENCE_TAGS:
        for outcome in OUTCOMES:
            k_origins = int(sum_idx.loc[(cad_id, outcome, METHOD_KEYS[0]), "n_origins"])
            if not first:
                full_rows.append("\\midrule")
            first = False
            full_rows.append(
                f"\\multicolumn{{10}}{{l}}{{\\textit{{{CADENCE_TEX_LABELS[cad_id]}, "
                f"{OUTCOME_TEX_LABELS[outcome].lower()}, $K = {k_origins}$}}}} \\\\"
            )
            for mkey in METHOD_KEYS:
                row = sum_idx.loc[(cad_id, outcome, mkey)]
                cells = [
                    METHOD_TEX_LABELS[mkey],
                    f"{float(row['coverage_95']):.1f}",
                    _fmt_ci(float(row["coverage_95_ci_lo"]), float(row["coverage_95_ci_hi"])),
                    f"{float(row['coverage_80']):.1f}",
                    f"{float(row['coverage_50']):.1f}",
                    f"{float(row['median_rel_width_95']):.2f}",
                    f"{float(row['mean_log_width_95']):.2f}",
                    _fmt_num(float(row["mean_interval_score_95"]), 1),
                    _fmt_num(float(row["mean_wis"]), 1),
                    f"{float(row['mean_wis_log']):.3f}",
                ]
                full_rows.append(" & ".join(cells) + " \\\\")
    lines.append("\\newcommand{\\ProbFullTableRows}{%")
    lines.extend(full_rows)
    lines.append("}")

    # Supplementary by-horizon table (first, middle, and last step)
    hz_rows: list[str] = []
    first = True
    for cad_id, _ in CADENCE_TAGS:
        spec = CADENCE_CONFIGS[cad_id]
        picks = _horizon_picks(spec)
        for outcome in OUTCOMES:
            if not first:
                hz_rows.append("\\midrule")
            first = False
            pick_txt = ", ".join(f"$h = {h}$" for h in picks)
            hz_rows.append(
                f"\\multicolumn{{7}}{{l}}{{\\textit{{{CADENCE_TEX_LABELS[cad_id]}, "
                f"{OUTCOME_TEX_LABELS[outcome].lower()}; steps {pick_txt}}}}} \\\\"
            )
            for mkey in METHOD_KEYS:
                cells = [METHOD_TEX_LABELS[mkey]]
                for h in picks:
                    cells.append(f"{float(hz_idx.loc[(cad_id, outcome, mkey, h), 'coverage_95']):.1f}")
                for h in picks:
                    cells.append(
                        f"{float(hz_idx.loc[(cad_id, outcome, mkey, h), 'mean_log_width_95']):.2f}"
                    )
                hz_rows.append(" & ".join(cells) + " \\\\")
    lines.append("\\newcommand{\\ProbHorizonTableRows}{%")
    lines.extend(hz_rows)
    lines.append("}")

    # Supplementary paired-test table
    pair_rows: list[str] = []
    first = True
    for cad_id, _ in CADENCE_TAGS:
        for outcome in OUTCOMES:
            if not first:
                pair_rows.append("\\midrule")
            first = False
            pair_rows.append(
                f"\\multicolumn{{7}}{{l}}{{\\textit{{{CADENCE_TEX_LABELS[cad_id]}, "
                f"{OUTCOME_TEX_LABELS[outcome].lower()}}}}} \\\\"
            )
            for comp in PAIRED_COMPARATORS:
                row = pair_idx.loc[(cad_id, outcome, comp)]
                kern = "" if str(row["dm_kernel"]) == "rectangular" else r"{}$^{\dagger}$"
                cells = [
                    METHOD_TEX_LABELS[comp],
                    _fmt_signed(float(row["mean_diff"]), 3),
                    _fmt_ci(float(row["ci95_lo"]), float(row["ci95_hi"]), 3),
                    f"{float(row['win_rate_pct']):.1f}",
                    f"{_fmt_signed(float(row['dm_stat']), 2)}{kern}",
                    _fmt_p(float(row["dm_p"])),
                    _fmt_p(float(row["dm_p_holm"])),
                ]
                pair_rows.append(" & ".join(cells) + " \\\\")
    lines.append("\\newcommand{\\ProbPairedTableRows}{%")
    lines.extend(pair_rows)
    lines.append("}")

    # Supplementary single-origin band table
    single_rows: list[str] = []
    for _, row in single_df.iterrows():
        cells = [str(row["date"])]
        for name in ("inc_cases", "inc_deaths"):
            cells += [
                _fmt_num(float(row[f"obs_{name}"]), 1),
                _fmt_num(float(row[f"central_{name}"]), 1),
                _fmt_num(float(row[f"mc_{name}_{_qname(0.5)}"]), 1),
                _fmt_num(float(row[f"mc_{name}_{_qname(0.025)}"]), 1),
                _fmt_num(float(row[f"mc_{name}_{_qname(0.975)}"]), 1),
            ]
        single_rows.append(" & ".join(cells) + " \\\\")
    lines.append("\\newcommand{\\ProbSingleTableRows}{%")
    lines.extend(single_rows)
    lines.append("}")

    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Output pipeline and command line
# ---------------------------------------------------------------------------


def derive_frames(
    base_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Intervals, per-origin scores, summary, by-horizon summary, paired tests, score shift."""
    interval_df = build_intervals(base_df)
    scored_df = score_intervals(interval_df)
    per_origin_df = aggregate_per_origin(scored_df)
    summary_df = summarize_scores(per_origin_df)
    horizon_df = summarize_by_horizon(scored_df)
    paired_df = compute_paired_tests(per_origin_df)
    shift_df = calibration_score_shift(base_df)
    return interval_df, per_origin_df, summary_df, horizon_df, paired_df, shift_df


def _write_all_outputs(base_df: pd.DataFrame, single_df: pd.DataFrame) -> None:
    """Derive every table, macro, and figure from the base forecasts and write them.

    Every artifact is first rendered to a temporary sibling file; the renames
    happen only after all of them were produced.
    """
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    LATEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    interval_df, per_origin_df, summary_df, horizon_df, paired_df, shift_df = derive_frames(
        base_df
    )
    latex_tex = render_probabilistic_latex(summary_df, horizon_df, paired_df, shift_df, single_df)

    staged: list[tuple[Path, Path]] = []

    def stage(path: Path, writer) -> None:
        tmp = path.with_name(path.stem + ".tmp" + path.suffix)
        writer(tmp)
        staged.append((tmp, path))

    stage(FIG_PATH, lambda t: plot_probabilistic_evaluation(summary_df, horizon_df, t))
    stage(BASE_CSV_PATH, lambda t: base_df.to_csv(t, index=False))
    stage(SINGLE_CSV_PATH, lambda t: single_df.to_csv(t, index=False))
    stage(INTERVAL_CSV_PATH, lambda t: interval_df.to_csv(t, index=False))
    stage(ORIGIN_CSV_PATH, lambda t: per_origin_df.to_csv(t, index=False))
    stage(SUMMARY_CSV_PATH, lambda t: summary_df.to_csv(t, index=False))
    stage(HORIZON_CSV_PATH, lambda t: horizon_df.to_csv(t, index=False))
    stage(PAIRED_CSV_PATH, lambda t: paired_df.to_csv(t, index=False))
    stage(SHIFT_CSV_PATH, lambda t: shift_df.to_csv(t, index=False))
    stage(LATEX_PATH, lambda t: t.write_text(latex_tex, encoding="utf-8"))
    for tmp, path in staged:
        os.replace(tmp, path)
    for path, n_rows in (
        (BASE_CSV_PATH, len(base_df)),
        (SINGLE_CSV_PATH, len(single_df)),
        (INTERVAL_CSV_PATH, len(interval_df)),
        (ORIGIN_CSV_PATH, len(per_origin_df)),
        (SUMMARY_CSV_PATH, len(summary_df)),
        (HORIZON_CSV_PATH, len(horizon_df)),
        (PAIRED_CSV_PATH, len(paired_df)),
        (SHIFT_CSV_PATH, len(shift_df)),
    ):
        print(f"[OK] Saved {path} ({n_rows} rows)", flush=True)
    print(f"[OK] Saved {LATEX_PATH}", flush=True)
    print(f"[OK] Saved {FIG_PATH}", flush=True)


def _run_render_stage() -> None:
    """Rebuild every derived artifact from the committed base and single-origin CSVs."""
    _write_all_outputs(_read_committed_csv(BASE_CSV_PATH), _read_committed_csv(SINGLE_CSV_PATH))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Probabilistic rolling-origin evaluation (#12): VAR Monte Carlo propagation, "
            "rolling conformal calibration, and coverage, width, and WIS scoring."
        )
    )
    parser.add_argument(
        "--stage",
        choices=("all", "render"),
        default="all",
        help=(
            "'all' recomputes the base forecasts at every origin and the single-origin "
            "Monte Carlo bands; 'render' only rebuilds the derived tables, macros, and "
            "figure from the committed base CSVs (no forecasting)."
        ),
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=min(4, os.cpu_count() or 1),
        help="Worker processes for the origins (results do not depend on it).",
    )
    args = parser.parse_args()
    silence_third_party_noise()
    if args.stage == "render":
        _run_render_stage()
        return
    base_df = run_base_forecasts(args.workers)
    single_df = run_single_origin_mc()
    # Round-trip through CSV text so that a full run and a later render agree byte for byte.
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _atomic_write(BASE_CSV_PATH, lambda t: base_df.to_csv(t, index=False))
    _atomic_write(SINGLE_CSV_PATH, lambda t: single_df.to_csv(t, index=False))
    _run_render_stage()


if __name__ == "__main__":
    main()

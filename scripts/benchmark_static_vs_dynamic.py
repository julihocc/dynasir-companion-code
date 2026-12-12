"""Benchmarking Script: Multi-Baseline Comparison for Dynamic SIRD (Issue #5).

Evaluates five forecasting paradigms on the pinned frozen OWID OWID_WRL series
(2020-01-04 to 2026-05-17 raw; 2,319 processed daily rows after 7-day causal
moving-average smoothing; 80/20 chronological split at 2025-02-07; 12-step
held-out horizon 2025-02-08 to 2025-02-19):
1. Dynamic SIRD (dynasir) - deterministic central VAR path (point|point|point)
   plus 27-scenario arithmetic ensemble mean diagnostic
2. Naive persistence baseline (cumulative carry-forward)
3. Static SIRD baseline (seeded differential_evolution endpoint projection)
4. ARIMA incidence baseline (AIC-selected ARMA on smoothed increments)
5. Linear trend extrapolation (OLS slope projected continuously from endpoint)

Both observed and predicted incident series are computed identically as backward
first differences anchored at the last observed training observation (2025-02-07).
Dynamic SIRD uses single-pass Model(full_container, stop=t_stop) so raw inputs are
truncated at t_stop via DataContainer.up_to without double-smoothing or boundary
look-ahead leakage.

Outputs:
- paper/companion_figures/benchmark/benchmark_multibaseline_results.csv
- paper/companion_figures/benchmark/benchmark_summary_ranked.csv
- paper/companion_figures/benchmark/benchmark_date_matched_predictions.csv
- paper/benchmark_comparison.csv
- paper/generated/benchmark_metrics.tex
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import odeint
from scipy.optimize import differential_evolution
from sklearn.metrics import mean_absolute_error, mean_squared_error

try:
    from statsmodels.tsa.arima.model import ARIMA
except ImportError:
    ARIMA = None

warnings.filterwarnings("ignore")

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from export_benchmark_latex import export_benchmark_latex  # noqa: E402
from frozen_owid_loader import SUBMITTED_END_DATE, load_frozen_owid  # noqa: E402

try:
    from dynasir import DataContainer, Model
except ImportError as exc:  # pragma: no cover
    print("ERROR: dynasir package not installed.")
    raise SystemExit(1) from exc


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _safe_mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = np.maximum(np.abs(y_true), 1.0)
    return float(np.mean(np.abs((y_true - y_pred) / denom)) * 100.0)


def _smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denom = np.abs(y_true) + np.abs(y_pred)
    return float(
        np.mean(np.where(denom == 0.0, 0.0, 200.0 * np.abs(y_true - y_pred) / denom))
    )


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mape": _safe_mape(y_true, y_pred),
        "smape": _smape(y_true, y_pred),
    }


def _calc_coverage(
    y_true: np.ndarray, lo: np.ndarray | None, hi: np.ndarray | None
) -> float | None:
    if lo is None or hi is None:
        return None
    n = min(len(y_true), len(lo), len(hi))
    if n == 0:
        return None
    inside = (y_true[:n] >= lo[:n]) & (y_true[:n] <= hi[:n])
    return float(np.mean(inside) * 100.0)


def _backward_increments(series: np.ndarray, anchor: float) -> np.ndarray:
    """Convert cumulative trajectory to period-over-period backward first differences."""
    arr = np.asarray(series, dtype=float)
    return np.diff(np.concatenate([[float(anchor)], arr]))


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

def ode_sird_static(y, t, beta, gamma, mu, population):
    susceptible, infected, recovered, deaths = y
    d_s = -beta * susceptible * infected / population
    d_i = beta * susceptible * infected / population - (gamma + mu) * infected
    d_r = gamma * infected
    d_d = mu * infected
    return [d_s, d_i, d_r, d_d]


def simulate_static_sird(s0, i0, r0, d0, population, beta, gamma, mu, days):
    y0 = [s0, i0, r0, d0]
    t = np.arange(0, days, 1)
    solution = odeint(ode_sird_static, y0, t, args=(beta, gamma, mu, population))
    return solution[:, 0], solution[:, 1], solution[:, 2], solution[:, 3]


def fit_static_sird(
    data_df: pd.DataFrame, split_ratio: float = 0.8, eval_steps: int = 12
) -> dict:
    n_train = int(len(data_df) * split_ratio)
    train = data_df.iloc[:n_train].copy()
    test = data_df.iloc[n_train:n_train + eval_steps].copy()

    population = float(train["N"].iloc[0])
    i0 = float(train["I"].iloc[0])
    r0 = float(train["R"].iloc[0])
    d0 = float(train["D"].iloc[0])
    s0 = float(population - i0 - r0 - d0)
    c_obs = train["C"].to_numpy()
    d_obs = train["D"].to_numpy()

    def objective(params):
        beta, gamma, mu = params
        try:
            _, i_sim, r_sim, d_sim = simulate_static_sird(
                s0, i0, r0, d0, population, beta, gamma, mu, len(train)
            )
            c_sim = i_sim + r_sim + d_sim
            return float(np.sum((c_sim - c_obs) ** 2) + np.sum((d_sim - d_obs) ** 2))
        except Exception:
            return 1e18

    bounds = [(1e-4, 0.999)] * 3
    result = differential_evolution(
        objective,
        bounds,
        seed=0,
        maxiter=1000,
        tol=1e-9,
        popsize=10,
        mutation=(0.5, 1.0),
        recombination=0.7,
        workers=1,
    )
    beta_fit, gamma_fit, mu_fit = result.x

    pop_e = float(train["N"].iloc[-1])
    i_e = float(train["I"].iloc[-1])
    r_e = float(train["R"].iloc[-1])
    d_e = float(train["D"].iloc[-1])
    s_e = float(pop_e - i_e - r_e - d_e)

    _, i_proj, r_proj, d_proj = simulate_static_sird(
        s_e, i_e, r_e, d_e, pop_e, beta_fit, gamma_fit, mu_fit, len(test) + 1
    )
    c_proj = i_proj + r_proj + d_proj
    c_anchor = float(train["C"].iloc[-1])
    d_anchor = float(train["D"].iloc[-1])
    c_pred = c_anchor + (c_proj[1:] - c_proj[0])
    d_pred = d_anchor + (d_proj[1:] - d_proj[0])

    return {
        "name": "Static SIRD",
        "short_key": "static_sird",
        "in_main_table": True,
        "point_forecast_type": "ode_endpoint_projection",
        "selected_var_lag": None,
        "train": train,
        "test": test,
        "pred": {"C": c_pred, "D": d_pred},
        "params": {"beta": float(beta_fit), "gamma": float(gamma_fit), "mu": float(mu_fit)},
    }


def fit_naive_persistence(
    data_df: pd.DataFrame, split_ratio: float = 0.8, eval_steps: int = 12
) -> dict:
    n_train = int(len(data_df) * split_ratio)
    train = data_df.iloc[:n_train].copy()
    test = data_df.iloc[n_train:n_train + eval_steps].copy()

    c_last = float(train["C"].iloc[-1])
    d_last = float(train["D"].iloc[-1])

    c_pred = np.full(len(test), c_last, dtype=float)
    d_pred = np.full(len(test), d_last, dtype=float)

    return {
        "name": "Naive Persistence",
        "short_key": "naive",
        "in_main_table": True,
        "point_forecast_type": "cumulative_carry_forward",
        "selected_var_lag": None,
        "train": train,
        "test": test,
        "pred": {"C": c_pred, "D": d_pred},
    }


def fit_linear_trend(
    data_df: pd.DataFrame, split_ratio: float = 0.8, eval_steps: int = 12
) -> dict:
    n_train = int(len(data_df) * split_ratio)
    train = data_df.iloc[:n_train].copy()
    test = data_df.iloc[n_train:n_train + eval_steps].copy()

    x_train = np.arange(len(train), dtype=float)
    c_coef = np.polyfit(x_train, train["C"].to_numpy(), deg=1)
    d_coef = np.polyfit(x_train, train["D"].to_numpy(), deg=1)

    c_anchor = float(train["C"].iloc[-1])
    d_anchor = float(train["D"].iloc[-1])
    steps_arr = np.arange(1, len(test) + 1, dtype=float)

    # Anchor linear extrapolation continuously at observed training endpoint so step 1
    # projects only the fitted linear slope instead of an unanchored OLS intercept jump.
    c_slope = max(float(c_coef[0]), 0.0)
    d_slope = max(float(d_coef[0]), 0.0)
    c_pred = c_anchor + c_slope * steps_arr
    d_pred = d_anchor + d_slope * steps_arr

    return {
        "name": "Linear Trend",
        "short_key": "linear_trend",
        "in_main_table": True,
        "point_forecast_type": "ols_slope_endpoint_anchored",
        "selected_var_lag": None,
        "train": train,
        "test": test,
        "pred": {"C": c_pred, "D": d_pred},
        "params": {
            "cases_slope": float(c_coef[0]),
            "deaths_slope": float(d_coef[0]),
            "cases_intercept_unanchored": float(c_coef[1]),
            "deaths_intercept_unanchored": float(d_coef[1]),
        },
    }


def _fit_best_arima_incidence(increments: np.ndarray):
    if ARIMA is None:
        raise RuntimeError("statsmodels is required for ARIMA Incidence")

    increments = np.asarray(increments, dtype=float).reshape(-1)
    increments = increments[np.isfinite(increments)]
    if len(increments) < 10:
        raise RuntimeError("not enough finite increments for ARIMA fitting")

    best_fit = None
    best_order = None
    best_aic = np.inf

    for p in range(4):
        for q in range(4):
            order = (p, 0, q)
            try:
                fit = ARIMA(
                    increments,
                    order=order,
                    enforce_stationarity=False,
                    enforce_invertibility=False,
                ).fit()
                if np.isfinite(fit.aic) and fit.aic < best_aic:
                    best_fit = fit
                    best_order = order
                    best_aic = float(fit.aic)
            except Exception:
                continue

    if best_fit is None or best_order is None:
        raise RuntimeError("all ARIMA orders failed")
    return best_fit, best_order, best_aic


ARIMA_LOGDIFF_MAX_ORDER = 3


def arima_optimizer_converged(fit) -> bool:
    """Whether the likelihood optimizer of a statsmodels fit reports convergence.

    Input: a fitted statsmodels results object. Output: ``True`` unless its
    ``mle_retvals`` dictionary reports ``converged = False``. statsmodels sets
    ``mle_retvals`` to ``None`` when no optimization runs (every parameter
    fixed); that case, a missing attribute, and a missing ``converged`` key all
    count as converged, because no optimizer failed.
    """
    retvals = getattr(fit, "mle_retvals", None) or {}
    return bool(retvals.get("converged", True))


def fit_best_arima_logdiff(increments: np.ndarray):
    """AIC-select ARIMA(p,1,q), p,q <= 3, on log1p of non-negative incidence.

    Epidemic incidence is non-stationary in level and multiplicative in scale, so
    the reference ARIMA comparator differences the log series once. (The legacy
    ARMA(p,0,q)-with-constant on untransformed levels, kept as ``arma_levels``
    for continuity with Table 1, reverts to the full-history sample mean.)
    Preference is given to fits whose likelihood optimizer reports convergence;
    returns (fit, order, aic, n_nonconverged_candidates).
    """
    y = np.log1p(np.maximum(np.asarray(increments, dtype=float).reshape(-1), 0.0))
    y = y[np.isfinite(y)]
    if len(y) < 10:
        raise RuntimeError("not enough finite increments for ARIMA fitting")

    best: tuple[bool, float, object, tuple[int, int, int]] | None = None
    n_nonconverged = 0
    for p_ord in range(ARIMA_LOGDIFF_MAX_ORDER + 1):
        for q_ord in range(ARIMA_LOGDIFF_MAX_ORDER + 1):
            order = (p_ord, 1, q_ord)
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    fit = ARIMA(y, order=order).fit()
            except Exception:
                continue
            if not np.isfinite(fit.aic):
                continue
            converged = arima_optimizer_converged(fit)
            if not converged:
                n_nonconverged += 1
            cand = (converged, float(fit.aic), fit, order)
            if best is None or (cand[0], -cand[1]) > (best[0], -best[1]):
                best = cand
    if best is None:
        raise RuntimeError("all ARIMA(p,1,q) orders failed")
    return best[2], best[3], best[1], n_nonconverged


def incidence_persistence_forecasts(
    increments: np.ndarray,
    steps: int,
    mean_steps: int,
    season_steps: int,
) -> dict[str, np.ndarray]:
    """Incidence-persistence forecasts for steps 1..H from raw increments <= t_0.

    Input: the raw incident series x_1..x_T observed at or before the origin,
    the horizon H, the trailing-mean length m, and the season length s.
    Output (each clipped at zero, since incidence is non-negative):
    - ``persist_last``: x_T for every step.
    - ``persist_mean``: mean(x_{T-m+1}..x_T) for every step.
    - ``seasonal_naive`` (only if s >= 2): x_{T-s+1+((h-1) mod s)} at step h.
    """
    x = np.nan_to_num(
        np.asarray(increments, dtype=float).reshape(-1), nan=0.0, posinf=0.0, neginf=0.0
    )
    need = max(1, int(mean_steps), int(season_steps))
    if len(x) < need:
        raise RuntimeError(f"Need at least {need} raw increments, found {len(x)}")
    out = {
        "persist_last": np.full(steps, max(float(x[-1]), 0.0), dtype=float),
        "persist_mean": np.full(
            steps, max(float(np.mean(x[-int(mean_steps):])), 0.0), dtype=float
        ),
    }
    if int(season_steps) >= 2:
        season = x[-int(season_steps):]
        out["seasonal_naive"] = np.maximum(
            np.array([season[h % int(season_steps)] for h in range(steps)], dtype=float), 0.0
        )
    return out


def _forecast_arima_cumulative(
    train_cumulative: pd.Series, steps: int
) -> tuple[np.ndarray, tuple[int, int, int], float]:
    cumulative = train_cumulative.astype(float).to_numpy()
    increments = np.diff(cumulative)
    increments = np.maximum(np.nan_to_num(increments, nan=0.0, posinf=0.0, neginf=0.0), 0.0)

    fit, order, aic = _fit_best_arima_incidence(increments)
    increment_forecast = np.asarray(fit.forecast(steps=steps), dtype=float).reshape(-1)
    increment_forecast = np.nan_to_num(increment_forecast, nan=0.0, posinf=0.0, neginf=0.0)
    increment_forecast = np.maximum(increment_forecast, 0.0)
    cumulative_forecast = cumulative[-1] + np.cumsum(increment_forecast)
    return cumulative_forecast, order, aic


def fit_arima_incidence(
    data_df: pd.DataFrame, split_ratio: float = 0.8, eval_steps: int = 12
) -> dict:
    n_train = int(len(data_df) * split_ratio)
    train = data_df.iloc[:n_train].copy()
    test = data_df.iloc[n_train:n_train + eval_steps].copy()

    c_pred, c_order, c_aic = _forecast_arima_cumulative(train["C"], len(test))
    d_pred, d_order, d_aic = _forecast_arima_cumulative(train["D"], len(test))

    return {
        "name": "ARMA on Levels (legacy specification)",
        "short_key": "arma_levels",
        "in_main_table": True,
        "point_forecast_type": "aic_arma_cumulated_increments",
        "selected_var_lag": None,
        "train": train,
        "test": test,
        "pred": {"C": c_pred, "D": d_pred},
        "params": {
            "cases_order": str(c_order),
            "cases_aic": c_aic,
            "deaths_order": str(d_order),
            "deaths_aic": d_aic,
        },
    }


def fit_arima_logdiff_incidence(
    data_df: pd.DataFrame, split_ratio: float = 0.8, eval_steps: int = 12
) -> dict:
    """Reference ARIMA: AIC-selected ARIMA(p,1,q) on log1p of smoothed incidence.

    Same specification as the rolling-origin comparator; the median forecast is
    back-transformed with expm1 and accumulated from the training endpoint.
    """
    n_train = int(len(data_df) * split_ratio)
    train = data_df.iloc[:n_train].copy()
    test = data_df.iloc[n_train:n_train + eval_steps].copy()

    pred: dict[str, np.ndarray] = {}
    params: dict[str, object] = {}
    for comp, tag in (("C", "cases"), ("D", "deaths")):
        cumulative = train[comp].astype(float).to_numpy()
        increments = np.maximum(
            np.nan_to_num(np.diff(cumulative), nan=0.0, posinf=0.0, neginf=0.0), 0.0
        )
        fit, order, aic, n_bad = fit_best_arima_logdiff(increments)
        with np.errstate(over="ignore"):
            f_inc = np.expm1(np.asarray(fit.forecast(steps=len(test)), dtype=float).reshape(-1))
        f_inc = np.maximum(np.nan_to_num(f_inc, nan=0.0, posinf=0.0, neginf=0.0), 0.0)
        pred[comp] = cumulative[-1] + np.cumsum(f_inc)
        params[f"{tag}_order"] = str(order)
        params[f"{tag}_aic"] = float(aic)
        params[f"{tag}_nonconverged_candidates"] = int(n_bad)

    return {
        "name": "ARIMA Incidence (log, d=1)",
        "short_key": "arima",
        "in_main_table": True,
        "point_forecast_type": "aic_arima_p1q_log1p_increments",
        "selected_var_lag": None,
        "train": train,
        "test": test,
        "pred": pred,
        "params": params,
    }


PERSISTENCE_MEAN_STEPS = 7
PERSISTENCE_SEASON_STEPS = 7

PERSISTENCE_LABELS: dict[str, tuple[str, str]] = {
    "persist_last": ("Incidence Persistence (last observed)", "raw_last_increment"),
    "persist_mean": ("Incidence Persistence (7-day mean)", "raw_trailing_mean_increment"),
    "seasonal_naive": ("Seasonal Naive Incidence (7-day)", "raw_seasonal_naive_increment"),
}


def fit_incidence_persistence(
    raw_df: pd.DataFrame,
    data_df: pd.DataFrame,
    split_ratio: float = 0.8,
    eval_steps: int = 12,
) -> list[dict]:
    """Incidence-persistence baselines from raw increments at or before t_stop.

    Input: the raw cumulative series and the smoothed benchmark frame (which
    fixes the split and the cumulative anchor). Output: one result per
    baseline (last observed raw increment, trailing 7-day mean of raw
    increments, 7-day seasonal naive), with cumulative paths accumulated from
    the smoothed training endpoint so that incident scoring matches the other
    rows.
    """
    n_train = int(len(data_df) * split_ratio)
    train = data_df.iloc[:n_train].copy()
    test = data_df.iloc[n_train:n_train + eval_steps].copy()
    t_stop = train.index[-1]
    raw_tr = raw_df.loc[raw_df.index <= t_stop]

    forecasts: dict[str, dict[str, np.ndarray]] = {}
    for comp in ("C", "D"):
        raw_inc = raw_tr[comp].astype(float).diff().to_numpy()[1:]
        by_model = incidence_persistence_forecasts(
            raw_inc, len(test), PERSISTENCE_MEAN_STEPS, PERSISTENCE_SEASON_STEPS
        )
        for key, f_inc in by_model.items():
            forecasts.setdefault(key, {})[comp] = float(train[comp].iloc[-1]) + np.cumsum(f_inc)

    results: list[dict] = []
    for key, (label, kind) in PERSISTENCE_LABELS.items():
        results.append(
            {
                "name": label,
                "short_key": key,
                "in_main_table": True,
                "point_forecast_type": kind,
                "selected_var_lag": None,
                "train": train,
                "test": test,
                "pred": forecasts[key],
            }
        )
    return results


def _extract_scenario_stacks(
    model: Model,
    train: pd.DataFrame,
    steps: int,
) -> dict[str, np.ndarray]:
    """Extract strictly the 27 SIRD scenario trajectories and quantile envelopes."""
    out: dict[str, np.ndarray] = {}
    for comp, prefix in (("C", "cases"), ("D", "deaths"), ("I", "active_I")):
        res_df = model.results[comp]
        scen_cols = [col for col in res_df.columns if "|" in col]
        if len(scen_cols) != 27:
            raise RuntimeError(f"Expected 27 scenario columns for {comp}, found {len(scen_cols)}")

        cum_stack = res_df[scen_cols].to_numpy(dtype=float)[:steps].T  # (27, steps)
        out[f"cum_{prefix}_q025"] = np.nanpercentile(cum_stack, 2.5, axis=0)
        out[f"cum_{prefix}_q25"] = np.nanpercentile(cum_stack, 25.0, axis=0)
        out[f"cum_{prefix}_q75"] = np.nanpercentile(cum_stack, 75.0, axis=0)
        out[f"cum_{prefix}_q975"] = np.nanpercentile(cum_stack, 97.5, axis=0)
        out[f"cum_{prefix}_min"] = np.nanmin(cum_stack, axis=0)
        out[f"cum_{prefix}_max"] = np.nanmax(cum_stack, axis=0)

        if comp in {"C", "D"}:
            anchor = float(train[comp].iloc[-1])
            inc_stack = np.diff(
                np.hstack([np.full((cum_stack.shape[0], 1), anchor), cum_stack]),
                axis=1,
            )
            out[f"inc_{prefix}_q025"] = np.nanpercentile(inc_stack, 2.5, axis=0)
            out[f"inc_{prefix}_q25"] = np.nanpercentile(inc_stack, 25.0, axis=0)
            out[f"inc_{prefix}_q75"] = np.nanpercentile(inc_stack, 75.0, axis=0)
            out[f"inc_{prefix}_q975"] = np.nanpercentile(inc_stack, 97.5, axis=0)
            out[f"inc_{prefix}_min"] = np.nanmin(inc_stack, axis=0)
            out[f"inc_{prefix}_max"] = np.nanmax(inc_stack, axis=0)

    return out


def fit_dynamic_sird(
    full_container: DataContainer,
    data_df: pd.DataFrame,
    split_ratio: float = 0.8,
    max_lag: int = 3,
    eval_steps: int = 12,
) -> tuple[dict, dict, dict[str, np.ndarray], Model]:
    n_train = int(len(data_df) * split_ratio)
    train = data_df.iloc[:n_train].copy()
    test = data_df.iloc[n_train:n_train + eval_steps].copy()
    t_stop = train.index[-1].strftime("%Y-%m-%d")

    # Single-pass truncation via DataContainer.up_to(stop): eliminates legacy
    # double-smoothing and boundary look-ahead across the train/test split.
    model = Model(full_container, stop=t_stop)
    model.create_model()
    model.fit_model(max_lag=max_lag)
    model.forecast(steps=len(test))
    model.run_simulations(n_jobs=1)
    model.generate_result()

    if not np.isclose(
        float(model.training_container.data["C"].iloc[-1]),
        float(train["C"].iloc[-1]),
        rtol=0.0,
        atol=1e-6,
    ):
        raise RuntimeError("Endpoint continuity check failed for Dynamic SIRD C anchor")
    if not np.isclose(
        float(model.training_container.data["D"].iloc[-1]),
        float(train["D"].iloc[-1]),
        rtol=0.0,
        atol=1e-6,
    ):
        raise RuntimeError("Endpoint continuity check failed for Dynamic SIRD D anchor")

    k_ar = int(getattr(getattr(model, "logit_ratios_model_fitted", None), "k_ar", 0))
    steps = len(test)
    scen_cols = [col for col in model.results["C"].columns if "|" in col]
    if len(scen_cols) != 27:
        raise RuntimeError(f"Expected 27 scenario columns, found {len(scen_cols)}")

    c_central = model.results["C"]["point|point|point"].to_numpy(dtype=float)[:steps]
    d_central = model.results["D"]["point|point|point"].to_numpy(dtype=float)[:steps]
    i_central = model.results["I"]["point|point|point"].to_numpy(dtype=float)[:steps]

    c_ens_mean = model.results["C"][scen_cols].mean(axis=1).to_numpy(dtype=float)[:steps]
    d_ens_mean = model.results["D"][scen_cols].mean(axis=1).to_numpy(dtype=float)[:steps]
    i_ens_mean = model.results["I"][scen_cols].mean(axis=1).to_numpy(dtype=float)[:steps]

    bands = _extract_scenario_stacks(model, train, steps)
    y_c_inc = _backward_increments(test["C"].to_numpy(), float(train["C"].iloc[-1]))
    y_d_inc = _backward_increments(test["D"].to_numpy(), float(train["D"].iloc[-1]))

    cov = {
        "cases_95": _calc_coverage(test["C"].to_numpy(), bands["cum_cases_q025"], bands["cum_cases_q975"]),
        "deaths_95": _calc_coverage(test["D"].to_numpy(), bands["cum_deaths_q025"], bands["cum_deaths_q975"]),
        "incident_cases_95": _calc_coverage(y_c_inc, bands["inc_cases_q025"], bands["inc_cases_q975"]),
        "incident_deaths_95": _calc_coverage(y_d_inc, bands["inc_deaths_q025"], bands["inc_deaths_q975"]),
    }

    central_res = {
        "name": "Dynamic SIRD (dynasir)",
        "short_key": "dynasir_central",
        "in_main_table": True,
        "point_forecast_type": "deterministic_central (point|point|point)",
        "selected_var_lag": k_ar,
        "train": train,
        "test": test,
        "pred": {"C": c_central, "D": d_central, "I": i_central},
        "coverage": cov,
    }
    ens_res = {
        "name": "Dynamic SIRD (ensemble mean)",
        "short_key": "dynasir_ens_mean",
        "in_main_table": False,
        "point_forecast_type": "27_scenario_arithmetic_mean",
        "selected_var_lag": k_ar,
        "train": train,
        "test": test,
        "pred": {"C": c_ens_mean, "D": d_ens_mean, "I": i_ens_mean},
        "coverage": cov,
    }
    return central_res, ens_res, bands, model


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def _incident_metrics(res: dict) -> dict[str, float]:
    """Compute incident (new-count) MAE, MAPE, and sMAPE via symmetric backward diffs."""
    test = res["test"]
    train = res["train"]
    out: dict[str, float] = {}
    for comp, suffix in (("C", "cases"), ("D", "deaths")):
        anchor = float(train[comp].iloc[-1])
        obs_cum = test[comp].to_numpy(dtype=float)
        pred_cum = np.asarray(res["pred"][comp], dtype=float)[: len(test)]
        inc_true = _backward_increments(obs_cum, anchor)
        inc_pred = _backward_increments(pred_cum, anchor)
        out[f"mae_incident_{suffix}"] = float(mean_absolute_error(inc_true, inc_pred))
        out[f"mape_incident_{suffix}"] = _safe_mape(inc_true, inc_pred)
        out[f"smape_incident_{suffix}"] = _smape(inc_true, inc_pred)
    return out


def build_results_table(results: list[dict]) -> pd.DataFrame:
    rows = []
    for res in results:
        test = res["test"]
        c_true = test["C"].to_numpy(dtype=float)
        d_true = test["D"].to_numpy(dtype=float)
        c_pred = np.asarray(res["pred"]["C"], dtype=float)[: len(test)]
        d_pred = np.asarray(res["pred"]["D"], dtype=float)[: len(test)]

        c_metrics = _compute_metrics(c_true, c_pred)
        d_metrics = _compute_metrics(d_true, d_pred)
        cov = res.get("coverage") or {}

        row = {
            "model": res["name"],
            "short_key": res["short_key"],
            "in_main_table": bool(res.get("in_main_table", True)),
            "point_forecast_type": res.get("point_forecast_type", ""),
            "selected_var_lag": res.get("selected_var_lag"),
            "horizon_days": int(len(test)),
            "mae_cases": c_metrics["mae"],
            "rmse_cases": c_metrics["rmse"],
            "mape_cases": c_metrics["mape"],
            "mae_deaths": d_metrics["mae"],
            "rmse_deaths": d_metrics["rmse"],
            "mape_deaths": d_metrics["mape"],
        }
        row.update(_incident_metrics(res))
        row["coverage_cases_95"] = cov.get("cases_95")
        row["coverage_deaths_95"] = cov.get("deaths_95")
        row["coverage_incident_cases_95"] = cov.get("incident_cases_95")
        row["coverage_incident_deaths_95"] = cov.get("incident_deaths_95")
        rows.append(row)

    return pd.DataFrame(rows)


def build_date_matched_predictions(
    raw_df: pd.DataFrame,
    all_results: list[dict],
    bands: dict[str, np.ndarray],
) -> pd.DataFrame:
    """Build exact 12-row date-matched CSV linking observations, predictions, and bands."""
    ref = all_results[0]
    train = ref["train"]
    test = ref["test"]
    t_stop = train.index[-1]
    c_anchor = float(train["C"].iloc[-1])
    d_anchor = float(train["D"].iloc[-1])

    raw_anchor_c = float(raw_df.loc[t_stop, "C"])
    raw_anchor_d = float(raw_df.loc[t_stop, "D"])
    raw_test = raw_df.loc[test.index]

    df = pd.DataFrame(
        {
            "step": np.arange(1, len(test) + 1, dtype=int),
            "date": test.index.strftime("%Y-%m-%d"),
            "raw_cum_cases": raw_test["C"].to_numpy(dtype=float),
            "raw_inc_cases": _backward_increments(raw_test["C"].to_numpy(dtype=float), raw_anchor_c),
            "raw_cum_deaths": raw_test["D"].to_numpy(dtype=float),
            "raw_inc_deaths": _backward_increments(raw_test["D"].to_numpy(dtype=float), raw_anchor_d),
            "obs_cum_cases": test["C"].to_numpy(dtype=float),
            "obs_inc_cases": _backward_increments(test["C"].to_numpy(dtype=float), c_anchor),
            "obs_cum_deaths": test["D"].to_numpy(dtype=float),
            "obs_inc_deaths": _backward_increments(test["D"].to_numpy(dtype=float), d_anchor),
            "obs_active_I": test["I"].to_numpy(dtype=float),
        }
    )

    for res in all_results:
        key = res["short_key"]
        c_pred = np.asarray(res["pred"]["C"], dtype=float)[: len(test)]
        d_pred = np.asarray(res["pred"]["D"], dtype=float)[: len(test)]
        df[f"{key}_cum_cases"] = c_pred
        df[f"{key}_inc_cases"] = _backward_increments(c_pred, c_anchor)
        df[f"{key}_cum_deaths"] = d_pred
        df[f"{key}_inc_deaths"] = _backward_increments(d_pred, d_anchor)
        if "I" in res["pred"]:
            df[f"{key}_active_I"] = np.asarray(res["pred"]["I"], dtype=float)[: len(test)]

    for band_name, values in sorted(bands.items()):
        df[band_name] = np.asarray(values, dtype=float)[: len(test)]

    return df


def calc_improvement(reference: float, candidate: float) -> float:
    if reference == 0:
        return np.nan
    return (reference - candidate) / reference * 100.0


def main() -> None:
    print("=" * 78)
    print("BENCHMARK: Single-Source Multi-Baseline Comparison for Dynamic SIRD (#5)")
    print("=" * 78)

    print("\n[1/5] Loading frozen OWID_WRL COVID-19 snapshot...")
    raw_df = load_frozen_owid(
        iso_code="OWID_WRL",
        cadence="raw_daily_full",
        end_date=SUBMITTED_END_DATE,
        verify=True,
    )
    print(f"Raw data shape: {raw_df.shape} ({raw_df.index[0].date()} to {raw_df.index[-1].date()})")

    print("\n[2/5] Preparing SIRD-ready dataset (7-day causal trailing moving average)...")
    container = DataContainer(raw_df, window=7)
    assert container.data is not None, "DataContainer produced no data"
    data_fit = container.data[["C", "D", "I", "R", "N"]].dropna()
    eval_steps = 12
    n_train = int(len(data_fit) * 0.8)
    print(
        f"Processed rows: {len(data_fit)} | train ends {data_fit.index[n_train - 1].date()} "
        f"| test {data_fit.index[n_train].date()} to {data_fit.index[n_train + eval_steps - 1].date()}"
    )

    print(f"\n[3/5] Fitting baselines (horizon = {eval_steps} days)...")
    static_res = fit_static_sird(data_fit, split_ratio=0.8, eval_steps=eval_steps)
    naive_res = fit_naive_persistence(data_fit, split_ratio=0.8, eval_steps=eval_steps)
    trend_res = fit_linear_trend(data_fit, split_ratio=0.8, eval_steps=eval_steps)
    arma_res = fit_arima_incidence(data_fit, split_ratio=0.8, eval_steps=eval_steps)
    arima_res = fit_arima_logdiff_incidence(data_fit, split_ratio=0.8, eval_steps=eval_steps)
    persistence_res = fit_incidence_persistence(
        raw_df, data_fit, split_ratio=0.8, eval_steps=eval_steps
    )
    print("  - Static SIRD: done")
    print("  - Naive persistence: done")
    print("  - Linear trend (endpoint-anchored): done")
    print(
        "  - ARIMA Incidence (log, d=1): done "
        f"(cases {arima_res['params']['cases_order']}, deaths {arima_res['params']['deaths_order']})"
    )
    print(
        "  - ARMA on levels (legacy specification): done "
        f"(cases {arma_res['params']['cases_order']}, deaths {arma_res['params']['deaths_order']})"
    )
    print("  - Incidence persistence (last observed, 7-day mean, 7-day seasonal naive): done")

    print("\n[4/5] Fitting single-pass leak-free Dynamic SIRD via Model(container, stop=t_stop)...")
    central_res, ens_res, bands, _ = fit_dynamic_sird(
        container, data_fit, split_ratio=0.8, max_lag=3, eval_steps=eval_steps
    )
    print(
        f"  - Dynamic SIRD: done (selected VAR lag={central_res['selected_var_lag']}, "
        f"27 scenarios)"
    )

    all_results = [
        naive_res,
        arima_res,
        arma_res,
        *persistence_res,
        trend_res,
        static_res,
        central_res,
        ens_res,
    ]

    print("\n[5/5] Building canonical CSVs and LaTeX macros...")
    results_df = build_results_table(all_results)
    ranked = results_df[results_df["in_main_table"]].sort_values(
        by=["mape_incident_cases", "mape_incident_deaths"], ascending=[True, True]
    ).reset_index(drop=True)
    date_matched_df = build_date_matched_predictions(raw_df, all_results, bands)

    repo_root = Path(__file__).resolve().parents[2]
    out_dir = repo_root / "paper" / "companion_figures" / "benchmark"
    out_dir.mkdir(parents=True, exist_ok=True)

    results_path = out_dir / "benchmark_multibaseline_results.csv"
    ranked_path = out_dir / "benchmark_summary_ranked.csv"
    date_matched_path = out_dir / "benchmark_date_matched_predictions.csv"
    results_df.to_csv(results_path, index=False)
    ranked.to_csv(ranked_path, index=False)
    date_matched_df.to_csv(date_matched_path, index=False)

    st = results_df[results_df["short_key"] == "static_sird"].iloc[0]
    dy = results_df[results_df["short_key"] == "dynasir_central"].iloc[0]
    metric_keys = [
        ("MAE (Cases)", "mae_cases"),
        ("RMSE (Cases)", "rmse_cases"),
        ("MAPE (Cases) %", "mape_cases"),
        ("MAE (Deaths)", "mae_deaths"),
        ("RMSE (Deaths)", "rmse_deaths"),
        ("MAPE (Deaths) %", "mape_deaths"),
        ("MAE Incident Cases", "mae_incident_cases"),
        ("MAPE Incident Cases %", "mape_incident_cases"),
        ("MAE Incident Deaths", "mae_incident_deaths"),
        ("MAPE Incident Deaths %", "mape_incident_deaths"),
    ]
    comparison_df = pd.DataFrame(
        {
            "Metric": [label for label, _ in metric_keys],
            "Static SIRD": [st[key] for _, key in metric_keys],
            "Dynamic SIRD": [dy[key] for _, key in metric_keys],
            "Improvement": [calc_improvement(st[key], dy[key]) for _, key in metric_keys],
        }
    )
    cmp_path = repo_root / "paper" / "benchmark_comparison.csv"
    comparison_df.to_csv(cmp_path, index=False)

    tex_path = export_benchmark_latex(
        results_path=results_path,
        date_matched_path=date_matched_path,
        latex_out_path=repo_root / "paper" / "generated" / "benchmark_metrics.tex",
    )

    print("\nRANKING BY INCIDENT CASE MAPE (primary models):")
    print(
        ranked[
            [
                "model",
                "mae_incident_cases",
                "mape_incident_cases",
                "mae_incident_deaths",
                "mape_incident_deaths",
                "coverage_cases_95",
            ]
        ].to_string(index=False)
    )
    print(f"\nSaved: {results_path}")
    print(f"Saved: {ranked_path}")
    print(f"Saved: {date_matched_path}")
    print(f"Saved: {cmp_path}")
    print(f"Saved: {tex_path}")


if __name__ == "__main__":
    main()

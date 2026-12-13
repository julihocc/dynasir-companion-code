"""Offline tests for the probabilistic rolling-origin evaluation (#12).

Covered: closed forms of the interval score, the weighted interval score, and
the finite-sample conformal quantile; marginal coverage of split-conformal
intervals on exchangeable synthetic data; causality of the rolling calibration
set and of the base forecasts; agreement of the zero-noise Monte Carlo path
with the rolling-origin point forecast; seed reproducibility; regeneration of
every derived CSV and of the LaTeX macros from the committed base forecasts;
and the wiring of the manuscript, the supplementary information, and Figure 4
to one definition of the 2.5th to 97.5th percentile band.
"""

from __future__ import annotations

import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = REPO_ROOT / "src" / "scripts"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import probabilistic_rolling_benchmark as prb  # noqa: E402
import regenerate_main_figures as rmf  # noqa: E402
import rolling_origin_benchmark as rob  # noqa: E402
from frozen_owid_loader import load_frozen_owid  # noqa: E402
from probabilistic_rolling_benchmark import (  # noqa: E402
    BASE_CSV_PATH,
    FIG_PATH,
    HORIZON_CSV_PATH,
    INTERVAL_ALPHAS,
    INTERVAL_CSV_PATH,
    LATEX_PATH,
    M_REPLICATES,
    METHOD_KEYS,
    ORIGIN_CSV_PATH,
    PAIRED_COMPARATORS,
    PAIRED_CSV_PATH,
    QUANTILE_LEVELS,
    SHIFT_CSV_PATH,
    SINGLE_CSV_PATH,
    SUMMARY_CSV_PATH,
    TUNED_VARIANT,
    build_intervals,
    conformal_quantile,
    cqr_interval,
    derive_frames,
    interval_score,
    load_tuned_params,
    native_target,
    render_probabilistic_latex,
    run_single_origin_mc,
    simulate_incident_paths,
    simulate_latent_paths,
    split_conformal_interval,
    weighted_interval_score,
)
from rolling_origin_benchmark import (  # noqa: E402
    CADENCE_CONFIGS,
    build_origins,
    forecast_var_from_stage1,
    holm_adjust,
    perturb_post_origin,
    preprocess_data,
    reconstruct_stage1_custom,
    truncate_raw,
)

DATE_MATCHED_PATH = (
    REPO_ROOT / "paper" / "companion_figures" / "benchmark" / "benchmark_date_matched_predictions.csv"
)
# Relative tolerance for recomputed Monte Carlo quantiles across platforms.
MC_CSV_REL_TOL = 1e-6
# A negative zero in generated TeX: -0, -0.0, -0.00, ... (not -0.05, 2023-02-01, or 10--0.5).
NEGATIVE_ZERO_RE = re.compile(r"(?<![0-9A-Za-z-])-0(?:\.0+)?(?![0-9.])")


def _read_csv(path: Path) -> pd.DataFrame:
    """Read a committed artifact with exact float round-tripping."""
    return pd.read_csv(path, float_precision="round_trip")


def _load(cad_id: str) -> tuple[prb.CadenceSpec, pd.DataFrame, list[pd.Timestamp], list[pd.Timestamp]]:
    spec = CADENCE_CONFIGS[cad_id]
    raw_df = load_frozen_owid(spec.iso_code, spec.loader_cadence, end_date=spec.end_date, verify=True)
    df_ref = preprocess_data(raw_df, window=spec.w_ref, frequency=spec.freq)
    val_origins, test_origins = build_origins(df_ref.index, spec)
    return spec, raw_df, val_origins, test_origins


def _pinball(q: np.ndarray, y: np.ndarray, tau: float) -> np.ndarray:
    return (np.where(y <= q, 1.0, 0.0) - tau) * (q - y)


# ---------------------------------------------------------------------------
# Scoring rules and conformal quantiles: closed forms
# ---------------------------------------------------------------------------


def test_interval_score_closed_forms() -> None:
    """Width plus 2/alpha times the distance to the violated bound."""
    assert interval_score(np.array([2.0]), np.array([6.0]), np.array([4.0]), 0.5)[0] == 4.0
    assert interval_score(np.array([2.0]), np.array([6.0]), np.array([7.0]), 0.5)[0] == 8.0
    assert interval_score(np.array([2.0]), np.array([6.0]), np.array([1.0]), 0.05)[0] == 44.0


def test_weighted_interval_score_equals_mean_pinball_loss() -> None:
    """WIS with K intervals is the sum of the 2K + 1 pinball losses over K + 1/2."""
    rng = np.random.default_rng(12)
    n = 500
    y = rng.lognormal(3.0, 1.0, n)
    center = rng.lognormal(3.0, 1.0, n)
    bounds: dict[float, tuple[np.ndarray, np.ndarray]] = {}
    total = _pinball(center, y, 0.5)
    for alpha, spread in zip(INTERVAL_ALPHAS, (3.0, 2.0, 1.0)):
        lo = center - spread * rng.uniform(0.5, 2.0, n)
        hi = center + spread * rng.uniform(0.5, 2.0, n)
        bounds[alpha] = (lo, hi)
        total = total + _pinball(lo, y, alpha / 2.0) + _pinball(hi, y, 1.0 - alpha / 2.0)
    expected = total / (len(INTERVAL_ALPHAS) + 0.5)
    assert np.allclose(weighted_interval_score(center, bounds, y), expected, rtol=1e-12, atol=1e-12)
    # With no interval the score is the absolute error of the median.
    assert np.allclose(weighted_interval_score(center, {}, y), np.abs(y - center))


def test_conformal_quantile_finite_sample_rule() -> None:
    """Rank ceil((n + 1)(1 - alpha)); infinite when the rank exceeds n."""
    scores = np.arange(1.0, 20.0)  # n = 19
    assert conformal_quantile(scores, 0.05) == 19.0
    assert conformal_quantile(scores[:18], 0.05) == math.inf
    assert conformal_quantile(scores[:18], 1.0 / 19.0 - 1e-11) == math.inf
    assert conformal_quantile(np.arange(1.0, 40.0), 0.05) == 38.0
    assert conformal_quantile(np.array([3.0, 1.0, 2.0]), 0.5) == 2.0
    assert conformal_quantile(np.arange(1.0, 10.0), 0.2) == 8.0
    assert conformal_quantile(np.empty(0), 0.5) == math.inf
    lo, hi = split_conformal_interval(10.0, np.ones(5), np.ones(5), 0.05)
    assert lo == 0.0 and hi == math.inf


def test_split_conformal_covers_at_the_nominal_rate_on_exchangeable_data() -> None:
    """Marginal coverage lies in [1 - alpha, 1 - alpha + 1/(n + 1)] up to sampling error."""
    rng = np.random.default_rng(2026)
    n_cal, n_trials, alpha = 39, 4000, 0.05
    hits = 0
    for _ in range(n_trials):
        point = rng.lognormal(6.0, 0.5, n_cal + 1)
        obs = point * np.exp(rng.standard_t(4, n_cal + 1) * 0.3)
        lo, hi = split_conformal_interval(point[-1], point[:-1], obs[:-1], alpha)
        hits += int(lo <= obs[-1] <= hi)
    cover = hits / n_trials
    se = math.sqrt(0.95 * 0.05 / n_trials)
    assert 1.0 - alpha - 4.0 * se <= cover <= 1.0 - alpha + 1.0 / (n_cal + 1) + 4.0 * se


def test_cqr_widens_narrows_and_never_crosses() -> None:
    """A positive score quantile widens, a negative one narrows, crossing collapses."""
    n = 39
    lower = np.full(n, 100.0)
    upper = np.full(n, 400.0)
    # Observations exactly on the upper bound: zero scores, interval unchanged.
    lo, hi = cqr_interval(100.0, 400.0, lower, upper, upper.copy(), 0.05)
    assert np.isclose(lo, 100.0) and np.isclose(hi, 400.0)
    # Observations far above the upper bound: the interval widens on both sides.
    lo, hi = cqr_interval(100.0, 400.0, lower, upper, np.full(n, 800.0), 0.05)
    assert lo < 100.0 and hi > 400.0
    assert np.isclose(np.log1p(hi) - np.log1p(400.0), np.log1p(800.0) - np.log1p(400.0))
    # Observations at the log-scale centre: the interval narrows but stays ordered.
    mid = float(np.expm1(0.5 * (np.log1p(100.0) + np.log1p(400.0))))
    lo, hi = cqr_interval(100.0, 400.0, lower, upper, np.full(n, mid), 0.05)
    assert np.isclose(lo, mid) and np.isclose(hi, mid)
    lo, hi = cqr_interval(100.0, 110.0, lower, upper, np.full(n, mid), 0.05)
    assert lo <= hi


# ---------------------------------------------------------------------------
# Committed artifacts regenerate from the base forecasts
# ---------------------------------------------------------------------------


def test_probabilistic_artifacts_exist_and_are_complete() -> None:
    """All CSVs, the figure, and the macro file exist; no missing or infinite value."""
    for path in (
        BASE_CSV_PATH,
        INTERVAL_CSV_PATH,
        ORIGIN_CSV_PATH,
        SUMMARY_CSV_PATH,
        HORIZON_CSV_PATH,
        PAIRED_CSV_PATH,
        SHIFT_CSV_PATH,
        SINGLE_CSV_PATH,
        FIG_PATH,
        LATEX_PATH,
    ):
        assert path.is_file(), f"Missing {path}"
    base = _read_csv(BASE_CSV_PATH)
    intervals = _read_csv(INTERVAL_CSV_PATH)
    shift = _read_csv(SHIFT_CSV_PATH)
    single = _read_csv(SINGLE_CSV_PATH)
    for df in (base, intervals, shift, single):
        assert not df.isna().any().any()
        assert np.isfinite(df.select_dtypes(include="number").to_numpy(dtype=float)).all()

    tuned = load_tuned_params()
    for cad_id, spec in CADENCE_CONFIGS.items():
        _, _, val_origins, test_origins = _load(cad_id)
        sub = base[base["cadence"] == cad_id]
        assert set(sub["target_type"]) == {native_target(spec, tuned[cad_id][0])}
        for split, origins in (("validation", val_origins), ("test", test_origins)):
            got = sorted(sub.loc[sub["split"] == split, "t_stop"].unique())
            assert got == [t.strftime("%Y-%m-%d") for t in origins]
        assert len(sub) == (len(val_origins) + len(test_origins)) * spec.horizon * 2
        # Model quantiles are ordered at every row.
        for prefix in ("dynasir_mc", "arima"):
            q = sub[[f"{prefix}_{prb._qname(lv)}" for lv in QUANTILE_LEVELS]].to_numpy(dtype=float)
            assert (np.diff(q, axis=1) >= -1e-9).all(), prefix
        iv = intervals[intervals["cadence"] == cad_id]
        assert len(iv) == len(test_origins) * spec.horizon * 2 * len(METHOD_KEYS)
    # Nested central intervals anchored around the predictive median.
    assert (intervals["lower_95"] <= intervals["lower_80"] + 1e-9).all()
    assert (intervals["lower_80"] <= intervals["lower_50"] + 1e-9).all()
    assert (intervals["lower_50"] <= intervals["median"] + 1e-9).all()
    assert (intervals["median"] <= intervals["upper_50"] + 1e-9).all()
    assert (intervals["upper_50"] <= intervals["upper_80"] + 1e-9).all()
    assert (intervals["upper_80"] <= intervals["upper_95"] + 1e-9).all()


def test_inside_out_nesting_keeps_median_inside_skewed_cqr_intervals() -> None:
    """Negative CQR scores narrowing an asymmetric [q250, q750] still contain the median."""
    n_val = 39
    t_stops = pd.date_range("2022-01-02", periods=n_val + 1, freq="7D")
    rows: list[dict[str, object]] = []
    for idx, t0 in enumerate(t_stops):
        rows.append(
            {
                "cadence": "weekly_2020_2026",
                "target_type": "raw",
                "split": "validation" if idx < n_val else "test",
                "origin_idx": idx if idx < n_val else 0,
                "t_stop": t0.strftime("%Y-%m-%d"),
                "horizon_step": 1,
                "target_date": (t0 + pd.Timedelta(days=7)).strftime("%Y-%m-%d"),
                "outcome": "cases",
                "y_obs": 250.0,
                "dynasir_point": 102.0,
                "dynasir_mc_q025": 90.0,
                "dynasir_mc_q100": 95.0,
                "dynasir_mc_q250": 100.0,
                "dynasir_mc_q500": 102.0,
                "dynasir_mc_q750": 400.0,
                "dynasir_mc_q900": 450.0,
                "dynasir_mc_q975": 500.0,
                "arima_point": 200.0,
                "arima_q025": 100.0,
                "arima_q100": 120.0,
                "arima_q250": 150.0,
                "arima_q500": 200.0,
                "arima_q750": 260.0,
                "arima_q900": 320.0,
                "arima_q975": 400.0,
                "persist_last_point": 200.0,
                "persist_mean_point": 200.0,
            }
        )
    iv = build_intervals(pd.DataFrame(rows))
    cqr_row = iv[iv["method"] == "dynasir_mc_cqr"].iloc[0]
    assert (
        cqr_row["lower_95"]
        <= cqr_row["lower_80"]
        <= cqr_row["lower_50"]
        <= cqr_row["median"]
        <= cqr_row["upper_50"]
        <= cqr_row["upper_80"]
        <= cqr_row["upper_95"]
    )


def test_simulate_latent_paths_handles_rank_deficient_covariance() -> None:
    """Rank-deficient PSD covariance falls back to eigh; negative eigenvalues raise."""
    proc = prb.LatentProcess(
        cols=("col_a", "col_b"),
        varying_cols=("col_a", "col_b"),
        const_values={},
        intercept=np.zeros(2),
        coefs=np.zeros((1, 2, 2)),
        sigma_u=np.array([[0.04, 0.04], [0.04, 0.04]]),
        history=np.zeros((1, 2)),
        var_path="full_var",
    )
    paths = simulate_latent_paths(proc, 5, 25, np.random.default_rng(7))
    assert paths.shape == (25, 5, 2)
    assert np.isfinite(paths).all()
    assert float(np.std(paths[:, 0, 0])) > 0.0
    assert np.allclose(paths[:, :, 0], paths[:, :, 1])

    bad_proc = prb.LatentProcess(
        cols=("col_a", "col_b"),
        varying_cols=("col_a", "col_b"),
        const_values={},
        intercept=np.zeros(2),
        coefs=np.zeros((1, 2, 2)),
        sigma_u=np.array([[1.0, 0.0], [0.0, -0.1]]),
        history=np.zeros((1, 2)),
        var_path="full_var",
    )
    with pytest.raises(ValueError, match="not positive semidefinite"):
        simulate_latent_paths(bad_proc, 5, 10, np.random.default_rng(7))


def test_simulate_latent_paths_without_lags_matches_independent_draws() -> None:
    """A Stage 2 process with no lag is the intercept plus fresh correlated noise.

    Every step must equal ``intercept + e_h @ chol.T`` with ``e_h`` the next
    standard-normal block of the same generator and ``chol`` the Cholesky
    factor of a non-diagonal covariance: no carry-over between steps, the
    right transpose, and the constant column untouched.
    """
    intercept = np.array([-2.5, -4.0])
    sigma_u = np.array([[0.04, 0.012], [0.012, 0.01]])
    proc = prb.LatentProcess(
        cols=("log_alpha", "rho", "omega"),
        varying_cols=("log_alpha", "omega"),
        const_values={"rho": -3.0},
        intercept=intercept,
        coefs=np.empty((0, 2, 2)),
        sigma_u=sigma_u,
        history=np.empty((0, 2)),
        var_path="partial_var",
    )
    assert proc.k_ar == 0

    z0 = simulate_latent_paths(proc, 6, 3, rng=None)
    assert np.array_equal(z0[:, :, 0], np.full((3, 6), -2.5))
    assert np.array_equal(z0[:, :, 1], np.full((3, 6), -3.0))
    assert np.array_equal(z0[:, :, 2], np.full((3, 6), -4.0))

    n_paths, steps = 50, 6
    z = simulate_latent_paths(proc, steps, n_paths, rng=np.random.default_rng(3))
    ref_rng = np.random.default_rng(3)
    chol = np.linalg.cholesky(sigma_u)
    expected = np.stack(
        [intercept + ref_rng.standard_normal((n_paths, 2)) @ chol.T for _ in range(steps)],
        axis=1,
    )
    assert np.all(z[:, :, 1] == -3.0)
    assert np.allclose(z[:, :, [0, 2]], expected, rtol=1e-12, atol=1e-12)


def test_stage2_fallback_branches_zero_noise_parity_with_harness() -> None:
    """full_var, partial_var, autoreg, and constant branches match the harness.

    The VAR branches choose their lag by AIC, so with lag bound 2 the test
    accepts any lag up to the bound and only requires the harness to select
    the same one. With lag bound 0 AIC has no choice, which covers the zero-lag
    branch of ``fit_latent_process`` whatever AIC selects at bound 2. The
    fixed-order autoregression and the constant branch have known lags.
    """
    df_tr = pd.DataFrame(
        {
            "S": [9.9e5],
            "I": [2.0e3],
            "R": [7.8e3],
            "D": [200.0],
            "N": [1.0e6],
            "C": [1.0e4],
        },
        index=pd.DatetimeIndex([pd.Timestamp("2022-06-01")]),
    )
    row0 = df_tr.loc[df_tr.index[-1]]
    spec = CADENCE_CONFIGS["weekly_2020_2026"]
    variant = TUNED_VARIANT
    rng = np.random.default_rng(0)
    base_noise = rng.normal(0.0, 0.05, size=(100, 3)) + np.array([[-2.5, -2.5, -4.0]])
    idx = pd.date_range(end="2022-05-25", periods=100, freq="W-SUN")

    # (branch, constant columns, lag bound, expected lag or None for an AIC choice)
    cases: list[tuple[str, dict[str, float], int, int | None]] = [
        ("full_var", {}, 2, None),
        ("full_var", {}, 0, 0),
        ("partial_var", {"omega": -4.0}, 2, None),
        ("partial_var", {"omega": -4.0}, 0, 0),
        ("autoreg", {"rho": -2.5, "omega": -4.0}, 2, 2),
        ("constant", {"log_alpha": -2.5, "rho": -2.5, "omega": -4.0}, 2, 0),
    ]
    for expected_path, overrides, max_lag, expected_k_ar in cases:
        fit_df = pd.DataFrame(base_noise.copy(), index=idx, columns=["log_alpha", "rho", "omega"])
        for col, val in overrides.items():
            fit_df[col] = val

        proc = prb.fit_latent_process(fit_df, max_lag)
        assert proc.var_path == expected_path
        if expected_k_ar is not None:
            assert proc.k_ar == expected_k_ar

        _, _, pt_c, pt_d, info = forecast_var_from_stage1(df_tr, fit_df, spec, variant, max_lag)
        assert proc.var_path == info["var_path"]
        assert proc.k_ar == info["selected_lag"]
        assert 0 <= proc.k_ar <= int(info["lag_bound"])
        assert proc.history.shape == (proc.k_ar, len(proc.varying_cols))

        z0 = simulate_latent_paths(proc, spec.horizon, 1, rng=None)
        a0, b0, g0 = prb._latent_paths_to_rates(z0, proc.cols, variant)
        c0, d0, _ = prb._integrate_paths(row0, a0, b0, g0, variant)
        for sim_arr, ref_arr in ((c0[0], pt_c), (d0[0], pt_d)):
            rel = float(np.max(np.abs(sim_arr - ref_arr) / np.maximum(np.abs(ref_arr), 1.0)))
            assert rel <= prb.MC_PARITY_REL_TOL

        sim = simulate_incident_paths(
            df_tr, fit_df, spec, variant, max_lag, 25, np.random.default_rng(11)
        )
        assert sim["paths_cases"].shape == (25, spec.horizon)
        assert np.isfinite(sim["paths_cases"]).all() and (sim["paths_cases"] >= 0.0).all()
        assert np.isfinite(sim["paths_deaths"]).all() and (sim["paths_deaths"] >= 0.0).all()

        z_stoch = simulate_latent_paths(proc, spec.horizon, 20, rng=np.random.default_rng(9))
        if expected_path == "partial_var":
            assert np.all(z_stoch[:, :, 2] == -4.0)
            assert float(np.std(z_stoch[:, :, 0])) > 0.0
            assert float(np.std(z_stoch[:, :, 1])) > 0.0
        elif expected_path == "autoreg":
            assert np.all(z_stoch[:, :, 1] == -2.5)
            assert np.all(z_stoch[:, :, 2] == -4.0)
            assert float(np.std(z_stoch[:, :, 0])) > 0.0
        elif expected_path == "constant":
            z_zero = simulate_latent_paths(proc, spec.horizon, 20, rng=None)
            assert np.array_equal(z_stoch, z_zero)


def test_render_probabilistic_latex_marks_bartlett_fallback() -> None:
    """Bartlett-fallback DM statistics carry a dagger marker in ProbPairedTableRows."""
    summary_df = _read_csv(SUMMARY_CSV_PATH)
    horizon_df = _read_csv(HORIZON_CSV_PATH)
    paired_df = _read_csv(PAIRED_CSV_PATH).copy()
    shift_df = _read_csv(SHIFT_CSV_PATH)
    single_df = _read_csv(SINGLE_CSV_PATH)
    paired_df.loc[0, "dm_kernel"] = "bartlett_fallback"
    tex = render_probabilistic_latex(summary_df, horizon_df, paired_df, shift_df, single_df)
    assert r"{}$^{\dagger}$" in tex


def test_native_target_follows_the_tuned_window() -> None:
    """Smoothed target when the tuned window is w_ref, raw target when it is 1."""
    tuned = load_tuned_params()
    assert native_target(CADENCE_CONFIGS["daily_verified"], tuned["daily_verified"][0]) == "smooth"
    assert native_target(CADENCE_CONFIGS["weekly_2020_2026"], tuned["weekly_2020_2026"][0]) == "raw"
    with pytest.raises(NotImplementedError):
        native_target(CADENCE_CONFIGS["daily_verified"], 3)


def test_derived_csvs_and_latex_regenerate_from_base_forecasts() -> None:
    """Intervals, scores, summaries, paired tests, and macros follow from the base CSV."""
    base = _read_csv(BASE_CSV_PATH)
    single = _read_csv(SINGLE_CSV_PATH)
    recomputed = derive_frames(base)
    committed_paths = (
        INTERVAL_CSV_PATH,
        ORIGIN_CSV_PATH,
        SUMMARY_CSV_PATH,
        HORIZON_CSV_PATH,
        PAIRED_CSV_PATH,
        SHIFT_CSV_PATH,
    )
    committed = [_read_csv(p) for p in committed_paths]
    for path, got, want in zip(committed_paths, recomputed, committed):
        assert list(got.columns) == list(want.columns), path.name
        assert len(got) == len(want), path.name
        for col in want.columns:
            if pd.api.types.is_numeric_dtype(want[col]):
                assert np.allclose(
                    got[col].to_numpy(dtype=float),
                    want[col].to_numpy(dtype=float),
                    rtol=1e-9,
                    atol=1e-9,
                ), (path.name, col)
            else:
                assert list(got[col].astype(str)) == list(want[col].astype(str)), (path.name, col)

    _, _, summary_df, horizon_df, paired_df, shift_df = committed
    expected_tex = render_probabilistic_latex(summary_df, horizon_df, paired_df, shift_df, single)
    assert LATEX_PATH.read_text(encoding="utf-8") == expected_tex


def test_paired_family_definition_and_holm_adjustment() -> None:
    """One family: reference against four comparators on two cadences and two outcomes."""
    paired = _read_csv(PAIRED_CSV_PATH)
    assert len(paired) == len(CADENCE_CONFIGS) * 2 * len(PAIRED_COMPARATORS) == 16
    assert set(paired["ref_method"]) == {prb.PAIRED_REFERENCE}
    assert set(paired["metric"]) == {prb.PAIRED_METRIC}
    assert np.allclose(
        paired["dm_p_holm"].to_numpy(dtype=float),
        holm_adjust(paired["dm_p"].to_numpy(dtype=float)),
        rtol=1e-12,
        atol=1e-15,
    )
    per_origin = _read_csv(ORIGIN_CSV_PATH)
    row = paired.iloc[0]
    sub = per_origin[(per_origin["cadence"] == row["cadence"]) & (per_origin["outcome"] == row["outcome"])]
    piv = sub.pivot(index="origin_idx", columns="method", values=prb.PAIRED_METRIC).sort_index()
    diff = piv[row["comp_method"]] - piv[row["ref_method"]]
    assert np.isclose(float(diff.mean()), float(row["mean_diff"]), rtol=1e-10, atol=1e-12)


# ---------------------------------------------------------------------------
# Causality of the rolling calibration set
# ---------------------------------------------------------------------------


def test_calibration_set_only_uses_outcomes_observed_at_the_origin() -> None:
    """Intervals at a test origin ignore every row whose target date is after it."""
    base = _read_csv(BASE_CSV_PATH)
    committed = _read_csv(INTERVAL_CSV_PATH)
    bound_cols = [c for c in committed.columns if c.startswith(("lower_", "upper_"))]
    value_cols = [
        c
        for c in base.columns
        if pd.api.types.is_float_dtype(base[c]) and c not in ("origin_idx", "horizon_step")
    ]
    assert "y_obs" in value_cols and "dynasir_mc_q975" in value_cols and "arima_point" in value_cols
    for cad_id in CADENCE_CONFIGS:
        sub = base[base["cadence"] == cad_id]
        test_stops = sorted(sub.loc[sub["split"] == "test", "t_stop"].unique())
        t_k = test_stops[len(test_stops) // 2]

        # Scale every forecast and outcome that was not yet observed at t_k,
        # except the forecasts issued at t_k itself.
        pert = base.copy()
        future = (
            (pert["cadence"] == cad_id)
            & (pd.to_datetime(pert["target_date"]) > pd.Timestamp(t_k))
            & (pert["t_stop"] != t_k)
        )
        assert future.any()
        pert.loc[future, value_cols] = pert.loc[future, value_cols] * 7.0
        got = build_intervals(pert)
        sel_got = got[(got["cadence"] == cad_id) & (got["t_stop"] == t_k)].reset_index(drop=True)
        sel_ref = committed[(committed["cadence"] == cad_id) & (committed["t_stop"] == t_k)].reset_index(
            drop=True
        )
        assert len(sel_got) == len(sel_ref) > 0
        assert np.allclose(
            sel_got[bound_cols].to_numpy(dtype=float),
            sel_ref[bound_cols].to_numpy(dtype=float),
            rtol=1e-12,
            atol=1e-9,
        )
        # The calibration size equals the number of rows observed at the origin.
        row = sel_ref[(sel_ref["method"] == "dynasir_conformal") & (sel_ref["outcome"] == "cases")]
        for _, r in row.iterrows():
            pool = sub[(sub["outcome"] == "cases") & (sub["horizon_step"] == r["horizon_step"])]
            n_obs = int((pd.to_datetime(pool["target_date"]) <= pd.Timestamp(t_k)).sum())
            assert int(r["n_calib"]) == n_obs

        # Power: scaling the observed past does change the calibrated intervals.
        pert = base.copy()
        past = (pert["cadence"] == cad_id) & (pd.to_datetime(pert["target_date"]) <= pd.Timestamp(t_k))
        pert.loc[past, "y_obs"] = pert.loc[past, "y_obs"] * 7.0
        got = build_intervals(pert)
        sel_got = got[(got["cadence"] == cad_id) & (got["t_stop"] == t_k)].reset_index(drop=True)
        conf = sel_ref["method"].isin(["dynasir_mc_cqr", "dynasir_conformal"]).to_numpy()
        assert not np.allclose(
            sel_got.loc[conf, "upper_95"].to_numpy(dtype=float),
            sel_ref.loc[conf, "upper_95"].to_numpy(dtype=float),
            rtol=1e-6,
        )
        # Uncalibrated model intervals never depend on other origins.
        raw = ~sel_ref["method"].isin([m for m in METHOD_KEYS if m.endswith(("cqr", "conformal"))]).to_numpy()
        assert np.array_equal(
            sel_got.loc[raw, bound_cols].to_numpy(dtype=float),
            sel_ref.loc[raw, bound_cols].to_numpy(dtype=float),
        )


# ---------------------------------------------------------------------------
# VAR Monte Carlo: zero-noise parity, reproducibility, causality
# ---------------------------------------------------------------------------


def _stage1(cad_id: str, split: str, origin_idx: int, raw_df: pd.DataFrame | None = None):
    spec, raw, val_origins, test_origins = _load(cad_id)
    t0 = (val_origins if split == "validation" else test_origins)[origin_idx]
    tuned = load_tuned_params()[cad_id]
    raw_tr = truncate_raw(raw if raw_df is None else raw_df, t0)
    df_tr, fit_df = reconstruct_stage1_custom(raw_tr, spec, TUNED_VARIANT, tuned[0])
    return spec, t0, tuned, df_tr, fit_df


@pytest.mark.parametrize("cad_id", list(CADENCE_CONFIGS))
def test_zero_noise_path_is_the_point_forecast_and_csv_parity(cad_id: str) -> None:
    """The Monte Carlo sample is centred on the harness forecast and matches the CSV."""
    origin_idx = 3
    spec, t0, tuned, df_tr, fit_df = _stage1(cad_id, "test", origin_idx)
    rng = np.random.default_rng(prb._origin_seed(cad_id, "test", origin_idx))
    sim = simulate_incident_paths(df_tr, fit_df, spec, TUNED_VARIANT, tuned[1], M_REPLICATES, rng)
    assert sim["paths_cases"].shape == (M_REPLICATES, spec.horizon)

    # Zero-noise latent path: n_paths copies of one deterministic trajectory.
    proc = prb.fit_latent_process(fit_df, tuned[1])
    z0 = simulate_latent_paths(proc, spec.horizon, 3, rng=None)
    assert np.array_equal(z0[0], z0[1]) and np.array_equal(z0[1], z0[2])

    base = _read_csv(BASE_CSV_PATH)
    sub = base[
        (base["cadence"] == cad_id)
        & (base["split"] == "test")
        & (base["t_stop"] == t0.strftime("%Y-%m-%d"))
    ]
    for outcome in ("cases", "deaths"):
        rows = sub[sub["outcome"] == outcome].sort_values("horizon_step")
        assert np.allclose(
            sim[f"point_{outcome}"], rows["dynasir_point"].to_numpy(dtype=float), rtol=MC_CSV_REL_TOL
        )
        qs = np.quantile(sim[f"paths_{outcome}"], QUANTILE_LEVELS, axis=0)
        for lv, arr in zip(QUANTILE_LEVELS, qs):
            want = rows[f"dynasir_mc_{prb._qname(lv)}"].to_numpy(dtype=float)
            assert np.allclose(arr, want, rtol=MC_CSV_REL_TOL, atol=1e-6), (outcome, lv)
        # Predictive spread grows from the first to the last horizon step.
        width = qs[-1] - qs[0]
        assert width[-1] > width[0] > 0.0


def test_monte_carlo_is_reproducible_and_seed_dependent() -> None:
    """Same seed, same sample; another seed, another sample."""
    spec, _, tuned, df_tr, fit_df = _stage1("weekly_2020_2026", "validation", 10)
    args = (df_tr, fit_df, spec, TUNED_VARIANT, tuned[1], 200)
    a = simulate_incident_paths(*args, np.random.default_rng([1, 2, 3]))
    b = simulate_incident_paths(*args, np.random.default_rng([1, 2, 3]))
    c = simulate_incident_paths(*args, np.random.default_rng([1, 2, 4]))
    assert np.array_equal(a["paths_cases"], b["paths_cases"])
    assert np.array_equal(a["paths_deaths"], b["paths_deaths"])
    assert not np.array_equal(a["paths_cases"], c["paths_cases"])
    assert np.array_equal(a["point_cases"], c["point_cases"])
    assert (a["paths_cases"] >= 0.0).all() and (a["paths_deaths"] >= 0.0).all()
    # Distinct origins never share a random stream.
    seeds = {
        tuple(prb._origin_seed(cad, split, k))
        for cad in CADENCE_CONFIGS
        for split in prb.SPLITS
        for k in range(70)
    }
    assert len(seeds) == len(CADENCE_CONFIGS) * len(prb.SPLITS) * 70


def test_monte_carlo_sample_is_invariant_to_post_origin_data() -> None:
    """Scaling every increment after the origin leaves the predictive sample unchanged."""
    cad_id, origin_idx = "daily_verified", 5
    spec, raw_df, _, test_origins = _load(cad_id)
    t0 = test_origins[origin_idx]
    tuned = load_tuned_params()[cad_id]
    samples = []
    for frame in (raw_df, perturb_post_origin(raw_df, t0)):
        _, _, _, df_tr, fit_df = _stage1(cad_id, "test", origin_idx, raw_df=frame)
        rng = np.random.default_rng(prb._origin_seed(cad_id, "test", origin_idx))
        samples.append(
            simulate_incident_paths(df_tr, fit_df, spec, TUNED_VARIANT, tuned[1], 100, rng)
        )
    assert np.array_equal(samples[0]["paths_cases"], samples[1]["paths_cases"])
    assert np.array_equal(samples[0]["paths_deaths"], samples[1]["paths_deaths"])


# ---------------------------------------------------------------------------
# Single-origin bands (Table 1 origin, Figure 4)
# ---------------------------------------------------------------------------


def test_single_origin_bands_match_the_benchmark_central_forecast() -> None:
    """The bands are centred on the Table 1 forecast and regenerate from the seed."""
    single = _read_csv(SINGLE_CSV_PATH)
    bench = pd.read_csv(DATE_MATCHED_PATH)
    assert list(single["date"]) == list(bench["date"])
    assert set(single["n_paths"]) == {M_REPLICATES}
    for mc_col, bench_col in (
        ("central_inc_cases", "dynasir_central_inc_cases"),
        ("central_inc_deaths", "dynasir_central_inc_deaths"),
        ("central_active_I", "dynasir_central_active_I"),
        ("obs_inc_cases", "obs_inc_cases"),
        ("obs_inc_deaths", "obs_inc_deaths"),
        ("obs_active_I", "obs_active_I"),
    ):
        assert np.allclose(
            single[mc_col].to_numpy(dtype=float),
            bench[bench_col].to_numpy(dtype=float),
            rtol=1e-8,
            atol=1e-6,
        ), mc_col
    for name in ("inc_cases", "inc_deaths", "active_I"):
        q = single[[f"mc_{name}_{prb._qname(lv)}" for lv in prb.SINGLE_LEVELS]].to_numpy(dtype=float)
        assert (np.diff(q, axis=1) > 0.0).all(), name

    recomputed = run_single_origin_mc()
    for col in single.columns:
        if pd.api.types.is_numeric_dtype(single[col]):
            assert np.allclose(
                recomputed[col].to_numpy(dtype=float),
                single[col].to_numpy(dtype=float),
                rtol=MC_CSV_REL_TOL,
                atol=1e-6,
            ), col

    # Figure 4 reads these bands and refuses a central path from another fit.
    panel = rmf.load_forecast_panel_data()
    assert "mc_inc_cases_q025" in panel.columns and "mc_active_I_q975" in panel.columns
    assert np.allclose(
        panel["mc_inc_deaths_q975"].to_numpy(dtype=float),
        single["mc_inc_deaths_q975"].to_numpy(dtype=float),
        rtol=1e-12,
    )


def test_figure4_rejects_bands_from_a_different_central_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A mismatched central path raises, and a missing band CSV auto-generates."""
    single = _read_csv(SINGLE_CSV_PATH)
    for col in ("central_inc_cases", "central_active_I"):
        mutated = single.copy()
        mutated[col] = mutated[col] * 1.01
        bad = tmp_path / f"bad_{col}.csv"
        mutated.to_csv(bad, index=False)
        with pytest.raises(RuntimeError, match="Central path mismatch"):
            rmf.load_forecast_panel_data(DATE_MATCHED_PATH, bad)

    monkeypatch.setattr(rmf, "FIGURES_DIR", tmp_path)
    auto_mc = tmp_path / "auto_single_mc.csv"
    assert not auto_mc.exists()
    rmf.fig_forecast(DATE_MATCHED_PATH, auto_mc)
    assert auto_mc.is_file()
    assert (tmp_path / "forecasting_analysis_visualization.png").is_file()


# ---------------------------------------------------------------------------
# Manuscript wiring: one percentile definition in text, tables, and Figure 4
# ---------------------------------------------------------------------------


def test_manuscript_wiring_and_single_percentile_definition() -> None:
    """Both TeX sources load the macros, define every macro they use, and drop the envelope."""
    article_tex = (REPO_ROOT / "paper" / "article.tex").read_text(encoding="utf-8")
    si_tex = (REPO_ROOT / "paper" / "supplementary_information.tex").read_text(encoding="utf-8")
    macros_tex = LATEX_PATH.read_text(encoding="utf-8")

    for tex in (article_tex, si_tex):
        assert r"\input{generated/probabilistic_metrics.tex}" in tex
    for needle in (
        r"\ProbMainTableRows",
        r"\label{tab:probabilistic}",
        r"$M = \ProbMCReplicates$",
        "weighted interval score",
        "conformal",
    ):
        assert needle in article_tex, needle
    for needle in (
        r"\ProbFullTableRows",
        r"\ProbHorizonTableRows",
        r"\ProbPairedTableRows",
        r"\ProbSingleTableRows",
        "probabilistic_rolling_benchmark.py",
        "probabilistic_evaluation.png",
        "ARIMA point + conformal",
        "Persistence (last) + conformal",
    ):
        assert needle in si_tex, needle

    defined = set(re.findall(r"\\newcommand\{\\(Prob[A-Za-z]+)\}", macros_tex))
    assert len(defined) == len(re.findall(r"\\newcommand\{\\Prob", macros_tex))
    for name, tex in (("article", article_tex), ("si", si_tex)):
        used = set(re.findall(r"\\(Prob[A-Za-z]+)", tex))
        assert used <= defined, f"{name}: undefined macros {sorted(used - defined)}"

    # M is the Monte Carlo replicate count; K stays the number of origins.
    for tex in (article_tex, si_tex):
        assert r"K = \ProbMCReplicates" not in tex
        assert r"M = \ProbDailyTestOrigins" not in tex
        assert r"M = \ProbWeeklyTestOrigins" not in tex

    # The 27-scenario envelope is no longer presented as a percentile interval.
    for stale in (
        "2.5--97.5\\% scenario envelope",
        "2.5--97.5\\% scenario range",
        "Scenario Envelope and Calibration",
        "27-scenario envelope enclosed",
        "2.5--97.5\\% ranges across strictly the 27 SIRD scenario trajectories",
        "pending formal uncertainty calibration",
        "probabilistic interval calibration across multi-origin and unsmoothed regimes remains open",
    ):
        assert stale not in article_tex, stale

    fig_script = (SCRIPT_DIR / "regenerate_main_figures.py").read_text(encoding="utf-8")
    assert "single_origin_mc_bands.csv" in fig_script
    assert "Scenario Band" not in fig_script
    assert "27-Scenario Ensemble Mean" not in fig_script

    # No committed number prints as a negative zero, standalone or as an interval bound.
    assert not NEGATIVE_ZERO_RE.search(macros_tex)


def test_number_formatters_are_shared_and_never_print_negative_zero() -> None:
    """One formatter behind ``_fmt_signed`` and ``_fmt_ci`` in both benchmark scripts."""
    assert prb._fmt_signed is rob._fmt_signed
    assert prb._fmt_ci is rob._fmt_ci

    # A value that rounds to zero prints without a sign.
    assert rob._fmt_fixed(-0.004, 2) == "0.00"
    assert rob._fmt_fixed(-0.0004, 3) == "0.000"
    assert rob._fmt_fixed(-0.0, 1) == "0.0"
    assert rob._fmt_fixed(-0.4, 0) == "0"
    assert rob._fmt_signed(-0.004, 2) == "$0.00$"
    assert rob._fmt_signed(-0.0004, 3) == "$0.000$"
    assert rob._fmt_signed(-0.04, 1) == "$0.0$"
    assert rob._fmt_ci(-0.0004, 0.5, 3) == "$[0.000, 0.500]$"
    assert rob._fmt_ci(-0.04, -0.001) == "$[-0.04, 0.00]$"

    # Other values keep their sign; the default interval gets two decimals near 0.
    assert rob._fmt_signed(-0.006, 2) == "$-0.01$"
    assert rob._fmt_signed(2.345, 2) == f"${2.345:.2f}$"
    assert rob._fmt_ci(-1.26, 3.14) == "$[-1.3, 3.1]$"
    assert rob._fmt_ci(-0.02, 0.3) == "$[-0.02, 0.30]$"
    assert rob._fmt_fixed(float("nan"), 2) == "nan"
    assert rob._fmt_fixed(float("-inf"), 2) == "-inf"
    with pytest.raises(ValueError, match="nonnegative"):
        rob._fmt_fixed(1.0, -1)

    # The adaptive interval rule does not depend on the order of a NaN bound.
    assert rob._fmt_ci(float("nan"), 0.01) == "$[nan, 0.01]$"
    assert rob._fmt_ci(0.01, float("nan")) == "$[0.01, nan]$"

    # _fmt_signed has no default number of decimals, so no caller inherits one.
    with pytest.raises(TypeError):
        rob._fmt_signed(0.5)  # type: ignore[call-arg]

    # The short branch of _fmt_num uses the same formatter in both scripts.
    assert rob._fmt_num(-0.04, 1) == "0.0"
    assert prb._fmt_num(-0.04, 1) == "0.0"
    assert rob._fmt_num(-12.34, 1) == "-12.3"
    assert prb._fmt_num(-12.34, 1) == "-12.3"

    # The negative-zero pattern used on the committed macros.
    for text in ("$-0$", "$-0.0$", "{-0.00}", "$[-0.000, 1.0]$"):
        assert NEGATIVE_ZERO_RE.search(text), text
    for text in ("$-0.05$", "$-0.5$", "2023-02-01", "10--0.5", "$0.00$"):
        assert not NEGATIVE_ZERO_RE.search(text), text


def test_reported_interval_claims_hold_in_the_committed_results() -> None:
    """Statements made in the prose are true of the committed summary tables."""
    summ = _read_csv(SUMMARY_CSV_PATH).set_index(["cadence", "outcome", "method"])
    paired = _read_csv(PAIRED_CSV_PATH)
    shift = _read_csv(SHIFT_CSV_PATH).set_index(["cadence", "outcome", "model", "split"])
    single = _read_csv(SINGLE_CSV_PATH)
    daily, weekly = "daily_verified", "weekly_2020_2026"
    outcomes = ("cases", "deaths")

    # Uncalibrated VAR-MC and native ARIMA: below nominal daily, above nominal weekly.
    for method in ("dynasir_mc", "arima_native"):
        for outcome in outcomes:
            assert summ.loc[(daily, outcome, method), "coverage_95"] < 95.0
            assert summ.loc[(weekly, outcome, method), "coverage_95"] > 95.0
    assert summ.loc[(weekly, "deaths", "dynasir_mc"), "coverage_50"] > 60.0

    # CQR-calibrated DynaSIR: below nominal in all four panels, bootstrap intervals include 95%.
    for cad in (daily, weekly):
        for outcome in outcomes:
            row = summ.loc[(cad, outcome, "dynasir_mc_cqr")]
            assert row["coverage_95"] < 95.0
            assert row["coverage_95_ci_lo"] <= 95.0 <= row["coverage_95_ci_hi"]
    # CQR removes the weekly over-coverage and narrows the weekly death intervals.
    assert (
        summ.loc[(weekly, "deaths", "dynasir_mc_cqr"), "median_rel_width_95"]
        < summ.loc[(weekly, "deaths", "dynasir_mc"), "median_rel_width_95"]
    )
    assert (
        summ.loc[(daily, "deaths", "dynasir_mc_cqr"), "coverage_95"]
        > summ.loc[(daily, "deaths", "dynasir_mc"), "coverage_95"]
    )

    # Daily cadence: every calibrated method is below 95% except last-observed persistence (cases).
    calibrated = [m for m in METHOD_KEYS if m.endswith(("cqr", "conformal"))]
    above = [
        (m, o)
        for m in calibrated
        for o in outcomes
        if summ.loc[(daily, o, m), "coverage_95"] >= 95.0
    ]
    assert above == [("persist_last_conformal", "cases")]
    # Weekly deaths: intervals around the DynaSIR and ARIMA point forecasts reach nominal.
    for method in ("dynasir_conformal", "arima_conformal"):
        assert summ.loc[(weekly, "deaths", method), "coverage_95"] >= 95.0

    # Calibration scores are larger on test than on validation origins in every panel.
    for cad in (daily, weekly):
        for outcome in outcomes:
            val = shift.loc[(cad, outcome, "dynasir", "validation"), "abs_log_residual_q950"]
            test = shift.loc[(cad, outcome, "dynasir", "test"), "abs_log_residual_q950"]
            assert test > val
    # Weekly deaths: raw VAR-MC log-width contracts on test origins and CQR score quantile rises.
    assert (
        shift.loc[(weekly, "deaths", "dynasir", "test"), "raw_log_width_95_mean"]
        < shift.loc[(weekly, "deaths", "dynasir", "validation"), "raw_log_width_95_mean"]
    )
    assert (
        shift.loc[(weekly, "deaths", "dynasir", "test"), "cqr95_score_q950"]
        > shift.loc[(weekly, "deaths", "dynasir", "validation"), "cqr95_score_q950"]
    )

    # Paired tests: the two significant ones are against last-observed persistence, daily.
    sig = paired[paired["dm_p_holm"] < 0.05]
    assert set(zip(sig["cadence"], sig["outcome"], sig["comp_method"])) == {
        (daily, "cases", "persist_last_conformal"),
        (daily, "deaths", "persist_last_conformal"),
    }
    assert (sig["mean_diff"] > 0.0).all()

    # Lowest log-scale WIS per panel, as named in the text.
    best = {
        (cad, o): min(METHOD_KEYS, key=lambda m, c=cad, oo=o: summ.loc[(c, oo, m), "mean_wis_log"])
        for cad in (daily, weekly)
        for o in outcomes
    }
    assert best == {
        (daily, "cases"): "dynasir_mc",
        (daily, "deaths"): "persist_mean_conformal",
        (weekly, "cases"): "dynasir_mc",
        (weekly, "deaths"): "arima_conformal",
    }

    # Single origin: every observation is inside the 95% band and inside the 50% band.
    cov = prb.single_origin_coverage(single)
    for name in ("inc_cases", "inc_deaths"):
        assert cov[f"{name}_95"] == 100.0 and cov[f"{name}_50"] == 100.0


def test_base_point_forecasts_reproduce_the_rolling_origin_harness() -> None:
    """Point forecasts under the intervals are those scored in the rolling-origin tables.

    The per-origin case and death sMAPE recomputed from the base forecasts
    equals the committed harness value for tuned stick-breaking and for both
    incidence-persistence baselines on both cadences, and for ARIMA on the
    daily cadence. (The weekly ARIMA is refitted to raw weekly counts here and
    is therefore a different fit from the harness row.)
    """
    from rolling_origin_benchmark import ORIGIN_CSV_PATH as HARNESS_ORIGIN_CSV

    base = _read_csv(BASE_CSV_PATH)
    harness = _read_csv(HARNESS_ORIGIN_CSV)

    def smape(y: np.ndarray, f: np.ndarray) -> float:
        den = np.abs(y) + np.abs(f)
        return float(np.mean(np.where(den == 0.0, 0.0, 2.0 * np.abs(y - f) / np.where(den == 0.0, 1.0, den))) * 100.0)

    checks = [
        ("daily_verified", "dynasir_point", "dynasir_stick_tuned"),
        ("daily_verified", "persist_last_point", "persist_last"),
        ("daily_verified", "persist_mean_point", "persist_mean"),
        ("daily_verified", "arima_point", "arima"),
        ("weekly_2020_2026", "dynasir_point", "dynasir_stick_tuned"),
        ("weekly_2020_2026", "persist_last_point", "persist_last"),
        ("weekly_2020_2026", "persist_mean_point", "persist_mean"),
    ]
    for cad_id, col, model_key in checks:
        target = str(base.loc[base["cadence"] == cad_id, "target_type"].iloc[0])
        for outcome in ("cases", "deaths"):
            sub = base[(base["cadence"] == cad_id) & (base["split"] == "test") & (base["outcome"] == outcome)]
            ref = harness[
                (harness["cadence"] == cad_id)
                & (harness["target_type"] == target)
                & (harness["model_key"] == model_key)
            ].set_index("t_stop")[f"smape_{outcome}"]
            assert len(ref) == sub["t_stop"].nunique()
            for t_stop, grp in sub.groupby("t_stop"):
                grp = grp.sort_values("horizon_step")
                got = smape(grp["y_obs"].to_numpy(dtype=float), grp[col].to_numpy(dtype=float))
                tol = 1e-3 if model_key == "arima" else 1e-7
                assert np.isclose(got, float(ref.loc[t_stop]), rtol=tol, atol=tol), (
                    cad_id,
                    model_key,
                    outcome,
                    t_stop,
                )


def _fully_fixed_arima_fit():
    """ARIMA(0,1,0) fit with every parameter fixed: statsmodels runs no optimizer."""
    from statsmodels.tsa.arima.model import ARIMA

    y = np.log1p(np.linspace(100.0, 400.0, 40))
    model = ARIMA(y, order=(0, 1, 0))
    with model.fix_params({"sigma2": 0.01}):
        return model.fit()


def test_arima_optimizer_converged_handles_missing_optimizer_results() -> None:
    """A fit without optimizer results counts as converged instead of crashing."""
    from types import SimpleNamespace

    from benchmark_static_vs_dynamic import arima_optimizer_converged

    fixed = _fully_fixed_arima_fit()
    assert fixed.mle_retvals is None
    assert arima_optimizer_converged(fixed) is True
    assert arima_optimizer_converged(SimpleNamespace()) is True
    assert arima_optimizer_converged(SimpleNamespace(mle_retvals={})) is True
    assert arima_optimizer_converged(SimpleNamespace(mle_retvals={"converged": True})) is True
    assert arima_optimizer_converged(SimpleNamespace(mle_retvals={"converged": False})) is False


def test_arima_native_quantiles_records_fit_without_optimizer_results(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The panel's fit diagnostics accept a selected fit whose optimizer did not run."""
    fixed = _fully_fixed_arima_fit()
    monkeypatch.setattr(
        prb,
        "fit_best_arima_logdiff",
        lambda increments: (fixed, (0, 1, 0), float(fixed.aic), 2),
    )
    info: dict[str, object] = {}
    point, quantiles, order = prb.arima_native_quantiles(
        np.linspace(100.0, 400.0, 40), steps=3, fit_info=info
    )
    assert info == {"order": "0-1-0", "converged": True, "nonconverged_candidates": 2}
    assert order == (0, 1, 0)
    assert point.shape == (3,)
    assert all(q.shape == (3,) for q in quantiles.values())

"""Offline regression, inference, and causality tests for the rolling-origin harness (#10, #11).

The causality tests pass *untruncated* frames to the production entry points
(``forecast_all_models`` and ``run_validation_grid``), so they fail if any step
reads beyond the forecast origin; ``test_leak_detector_negative_control``
proves this by injecting a one-step leak and requiring the check to raise.
"""

from __future__ import annotations

import dataclasses
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = REPO_ROOT / "src" / "scripts"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import rolling_origin_benchmark as rob  # noqa: E402
from benchmark_static_vs_dynamic import _compute_metrics  # noqa: E402
from frozen_owid_loader import load_frozen_owid  # noqa: E402
from rate_constraints_ablation import PARITY_REL_TOL  # noqa: E402
from rolling_origin_benchmark import (  # noqa: E402
    CADENCE_CONFIGS,
    DIAG_CSV_PATH,
    FIG_PATH,
    HORIZON_CSV_PATH,
    LATEX_PATH,
    MODEL_SPECS,
    ORIGIN_CSV_PATH,
    PAIRED_CSV_PATH,
    PRIMARY_COMPARISONS,
    PRIMARY_METRICS,
    PRIMARY_PANELS,
    SUMMARY_CSV_PATH,
    VAL_CSV_PATH,
    assert_post_origin_invariance,
    bartlett_bandwidth,
    bartlett_dm_sensitivity,
    build_origins,
    comparisons_for,
    compute_diagnostics,
    compute_paired_tests,
    default_block_length,
    constant_rates_from_stage1,
    fit_best_arima_logdiff,
    forecast_all_models,
    forecast_constant_rates_from_stage1,
    forecast_var_from_stage1,
    hln_dm_test,
    holm_adjust,
    incidence_persistence_forecasts,
    model_keys_for,
    moving_block_bootstrap_ci,
    perturb_post_origin,
    primary_family_size,
    reconstruct_stage1_custom,
    render_rolling_origin_latex,
    run_validation_grid,
    summarize_per_origin,
    truncate_raw,
    verify_stock_parity_and_causality,
)

# Diagnostics rows that describe the machine that produced the artifacts.
PROVENANCE_KEYS = {
    "platform",
    "python_version",
    "numpy_version",
    "pandas_version",
    "scipy_version",
    "statsmodels_version",
}
# Per-origin columns that are defined only for some model families.
MODEL_SPECIFIC_COLS = {
    "selected_var_lag",
    "var_lag_bound",
    "var_path",
    "arima_nonconverged_candidates",
    "arima_order_cases",
    "arima_order_deaths",
    "de_success",
}


def _read_csv(path: Path) -> pd.DataFrame:
    """Read a committed artifact with exact float round-tripping."""
    return pd.read_csv(path, float_precision="round_trip", keep_default_na=True)


def _read_diag() -> pd.DataFrame:
    diag = _read_csv(DIAG_CSV_PATH)
    diag["text"] = diag["text"].fillna("").astype(str)
    return diag


def _load(cad_id: str) -> tuple[rob.CadenceSpec, pd.DataFrame, list[pd.Timestamp], list[pd.Timestamp]]:
    spec = CADENCE_CONFIGS[cad_id]
    raw_df = load_frozen_owid(spec.iso_code, spec.loader_cadence, end_date=spec.end_date, verify=True)
    df_ref = rob.preprocess_data(raw_df, window=spec.w_ref, frequency=spec.freq)
    val_origins, test_origins = build_origins(df_ref.index, spec)
    return spec, raw_df, val_origins, test_origins


def _committed_best_params(cad_id: str) -> dict[str, tuple[int, int]]:
    val_df = _read_csv(VAL_CSV_PATH)
    sel = val_df[(val_df["cadence"] == cad_id) & (val_df["is_selected"].astype(bool))]
    return {str(r["variant"]): (int(r["window"]), int(r["max_lag"])) for _, r in sel.iterrows()}


# ---------------------------------------------------------------------------
# Artifacts and split boundaries
# ---------------------------------------------------------------------------


def test_rolling_origin_artifacts_exist_and_no_unexpected_nans() -> None:
    """All CSVs, the figure, and the macro file exist and are complete."""
    for path in (
        VAL_CSV_PATH,
        ORIGIN_CSV_PATH,
        SUMMARY_CSV_PATH,
        HORIZON_CSV_PATH,
        PAIRED_CSV_PATH,
        DIAG_CSV_PATH,
        FIG_PATH,
        LATEX_PATH,
    ):
        assert path.is_file(), f"Missing artifact: {path}"
    assert FIG_PATH.stat().st_size > 10_000

    val_df = _read_csv(VAL_CSV_PATH)
    orig_df = _read_csv(ORIGIN_CSV_PATH)
    sum_df = _read_csv(SUMMARY_CSV_PATH)
    hz_df = _read_csv(HORIZON_CSV_PATH)
    pair_df = _read_csv(PAIRED_CSV_PATH)

    assert not val_df.isna().any().any()
    assert not sum_df.isna().any().any()
    assert not hz_df.isna().any().any()
    assert not pair_df.drop(columns=["dm_p_holm"]).isna().any().any()
    prim = pair_df["is_primary"].astype(bool)
    assert not pair_df.loc[prim, "dm_p_holm"].isna().any()
    assert pair_df.loc[~prim, "dm_p_holm"].isna().all()

    common_cols = [c for c in orig_df.columns if c not in MODEL_SPECIFIC_COLS]
    assert not orig_df[common_cols].isna().any().any()
    dyn = orig_df["model_key"].isin(list(rob.DYNASIR_VARIANTS))
    assert not orig_df.loc[dyn, ["selected_var_lag", "var_lag_bound", "var_path"]].isna().any().any()
    assert not orig_df.loc[orig_df["model_key"] == "arima", "arima_nonconverged_candidates"].isna().any()
    # No silent VAR fallback and no failed baseline optimisation in the committed run.
    assert (orig_df.loc[dyn, "var_path"] == "full_var").all()
    # Static SIRD optimiser status is recorded per origin and summarised in the diagnostics.
    diag = _read_diag().set_index(["cadence", "key"])["value"]
    for cad_id in CADENCE_CONFIGS:
        st = orig_df[
            (orig_df["cadence"] == cad_id)
            & (orig_df["target_type"] == "smooth")
            & (orig_df["model_key"] == "static_sird")
        ]
        n_bad = int((~st["de_success"].astype(bool)).sum())
        assert n_bad == int(diag[(cad_id, "static_sird_de_not_converged")])
        assert n_bad <= 0.05 * len(st)


def test_split_boundaries_and_zero_val_test_overlap() -> None:
    """Exact origin counts and strict disjointness of validation and test targets."""
    val_df = _read_csv(VAL_CSV_PATH)
    orig_df = _read_csv(ORIGIN_CSV_PATH)

    expected = {
        "daily_verified": {
            "n_val": 33,
            "n_test": 33,
            "first_test_origin": "2022-08-31",
            "last_test_origin": "2023-04-12",
        },
        "weekly_2020_2026": {
            "n_val": 63,
            "n_test": 63,
            "first_test_origin": "2025-02-09",
            "last_test_origin": "2026-04-19",
        },
    }

    for cad_id in CADENCE_CONFIGS:
        spec, raw_df, val_origins, test_origins = _load(cad_id)
        df_ref = rob.preprocess_data(raw_df, window=spec.w_ref, frequency=spec.freq)

        exp = expected[cad_id]
        assert len(val_origins) == exp["n_val"]
        assert len(test_origins) == exp["n_test"]
        assert test_origins[0].strftime("%Y-%m-%d") == exp["first_test_origin"]
        assert test_origins[-1].strftime("%Y-%m-%d") == exp["last_test_origin"]

        val_end_ts = pd.Timestamp(spec.val_end)
        for t0 in val_origins:
            loc0 = int(df_ref.index.get_loc(t0))
            assert (df_ref.index[loc0 + 1 : loc0 + 1 + spec.horizon] <= val_end_ts).all()
        for t0 in test_origins:
            loc0 = int(df_ref.index.get_loc(t0))
            assert (df_ref.index[loc0 + 1 : loc0 + 1 + spec.horizon] > val_end_ts).all()

        sub_val = val_df[val_df["cadence"] == cad_id]
        assert (sub_val["n_val_origins"] == exp["n_val"]).all()
        sub_orig = orig_df[
            (orig_df["cadence"] == cad_id)
            & (orig_df["target_type"] == "smooth")
            & (orig_df["model_key"] == "dynasir_stick_default")
        ]
        assert len(sub_orig) == exp["n_test"]
        assert sub_orig["t_stop"].iloc[0] == exp["first_test_origin"]
        assert sub_orig["t_stop"].iloc[-1] == exp["last_test_origin"]
        cad_rows = orig_df[orig_df["cadence"] == cad_id]
        assert len(cad_rows) == exp["n_test"] * 2 * len(model_keys_for(spec))
        assert set(cad_rows["model_key"]) == set(model_keys_for(spec))

    # The weekly held-out targets are 66 complete weeks, i.e. 462 days (not 464).
    spec, raw_df, _, test_origins = _load("weekly_2020_2026")
    first_target = test_origins[0] + pd.Timedelta(weeks=1)
    last_target = test_origins[-1] + pd.Timedelta(weeks=spec.horizon)
    n_weeks = int((last_target - first_target).days // 7 + 1)
    assert n_weeks == 66 and n_weeks * 7 == 462


# ---------------------------------------------------------------------------
# Single-source consistency
# ---------------------------------------------------------------------------


def test_summary_paired_diagnostics_and_latex_match_per_origin_csv() -> None:
    """Summary, paired tests, diagnostics, and macros regenerate from the per-origin CSV."""
    val_df = _read_csv(VAL_CSV_PATH)
    orig_df = _read_csv(ORIGIN_CSV_PATH)
    sum_df = _read_csv(SUMMARY_CSV_PATH)
    hz_df = _read_csv(HORIZON_CSV_PATH)
    pair_df = _read_csv(PAIRED_CSV_PATH)
    diag_df = _read_diag()
    for col in ("var_path", "arima_order_cases", "arima_order_deaths"):
        orig_df[col] = orig_df[col].fillna("").astype(str)

    recomputed_sum = summarize_per_origin(orig_df)
    assert list(sum_df["model_key"]) == list(recomputed_sum["model_key"])
    for col in sum_df.select_dtypes(include="number").columns:
        assert np.allclose(
            sum_df[col].to_numpy(dtype=float),
            recomputed_sum[col].to_numpy(dtype=float),
            rtol=1e-10,
            atol=1e-9,
        ), col

    recomputed_pair = compute_paired_tests(orig_df)
    key_cols = ["cadence", "target_type", "ref_model", "comp_model", "metric", "dm_kernel"]
    pd.testing.assert_frame_equal(pair_df[key_cols], recomputed_pair[key_cols])
    assert list(pair_df["is_primary"].astype(bool)) == list(recomputed_pair["is_primary"])
    for col in pair_df.select_dtypes(include="number").columns:
        assert np.allclose(
            pair_df[col].to_numpy(dtype=float),
            recomputed_pair[col].to_numpy(dtype=float),
            rtol=1e-9,
            atol=1e-12,
            equal_nan=True,
        ), col

    recomputed_diag = compute_diagnostics(val_df, orig_df)
    assert list(diag_df["key"]) == list(recomputed_diag["key"])
    keep = ~diag_df["key"].isin(PROVENANCE_KEYS)
    assert np.allclose(
        diag_df.loc[keep, "value"].to_numpy(dtype=float),
        recomputed_diag.loc[keep.to_numpy(), "value"].to_numpy(dtype=float),
        rtol=1e-8,
        atol=1e-9,
        equal_nan=True,
    )
    assert list(diag_df.loc[keep, "text"]) == list(recomputed_diag.loc[keep.to_numpy(), "text"])

    expected_tex = render_rolling_origin_latex(val_df, orig_df, sum_df, hz_df, pair_df, diag_df)
    assert LATEX_PATH.read_text(encoding="utf-8") == expected_tex
    # No number prints as a negative zero (-0, -0.0, -0.00, ...), standalone or as a bound.
    assert not re.search(r"(?<![0-9A-Za-z-])-0(?:\.0+)?(?![0-9.])", expected_tex)


def test_primary_family_definition_and_holm_adjustment() -> None:
    """The Holm family is the 74 designated tests and is adjusted correctly.

    Six comparisons from Issue #10 on three panels and two outcomes (36 tests)
    plus seven from Issue #11 (38 tests: the seasonal naive forecast exists on
    the daily cadence only), adjusted together.
    """
    pair_df = _read_csv(PAIRED_CSV_PATH)
    prim = pair_df[pair_df["is_primary"].astype(bool)]
    assert len(rob.ROLLING_PRIMARY_COMPARISONS) == 6
    assert len(rob.ABLATION_PRIMARY_COMPARISONS) == 7
    assert PRIMARY_COMPARISONS == rob.ROLLING_PRIMARY_COMPARISONS + rob.ABLATION_PRIMARY_COMPARISONS
    assert len(prim) == primary_family_size() == 74
    assert len(PRIMARY_METRICS) == 2
    assert set(zip(prim["cadence"], prim["target_type"])) == set(PRIMARY_PANELS)
    assert set(zip(prim["ref_model"], prim["comp_model"])) == set(PRIMARY_COMPARISONS)
    seasonal = prim[prim["comp_model"] == "seasonal_naive"]
    assert len(seasonal) == 2 and set(seasonal["cadence"]) == {"daily_verified"}
    # Issue #11 comparisons: every persistence baseline and both ablation modes
    # against the tuned model, and both ablation modes against Static SIRD.
    new_pairs = set(rob.ABLATION_PRIMARY_COMPARISONS)
    assert {c for r, c in new_pairs if r == "dynasir_stick_tuned"} == (
        set(rob.PERSISTENCE_MODELS) | set(rob.CONST_RATE_MODES)
    )
    assert {r for r, c in new_pairs if c == "static_sird"} == set(rob.CONST_RATE_MODES)
    assert np.allclose(prim["dm_p_holm"], holm_adjust(prim["dm_p"].to_numpy()), rtol=1e-12)
    assert (prim["dm_p_holm"] >= prim["dm_p"] - 1e-15).all()
    # No comparison with cumulative persistence (sMAPE is 200% by construction).
    assert "naive" not in set(pair_df["comp_model"]) | set(pair_df["ref_model"])


# ---------------------------------------------------------------------------
# Inference functions
# ---------------------------------------------------------------------------


def test_hln_dm_rectangular_kernel_matches_closed_form() -> None:
    """HLN statistic equals the textbook formula with the rectangular kernel."""
    rng = np.random.default_rng(7)
    d = rng.normal(0.4, 1.0, size=63)
    for k in range(1, 63):  # induce positive serial dependence
        d[k] += 0.6 * (d[k - 1] - 0.4)
    q = 3
    n = len(d)
    u = d - d.mean()
    gam = [float(np.dot(u[k:], u[: n - k]) / n) for k in range(q + 1)]
    v_rect = gam[0] + 2.0 * sum(gam[1:])
    h = q + 1
    stat = math.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n) * d.mean() / math.sqrt(v_rect / n)
    p_val = 2.0 * stats.t.sf(abs(stat), df=n - 1)

    got_stat, got_p, kernel = hln_dm_test(d, lag_q=q)
    assert kernel == "rectangular"
    assert np.isclose(got_stat, stat, rtol=1e-12)
    assert np.isclose(got_p, p_val, rtol=1e-12)

    # Bartlett weights at the same truncation understate the variance under
    # positive dependence, which is why they are not paired with the HLN factor.
    v_bart = gam[0] + 2.0 * sum((1.0 - k / (q + 1)) * gam[k] for k in range(1, q + 1))
    assert v_bart < v_rect

    # The wider-window Bartlett sensitivity test uses bandwidth q + floor(4 (n/100)^(2/9)).
    s_stat, s_p, bw = bartlett_dm_sensitivity(d, lag_q=q)
    assert bw == bartlett_bandwidth(n, q) == 6
    assert bartlett_bandwidth(33, 1) == 4
    assert np.isfinite(s_stat) and 0.0 <= s_p <= 1.0


def test_hln_dm_falls_back_to_bartlett_when_rectangular_variance_is_negative() -> None:
    """A strongly negatively autocorrelated series triggers the flagged fallback."""
    d = np.array([1.0, -1.0] * 16 + [1.0]) + 0.2
    stat, p_val, kernel = hln_dm_test(d, lag_q=1)
    assert kernel == "bartlett_fallback"
    assert np.isfinite(stat) and 0.0 <= p_val <= 1.0

    stat0, p0, kernel0 = hln_dm_test(np.zeros(33), lag_q=1)
    assert (stat0, p0, kernel0) == (0.0, 1.0, "degenerate")


def test_holm_block_length_bootstrap_and_tie_rule() -> None:
    """Holm step-down values, block lengths, bootstrap coverage, and the tie rule."""
    adj = holm_adjust(np.array([0.01, 0.04, 0.03, 0.5]))
    assert np.allclose(adj, [0.04, 0.09, 0.09, 0.5])
    assert np.allclose(holm_adjust(np.array([0.9, 0.8])), [1.0, 1.0])

    assert default_block_length(33) == 7
    assert default_block_length(63) == 8

    const = np.full(33, 2.5)
    assert moving_block_bootstrap_ci(const) == (2.5, 2.5)
    rng = np.random.default_rng(3)
    d = rng.normal(1.0, 1.0, size=63)
    lo, hi = moving_block_bootstrap_ci(d)
    assert lo < d.mean() < hi
    assert moving_block_bootstrap_ci(d) == (lo, hi)  # seeded, deterministic

    # Ties count for neither model: strict win rate plus a separate tie rate.
    rows = []
    for cad_id in CADENCE_CONFIGS:
        for ttype in ("smooth", "raw"):
            for mkey, _ in MODEL_SPECS:
                for o_idx in range(12):
                    val = 10.0 if mkey != "arima" else 10.0 + (o_idx % 3 == 0) - (o_idx % 3 == 1)
                    rows.append(
                        {
                            "cadence": cad_id,
                            "target_type": ttype,
                            "model_key": mkey,
                            "origin_idx": o_idx,
                            "smape_cases": val,
                            "smape_deaths": val,
                            "mae_cases": val,
                            "mae_deaths": val,
                        }
                    )
    paired = compute_paired_tests(pd.DataFrame(rows))
    row = paired[
        (paired["ref_model"] == "dynasir_stick_tuned")
        & (paired["comp_model"] == "arima")
        & (paired["metric"] == "smape_cases")
    ].iloc[0]
    assert np.isclose(row["win_rate_pct"], 100.0 / 3.0)
    assert np.isclose(row["tie_rate_pct"], 100.0 / 3.0)


# ---------------------------------------------------------------------------
# Causality: production path, power, and negative control
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cad_id", list(CADENCE_CONFIGS))
def test_all_models_invariant_to_post_origin_perturbation(cad_id: str) -> None:
    """Every model, through the production entry point, ignores post-origin data.

    The full original and the full 10x-perturbed frames are passed untruncated.
    Every model of the cadence is checked at the first held-out origin; the
    four DynaSIR configurations (default and validation-tuned windows and lags)
    and the two constant-rate ablations are checked at four further origins
    spread over the held-out span.
    """
    spec, raw_df, _, test_origins = _load(cad_id)
    best = _committed_best_params(cad_id)

    checked = assert_post_origin_invariance(
        spec, raw_df, test_origins[0], best_params=best, include_baselines=True
    )
    assert set(checked) == set(model_keys_for(spec))
    assert set(rob.PERSISTENCE_MODELS) & set(checked) and set(rob.CONST_RATE_MODES) <= set(checked)

    n = len(test_origins)
    for idx in (n // 4, n // 2, (3 * n) // 4, n - 1):
        checked = assert_post_origin_invariance(
            spec, raw_df, test_origins[idx], best_params=best, include_baselines=False
        )
        assert set(checked) == set(rob.DYNASIR_VARIANTS) | set(rob.CONST_RATE_MODES)


@pytest.mark.parametrize("cad_id", list(CADENCE_CONFIGS))
def test_perturbation_check_has_power(cad_id: str) -> None:
    """Changing the origin-day observation changes every DynaSIR forecast."""
    spec, raw_df, _, test_origins = _load(cad_id)
    t0 = test_origins[len(test_origins) // 2]
    raw_mod = raw_df.copy()
    prev = raw_df.index[raw_df.index.get_loc(t0) - 1]
    for col in ("C", "D"):
        step = float(raw_df.loc[t0, col] - raw_df.loc[prev, col])
        raw_mod.loc[raw_mod.index >= t0, col] += 0.25 * step
    base = forecast_all_models(raw_df, t0, spec, None, include_baselines=False)
    mod = forecast_all_models(raw_mod, t0, spec, None, include_baselines=False)
    for key in base:
        assert not np.array_equal(base[key][2], mod[key][2]), key


@pytest.mark.parametrize("cad_id", list(CADENCE_CONFIGS))
def test_leak_detector_negative_control(cad_id: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """An injected one-step look-ahead in the truncation makes the check fail."""
    spec, raw_df, _, test_origins = _load(cad_id)
    t0 = test_origins[len(test_origins) // 2]

    # Sanity: the unmodified pipeline passes.
    assert_post_origin_invariance(spec, raw_df, t0, best_params=None, include_baselines=False)

    def leaky_truncate(raw: pd.DataFrame, t_stop: pd.Timestamp) -> pd.DataFrame:
        loc = int(raw.index.get_loc(pd.Timestamp(t_stop)))
        return raw.iloc[: loc + 2].copy()  # off by one: includes t0 + 1 step

    monkeypatch.setattr(rob, "truncate_raw", leaky_truncate)
    with pytest.raises(RuntimeError, match="Post-origin leakage detected"):
        assert_post_origin_invariance(spec, raw_df, t0, best_params=None, include_baselines=False)


@pytest.mark.parametrize("cad_id", list(CADENCE_CONFIGS))
def test_validation_selection_is_blind_to_the_test_span(cad_id: str) -> None:
    """Perturbing every record after the validation boundary leaves validation unchanged.

    ``run_validation_grid`` receives the full frames; its forecasts and its
    raw and smoothed validation targets must depend only on records at or
    before ``val_end``. A reduced grid and the last four validation origins
    keep the test fast while exercising the same code path.
    """
    spec, raw_df, val_origins, _ = _load(cad_id)
    small = dataclasses.replace(
        spec, w_grid=(spec.w_grid[0], spec.w_ref), max_lag_grid=(1, rob.DEFAULT_MAX_LAG)
    )
    origins = val_origins[-4:]
    raw_pert = perturb_post_origin(raw_df, pd.Timestamp(spec.val_end))
    assert not raw_pert.loc[raw_pert.index > pd.Timestamp(spec.val_end)].equals(
        raw_df.loc[raw_df.index > pd.Timestamp(spec.val_end)]
    )

    def run(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, tuple[int, int]]]:
        ref = rob.preprocess_data(frame, window=small.w_ref, frequency=small.freq).copy()
        return run_validation_grid(small, frame, ref, origins)

    grid_a, best_a = run(raw_df)
    grid_b, best_b = run(raw_pert)
    pd.testing.assert_frame_equal(grid_a, grid_b, check_exact=True)
    assert best_a == best_b


def test_stock_parity_and_csv_parity_at_first_origin() -> None:
    """Library parity at the first origin and agreement with the committed CSV."""
    orig_df = _read_csv(ORIGIN_CSV_PATH)
    for cad_id in CADENCE_CONFIGS:
        spec, raw_df, _, test_origins = _load(cad_id)
        t0 = test_origins[0]
        verify_stock_parity_and_causality(spec, raw_df, t0)

        obs_c, obs_d = rob._smoothed_targets_at(spec, raw_df, t0)
        preds = forecast_all_models(raw_df, t0, spec, None, include_baselines=False)
        for mkey in ("dynasir_stock_default", "dynasir_stick_default"):
            _, _, pred_c, pred_d, info = preds[mkey]
            assert info["var_path"] == "full_var"
            mc = _compute_metrics(obs_c, pred_c)
            md = _compute_metrics(obs_d, pred_d)
            row = orig_df[
                (orig_df["cadence"] == cad_id)
                & (orig_df["target_type"] == "smooth")
                & (orig_df["model_key"] == mkey)
                & (orig_df["t_stop"] == t0.strftime("%Y-%m-%d"))
            ].iloc[0]
            for got, col in (
                (mc["smape"], "smape_cases"),
                (md["smape"], "smape_deaths"),
                (mc["mae"], "mae_cases"),
                (md["mae"], "mae_deaths"),
            ):
                assert np.isclose(got, float(row[col]), rtol=PARITY_REL_TOL, atol=1e-9), (mkey, col)


@pytest.mark.parametrize("cad_id", list(CADENCE_CONFIGS))
def test_recovery_warm_up_is_counted_on_the_smoothed_rows(cad_id: str) -> None:
    """Stick-breaking fits no row whose lagged cumulative cases are unobserved.

    Smoothing drops the first ``window`` raw rows, so the warm-up (the first
    ``L`` rows, where ``C(t - L)`` is filled with zero) is counted on the
    smoothed series. The data start in the middle of the epidemic, where the
    old raw-row rule let warm-up rows with ``R = 0`` into the fit. The stock
    comparator keeps the raw-row rule of stock dynasir 1.0.0.
    """
    spec, raw_df, _, test_origins = _load(cad_id)
    lag = spec.recovery_lag
    window = 3 if spec.freq != "D" else 7
    start = 60 if spec.freq != "D" else 400
    raw_tr = truncate_raw(raw_df.iloc[start:], test_origins[0])
    df_tr, fit_df = reconstruct_stage1_custom(raw_tr, spec, "stickbreaking_log_alpha", window)
    assert df_tr.index[0] > raw_tr.index[0]
    assert fit_df.index.min() > df_tr.index[lag - 1]
    lagged = df_tr["C"].shift(lag)
    assert lagged.loc[fit_df.index].notna().all()

    _, fit_stock = reconstruct_stage1_custom(raw_tr, spec, "stock_indep_logit", window)
    assert fit_stock.index.min() == df_tr.index[df_tr.index > raw_tr.index[lag - 1]][0]


# ---------------------------------------------------------------------------
# Stage 2 fallback branches and the reference ARIMA
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("variant", ["stock_indep_logit", "stickbreaking_log_alpha"])
def test_var_fallback_branches_are_recorded_and_finite(variant: str) -> None:
    """Constant latent columns are held and the path taken is reported."""
    spec, raw_df, _, test_origins = _load("weekly_2020_2026")
    raw_tr = truncate_raw(raw_df, test_origins[0])
    df_tr, fit_df = reconstruct_stage1_custom(raw_tr, spec, variant, spec.w_ref)
    cols = list(fit_df.columns)

    full = forecast_var_from_stage1(df_tr, fit_df, spec, variant, 3)
    assert full[4]["var_path"] == "full_var"
    assert full[4]["selected_lag"] <= full[4]["lag_bound"] == 3

    expected_paths = {1: "partial_var", 2: "autoreg", 3: "constant"}
    for n_const, path in expected_paths.items():
        mod = fit_df.copy()
        for col in cols[:n_const]:
            mod[col] = float(fit_df[col].iloc[-1])
        # A near-constant column (below the tolerance) is treated like a constant one.
        mod.iloc[0, 0] += 0.5 * rob.MIN_LATENT_COL_STD
        _, _, pred_c, pred_d, info = forecast_var_from_stage1(df_tr, mod, spec, variant, 3)
        assert info["var_path"] == path
        assert pred_c.shape == pred_d.shape == (spec.horizon,)
        assert np.isfinite(pred_c).all() and np.isfinite(pred_d).all()
        if path == "constant":
            assert info["selected_lag"] == 0


def test_reference_arima_differences_log_incidence() -> None:
    """The reference ARIMA follows the recent level; ARMA on levels reverts to the mean."""
    rng = np.random.default_rng(11)
    t = np.arange(240)
    level = 2.0e6 * np.exp(-t / 40.0) + 3.0e4  # early peak, long low tail
    inc = level * np.exp(rng.normal(0.0, 0.05, size=len(t)))

    fit, order, aic, n_bad = fit_best_arima_logdiff(inc)
    assert order[1] == 1 and np.isfinite(aic) and n_bad >= 0
    f_log = np.expm1(np.asarray(fit.forecast(steps=4), dtype=float))
    assert np.all(np.abs(f_log / inc[-1] - 1.0) < 0.5)

    legacy_fit, _, _ = rob._fit_best_arima_incidence(inc)
    f_lvl = np.asarray(legacy_fit.forecast(steps=4), dtype=float)
    # The stationary specification is pulled toward the full-history mean.
    assert f_lvl[-1] > f_log[-1]

    with pytest.raises(RuntimeError):
        fit_best_arima_logdiff(np.ones(5))


# ---------------------------------------------------------------------------
# Incidence-persistence baselines and constant-rate ablation (#11)
# ---------------------------------------------------------------------------


def test_incidence_persistence_closed_forms() -> None:
    """Last-observed, trailing-mean, and seasonal naive forecasts on a known series."""
    x = np.arange(1.0, 22.0)  # 1..21
    out = incidence_persistence_forecasts(x, steps=14, mean_steps=7, season_steps=7)
    assert set(out) == {"persist_last", "persist_mean", "seasonal_naive"}
    assert np.array_equal(out["persist_last"], np.full(14, 21.0))
    assert np.array_equal(out["persist_mean"], np.full(14, 18.0))  # mean(15..21)
    # Step h repeats the observation one season (or two) earlier on the same weekday.
    assert np.array_equal(out["seasonal_naive"], np.tile(np.arange(15.0, 22.0), 2))

    # Weekly cadence: no within-series season, four-step trailing mean.
    out_w = incidence_persistence_forecasts(x, steps=4, mean_steps=4, season_steps=0)
    assert set(out_w) == {"persist_last", "persist_mean"}
    assert np.array_equal(out_w["persist_mean"], np.full(4, 19.5))

    # Negative revisions and non-finite values never yield negative incidence.
    y = np.array([5.0, 3.0, np.nan, -40.0, 2.0, 1.0, -8.0])
    out_n = incidence_persistence_forecasts(y, steps=9, mean_steps=7, season_steps=7)
    for arr in out_n.values():
        assert arr.shape == (9,) and np.isfinite(arr).all() and (arr >= 0.0).all()
    assert np.array_equal(out_n["persist_last"], np.zeros(9))
    assert np.array_equal(out_n["persist_mean"], np.zeros(9))  # mean is negative, clipped
    assert np.array_equal(out_n["seasonal_naive"][:7], [5.0, 3.0, 0.0, 0.0, 2.0, 1.0, 0.0])

    with pytest.raises(RuntimeError):
        incidence_persistence_forecasts(np.ones(3), steps=4, mean_steps=7, season_steps=7)


def test_model_availability_by_cadence() -> None:
    """The seasonal naive forecast is daily-only; everything else runs on both cadences."""
    all_keys = [k for k, _ in MODEL_SPECS]
    daily = CADENCE_CONFIGS["daily_verified"]
    weekly = CADENCE_CONFIGS["weekly_2020_2026"]
    assert model_keys_for(daily) == all_keys
    assert model_keys_for(weekly) == [k for k in all_keys if k != "seasonal_naive"]
    assert (daily.recent_mean_steps, daily.season_steps) == (7, 7)
    assert (weekly.recent_mean_steps, weekly.season_steps) == (4, 0)
    assert ("dynasir_stick_tuned", "seasonal_naive") in comparisons_for(daily)
    assert ("dynasir_stick_tuned", "seasonal_naive") not in comparisons_for(weekly)
    assert len(comparisons_for(daily)) == len(comparisons_for(weekly)) + 1 == len(rob.PAIRED_COMPARISONS)


@pytest.mark.parametrize("cad_id", list(CADENCE_CONFIGS))
def test_persistence_baselines_use_raw_increments_up_to_the_origin(cad_id: str) -> None:
    """Production persistence forecasts equal independently computed raw statistics."""
    spec, raw_df, _, test_origins = _load(cad_id)
    best = _committed_best_params(cad_id)
    orig_df = _read_csv(ORIGIN_CSV_PATH)
    t0 = test_origins[len(test_origins) // 3]
    preds = forecast_all_models(raw_df, t0, spec, best, include_baselines=True)
    loc = int(raw_df.index.get_loc(t0))
    m = spec.recent_mean_steps
    obs_c, obs_d = rob._smoothed_targets_at(spec, raw_df, t0)
    for col, pos, obs in (("C", 2, obs_c), ("D", 3, obs_d)):
        cum = raw_df[col].to_numpy(dtype=float)
        inc = np.diff(cum[: loc + 1])  # raw increments at or before t0
        assert np.allclose(preds["persist_last"][pos], max(inc[-1], 0.0), rtol=0, atol=1e-9)
        assert np.allclose(preds["persist_mean"][pos], max(inc[-m:].mean(), 0.0), rtol=1e-12)
        # The trailing mean is a difference of cumulative counts m steps apart.
        assert np.isclose(preds["persist_mean"][pos][0], max((cum[loc] - cum[loc - m]) / m, 0.0), rtol=1e-9)
        if spec.season_steps >= 2:
            s_len = spec.season_steps
            expected = np.maximum([inc[-s_len + (h % s_len)] for h in range(spec.horizon)], 0.0)
            assert np.allclose(preds["seasonal_naive"][pos], expected, rtol=0, atol=1e-9)
        else:
            assert "seasonal_naive" not in preds
    if spec.freq == "D":
        # With m = w_ref the trailing mean is the last causally smoothed increment.
        assert spec.recent_mean_steps == spec.w_ref
        df_ref = rob.preprocess_data(raw_df, window=spec.w_ref, frequency=spec.freq)
        for col, pos in (("C", 2), ("D", 3)):
            last_smooth = float(df_ref[col].loc[t0] - df_ref[col].shift(1).loc[t0])
            assert np.isclose(preds["persist_mean"][pos][0], last_smooth, rtol=1e-6)

    # Agreement with the committed per-origin CSV.
    for mkey in ("persist_last", "persist_mean"):
        row = orig_df[
            (orig_df["cadence"] == cad_id)
            & (orig_df["target_type"] == "smooth")
            & (orig_df["model_key"] == mkey)
            & (orig_df["t_stop"] == t0.strftime("%Y-%m-%d"))
        ].iloc[0]
        assert np.isclose(_compute_metrics(obs_c, preds[mkey][2])["smape"], float(row["smape_cases"]), rtol=1e-9)
        assert np.isclose(_compute_metrics(obs_d, preds[mkey][3])["mae"], float(row["mae_deaths"]), rtol=1e-9)


@pytest.mark.parametrize("cad_id", list(CADENCE_CONFIGS))
def test_constant_rate_ablation_differs_from_the_var_model_only_in_stage2(cad_id: str) -> None:
    """Same Stage 1, origin state, and integrator; rates held constant instead of forecast."""
    spec, raw_df, _, test_origins = _load(cad_id)
    best = _committed_best_params(cad_id)
    orig_df = _read_csv(ORIGIN_CSV_PATH)
    variant = rob.CONST_RATE_VARIANT
    w_tuned, ml_tuned = best[variant]
    t0 = test_origins[len(test_origins) // 2]
    raw_tr = truncate_raw(raw_df, t0)
    df_tr, fit_df = reconstruct_stage1_custom(raw_tr, spec, variant, w_tuned)

    # Rates: last estimate, and the trailing mean on the natural (admissible) scale.
    a_all, b_all, g_all = rob._invert_forecast_levels(
        {"point": fit_df}, "point", "point", "point", variant
    )
    m = spec.recent_mean_steps
    last = constant_rates_from_stage1(fit_df, variant, "last", m)
    mean = constant_rates_from_stage1(fit_df, variant, "mean", m)
    assert np.allclose(last, (a_all[-1], b_all[-1], g_all[-1]), rtol=1e-12)
    assert np.allclose(mean, (a_all[-m:].mean(), b_all[-m:].mean(), g_all[-m:].mean()), rtol=1e-12)
    for a_c, b_c, g_c in (last, mean):
        assert a_c > 0.0 and b_c > 0.0 and g_c > 0.0 and b_c + g_c < 1.0
    with pytest.raises(ValueError):
        constant_rates_from_stage1(fit_df, variant, "median", m)

    # The production entry point uses exactly this Stage 1 (tuned window).
    preds = forecast_all_models(raw_df, t0, spec, best, include_baselines=False)
    for mkey, mode in rob.CONST_RATE_MODES.items():
        direct = forecast_constant_rates_from_stage1(df_tr, fit_df, spec, variant, mode)
        for got, exp in zip(preds[mkey][:4], direct[:4]):
            assert np.array_equal(got, exp), mkey
        assert np.isfinite(direct[2]).all() and (direct[2] >= 0.0).all()
        assert np.isfinite(direct[3]).all() and (direct[3] >= 0.0).all()
    assert not np.array_equal(preds["dynasir_const_last"][2], preds["dynasir_stick_tuned"][2])

    # Switching Stage 2 off in the VAR model (all latent columns constant at
    # their last value) reproduces the last-rate ablation exactly.
    frozen = fit_df.copy()
    for col in frozen.columns:
        frozen[col] = float(fit_df[col].iloc[-1])
    var_off = forecast_var_from_stage1(df_tr, frozen, spec, variant, ml_tuned)
    assert var_off[4]["var_path"] == "constant"
    for got, exp in zip(var_off[:4], preds["dynasir_const_last"][:4]):
        assert np.allclose(got, exp, rtol=1e-12, atol=1e-9)

    # Agreement with the committed per-origin CSV.
    obs_c, obs_d = rob._smoothed_targets_at(spec, raw_df, t0)
    for mkey in rob.CONST_RATE_MODES:
        row = orig_df[
            (orig_df["cadence"] == cad_id)
            & (orig_df["target_type"] == "smooth")
            & (orig_df["model_key"] == mkey)
            & (orig_df["t_stop"] == t0.strftime("%Y-%m-%d"))
        ].iloc[0]
        assert np.isclose(
            _compute_metrics(obs_c, preds[mkey][2])["smape"], float(row["smape_cases"]),
            rtol=PARITY_REL_TOL, atol=1e-9,
        )
        assert np.isclose(
            _compute_metrics(obs_d, preds[mkey][3])["smape"], float(row["smape_deaths"]),
            rtol=PARITY_REL_TOL, atol=1e-9,
        )


# ---------------------------------------------------------------------------
# Manuscript wiring
# ---------------------------------------------------------------------------


def test_manuscript_and_si_wiring_and_claims_discipline() -> None:
    """Both TeX sources load the macros, define every macro they use, and avoid stale claims."""
    article_tex = (REPO_ROOT / "paper" / "article.tex").read_text(encoding="utf-8")
    si_tex = (REPO_ROOT / "paper" / "supplementary_information.tex").read_text(encoding="utf-8")
    macros_tex = LATEX_PATH.read_text(encoding="utf-8")

    for tex in (article_tex, si_tex):
        assert r"\input{generated/rolling_origin_metrics.tex}" in tex
    assert r"\RollingOriginMainTableRows" in article_tex
    assert r"\label{tab:rolling_origin}" in article_tex
    for needle in (
        "Supplementary Table S10",
        "Supplementary Table S11",
        "Supplementary Table S12",
        "Supplementary Table S13",
        "Supplementary Fig. S9",
        "rolling_origin_benchmark.py",
        "rolling_origin_evaluation.png",
        r"\RollingOriginPairedTestsRows",
        r"\RollingOriginAblationPairedTestsRows",
    ):
        assert needle in si_tex, needle
    # Issue #11: the persistence baselines and the constant-rate ablation are reported
    # in the main text, with the size of the multiplicity family taken from the macros.
    for needle in (
        r"\RollPrimaryFamilySize",
        r"\RollPrimaryPersistTests",
        r"\RollPrimaryAblationTests",
        r"\RollPrimaryStageOneTests",
        "Incidence Persistence",
        "Constant-rate ablation",
    ):
        assert needle in article_tex, needle

    # Every rolling-origin macro used in the sources is defined by the generator.
    import re

    defined = set(re.findall(r"\\newcommand\{\\(Roll[A-Za-z]+)\}", macros_tex))
    for name, tex in (("article", article_tex), ("si", si_tex)):
        used = set(re.findall(r"\\(Roll[A-Za-z]+)", tex))
        assert used <= defined, f"{name}: undefined macros {sorted(used - defined)}"

    # K (origins) stays distinct from M (Monte Carlo replicates).
    for tex in (article_tex, si_tex):
        assert r"$M = \Roll" not in tex
        assert r"M = \Roll" not in tex

    # Claims the review found unsupported must not reappear.
    rolling_start = article_tex.index("Rolling-Origin Protocol")
    rolling_text = article_tex[rolling_start:]
    for stale in (
        "target-neutral",
        "all 464",
        "becomes decisive",
        "dominating",
        "all tested extrapolative comparators",
        "enables accurate",
        "Naive Persistence, and Linear Trend on both outcomes",
        "No comparator carries recent raw incidence forward",
        "no comparator carries recent raw incidence forward",
        "No comparator carries recent incidence forward",
        "leak-free",
    ):
        assert stale not in rolling_text, stale
        assert stale not in si_tex, stale

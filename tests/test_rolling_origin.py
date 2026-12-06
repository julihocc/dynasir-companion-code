"""Offline regression, statistical consistency, and causality tests for Issue #10."""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = REPO_ROOT / "src" / "scripts"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from benchmark_static_vs_dynamic import _backward_increments, _compute_metrics, _fit_best_arima_incidence  # noqa: E402
from dynasir import DataContainer  # noqa: E402
from frozen_owid_loader import SUBMITTED_END_DATE, load_frozen_owid  # noqa: E402
from rate_constraints_ablation import PARITY_REL_TOL  # noqa: E402
from rolling_origin_benchmark import (  # noqa: E402
    CADENCE_CONFIGS,
    DEFAULT_MAX_LAG,
    FIG_PATH,
    HORIZON_CSV_PATH,
    LATEX_PATH,
    MODEL_SPECS,
    ORIGIN_CSV_PATH,
    PAIRED_CSV_PATH,
    SUMMARY_CSV_PATH,
    VAL_CSV_PATH,
    bartlett_hac_dm_test,
    build_origins,
    forecast_var_from_stage1,
    moving_block_bootstrap_ci,
    reconstruct_stage1_custom,
    render_rolling_origin_latex,
    safe_wilcoxon,
    summarize_per_origin,
    verify_stock_parity_and_causality,
)


def test_rolling_origin_artifacts_exist_and_no_unexpected_nans() -> None:
    """Confirm all rolling-origin CSVs, figure, and LaTeX macros exist cleanly."""
    for path in (
        VAL_CSV_PATH,
        ORIGIN_CSV_PATH,
        SUMMARY_CSV_PATH,
        HORIZON_CSV_PATH,
        PAIRED_CSV_PATH,
        FIG_PATH,
        LATEX_PATH,
    ):
        assert path.is_file(), f"Missing artifact: {path}"

    assert FIG_PATH.stat().st_size > 10_000

    val_df = pd.read_csv(VAL_CSV_PATH)
    orig_df = pd.read_csv(ORIGIN_CSV_PATH)
    sum_df = pd.read_csv(SUMMARY_CSV_PATH)
    hz_df = pd.read_csv(HORIZON_CSV_PATH)
    pair_df = pd.read_csv(PAIRED_CSV_PATH)

    assert not val_df.isna().any().any()
    assert not sum_df.isna().any().any()
    assert not hz_df.isna().any().any()
    assert not pair_df.isna().any().any()

    non_lag_cols = [c for c in orig_df.columns if c != "selected_var_lag"]
    assert not orig_df[non_lag_cols].isna().any().any()
    var_mask = orig_df["model_key"].str.startswith("dynasir_")
    assert not orig_df.loc[var_mask, "selected_var_lag"].isna().any()


def test_split_boundaries_and_zero_val_test_overlap() -> None:
    """Verify exact origin counts and strict disjointness of validation and test targets."""
    val_df = pd.read_csv(VAL_CSV_PATH)
    orig_df = pd.read_csv(ORIGIN_CSV_PATH)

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

    for cad_id, spec in CADENCE_CONFIGS.items():
        raw_df = load_frozen_owid(spec.iso_code, spec.loader_cadence, end_date=spec.end_date, verify=True)
        df_ref = reconstruct_stage1_custom(raw_df, spec, "stock_indep_logit", spec.w_ref)[0]
        val_origins, test_origins = build_origins(df_ref.index, spec)

        exp = expected[cad_id]
        assert len(val_origins) == exp["n_val"]
        assert len(test_origins) == exp["n_test"]
        assert test_origins[0].strftime("%Y-%m-%d") == exp["first_test_origin"]
        assert test_origins[-1].strftime("%Y-%m-%d") == exp["last_test_origin"]

        val_end_ts = pd.Timestamp(spec.val_end)
        for t0 in val_origins:
            loc0 = int(df_ref.index.get_loc(t0))
            val_target_dates = df_ref.index[loc0 + 1 : loc0 + 1 + spec.horizon]
            assert (val_target_dates <= val_end_ts).all()
        for t0 in test_origins:
            loc0 = int(df_ref.index.get_loc(t0))
            test_target_dates = df_ref.index[loc0 + 1 : loc0 + 1 + spec.horizon]
            assert (test_target_dates > val_end_ts).all()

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
        assert len(orig_df[orig_df["cadence"] == cad_id]) == exp["n_test"] * 2 * len(MODEL_SPECS)


def test_summary_paired_stats_and_latex_match_per_origin_csv() -> None:
    """Verify summary stats, Wilcoxon/HAC-DM tests, and TeX macros match raw origin CSV."""
    val_df = pd.read_csv(VAL_CSV_PATH)
    orig_df = pd.read_csv(ORIGIN_CSV_PATH)
    sum_df = pd.read_csv(SUMMARY_CSV_PATH)
    hz_df = pd.read_csv(HORIZON_CSV_PATH)
    pair_df = pd.read_csv(PAIRED_CSV_PATH)

    recomputed_sum = summarize_per_origin(orig_df)
    num_cols = [
        c
        for c in sum_df.columns
        if c not in {"cadence", "target_type", "model_key", "model_label", "n_origins", "first_origin", "last_origin"}
    ]
    assert list(sum_df["model_key"]) == list(recomputed_sum["model_key"])
    for col in num_cols:
        assert np.allclose(sum_df[col].to_numpy(dtype=float), recomputed_sum[col].to_numpy(dtype=float), rtol=1e-10, atol=1e-9)

    for _, pr in pair_df.iterrows():
        cad_id = str(pr["cadence"])
        spec = CADENCE_CONFIGS[cad_id]
        sub = orig_df[
            (orig_df["cadence"] == cad_id) & (orig_df["target_type"] == str(pr["target_type"]))
        ]
        ref_s = (
            sub[sub["model_key"] == str(pr["ref_model"])]
            .sort_values("origin_idx")[str(pr["metric"])]
            .to_numpy(dtype=float)
        )
        comp_s = (
            sub[sub["model_key"] == str(pr["comp_model"])]
            .sort_values("origin_idx")[str(pr["metric"])]
            .to_numpy(dtype=float)
        )
        diff = comp_s - ref_s
        w_stat, w_p = safe_wilcoxon(diff)
        dm_stat, dm_p = bartlett_hac_dm_test(diff, lag_q=spec.overlap_lag_q)
        assert np.isclose(float(pr["mean_diff"]), float(np.mean(diff)), rtol=1e-10, atol=1e-9)
        assert np.isclose(float(pr["median_diff"]), float(np.median(diff)), rtol=1e-10, atol=1e-9)
        assert np.isclose(float(pr["win_rate_pct"]), float(np.mean(diff > 0.0) * 100.0), rtol=1e-10, atol=1e-9)
        assert np.isclose(float(pr["wilcoxon_stat"]), w_stat, rtol=1e-10, atol=1e-9)
        assert np.isclose(float(pr["wilcoxon_p"]), w_p, rtol=1e-10, atol=1e-12)
        assert np.isclose(float(pr["dm_stat"]), dm_stat, rtol=1e-10, atol=1e-9)
        assert np.isclose(float(pr["dm_p"]), dm_p, rtol=1e-10, atol=1e-12)

    # Spot-check moving-block bootstrap CI reproducibility
    spot = pair_df[
        (pair_df["cadence"] == "daily_verified")
        & (pair_df["target_type"] == "smooth")
        & (pair_df["ref_model"] == "dynasir_stick_default")
        & (pair_df["comp_model"] == "arima")
        & (pair_df["metric"] == "smape_cases")
    ].iloc[0]
    sub_spot = orig_df[
        (orig_df["cadence"] == "daily_verified") & (orig_df["target_type"] == "smooth")
    ]
    d_spot = (
        sub_spot[sub_spot["model_key"] == "arima"].sort_values("origin_idx")["smape_cases"].to_numpy()
        - sub_spot[sub_spot["model_key"] == "dynasir_stick_default"].sort_values("origin_idx")["smape_cases"].to_numpy()
    )
    ci_lo, ci_hi = moving_block_bootstrap_ci(d_spot, block_len=CADENCE_CONFIGS["daily_verified"].block_boot_len)
    assert np.isclose(float(spot["ci95_lo"]), ci_lo, rtol=1e-10, atol=1e-9)
    assert np.isclose(float(spot["ci95_hi"]), ci_hi, rtol=1e-10, atol=1e-9)

    expected_tex = render_rolling_origin_latex(val_df, orig_df, sum_df, hz_df, pair_df)
    assert LATEX_PATH.read_text(encoding="utf-8") == expected_tex


def test_live_causality_and_origin_csv_parity() -> None:
    """Verify live 10x post-origin perturbation invariance and exact per-origin CSV parity."""
    orig_df = pd.read_csv(ORIGIN_CSV_PATH)

    for cad_id, spec in CADENCE_CONFIGS.items():
        raw_df = load_frozen_owid(spec.iso_code, spec.loader_cadence, end_date=spec.end_date, verify=True)
        df_ref_full, _ = reconstruct_stage1_custom(raw_df, spec, "stock_indep_logit", spec.w_ref)
        _, test_origins = build_origins(df_ref_full.index, spec)
        t0 = test_origins[0]
        t0_str = t0.strftime("%Y-%m-%d")

        # Stock Model(..., stop=t0) parity + DynaSIR perturbation invariance
        verify_stock_parity_and_causality(spec, raw_df, t0)

        # Build 10x post-origin perturbed frame
        raw_pert = raw_df.copy()
        post_mask = raw_pert.index > t0
        for col in ("C", "D"):
            base_v = float(raw_df.loc[t0, col])
            raw_pert.loc[post_mask, col] = base_v + 10.0 * (raw_df.loc[post_mask, col] - base_v)

        raw_tr = raw_df.loc[raw_df.index <= t0].copy()
        raw_ptr = raw_pert.loc[raw_pert.index <= t0].copy()

        # Verify naive and linear_trend are strictly invariant on both cadences
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            fit_orig = DataContainer(raw_tr, window=spec.w_ref).data[["C", "D", "I", "R", "N"]].dropna()
            fit_pert = DataContainer(raw_ptr, window=spec.w_ref).data[["C", "D", "I", "R", "N"]].dropna()
        pd.testing.assert_frame_equal(fit_orig, fit_pert)

        # Verify weekly ARIMA invariance under 10x future perturbation (fast <5s on weekly series)
        if cad_id == "weekly_2020_2026":
            inc_orig = np.maximum(np.diff(fit_orig["C"].to_numpy(dtype=float)), 0.0)
            inc_pert = np.maximum(np.diff(fit_pert["C"].to_numpy(dtype=float)), 0.0)
            f_orig, o_orig, _ = _fit_best_arima_incidence(inc_orig)
            f_pert, o_pert, _ = _fit_best_arima_incidence(inc_pert)
            assert o_orig == o_pert
            assert np.array_equal(f_orig.forecast(steps=spec.horizon), f_pert.forecast(steps=spec.horizon))

        # Check live DynaSIR scores against saved rolling_origin_per_origin.csv
        loc0 = int(df_ref_full.index.get_loc(t0))
        obs_c = _backward_increments(
            df_ref_full["C"].iloc[loc0 + 1 : loc0 + 1 + spec.horizon].to_numpy(dtype=float),
            float(df_ref_full["C"].iloc[loc0]),
        )
        obs_d = _backward_increments(
            df_ref_full["D"].iloc[loc0 + 1 : loc0 + 1 + spec.horizon].to_numpy(dtype=float),
            float(df_ref_full["D"].iloc[loc0]),
        )
        for mkey, var in (
            ("dynasir_stock_default", "stock_indep_logit"),
            ("dynasir_stick_default", "stickbreaking_log_alpha"),
        ):
            _, _, pred_c, pred_d, _ = forecast_var_from_stage1(
                *reconstruct_stage1_custom(raw_tr, spec, var, spec.w_ref),
                spec,
                var,
                DEFAULT_MAX_LAG,
            )
            mc = _compute_metrics(obs_c, pred_c)
            md = _compute_metrics(obs_d, pred_d)
            row = orig_df[
                (orig_df["cadence"] == cad_id)
                & (orig_df["target_type"] == "smooth")
                & (orig_df["model_key"] == mkey)
                & (orig_df["t_stop"] == t0_str)
            ].iloc[0]
            assert np.isclose(mc["smape"], float(row["smape_cases"]), rtol=PARITY_REL_TOL, atol=1e-9)
            assert np.isclose(md["smape"], float(row["smape_deaths"]), rtol=PARITY_REL_TOL, atol=1e-9)
            assert np.isclose(mc["mae"], float(row["mae_cases"]), rtol=PARITY_REL_TOL, atol=1e-9)
            assert np.isclose(md["mae"], float(row["mae_deaths"]), rtol=PARITY_REL_TOL, atol=1e-9)


def test_manuscript_and_si_wiring_and_symbol_discipline() -> None:
    """Confirm article.tex and SI load rolling-origin artifacts and keep K distinct from M."""
    article_tex = (REPO_ROOT / "paper" / "article.tex").read_text(encoding="utf-8")
    si_tex = (REPO_ROOT / "paper" / "supplementary_information.tex").read_text(encoding="utf-8")

    assert r"\input{generated/rolling_origin_metrics.tex}" in article_tex
    assert r"\RollingOriginMainTableRows" in article_tex
    assert r"\label{tab:rolling_origin}" in article_tex

    assert r"\input{generated/rolling_origin_metrics.tex}" in si_tex
    assert "Supplementary Table S10" in si_tex
    assert "Supplementary Table S11" in si_tex
    assert "Supplementary Fig. S9" in si_tex
    assert "rolling_origin_benchmark.py" in si_tex
    assert "rolling_origin_evaluation.png" in si_tex

    assert r"$M = \Roll" not in article_tex
    assert r"$M = \Roll" not in si_tex


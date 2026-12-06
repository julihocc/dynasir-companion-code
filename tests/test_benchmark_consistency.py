"""Regression tests enforcing single-source consistency across CSVs, Figure 4, and LaTeX (#5)."""

from __future__ import annotations

import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from benchmark_static_vs_dynamic import (  # noqa: E402
    _backward_increments,
    _safe_mape,
    _smape,
    fit_dynamic_sird,
)
from dynasir import DataContainer  # noqa: E402
from export_benchmark_latex import render_benchmark_latex  # noqa: E402
from frozen_owid_loader import SUBMITTED_END_DATE, load_frozen_owid  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
BENCH_DIR = REPO_ROOT / "paper" / "companion_figures" / "benchmark"
RESULTS_CSV = BENCH_DIR / "benchmark_multibaseline_results.csv"
RANKED_CSV = BENCH_DIR / "benchmark_summary_ranked.csv"
DATE_MATCHED_CSV = BENCH_DIR / "benchmark_date_matched_predictions.csv"
COMP_CSV = REPO_ROOT / "paper" / "benchmark_comparison.csv"
LATEX_TEX = REPO_ROOT / "paper" / "generated" / "benchmark_metrics.tex"


def test_benchmark_artifacts_exist() -> None:
    for path in (RESULTS_CSV, RANKED_CSV, DATE_MATCHED_CSV, COMP_CSV, LATEX_TEX):
        assert path.is_file(), f"Missing canonical benchmark artifact: {path}"


def test_date_matched_csv_matches_results_metrics_exactly() -> None:
    results_df = pd.read_csv(RESULTS_CSV)
    dm_df = pd.read_csv(DATE_MATCHED_CSV)

    assert len(dm_df) == 12
    assert list(dm_df["step"]) == list(range(1, 13))
    assert dm_df["date"].iloc[0] == "2025-02-08"
    assert dm_df["date"].iloc[-1] == "2025-02-19"
    assert not dm_df.isna().any().any()

    raw_df = load_frozen_owid("OWID_WRL", cadence="raw_daily_full", end_date=SUBMITTED_END_DATE)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        container = DataContainer(raw_df, window=7)
    data_fit = container.data[["C", "D", "I", "R", "N"]].dropna()
    n_train = int(len(data_fit) * 0.8)
    anchor_c = float(data_fit["C"].iloc[n_train - 1])
    anchor_d = float(data_fit["D"].iloc[n_train - 1])

    obs_inc_c = _backward_increments(dm_df["obs_cum_cases"].to_numpy(), anchor_c)
    obs_inc_d = _backward_increments(dm_df["obs_cum_deaths"].to_numpy(), anchor_d)
    assert np.allclose(dm_df["obs_inc_cases"].to_numpy(), obs_inc_c, rtol=0.0, atol=1e-9)
    assert np.allclose(dm_df["obs_inc_deaths"].to_numpy(), obs_inc_d, rtol=0.0, atol=1e-9)

    for _, row in results_df.iterrows():
        key = row["short_key"]
        pred_cum_c = dm_df[f"{key}_cum_cases"].to_numpy(dtype=float)
        pred_inc_c = dm_df[f"{key}_inc_cases"].to_numpy(dtype=float)
        pred_cum_d = dm_df[f"{key}_cum_deaths"].to_numpy(dtype=float)
        pred_inc_d = dm_df[f"{key}_inc_deaths"].to_numpy(dtype=float)

        assert np.allclose(pred_inc_c, _backward_increments(pred_cum_c, anchor_c), rtol=0.0, atol=1e-9)
        assert np.allclose(pred_inc_d, _backward_increments(pred_cum_d, anchor_d), rtol=0.0, atol=1e-9)

        assert np.isclose(np.mean(np.abs(obs_inc_c - pred_inc_c)), float(row["mae_incident_cases"]), rtol=0.0, atol=1e-9)
        assert np.isclose(_safe_mape(obs_inc_c, pred_inc_c), float(row["mape_incident_cases"]), rtol=0.0, atol=1e-9)
        assert np.isclose(_smape(obs_inc_c, pred_inc_c), float(row["smape_incident_cases"]), rtol=0.0, atol=1e-9)

        assert np.isclose(np.mean(np.abs(obs_inc_d - pred_inc_d)), float(row["mae_incident_deaths"]), rtol=0.0, atol=1e-9)
        assert np.isclose(_safe_mape(obs_inc_d, pred_inc_d), float(row["mape_incident_deaths"]), rtol=0.0, atol=1e-9)
        assert np.isclose(_smape(obs_inc_d, pred_inc_d), float(row["smape_incident_deaths"]), rtol=0.0, atol=1e-9)


def test_dynamic_sird_single_pass_matches_date_matched_and_bands() -> None:
    dm_df = pd.read_csv(DATE_MATCHED_CSV)
    raw_df = load_frozen_owid("OWID_WRL", cadence="raw_daily_full", end_date=SUBMITTED_END_DATE)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        container = DataContainer(raw_df, window=7)
        data_fit = container.data[["C", "D", "I", "R", "N"]].dropna()
        central_res, ens_res, bands, _ = fit_dynamic_sird(
            container, data_fit, split_ratio=0.8, max_lag=3, eval_steps=12
        )

    assert np.allclose(dm_df["dynasir_central_cum_cases"], central_res["pred"]["C"], rtol=1e-7, atol=1e-6)
    assert np.allclose(dm_df["dynasir_central_cum_deaths"], central_res["pred"]["D"], rtol=1e-7, atol=1e-6)
    assert np.allclose(dm_df["dynasir_central_active_I"], central_res["pred"]["I"], rtol=1e-7, atol=1e-6)
    assert np.allclose(dm_df["dynasir_ens_mean_cum_cases"], ens_res["pred"]["C"], rtol=1e-7, atol=1e-6)
    assert np.allclose(dm_df["dynasir_ens_mean_cum_deaths"], ens_res["pred"]["D"], rtol=1e-7, atol=1e-6)

    for band_col in ("inc_cases_q025", "inc_cases_q25", "inc_cases_q75", "inc_cases_q975", "inc_deaths_q025", "inc_deaths_q975"):
        assert np.allclose(dm_df[band_col], bands[band_col], rtol=1e-7, atol=1e-6)


def test_latex_macros_match_canonical_csvs_byte_for_byte() -> None:
    results_df = pd.read_csv(RESULTS_CSV)
    dm_df = pd.read_csv(DATE_MATCHED_CSV)
    expected_tex = render_benchmark_latex(results_df, dm_df)
    actual_tex = LATEX_TEX.read_text(encoding="utf-8")
    assert actual_tex == expected_tex

    # R2.5 guard: confirm death MAE reductions against Naive vs ARIMA are distinct and accurate.
    by_key = {row["short_key"]: row for _, row in results_df.iterrows()}
    diff_naive = float(by_key["naive"]["mae_incident_deaths"]) - float(
        by_key["dynasir_central"]["mae_incident_deaths"]
    )
    diff_arima = float(by_key["arima"]["mae_incident_deaths"]) - float(
        by_key["dynasir_central"]["mae_incident_deaths"]
    )
    m_naive = re.search(r"\\newcommand\{\\AbsMaeRedDeathVsNaive\}\{([0-9.,]+)\}", actual_tex)
    m_arima = re.search(r"\\newcommand\{\\AbsMaeRedDeathVsArima\}\{([0-9.,]+)\}", actual_tex)
    assert m_naive and m_arima
    assert m_naive.group(1) == f"{diff_naive:,.1f}"
    assert m_arima.group(1) == f"{diff_arima:,.1f}"


def test_issue6_smape_table_fig3_and_notation_guards() -> None:
    actual_tex = LATEX_TEX.read_text(encoding="utf-8")
    supp_match = re.search(
        r"\\newcommand\{\\BenchmarkSuppSummaryRows\}\{(.*?)\}\n\\newcommand\{\\BenchmarkDateMatchedCasesRows\}",
        actual_tex,
        flags=re.S,
    )
    assert supp_match, "Missing \\BenchmarkSuppSummaryRows in benchmark_metrics.tex"
    supp_rows = [line for line in supp_match.group(1).strip().splitlines() if line.strip()]
    assert len(supp_rows) == 6
    for row in supp_rows:
        assert row.count("&") == 8, f"Expected 9 columns in Table S1 row: {row}"

    supp_block = supp_match.group(1)
    for expected_smape in ("6.9", "5.7", "7.2", "7.9", "200.0"):
        assert expected_smape in supp_block, f"Expected sMAPE value {expected_smape} in Table S1"

    fig3_path = REPO_ROOT / "paper" / "figures" / "parameter_drift_visualization.png"
    assert fig3_path.is_file(), f"Missing Figure 3 asset: {fig3_path}"

    for script_name in ("regenerate_main_figures.py", "companion_analysis.py"):
        script_text = (SCRIPTS_DIR / script_name).read_text(encoding="utf-8")
        assert "Actual α(t)" not in script_text, f"Stale Actual label in {script_name}"
        assert r"Actual \alpha(t)" not in script_text, f"Stale Actual label in {script_name}"
        assert "Model Overestimates" not in script_text, f"Inverted shading label in {script_name}"
        assert "Estimated" in script_text, f"Expected Estimated label in {script_name}"

    article_tex = (REPO_ROOT / "paper" / "article.tex").read_text(encoding="utf-8")
    assert "O(N)" not in article_tex, "Found overloaded O(N) in paper/article.tex"
    assert "O(T)" in article_tex, "Expected O(T) Stage 1 complexity notation in paper/article.tex"
    assert r"\max(|y_{\text{obs},i}|, 1)" in article_tex, "Expected floored MAPE denominator in Eq. (10)"
    assert r"\text{sMAPE}" in article_tex, "Expected sMAPE equation/definition in paper/article.tex"
    assert r"$\alpha=1$" not in article_tex and r"\alpha = 1" not in article_tex


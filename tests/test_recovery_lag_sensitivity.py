"""Regression tests for compartment reconstruction equations and lag sensitivity (#8)."""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from dynasir import DataContainer, Model  # noqa: E402
from frozen_owid_loader import SUBMITTED_END_DATE, load_frozen_owid  # noqa: E402
from recovery_lag_sensitivity import (  # noqa: E402
    CSV_PATH,
    FIG_PATH,
    LATEX_PATH,
    RecoveryLagDataContainer,
    discrete_erlang_kernel,
    render_recovery_lag_latex,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _run_model(container: DataContainer, stop_date: str, steps: int = 12) -> tuple[np.ndarray, np.ndarray]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = Model(container, stop=stop_date)
        model.create_model()
        model.fit_model(max_lag=3)
        model.forecast(steps=steps)
        model.run_simulations(n_jobs=1)
        model.generate_result()
    c_pred = model.results["C"]["point|point|point"].to_numpy(dtype=float)[:steps]
    d_pred = model.results["D"]["point|point|point"].to_numpy(dtype=float)[:steps]
    return c_pred, d_pred


def test_baseline_parity_with_stock_datacontainer() -> None:
    for cadence, end_date in (("raw_daily_full", SUBMITTED_END_DATE), ("daily_verified", None)):
        raw = load_frozen_owid("OWID_WRL", cadence=cadence, end_date=end_date, verify=True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            stock = DataContainer(raw, window=7)
            proto = RecoveryLagDataContainer(raw, window=7, recovery_lag=14)
        max_diff = float((proto.data[stock.data.columns] - stock.data).abs().max().max())
        assert max_diff < 1e-12, f"{cadence} max parity diff={max_diff}"


def test_reconstruction_algebraic_identities_and_clamp() -> None:
    raw = load_frozen_owid("OWID_WRL", cadence="raw_daily_full", end_date=SUBMITTED_END_DATE, verify=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        unclamped = RecoveryLagDataContainer(raw, window=7, recovery_lag=14, clamp_nonneg_R=False)
        clamped = RecoveryLagDataContainer(raw, window=7, recovery_lag=14, clamp_nonneg_R=True)

    u = unclamped.data
    c_lag = u["C"].shift(14).fillna(0.0)
    assert np.allclose(u["I"], u["C"] - c_lag, rtol=0.0, atol=1e-6)
    assert np.allclose(u["R"] + u["I"] + u["D"], u["C"], rtol=0.0, atol=1e-6)
    assert np.allclose(u["S"] + u["I"] + u["R"] + u["D"], u["N"], rtol=0.0, atol=1e-5)
    assert int((u["R"] < 0).sum()) == 29
    assert int((u["dR"].iloc[:-1] < 0).sum()) == 25

    c = clamped.data
    assert (c["R"] >= 0.0).all()
    assert int((c["R"] < 0).sum()) == 0
    assert int((c["dR"].iloc[:-1] < 0).sum()) == 0
    assert np.allclose(c["R"] + c["I"] + c["D"], c["C"], rtol=0.0, atol=1e-6)
    assert np.allclose(c["S"] + c["I"] + c["R"] + c["D"], c["N"], rtol=0.0, atol=1e-5)


def test_discrete_erlang4_kernel_properties() -> None:
    lags, weights = discrete_erlang_kernel(mean=14.0, shape=4.0, max_lag=56)
    assert lags[0] == 1
    assert lags[-1] == 56
    assert np.all(weights >= 0.0)
    assert np.isclose(float(weights.sum()), 1.0, rtol=0.0, atol=1e-12)
    eff_mean = float((lags * weights).sum())
    assert 13.95 <= eff_mean <= 14.05


def test_perturbation_causality_across_specifications() -> None:
    raw = load_frozen_owid("OWID_WRL", cadence="raw_daily_full", end_date=SUBMITTED_END_DATE, verify=True)
    perturbed = raw.copy()
    cutoff = pd.Timestamp("2025-02-07")
    mask = perturbed.index > cutoff
    inc_c = perturbed["C"].diff().fillna(0.0)
    inc_d = perturbed["D"].diff().fillna(0.0)
    perturbed.loc[mask, "C"] = float(perturbed.loc[cutoff, "C"]) + (inc_c.loc[mask] * 10.0).cumsum()
    perturbed.loc[mask, "D"] = float(perturbed.loc[cutoff, "D"]) + (inc_d.loc[mask] * 10.0).cumsum()

    erlang_kernel = discrete_erlang_kernel(mean=14.0, shape=4.0, max_lag=56)
    specs = [
        dict(recovery_lag=7, clamp_nonneg_R=False, kernel_weights=None),
        dict(recovery_lag=21, clamp_nonneg_R=False, kernel_weights=None),
        dict(recovery_lag=14, clamp_nonneg_R=True, kernel_weights=None),
        dict(recovery_lag=14, clamp_nonneg_R=False, kernel_weights=erlang_kernel),
    ]

    for kwargs in specs:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            dc_orig = RecoveryLagDataContainer(raw, window=7, **kwargs)
            dc_pert = RecoveryLagDataContainer(perturbed, window=7, **kwargs)
            m_orig = Model(dc_orig, stop="2025-02-07")
            m_pert = Model(dc_pert, stop="2025-02-07")

        tr_orig = m_orig.training_container.data
        tr_pert = m_pert.training_container.data
        for col in ("S", "I", "R", "D", "alpha", "beta", "gamma"):
            diff = float((tr_orig[col] - tr_pert[col]).abs().max())
            assert diff == 0.0, f"Leakage in {col} for {kwargs}: {diff}"

        c_orig, d_orig = _run_model(dc_orig, "2025-02-07")
        c_pert, d_pert = _run_model(dc_pert, "2025-02-07")
        assert np.allclose(c_orig, c_pert, rtol=0.0, atol=1e-10)
        assert np.allclose(d_orig, d_pert, rtol=0.0, atol=1e-10)


def test_single_source_recovery_lag_artifacts_and_disclosures() -> None:
    assert CSV_PATH.is_file(), f"Missing {CSV_PATH}"
    assert LATEX_PATH.is_file(), f"Missing {LATEX_PATH}"
    assert FIG_PATH.is_file(), f"Missing {FIG_PATH}"

    df = pd.read_csv(CSV_PATH)
    assert len(df) == 12
    assert set(df["regime"]) == {"submitted_daily", "verified_daily"}
    assert df.groupby("regime").size().to_dict() == {"submitted_daily": 6, "verified_daily": 6}

    numeric_cols = [
        "n_r_neg",
        "n_dr_neg",
        "n_beta_clipped",
        "median_i_hat",
        "median_alpha",
        "median_r0",
        "mae_inc_cases",
        "mape_inc_cases",
        "smape_inc_cases",
        "mae_inc_deaths",
        "mape_inc_deaths",
        "smape_inc_deaths",
    ]
    assert np.all(np.isfinite(df[numeric_cols].to_numpy(dtype=float)))

    # Baseline row must match Table 1 / benchmark_multibaseline_results.csv exactly
    bench_csv = REPO_ROOT / "paper" / "companion_figures" / "benchmark" / "benchmark_multibaseline_results.csv"
    bench_df = pd.read_csv(bench_csv)
    bench_central = bench_df[bench_df["short_key"] == "dynasir_central"].iloc[0]
    sub_base = df[(df["regime"] == "submitted_daily") & (df["spec_key"] == "fixed_14d_baseline")].iloc[0]
    for metric_col in (
        "mae_inc_cases",
        "mape_inc_cases",
        "smape_inc_cases",
        "mae_inc_deaths",
        "mape_inc_deaths",
        "smape_inc_deaths",
    ):
        bench_col = metric_col.replace("_inc_", "_incident_")
        assert np.isclose(float(sub_base[metric_col]), float(bench_central[bench_col]), rtol=0.0, atol=1e-9)

    expected_tex = render_recovery_lag_latex(df)
    actual_tex = LATEX_PATH.read_text(encoding="utf-8")
    assert actual_tex == expected_tex

    article_tex = (REPO_ROOT / "paper" / "article.tex").read_text(encoding="utf-8")
    for required_token in (
        r"\input{generated/recovery_lag_metrics.tex}",
        r"\hat{R}(t)",
        r"\hat{I}(t)",
        r"\Delta\hat{R}(t)",
        "delay-reconstructed",
    ):
        assert required_token in article_tex, f"Missing '{required_token}' in paper/article.tex"

    si_tex = (REPO_ROOT / "paper" / "supplementary_information.tex").read_text(encoding="utf-8")
    for required_token in (
        r"\input{generated/recovery_lag_metrics.tex}",
        r"\RecoveryLagSubmittedRows",
        r"\RecoveryLagVerifiedRows",
        "recovery_lag_sensitivity.png",
    ):
        assert required_token in si_tex, f"Missing '{required_token}' in paper/supplementary_information.tex"

    fig_script = (SCRIPTS_DIR / "regenerate_main_figures.py").read_text(encoding="utf-8")
    assert "Reconstructed Proxy (7-day smoothed, L=14d)" in fig_script

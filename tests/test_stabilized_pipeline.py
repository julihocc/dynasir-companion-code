"""Causality, stability, single-source macro, and figure tests for Project #46."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = REPO_ROOT / "src" / "scripts"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import figure_style as fs
import stabilized_forecast_benchmark as sfb
import wastewater_varx_benchmark as wvb
from dynasir.models.constrained import ConstrainedSIRDModel
from dynasir.models.hierarchical import HierarchicalLatentVAR
from frozen_nwss_loader import load_frozen_nwss_weekly
from frozen_owid_loader import load_frozen_owid
from PIL import Image

PAPER_DIR = REPO_ROOT / "paper"
GENERATED_DIR = PAPER_DIR / "generated"


def test_stabilized_and_varx_10x_post_cutoff_causality() -> None:
    raw = load_frozen_owid(iso_code="USA", cadence="weekly_2020_2026", end_date="2023-04-30", verify=True)
    nwss = load_frozen_nwss_weekly(verify_hash=True)["ww_percentile"]
    t0 = "2022-10-02"

    m_clean = ConstrainedSIRDModel.stabilized(
        raw, window=1, frequency="W-SUN", recovery_lag=2, max_lag=3, stop=t0, exog=nwss
    ).fit()
    fc_clean = m_clean.forecast(4)
    sim_clean = m_clean.simulate(4, n_paths=30, seed=7)

    raw_pert = raw.copy()
    mask = raw_pert.index > pd.Timestamp(t0)
    raw_pert.loc[mask, "C"] = raw_pert.loc[t0, "C"] + 10.0 * (raw_pert.loc[mask, "C"] - raw_pert.loc[t0, "C"])
    raw_pert.loc[mask, "D"] = raw_pert.loc[t0, "D"] + 10.0 * (raw_pert.loc[mask, "D"] - raw_pert.loc[t0, "D"])
    nwss_pert = nwss.copy()
    nwss_pert.loc[nwss_pert.index > pd.Timestamp(t0)] = 99.9

    m_pert = ConstrainedSIRDModel.stabilized(
        raw_pert, window=1, frequency="W-SUN", recovery_lag=2, max_lag=3, stop=t0, exog=nwss_pert
    ).fit()
    fc_pert = m_pert.forecast(4)
    sim_pert = m_pert.simulate(4, n_paths=30, seed=7)

    pd.testing.assert_frame_equal(fc_clean, fc_pert, check_exact=True)
    np.testing.assert_array_equal(sim_clean.new_cases, sim_pert.new_cases)
    np.testing.assert_array_equal(sim_clean.new_deaths, sim_pert.new_deaths)

    # Hierarchical mlVAR causality check
    bra = load_frozen_owid(iso_code="BRA", cadence="weekly_2020_2026", end_date="2023-04-30", verify=True)
    bra_pert = bra.copy()
    bra_pert.loc[bra_pert.index > pd.Timestamp(t0), "C"] *= 10.0
    h1 = HierarchicalLatentVAR({"USA": raw, "BRA": bra}, stop=t0).fit().forecast_bottom_up_global(4)
    h2 = HierarchicalLatentVAR({"USA": raw_pert, "BRA": bra_pert}, stop=t0).fit().forecast_bottom_up_global(4)
    pd.testing.assert_frame_equal(h1, h2, check_exact=True)


def test_render_reproduces_macros_and_no_prefix_collisions() -> None:
    before_stab = sfb.LATEX_PATH.read_text(encoding="utf-8")
    before_varx = wvb.LATEX_PATH.read_text(encoding="utf-8")

    sfb.render_figure_and_latex(sfb._load_committed())
    wvb.render_latex(
        {
            "summary": pd.read_csv(wvb.OUT_DIR / "wastewater_varx_summary.csv"),
            "test": pd.read_csv(wvb.OUT_DIR / "wastewater_varx_per_step.csv"),
        }
    )

    assert sfb.LATEX_PATH.read_text(encoding="utf-8") == before_stab
    assert wvb.LATEX_PATH.read_text(encoding="utf-8") == before_varx

    stab_names = set(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}", before_stab))
    varx_names = set(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}", before_varx))
    assert all(n.startswith("Stab") for n in stab_names)
    assert all(n.startswith("Varx") for n in varx_names)

    for tex_path in (PAPER_DIR / "article.tex", PAPER_DIR / "supplementary_information.tex"):
        txt = tex_path.read_text(encoding="utf-8")
        used_s = set(re.findall(r"\\(Stab[A-Za-z]+)", txt))
        used_v = set(re.findall(r"\\(Varx[A-Za-z]+)", txt))
        assert used_s <= stab_names, f"{tex_path.name}: undefined {used_s - stab_names}"
        assert used_v <= varx_names, f"{tex_path.name}: undefined {used_v - varx_names}"

    # Verify zero macro name collisions across all generated/*.tex
    seen: dict[str, str] = {}
    for g in sorted(GENERATED_DIR.glob("*.tex")):
        for n in re.findall(r"\\newcommand\{\\([A-Za-z]+)\}", g.read_text(encoding="utf-8")):
            assert n not in seen, f"Macro collision {n} in {g.name} and {seen[n]}"
            seen[n] = g.name


def test_figure_seven_size_and_exports() -> None:
    png_path = sfb.FIG_PATH
    pdf_path = sfb.FIG_PATH.with_suffix(".pdf")
    assert png_path.is_file() and pdf_path.is_file()
    lower, upper = 0.85 * fs.TEXT_WIDTH_IN, fs.TEXT_WIDTH_IN
    with Image.open(png_path) as im:
        dpi = im.info["dpi"]
        png_width_in = im.size[0] / dpi[0]
        assert abs(dpi[0] - fs.PNG_DPI) < 1 and abs(dpi[1] - fs.PNG_DPI) < 1
        assert lower < png_width_in <= upper + 1 / fs.PNG_DPI
    boxes = re.findall(
        rb"/MediaBox\s*\[\s*([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s*\]",
        pdf_path.read_bytes(),
    )
    assert boxes
    x0, _, x1, _ = boxes[-1]
    pdf_width_in = (float(x1) - float(x0)) / 72.0
    assert lower < pdf_width_in <= upper + 1e-6


def test_paired_tests_families_and_causal_seasonal_naive_parity() -> None:
    sel_df = pd.read_csv(sfb.OUT_DIR / "stabilized_selection_summary.csv")
    assert {"daily_verified_smooth", "daily_verified_raw", "weekly_2020_2026"} <= set(sel_df["dataset"])
    assert np.all(np.isfinite(sel_df["val_smape_cases"].to_numpy(dtype=float)))

    paired_df = pd.read_csv(sfb.OUT_DIR / "stabilized_paired_tests.csv")
    assert set(paired_df["family"]) == {"global_rolling", "pooled_panel", "per_country_panel", "pathogen"}
    assert set(paired_df["metric"]) == {"smape", "wis_log"}
    for col in ("mean_diff", "ci95_lo", "ci95_hi", "p_value", "p_holm"):
        assert np.all(np.isfinite(paired_df[col].to_numpy(dtype=float))), col

    # Causal 7-day seasonal naive in stabilized_point_summary must match rolling_origin_per_origin.csv
    pt_df = pd.read_csv(sfb.OUT_DIR / "stabilized_point_summary.csv")
    ro_df = pd.read_csv(
        REPO_ROOT / "paper" / "companion_figures" / "rolling_origin" / "rolling_origin_per_origin.csv"
    )
    sn_ro = ro_df[
        (ro_df["cadence"] == "daily_verified")
        & (ro_df["target_type"] == "raw")
        & (ro_df["model_key"] == "seasonal_naive")
    ]
    for outcome in ("cases", "deaths"):
        actual = float(
            pt_df[
                (pt_df["dataset"] == "daily_verified_raw")
                & (pt_df["outcome"] == outcome)
                & (pt_df["model"] == "persistence_ref")
            ]["mean_smape"].iloc[0]
        )
        expected = float(sn_ro[f"smape_{outcome}"].mean())
        assert abs(actual - expected) < 1e-9, f"{outcome}: {actual} != {expected}"

    # Verify Holm count macros and Supplementary Table S29 rows match CSV exactly
    tex_txt = sfb.LATEX_PATH.read_text(encoding="utf-8")
    sig_df = paired_df[paired_df["p_holm"] < 0.05]
    expected_counts = {
        "StabHolmTotalTests": str(len(paired_df)),
        "StabHolmSigCount": str(len(sig_df)),
        "StabHolmFavorCount": str(int((sig_df["mean_diff"] > 0.0).sum())),
        "StabHolmAdverseCount": str(int((sig_df["mean_diff"] < 0.0).sum())),
    }
    for m_name, m_val in expected_counts.items():
        assert f"\\newcommand{{\\{m_name}}}{{{m_val}}}" in tex_txt, m_name
    m_rows = re.search(r"\\newcommand\{\\StabHolmSignificantTableRows\}\{(.*?)\}\n", tex_txt, re.DOTALL)
    assert m_rows is not None
    row_lines = [ln for ln in m_rows.group(1).strip().splitlines() if ln.strip()]
    assert len(row_lines) == len(sig_df)

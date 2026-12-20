"""Offline tests for the country-mix diagnostic of the global rate and the main figures (#14).

Covered: additivity of the Stage 1 quantities across the six panel countries
and the rest of the world; the prevalence-weighted identity for the global
transmission rate; exactness of the within/composition decomposition on
synthetic data, including an entity that stops and resumes reporting; the
detection of reporting gaps; regeneration of the committed CSVs and LaTeX
macros; the claims made in the manuscript; the wiring of the manuscript, the
bibliography, and the figure files; and the vector and 600 DPI raster exports
of Figures 1 to 4 and 6, drawn at the printed text width.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = REPO_ROOT / "src" / "scripts"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import aggregation_bias as ab  # noqa: E402
import figure_style as fs  # noqa: E402

PAPER_DIR = REPO_ROOT / "paper"
GENERATED_DIR = PAPER_DIR / "generated"
MAIN_FIGURES = (
    "sird_compartments_visualization",
    "time_dependent_rates_visualization",
    "parameter_drift_visualization",
    "forecasting_analysis_visualization",
)
_MEDIABOX = re.compile(rb"/MediaBox\s*\[\s*([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s*\]")


def assert_drawn_at_text_width(png: Path, pdf: Path) -> None:
    """Check that a figure included unscaled is drawn at the printed text width.

    Its fonts then print at their nominal size, and it never overflows the text: the
    600 DPI PNG may exceed ``TEXT_WIDTH_IN`` by one pixel of rounding, and the PDF that
    the manuscript includes (page width from its MediaBox, 72 bp to the inch) not at all.
    Both must be at least 85% of the text width.
    """
    lower, upper = 0.85 * fs.TEXT_WIDTH_IN, fs.TEXT_WIDTH_IN
    with Image.open(png) as im:
        dpi = im.info["dpi"]
        png_width_in = im.size[0] / dpi[0]
    assert abs(dpi[0] - fs.PNG_DPI) < 1 and abs(dpi[1] - fs.PNG_DPI) < 1
    assert lower < png_width_in <= upper + 1 / fs.PNG_DPI, (png.name, png_width_in)
    data = pdf.read_bytes()
    assert data[:5] == b"%PDF-"
    boxes = _MEDIABOX.findall(data)
    assert boxes, f"no MediaBox in {pdf.name}"
    for x0, _, x1, _ in boxes:
        pdf_width_in = (float(x1) - float(x0)) / 72
        assert lower < pdf_width_in <= upper + 1e-6, (pdf.name, pdf_width_in)


@pytest.fixture(scope="module")
def raw() -> dict[str, pd.DataFrame]:
    return ab.load_entity_series()


@pytest.fixture(scope="module")
def result(raw) -> dict:
    return ab.run_analysis(raw)


@pytest.fixture(scope="module")
def stats(result) -> dict:
    return ab.summary_statistics(result)


# ---------------------------------------------------------------------------
# Entities and the identity
# ---------------------------------------------------------------------------


def test_rest_of_world_closes_the_global_series(raw) -> None:
    total = sum(raw[e][["C", "D", "N"]] for e in ab.ENTITIES)
    pd.testing.assert_frame_equal(total, raw[ab.GLOBAL][["C", "D", "N"]], check_exact=False, rtol=1e-12)
    # The rest of the world is a real population, not a residual of opposite sign.
    assert (raw[ab.ROW]["N"] > 0).all()
    assert (raw[ab.ROW]["C"] >= 0).all()


def test_active_infections_and_increments_add_up(result) -> None:
    assert result["additivity_error"] < ab.ADDITIVITY_RTOL
    rec = result["rec"]
    for col in ("I", "dC", "S"):
        total = sum(rec[e][col] for e in ab.ENTITIES)
        np.testing.assert_allclose(total, rec[ab.GLOBAL][col], rtol=1e-8, atol=1e-6)


def test_global_rate_is_the_prevalence_weighted_mean(result) -> None:
    daily = result["daily"]
    shares = daily[[f"share_{e}" for e in ab.ENTITIES]]
    present = shares > 0
    # Weights of the entities with active infections sum to one.
    np.testing.assert_allclose(shares.sum(axis=1), 1.0, rtol=1e-9)
    assert (shares >= 0).all().all()
    regular = result["identity_regular"].abs()
    assert regular.median() < 1e-3
    assert regular.max() < ab.IDENTITY_EXCLUDE
    # Break days are rare and each one has an entity without a defined or unclipped rate.
    breaks = result["identity_breaks"]
    assert len(breaks) <= 5
    rates = daily[[f"alpha_{e}" for e in ab.ENTITIES]].to_numpy()
    for day in breaks.index:
        row = daily.index.get_loc(day)
        clipped = np.nanmax(np.where(present.iloc[row].to_numpy(), rates[row], np.nan)) > 1 - 1e-6
        entering = (~present.iloc[row]).any()
        assert clipped or entering, day


def test_identity_factor_matches_the_derivation(result) -> None:
    """alpha_g = sum_e w_e alpha_e (1 + eps_e) with the factor of Eq. (agg_identity)."""
    rec = result["rec"]
    g = rec[ab.GLOBAL]
    start = result["start"]
    # The last row has no forward increment, so Stage 1 fills its rates; it is left out.
    window = g.loc[start:].index[:-1]
    lhs = g.loc[window, "alpha"]
    rhs = pd.Series(0.0, index=window)
    usable = pd.Series(True, index=window)
    for e in ab.ENTITIES:
        fr = rec[e].loc[window]
        present = fr["I"] > 0
        w = (fr["I"] / g.loc[window, "I"]).where(present, 0.0)
        factor = (1 + g.loc[window, "I"] / g.loc[window, "S"]) / (1 + fr["I"] / fr["S"])
        unclipped = fr["alpha"] < 1 - 1e-6
        usable &= unclipped | ~present
        usable &= ~((~present) & (fr["dC"] > 0))
        rhs += (w * fr["alpha"].where(present, 0.0) * factor).fillna(0.0)
    usable &= lhs < 1 - 1e-6
    np.testing.assert_allclose(rhs[usable], lhs[usable], rtol=1e-6)


# ---------------------------------------------------------------------------
# Decomposition on synthetic data
# ---------------------------------------------------------------------------


def _synthetic(n: int = 200, seed: int = 3) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    index = pd.date_range("2021-01-01", periods=n, freq="D")
    cols = ["A", "B", "C"]
    raw_w = pd.DataFrame(rng.uniform(0.1, 1.0, size=(n, 3)), index=index, columns=cols)
    raw_w.loc[index[60:120], "C"] = 0.0  # C stops reporting, then resumes
    shares = raw_w.div(raw_w.sum(axis=1), axis=0)
    rates = pd.DataFrame(rng.uniform(0.02, 0.2, size=(n, 3)), index=index, columns=cols).where(shares > 0)
    return shares, rates.ffill()


@pytest.mark.parametrize("lag", ab.LAGS)
def test_decomposition_is_exact(lag) -> None:
    shares, carried = _synthetic()
    within, composition = ab.decompose(shares, carried, lag)
    mean = (shares * carried).sum(axis=1)
    total = (within + composition).sum(axis=1, min_count=1)
    expected = mean - mean.shift(lag)
    np.testing.assert_allclose(total.iloc[lag:], expected.iloc[lag:], rtol=0, atol=1e-14)
    assert total.iloc[:lag].isna().all()


def test_entity_that_stops_reporting_moves_the_mean_through_composition_only() -> None:
    index = pd.date_range("2022-01-01", periods=120, freq="D")
    shares = pd.DataFrame({"A": 0.5, "B": 0.5}, index=index)
    shares.loc[index[40:80], ["A", "B"]] = [1.0, 0.0]  # B stops, then returns
    rates = pd.DataFrame({"A": 0.05, "B": 0.20}, index=index).where(shares > 0)
    carried = rates.ffill()
    within, composition = ab.decompose(shares, carried, 28)
    assert within.abs().to_numpy()[28:].max() == 0.0
    change = (shares * carried).sum(axis=1).diff(28)
    np.testing.assert_allclose(composition.sum(axis=1).iloc[28:], change.iloc[28:], atol=1e-15)
    assert composition.sum(axis=1).abs().max() > 0.05
    w_abs, c_abs, share = ab.composition_share(within, composition, index[28], index[-1])
    assert w_abs == 0.0 and share == 1.0 and c_abs > 0


def test_weights_and_rates_carry_absent_entities_forward() -> None:
    index = pd.date_range("2022-01-01", periods=6, freq="D")
    active = {e: pd.Series(1.0, index=index) for e in ab.ENTITIES}
    active["BRA"] = pd.Series([2.0, 2.0, 0.0, 0.0, 3.0, 3.0], index=index)
    rec = {}
    for e in ab.ENTITIES:
        rec[e] = pd.DataFrame({"I": active[e], "alpha": np.linspace(0.01, 0.06, 6)})
    rec[ab.GLOBAL] = pd.DataFrame({"I": sum(active.values())})
    shares, rates, carried = ab.weights_and_rates(rec)
    np.testing.assert_allclose(shares.sum(axis=1), 1.0)
    assert (shares.loc[index[2:4], "BRA"] == 0).all()
    assert rates.loc[index[2:4], "BRA"].isna().all()
    np.testing.assert_allclose(carried.loc[index[2:4], "BRA"], rates.loc[index[1], "BRA"])
    np.testing.assert_allclose(carried.loc[index[4], "BRA"], 0.05)


def test_reporting_events_find_gaps_and_resumptions() -> None:
    index = pd.date_range("2022-01-01", periods=200, freq="D")
    raw = {}
    for code in ab.COUNTRIES:
        inc = pd.Series(5.0, index=index)
        inc.iloc[:10] = 0.0  # first report on day 10
        raw[code] = pd.DataFrame({"C": inc.cumsum()})
    inc = raw["BRA"]["C"].diff().fillna(0.0)
    inc.iloc[50:90] = 0.0  # 40-day gap, resumes on day 90
    inc.iloc[120:125] = 0.0  # a short gap is not a reporting gap
    raw["BRA"] = pd.DataFrame({"C": inc.cumsum()})
    inc = raw["USA"]["C"].diff().fillna(0.0)
    inc.iloc[150:] = 0.0  # stops and does not resume
    raw["USA"] = pd.DataFrame({"C": inc.cumsum()})
    events = ab.reporting_events(raw)
    first = events[events["event"] == "first_report"].set_index("entity")["date"]
    assert (first == index[10].date().isoformat()).all()
    gaps = events[events["event"] == "gap"].set_index("entity")
    assert set(gaps.index) == {"BRA", "USA"}
    assert gaps.loc["BRA", "days"] == 40 and gaps.loc["BRA", "resume"] == index[90].date().isoformat()
    assert gaps.loc["USA", "days"] == 50 and gaps.loc["USA", "resume"] == ""


# ---------------------------------------------------------------------------
# Committed outputs and manuscript claims
# ---------------------------------------------------------------------------


def test_committed_outputs_match_a_fresh_run(result, stats) -> None:
    daily = pd.read_csv(ab.DAILY_CSV_PATH, index_col="date", parse_dates=["date"])
    fresh = result["daily"]
    pd.testing.assert_index_equal(daily.index, fresh.index, check_names=False)
    pd.testing.assert_frame_equal(daily, fresh, check_exact=False, rtol=1e-9, atol=1e-12, check_freq=False)
    decomp = pd.read_csv(ab.DECOMP_CSV_PATH)
    pd.testing.assert_frame_equal(decomp, result["decomposition"], check_exact=False, rtol=1e-9)
    events = pd.read_csv(ab.REPORTING_CSV_PATH, keep_default_na=False)
    events["days"] = events["days"].astype(int)
    expected = result["events"].copy()
    expected["days"] = expected["days"].astype(int)
    pd.testing.assert_frame_equal(events, expected, check_dtype=False)
    assert ab.LATEX_PATH.read_text(encoding="utf-8") == ab.render_latex(stats)
    # Figure 6 is included unscaled, like Figures 1 to 4.
    assert_drawn_at_text_width(ab.FIG_PATH.with_suffix(".png"), ab.FIG_PATH.with_suffix(".pdf"))


def test_manuscript_claims_hold(stats) -> None:
    # The countries differ, and the six countries nearly vanish between the May 2023 stop and Brazil's return.
    assert stats["ratio_median"] > 1.2
    assert stats["six_share_gap"] < 0.1 < stats["six_share_before"]
    assert stats["stop_first"] <= stats["stop_last"] < stats["mex_resume"] < stats["bra_resume"] < stats["train_end"]
    assert pd.Timestamp("2023-05-01") <= stats["stop_first"] and stats["stop_last"] <= pd.Timestamp("2023-05-31")
    # The Table 1 origin comes a few weeks after Brazil returned, with Brazil the largest entity.
    assert 0 < stats["origin_days_after_bra_resume"] < 60
    assert stats["bra_share_origin"] > 0.5
    # Most change is within entities; composition is a material, nonzero share at every lag.
    for key in ("comp_share_train", "comp_share_after", "comp_share_all", "comp_share_all_min"):
        assert 0.05 < stats[key] < 0.5
    # The largest peak after 2020 is driven by the rest of the world.
    assert stats["peak_row_change"] > stats["peak_total_change"] > 0
    assert stats["peak_six_change"] < 0


def test_manuscript_is_wired_to_the_aggregation_macros() -> None:
    article = (PAPER_DIR / "article.tex").read_text(encoding="utf-8")
    bib = (PAPER_DIR / "references.bib").read_text(encoding="utf-8")
    macros = ab.LATEX_PATH.read_text(encoding="utf-8")

    assert r"\input{generated/aggregation_metrics.tex}" in article
    for needle in (
        r"\label{sec:aggregation}",
        r"\label{fig:aggregation}",
        r"\label{eq:agg_identity}",
        r"\label{eq:agg_decomposition}",
        "companion_figures/aggregation/aggregation_bias.pdf",
        "aggregation\\_}\\allowbreak\\texttt{bias.py}",
    ):
        assert needle in article, needle
    assert "\\includegraphics{companion_figures/aggregation/aggregation_bias.pdf}" in article
    # Parenthetical (\citep) or, in APA author-year style, narrative (\citet) citation,
    # with or without optional arguments.
    assert re.search(r"\\cite[pt](?:\[[^\]]*\])*\{Rancati2025\}", article)
    # The DOI must belong to the Rancati2025 entry, whatever the field spacing.
    entry = re.search(r"@article\{Rancati2025,.*?(?=\n@|\Z)", bib, flags=re.DOTALL)
    assert entry is not None
    assert re.search(r"\bdoi\s*=\s*\{10\.1038/s41598-025-10132-9\}", entry.group(0))

    names = re.findall(r"\\newcommand\{\\([A-Za-z]+)\}", macros)
    assert len(names) == len(set(names))
    assert all(name.startswith("Agg") for name in names)
    used = set(re.findall(r"\\(Agg[A-Z][A-Za-z]*)", article))
    assert used <= set(names), f"undefined macros {sorted(used - set(names))}"
    for other in sorted(GENERATED_DIR.glob("*.tex")):
        if other == ab.LATEX_PATH:
            continue
        other_names = set(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}", other.read_text(encoding="utf-8")))
        assert not (set(names) & other_names), other.name
    # Figure 3 is described with its current colours and marks the reporting changes.
    assert "red dashed horizontal line" not in article
    assert r"\pm 1\) SD from smoothing" not in article


# ---------------------------------------------------------------------------
# Main figures
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("stem", MAIN_FIGURES)
def test_main_figures_have_vector_and_600_dpi_exports(stem) -> None:
    png = PAPER_DIR / "figures" / f"{stem}.png"
    pdf = PAPER_DIR / "figures" / f"{stem}.pdf"
    assert_drawn_at_text_width(png, pdf)
    article = (PAPER_DIR / "article.tex").read_text(encoding="utf-8")
    assert f"\\includegraphics{{figures/{stem}.pdf}}" in article


def test_manuscript_cites_figures_in_ascending_order() -> None:
    """First mentions of main figures in article.tex appear in ascending numerical order."""
    article = (PAPER_DIR / "article.tex").read_text(encoding="utf-8")
    labels = re.findall(r"\\label\{(fig:[^}]+)\}", article)
    assert labels == [
        "fig:sird_compartments",
        "fig:rates_timeseries",
        "fig:parameter_drift",
        "fig:forecasting_analysis",
        "fig:panel",
        "fig:aggregation",
        "fig:stabilized_evaluation",
    ]
    first_pos: dict[str, int] = {}
    for m in re.finditer(r"\\ref\{(fig:[^}]+)\}", article):
        first_pos.setdefault(m.group(1), m.start())
    # Expand range references like Figures~\ref{fig:a}--\ref{fig:c} using minimum position.
    range_pat = re.compile(r"\\ref\{(fig:[^}]+)\}--\\ref\{(fig:[^}]+)\}")
    for m in range_pat.finditer(article):
        start_idx, end_idx = labels.index(m.group(1)), labels.index(m.group(2))
        for lbl in labels[start_idx : end_idx + 1]:
            if lbl not in first_pos or m.start() < first_pos[lbl]:
                first_pos[lbl] = m.start()
    assert set(first_pos) == set(labels)
    ordered = [lbl for lbl, _ in sorted(first_pos.items(), key=lambda item: item[1])]
    assert ordered == labels, f"Out-of-order figure citations: {ordered}"

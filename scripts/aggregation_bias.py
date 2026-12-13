#!/usr/bin/env python
"""Country mix behind the global transmission rate (#14, reviewer comment R3.6).

Reviewer 3 notes that shifts in the globally aggregated transmission rate
alpha(t) of Figure 3 may reflect the changing mix of countries that are at
different epidemic stages, and asks for a comparison with Rancati et al.
(2025). This script measures that effect on the series of Figures 1 to 3.

Entities. The six countries of the multi-country panel (Brazil, the United
Kingdom, India, Japan, Mexico, the United States) and the rest of the world,
defined as the global aggregate (``OWID_WRL``) minus the six countries, for
cumulative cases, cumulative deaths, and population. All series come from the
pinned OWID extract and run through the same Stage 1 reconstruction as Figures
1 to 3 (``DataContainer``, smoothing window ``w = 7``, recovery lag
``L = 14`` days), over the same dates (through 17 May 2026).

Identity. Smoothing and the lagged difference are linear, so the reconstructed
active infections and the next-day case increments add up across entities:
``I_g = sum_e I_e`` and ``dC_g = sum_e dC_e`` (checked to 1e-8 relative). With
``alpha_e = A_e dC_e / (I_e S_e)`` and ``A_e = S_e + I_e``,

    alpha_g(t) = sum_e w_e(t) alpha_e(t) + eps(t),   w_e(t) = I_e(t) / I_g(t),

so the global rate is the mean of the entity rates weighted by each entity's
share of the reconstructed active infections. ``eps`` comes from the factor
``1 + I/S`` (of order 1e-3). The identity fails only on a day on which an
entity reports new cases with no active infections (its rate is undefined,
as on its first report after a gap) or on which Stage 1 clips an entity's
rate at the upper bound of one; such days are counted, not hidden.

Decomposition. For a lag of ``h`` days, the change of the weighted mean splits
exactly into a within-entity and a composition part (symmetric shift-share):

    Delta_h [sum_e w_e alpha_e](t) = sum_e wbar_e Delta_h alpha_e
                                   + sum_e alphabar_e Delta_h w_e,

where the bars are the averages of the values at ``t - h`` and ``t``. While an
entity has no active infections its weight is zero and its rate is carried
forward from its last defined value, so an entity that stops or resumes
reporting changes the global rate through the composition part only. The
composition share of a period is
``sum |composition| / (sum |composition| + sum |within|)``.

The rest of the world sums about two hundred countries, so shifts of the mix
inside it count as within-entity change here: the composition share is a lower
bound for the effect of the country mix at the resolution of seven entities.

Outputs (``paper/companion_figures/aggregation/``):
- aggregation_daily.csv: per day the global rate, the weighted mean of the
  entity rates, the identity residual, and per entity its share of active
  infections, its rate, and its within and composition terms at ``h = 28``
- aggregation_decomposition.csv: composition shares for ``h`` in
  {7, 14, 28, 56} days over the training window of Figure 3, the period after
  it, and the whole analysis window
- aggregation_reporting.csv: first report and every gap of at least 28 days
  without reported cases, per country
- aggregation_bias.png (600 DPI) and aggregation_bias.pdf
- paper/generated/aggregation_metrics.tex
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from figure_style import ENTITY_COLORS, OI, TEXT_WIDTH_IN, apply_style, save_figure  # noqa: E402
from frozen_owid_loader import SUBMITTED_END_DATE, load_frozen_owid  # noqa: E402

try:
    from dynasir import DataContainer
except ImportError as exc:  # pragma: no cover
    print("ERROR: dynasir package not installed.")
    raise SystemExit(1) from exc

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "paper" / "companion_figures" / "aggregation"
DAILY_CSV_PATH = OUT_DIR / "aggregation_daily.csv"
DECOMP_CSV_PATH = OUT_DIR / "aggregation_decomposition.csv"
REPORTING_CSV_PATH = OUT_DIR / "aggregation_reporting.csv"
FIG_PATH = OUT_DIR / "aggregation_bias.png"
LATEX_PATH = REPO_ROOT / "paper" / "generated" / "aggregation_metrics.tex"

COUNTRIES = ["BRA", "GBR", "IND", "JPN", "MEX", "USA"]
ROW = "ROW"
GLOBAL = "OWID_WRL"
ENTITIES = COUNTRIES + [ROW]
COUNTRY_NAMES = {
    "BRA": "Brazil",
    "GBR": "United Kingdom",
    "IND": "India",
    "JPN": "Japan",
    "MEX": "Mexico",
    "USA": "United States",
    ROW: "rest of the world",
}

WINDOW = 7  # smoothing window of Figures 1 to 3
RECOVERY_LAG = 14  # dynasir default recovery lag (days)
SPLIT_RATIO = 0.8  # chronological split of Figures 1 to 4 (regenerate_main_figures.py)
SMOOTH_DAYS = 14  # trailing mean of Figure 3
PRIMARY_LAG = 28  # days between the two dates of a decomposed change
LAGS = (7, 14, 28, 56)
GAP_DAYS = 28  # a reporting gap is at least this many days without new cases
ADDITIVITY_RTOL = 1e-8
IDENTITY_EXCLUDE = 1e-2  # identity residuals above 1% are counted as break days

_MONTHS = (
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def load_entity_series(end_date: str = SUBMITTED_END_DATE, verify: bool = True) -> dict[str, pd.DataFrame]:
    """Raw cumulative C, D, N for the six countries, the global series, and the rest of the world."""
    raw = {
        code: load_frozen_owid(code, cadence="raw_daily_full", end_date=end_date, verify=verify and code == GLOBAL)
        for code in COUNTRIES + [GLOBAL]
    }
    index = raw[GLOBAL].index
    for code in COUNTRIES:
        aligned = raw[code].reindex(index)
        if aligned[["C", "D", "N"]].isna().any().any():
            raise RuntimeError(f"{code} has missing values on dates of the global series")
        raw[code] = aligned
    rest = raw[GLOBAL][["C", "D", "N"]].copy()
    for code in COUNTRIES:
        rest -= raw[code][["C", "D", "N"]].to_numpy()
    raw[ROW] = rest
    return raw


def reconstruct(raw: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Stage 1 reconstruction of every entity, on the common index of Figures 1 to 3."""
    logging.disable(logging.CRITICAL)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = {code: DataContainer(frame, window=WINDOW).data for code, frame in raw.items()}
    finally:
        logging.disable(logging.NOTSET)
    index = out[GLOBAL][["C", "D", "I", "R", "N"]].dropna().index
    for code, frame in out.items():
        if not index.isin(frame.index).all():
            raise RuntimeError(f"{code} does not cover the dates of the global series")
        out[code] = frame.loc[index]
    return out


def additivity_error(rec: dict[str, pd.DataFrame]) -> float:
    """Largest relative gap between a global quantity and the sum over entities (I and dC)."""
    worst = 0.0
    for col in ("I", "dC"):
        total = sum(rec[e][col] for e in ENTITIES)
        ref = rec[GLOBAL][col]
        gap = ((total - ref).abs() / ref.abs().clip(lower=1.0)).max()
        worst = max(worst, float(gap))
    return worst


def train_end_date(rec: dict[str, pd.DataFrame]) -> pd.Timestamp:
    """Last training date of the chronological split of Figures 1 to 4."""
    index = rec[GLOBAL].index
    return index[int(len(index) * SPLIT_RATIO) - 1]


def reporting_events(raw: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """First reported case and every run of at least GAP_DAYS days without new cases, per country."""
    rows = []
    for code in COUNTRIES:
        inc = raw[code]["C"].diff()
        inc.iloc[0] = raw[code]["C"].iloc[0]
        reported = inc > 0
        first = reported.idxmax()
        rows.append({"entity": code, "event": "first_report", "date": first.date().isoformat(), "days": 0})
        zero = (~reported) & (inc.index > first)
        run_start = None
        for day, is_zero in zero.items():
            if is_zero and run_start is None:
                run_start = day
            elif not is_zero and run_start is not None:
                days = (day - run_start).days
                if days >= GAP_DAYS:
                    rows.append({"entity": code, "event": "gap", "date": run_start.date().isoformat(), "days": days,
                                 "resume": day.date().isoformat()})
                run_start = None
        if run_start is not None:
            days = (inc.index[-1] - run_start).days + 1
            if days >= GAP_DAYS:
                rows.append({"entity": code, "event": "gap", "date": run_start.date().isoformat(), "days": days,
                             "resume": ""})
    df = pd.DataFrame(rows, columns=["entity", "event", "date", "days", "resume"])
    df["resume"] = df["resume"].fillna("")
    return df


# ---------------------------------------------------------------------------
# Decomposition
# ---------------------------------------------------------------------------


def weights_and_rates(rec: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Shares of active infections, entity rates (NaN while absent), and the carried-forward rates."""
    active = pd.DataFrame({e: rec[e]["I"] for e in ENTITIES})
    present = active > 0
    shares = active.where(present, 0.0).div(rec[GLOBAL]["I"], axis=0)
    rates = pd.DataFrame({e: rec[e]["alpha"] for e in ENTITIES}).where(present)
    carried = rates.ffill().fillna(0.0)
    return shares, rates, carried


def decompose(shares: pd.DataFrame, carried: pd.DataFrame, lag: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Within and composition terms per entity of the lag-day change of the weighted mean rate."""
    w_bar = (shares + shares.shift(lag)) / 2.0
    a_bar = (carried + carried.shift(lag)) / 2.0
    within = w_bar * (carried - carried.shift(lag))
    composition = a_bar * (shares - shares.shift(lag))
    return within, composition


def composition_share(within: pd.DataFrame, composition: pd.DataFrame, start, end) -> tuple[float, float, float]:
    """Sum of absolute within and composition changes over [start, end] and the composition share."""
    w = within.sum(axis=1, min_count=1).loc[start:end].dropna().abs().sum()
    c = composition.sum(axis=1, min_count=1).loc[start:end].dropna().abs().sum()
    return float(w), float(c), float(c / (w + c))


def onset_mask(rates: pd.DataFrame, lag: int = RECOVERY_LAG) -> pd.DataFrame:
    """Hide each entity's rate for ``lag`` days after it (re)starts and on days without new cases.

    Right after an entity starts or resumes reporting its active infections
    hold fewer than ``lag`` days of cases, so its rate is inflated; while it
    reports nothing its rate is zero. Both are reporting artefacts, shown as
    gaps in the figure; the decomposition itself uses every day.
    """
    out = rates.copy()
    for e in out.columns:
        present = out[e].notna()
        started = present & ~present.shift(1, fill_value=False)
        block = started.astype(int)
        hide = block.rolling(lag, min_periods=1).max().astype(bool)
        out.loc[hide, e] = np.nan
        out.loc[out[e] <= 1e-6, e] = np.nan
    return out


def analysis_start(shares: pd.DataFrame) -> pd.Timestamp:
    """First date on which every entity has had active infections for a full recovery lag."""
    present = (shares > 0).all(axis=1)
    run = present.astype(int).groupby((~present).cumsum()).cumsum()
    return run[run >= RECOVERY_LAG].index[0]


def run_analysis(raw: dict[str, pd.DataFrame] | None = None) -> dict:
    """Compute every table and statistic of this script."""
    raw = load_entity_series() if raw is None else raw
    rec = reconstruct(raw)
    add_err = additivity_error(rec)
    if add_err > ADDITIVITY_RTOL:
        raise RuntimeError(f"Active infections or increments do not add up across entities: {add_err:.3e}")

    shares, rates, carried = weights_and_rates(rec)
    alpha_g = rec[GLOBAL]["alpha"]
    mixed = (shares * rates.fillna(0.0)).sum(axis=1)
    residual = (alpha_g - mixed) / alpha_g
    start = analysis_start(shares)
    end = alpha_g.index[-1]
    train_end = train_end_date(rec)

    in_window = residual.loc[start:]
    breaks = in_window[in_window.abs() > IDENTITY_EXCLUDE]
    regular = in_window.drop(breaks.index)

    within, composition = {}, {}
    for lag in LAGS:
        within[lag], composition[lag] = decompose(shares, carried, lag)
    after_train = train_end + pd.Timedelta(days=1)
    windows = {
        "training": (start + pd.Timedelta(days=max(LAGS)), train_end),
        "after_training": (after_train, end),
        "all": (start + pd.Timedelta(days=max(LAGS)), end),
    }
    decomp_rows = []
    for lag in LAGS:
        for name, (lo, hi) in windows.items():
            w_abs, c_abs, share = composition_share(within[lag], composition[lag], lo, hi)
            decomp_rows.append({
                "lag_days": lag, "window": name, "start": lo.date().isoformat(), "end": hi.date().isoformat(),
                "sum_abs_within": w_abs, "sum_abs_composition": c_abs, "composition_share": share,
            })
    decomp_df = pd.DataFrame(decomp_rows)

    events = reporting_events(raw)

    daily = pd.DataFrame({"alpha_global": alpha_g, "alpha_weighted_mean": mixed, "identity_rel_residual": residual})
    w28, c28 = within[PRIMARY_LAG], composition[PRIMARY_LAG]
    for e in ENTITIES:
        daily[f"share_{e}"] = shares[e]
        daily[f"alpha_{e}"] = rates[e]
        daily[f"within{PRIMARY_LAG}_{e}"] = w28[e]
        daily[f"composition{PRIMARY_LAG}_{e}"] = c28[e]
    daily = daily.loc[start:]
    daily.index.name = "date"

    return {
        "rec": rec, "daily": daily, "decomposition": decomp_df, "events": events,
        "start": start, "end": end, "train_end": train_end,
        "additivity_error": add_err, "identity_breaks": breaks, "identity_regular": regular,
    }


# ---------------------------------------------------------------------------
# Summary statistics and LaTeX macros
# ---------------------------------------------------------------------------


def _fmt_date(ts) -> str:
    ts = pd.Timestamp(ts)
    return f"{ts.day} {_MONTHS[ts.month - 1]} {ts.year}"


def _gap(events: pd.DataFrame, code: str, resumed: bool | None = None) -> pd.Series:
    gaps = events[(events["entity"] == code) & (events["event"] == "gap")]
    if resumed is True:
        gaps = gaps[gaps["resume"] != ""]
    elif resumed is False:
        gaps = gaps[gaps["resume"] == ""]
    if len(gaps) != 1:
        raise RuntimeError(f"Expected one {'resumed ' if resumed else ''}reporting gap for {code}, found {len(gaps)}")
    return gaps.iloc[0]


def summary_statistics(res: dict) -> dict[str, float | str | pd.Timestamp]:
    """Numbers quoted in the manuscript, derived from the analysis tables."""
    daily, events, decomp = res["daily"], res["events"], res["decomposition"]
    start, end, train_end = res["start"], res["end"], res["train_end"]
    six = daily[[f"share_{c}" for c in COUNTRIES]].sum(axis=1)

    # The common stop of May 2023 and Brazil's return.
    usa = _gap(events, "USA", resumed=False)
    jpn = _gap(events, "JPN", resumed=False)
    bra = _gap(events, "BRA", resumed=True)
    mex = _gap(events, "MEX", resumed=True)
    stop_dates = [pd.Timestamp(g["date"]) for g in (usa, jpn, bra, mex)]
    stop_first, stop_last = min(stop_dates), max(stop_dates)
    bra_resume = pd.Timestamp(bra["resume"])

    origin = train_end
    test = daily.loc[train_end + pd.Timedelta(days=1):]

    smooth = daily[[f"alpha_{c}" for c in COUNTRIES]].copy()
    smooth.columns = COUNTRIES
    smooth = onset_mask(smooth).rolling(SMOOTH_DAYS, min_periods=SMOOTH_DAYS).mean()
    all_six = smooth.loc[: stop_first - pd.Timedelta(days=1)].dropna()
    ratio = all_six.max(axis=1) / all_six.min(axis=1)

    alpha_smooth = daily["alpha_global"].rolling(SMOOTH_DAYS).mean()
    peak_date = alpha_smooth.loc["2021-01-01":train_end].idxmax()
    contrib = {}
    for e in ENTITIES:
        term = daily[f"within{PRIMARY_LAG}_{e}"] + daily[f"composition{PRIMARY_LAG}_{e}"]
        contrib[e] = float(term.rolling(SMOOTH_DAYS).mean().loc[peak_date])
    total_contrib = sum(contrib.values())

    def share(window: str, lag: int = PRIMARY_LAG) -> float:
        row = decomp[(decomp["lag_days"] == lag) & (decomp["window"] == window)]
        return float(row["composition_share"].iloc[0])

    all_shares = decomp.loc[decomp["window"] == "all", "composition_share"]
    return {
        "start": start, "end": end, "train_end": train_end,
        "additivity_error": res["additivity_error"],
        "identity_median": float(res["identity_regular"].abs().median()),
        "identity_max": float(res["identity_regular"].abs().max()),
        "identity_break_days": len(res["identity_breaks"]),
        "comp_share_train": share("training"),
        "comp_share_after": share("after_training"),
        "comp_share_all": share("all"),
        "comp_share_all_min": float(all_shares.min()),
        "comp_share_all_max": float(all_shares.max()),
        "six_share_before": float(six.loc[: stop_first - pd.Timedelta(days=1)].mean()),
        "six_share_gap": float(six.loc[stop_last: bra_resume - pd.Timedelta(days=1)].mean()),
        "six_share_after": float(six.loc[bra_resume:].mean()),
        "six_share_train": float(six.loc[:train_end].mean()),
        "stop_first": stop_first, "stop_last": stop_last,
        "usa_last_report": stop_dates[0] - pd.Timedelta(days=1),
        "jpn_last_report": stop_dates[1] - pd.Timedelta(days=1),
        "bra_resume": bra_resume, "bra_gap_days": int(bra["days"]),
        "mex_resume": pd.Timestamp(mex["resume"]),
        "bra_share_origin": float(daily.loc[origin, "share_BRA"]),
        "bra_share_after": float(test["share_BRA"].mean()),
        "origin_days_after_bra_resume": int((origin - bra_resume).days),
        "ratio_median": float(ratio.median()),
        "ratio_q25": float(ratio.quantile(0.25)),
        "ratio_q75": float(ratio.quantile(0.75)),
        "peak_date": peak_date,
        "peak_value": float(alpha_smooth.loc[peak_date]),
        "peak_total_change": total_contrib,
        "peak_row_change": contrib[ROW],
        "peak_six_change": total_contrib - contrib[ROW],
    }


def _pct(x: float, dec: int = 1) -> str:
    return f"{100.0 * x:.{dec}f}"


def _sci(x: float) -> str:
    mant, exp = f"{x:.0e}".split("e")
    return f"${mant}\\times 10^{{{int(exp)}}}$"


def render_latex(stats: dict) -> str:
    """Macros for the article; every number in the R3.6 text comes from here."""
    macros = {
        "AggEntityCount": str(len(ENTITIES)),
        "AggWindow": str(WINDOW),
        "AggRecoveryLag": str(RECOVERY_LAG),
        "AggLag": str(PRIMARY_LAG),
        "AggSmoothDays": str(SMOOTH_DAYS),
        "AggStart": _fmt_date(stats["start"]),
        "AggEnd": _fmt_date(stats["end"]),
        "AggTrainEnd": _fmt_date(stats["train_end"]),
        "AggAdditivityErr": _sci(max(stats["additivity_error"], 1e-16)),
        "AggIdentityMedianErr": _pct(stats["identity_median"], 2),
        "AggIdentityMaxErr": _pct(stats["identity_max"], 1),
        "AggIdentityBreakDays": str(stats["identity_break_days"]),
        "AggCompShareTrain": _pct(stats["comp_share_train"]),
        "AggCompShareAfter": _pct(stats["comp_share_after"]),
        "AggCompShareAll": _pct(stats["comp_share_all"]),
        "AggCompShareAllMin": _pct(stats["comp_share_all_min"]),
        "AggCompShareAllMax": _pct(stats["comp_share_all_max"]),
        "AggSixShareBefore": _pct(stats["six_share_before"], 0),
        "AggSixShareGap": _pct(stats["six_share_gap"], 0),
        "AggSixShareAfter": _pct(stats["six_share_after"], 0),
        "AggSixShareTrain": _pct(stats["six_share_train"], 0),
        "AggStopFirst": _fmt_date(stats["stop_first"]),
        "AggStopLast": _fmt_date(stats["stop_last"]),
        "AggUsaLastReport": _fmt_date(stats["usa_last_report"]),
        "AggJpnLastReport": _fmt_date(stats["jpn_last_report"]),
        "AggBraResume": _fmt_date(stats["bra_resume"]),
        "AggBraGapDays": str(stats["bra_gap_days"]),
        "AggMexResume": _fmt_date(stats["mex_resume"]),
        "AggBraShareOrigin": _pct(stats["bra_share_origin"], 0),
        "AggBraShareAfter": _pct(stats["bra_share_after"], 0),
        "AggOriginDaysAfterBraResume": str(stats["origin_days_after_bra_resume"]),
        "AggRatioMedian": f"{stats['ratio_median']:.1f}",
        "AggRatioLow": f"{stats['ratio_q25']:.1f}",
        "AggRatioHigh": f"{stats['ratio_q75']:.1f}",
        "AggPeakDate": _fmt_date(stats["peak_date"]),
        "AggPeakValue": f"{stats['peak_value']:.3f}",
        "AggPeakTotalChange": f"{stats['peak_total_change']:.3f}",
        "AggPeakRowChange": f"{stats['peak_row_change']:.3f}",
        "AggPeakSixChange": f"${stats['peak_six_change']:.3f}$",
    }
    lines = ["% Auto-generated by src/scripts/aggregation_bias.py; do not edit manually."]
    lines += [f"\\newcommand{{\\{name}}}{{{body}}}" for name, body in macros.items()]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------


def make_figure(res: dict, stats: dict, out_path: Path = FIG_PATH) -> None:
    """Entity rates, shares of active infections, and the decomposed 28-day changes."""
    apply_style()
    daily = res["daily"]
    dates = daily.index
    fig, axes = plt.subplots(3, 1, figsize=(TEXT_WIDTH_IN, 6.4), sharex=True,
                             gridspec_kw={"height_ratios": [1.15, 1.0, 0.85]})

    rates = daily[[f"alpha_{e}" for e in ENTITIES]].copy()
    rates.columns = ENTITIES
    rates = onset_mask(rates).rolling(SMOOTH_DAYS, min_periods=SMOOTH_DAYS).mean()
    alpha_g = daily["alpha_global"].rolling(SMOOTH_DAYS).mean()

    ax = axes[0]
    for e in COUNTRIES:
        ax.plot(dates, rates[e], color=ENTITY_COLORS[e], lw=0.8, label=COUNTRY_NAMES[e])
    ax.plot(dates, rates[ROW], color=ENTITY_COLORS[ROW], lw=0.8, label="Rest of the world")
    ax.plot(dates, alpha_g, color=OI["black"], lw=1.5, label="Global aggregate")
    ax.set_ylim(0.0, 0.25)
    ax.set_ylabel(r"$\alpha(t)$, 14-day trailing mean")
    ax.set_title(r"(a) Transmission rate $\alpha(t)$ of each entity and of the global aggregate")
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.0),
               handlelength=1.6, columnspacing=1.2)

    ax = axes[1]
    shares = daily[[f"share_{e}" for e in ENTITIES]].clip(lower=0.0).to_numpy().T * 100.0
    ax.stackplot(dates, shares, colors=[ENTITY_COLORS[e] for e in ENTITIES], linewidth=0)
    ax.set_ylim(0, 100)
    ax.set_ylabel(r"Share of global $\hat{I}(t)$ (%)")
    ax.set_title(r"(b) Share of the active infections $\hat{I}(t)$ (stacked; grey: rest of the world)")
    ax.grid(False)

    ax = axes[2]
    within = daily[[f"within{PRIMARY_LAG}_{e}" for e in ENTITIES]].sum(axis=1, min_count=1)
    comp = daily[[f"composition{PRIMARY_LAG}_{e}" for e in ENTITIES]].sum(axis=1, min_count=1)
    roll = lambda s: s.rolling(SMOOTH_DAYS).mean()  # noqa: E731
    ax.axhline(0.0, color=OI["grey"], lw=0.5)
    ax.plot(dates, roll(within + comp), color=OI["black"], lw=1.2, label="Total change")
    ax.plot(dates, roll(within), color=OI["blue"], lw=0.9, ls="--", label="Within entities")
    ax.plot(dates, roll(comp), color=OI["vermillion"], lw=1.1, label="Composition (mix of entities)")
    ax.set_ylabel(f"{PRIMARY_LAG}-day change")
    ax.set_title(rf"(c) Decomposition of the {PRIMARY_LAG}-day change of the weighted mean rate")
    ax.legend(ncol=3, loc="upper right", frameon=True, facecolor="white", edgecolor="none", framealpha=0.9)

    events = [
        (res["train_end"], "Training end\n(Figure 3)", OI["purple"], "--", "left", 100),
        (stats["stop_first"], "May 2023: Brazil, Japan,\nMexico, United States stop", OI["grey"], ":", "left", 100),
        (stats["bra_resume"], "Brazil\nresumes", OI["green"], ":", "right", 80),
    ]
    for ax in axes:
        for when, _, color, ls, _, _ in events:
            ax.axvline(when, color=color, ls=ls, lw=0.9)
    for when, label, _, _, side, y in events:
        axes[1].annotate(label, xy=(when, y), xytext=(2 if side == "left" else -2, -2),
                         textcoords="offset points", ha=side, va="top", fontsize=6.5, color="black",
                         bbox={"boxstyle": "square,pad=0.15", "fc": "white", "ec": "none", "alpha": 0.85})
    axes[2].xaxis.set_major_locator(mdates.YearLocator())
    axes[2].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axes[2].set_xlim(dates[0], dates[-1])
    fig.align_ylabels(axes)
    fig.tight_layout(h_pad=0.6, rect=(0, 0, 1, 0.955))
    save_figure(fig, out_path)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def _atomic_write(path: Path, writer) -> None:
    tmp = path.with_name(path.name + ".tmp")
    writer(tmp)
    os.replace(tmp, path)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.parse_args(argv)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    LATEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    res = run_analysis()
    stats = summary_statistics(res)
    _atomic_write(DAILY_CSV_PATH, lambda t: res["daily"].to_csv(t, float_format="%.12g"))
    _atomic_write(DECOMP_CSV_PATH, lambda t: res["decomposition"].to_csv(t, index=False, float_format="%.12g"))
    _atomic_write(REPORTING_CSV_PATH, lambda t: res["events"].to_csv(t, index=False))
    _atomic_write(LATEX_PATH, lambda t: t.write_text(render_latex(stats), encoding="utf-8"))
    make_figure(res, stats)
    print(f"Analysis window {stats['start'].date()} to {stats['end'].date()} (training end {stats['train_end'].date()})")
    print(f"Additivity error {stats['additivity_error']:.2e}; identity median {stats['identity_median']:.2e}, "
          f"max {stats['identity_max']:.2e}, break days {stats['identity_break_days']}")
    print(res["decomposition"].to_string(index=False))
    print(LATEX_PATH.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()

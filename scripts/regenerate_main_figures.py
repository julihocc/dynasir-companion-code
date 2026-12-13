"""Regenerate main-manuscript figures for paper/figures/ from frozen inputs (#5, #6).

Produces the four data-driven main figures using the EXACT same canonical
configuration and date-matched predictions as benchmark_static_vs_dynamic.py:
- sird_compartments_visualization.png  (Fig 1: S, I, R, D over full history)
- time_dependent_rates_visualization.png (Fig 2: alpha/beta/gamma over history)
- parameter_drift_visualization.png (Fig 3: estimated alpha(t) vs training mean)
- forecasting_analysis_visualization.png (Fig 4: 12-step forecast vs actual with
  the VAR Monte Carlo percentile bands of probabilistic_rolling_benchmark.py)

Every figure is drawn at the printed text width with the shared style of
figure_style.py (#14, R2.6) and written twice: a vector PDF, which the
manuscript includes, and a 600 DPI PNG. Figure 3 marks the reporting changes
of the global aggregate found by aggregation_bias.py (R3.6).
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter

warnings.filterwarnings("ignore")

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from figure_style import OI, TEXT_WIDTH_IN, apply_style, save_figure  # noqa: E402
from frozen_owid_loader import SUBMITTED_END_DATE, load_frozen_owid  # noqa: E402

try:
    from dynasir import DataContainer
except ImportError as exc:  # pragma: no cover
    print("ERROR: dynasir package not installed.")
    raise SystemExit(1) from exc

SPLIT_RATIO = 0.8
REPO_ROOT = Path(__file__).resolve().parents[2]
FIGURES_DIR = REPO_ROOT / "paper" / "figures"
DATE_MATCHED_PATH = (
    REPO_ROOT / "paper" / "companion_figures" / "benchmark" / "benchmark_date_matched_predictions.csv"
)
MC_BANDS_PATH = (
    REPO_ROOT / "paper" / "companion_figures" / "probabilistic" / "single_origin_mc_bands.csv"
)
# Largest relative gap tolerated between the central path of the benchmark CSV
# and the zero-noise path stored with the Monte Carlo bands.
MC_CENTRAL_REL_TOL = 1e-8


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load frozen OWID_WRL series offline and build SIRD compartments/rates."""
    print("Loading frozen OWID_WRL COVID-19 snapshot...")
    raw_df = load_frozen_owid(
        iso_code="OWID_WRL",
        cadence="raw_daily_full",
        end_date=SUBMITTED_END_DATE,
        verify=True,
    )
    cd = DataContainer(raw_df, window=7).data
    core = cd[["C", "D", "I", "R", "N"]].dropna()
    full = cd.reindex(core.index)
    return core, full


ONSET_COLOR = "#E5E5E5"


@FuncFormatter
def _day_month(x: float, pos: int | None = None) -> str:
    """Tick label such as "8 Feb"; strftime's "%-d" is not available on Windows."""
    d = mdates.num2date(x)
    return f"{d.day} {d:%b}"


def _onset_end(full: pd.DataFrame) -> pd.Timestamp:
    """Last day of the onset weeks in which the recovery rate is still at its lower clip.

    In the first weeks of 2020 the delay-reconstructed recovered count is
    negative, so beta(t) is clipped (Section 2.1 and Supplementary Note on the
    reconstruction); these days are shaded in Figures 1 to 3.
    """
    clipped = full["beta"] <= 1e-9
    early = clipped.loc[: full.index[0] + pd.Timedelta(days=120)]
    return early[early].index.max() if early.any() else full.index[0]


def _reporting_events() -> tuple[pd.Timestamp, pd.Timestamp]:
    """Start of the May 2023 reporting stop and the date Brazil resumed (aggregation_bias.py)."""
    import aggregation_bias as agg

    events = agg.reporting_events(agg.load_entity_series(verify=False))
    gaps = events[events["event"] == "gap"]
    stops = gaps[gaps["entity"].isin(["BRA", "JPN", "MEX", "USA"]) & gaps["date"].str.startswith("2023-05")]
    bra = gaps[(gaps["entity"] == "BRA") & (gaps["resume"] != "")]
    return pd.Timestamp(stops["date"].min()), pd.Timestamp(bra["resume"].iloc[0])


def _date_axis(ax, years: bool = True) -> None:
    if years:
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.xaxis.set_minor_locator(mdates.MonthLocator(bymonth=(4, 7, 10)))


def _mark_split(ax, forecast_start: pd.Timestamp, onset_end: pd.Timestamp, start: pd.Timestamp) -> None:
    ax.axvspan(start, onset_end, color=ONSET_COLOR, lw=0, zorder=0)
    ax.axvline(forecast_start, color=OI["purple"], ls="--", lw=0.9, zorder=1)


def fig_compartments(full: pd.DataFrame, n_fit: int) -> None:
    """Fig 1: SIRD compartments (S, I, R, D) over the full observed history."""
    print("Figure 1: SIRD compartments...")
    apply_style()
    dates = full.index
    forecast_start = dates[n_fit]

    panels = [
        ("S", 1e9, r"(a) Susceptible $\hat{S}(t) = N(t) - C(t)$", "Billions", OI["blue"]),
        ("I", 1e6, r"(b) Active infections $\hat{I}(t)$, $L = 14$ d", "Millions", OI["vermillion"]),
        ("R", 1e6, r"(c) Recovered $\hat{R}(t)$, $L = 14$ d", "Millions", OI["green"]),
        ("D", 1e6, r"(d) Cumulative deaths $D(t)$", "Millions", OI["black"]),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(TEXT_WIDTH_IN, 4.3), sharex=True)
    for ax, (col, scale, title, unit, color) in zip(axes.flat, panels):
        ax.axvline(forecast_start, color=OI["purple"], ls="--", lw=0.9, zorder=1)
        ax.plot(dates, full[col].to_numpy() / scale, color=color, lw=1.2)
        ax.set_title(title)
        ax.set_ylabel(unit)
        _date_axis(ax)
        ax.set_xlim(dates[0], dates[-1])

    handles = [
        Line2D([], [], color=OI["purple"], ls="--", lw=0.9,
               label=f"Training end ({dates[n_fit - 1].day} {dates[n_fit - 1]:%b %Y})"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=1, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save_figure(fig, FIGURES_DIR / "sird_compartments_visualization.png")
    print("  saved sird_compartments_visualization.png/.pdf")


def fig_rates(full: pd.DataFrame, n_fit: int) -> None:
    """Fig 2: time-varying alpha, beta, gamma: daily estimates and the 14-day trailing mean of Figure 3."""
    print("Figure 2: time-dependent rates...")
    apply_style()
    dates = full.index
    forecast_start = dates[n_fit]
    onset_end = _onset_end(full)
    after_onset = full.loc[onset_end + pd.Timedelta(days=1):]

    panels = [
        ("alpha", r"(a) Infection rate $\alpha(t)$", OI["vermillion"]),
        ("beta", r"(b) Recovery rate $\beta(t)$", OI["blue"]),
        ("gamma", r"(c) Mortality rate $\gamma(t)$", OI["black"]),
    ]
    fig, axes = plt.subplots(3, 1, figsize=(TEXT_WIDTH_IN, 5.4), sharex=True)
    for ax, (rate, title, color) in zip(axes, panels):
        series = full[rate]
        trailing = series.rolling(window=14).mean()
        _mark_split(ax, forecast_start, onset_end, dates[0])
        ax.plot(dates, series.to_numpy(), color=color, lw=0.5, alpha=0.35)
        ax.plot(dates, trailing.to_numpy(), color=color, lw=1.1)
        # Axis limit from the days after the onset weeks; onset values above it are cut.
        settled = after_onset.index[after_onset.index > onset_end + pd.Timedelta(days=14)]
        upper = 1.12 * float(np.nanquantile(after_onset[rate], 0.995))
        upper = max(upper, 1.05 * float(trailing.loc[settled].max()))
        ax.set_ylim(0.0, upper)
        ax.set_title(title)
        ax.set_ylabel("Per day")
        _date_axis(ax)
    axes[-1].set_xlim(dates[0], dates[-1])

    handles = [
        Line2D([], [], color=OI["grey"], lw=0.5, alpha=0.6, label="Daily estimate"),
        Line2D([], [], color=OI["grey"], lw=1.1, label="14-day trailing mean"),
        Patch(facecolor=ONSET_COLOR, label=r"Onset weeks ($\beta(t)$ clipped; values cut)"),
        Line2D([], [], color=OI["purple"], ls="--", lw=0.9,
               label=f"Training end ({dates[n_fit - 1].day} {dates[n_fit - 1]:%b %Y})"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.0), columnspacing=1.6)
    fig.tight_layout(rect=(0, 0.065, 1, 1), h_pad=0.4)
    save_figure(fig, FIGURES_DIR / "time_dependent_rates_visualization.png")
    print("  saved time_dependent_rates_visualization.png/.pdf")


def fig_parameter_drift(full: pd.DataFrame, n_fit: int) -> None:
    """Fig 3: Estimated transmission rate drift relative to training-window mean."""
    print("Figure 3: parameter drift...")
    apply_style()
    dates = full.index
    alpha_smooth = full["alpha"].rolling(14).mean()
    alpha_train_mean = float(alpha_smooth.iloc[:n_fit].mean())
    forecast_start = dates[n_fit]
    onset_end = _onset_end(full)
    stop_2023, bra_resume = _reporting_events()

    fig, ax = plt.subplots(figsize=(TEXT_WIDTH_IN, 2.9))
    ax.axvspan(dates[0], onset_end, color=ONSET_COLOR, lw=0, zorder=0)
    values = alpha_smooth.to_numpy()
    ax.fill_between(dates, alpha_train_mean, values, where=values > alpha_train_mean,
                    color=OI["orange"], alpha=0.45, lw=0, label=r"Estimated $\alpha(t)$ above the training mean")
    ax.fill_between(dates, alpha_train_mean, values, where=values < alpha_train_mean,
                    color=OI["skyblue"], alpha=0.55, lw=0, label=r"Estimated $\alpha(t)$ below the training mean")
    ax.plot(dates, values, color=OI["blue"], lw=1.0,
            label=r"Estimated $\alpha(t)$ (14-day trailing mean)")
    ax.axhline(alpha_train_mean, color=OI["black"], ls="--", lw=1.0,
               label=rf"Training-window mean $\bar{{\alpha}}_{{\mathrm{{train}}}} = {alpha_train_mean:.4f}$")

    upper = 0.25
    ax.set_ylim(0.0, upper)
    onset_peak = float(np.nanmax(values[dates <= onset_end + pd.Timedelta(days=14)]))
    if onset_peak > upper:
        ax.annotate(f"onset values\nup to {onset_peak:.2f}", xy=(dates[20], upper), xytext=(14, -4),
                    textcoords="offset points", ha="left", va="top", fontsize=6.5)
    for when, label, color, ls, side, y in (
        (forecast_start, f"Training end\n({dates[n_fit - 1].day} {dates[n_fit - 1]:%b %Y})", OI["purple"], "--",
         "left", upper),
        (stop_2023, "May 2023: Brazil, Japan,\nMexico, United States\nstop reporting", OI["grey"], ":",
         "left", upper),
        (bra_resume, "Brazil resumes\nreporting", OI["green"], ":", "right", 0.17),
    ):
        ax.axvline(when, color=color, ls=ls, lw=0.9)
        ax.annotate(label, xy=(when, y), xytext=(-3 if side == "right" else 3, -3),
                    textcoords="offset points", ha=side, va="top", fontsize=6.5,
                    bbox={"boxstyle": "square,pad=0.1", "fc": "white", "ec": "none", "alpha": 0.85})

    ax.set_ylabel(r"$\alpha(t)$ per day")
    _date_axis(ax)
    ax.set_xlim(dates[0], dates[-1])
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, columnspacing=1.2)
    fig.tight_layout()
    save_figure(fig, FIGURES_DIR / "parameter_drift_visualization.png")
    print("  saved parameter_drift_visualization.png/.pdf")


def load_forecast_panel_data(
    date_matched_path: Path = DATE_MATCHED_PATH, mc_bands_path: Path = MC_BANDS_PATH
) -> pd.DataFrame:
    """Join the date-matched benchmark rows with the VAR Monte Carlo bands (#12).

    Output: one row per scored horizon date with the observed series, the
    deterministic central forecast, and the 2.5th, 25th, 50th, 75th, and
    97.5th percentiles of the M simulated paths. The central path stored with
    the bands must agree with the benchmark CSV, so that the figure cannot mix
    two different Stage 2 fits.
    """
    df = pd.read_csv(date_matched_path)
    mc = pd.read_csv(mc_bands_path)
    if list(df["date"]) != list(mc["date"]):
        raise RuntimeError("Monte Carlo bands and date-matched predictions cover different dates.")
    for bench_col, mc_col in (
        ("dynasir_central_inc_cases", "central_inc_cases"),
        ("dynasir_central_inc_deaths", "central_inc_deaths"),
        ("dynasir_central_active_I", "central_active_I"),
    ):
        ref = df[bench_col].to_numpy(dtype=float)
        gap = float(np.max(np.abs(mc[mc_col].to_numpy(dtype=float) - ref) / np.maximum(np.abs(ref), 1.0)))
        if gap > MC_CENTRAL_REL_TOL:
            raise RuntimeError(
                f"Central path mismatch between {bench_col} and {mc_col}: relative gap {gap:.3e}"
            )
    mc_cols = [c for c in mc.columns if c.startswith("mc_")] + ["n_paths"]
    return pd.concat([df, mc[mc_cols]], axis=1)


def fig_forecast(
    date_matched_path: Path = DATE_MATCHED_PATH, mc_bands_path: Path = MC_BANDS_PATH
) -> None:
    """Fig 4: 12-step held-out forecast vs actual with VAR Monte Carlo bands.

    Plots all 12 scored horizon dates (2025-02-08 through 2025-02-19): the
    deterministic central path (point|point|point) from
    benchmark_date_matched_predictions.csv, and the median, the central 50%
    band (25th to 75th percentile), and the central 95% band (2.5th to 97.5th
    percentile) of the M simulated VAR innovation paths from
    single_origin_mc_bands.csv. These are the same percentile definitions as
    in the rolling-origin interval evaluation.
    """
    print("Figure 4: forecasting analysis (12-step held-out, VAR Monte Carlo bands)...")
    if not date_matched_path.is_file():
        import benchmark_static_vs_dynamic

        benchmark_static_vs_dynamic.main()
    if not mc_bands_path.is_file():
        from probabilistic_rolling_benchmark import _atomic_write, run_single_origin_mc

        mc_bands_path.parent.mkdir(parents=True, exist_ok=True)
        single_df = run_single_origin_mc()
        _atomic_write(mc_bands_path, lambda t: single_df.to_csv(t, index=False))

    df = load_forecast_panel_data(date_matched_path, mc_bands_path)
    dates = pd.to_datetime(df["date"])
    n_paths = int(df["n_paths"].iloc[0])
    apply_style()

    panels = [
        ("inc_cases", "obs_inc_cases", "dynasir_central_inc_cases", 1e3,
         "(a) New cases", "Thousands per day"),
        ("inc_deaths", "obs_inc_deaths", "dynasir_central_inc_deaths", 1.0,
         "(b) New deaths", "Per day"),
        ("active_I", "obs_active_I", "dynasir_central_active_I", 1e3,
         "(c) Active infections", r"$\hat{I}(t)$, thousands"),
    ]
    color = OI["blue"]

    fig, axes = plt.subplots(1, 3, figsize=(TEXT_WIDTH_IN, 2.55))
    for ax, (prefix, obs_col, central_col, scale, title, ylabel) in zip(axes, panels):
        ax.fill_between(dates, df[f"mc_{prefix}_q025"] / scale, df[f"mc_{prefix}_q975"] / scale,
                        color=color, alpha=0.16, lw=0, zorder=1)
        ax.fill_between(dates, df[f"mc_{prefix}_q250"] / scale, df[f"mc_{prefix}_q750"] / scale,
                        color=color, alpha=0.34, lw=0, zorder=2)
        ax.plot(dates, df[central_col] / scale, color=color, lw=1.3, ls="--", zorder=3)
        ax.plot(dates, df[f"mc_{prefix}_q500"] / scale, color=OI["vermillion"], lw=1.0, ls=":", zorder=4)
        ax.plot(dates, df[obs_col] / scale, color=OI["black"], lw=1.1, marker="o", ms=2.6,
                mfc="white", mec=OI["black"], mew=0.8, zorder=5)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_ylim(bottom=0.0)
        ax.xaxis.set_major_locator(mdates.DayLocator(bymonthday=(8, 12, 16)))
        ax.xaxis.set_major_formatter(_day_month)
        ax.margins(x=0.02)

    handles = [
        Line2D([], [], color=OI["black"], lw=1.1, marker="o", ms=2.6, mfc="white", mew=0.8,
               label="Observed (a, b); reconstructed proxy, $L = 14$ d (c)"),
        Line2D([], [], color=color, lw=1.3, ls="--", label="Central VAR forecast"),
        Patch(facecolor=color, alpha=0.16, label=f"2.5th to 97.5th percentile (uncalibrated, $M = {n_paths}$)"),
        Line2D([], [], color=OI["vermillion"], lw=1.0, ls=":", label="Monte Carlo median"),
        Patch(facecolor=color, alpha=0.34, label="25th to 75th percentile"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.0), columnspacing=2.0)
    # The left-aligned panel titles reach past the axes; the wider outer padding
    # keeps the tight bounding box inside TEXT_WIDTH_IN.
    fig.tight_layout(rect=(0, 0.2, 1, 1), w_pad=0.8, pad=1.5)
    save_figure(fig, FIGURES_DIR / "forecasting_analysis_visualization.png")
    print("  saved forecasting_analysis_visualization.png/.pdf")


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    core, full = load_data()
    n_fit = int(len(core) * SPLIT_RATIO)
    print(
        f"Observations: {len(core)} | split at index {n_fit} "
        f"(train ends {core.index[n_fit - 1].date()}, test starts {core.index[n_fit].date()})"
    )
    fig_compartments(full, n_fit)
    fig_rates(full, n_fit)
    fig_parameter_drift(full, n_fit)
    fig_forecast(DATE_MATCHED_PATH, MC_BANDS_PATH)
    print("Done.")


if __name__ == "__main__":
    main()

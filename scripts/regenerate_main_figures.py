"""Regenerate main-manuscript figures for paper/figures/ from frozen inputs (#5, #6).

Produces the four data-driven main figures using the EXACT same canonical
configuration and date-matched predictions as benchmark_static_vs_dynamic.py:
- sird_compartments_visualization.png  (Fig 1: S, I, R, D over full history)
- time_dependent_rates_visualization.png (Fig 2: alpha/beta/gamma over history)
- parameter_drift_visualization.png (Fig 3: estimated alpha(t) vs training mean)
- forecasting_analysis_visualization.png (Fig 4: 12-step forecast vs actual with
  the VAR Monte Carlo percentile bands of probabilistic_rolling_benchmark.py)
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

warnings.filterwarnings("ignore")

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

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


def fig_compartments(full: pd.DataFrame, n_fit: int) -> None:
    """Fig 1: SIRD compartments (S, I, R, D) over the full observed history."""
    print("Figure 1: SIRD compartments...")
    dates = full.index
    forecast_start = dates[n_fit]

    panels = [
        ("S", r"Derived Susceptible $\hat{S}(t) = N(t) - C(t)$", "#00B3B3"),
        ("I", r"Delay-Reconstructed Infected $\hat{I}(t)$ ($L=14$d proxy)", "#FF6B6B"),
        ("R", r"Delay-Reconstructed Recovered $\hat{R}(t)$ ($L=14$d proxy)", "#7ED321"),
        ("D", r"Observed Deceased $D(t)$ (7-day smoothed)", "#2D3748"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle(
        "SIRD Compartments Over Time (Observed vs. Delay-Reconstructed Proxies, L=14d)",
        fontsize=15,
        fontweight="bold",
    )

    for idx, (col, title, color) in enumerate(panels):
        ax = axes[idx // 2, idx % 2]
        ax.plot(dates, full[col].values, color=color, linewidth=2.0, label=title)
        ax.axvline(
            forecast_start,
            color="purple",
            linestyle="--",
            linewidth=1.5,
            alpha=0.5,
            label="Forecast Start",
        )
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.set_ylabel("Population Count", fontsize=12)
        ax.set_xlabel("Date", fontsize=12)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best", fontsize=9)
        ax.ticklabel_format(style="scientific", axis="y", scilimits=(0, 0))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
        ax.tick_params(axis="x", rotation=45, labelsize=9)
        ax.margins(x=0.01)

    plt.tight_layout()
    out = FIGURES_DIR / "sird_compartments_visualization.png"
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  saved {out.name}")


def fig_rates(full: pd.DataFrame, n_fit: int) -> None:
    """Fig 2: time-varying alpha/beta/gamma with 7-day average and +/-1 SD band."""
    print("Figure 2: time-dependent rates...")
    dates = full.index
    rate_info = {
        "alpha": (
            "#E74C3C",
            r"$\alpha(t)$ - Infection Rate",
            "Rate of transmission from susceptible to infected",
        ),
        "beta": (
            "#3498DB",
            r"$\beta(t)$ - Recovery Rate",
            "Rate of recovery from infected to recovered",
        ),
        "gamma": (
            "#9B59B6",
            r"$\gamma(t)$ - Mortality Rate",
            "Rate of mortality from infected to deceased",
        ),
    }

    fig, axes = plt.subplots(3, 1, figsize=(14, 12))
    fig.suptitle("Time-Dependent Epidemiological Rates", fontsize=16, fontweight="bold")

    for i, (rate, (color, label, desc)) in enumerate(rate_info.items()):
        ax = axes[i]
        series = full[rate]
        ax.plot(dates, series.values, color=color, linewidth=1.5, alpha=0.55, label=label)
        rolling = series.rolling(window=7, center=True).mean()
        ax.plot(
            dates,
            rolling.values,
            color=color,
            linewidth=2.5,
            alpha=0.9,
            linestyle="--",
            label=f"{label} (7-day avg)",
        )

        mean_val = series.mean()
        std_val = series.std()
        ax.axhline(
            mean_val,
            color=color,
            linestyle=":",
            alpha=0.5,
            label=f"Mean: {mean_val:.4f}",
        )
        ax.fill_between(
            dates,
            mean_val - std_val,
            mean_val + std_val,
            color=color,
            alpha=0.1,
            label=r"$\pm 1$ SD",
        )

        ax.set_title(f"{label}\n{desc}", fontsize=13, fontweight="bold")
        ax.set_ylabel("Rate Value", fontsize=12)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best", fontsize=9)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
        ax.tick_params(axis="x", rotation=45, labelsize=10)
        ax.margins(x=0.01)
        if i < 2:
            ax.tick_params(axis="x", labelbottom=False)

    axes[2].set_xlabel("Date", fontsize=12)
    plt.tight_layout()
    out = FIGURES_DIR / "time_dependent_rates_visualization.png"
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  saved {out.name}")


def fig_parameter_drift(full: pd.DataFrame, n_fit: int) -> None:
    """Fig 3: Estimated transmission rate drift relative to training-window mean."""
    print("Figure 3: parameter drift...")
    dates = full.index
    alpha_smooth = full["alpha"].rolling(14).mean()
    alpha_train_mean = float(alpha_smooth.iloc[:n_fit].mean())
    forecast_start = dates[n_fit]

    fig, ax = plt.subplots(figsize=(14, 8))
    ax.plot(
        dates,
        alpha_smooth.values,
        color="#1D4ED8",
        linewidth=2.5,
        alpha=0.9,
        label=r"Estimated $\alpha(t)$ (14-day trailing MA)",
    )
    ax.axhline(
        alpha_train_mean,
        color="#DC2626",
        linestyle="--",
        linewidth=2.5,
        alpha=0.9,
        label=rf"Training-window mean $\bar{{\alpha}}_{{\mathrm{{train}}}} = {alpha_train_mean:.4f}$",
    )
    ax.fill_between(
        dates,
        alpha_train_mean,
        alpha_smooth.values,
        where=(alpha_smooth.values > alpha_train_mean),
        alpha=0.25,
        color="#16A34A",
        label=r"Static mean < Estimated $\alpha(t)$",
    )
    ax.fill_between(
        dates,
        alpha_train_mean,
        alpha_smooth.values,
        where=(alpha_smooth.values < alpha_train_mean),
        alpha=0.25,
        color="#EF4444",
        label=r"Static mean > Estimated $\alpha(t)$",
    )
    ax.axvline(
        forecast_start,
        color="#7E22CE",
        linestyle="--",
        linewidth=2.0,
        alpha=0.65,
        label=f"Forecast Start ({forecast_start.strftime('%Y-%m-%d')})",
    )

    ax.set_title("Estimated Transmission Rate Drift vs. Training-Window Mean", fontsize=14, fontweight="bold")
    ax.set_ylabel(r"Estimated Transmission Rate $\alpha(t)$", fontsize=12)
    ax.set_xlabel("Date", fontsize=12)
    ax.legend(loc="best", fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    out = FIGURES_DIR / "parameter_drift_visualization.png"
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  saved {out.name}")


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

    panels = [
        (
            "inc_cases",
            "obs_inc_cases",
            "dynasir_central_inc_cases",
            "#E53E3E",
            "#9B2C2C",
            "New Confirmed Cases - 12-Step Forecast",
            "New cases (count / day)",
            "Observed (7-day smoothed)",
        ),
        (
            "inc_deaths",
            "obs_inc_deaths",
            "dynasir_central_inc_deaths",
            "#2D3748",
            "#4A5568",
            "New Deaths - 12-Step Forecast",
            "New deaths (count / day)",
            "Observed (7-day smoothed)",
        ),
        (
            "active_I",
            "obs_active_I",
            "dynasir_central_active_I",
            "#D69E2E",
            "#975A16",
            r"Reconstructed Active Infected $\hat{I}(t)$ ($L=14$d proxy)",
            r"Reconstructed $\hat{I}(t)$ (count)",
            "Reconstructed Proxy (7-day smoothed, L=14d)",
        ),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(24, 8))
    fig.suptitle(
        "COVID-19 12-Step Held-Out Forecast vs. Observed Incidence and Reconstructed Prevalence (8-19 Feb 2025)",
        fontsize=18,
        fontweight="bold",
        y=0.98,
    )

    for idx, (prefix, obs_col, central_col, color, median_color, title, ylabel, obs_label) in enumerate(
        panels
    ):
        ax = axes[idx]
        ax.fill_between(
            dates,
            df[f"mc_{prefix}_q025"],
            df[f"mc_{prefix}_q975"],
            color=color,
            alpha=0.15,
            label=f"2.5th-97.5th percentile (VAR Monte Carlo, M = {n_paths})",
            zorder=1,
        )
        ax.fill_between(
            dates,
            df[f"mc_{prefix}_q250"],
            df[f"mc_{prefix}_q750"],
            color=color,
            alpha=0.30,
            label="25th-75th percentile (VAR Monte Carlo)",
            zorder=2,
        )
        ax.plot(
            dates,
            df[central_col],
            color=color,
            linewidth=3.0,
            linestyle="--",
            label="Central Forecast (point|point|point)",
            zorder=3,
        )
        ax.plot(
            dates,
            df[f"mc_{prefix}_q500"],
            color=median_color,
            linewidth=2.0,
            linestyle=":",
            label="Monte Carlo median",
            zorder=4,
        )
        ax.plot(
            dates,
            df[obs_col],
            color="#1A202C",
            linewidth=3.0,
            marker="o",
            markersize=5,
            markerfacecolor="white",
            markeredgecolor="#1A202C",
            label=obs_label,
            zorder=5,
        )

        ax.set_title(title, fontsize=14, fontweight="bold")
        ax.set_ylabel(ylabel, fontsize=13, fontweight="bold")
        ax.set_xlabel("Date", fontsize=13, fontweight="bold")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best", fontsize=9)
        ax.ticklabel_format(style="scientific", axis="y", scilimits=(0, 0))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m/%d"))
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=2))
        ax.tick_params(axis="x", rotation=45, labelsize=10)
        ax.margins(x=0.02)

    plt.tight_layout()
    out = FIGURES_DIR / "forecasting_analysis_visualization.png"
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  saved {out.name}")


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

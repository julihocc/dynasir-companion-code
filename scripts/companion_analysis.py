"""
Companion Analysis Script: Detailed Comparison and Visualization

Generates supplementary figures comparing Static vs. Dynamic SIRD models:
- 01_parameter_trajectories (.png + .pdf): alpha(t), beta(t), gamma(t)
- 02_R0_evolution (.png + .pdf): active-pool R0(t), Reff(t), and N-scaled R0^std(t)
- 03_compartments (.png + .pdf): S, I, R, D compartments over time
- 04_parameter_drift (.png + .pdf): estimated alpha(t) vs. training-window mean

Usage:
    python companion_analysis.py
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

warnings.filterwarnings("ignore")

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import figure_style as fs  # noqa: E402
from frozen_owid_loader import SUBMITTED_END_DATE, load_frozen_owid  # noqa: E402

try:
    from dynasir import DataContainer
except ImportError:
    print("ERROR: dynasir package not installed.")
    sys.exit(1)


def _format_year_axis(ax: plt.Axes) -> None:
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))


def generate_companion_analysis() -> None:
    """Generate supplementary visualizations of Stage 1 rates and compartments."""
    fs.apply_style()
    print("Generating companion analysis for the paper...")

    data = load_frozen_owid(
        iso_code="OWID_WRL",
        cadence="raw_daily_full",
        end_date=SUBMITTED_END_DATE,
        verify=True,
    )
    container = DataContainer(data)
    data_full = container.data[["C", "D", "I", "R", "N"]].dropna()

    n_fit = int(len(data_full) * 0.8)
    rates_full = container.data.reindex(data_full.index)
    missing = [c for c in ("alpha", "beta", "gamma") if c not in rates_full.columns]
    if missing:
        print(f"Could not extract parameters: missing {missing}")
        return

    alpha_t = rates_full["alpha"].to_numpy()
    beta_t = rates_full["beta"].to_numpy()
    gamma_t = rates_full["gamma"].to_numpy()

    figures_dir = Path(__file__).resolve().parents[2] / "paper" / "companion_figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    dates = data_full.index
    train_end = dates[n_fit - 1]
    forecast_start = dates[n_fit]

    # FIGURE 1: Time-Varying Parameters
    fig, axes = plt.subplots(3, 1, figsize=(fs.TEXT_WIDTH_IN, 4.9), sharex=True)
    specs = [
        (axes[0], alpha_t, fs.OI["blue"], r"(a) Infection rate $\alpha(t)$", r"$\alpha(t)$"),
        (axes[1], beta_t, fs.OI["green"], r"(b) Recovery rate $\beta(t)$", r"$\beta(t)$"),
        (axes[2], gamma_t, fs.OI["vermillion"], r"(c) Mortality rate $\gamma(t)$", r"$\gamma(t)$"),
    ]
    for idx, (ax, series, col, title, ylabel) in enumerate(specs):
        ax.plot(dates, series, color=col, linewidth=0.9, label=ylabel)
        ax.axvline(train_end, color=fs.OI["black"], linestyle="--", linewidth=0.8, label="Train end" if idx == 0 else None)
        ax.axvspan(dates[0], train_end, color=fs.OI["skyblue"], alpha=0.10, label="Training window" if idx == 0 else None)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
    _format_year_axis(axes[-1])
    axes[-1].set_xlabel("Date")
    axes[0].legend(loc="upper right", ncol=3, fontsize=6.5)
    fig.tight_layout(h_pad=0.6)
    fs.save_figure(fig, figures_dir / "01_parameter_trajectories.png")
    print("[OK] Saved: 01_parameter_trajectories (.png + .pdf)")

    # FIGURE 2: Active-Pool vs N-Scaled Reproduction Numbers & Reff(t)
    fig, ax = plt.subplots(figsize=(fs.TEXT_WIDTH_IN, 3.2))
    s_t = rates_full["S"].to_numpy()
    i_t = rates_full["I"].to_numpy()
    n_t = rates_full["N"].to_numpy()

    r0_t = alpha_t / (beta_t + gamma_t)
    reff_t = r0_t * (s_t / (s_t + i_t))
    r0_std_t = reff_t * (n_t / s_t)

    r0_ma14 = pd.Series(r0_t, index=dates).rolling(14).mean()
    reff_ma14 = pd.Series(reff_t, index=dates).rolling(14).mean()
    r0_std_ma14 = pd.Series(r0_std_t, index=dates).rolling(14).mean()

    ax.plot(dates, r0_ma14.to_numpy(), color=fs.OI["purple"], linewidth=1.1, label=r"Active-pool $R_0(t)$ (14-day MA)")
    ax.plot(dates, reff_ma14.to_numpy(), color=fs.OI["green"], linewidth=1.0, linestyle=":", label=r"Effective $R_{\mathrm{eff}}(t)$ (14-day MA)")
    ax.plot(dates, r0_std_ma14.to_numpy(), color=fs.OI["orange"], linewidth=1.0, linestyle="--", label=r"$N$-scaled $R_0^{\mathrm{std}}(t)$ (14-day MA)")
    ax.axhline(1.0, color=fs.OI["vermillion"], linestyle="--", linewidth=0.8, label=r"Threshold $R = 1$")
    ax.axvline(train_end, color=fs.OI["black"], linestyle="--", linewidth=0.8, label="Train end")
    ax.fill_between(dates, 0, reff_ma14.to_numpy(), where=(reff_ma14.to_numpy() >= 1.0), alpha=0.14, color=fs.OI["vermillion"], label=r"$R_{\mathrm{eff}} \geq 1$")
    ax.fill_between(dates, 0, reff_ma14.to_numpy(), where=(reff_ma14.to_numpy() < 1.0), alpha=0.14, color=fs.OI["green"], label=r"$R_{\mathrm{eff}} < 1$")
    ax.set_title("Dynamic reproduction ratios (OWID_WRL, 14-day trailing MA)")
    ax.set_ylabel("Reproduction ratio")
    ax.set_xlabel("Date")
    ax.set_ylim(0.0, 3.8)
    _format_year_axis(ax)
    ax.legend(loc="upper right", fontsize=6.5, ncol=2)
    fig.tight_layout()
    fs.save_figure(fig, figures_dir / "02_R0_evolution.png")
    print("[OK] Saved: 02_R0_evolution (.png + .pdf)")

    # FIGURE 3: Compartment Comparison
    fig, axes = plt.subplots(2, 2, figsize=(fs.TEXT_WIDTH_IN, 3.8), sharex=True)
    compartments = [
        ("S", r"(a) Derived $\hat{S}(t) = N(t) - C(t)$", fs.OI["blue"]),
        ("I", r"(b) Reconstructed $\hat{I}(t)$ ($L=14$ d)", fs.OI["vermillion"]),
        ("R", r"(c) Reconstructed $\hat{R}(t)$ ($L=14$ d)", fs.OI["green"]),
        ("D", r"(d) Observed $D(t)$ (7-d MA)", fs.OI["black"]),
    ]
    comp_full = container.data.reindex(data_full.index)
    for idx, (col, title, col_hex) in enumerate(compartments):
        ax = axes[idx // 2, idx % 2]
        if col in comp_full.columns:
            series = comp_full[col]
            ax.plot(dates, series, color=col_hex, linewidth=1.0)
            ax.axvline(train_end, color=fs.OI["grey"], linestyle="--", linewidth=0.8)
            ax.axvspan(dates[0], train_end, color=col_hex, alpha=0.08)
        ax.set_title(title)
        ax.set_ylabel("Count")
        if idx >= 2:
            _format_year_axis(ax)
            ax.set_xlabel("Date")
    fig.tight_layout(h_pad=0.8, w_pad=0.8)
    fs.save_figure(fig, figures_dir / "03_compartments.png")
    print("[OK] Saved: 03_compartments (.png + .pdf)")

    # FIGURE 4: Parameter Drift Illustration
    fig, ax = plt.subplots(figsize=(fs.TEXT_WIDTH_IN, 3.0))
    alpha_smooth = pd.Series(alpha_t, index=dates).rolling(14).mean()
    alpha_train_mean = float(alpha_smooth.iloc[:n_fit].mean())

    ax.plot(dates, alpha_smooth.to_numpy(), color=fs.OI["blue"], linewidth=1.0, label=r"Estimated $\alpha(t)$ (14-day trailing MA)")
    ax.axhline(alpha_train_mean, color=fs.OI["black"], linestyle="--", linewidth=0.9, label=rf"Training mean $\bar{{\alpha}}_{{\mathrm{{train}}}} = {alpha_train_mean:.4f}$")
    ax.fill_between(dates, alpha_train_mean, alpha_smooth.to_numpy(), where=(alpha_smooth.to_numpy() > alpha_train_mean), alpha=0.22, color=fs.OI["orange"], label=r"Estimated $\alpha(t) > \bar{\alpha}_{\mathrm{train}}$")
    ax.fill_between(dates, alpha_train_mean, alpha_smooth.to_numpy(), where=(alpha_smooth.to_numpy() < alpha_train_mean), alpha=0.22, color=fs.OI["skyblue"], label=r"Estimated $\alpha(t) < \bar{\alpha}_{\mathrm{train}}$")
    ax.axvline(forecast_start, color=fs.OI["vermillion"], linestyle=":", linewidth=0.9, label=f"Forecast start ({forecast_start.strftime('%Y-%m-%d')})")
    ax.set_title(r"Estimated transmission rate $\alpha(t)$ vs. training mean")
    ax.set_ylabel(r"Estimated $\alpha(t)$")
    ax.set_xlabel("Date")
    _format_year_axis(ax)
    ax.legend(loc="upper right", fontsize=6.5)
    fig.tight_layout()
    fs.save_figure(fig, figures_dir / "04_parameter_drift.png")
    print("[OK] Saved: 04_parameter_drift (.png + .pdf)")

    print(f"\n[OK] All companion figures saved to: {figures_dir}")


if __name__ == "__main__":
    generate_companion_analysis()

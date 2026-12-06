"""
Companion Analysis Script: Detailed Comparison and Visualization

This script generates publication-ready figures comparing Static vs. Dynamic SIRD models.
Produces:
- Forecast comparison plots
- Parameter trajectory visualizations
- Error distribution analysis
- Summary statistics

Usage:
    python companion_analysis.py
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from frozen_owid_loader import SUBMITTED_END_DATE, load_frozen_owid  # noqa: E402

try:
    from dynasir import DataContainer
except ImportError:
    print("ERROR: dynasir package not installed.")
    exit(1)


def generate_companion_analysis():
    """Generate detailed analysis showing the impact of time-varying parameters"""
    
    print("Generating companion analysis for the paper...")
    
    # Load frozen data offline
    print("Loading frozen OWID_WRL data...")
    data = load_frozen_owid(
        iso_code="OWID_WRL",
        cadence="raw_daily_full",
        end_date=SUBMITTED_END_DATE,
        verify=True,
    )
    container = DataContainer(data)
    data_full = container.data[['C', 'D', 'I', 'R', 'N']].dropna()
    
    # Split into fit and test
    n_fit = int(len(data_full) * 0.8)
    data_train = data_full.iloc[:n_fit]
    data_test = data_full.iloc[n_fit:]
    
    print(f"Data: {len(data_train)} training, {len(data_test)} testing")
    
    # Extract the time-varying parameters recovered by algebraic inversion.
    # The DataContainer exposes alpha/beta/gamma directly; align them to the
    # SIRD-ready (dropna) index used for the descriptive figures.
    print("Extracting parameter trajectories...")
    rates_full = container.data.reindex(data_full.index)
    missing = [c for c in ("alpha", "beta", "gamma") if c not in rates_full.columns]
    if missing:
        print(f"Could not extract parameters: missing {missing}")
        return
    alpha_t = rates_full["alpha"].values
    beta_t = rates_full["beta"].values
    gamma_t = rates_full["gamma"].values
    
    # Create figures directory
    figures_dir = Path(__file__).parent.parent.parent / 'paper' / 'companion_figures'
    figures_dir.mkdir(exist_ok=True)
    
    # FIGURE 1: Time-Varying Parameters
    print("Creating Figure 1: Parameter Trajectories...")
    fig, axes = plt.subplots(3, 1, figsize=(14, 10))
    fig.suptitle('Time-Varying Epidemiological Parameters from dynasir', fontsize=16, fontweight='bold')
    
    dates = data_full.index
    train_dates = dates[:n_fit]
    test_dates = dates[n_fit:]
    
    # Alpha (infection rate)
    ax = axes[0]
    ax.plot(dates, alpha_t, 'b-', linewidth=2, alpha=0.7, label='α(t) - Infection Rate')
    ax.axvline(train_dates[-1], color='red', linestyle='--', linewidth=2, alpha=0.5, label='Forecast Start')
    ax.fill_between(train_dates, alpha_t[:len(train_dates)].min(), alpha_t[:len(train_dates)].max(), 
                     alpha=0.1, color='green', label='Training Period')
    ax.set_title('Infection Rate α(t)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Rate')
    ax.legend(loc='best')
    ax.grid(True, alpha=0.3)
    
    # Beta (recovery rate)
    ax = axes[1]
    ax.plot(dates, beta_t, 'g-', linewidth=2, alpha=0.7, label='β(t) - Recovery Rate')
    ax.axvline(train_dates[-1], color='red', linestyle='--', linewidth=2, alpha=0.5)
    ax.fill_between(train_dates, beta_t[:len(train_dates)].min(), beta_t[:len(train_dates)].max(), 
                     alpha=0.1, color='green')
    ax.set_title('Recovery Rate β(t)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Rate')
    ax.legend(loc='best')
    ax.grid(True, alpha=0.3)
    
    # Gamma (mortality rate)
    ax = axes[2]
    ax.plot(dates, gamma_t, 'r-', linewidth=2, alpha=0.7, label='γ(t) - Mortality Rate')
    ax.axvline(train_dates[-1], color='red', linestyle='--', linewidth=2, alpha=0.5)
    ax.fill_between(train_dates, gamma_t[:len(train_dates)].min(), gamma_t[:len(train_dates)].max(), 
                     alpha=0.1, color='green')
    ax.set_title('Mortality Rate γ(t)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Rate')
    ax.set_xlabel('Date')
    ax.legend(loc='best')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(figures_dir / '01_parameter_trajectories.png', dpi=300, bbox_inches='tight')
    print(f"[OK] Saved: 01_parameter_trajectories.png")
    plt.close()
    
    # FIGURE 2: Active-Pool vs N-Scaled Reproduction Numbers & Reff(t)
    print("Creating Figure 2: Active-Pool R0(t), Reff(t), and N-Scaled R0^std(t) Over Time...")
    fig, ax = plt.subplots(figsize=(14, 6))

    s_t = rates_full["S"].values
    i_t = rates_full["I"].values
    n_t = rates_full["N"].values

    R0_t = alpha_t / (beta_t + gamma_t)
    Reff_t = R0_t * (s_t / (s_t + i_t))
    R0_std_t = Reff_t * (n_t / s_t)

    r0_ma14 = pd.Series(R0_t, index=dates).rolling(14).mean()
    reff_ma14 = pd.Series(Reff_t, index=dates).rolling(14).mean()
    r0_std_ma14 = pd.Series(R0_std_t, index=dates).rolling(14).mean()

    ax.plot(
        dates,
        r0_ma14.values,
        color="#6D28D9",
        linewidth=2.4,
        alpha=0.9,
        label=r"Active-pool $R_0(t) = \alpha(t)/(\beta(t)+\gamma(t))$ (14-day MA)",
    )
    ax.plot(
        dates,
        reff_ma14.values,
        color="#0F766E",
        linewidth=1.8,
        linestyle=":",
        alpha=0.95,
        label=r"Effective $R_{\mathrm{eff}}(t) = R_0(t)\,\hat{S}(t)/(\hat{S}(t)+\hat{I}(t))$ (14-day MA)",
    )
    ax.plot(
        dates,
        r0_std_ma14.values,
        color="#D97706",
        linewidth=2.0,
        linestyle="--",
        alpha=0.9,
        label=r"$N$-scaled $R_0^{\mathrm{std}}(t) = R_{\mathrm{eff}}(t)\,N(t)/\hat{S}(t)$ (14-day MA)",
    )
    ax.axhline(1.0, color="#DC2626", linestyle="--", linewidth=1.8, alpha=0.8, label=r"Threshold $R = 1$")
    ax.axvline(train_dates[-1], color="#1D4ED8", linestyle="--", linewidth=2, alpha=0.6, label="Forecast Start")

    ax.fill_between(
        dates,
        0,
        reff_ma14.values,
        where=(reff_ma14.values >= 1.0),
        alpha=0.14,
        color="#DC2626",
        label=r"Growth Phase ($R_{\mathrm{eff}} \geq 1$)",
    )
    ax.fill_between(
        dates,
        0,
        reff_ma14.values,
        where=(reff_ma14.values < 1.0),
        alpha=0.14,
        color="#16A34A",
        label=r"Decline Phase ($R_{\mathrm{eff}} < 1$)",
    )

    ax.set_title(
        r"Dynamic Reproduction Ratios (OWID_WRL): Active-Pool $R_0(t)$, $R_{\mathrm{eff}}(t)$, and $N$-Scaled $R_0^{\mathrm{std}}(t)$",
        fontsize=13.5,
        fontweight="bold",
    )
    ax.set_ylabel("Reproduction Ratio (dimensionless)", fontsize=11.5)
    ax.set_xlabel("Date", fontsize=11.5)
    ax.set_ylim(0.0, 3.8)
    ax.legend(loc="upper right", fontsize=9.5, ncol=2)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(figures_dir / "02_R0_evolution.png", dpi=300, bbox_inches="tight")
    print("[OK] Saved: 02_R0_evolution.png")
    plt.close()
    
    # FIGURE 3: Compartment Comparison
    print("Creating Figure 3: SIRD Compartments...")
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(
        'SIRD Model Compartments Over Time (Observed vs. Delay-Reconstructed Proxies, L=14d)',
        fontsize=15,
        fontweight='bold',
    )
    
    compartments = [
        (0, 'S', 'Derived Susceptible Proxy (N - C)', 'blue'),
        (1, 'I', 'Delay-Reconstructed Infected Proxy (L=14d)', 'red'),
        (2, 'R', 'Delay-Reconstructed Recovered Proxy (L=14d)', 'green'),
        (3, 'D', 'Observed Deceased (7-day smoothed)', 'black'),
    ]

    # Susceptible (S) is not part of the SIRD-ready frame above, so source all
    # four compartments from the full container aligned to the same index.
    comp_full = container.data.reindex(data_full.index)

    for idx, (comp_idx, col, name, color) in enumerate(compartments):
        if col not in comp_full.columns:
            continue

        ax = axes[idx // 2, idx % 2]
        data_comp = comp_full[col]
        
        ax.plot(dates, data_comp, color=color, linewidth=2.5, alpha=0.8)
        ax.axvline(train_dates[-1], color='red', linestyle='--', linewidth=2, alpha=0.5)
        ax.fill_between(train_dates, data_comp.iloc[:len(train_dates)].min(), 
                        data_comp.iloc[:len(train_dates)].max(), alpha=0.1, color=color)
        
        ax.set_title(name, fontsize=12, fontweight='bold')
        ax.set_ylabel('Count', fontsize=11)
        ax.set_xlabel('Date', fontsize=11)
        ax.tick_params(axis='x', rotation=45)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(figures_dir / '03_compartments.png', dpi=300, bbox_inches='tight')
    print(f"[OK] Saved: 03_compartments.png")
    plt.close()
    
    # FIGURE 4: Parameter Drift Illustration
    print("Creating Figure 4: Estimated Transmission Rate Drift...")
    fig, ax = plt.subplots(figsize=(14, 8))

    # Causal 14-day trailing moving average and strictly training-window mean (no test leakage)
    window = 14
    alpha_smooth = pd.Series(alpha_t, index=dates).rolling(window).mean()
    alpha_train_mean = float(alpha_smooth.iloc[:n_fit].mean())

    ax.plot(
        dates,
        alpha_smooth.values,
        "b-",
        linewidth=2.5,
        alpha=0.85,
        label=r"Estimated $\alpha(t)$ (14-day trailing MA)",
    )
    ax.axhline(
        alpha_train_mean,
        color="r",
        linestyle="--",
        linewidth=2.5,
        alpha=0.85,
        label=rf"Training-window mean $\bar{{\alpha}}_{{\mathrm{{train}}}} = {alpha_train_mean:.4f}$",
    )

    ax.fill_between(
        dates,
        alpha_train_mean,
        alpha_smooth.values,
        where=(alpha_smooth.values > alpha_train_mean),
        alpha=0.25,
        color="green",
        label=r"Static mean < Estimated $\alpha(t)$",
    )
    ax.fill_between(
        dates,
        alpha_train_mean,
        alpha_smooth.values,
        where=(alpha_smooth.values < alpha_train_mean),
        alpha=0.25,
        color="red",
        label=r"Static mean > Estimated $\alpha(t)$",
    )

    forecast_start = dates[n_fit]
    ax.axvline(
        forecast_start,
        color="purple",
        linestyle="--",
        linewidth=2,
        alpha=0.6,
        label=f"Forecast Start ({forecast_start.strftime('%Y-%m-%d')})",
    )

    ax.set_title("Estimated Transmission Rate Drift vs. Training-Window Mean", fontsize=14, fontweight="bold")
    ax.set_ylabel(r"Estimated Transmission Rate $\alpha(t)$", fontsize=12)
    ax.set_xlabel("Date", fontsize=12)
    ax.legend(loc="best", fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(figures_dir / "04_parameter_drift.png", dpi=300, bbox_inches="tight")
    print("[OK] Saved: 04_parameter_drift.png")
    plt.close()
    
    print(f"\n[OK] All companion figures saved to: {figures_dir}")
    print(f"\nFigures generated:")
    print(f"  - 01_parameter_trajectories.png: Time series of α(t), β(t), γ(t)")
    print(f"  - 02_R0_evolution.png: Dynamic basic reproduction number")
    print(f"  - 03_compartments.png: SIRD compartments over time")
    print(f"  - 04_parameter_drift.png: Static vs. dynamic parameter assumption")


if __name__ == '__main__':
    generate_companion_analysis()

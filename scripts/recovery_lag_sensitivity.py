"""Recovery-lag and distributed-delay sensitivity study for DynaSIR (#8).

Prototypes configurable integer recovery lags, non-negative clamped R_+(t),
and a causal discrete Gamma (Erlang-4) recovery kernel in src/ while keeping
vendor/dynasir untouched until the v1.1.0 backport (#17).

Evaluates all 6 daily specifications across two frozen OWID_WRL daily regimes:
1. submitted_daily: raw_daily_full through 2026-05-17 (80/20 split 2025-02-07; 12 steps)
2. verified_daily: daily_verified through 2023-04-30 (80/20 split 2022-08-31; 12 steps)

Outputs:
- paper/companion_figures/sensitivity/recovery_lag_sensitivity.csv
- paper/generated/recovery_lag_metrics.tex
- paper/companion_figures/sensitivity/recovery_lag_sensitivity.png (300 DPI)
"""

from __future__ import annotations

import logging
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import gamma as sp_gamma

warnings.filterwarnings("ignore")
logging.disable(logging.CRITICAL)

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from benchmark_static_vs_dynamic import _backward_increments, _compute_metrics  # noqa: E402
from frozen_owid_loader import SUBMITTED_END_DATE, load_frozen_owid  # noqa: E402

try:
    from dynasir import DataContainer, Model
    from dynasir.core.constants import RATIOS
    from dynasir.data.features import (
        _calculate_rates,
        add_logit_ratios,
        prepare_for_logit_function,
    )
    from dynasir.data.preprocessing import preprocess_data
except ImportError as exc:  # pragma: no cover
    print("ERROR: dynasir package not installed.")
    raise SystemExit(1) from exc

REPO_ROOT = Path(__file__).resolve().parents[2]
SENS_DIR = REPO_ROOT / "paper" / "companion_figures" / "sensitivity"
CSV_PATH = SENS_DIR / "recovery_lag_sensitivity.csv"
FIG_PATH = SENS_DIR / "recovery_lag_sensitivity.png"
LATEX_PATH = REPO_ROOT / "paper" / "generated" / "recovery_lag_metrics.tex"

SPLIT_RATIO = 0.8
EVAL_STEPS = 12
VAR_MAX_LAG = 3
SMOOTH_WINDOW = 7

SPEC_LATEX_LABELS = {
    "fixed_7d": r"Fixed lag ($L = 7$ d)",
    "fixed_10d": r"Fixed lag ($L = 10$ d)",
    "fixed_14d_baseline": r"Fixed lag ($L = 14$ d, baseline)",
    "fixed_21d": r"Fixed lag ($L = 21$ d)",
    "fixed_14d_clamped": r"Fixed lag ($L = 14$ d, $\hat{R}_+ \ge 0$)",
    "erlang4_14d": r"Erlang-4 kernel (mean $14$ d)",
}


def discrete_erlang_kernel(
    mean: float = 14.0,
    shape: float = 4.0,
    max_lag: int = 56,
) -> tuple[np.ndarray, np.ndarray]:
    """Build strictly causal discrete Gamma/Erlang weights on lags u = 1..max_lag."""
    if mean <= 0 or shape <= 0 or max_lag < 1:
        raise ValueError("mean, shape, and max_lag must be positive.")
    scale = float(mean) / float(shape)
    lags = np.arange(1, int(max_lag) + 1, dtype=float)
    weights = sp_gamma.cdf(lags + 0.5, a=shape, scale=scale) - sp_gamma.cdf(
        lags - 0.5, a=shape, scale=scale
    )
    weights = np.maximum(weights, 0.0)
    weights = weights / weights.sum()
    return lags.astype(int), weights.astype(float)


class RecoveryLagDataContainer(DataContainer):
    """Prototype DataContainer supporting custom integer lag, non-negative R clamp, or causal kernel."""

    def __init__(
        self,
        raw_data: pd.DataFrame,
        window: int = 7,
        mode: str = "cumulative",
        frequency: str | None = None,
        incidence_offset: float = 0.0,
        recovery_lag: int = 14,
        clamp_nonneg_R: bool = False,
        kernel_weights: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> None:
        self.recovery_lag = int(recovery_lag)
        self.clamp_nonneg_R = bool(clamp_nonneg_R)
        self.kernel_weights = kernel_weights
        super().__init__(
            raw_data=raw_data,
            window=window,
            mode=mode,
            frequency=frequency,
            incidence_offset=incidence_offset,
        )

    def _rebuild(self, raw_data: pd.DataFrame) -> "RecoveryLagDataContainer":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            return type(self)(
                raw_data,
                window=self._requested_window,
                mode=self.mode,
                frequency=self.frequency,
                incidence_offset=self.incidence_offset,
                recovery_lag=self.recovery_lag,
                clamp_nonneg_R=self.clamp_nonneg_R,
                kernel_weights=self.kernel_weights,
            )

    def process(self) -> None:
        if self.mode != "cumulative":
            super().process()
            return

        self.data = preprocess_data(
            self.raw_data,
            window=self.window,
            frequency=self.frequency,
        )
        df = self.data.copy()
        has_vaccination = "V" in df.columns
        if has_vaccination:
            df["V"] = df["V"].fillna(0)

        if self.kernel_weights is not None:
            lags, weights = self.kernel_weights
            c_lagged = pd.Series(0.0, index=df.index, dtype=float)
            for lag, weight in zip(lags, weights):
                c_lagged = c_lagged + float(weight) * df["C"].shift(int(lag)).fillna(0.0)
        else:
            c_lagged = df["C"].shift(self.recovery_lag).fillna(0.0)

        r_raw = c_lagged - df["D"]
        r_series = r_raw.clip(lower=0.0) if self.clamp_nonneg_R else r_raw
        df = df.assign(R=r_series)
        df = df.assign(I=df["C"] - df["R"] - df["D"])
        if has_vaccination:
            df = df.assign(S=df["N"] - df["C"] - df["V"])
        else:
            df = df.assign(S=df["N"] - df["C"])
        df = df.assign(A=df["S"] + df["I"])

        for col in ("C", "A", "S", "I", "R", "D"):
            df[f"d{col}"] = -df[col].diff(periods=-1)
        if has_vaccination:
            df["dV"] = (-df["V"].diff(periods=-1)).clip(lower=0)

        df = _calculate_rates(df, has_vaccination=has_vaccination, cohort=False, offset=0.0)
        df = df.assign(R0=df["alpha"] / (df["beta"] + df["gamma"]))
        df = prepare_for_logit_function(df, log_alpha=False)
        df = add_logit_ratios(df, cohort=False, log_alpha=False)

        present = [r for r in RATIOS if r in df.columns]
        n_filled = int(df[present].iloc[:-1].isna().sum().sum())
        df = df.ffill().fillna(0)
        df.attrs["n_filled_rates"] = n_filled
        self.data = df


def build_specifications(
    erlang_kernel: tuple[np.ndarray, np.ndarray],
) -> list[dict[str, object]]:
    return [
        {
            "spec_key": "fixed_7d",
            "spec_label": "Fixed lag L=7d",
            "recovery_lag": 7,
            "clamp_nonneg_R": False,
            "kernel_weights": None,
        },
        {
            "spec_key": "fixed_10d",
            "spec_label": "Fixed lag L=10d",
            "recovery_lag": 10,
            "clamp_nonneg_R": False,
            "kernel_weights": None,
        },
        {
            "spec_key": "fixed_14d_baseline",
            "spec_label": "Fixed lag L=14d (baseline)",
            "recovery_lag": 14,
            "clamp_nonneg_R": False,
            "kernel_weights": None,
        },
        {
            "spec_key": "fixed_21d",
            "spec_label": "Fixed lag L=21d",
            "recovery_lag": 21,
            "clamp_nonneg_R": False,
            "kernel_weights": None,
        },
        {
            "spec_key": "fixed_14d_clamped",
            "spec_label": "Fixed lag L=14d (R+ >= 0)",
            "recovery_lag": 14,
            "clamp_nonneg_R": True,
            "kernel_weights": None,
        },
        {
            "spec_key": "erlang4_14d",
            "spec_label": "Erlang-4 kernel (mean 14d)",
            "recovery_lag": 14,
            "clamp_nonneg_R": False,
            "kernel_weights": erlang_kernel,
        },
    ]


def run_sensitivity_study() -> tuple[pd.DataFrame, dict[str, pd.DataFrame], tuple[np.ndarray, np.ndarray]]:
    """Run all 6 daily specifications across submitted_daily and verified_daily regimes."""
    erlang_kernel = discrete_erlang_kernel(mean=14.0, shape=4.0, max_lag=56)
    specs = build_specifications(erlang_kernel)

    regimes = [
        ("submitted_daily", "raw_daily_full", SUBMITTED_END_DATE),
        ("verified_daily", "daily_verified", None),
    ]

    rows: list[dict[str, object]] = []
    verified_trajectories: dict[str, pd.DataFrame] = {}

    for regime_name, cadence, end_date in regimes:
        raw_df = load_frozen_owid(
            iso_code="OWID_WRL",
            cadence=cadence,
            end_date=end_date,
            verify=True,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ref_dc = DataContainer(raw_df, window=SMOOTH_WINDOW)
            base_proto = RecoveryLagDataContainer(raw_df, window=SMOOTH_WINDOW, recovery_lag=14)

        max_parity_diff = float((base_proto.data[ref_dc.data.columns] - ref_dc.data).abs().max().max())
        if max_parity_diff > 1e-12:
            raise RuntimeError(
                f"Baseline prototype diverged from stock DataContainer on {regime_name}: {max_parity_diff}"
            )

        ref_core = ref_dc.data[["C", "D", "I", "R", "N"]].dropna()
        n_train = int(len(ref_core) * SPLIT_RATIO)
        t_stop_ts = ref_core.index[n_train - 1]
        t_stop_str = t_stop_ts.strftime("%Y-%m-%d")
        test_ref = ref_core.iloc[n_train : n_train + EVAL_STEPS]
        anchor_c = float(ref_core["C"].iloc[n_train - 1])
        anchor_d = float(ref_core["D"].iloc[n_train - 1])
        obs_inc_c = _backward_increments(test_ref["C"].to_numpy(dtype=float), anchor_c)
        obs_inc_d = _backward_increments(test_ref["D"].to_numpy(dtype=float), anchor_d)

        for spec in specs:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                dc = RecoveryLagDataContainer(
                    raw_df,
                    window=SMOOTH_WINDOW,
                    recovery_lag=int(spec["recovery_lag"]),
                    clamp_nonneg_R=bool(spec["clamp_nonneg_R"]),
                    kernel_weights=spec["kernel_weights"],
                )
                model = Model(dc, stop=t_stop_str)
                model.create_model()
                model.fit_model(max_lag=VAR_MAX_LAG)
                model.forecast(steps=EVAL_STEPS)
                model.run_simulations(n_jobs=1)
                model.generate_result()

            tr = model.training_container.data
            c_pred = model.results["C"]["point|point|point"].to_numpy(dtype=float)[:EVAL_STEPS]
            d_pred = model.results["D"]["point|point|point"].to_numpy(dtype=float)[:EVAL_STEPS]
            if not (np.all(np.isfinite(c_pred)) and np.all(np.isfinite(d_pred))):
                raise RuntimeError(f"Non-finite forecasts for {regime_name} / {spec['spec_key']}")

            pred_inc_c = _backward_increments(c_pred, anchor_c)
            pred_inc_d = _backward_increments(d_pred, anchor_d)
            mc = _compute_metrics(obs_inc_c, pred_inc_c)
            md = _compute_metrics(obs_inc_d, pred_inc_d)

            if regime_name == "verified_daily":
                verified_trajectories[str(spec["spec_key"])] = dc.data[["I", "alpha", "beta", "gamma", "R0"]].copy()

            rows.append(
                {
                    "regime": regime_name,
                    "spec_key": spec["spec_key"],
                    "spec_label": spec["spec_label"],
                    "t_stop": t_stop_str,
                    "test_start": test_ref.index[0].strftime("%Y-%m-%d"),
                    "test_end": test_ref.index[-1].strftime("%Y-%m-%d"),
                    "selected_var_lag": int(getattr(getattr(model, "logit_ratios_model_fitted", None), "k_ar", 0)),
                    "n_r_neg": int((tr["R"] < 0).sum()),
                    "n_dr_neg": int((tr["dR"] < 0).sum()),
                    "n_beta_clipped": int((tr["beta"] <= 1e-10).sum()),
                    "min_r": float(tr["R"].min()),
                    "median_i_hat": float(tr["I"].median()),
                    "median_alpha": float(tr["alpha"].median()),
                    "median_beta": float(tr["beta"].median()),
                    "median_gamma": float(tr["gamma"].median()),
                    "median_r0": float(tr["R0"].median()),
                    "mae_inc_cases": mc["mae"],
                    "mape_inc_cases": mc["mape"],
                    "smape_inc_cases": mc["smape"],
                    "mae_inc_deaths": md["mae"],
                    "mape_inc_deaths": md["mape"],
                    "smape_inc_deaths": md["smape"],
                }
            )

    return pd.DataFrame(rows), verified_trajectories, erlang_kernel


def _format_si_rows(df_regime: pd.DataFrame) -> str:
    lines: list[str] = []
    for _, row in df_regime.iterrows():
        label = SPEC_LATEX_LABELS[str(row["spec_key"])]
        neg_pair = f"{int(row['n_r_neg'])} / {int(row['n_dr_neg'])}"
        lines.append(
            f"{label} & "
            f"{float(row['median_i_hat']):,.0f} & "
            f"{float(row['median_alpha']):.4f} & "
            f"{float(row['median_r0']):.3f} & "
            f"{neg_pair} & "
            f"{float(row['mae_inc_cases']):,.1f} & "
            f"{float(row['mape_inc_cases']):.1f} & "
            f"{float(row['smape_inc_cases']):.1f} & "
            f"{float(row['mae_inc_deaths']):.1f} & "
            f"{float(row['mape_inc_deaths']):.1f} & "
            f"{float(row['smape_inc_deaths']):.1f} \\\\"
        )
    return "\n".join(lines)


def render_recovery_lag_latex(
    df: pd.DataFrame,
    erlang_kernel: tuple[np.ndarray, np.ndarray] | None = None,
) -> str:
    """Render deterministic LaTeX macros and Table S8 rows from sensitivity CSV."""
    if erlang_kernel is None:
        erlang_kernel = discrete_erlang_kernel(mean=14.0, shape=4.0, max_lag=56)
    lags, weights = erlang_kernel
    erlang_mean = float((lags * weights).sum())
    erlang_sd = float(np.sqrt(((lags - erlang_mean) ** 2 * weights).sum()))

    sub = df[df["regime"] == "submitted_daily"].copy()
    ver = df[df["regime"] == "verified_daily"].copy()
    sub_by = {str(r["spec_key"]): r for _, r in sub.iterrows()}
    ver_by = {str(r["spec_key"]): r for _, r in ver.iterrows()}

    sub_base = sub_by["fixed_14d_baseline"]
    sub_7 = sub_by["fixed_7d"]
    sub_10 = sub_by["fixed_10d"]
    sub_21 = sub_by["fixed_21d"]
    sub_clamp = sub_by["fixed_14d_clamped"]
    sub_erl = sub_by["erlang4_14d"]

    ver_base = ver_by["fixed_14d_baseline"]
    ver_7 = ver_by["fixed_7d"]
    ver_10 = ver_by["fixed_10d"]
    ver_21 = ver_by["fixed_21d"]
    ver_clamp = ver_by["fixed_14d_clamped"]
    ver_erl = ver_by["erlang4_14d"]

    sub_rows = _format_si_rows(sub)
    ver_rows = _format_si_rows(ver)

    lines = [
        "% Auto-generated by src/scripts/recovery_lag_sensitivity.py; do not edit manually.",
        f"\\newcommand{{\\LagBaselineRNegDays}}{{{int(sub_base['n_r_neg'])}}}",
        f"\\newcommand{{\\LagBaselineDRNegDays}}{{{int(sub_base['n_dr_neg'])}}}",
        f"\\newcommand{{\\LagBaselineBetaClippedDays}}{{{int(sub_base['n_beta_clipped'])}}}",
        f"\\newcommand{{\\LagBaselineMinR}}{{{float(sub_base['min_r']):.1f}}}",
        f"\\newcommand{{\\LagClampedBetaClippedDays}}{{{int(sub_clamp['n_beta_clipped'])}}}",
        f"\\newcommand{{\\LagErlangRNegDays}}{{{int(sub_erl['n_r_neg'])}}}",
        f"\\newcommand{{\\LagErlangDRNegDays}}{{{int(sub_erl['n_dr_neg'])}}}",
        f"\\newcommand{{\\ErlangMeanDays}}{{{erlang_mean:.2f}}}",
        f"\\newcommand{{\\ErlangSdDays}}{{{erlang_sd:.2f}}}",
        f"\\newcommand{{\\LagSubMedIMin}}{{{float(sub['median_i_hat'].min()):,.0f}}}",
        f"\\newcommand{{\\LagSubMedIMax}}{{{float(sub['median_i_hat'].max()):,.0f}}}",
        f"\\newcommand{{\\LagSubMedAlphaSeven}}{{{float(sub_7['median_alpha']):.4f}}}",
        f"\\newcommand{{\\LagSubMedAlphaBase}}{{{float(sub_base['median_alpha']):.4f}}}",
        f"\\newcommand{{\\LagSubMedAlphaTwoOne}}{{{float(sub_21['median_alpha']):.4f}}}",
        f"\\newcommand{{\\LagSubMedRZeroMin}}{{{float(sub['median_r0'].min()):.3f}}}",
        f"\\newcommand{{\\LagSubMedRZeroMax}}{{{float(sub['median_r0'].max()):.3f}}}",
        f"\\newcommand{{\\LagVerMedIMin}}{{{float(ver['median_i_hat'].min()):,.0f}}}",
        f"\\newcommand{{\\LagVerMedIMax}}{{{float(ver['median_i_hat'].max()):,.0f}}}",
        f"\\newcommand{{\\LagVerMedAlphaSeven}}{{{float(ver_7['median_alpha']):.4f}}}",
        f"\\newcommand{{\\LagVerMedAlphaBase}}{{{float(ver_base['median_alpha']):.4f}}}",
        f"\\newcommand{{\\LagVerMedAlphaTwoOne}}{{{float(ver_21['median_alpha']):.4f}}}",
        f"\\newcommand{{\\LagVerMedRZeroMin}}{{{float(ver['median_r0'].min()):.3f}}}",
        f"\\newcommand{{\\LagVerMedRZeroMax}}{{{float(ver['median_r0'].max()):.3f}}}",
        f"\\newcommand{{\\LagSubSevenCaseMAPE}}{{{float(sub_7['mape_inc_cases']):.1f}}}",
        f"\\newcommand{{\\LagSubSevenDeathMAPE}}{{{float(sub_7['mape_inc_deaths']):.1f}}}",
        f"\\newcommand{{\\LagSubTenCaseMAPE}}{{{float(sub_10['mape_inc_cases']):.1f}}}",
        f"\\newcommand{{\\LagSubTenDeathMAPE}}{{{float(sub_10['mape_inc_deaths']):.1f}}}",
        f"\\newcommand{{\\LagSubBaseCaseMAPE}}{{{float(sub_base['mape_inc_cases']):.1f}}}",
        f"\\newcommand{{\\LagSubBaseDeathMAPE}}{{{float(sub_base['mape_inc_deaths']):.1f}}}",
        f"\\newcommand{{\\LagSubTwoOneCaseMAPE}}{{{float(sub_21['mape_inc_cases']):.1f}}}",
        f"\\newcommand{{\\LagSubTwoOneDeathMAPE}}{{{float(sub_21['mape_inc_deaths']):.1f}}}",
        f"\\newcommand{{\\LagSubClampCaseMAPE}}{{{float(sub_clamp['mape_inc_cases']):.1f}}}",
        f"\\newcommand{{\\LagSubClampDeathMAPE}}{{{float(sub_clamp['mape_inc_deaths']):.1f}}}",
        f"\\newcommand{{\\LagSubErlangCaseMAPE}}{{{float(sub_erl['mape_inc_cases']):.1f}}}",
        f"\\newcommand{{\\LagSubErlangDeathMAPE}}{{{float(sub_erl['mape_inc_deaths']):.1f}}}",
        f"\\newcommand{{\\LagVerSevenCaseMAPE}}{{{float(ver_7['mape_inc_cases']):.1f}}}",
        f"\\newcommand{{\\LagVerSevenDeathMAPE}}{{{float(ver_7['mape_inc_deaths']):.1f}}}",
        f"\\newcommand{{\\LagVerTenCaseMAPE}}{{{float(ver_10['mape_inc_cases']):.1f}}}",
        f"\\newcommand{{\\LagVerTenDeathMAPE}}{{{float(ver_10['mape_inc_deaths']):.1f}}}",
        f"\\newcommand{{\\LagVerBaseCaseMAPE}}{{{float(ver_base['mape_inc_cases']):.1f}}}",
        f"\\newcommand{{\\LagVerBaseDeathMAPE}}{{{float(ver_base['mape_inc_deaths']):.1f}}}",
        f"\\newcommand{{\\LagVerTwoOneCaseMAPE}}{{{float(ver_21['mape_inc_cases']):.1f}}}",
        f"\\newcommand{{\\LagVerTwoOneDeathMAPE}}{{{float(ver_21['mape_inc_deaths']):.1f}}}",
        f"\\newcommand{{\\LagVerClampCaseMAPE}}{{{float(ver_clamp['mape_inc_cases']):.1f}}}",
        f"\\newcommand{{\\LagVerClampDeathMAPE}}{{{float(ver_clamp['mape_inc_deaths']):.1f}}}",
        f"\\newcommand{{\\LagVerErlangCaseMAPE}}{{{float(ver_erl['mape_inc_cases']):.1f}}}",
        f"\\newcommand{{\\LagVerErlangDeathMAPE}}{{{float(ver_erl['mape_inc_deaths']):.1f}}}",
        f"\\newcommand{{\\RecoveryLagSubmittedRows}}{{{sub_rows}}}",
        f"\\newcommand{{\\RecoveryLagVerifiedRows}}{{{ver_rows}}}",
        "",
    ]
    return "\n".join(lines)


def plot_recovery_lag_sensitivity(
    df: pd.DataFrame,
    verified_trajectories: dict[str, pd.DataFrame],
    out_path: Path = FIG_PATH,
) -> None:
    """Render 2x2 Supplementary Fig. S7 comparing parameters and forecast errors."""
    out_path.parent.mkdir(parents=True, exist_ok=True)

    styles = [
        ("fixed_7d", r"$L = 7$ d", "#0EA5E9", "-", 1.7),
        ("fixed_10d", r"$L = 10$ d", "#10B981", "-", 1.7),
        ("fixed_14d_baseline", r"$L = 14$ d (baseline)", "#1D4ED8", "-", 2.3),
        ("fixed_21d", r"$L = 21$ d", "#F59E0B", "-", 1.7),
        ("erlang4_14d", r"Erlang-4 (mean 14 d)", "#DC2626", "--", 2.0),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.5))
    fig.suptitle(
        "Recovery-Lag & Distributed-Delay Sensitivity Across Verified and Submitted OWID Regimes",
        fontsize=14.5,
        fontweight="bold",
        y=0.98,
    )

    ax_i, ax_a = axes[0, 0], axes[0, 1]
    ax_r0, ax_bar = axes[1, 0], axes[1, 1]

    for key, label, color, ls, lw in styles:
        traj = verified_trajectories[key]
        dates = traj.index
        i_smooth = traj["I"].rolling(7).mean() / 1e6
        alpha_smooth = traj["alpha"].rolling(14).mean()
        r0_smooth = traj["R0"].rolling(14).mean()

        ax_i.plot(dates, i_smooth, color=color, linestyle=ls, linewidth=lw, label=label)
        ax_a.plot(dates, alpha_smooth, color=color, linestyle=ls, linewidth=lw, label=label)
        ax_r0.plot(dates, r0_smooth, color=color, linestyle=ls, linewidth=lw, label=label)

    ax_i.set_title(r"(a) Delay-Reconstructed Prevalence $\hat{I}(t)$ (Verified Daily)", fontsize=11.5, fontweight="bold")
    ax_i.set_ylabel(r"Reconstructed $\hat{I}(t)$ (millions)", fontsize=10.5)
    ax_i.grid(True, alpha=0.3)
    ax_i.legend(loc="upper left", fontsize=8.5, ncol=2)

    ax_a.set_title(r"(b) Estimated Transmission Rate $\alpha(t)$ (14-Day Trailing MA)", fontsize=11.5, fontweight="bold")
    ax_a.set_ylabel(r"$\alpha(t)$ ($\mathrm{day}^{-1}$)", fontsize=10.5)
    ax_a.set_ylim(0.0, 0.35)
    ax_a.grid(True, alpha=0.3)
    ax_a.legend(loc="upper right", fontsize=8.5, ncol=2)

    ax_r0.set_title(r"(c) Effective Ratio $R_0(t)$ Near-Invariance (14-Day Trailing MA)", fontsize=11.5, fontweight="bold")
    ax_r0.set_ylabel(r"$R_0(t) = \alpha(t) / (\beta(t) + \gamma(t))$", fontsize=10.5)
    ax_r0.axhline(1.0, color="#111827", linestyle=":", linewidth=1.4, label=r"$R_0 = 1$")
    ax_r0.set_ylim(0.5, 2.6)
    ax_r0.grid(True, alpha=0.3)
    ax_r0.legend(loc="upper right", fontsize=8.5, ncol=2)

    for ax in (ax_i, ax_a, ax_r0):
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
        ax.tick_params(axis="x", rotation=30, labelsize=9)
        ax.margins(x=0.01)

    spec_order = [
        ("fixed_7d", "L=7d"),
        ("fixed_10d", "L=10d"),
        ("fixed_14d_baseline", "L=14d\n(base)"),
        ("fixed_21d", "L=21d"),
        ("fixed_14d_clamped", "L=14d\n(R+>=0)"),
        ("erlang4_14d", "Erlang-4\n(14d)"),
    ]
    sub_map = df[df["regime"] == "submitted_daily"].set_index("spec_key")
    ver_map = df[df["regime"] == "verified_daily"].set_index("spec_key")

    x = np.arange(len(spec_order))
    w = 0.20
    ax_bar.bar(
        x - 1.5 * w,
        [float(sub_map.loc[k, "mape_inc_cases"]) for k, _ in spec_order],
        width=w,
        color="#2563EB",
        label="Submitted Cases",
    )
    ax_bar.bar(
        x - 0.5 * w,
        [float(sub_map.loc[k, "mape_inc_deaths"]) for k, _ in spec_order],
        width=w,
        color="#93C5FD",
        label="Submitted Deaths",
    )
    ax_bar.bar(
        x + 0.5 * w,
        [float(ver_map.loc[k, "mape_inc_cases"]) for k, _ in spec_order],
        width=w,
        color="#DC2626",
        label="Verified Cases",
    )
    ax_bar.bar(
        x + 1.5 * w,
        [float(ver_map.loc[k, "mape_inc_deaths"]) for k, _ in spec_order],
        width=w,
        color="#FCA5A5",
        label="Verified Deaths",
    )
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels([lbl for _, lbl in spec_order], fontsize=9)
    ax_bar.set_ylabel("12-Step Incident MAPE (%)", fontsize=10.5)
    ax_bar.set_title("(d) 12-Step Incident Forecast MAPE Across Both Regimes", fontsize=11.5, fontweight="bold")
    ax_bar.grid(True, axis="y", alpha=0.3)
    ax_bar.legend(loc="upper left", fontsize=8.2, ncol=2)

    plt.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()


def main() -> None:
    SENS_DIR.mkdir(parents=True, exist_ok=True)
    LATEX_PATH.parent.mkdir(parents=True, exist_ok=True)

    df, verified_trajectories, erlang_kernel = run_sensitivity_study()
    df.to_csv(CSV_PATH, index=False)
    print(f"Saved {CSV_PATH.relative_to(REPO_ROOT)} ({len(df)} rows)")

    tex_content = render_recovery_lag_latex(df, erlang_kernel=erlang_kernel)
    LATEX_PATH.write_text(tex_content, encoding="utf-8")
    print(f"Saved {LATEX_PATH.relative_to(REPO_ROOT)}")

    plot_recovery_lag_sensitivity(df, verified_trajectories, FIG_PATH)
    print(f"Saved {FIG_PATH.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()

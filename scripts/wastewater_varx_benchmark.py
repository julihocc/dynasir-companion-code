#!/usr/bin/env python
"""Empirical CDC NWSS wastewater VARX evaluation on the US weekly panel (#54).

Evaluates Stabilized DynaSIR with and without the frozen weekly CDC NWSS
SARS-CoV-2 wastewater percentile covariate across the 32 held-out United States
weekly origins (2022-08-28 to 2023-04-02, H = 4 weeks), selecting the L2
exogenous ridge penalty strictly on the 31 validation origins (2022-01-09 to
2022-08-21) and reporting both full-period and wave-inflection performance.
"""

from __future__ import annotations

import os

for _env_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_env_var, "1")

import argparse
import sys
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import rolling_origin_benchmark as rob
from dynasir.analysis.intervals import conformal_pid_calibrate, nest_central_intervals, weighted_interval_score
from dynasir.models.constrained import (
    ConstrainedSIRDModel,
    Stage1Config,
    Stage2Config,
    UncertaintyConfig,
    make_erlang_kernel,
)
from frozen_nwss_loader import load_frozen_nwss_weekly
from frozen_owid_loader import load_frozen_owid

OUT_DIR = REPO_ROOT / "paper" / "companion_figures" / "wastewater"
LATEX_PATH = REPO_ROOT / "paper" / "generated" / "wastewater_varx_metrics.tex"
QUANTILE_LEVELS = (0.025, 0.10, 0.25, 0.50, 0.75, 0.90, 0.975)
INTERVAL_ALPHAS = (0.05, 0.20, 0.50)


def _smape(y_obs: np.ndarray, y_pred: np.ndarray) -> float:
    denom = np.abs(y_obs) + np.abs(y_pred)
    return float(np.mean(np.where(denom == 0.0, 0.0, 200.0 * np.abs(y_obs - y_pred) / denom)))


def run_wastewater_benchmark() -> Dict[str, pd.DataFrame]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    usa_weekly = load_frozen_owid(
        iso_code="USA",
        cadence="weekly_2020_2026",
        end_date="2023-04-30",
        verify=True,
    )
    nwss = load_frozen_nwss_weekly(verify_hash=True)
    exog = nwss["ww_percentile"].reindex(usa_weekly.index).ffill().fillna(0.0)

    panel_base = pd.read_csv(
        REPO_ROOT / "paper" / "companion_figures" / "panel" / "panel_base_forecasts.csv"
    )
    usa_base = panel_base[
        (panel_base["cadence"] == "covid_usa") & (panel_base["outcome"] == "cases")
    ].copy()
    origins = (
        usa_base[["split", "origin_idx", "t_stop"]]
        .drop_duplicates()
        .sort_values(["split", "origin_idx"])
    )

    s1_cfg = Stage1Config(
        hampel_window=4,
        weekday_adjust=False,
        recovery_kernel=tuple(make_erlang_kernel(2.0, 4).tolist()),
        death_kernel=tuple(make_erlang_kernel(2.5, 4).tolist()),
        waning_rate=0.014,
    )

    # Validation selection of exog_l2_penalty on validation split only
    best_penalty = 2.0
    best_val_smape = float("inf")
    val_origins = origins[origins["split"] == "val"]
    for pen in (0.5, 2.0, 8.0, 32.0):
        s2_cfg = Stage2Config(mode="damped_bvar", exog_l2_penalty=pen)
        errs = []
        for _, orow in val_origins.iterrows():
            t0 = str(orow["t_stop"])
            oidx = int(orow["origin_idx"])
            m = ConstrainedSIRDModel(
                usa_weekly,
                window=1,
                frequency="W-SUN",
                recovery_lag=2,
                max_lag=3,
                stop=t0,
                stage1_config=s1_cfg,
                stage2_config=s2_cfg,
                exog=exog,
            ).fit()
            fc = m.forecast(4)
            y_obs = usa_base[
                (usa_base["split"] == "val") & (usa_base["origin_idx"] == oidx)
            ].sort_values("horizon_step")["y_obs"].to_numpy(dtype=float)
            errs.append(_smape(y_obs, fc["new_cases"].to_numpy(dtype=float)))
        mean_val = float(np.mean(errs))
        if mean_val < best_val_smape:
            best_val_smape = mean_val
            best_penalty = pen

    # Evaluate clinical-only vs wastewater VARX across all origins (for causal PID + test scoring)
    rows = []
    for variant, use_exog in (("clinical_only", False), ("wastewater_varx", True)):
        s2_cfg = Stage2Config(mode="damped_bvar", exog_l2_penalty=best_penalty)
        u_cfg = UncertaintyConfig(enabled=True, n_bootstrap=20)
        for _, orow in origins.iterrows():
            split = str(orow["split"])
            oidx = int(orow["origin_idx"])
            t0 = str(orow["t_stop"])
            m = ConstrainedSIRDModel(
                usa_weekly,
                window=1,
                frequency="W-SUN",
                recovery_lag=2,
                max_lag=3,
                stop=t0,
                stage1_config=s1_cfg,
                stage2_config=s2_cfg,
                uncertainty_config=u_cfg,
                exog=exog if use_exog else None,
            ).fit()
            pt = m.forecast(4)
            paths = m.simulate(4, n_paths=200, seed=54000 + oidx)
            q_df = paths.quantiles("new_cases", levels=QUANTILE_LEVELS)
            sub_b = usa_base[
                (usa_base["split"] == split) & (usa_base["origin_idx"] == oidx)
            ].sort_values("horizon_step")

            # Measure inflection magnitude at origin from trailing 2-week acceleration <= t0
            inc_hist = usa_weekly.loc[: pd.Timestamp(t0), "C"].diff().dropna()
            accel = abs(float(inc_hist.iloc[-1] - 2.0 * inc_hist.iloc[-2] + inc_hist.iloc[-3])) if len(inc_hist) >= 4 else 0.0

            for h_i in range(4):
                rows.append(
                    {
                        "variant": variant,
                        "split": split,
                        "origin_idx": oidx,
                        "t_stop": t0,
                        "horizon_step": h_i + 1,
                        "target_date": str(sub_b.iloc[h_i]["target_date"]),
                        "y_obs": float(sub_b.iloc[h_i]["y_obs"]),
                        "point": float(pt.iloc[h_i]["new_cases"]),
                        "accel": accel,
                        "q025": float(q_df.iloc[h_i][0.025]),
                        "q100": float(q_df.iloc[h_i][0.10]),
                        "q250": float(q_df.iloc[h_i][0.25]),
                        "q500": float(q_df.iloc[h_i][0.50]),
                        "q750": float(q_df.iloc[h_i][0.75]),
                        "q900": float(q_df.iloc[h_i][0.90]),
                        "q975": float(q_df.iloc[h_i][0.975]),
                    }
                )

    raw_df = pd.DataFrame(rows)
    cal_records = []
    for variant, v_grp in raw_df.groupby("variant", sort=True):
        for h_step, grp in v_grp.groupby("horizon_step", sort=True):
            grp = grp.sort_values("t_stop").reset_index(drop=True)
            bounds = {}
            for alpha, lo_c, hi_c in ((0.05, "q025", "q975"), (0.20, "q100", "q900"), (0.50, "q250", "q750")):
                bounds[alpha] = conformal_pid_calibrate(
                    grp[lo_c].to_numpy(),
                    grp[hi_c].to_numpy(),
                    grp["y_obs"].to_numpy(),
                    grp["t_stop"].to_numpy(),
                    grp["target_date"].to_numpy(),
                    alpha=alpha,
                )
            for i in range(len(grp)):
                if grp.loc[i, "split"] != "test":
                    continue
                med = float(grp.loc[i, "q500"])
                y_v = float(grp.loc[i, "y_obs"])
                nested = nest_central_intervals(med, {a: (bounds[a][0][i], bounds[a][1][i]) for a in INTERVAL_ALPHAS})
                wis_log = float(
                    weighted_interval_score(
                        np.log1p(max(med, 0.0)),
                        {a: (np.log1p(max(nested[a][0], 0.0)), np.log1p(max(nested[a][1], 0.0))) for a in INTERVAL_ALPHAS},
                        np.log1p(max(y_v, 0.0)),
                    )
                )
                cal_records.append(
                    {
                        "variant": variant,
                        "origin_idx": int(grp.loc[i, "origin_idx"]),
                        "horizon_step": int(h_step),
                        "y_obs": y_v,
                        "point": float(grp.loc[i, "point"]),
                        "accel": float(grp.loc[i, "accel"]),
                        "cov95": 1.0 if nested[0.05][0] <= y_v <= nested[0.05][1] else 0.0,
                        "wis_log": wis_log,
                    }
                )

    test_df = pd.DataFrame(cal_records)
    # Top quartile of test-origin acceleration = wave-inflection origins
    q75_acc = float(test_df.groupby("origin_idx")["accel"].first().quantile(0.75))

    summary_rows = []
    for variant, grp in test_df.groupby("variant", sort=True):
        by_orig = grp.groupby("origin_idx", as_index=False).apply(
            lambda g: pd.Series(
                {
                    "smape": _smape(g["y_obs"].to_numpy(), g["point"].to_numpy()),
                    "mae": float(np.mean(np.abs(g["y_obs"].to_numpy() - g["point"].to_numpy()))),
                    "wis_log": float(g["wis_log"].mean()),
                    "cov95": 100.0 * float(g["cov95"].mean()),
                    "accel": float(g["accel"].iloc[0]),
                }
            ),
            include_groups=False,
        )
        inflect = by_orig[by_orig["accel"] >= q75_acc]
        summary_rows.append(
            {
                "variant": variant,
                "best_penalty": best_penalty,
                "full_smape": float(by_orig["smape"].mean()),
                "full_mae": float(by_orig["mae"].mean()),
                "full_wis_log": float(by_orig["wis_log"].mean()),
                "full_cov95": float(by_orig["cov95"].mean()),
                "inflect_smape": float(inflect["smape"].mean()),
                "inflect_wis_log": float(inflect["wis_log"].mean()),
            }
        )
    sum_df = pd.DataFrame(summary_rows)
    test_df.to_csv(OUT_DIR / "wastewater_varx_per_step.csv", index=False)
    sum_df.to_csv(OUT_DIR / "wastewater_varx_summary.csv", index=False)
    return {"summary": sum_df, "test": test_df}


def render_latex(tables: Dict[str, pd.DataFrame]) -> None:
    sum_df = tables["summary"]
    clin = sum_df[sum_df["variant"] == "clinical_only"].iloc[0]
    ww = sum_df[sum_df["variant"] == "wastewater_varx"].iloc[0]
    rows_tex = "\n".join(
        [
            f"Clinical-only (Stabilized v1.2.0) & {clin['full_smape']:.1f} & {clin['full_mae']:,.0f} & {clin['full_wis_log']:.3f} & {clin['full_cov95']:.1f} & {clin['inflect_smape']:.1f} \\\\",
            f"CDC NWSS Wastewater VARX & {ww['full_smape']:.1f} & {ww['full_mae']:,.0f} & {ww['full_wis_log']:.3f} & {ww['full_cov95']:.1f} & {ww['inflect_smape']:.1f} \\\\",
        ]
    )
    macros = [
        "% Auto-generated by src/scripts/wastewater_varx_benchmark.py; do not edit manually.",
        f"\\newcommand{{\\VarxBestPenalty}}{{{ww['best_penalty']:.1f}}}",
        f"\\newcommand{{\\VarxClinFullSmape}}{{{clin['full_smape']:.1f}}}",
        f"\\newcommand{{\\VarxWwFullSmape}}{{{ww['full_smape']:.1f}}}",
        f"\\newcommand{{\\VarxClinFullWis}}{{{clin['full_wis_log']:.3f}}}",
        f"\\newcommand{{\\VarxWwFullWis}}{{{ww['full_wis_log']:.3f}}}",
        f"\\newcommand{{\\VarxClinInflectSmape}}{{{clin['inflect_smape']:.1f}}}",
        f"\\newcommand{{\\VarxWwInflectSmape}}{{{ww['inflect_smape']:.1f}}}",
        f"\\newcommand{{\\VarxComparisonTableRows}}{{{rows_tex}}}",
    ]
    LATEX_PATH.write_text("\n".join(macros) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("all", "render"), default="all")
    args = parser.parse_args()
    if args.stage == "all":
        tables = run_wastewater_benchmark()
    else:
        tables = {
            "summary": pd.read_csv(OUT_DIR / "wastewater_varx_summary.csv"),
            "test": pd.read_csv(OUT_DIR / "wastewater_varx_per_step.csv"),
        }
    render_latex(tables)
    print(f"Wrote {LATEX_PATH}")


if __name__ == "__main__":
    main()

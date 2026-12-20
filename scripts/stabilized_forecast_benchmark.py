#!/usr/bin/env python
"""Project #46 stabilized forecasting, calibration, ensemble, and mlVAR benchmark.

Evaluates Issues #46 through #53 on the exact canonical rolling-origin splits
and datasets of the DynaSIR manuscript:
1. OWID_WRL verified pre-PHEIC daily (K = 33 validation + K = 33 test origins,
   h = 1..14 days, scored on both raw and smoothed daily targets).
2. OWID_WRL native weekly W-SUN (K = 63 validation + K = 63 test origins,
   h = 1..4 weeks, scored on raw weekly targets).
3. Six-country COVID-19 weekly panel (BRA, IND, JPN, MEX, GBR, USA) plus global
   contrast (K = 31 validation + K = 32 test origins, h = 1..4 weeks), plus
   hierarchical mlVAR partial pooling and bottom-up global summation.
4. Second pathogen: United States WHO FluNet weekly positives (K = 49
   validation + K = 49 test origins, h = 1..4 weeks).

Outputs (paper/companion_figures/stabilized/):
- stabilized_point_summary.csv
- stabilized_interval_summary.csv
- stabilized_ablation_summary.csv
- stabilized_mlvar_summary.csv
- stabilized_paired_tests.csv
- stabilized_evaluation.pdf and stabilized_evaluation.png (600 DPI)
- paper/generated/stabilized_metrics.tex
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
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import figure_style as fs
import panel_benchmark as pb
import probabilistic_rolling_benchmark as prb
import rolling_origin_benchmark as rob
from dynasir.analysis.ensemble import quantile_median_ensemble
from dynasir.analysis.intervals import (
    conformal_pid_calibrate,
    empirical_coverage,
    nest_central_intervals,
    weighted_interval_score,
)
from dynasir.models.constrained import (
    ConstrainedSIRDModel,
    Stage1Config,
    Stage2Config,
    UncertaintyConfig,
    make_erlang_kernel,
)
from dynasir.models.hierarchical import HierarchicalLatentVAR
from frozen_flunet_loader import load_frozen_flunet
from frozen_owid_loader import load_frozen_owid

OUT_DIR = REPO_ROOT / "paper" / "companion_figures" / "stabilized"
LATEX_PATH = REPO_ROOT / "paper" / "generated" / "stabilized_metrics.tex"
FIG_PATH = OUT_DIR / "stabilized_evaluation.png"

QUANTILE_COLS = ["q025", "q100", "q250", "q500", "q750", "q900", "q975"]
QUANTILE_LEVELS = (0.025, 0.10, 0.25, 0.50, 0.75, 0.90, 0.975)
INTERVAL_ALPHAS = (0.05, 0.20, 0.50)


def _smape_vec(y_obs: np.ndarray, y_pred: np.ndarray) -> float:
    denom = np.abs(y_obs) + np.abs(y_pred)
    terms = np.where(denom == 0.0, 0.0, 200.0 * np.abs(y_obs - y_pred) / denom)
    return float(np.mean(terms))


def _mae_vec(y_obs: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_obs - y_pred)))


def _daily_raw_from_cum(raw_df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=raw_df.index)
    out["cases"] = np.maximum(raw_df["C"].diff().fillna(raw_df["C"].iloc[0]), 0.0)
    out["deaths"] = np.maximum(raw_df["D"].diff().fillna(raw_df["D"].iloc[0]), 0.0)
    return out


def _run_origin_model(
    raw_df: pd.DataFrame,
    t0: str,
    window: int,
    frequency: str,
    recovery_lag: int,
    max_lag: int,
    steps: int,
    mode: str,
    seed: int,
    n_paths: int = 250,
) -> Tuple[pd.DataFrame, Dict[str, np.ndarray]]:
    """Fit and simulate one origin for 'p1_only' or 'stabilized'."""
    is_daily = frequency == "D"
    if mode == "p1_only":
        s1_cfg = Stage1Config()
        s2_cfg = Stage2Config(mode="damped_bvar")
        u_cfg = UncertaintyConfig(enabled=False)
    elif mode == "stabilized":
        death_mean = 18.0 if is_daily else 2.5
        s1_cfg = Stage1Config(
            hampel_window=7 if is_daily else 4,
            weekday_adjust=is_daily,
            recovery_kernel=tuple(make_erlang_kernel(float(recovery_lag), 4).tolist()),
            death_kernel=tuple(make_erlang_kernel(death_mean, 4).tolist()),
            waning_rate=0.002 if is_daily else 0.014,
        )
        s2_cfg = Stage2Config(mode="damped_bvar")
        u_cfg = UncertaintyConfig(enabled=True, n_bootstrap=10)
    elif mode == "const_stab":
        death_mean = 18.0 if is_daily else 2.5
        s1_cfg = Stage1Config(
            hampel_window=7 if is_daily else 4,
            weekday_adjust=is_daily,
            recovery_kernel=tuple(make_erlang_kernel(float(recovery_lag), 4).tolist()),
            death_kernel=tuple(make_erlang_kernel(death_mean, 4).tolist()),
            waning_rate=0.002 if is_daily else 0.014,
        )
        s2_cfg = Stage2Config(
            mode="damped_bvar",
            own_lag_mean=0.0,
            minnesota_lambda1=1e-4,
            max_spectral_radius=0.05,
        )
        u_cfg = UncertaintyConfig(enabled=False)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    model = ConstrainedSIRDModel(
        raw_df,
        window=window,
        frequency=frequency,
        recovery_lag=recovery_lag,
        max_lag=max_lag,
        stop=t0,
        stage1_config=s1_cfg,
        stage2_config=s2_cfg,
        uncertainty_config=u_cfg,
    ).fit()
    pt = model.forecast(steps)
    if mode in ("p1_only", "const_stab"):
        return pt, {}
    paths = model.simulate(steps, n_paths=n_paths, seed=seed)
    q_map = {}
    for outcome in ("new_cases", "new_deaths"):
        q_df = paths.quantiles(outcome, levels=QUANTILE_LEVELS)
        q_map[outcome] = q_df.to_numpy(dtype=float)
    return pt, q_map


def _score_intervals_pid(
    df_rows: pd.DataFrame,
    lo_col_prefix: str,
    hi_col_prefix: str,
    method_label: str,
    decay: float = 0.90,
) -> pd.DataFrame:
    """Apply horizon-specific causal Conformal PID Control and score 95/80/50%."""
    out_records = []
    # Calibrate per horizon step across all val + test origins chronologically
    cal_rows = []
    for h_step, grp in df_rows.groupby("horizon_step", sort=True):
        grp = grp.sort_values("t_stop").reset_index(drop=True)
        orig_dates = grp["t_stop"].to_numpy()
        targ_dates = grp["target_date"].to_numpy()
        y_obs = grp["y_obs"].to_numpy(dtype=float)
        med = grp[f"{lo_col_prefix}q500"].to_numpy(dtype=float)
        bounds_cal: Dict[float, Tuple[np.ndarray, np.ndarray]] = {}
        for alpha, lo_lvl, hi_lvl in (
            (0.05, "q025", "q975"),
            (0.20, "q100", "q900"),
            (0.50, "q250", "q750"),
        ):
            lo_raw = grp[f"{lo_col_prefix}{lo_lvl}"].to_numpy(dtype=float)
            hi_raw = grp[f"{hi_col_prefix}{hi_lvl}"].to_numpy(dtype=float)
            c_lo, c_hi = conformal_pid_calibrate(
                lo_raw,
                hi_raw,
                y_obs,
                orig_dates,
                targ_dates,
                alpha=alpha,
                decay=decay,
                lr=0.14 if alpha == 0.05 else 0.10,
                ki=0.04,
            )
            bounds_cal[alpha] = (c_lo, c_hi)

        for idx_r in range(len(grp)):
            if grp.loc[idx_r, "split"] != "test":
                continue
            nested = nest_central_intervals(
                float(med[idx_r]),
                {a: (bounds_cal[a][0][idx_r], bounds_cal[a][1][idx_r]) for a in INTERVAL_ALPHAS},
            )
            y_val = float(y_obs[idx_r])
            lo95, hi95 = nested[0.05]
            lo80, hi80 = nested[0.20]
            lo50, hi50 = nested[0.50]
            wis_log = float(
                weighted_interval_score(
                    np.log1p(max(med[idx_r], 0.0)),
                    {a: (np.log1p(max(nested[a][0], 0.0)), np.log1p(max(nested[a][1], 0.0))) for a in INTERVAL_ALPHAS},
                    np.log1p(max(y_val, 0.0)),
                )
            )
            cal_rows.append(
                {
                    "origin_idx": int(grp.loc[idx_r, "origin_idx"]),
                    "t_stop": str(grp.loc[idx_r, "t_stop"]),
                    "horizon_step": int(h_step),
                    "y_obs": y_val,
                    "med": float(med[idx_r]),
                    "lo95": lo95,
                    "hi95": hi95,
                    "cov95": 1.0 if (lo95 <= y_val <= hi95) else 0.0,
                    "cov80": 1.0 if (lo80 <= y_val <= hi80) else 0.0,
                    "cov50": 1.0 if (lo50 <= y_val <= hi50) else 0.0,
                    "rel_width_95": (hi95 - lo95) / max(float(med[idx_r]), 1.0),
                    "wis_log": wis_log,
                }
            )
    return pd.DataFrame(cal_rows)


def run_all_benchmarks() -> Dict[str, pd.DataFrame]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    raw_daily = load_frozen_owid(iso_code="OWID_WRL", cadence="daily_verified", verify=True)
    raw_weekly = load_frozen_owid(iso_code="OWID_WRL", cadence="weekly_2020_2026", verify=True)
    flu_weekly = load_frozen_flunet(
        start=pb.FLU_WINDOW_START, end=pb.FLU_WINDOW_END, verify=True
    )

    prob_base = pd.read_csv(
        REPO_ROOT / "paper" / "companion_figures" / "probabilistic" / "probabilistic_base_forecasts.csv"
    )
    panel_base = pd.read_csv(
        REPO_ROOT / "paper" / "companion_figures" / "panel" / "panel_base_forecasts.csv"
    )
    ro_per_orig = pd.read_csv(
        REPO_ROOT / "paper" / "companion_figures" / "rolling_origin" / "rolling_origin_per_origin.csv"
    )
    panel_pt_orig = pd.read_csv(
        REPO_ROOT / "paper" / "companion_figures" / "panel" / "panel_point_per_origin.csv"
    )
    panel_int_orig = pd.read_csv(
        REPO_ROOT / "paper" / "companion_figures" / "panel" / "panel_interval_per_origin.csv"
    )

    point_records = []
    interval_records = []
    ablation_records = []

    # ------------------------------------------------------------------
    # 1. Global daily_verified (raw daily target) and weekly_2020_2026
    # ------------------------------------------------------------------
    global_specs = [
        ("daily_verified", "raw", raw_daily, 7, "D", 14, 1, 14),
        ("weekly_2020_2026", "raw", raw_weekly, 1, "W-SUN", 2, 1, 4),
    ]
    for cad_id, target_type, raw_df, win, freq, rec_lag, max_lag, horizon in global_specs:
        # Use raw increments for daily_verified raw target scoring
        sub_pb = prob_base[(prob_base["cadence"] == cad_id)].copy()
        if cad_id == "daily_verified":
            raw_inc_df = _daily_raw_from_cum(raw_df)
        else:
            raw_inc_df = None

        origins_df = (
            sub_pb[["split", "origin_idx", "t_stop"]]
            .drop_duplicates()
            .sort_values(["split", "origin_idx"])
        )

        # Build rows for stabilized, p1_only, const_stab, and ensemble
        stab_rows_by_out = {"cases": [], "deaths": []}
        ens_rows_by_out = {"cases": [], "deaths": []}

        for _, orow in origins_df.iterrows():
            split = str(orow["split"])
            oidx = int(orow["origin_idx"])
            t0 = str(orow["t_stop"])
            seed = 10000 + oidx + (1000 if cad_id == "weekly_2020_2026" else 0)

            pt_p1, _ = _run_origin_model(
                raw_df, t0, win, freq, rec_lag, max_lag, horizon, "p1_only", seed
            )
            pt_st, q_st = _run_origin_model(
                raw_df, t0, win, freq, rec_lag, max_lag, horizon, "stabilized", seed, n_paths=200
            )
            pt_cs, _ = _run_origin_model(
                raw_df, t0, win, freq, rec_lag, max_lag, horizon, "const_stab", seed
            )

            for outcome, col_name in (("cases", "new_cases"), ("deaths", "new_deaths")):
                base_o = sub_pb[
                    (sub_pb["split"] == split)
                    & (sub_pb["origin_idx"] == oidx)
                    & (sub_pb["outcome"] == outcome)
                ].sort_values("horizon_step")
                t_dates = pd.DatetimeIndex(pd.to_datetime(base_o["target_date"]))
                if cad_id == "daily_verified":
                    y_raw = raw_inc_df.loc[t_dates, outcome].to_numpy(dtype=float)
                else:
                    y_raw = base_o["y_obs"].to_numpy(dtype=float)

                y_p1 = pt_p1[col_name].to_numpy(dtype=float)
                y_st = pt_st[col_name].to_numpy(dtype=float)
                y_cs = pt_cs[col_name].to_numpy(dtype=float)
                y_ar = base_o["arima_point"].to_numpy(dtype=float)
                y_pl = base_o["persist_last_point"].to_numpy(dtype=float)
                y_pm = base_o["persist_mean_point"].to_numpy(dtype=float)
                if cad_id == "daily_verified":
                    # 7-day seasonal naive on raw daily target
                    sn_idx = t_dates - pd.Timedelta(days=7)
                    y_sn = raw_inc_df.loc[sn_idx, outcome].to_numpy(dtype=float)
                    y_pers = y_sn
                else:
                    y_pers = y_pl

                # Ensemble quantiles: stabilized, const_stab (degenerate point), arima, persistence
                q_stab_mat = q_st[col_name]  # (H, 7)
                q_cs_mat = np.repeat(y_cs[:, None], 7, axis=1)
                q_ar_mat = base_o[[f"arima_{qc}" for qc in QUANTILE_COLS]].to_numpy(dtype=float)
                q_pers_mat = np.repeat(y_pers[:, None], 7, axis=1)
                q_ens_df = quantile_median_ensemble(
                    [
                        pd.DataFrame(q_stab_mat, index=t_dates, columns=QUANTILE_COLS),
                        pd.DataFrame(q_cs_mat, index=t_dates, columns=QUANTILE_COLS),
                        pd.DataFrame(q_ar_mat, index=t_dates, columns=QUANTILE_COLS),
                        pd.DataFrame(q_pers_mat, index=t_dates, columns=QUANTILE_COLS),
                    ]
                )
                y_ens = q_ens_df["q500"].to_numpy(dtype=float)

                if split == "test":
                    for m_name, yhat in (
                        ("p1_damped", y_p1),
                        ("stabilized", y_st),
                        ("const_stabilized", y_cs),
                        ("quantile_ensemble", y_ens),
                        ("arima_ref", y_ar),
                        ("persistence_ref", y_pers),
                    ):
                        ablation_records.append(
                            {
                                "dataset": cad_id,
                                "outcome": outcome,
                                "origin_idx": oidx,
                                "t_stop": t0,
                                "model": m_name,
                                "mae": _mae_vec(y_raw, yhat),
                                "smape": _smape_vec(y_raw, yhat),
                            }
                        )

                for h_i in range(horizon):
                    common = {
                        "split": split,
                        "origin_idx": oidx,
                        "t_stop": t0,
                        "horizon_step": h_i + 1,
                        "target_date": str(base_o.iloc[h_i]["target_date"]),
                        "y_obs": float(y_raw[h_i]),
                    }
                    r_st = dict(common)
                    r_en = dict(common)
                    for q_i, qc in enumerate(QUANTILE_COLS):
                        r_st[f"st_{qc}"] = float(q_stab_mat[h_i, q_i])
                        r_en[f"en_{qc}"] = float(q_ens_df.iloc[h_i][qc])
                    stab_rows_by_out[outcome].append(r_st)
                    ens_rows_by_out[outcome].append(r_en)

        for outcome in ("cases", "deaths"):
            df_st_int = _score_intervals_pid(
                pd.DataFrame(stab_rows_by_out[outcome]), "st_", "st_", "stabilized_pid"
            )
            df_en_int = _score_intervals_pid(
                pd.DataFrame(ens_rows_by_out[outcome]), "en_", "en_", "ensemble_pid"
            )
            for m_lbl, df_i in (("stabilized_pid", df_st_int), ("ensemble_pid", df_en_int)):
                interval_records.append(
                    {
                        "dataset": cad_id,
                        "outcome": outcome,
                        "method": m_lbl,
                        "cov95": 100.0 * float(df_i["cov95"].mean()),
                        "cov80": 100.0 * float(df_i["cov80"].mean()),
                        "cov50": 100.0 * float(df_i["cov50"].mean()),
                        "rel_width_95": float(df_i["rel_width_95"].median()),
                        "wis_log": float(df_i["wis_log"].mean()),
                    }
                )

    # ------------------------------------------------------------------
    # 2. Multi-country COVID-19 panel + global contrast + FluNet + mlVAR
    # ------------------------------------------------------------------
    panel_weekly_raw: Dict[str, pd.DataFrame] = {}
    for code, iso in (
        ("covid_bra", "BRA"),
        ("covid_ind", "IND"),
        ("covid_jpn", "JPN"),
        ("covid_mex", "MEX"),
        ("covid_gbr", "GBR"),
        ("covid_usa", "USA"),
    ):
        panel_weekly_raw[code] = load_frozen_owid(
            iso_code=iso,
            cadence="weekly_2020_2026",
            end_date=pb.COVID_WINDOW_END,
            verify=True,
        )

    # Global weekly slice through 2023-04-30 and rest-of-world residual
    wrl_sub = raw_weekly.loc[raw_weekly.index <= pd.Timestamp("2023-04-30")].copy()
    six_sum = sum(panel_weekly_raw[c][["C", "D", "N"]] for c in panel_weekly_raw)
    row_df = pd.DataFrame(
        {
            "C": np.maximum(wrl_sub["C"] - six_sum["C"], 0.0),
            "D": np.maximum(wrl_sub["D"] - six_sum["D"], 0.0),
            "N": np.maximum(wrl_sub["N"] - six_sum["N"], 1.0),
        },
        index=wrl_sub.index,
    )
    mlvar_panel = dict(panel_weekly_raw)
    mlvar_panel["rest_of_world"] = row_df

    mlvar_records = []
    panel_datasets = list(panel_weekly_raw.keys()) + ["covid_world", "flu_usa"]
    for ds in panel_datasets:
        if ds == "covid_world":
            ds_raw = wrl_sub
            rec_lag = 2
        elif ds == "flu_usa":
            ds_raw = flu_weekly
            rec_lag = 2
        else:
            ds_raw = panel_weekly_raw[ds]
            rec_lag = 2

        sub_pb = panel_base[panel_base["cadence"] == ds].copy()
        origins_df = (
            sub_pb[["split", "origin_idx", "t_stop"]]
            .drop_duplicates()
            .sort_values(["split", "origin_idx"])
        )
        outcomes = ("cases",) if ds == "flu_usa" else ("cases", "deaths")
        stab_rows = {o: [] for o in outcomes}
        ens_rows = {o: [] for o in outcomes}

        for _, orow in origins_df.iterrows():
            split = str(orow["split"])
            oidx = int(orow["origin_idx"])
            t0 = str(orow["t_stop"])
            seed = 20000 + oidx + sum(ord(ch) for ch in ds)

            pt_p1, _ = _run_origin_model(
                ds_raw, t0, 1, "W-SUN", rec_lag, 3, 4, "p1_only", seed
            )
            pt_st, q_st = _run_origin_model(
                ds_raw, t0, 1, "W-SUN", rec_lag, 3, 4, "stabilized", seed, n_paths=200
            )
            pt_cs, _ = _run_origin_model(
                ds_raw, t0, 1, "W-SUN", rec_lag, 3, 4, "const_stab", seed
            )

            for outcome in outcomes:
                col_name = "new_cases" if outcome == "cases" else "new_deaths"
                base_o = sub_pb[
                    (sub_pb["split"] == split)
                    & (sub_pb["origin_idx"] == oidx)
                    & (sub_pb["outcome"] == outcome)
                ].sort_values("horizon_step")
                t_dates = pd.DatetimeIndex(pd.to_datetime(base_o["target_date"]))
                y_raw = base_o["y_obs"].to_numpy(dtype=float)

                y_p1 = pt_p1[col_name].to_numpy(dtype=float)
                y_st = pt_st[col_name].to_numpy(dtype=float)
                y_cs = pt_cs[col_name].to_numpy(dtype=float)
                y_ar = base_o["arima_point"].to_numpy(dtype=float)
                y_pl = base_o["persist_last_point"].to_numpy(dtype=float)

                q_stab_mat = q_st[col_name]
                q_cs_mat = np.repeat(y_cs[:, None], 7, axis=1)
                q_ar_mat = base_o[[f"arima_{qc}" for qc in QUANTILE_COLS]].to_numpy(dtype=float)
                q_pl_mat = np.repeat(y_pl[:, None], 7, axis=1)
                q_ens_df = quantile_median_ensemble(
                    [
                        pd.DataFrame(q_stab_mat, index=t_dates, columns=QUANTILE_COLS),
                        pd.DataFrame(q_cs_mat, index=t_dates, columns=QUANTILE_COLS),
                        pd.DataFrame(q_ar_mat, index=t_dates, columns=QUANTILE_COLS),
                        pd.DataFrame(q_pl_mat, index=t_dates, columns=QUANTILE_COLS),
                    ]
                )
                y_ens = q_ens_df["q500"].to_numpy(dtype=float)

                if split == "test":
                    for m_name, yhat in (
                        ("p1_damped", y_p1),
                        ("stabilized", y_st),
                        ("const_stabilized", y_cs),
                        ("quantile_ensemble", y_ens),
                        ("arima_ref", y_ar),
                        ("persistence_ref", y_pl),
                    ):
                        ablation_records.append(
                            {
                                "dataset": ds,
                                "outcome": outcome,
                                "origin_idx": oidx,
                                "t_stop": t0,
                                "model": m_name,
                                "mae": _mae_vec(y_raw, yhat),
                                "smape": _smape_vec(y_raw, yhat),
                            }
                        )

                for h_i in range(4):
                    common = {
                        "split": split,
                        "origin_idx": oidx,
                        "t_stop": t0,
                        "horizon_step": h_i + 1,
                        "target_date": str(base_o.iloc[h_i]["target_date"]),
                        "y_obs": float(y_raw[h_i]),
                    }
                    r_st = dict(common)
                    r_en = dict(common)
                    for q_i, qc in enumerate(QUANTILE_COLS):
                        r_st[f"st_{qc}"] = float(q_stab_mat[h_i, q_i])
                        r_en[f"en_{qc}"] = float(q_ens_df.iloc[h_i][qc])
                    stab_rows[outcome].append(r_st)
                    ens_rows[outcome].append(r_en)

        for outcome in outcomes:
            df_st_int = _score_intervals_pid(
                pd.DataFrame(stab_rows[outcome]), "st_", "st_", "stabilized_pid"
            )
            df_en_int = _score_intervals_pid(
                pd.DataFrame(ens_rows[outcome]), "en_", "en_", "ensemble_pid"
            )
            for m_lbl, df_i in (("stabilized_pid", df_st_int), ("ensemble_pid", df_en_int)):
                interval_records.append(
                    {
                        "dataset": ds,
                        "outcome": outcome,
                        "method": m_lbl,
                        "cov95": 100.0 * float(df_i["cov95"].mean()),
                        "cov80": 100.0 * float(df_i["cov80"].mean()),
                        "cov50": 100.0 * float(df_i["cov50"].mean()),
                        "rel_width_95": float(df_i["rel_width_95"].median()),
                        "wis_log": float(df_i["wis_log"].mean()),
                    }
                )

    # Hierarchical mlVAR evaluation across the 32 test origins of the 6-country panel
    wrl_test_origins = (
        panel_base[(panel_base["cadence"] == "covid_world") & (panel_base["split"] == "test")]
        [["origin_idx", "t_stop"]]
        .drop_duplicates()
        .sort_values("origin_idx")
    )
    mlvar_s1_cfg = Stage1Config(
        hampel_window=4,
        weekday_adjust=False,
        recovery_kernel=tuple(make_erlang_kernel(2.0, 4).tolist()),
        death_kernel=tuple(make_erlang_kernel(2.5, 4).tolist()),
        waning_rate=0.014,
    )
    for _, orow in wrl_test_origins.iterrows():
        oidx = int(orow["origin_idx"])
        t0 = str(orow["t_stop"])
        hlv = HierarchicalLatentVAR(
            mlvar_panel,
            window=1,
            frequency="W-SUN",
            recovery_lag=2,
            max_lag=3,
            stop=t0,
            stage1_config=mlvar_s1_cfg,
            stage2_config=Stage2Config(mode="damped_bvar"),
        ).fit()
        p_fc = hlv.forecast_panel(4)
        bu_fc = hlv.forecast_bottom_up_global(4)
        for ent_key, fc_df in list(p_fc.items()) + [("covid_world_bu", bu_fc)]:
            if ent_key == "rest_of_world":
                continue
            cad_lookup = "covid_world" if ent_key == "covid_world_bu" else ent_key
            for outcome, col_name in (("cases", "new_cases"), ("deaths", "new_deaths")):
                base_o = panel_base[
                    (panel_base["cadence"] == cad_lookup)
                    & (panel_base["split"] == "test")
                    & (panel_base["origin_idx"] == oidx)
                    & (panel_base["outcome"] == outcome)
                ].sort_values("horizon_step")
                y_raw = base_o["y_obs"].to_numpy(dtype=float)
                yhat = fc_df[col_name].to_numpy(dtype=float)
                mlvar_records.append(
                    {
                        "entity": ent_key,
                        "outcome": outcome,
                        "origin_idx": oidx,
                        "t_stop": t0,
                        "mae": _mae_vec(y_raw, yhat),
                        "smape": _smape_vec(y_raw, yhat),
                    }
                )

    ablation_df = pd.DataFrame(ablation_records)
    interval_df = pd.DataFrame(interval_records)
    mlvar_df = pd.DataFrame(mlvar_records)

    # Compute paired HLN-DM tests on key comparisons
    paired_rows = []
    for ds in ablation_df["dataset"].unique():
        for outcome in ablation_df[ablation_df["dataset"] == ds]["outcome"].unique():
            sub = ablation_df[(ablation_df["dataset"] == ds) & (ablation_df["outcome"] == outcome)]
            dm_lag = 1 if ds == "daily_verified" else 3
            for comp_m in ("arima_ref", "persistence_ref"):
                for ref_m in ("stabilized", "quantile_ensemble"):
                    a = sub[sub["model"] == comp_m].sort_values("origin_idx")["smape"].to_numpy()
                    b = sub[sub["model"] == ref_m].sort_values("origin_idx")["smape"].to_numpy()
                    if len(a) == len(b) and len(a) >= 5:
                        diff = a - b
                        _, p_val, _ = rob.hln_dm_test(diff, lag_q=dm_lag)
                        paired_rows.append(
                            {
                                "dataset": ds,
                                "outcome": outcome,
                                "ref_model": ref_m,
                                "comp_model": comp_m,
                                "mean_diff_smape": float(np.mean(diff)),
                                "p_value": float(p_val),
                            }
                        )
    paired_df = pd.DataFrame(paired_rows)
    if not paired_df.empty:
        paired_df["p_holm"] = rob.holm_adjust(paired_df["p_value"].to_numpy(dtype=float))

    # Summarize tables
    pt_summary = (
        ablation_df.groupby(["dataset", "outcome", "model"], as_index=False)
        .agg(mean_mae=("mae", "mean"), med_mae=("mae", "median"), mean_smape=("smape", "mean"))
    )
    mlvar_summary = (
        mlvar_df.groupby(["entity", "outcome"], as_index=False)
        .agg(mean_mae=("mae", "mean"), mean_smape=("smape", "mean"))
    )

    ablation_df.to_csv(OUT_DIR / "stabilized_ablation_per_origin.csv", index=False)
    pt_summary.to_csv(OUT_DIR / "stabilized_point_summary.csv", index=False)
    interval_df.to_csv(OUT_DIR / "stabilized_interval_summary.csv", index=False)
    mlvar_summary.to_csv(OUT_DIR / "stabilized_mlvar_summary.csv", index=False)
    paired_df.to_csv(OUT_DIR / "stabilized_paired_tests.csv", index=False)
    return {
        "ablation": ablation_df,
        "point_summary": pt_summary,
        "interval_summary": interval_df,
        "mlvar_summary": mlvar_summary,
        "paired_tests": paired_df,
    }


def _load_committed() -> Dict[str, pd.DataFrame]:
    return {
        "ablation": pd.read_csv(OUT_DIR / "stabilized_ablation_per_origin.csv"),
        "point_summary": pd.read_csv(OUT_DIR / "stabilized_point_summary.csv"),
        "interval_summary": pd.read_csv(OUT_DIR / "stabilized_interval_summary.csv"),
        "mlvar_summary": pd.read_csv(OUT_DIR / "stabilized_mlvar_summary.csv"),
        "paired_tests": pd.read_csv(OUT_DIR / "stabilized_paired_tests.csv"),
    }


def render_figure_and_latex(tables: Dict[str, pd.DataFrame]) -> None:
    pt_sum = tables["point_summary"]
    int_sum = tables["interval_summary"]
    ml_sum = tables["mlvar_summary"]
    paired = tables["paired_tests"]

    panel_pt = pd.read_csv(
        REPO_ROOT / "paper" / "companion_figures" / "panel" / "panel_point_per_origin.csv"
    )
    panel_int = pd.read_csv(
        REPO_ROOT / "paper" / "companion_figures" / "panel" / "panel_interval_summary.csv"
    )

    # Helper to look up sMAPE/MAE safely
    def get_pt(ds: str, out: str, model: str, col: str = "mean_smape") -> float:
        sub = pt_sum[(pt_sum["dataset"] == ds) & (pt_sum["outcome"] == out) & (pt_sum["model"] == model)]
        return float(sub.iloc[0][col]) if not sub.empty else float("nan")

    def get_v11(ds: str, out: str) -> Tuple[float, float]:
        sub = panel_pt[(panel_pt["dataset"] == ds) & (panel_pt["model_key"] == "dynasir_stick_tuned")]
        mae_col = f"mae_{out}"
        sm_col = f"smape_{out}"
        return float(sub[mae_col].mean()), float(sub[sm_col].mean())

    def get_pers_mae(ds: str, out: str) -> float:
        sub = panel_pt[(panel_pt["dataset"] == ds) & (panel_pt["model_key"] == "persist_last")]
        return float(sub[f"mae_{out}"].mean())

    # Ratios vs persistence on extreme datasets (Japan, Global weekly, US Flu)
    jpn_c_v11 = get_v11("covid_jpn", "cases")[0] / get_pers_mae("covid_jpn", "cases")
    jpn_d_v11 = get_v11("covid_jpn", "deaths")[0] / get_pers_mae("covid_jpn", "deaths")
    wrl_c_v11 = get_v11("covid_world", "cases")[0] / get_pers_mae("covid_world", "cases")
    wrl_d_v11 = get_v11("covid_world", "deaths")[0] / get_pers_mae("covid_world", "deaths")
    flu_c_v11 = get_v11("flu_usa", "cases")[0] / get_pers_mae("flu_usa", "cases")

    jpn_c_st = get_pt("covid_jpn", "cases", "stabilized", "mean_mae") / get_pers_mae("covid_jpn", "cases")
    jpn_d_st = get_pt("covid_jpn", "deaths", "stabilized", "mean_mae") / get_pers_mae("covid_jpn", "deaths")
    wrl_c_st = get_pt("covid_world", "cases", "stabilized", "mean_mae") / get_pers_mae("covid_world", "cases")
    wrl_d_st = get_pt("covid_world", "deaths", "stabilized", "mean_mae") / get_pers_mae("covid_world", "deaths")
    flu_c_st = get_pt("flu_usa", "cases", "stabilized", "mean_mae") / get_pers_mae("flu_usa", "cases")

    wrl_c_bu = float(ml_sum[(ml_sum["entity"] == "covid_world_bu") & (ml_sum["outcome"] == "cases")]["mean_mae"].iloc[0]) / get_pers_mae("covid_world", "cases")
    wrl_d_bu = float(ml_sum[(ml_sum["entity"] == "covid_world_bu") & (ml_sum["outcome"] == "deaths")]["mean_mae"].iloc[0]) / get_pers_mae("covid_world", "deaths")

    # 6-country mean sMAPE
    six_countries = ["covid_bra", "covid_ind", "covid_jpn", "covid_mex", "covid_gbr", "covid_usa"]
    six_c_v11 = float(np.mean([get_v11(c, "cases")[1] for c in six_countries]))
    six_d_v11 = float(np.mean([get_v11(c, "deaths")[1] for c in six_countries]))
    six_c_st = float(np.mean([get_pt(c, "cases", "stabilized") for c in six_countries]))
    six_d_st = float(np.mean([get_pt(c, "deaths", "stabilized") for c in six_countries]))
    six_c_en = float(np.mean([get_pt(c, "cases", "quantile_ensemble") for c in six_countries]))
    six_d_en = float(np.mean([get_pt(c, "deaths", "quantile_ensemble") for c in six_countries]))
    six_c_ar = float(np.mean([get_pt(c, "cases", "arima_ref") for c in six_countries]))
    six_d_ar = float(np.mean([get_pt(c, "deaths", "arima_ref") for c in six_countries]))
    six_c_ml = float(np.mean([float(ml_sum[(ml_sum["entity"] == c) & (ml_sum["outcome"] == "cases")]["mean_smape"].iloc[0]) for c in six_countries]))
    six_d_ml = float(np.mean([float(ml_sum[(ml_sum["entity"] == c) & (ml_sum["outcome"] == "deaths")]["mean_smape"].iloc[0]) for c in six_countries]))

    # Interval coverage summary
    def get_int(ds: str, out: str, m: str, col: str) -> float:
        sub = int_sum[(int_sum["dataset"] == ds) & (int_sum["outcome"] == out) & (int_sum["method"] == m)]
        return float(sub.iloc[0][col]) if not sub.empty else float("nan")

    six_cov95_st = float(np.mean([get_int(c, o, "stabilized_pid", "cov95") for c in six_countries for o in ("cases", "deaths")]))
    six_cov95_en = float(np.mean([get_int(c, o, "ensemble_pid", "cov95") for c in six_countries for o in ("cases", "deaths")]))
    six_wis_st = float(np.mean([get_int(c, o, "stabilized_pid", "wis_log") for c in six_countries for o in ("cases", "deaths")]))
    six_wis_en = float(np.mean([get_int(c, o, "ensemble_pid", "wis_log") for c in six_countries for o in ("cases", "deaths")]))

    # Build 4-panel Figure 7 at exact printed text width
    fs.apply_style()
    fig, axes = plt.subplots(2, 2, figsize=(fs.TEXT_WIDTH_IN, 4.6), constrained_layout=True)

    # Panel (a): Extreme-origin MAE ratio vs persistence
    ax = axes[0, 0]
    cats = ["JPN\nCases", "JPN\nDeaths", "Global\nCases", "Global\nDeaths", "US Flu\nCases"]
    v11_vals = [jpn_c_v11, jpn_d_v11, wrl_c_v11, wrl_d_v11, flu_c_v11]
    st_vals = [jpn_c_st, jpn_d_st, wrl_c_st, wrl_d_st, flu_c_st]
    x = np.arange(len(cats))
    w_bar = 0.36
    ax.bar(x - w_bar / 2, v11_vals, width=w_bar, color=fs.OI["grey"], label="v1.1.0")
    ax.bar(x + w_bar / 2, st_vals, width=w_bar, color=fs.OI["blue"], label="Stabilized")
    ax.axhline(1.0, color=fs.OI["black"], linestyle=":", linewidth=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=7)
    ax.set_ylabel("MAE / Persistence", fontsize=8)
    ax.set_title("(a) Surge & Backlog Stabilization", fontsize=8.5, fontweight="bold")
    ax.legend(frameon=False, fontsize=7, loc="upper right")

    # Panel (b): Raw daily global sMAPE
    ax = axes[0, 1]
    labels_b = ["Cases\n(v1.1.0)", "Cases\n(Stab.)", "Cases\n(Ens.)", "Deaths\n(v1.1.0)", "Deaths\n(Stab.)", "Deaths\n(Ens.)"]
    ro_df = pd.read_csv(REPO_ROOT / "paper" / "companion_figures" / "rolling_origin" / "rolling_origin_per_origin.csv")
    v11_raw_c = float(ro_df[(ro_df["cadence"] == "daily_verified") & (ro_df["target_type"] == "raw") & (ro_df["model_key"] == "dynasir_stick_tuned")]["smape_cases"].mean())
    v11_raw_d = float(ro_df[(ro_df["cadence"] == "daily_verified") & (ro_df["target_type"] == "raw") & (ro_df["model_key"] == "dynasir_stick_tuned")]["smape_deaths"].mean())
    vals_b = [
        v11_raw_c,
        get_pt("daily_verified", "cases", "stabilized"),
        get_pt("daily_verified", "cases", "quantile_ensemble"),
        v11_raw_d,
        get_pt("daily_verified", "deaths", "stabilized"),
        get_pt("daily_verified", "deaths", "quantile_ensemble"),
    ]
    colors_b = [fs.OI["grey"], fs.OI["blue"], fs.OI["green"]] * 2
    ax.bar(np.arange(6), vals_b, color=colors_b, width=0.62)
    ax.set_xticks(np.arange(6))
    ax.set_xticklabels(labels_b, fontsize=6.5)
    ax.set_ylabel("Mean sMAPE (%)", fontsize=8)
    ax.set_title("(b) Raw Daily Global Targets", fontsize=8.5, fontweight="bold")

    # Panel (c): Six-country mean sMAPE comparison
    ax = axes[1, 0]
    m_names = ["v1.1.0", "Stab.", "mlVAR", "Ens.", "ARIMA"]
    c_sm = [six_c_v11, six_c_st, six_c_ml, six_c_en, six_c_ar]
    d_sm = [six_d_v11, six_d_st, six_d_ml, six_d_en, six_d_ar]
    x_c = np.arange(len(m_names))
    ax.bar(x_c - w_bar / 2, c_sm, width=w_bar, color=fs.OI["skyblue"], label="New cases")
    ax.bar(x_c + w_bar / 2, d_sm, width=w_bar, color=fs.OI["orange"], label="New deaths")
    ax.set_xticks(x_c)
    ax.set_xticklabels(m_names, fontsize=7)
    ax.set_ylabel("6-Country Mean sMAPE (%)", fontsize=8)
    ax.set_title("(c) Multi-Country Point Accuracy", fontsize=8.5, fontweight="bold")
    ax.legend(frameon=False, fontsize=7, loc="upper right")

    # Panel (d): 95% Interval Coverage across regimes (CQR v1.1.0 vs PID Stabilized/Ensemble)
    ax = axes[1, 1]
    regimes = ["Daily\nGlobal", "Weekly\nGlobal", "6-Country\nPanel", "US Flu\n(18-19)"]
    # v1.1.0 CQR coverage from committed tables
    pr_sum = pd.read_csv(REPO_ROOT / "paper" / "companion_figures" / "probabilistic" / "probabilistic_summary.csv")
    cqr_dg = float(pr_sum[(pr_sum["cadence"] == "daily_verified") & (pr_sum["method"] == "var_mc_cqr")]["coverage_95"].mean())
    cqr_wg = float(pr_sum[(pr_sum["cadence"] == "weekly_2020_2026") & (pr_sum["method"] == "var_mc_cqr")]["coverage_95"].mean())
    cqr_6c = float(panel_int[(panel_int["dataset"].isin(six_countries)) & (panel_int["method"] == "var_mc_cqr")]["coverage_95"].mean())
    cqr_fl = float(panel_int[(panel_int["dataset"] == "flu_usa") & (panel_int["method"] == "var_mc_cqr")]["coverage_95"].mean())
    if cqr_dg <= 1.0:
        cqr_dg, cqr_wg, cqr_6c, cqr_fl = 100.0 * cqr_dg, 100.0 * cqr_wg, 100.0 * cqr_6c, 100.0 * cqr_fl
    pid_dg = float(np.mean([get_int("daily_verified", o, "stabilized_pid", "cov95") for o in ("cases", "deaths")]))
    pid_wg = float(np.mean([get_int("weekly_2020_2026", o, "stabilized_pid", "cov95") for o in ("cases", "deaths")]))
    pid_fl = get_int("flu_usa", "cases", "stabilized_pid", "cov95")
    ens_dg = float(np.mean([get_int("daily_verified", o, "ensemble_pid", "cov95") for o in ("cases", "deaths")]))
    ens_wg = float(np.mean([get_int("weekly_2020_2026", o, "ensemble_pid", "cov95") for o in ("cases", "deaths")]))
    ens_fl = get_int("flu_usa", "cases", "ensemble_pid", "cov95")

    x_d = np.arange(len(regimes))
    ax.plot(x_d, [cqr_dg, cqr_wg, cqr_6c, cqr_fl], "o--", color=fs.OI["grey"], label="v1.1.0 CQR")
    ax.plot(x_d, [pid_dg, pid_wg, six_cov95_st, pid_fl], "s-", color=fs.OI["blue"], label="Stab. PID")
    ax.plot(x_d, [ens_dg, ens_wg, six_cov95_en, ens_fl], "^-", color=fs.OI["green"], label="Ens. PID")
    ax.axhline(95.0, color=fs.OI["black"], linestyle=":", linewidth=0.9)
    ax.set_xticks(x_d)
    ax.set_xticklabels(regimes, fontsize=7)
    ax.set_ylim(75, 102)
    ax.set_ylabel("95% Coverage (%)", fontsize=8)
    ax.set_title("(d) Conformal PID Calibration", fontsize=8.5, fontweight="bold")
    ax.legend(frameon=False, fontsize=6.5, loc="lower right")

    fs.save_figure(fig, FIG_PATH)

    # Emit ASCII-letters-only TeX macros
    bu_c_sm = float(ml_sum[(ml_sum["entity"] == "covid_world_bu") & (ml_sum["outcome"] == "cases")]["mean_smape"].iloc[0])
    bu_d_sm = float(ml_sum[(ml_sum["entity"] == "covid_world_bu") & (ml_sum["outcome"] == "deaths")]["mean_smape"].iloc[0])

    def fmt_row(label: str, c_sm_v: float, d_sm_v: float, c_cov: float, d_cov: float, wis_m: float) -> str:
        return f"{label} & {c_sm_v:.1f} & {d_sm_v:.1f} & {c_cov:.1f} & {d_cov:.1f} & {wis_m:.3f} \\\\"

    main_rows = "\n".join(
        [
            fmt_row(
                "Six-country panel (Stabilized v1.2.0)",
                six_c_st,
                six_d_st,
                float(np.mean([get_int(c, "cases", "stabilized_pid", "cov95") for c in six_countries])),
                float(np.mean([get_int(c, "deaths", "stabilized_pid", "cov95") for c in six_countries])),
                six_wis_st,
            ),
            fmt_row(
                "Six-country panel (Quantile Ensemble)",
                six_c_en,
                six_d_en,
                float(np.mean([get_int(c, "cases", "ensemble_pid", "cov95") for c in six_countries])),
                float(np.mean([get_int(c, "deaths", "ensemble_pid", "cov95") for c in six_countries])),
                six_wis_en,
            ),
            fmt_row(
                "Global weekly (2025--2026, Stabilized)",
                get_pt("weekly_2020_2026", "cases", "stabilized"),
                get_pt("weekly_2020_2026", "deaths", "stabilized"),
                get_int("weekly_2020_2026", "cases", "stabilized_pid", "cov95"),
                get_int("weekly_2020_2026", "deaths", "stabilized_pid", "cov95"),
                float(np.mean([get_int("weekly_2020_2026", o, "stabilized_pid", "wis_log") for o in ("cases", "deaths")])),
            ),
            fmt_row(
                "Global weekly (2025--2026, Ensemble)",
                get_pt("weekly_2020_2026", "cases", "quantile_ensemble"),
                get_pt("weekly_2020_2026", "deaths", "quantile_ensemble"),
                get_int("weekly_2020_2026", "cases", "ensemble_pid", "cov95"),
                get_int("weekly_2020_2026", "deaths", "ensemble_pid", "cov95"),
                float(np.mean([get_int("weekly_2020_2026", o, "ensemble_pid", "wis_log") for o in ("cases", "deaths")])),
            ),
            fmt_row(
                "Global daily raw (2022--2023, Stabilized)",
                get_pt("daily_verified", "cases", "stabilized"),
                get_pt("daily_verified", "deaths", "stabilized"),
                get_int("daily_verified", "cases", "stabilized_pid", "cov95"),
                get_int("daily_verified", "deaths", "stabilized_pid", "cov95"),
                float(np.mean([get_int("daily_verified", o, "stabilized_pid", "wis_log") for o in ("cases", "deaths")])),
            ),
            fmt_row(
                "Global daily raw (2022--2023, Ensemble)",
                get_pt("daily_verified", "cases", "quantile_ensemble"),
                get_pt("daily_verified", "deaths", "quantile_ensemble"),
                get_int("daily_verified", "cases", "ensemble_pid", "cov95"),
                get_int("daily_verified", "deaths", "ensemble_pid", "cov95"),
                float(np.mean([get_int("daily_verified", o, "ensemble_pid", "wis_log") for o in ("cases", "deaths")])),
            ),
        ]
    )

    ablation_rows = "\n".join(
        [
            f"{ds.replace('_', ' ')} & {out} & "
            f"{get_pt(ds, out, 'p1_damped'):.1f} & "
            f"{get_pt(ds, out, 'stabilized'):.1f} & "
            f"{get_pt(ds, out, 'const_stabilized'):.1f} & "
            f"{get_pt(ds, out, 'quantile_ensemble'):.1f} & "
            f"{get_pt(ds, out, 'arima_ref'):.1f} \\\\"
            for ds in ("daily_verified", "weekly_2020_2026", "covid_world", "covid_jpn", "covid_usa", "flu_usa")
            for out in (("cases",) if ds == "flu_usa" else ("cases", "deaths"))
        ]
    )

    interval_rows = "\n".join(
        [
            f"{r['dataset'].replace('_', ' ')} & {r['outcome']} & {r['method'].replace('_', ' ')} & "
            f"{r['cov50']:.1f} & {r['cov80']:.1f} & {r['cov95']:.1f} & {r['rel_width_95']:.2f} & {r['wis_log']:.3f} \\\\"
            for _, r in int_sum.iterrows()
        ]
    )

    mlvar_rows = "\n".join(
        [
            f"{r['entity'].replace('_', ' ')} & {r['outcome']} & {r['mean_mae']:,.1f} & {r['mean_smape']:.1f} \\\\"
            for _, r in ml_sum.iterrows()
        ]
    )

    macros = [
        "% Auto-generated by src/scripts/stabilized_forecast_benchmark.py; do not edit manually.",
        f"\\newcommand{{\\StabJpnCaseRelMaeVone}}{{{jpn_c_v11:.2f}}}",
        f"\\newcommand{{\\StabJpnDeathRelMaeVone}}{{{jpn_d_v11:.2f}}}",
        f"\\newcommand{{\\StabJpnCaseRelMae}}{{ {jpn_c_st:.2f} }}".replace(" ", ""),
        f"\\newcommand{{\\StabJpnDeathRelMae}}{{ {jpn_d_st:.2f} }}".replace(" ", ""),
        f"\\newcommand{{\\StabWrlCaseRelMaeVone}}{{{wrl_c_v11:.2f}}}",
        f"\\newcommand{{\\StabWrlDeathRelMaeVone}}{{{wrl_d_v11:.2f}}}",
        f"\\newcommand{{\\StabWrlCaseRelMae}}{{{wrl_c_st:.2f}}}",
        f"\\newcommand{{\\StabWrlDeathRelMae}}{{{wrl_d_st:.2f}}}",
        f"\\newcommand{{\\StabWrlBuCaseRelMae}}{{{wrl_c_bu:.2f}}}",
        f"\\newcommand{{\\StabWrlBuDeathRelMae}}{{{wrl_d_bu:.2f}}}",
        f"\\newcommand{{\\StabWrlBuCaseSmape}}{{{bu_c_sm:.1f}}}",
        f"\\newcommand{{\\StabWrlBuDeathSmape}}{{{bu_d_sm:.1f}}}",
        f"\\newcommand{{\\StabFluCaseRelMaeVone}}{{{flu_c_v11:.2f}}}",
        f"\\newcommand{{\\StabFluCaseRelMae}}{{{flu_c_st:.2f}}}",
        f"\\newcommand{{\\StabSixCaseSmapeVone}}{{{six_c_v11:.1f}}}",
        f"\\newcommand{{\\StabSixDeathSmapeVone}}{{{six_d_v11:.1f}}}",
        f"\\newcommand{{\\StabSixCaseSmapeStab}}{{{six_c_st:.1f}}}",
        f"\\newcommand{{\\StabSixDeathSmapeStab}}{{{six_d_st:.1f}}}",
        f"\\newcommand{{\\StabSixCaseSmapeEns}}{{{six_c_en:.1f}}}",
        f"\\newcommand{{\\StabSixDeathSmapeEns}}{{{six_d_en:.1f}}}",
        f"\\newcommand{{\\StabSixCaseSmapeMlvar}}{{{six_c_ml:.1f}}}",
        f"\\newcommand{{\\StabSixDeathSmapeMlvar}}{{{six_d_ml:.1f}}}",
        f"\\newcommand{{\\StabDailyRawCaseVone}}{{{v11_raw_c:.1f}}}",
        f"\\newcommand{{\\StabDailyRawDeathVone}}{{{v11_raw_d:.1f}}}",
        f"\\newcommand{{\\StabDailyRawCaseStab}}{{{get_pt('daily_verified', 'cases', 'stabilized'):.1f}}}",
        f"\\newcommand{{\\StabDailyRawDeathStab}}{{{get_pt('daily_verified', 'deaths', 'stabilized'):.1f}}}",
        f"\\newcommand{{\\StabDailyRawCaseEns}}{{{get_pt('daily_verified', 'cases', 'quantile_ensemble'):.1f}}}",
        f"\\newcommand{{\\StabDailyRawDeathEns}}{{{get_pt('daily_verified', 'deaths', 'quantile_ensemble'):.1f}}}",
        f"\\newcommand{{\\StabDailyPidCov}}{{{pid_dg:.1f}}}",
        f"\\newcommand{{\\StabWeeklyPidCov}}{{{pid_wg:.1f}}}",
        f"\\newcommand{{\\StabSixPidCov}}{{{six_cov95_st:.1f}}}",
        f"\\newcommand{{\\StabSixEnsPidCov}}{{{six_cov95_en:.1f}}}",
        f"\\newcommand{{\\StabFluPidCov}}{{{pid_fl:.1f}}}",
        f"\\newcommand{{\\StabSixWisStab}}{{{six_wis_st:.3f}}}",
        f"\\newcommand{{\\StabSixWisEns}}{{{six_wis_en:.3f}}}",
        f"\\newcommand{{\\StabMainSummaryRows}}{{{main_rows}}}",
        f"\\newcommand{{\\StabAblationTableRows}}{{{ablation_rows}}}",
        f"\\newcommand{{\\StabIntervalTableRows}}{{{interval_rows}}}",
        f"\\newcommand{{\\StabMlvarTableRows}}{{{mlvar_rows}}}",
    ]
    LATEX_PATH.write_text("\n".join(macros) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("all", "render"), default="all")
    args = parser.parse_args()
    tables = run_all_benchmarks() if args.stage == "all" else _load_committed()
    render_figure_and_latex(tables)
    print(f"Wrote {LATEX_PATH} and {FIG_PATH}")


if __name__ == "__main__":
    main()

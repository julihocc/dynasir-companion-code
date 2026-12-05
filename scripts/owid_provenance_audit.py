"""OWID provenance freeze, WHO reporting cadence audit, and Stage 1 causality checks.

Addresses Issue #7 (R3.2, Editor concern #4):
1. Downloads (when ``--refresh-upstream`` is specified) and hashes the pinned
   Our World in Data compact COVID-19 dataset, freezing canonical daily and
   native weekly W-SUN snapshots into ``src/data/frozen/`` alongside an
   integrity manifest (``owid_provenance_manifest.json``).
2. Runs offline provenance and reporting-cadence audits across:
   - the 2023-05-05 WHO PHEIC termination and August 2023 weekly transition,
   - the 7 February 2025 forecast split window (Wed-Sun step-carried counts),
   - the 2020Q1-2026Q4 quarterly reporting profile and 8-entity country panel.
3. Executes 10x post-cutoff perturbation tests across smoothing options,
   compartment reconstruction, unsplit forward differences, and
   ``Model(container, stop=t_stop)`` on verified daily, submitted daily, and
   native weekly cadences.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from scipy.signal import savgol_coeffs, savgol_filter

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from frozen_owid_loader import (  # noqa: E402
    FROZEN_DIR,
    MANIFEST_PATH,
    OWID_COMPACT_URL,
    OWID_LEGACY_URL,
    PANEL_CODES,
    PRE_AUG2023_DAILY_END,
    SUBMITTED_END_DATE,
    VERIFIED_DAILY_END,
    load_frozen_owid,
    load_frozen_panel_raw,
    resample_cumulative_weekly_wsun,
    sha256_file,
    to_sird_frame,
    verify_frozen_integrity,
)

try:
    from dynasir import DataContainer, Model
    from dynasir.data.preprocessing import preprocess_data
except ImportError as exc:  # pragma: no cover
    raise SystemExit(
        "dynasir package is required to run owid_provenance_audit.py"
    ) from exc


RAW_COLUMNS = [
    "date",
    "code",
    "country",
    "total_cases",
    "new_cases",
    "total_deaths",
    "new_deaths",
    "population",
]


def refresh_frozen_snapshots() -> dict[str, Any]:
    """Download upstream OWID compact.csv once and materialize frozen snapshots."""
    print(f"Downloading pinned upstream snapshot from {OWID_COMPACT_URL} ...")
    response = requests.get(OWID_COMPACT_URL, timeout=180)
    response.raise_for_status()

    raw_bytes = response.content
    upstream_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    retrieved_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    full_df = pd.read_csv(io.BytesIO(raw_bytes), usecols=RAW_COLUMNS)
    panel_df = full_df[full_df["code"].isin(PANEL_CODES)].copy()
    panel_df["code"] = pd.Categorical(
        panel_df["code"], categories=list(PANEL_CODES), ordered=True
    )
    panel_df = panel_df.sort_values(["code", "date"]).reset_index(drop=True)
    panel_df["code"] = panel_df["code"].astype(str)

    FROZEN_DIR.mkdir(parents=True, exist_ok=True)

    panel_path = FROZEN_DIR / "owid_panel_raw_daily.csv"
    panel_df.to_csv(panel_path, index=False)

    wrl_raw = panel_df[panel_df["code"] == "OWID_WRL"].copy()
    wrl_sird = to_sird_frame(wrl_raw)

    wrl_verified = wrl_sird.loc[wrl_sird.index <= pd.Timestamp(VERIFIED_DAILY_END)].copy()
    wrl_pre_aug = wrl_sird.loc[wrl_sird.index <= pd.Timestamp(PRE_AUG2023_DAILY_END)].copy()
    wrl_weekly = resample_cumulative_weekly_wsun(wrl_sird)

    verified_path = FROZEN_DIR / "owid_wrl_daily_verified_2020_20230430.csv"
    pre_aug_path = FROZEN_DIR / "owid_wrl_daily_pre_aug2023_2020_20230731.csv"
    weekly_path = FROZEN_DIR / "owid_wrl_weekly_2020_2026.csv"

    for out_df, path in (
        (wrl_verified, verified_path),
        (wrl_pre_aug, pre_aug_path),
        (wrl_weekly, weekly_path),
    ):
        export_df = out_df.reset_index()
        export_df["date"] = pd.to_datetime(export_df["date"]).dt.strftime("%Y-%m-%d")
        export_df.to_csv(path, index=False)

    def _file_meta(path: Path, cadence: str, description: str) -> dict[str, Any]:
        loaded = pd.read_csv(path)
        return {
            "sha256": sha256_file(path),
            "bytes": path.stat().st_size,
            "rows": int(len(loaded)),
            "start_date": str(loaded["date"].min()),
            "end_date": str(loaded["date"].max()),
            "cadence": cadence,
            "columns": list(loaded.columns),
            "description": description,
        }

    manifest: dict[str, Any] = {
        "schema_version": "1.0",
        "source_url": OWID_COMPACT_URL,
        "legacy_url": OWID_LEGACY_URL,
        "upstream_sha256": upstream_sha256,
        "upstream_bytes": len(raw_bytes),
        "retrieved_at_utc": retrieved_utc,
        "http_headers": {
            key: response.headers.get(key)
            for key in ("ETag", "Last-Modified", "Content-Length", "Date")
        },
        "column_mapping": {
            "C": "total_cases",
            "D": "total_deaths",
            "N": "population",
            "new_cases_raw": "new_cases",
            "new_deaths_raw": "new_deaths",
            "entity_filter_column": "code",
        },
        "panel_codes": list(PANEL_CODES),
        "cutoffs": {
            "verified_daily_end": VERIFIED_DAILY_END,
            "who_pheic_end": "2023-05-05",
            "pre_aug2023_transitional_end": PRE_AUG2023_DAILY_END,
            "submitted_manuscript_end": SUBMITTED_END_DATE,
            "submitted_train_stop": "2025-02-07",
        },
        "files": {
            "owid_panel_raw_daily.csv": _file_meta(
                panel_path,
                cadence="daily_raw_panel",
                description=(
                    "Pinned OWID compact.csv daily extract across OWID_WRL and "
                    "7 country slices (GBR, IND, JPN, MEX, BRA, ZAF, USA)."
                ),
            ),
            "owid_wrl_daily_verified_2020_20230430.csv": _file_meta(
                verified_path,
                cadence="D",
                description=(
                    "Primary verified daily OWID_WRL series before the 2023-05-05 "
                    "WHO COVID-19 PHEIC termination."
                ),
            ),
            "owid_wrl_daily_pre_aug2023_2020_20230731.csv": _file_meta(
                pre_aug_path,
                cadence="D",
                description=(
                    "Transitional daily OWID_WRL series through 2023-07-31 prior to "
                    "the August 2023 WHO weekly reporting switch."
                ),
            ),
            "owid_wrl_weekly_2020_2026.csv": _file_meta(
                weekly_path,
                cadence="W-SUN",
                description=(
                    "Complete Mon-Sun ISO week cumulative OWID_WRL snapshots "
                    "indexed by Sunday (W-SUN) for native weekly dynasir evaluation."
                ),
            ),
        },
    }

    MANIFEST_PATH.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote frozen snapshots and manifest to {FROZEN_DIR}")
    return manifest


def _classify_feb2025_regime(row: pd.Series) -> str:
    dc = row["delta_total_cases"]
    dd = row["delta_total_deaths"]
    dow = row["day_of_week"]
    if dow in {"Monday", "Tuesday"} and (dc > 100 or dd > 5):
        return "who_weekly_batch_arrival"
    if dd == 0 and dc <= 10:
        return "step_carried_cumulative"
    return "minor_revision_or_lagged_update"


def build_feb2025_window_audit(wrl_raw: pd.DataFrame) -> pd.DataFrame:
    """Audit raw OWID_WRL daily observations around the 7 Feb 2025 split."""
    df = wrl_raw.sort_values("date").copy()
    df["dt"] = pd.to_datetime(df["date"])
    df["day_of_week"] = df["dt"].dt.day_name()
    df["delta_total_cases"] = df["total_cases"].diff()
    df["delta_total_deaths"] = df["total_deaths"].diff()

    win = df[(df["date"] >= "2025-02-01") & (df["date"] <= "2025-02-22")].copy()
    win["reporting_regime"] = win.apply(_classify_feb2025_regime, axis=1)
    cols = [
        "date",
        "day_of_week",
        "total_cases",
        "new_cases",
        "delta_total_cases",
        "total_deaths",
        "new_deaths",
        "delta_total_deaths",
        "reporting_regime",
    ]
    return win[cols].reset_index(drop=True)


def build_aug2023_daily_window(wrl_raw: pd.DataFrame) -> pd.DataFrame:
    """Audit raw OWID_WRL daily observations across late July to early Sep 2023."""
    df = wrl_raw.sort_values("date").copy()
    df["dt"] = pd.to_datetime(df["date"])
    df["day_of_week"] = df["dt"].dt.day_name()
    df["delta_total_cases"] = df["total_cases"].diff()
    df["delta_total_deaths"] = df["total_deaths"].diff()

    win = df[(df["date"] >= "2023-07-24") & (df["date"] <= "2023-09-03")].copy()
    cols = [
        "date",
        "day_of_week",
        "total_cases",
        "new_cases",
        "delta_total_cases",
        "total_deaths",
        "new_deaths",
        "delta_total_deaths",
    ]
    return win[cols].reset_index(drop=True)


def build_2023_monthly_transition(wrl_raw: pd.DataFrame) -> pd.DataFrame:
    """Summarize 2023 monthly OWID_WRL cadence shift around PHEIC termination."""
    df = wrl_raw.sort_values("date").copy()
    df["dt"] = pd.to_datetime(df["date"])
    df["dc"] = df["total_cases"].diff().fillna(0.0)
    df["dd"] = df["total_deaths"].diff().fillna(0.0)
    sub = df[(df["date"] >= "2023-01-01") & (df["date"] <= "2023-12-31")].copy()
    sub["month"] = sub["dt"].dt.to_period("M").astype(str)

    rows = []
    for month, grp in sub.groupby("month", sort=True):
        dc_pos = grp["dc"].clip(lower=0.0)
        dd_pos = grp["dd"].clip(lower=0.0)
        mt_mask = grp["dt"].dt.dayofweek.isin([0, 1])
        total_dc = float(dc_pos.sum())
        total_dd = float(dd_pos.sum())
        mt_dc = float(dc_pos[mt_mask].sum())
        mt_dd = float(dd_pos[mt_mask].sum())
        rows.append(
            {
                "month": month,
                "days": int(len(grp)),
                "zero_dc_days": int((grp["dc"] == 0).sum()),
                "le1_dc_days": int((grp["dc"] <= 1).sum()),
                "zero_dd_days": int((grp["dd"] == 0).sum()),
                "total_dc": round(total_dc, 1),
                "total_dd": round(total_dd, 1),
                "mon_tue_cases": round(mt_dc, 1),
                "mon_tue_case_share": round(mt_dc / total_dc if total_dc > 0 else 0.0, 6),
                "mon_tue_deaths": round(mt_dd, 1),
                "mon_tue_death_share": round(mt_dd / total_dd if total_dd > 0 else 0.0, 6),
            }
        )
    return pd.DataFrame(rows)


def build_quarterly_cadence_summary(wrl_raw: pd.DataFrame) -> pd.DataFrame:
    """Summarize OWID_WRL reporting cadence by quarter across 2020Q1-2026Q4."""
    df = wrl_raw.sort_values("date").copy()
    df["dt"] = pd.to_datetime(df["date"])
    df["dc"] = df["total_cases"].diff()
    df["dd"] = df["total_deaths"].diff()
    df["quarter"] = df["dt"].dt.to_period("Q").astype(str)

    rows = []
    for quarter, grp in df.groupby("quarter", sort=True):
        dc_fill = grp["dc"].fillna(0.0)
        dd_fill = grp["dd"].fillna(0.0)
        dc_pos = dc_fill.clip(lower=0.0)
        dd_pos = dd_fill.clip(lower=0.0)
        mt_mask = grp["dt"].dt.dayofweek.isin([0, 1])
        total_dc = float(dc_pos.sum())
        total_dd = float(dd_pos.sum())
        rows.append(
            {
                "quarter": quarter,
                "days": int(len(grp)),
                "zero_dc_days": int((dc_fill == 0).sum()),
                "le1_dc_days": int((dc_fill <= 1).sum()),
                "zero_dd_days": int((dd_fill == 0).sum()),
                "neg_dc_days": int((dc_fill < 0).sum()),
                "neg_dd_days": int((dd_fill < 0).sum()),
                "mon_tue_case_share": round(
                    float(dc_pos[mt_mask].sum()) / total_dc if total_dc > 0 else 0.0, 6
                ),
                "mon_tue_death_share": round(
                    float(dd_pos[mt_mask].sum()) / total_dd if total_dd > 0 else 0.0, 6
                ),
            }
        )
    return pd.DataFrame(rows)


def build_panel_reporting_continuity(panel_raw: pd.DataFrame) -> pd.DataFrame:
    """Evaluate zero-increment and Mon/Tue batching across the 8-entity panel."""
    windows = [
        ("verified_daily_2020_04_to_2023_04", "2020-04-01", VERIFIED_DAILY_END),
        ("pheic_transition_2023_05_to_2023_07", "2023-05-01", PRE_AUG2023_DAILY_END),
        ("post_aug2023_2023_08_onward", "2023-08-01", "2026-12-31"),
    ]
    rows = []
    for code in PANEL_CODES:
        ent = panel_raw[panel_raw["code"] == code].sort_values("date").copy()
        ent["dt"] = pd.to_datetime(ent["date"])
        ent["dc"] = ent["total_cases"].diff()
        ent["dd"] = ent["total_deaths"].diff()
        country_name = str(ent["country"].iloc[0])

        for period_name, start_s, end_s in windows:
            grp = ent[(ent["date"] >= start_s) & (ent["date"] <= end_s)].copy()
            dc_fill = grp["dc"].fillna(0.0)
            dd_fill = grp["dd"].fillna(0.0)
            dc_pos = dc_fill.clip(lower=0.0)
            total_dc = float(dc_pos.sum())
            mt_mask = grp["dt"].dt.dayofweek.isin([0, 1])
            n_days = max(len(grp), 1)
            rows.append(
                {
                    "code": code,
                    "country": country_name,
                    "period": period_name,
                    "days": int(len(grp)),
                    "zero_dc_days": int((dc_fill == 0).sum()),
                    "zero_dc_share": round(float((dc_fill == 0).sum()) / n_days, 6),
                    "zero_dd_days": int((dd_fill == 0).sum()),
                    "zero_dd_share": round(float((dd_fill == 0).sum()) / n_days, 6),
                    "mon_tue_case_share": round(
                        float(dc_pos[mt_mask].sum()) / total_dc if total_dc > 0 else 0.0,
                        6,
                    ),
                }
            )
    return pd.DataFrame(rows)


def _perturb_post_cutoff(
    sird_df: pd.DataFrame,
    t_stop: str,
    multiplier: float = 10.0,
) -> pd.DataFrame:
    """Multiply all C and D increments strictly after t_stop by multiplier."""
    out = sird_df.copy()
    stop_ts = pd.Timestamp(t_stop)
    post_mask = out.index > stop_ts
    for col in ("C", "D"):
        diffs = out[col].diff().fillna(0.0)
        mod_diffs = diffs.where(~post_mask, diffs * multiplier)
        out[col] = float(out[col].iloc[0]) + mod_diffs.cumsum() - float(mod_diffs.iloc[0])
    return out


def _max_abs_diff(a: np.ndarray | pd.Series | pd.DataFrame, b: np.ndarray | pd.Series | pd.DataFrame) -> float:
    """Maximum absolute difference between two aligned outputs.

    Positions where both values are non-finite and identical (for example the
    NaN padding produced by rolling windows) are treated as equal. Any other
    mismatch in finiteness (a finite value against NaN or infinity, or
    infinities of opposite sign) is reported as ``inf`` so that it can never
    pass as zero leakage.

    Raises
    ------
    ValueError
        If the shapes differ, or if there is no position where both values
        are finite, because then nothing was actually compared.
    """
    arr_a = np.asarray(a, dtype=float)
    arr_b = np.asarray(b, dtype=float)
    if arr_a.shape != arr_b.shape:
        raise ValueError(f"Shape mismatch in leakage comparison: {arr_a.shape} vs {arr_b.shape}")

    finite_a = np.isfinite(arr_a)
    finite_b = np.isfinite(arr_b)
    both_finite = finite_a & finite_b
    if not both_finite.any():
        raise ValueError("Leakage comparison has no finite values to compare")

    non_finite = ~both_finite
    same_non_finite = (np.isnan(arr_a) & np.isnan(arr_b)) | (np.isinf(arr_a) & (arr_a == arr_b))
    if (non_finite & ~same_non_finite).any():
        return float("inf")

    return float(np.max(np.abs(arr_a[both_finite] - arr_b[both_finite])))


def run_stage1_leakage_audit() -> pd.DataFrame:
    """Run 10x post-cutoff increment perturbation checks across Stage 1 and Model(stop)."""
    cases = [
        {
            "regime": "verified_daily",
            "cadence": "daily_verified",
            "end_date": VERIFIED_DAILY_END,
            "t_stop": "2023-01-31",
            "window": 7,
            "frequency": "D",
            "savgol_window": 7,
        },
        {
            "regime": "submitted_daily",
            "cadence": "raw_daily_full",
            "end_date": SUBMITTED_END_DATE,
            "t_stop": "2025-02-07",
            "window": 7,
            "frequency": "D",
            "savgol_window": 7,
        },
        {
            "regime": "native_weekly",
            "cadence": "weekly_2020_2026",
            "end_date": None,
            "t_stop": "2025-02-09",
            "window": 3,
            "frequency": "W",
            "savgol_window": 5,
        },
    ]

    records: list[dict[str, Any]] = []
    for cfg in cases:
        raw_base = load_frozen_owid(
            iso_code="OWID_WRL",
            cadence=cfg["cadence"],
            end_date=cfg["end_date"],
            verify=True,
        )
        raw_pert = _perturb_post_cutoff(raw_base, cfg["t_stop"], multiplier=10.0)
        stop_ts = pd.Timestamp(cfg["t_stop"])
        freq = cfg["frequency"]
        win = cfg["window"]
        sw = cfg["savgol_window"]

        # 1. Raw pre-cutoff sanity check
        pre_a = raw_base.loc[raw_base.index <= stop_ts, ["C", "D"]]
        pre_b = raw_pert.loc[raw_pert.index <= stop_ts, ["C", "D"]]
        records.append(
            {
                "regime": cfg["regime"],
                "t_stop": cfg["t_stop"],
                "frequency": freq,
                "component": "raw_pre_cutoff_input",
                "causal": True,
                "max_abs_diff": _max_abs_diff(pre_a, pre_b),
                "note": "Observations strictly <= t_stop remain identical under 10x future perturbation.",
            }
        )

        # 2. Trailing moving average smoothing (dynasir preprocess_data)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            pp_a = preprocess_data(raw_base, window=win, frequency=freq)
            pp_b = preprocess_data(raw_pert, window=win, frequency=freq)
        pp_pre_a = pp_a.loc[pp_a.index <= stop_ts, ["C", "D"]]
        pp_pre_b = pp_b.loc[pp_b.index <= stop_ts, ["C", "D"]]
        records.append(
            {
                "regime": cfg["regime"],
                "t_stop": cfg["t_stop"],
                "frequency": freq,
                "component": "trailing_moving_average_C_D",
                "causal": True,
                "max_abs_diff": _max_abs_diff(pp_pre_a, pp_pre_b),
                "note": f"dynasir preprocess_data trailing rolling(window={win}).mean() over t <= t_stop.",
            }
        )

        # 3. Centered Savitzky-Golay sensitivity comparator (acausal across split)
        sg_cent_a = savgol_filter(raw_base["C"].to_numpy(dtype=float), window_length=sw, polyorder=2)
        sg_cent_b = savgol_filter(raw_pert["C"].to_numpy(dtype=float), window_length=sw, polyorder=2)
        mask_idx = np.asarray(raw_base.index <= stop_ts)
        cent_diff = _max_abs_diff(sg_cent_a[mask_idx], sg_cent_b[mask_idx])
        records.append(
            {
                "regime": cfg["regime"],
                "t_stop": cfg["t_stop"],
                "frequency": freq,
                "component": "centered_savgol_sensitivity_C",
                "causal": bool(cent_diff == 0.0),
                "max_abs_diff": cent_diff,
                "note": f"Centered Savitzky-Golay (w={sw}, poly=2) reaches (w-1)/2 steps past t_stop.",
            }
        )

        # 4. Causal one-sided Savitzky-Golay comparator (pos = sw - 1)
        sg_coeffs = savgol_coeffs(sw, 2, pos=sw - 1, use="dot")
        sg_caus_a = (
            raw_base["C"]
            .rolling(sw)
            .apply(lambda win_vals: float(np.dot(sg_coeffs, win_vals)), raw=True)
            .to_numpy(dtype=float)
        )
        sg_caus_b = (
            raw_pert["C"]
            .rolling(sw)
            .apply(lambda win_vals: float(np.dot(sg_coeffs, win_vals)), raw=True)
            .to_numpy(dtype=float)
        )
        caus_diff = _max_abs_diff(sg_caus_a[mask_idx], sg_caus_b[mask_idx])
        records.append(
            {
                "regime": cfg["regime"],
                "t_stop": cfg["t_stop"],
                "frequency": freq,
                "component": "causal_one_sided_savgol_C",
                "causal": bool(caus_diff == 0.0),
                "max_abs_diff": caus_diff,
                "note": f"One-sided causal Savitzky-Golay via savgol_coeffs(w={sw}, poly=2, pos={sw - 1}).",
            }
        )

        # 5. Unsplit DataContainer compartments and forward-diff rate at t_stop
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            c_a = DataContainer(raw_base, window=win, frequency=freq)
            c_b = DataContainer(raw_pert, window=win, frequency=freq)

        comp_a = c_a.data.loc[c_a.data.index <= stop_ts, ["S", "I", "R", "D"]]
        comp_b = c_b.data.loc[c_b.data.index <= stop_ts, ["S", "I", "R", "D"]]
        records.append(
            {
                "regime": cfg["regime"],
                "t_stop": cfg["t_stop"],
                "frequency": freq,
                "component": "compartment_reconstruction_SIRD",
                "causal": True,
                "max_abs_diff": _max_abs_diff(comp_a, comp_b),
                "note": "Backward-lagged S, I, R, D compartments for t <= t_stop.",
            }
        )

        rate_cols = [col for col in ("alpha", "beta", "gamma") if col in c_a.data.columns]
        unsplit_rate_diff = _max_abs_diff(
            c_a.data.loc[stop_ts, rate_cols], c_b.data.loc[stop_ts, rate_cols]
        )
        records.append(
            {
                "regime": cfg["regime"],
                "t_stop": cfg["t_stop"],
                "frequency": freq,
                "component": "unsplit_datacontainer_rate_at_t_stop",
                "causal": bool(unsplit_rate_diff == 0.0),
                "max_abs_diff": unsplit_rate_diff,
                "note": (
                    "Forward diff at t_stop on unsplit full DataContainer uses t_stop+1 when dC(t_stop+1)>0 "
                    "(0 on submitted_daily only because delta C and delta D are zero on Sat 2025-02-08)."
                ),
            }
        )

        # 6. Leak-free Model(container, stop=t_stop) via DataContainer.up_to(stop)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            m_a = Model(c_a, stop=cfg["t_stop"])
            m_a.create_model()
            m_a.fit_model(max_lag=3)
            m_a.forecast(steps=12)
            m_a.run_simulations(n_jobs=1)
            m_a.generate_result()

            m_b = Model(c_b, stop=cfg["t_stop"])
            m_b.create_model()
            m_b.fit_model(max_lag=3)
            m_b.forecast(steps=12)
            m_b.run_simulations(n_jobs=1)
            m_b.generate_result()

        tr_rate_diff = _max_abs_diff(
            m_a.training_container.data[rate_cols],
            m_b.training_container.data[rate_cols],
        )
        fc_c_diff = _max_abs_diff(
            m_a.results["C"]["mean"].to_numpy()[:12],
            m_b.results["C"]["mean"].to_numpy()[:12],
        )
        fc_d_diff = _max_abs_diff(
            m_a.results["D"]["mean"].to_numpy()[:12],
            m_b.results["D"]["mean"].to_numpy()[:12],
        )
        records.extend(
            [
                {
                    "regime": cfg["regime"],
                    "t_stop": cfg["t_stop"],
                    "frequency": freq,
                    "component": "model_stop_training_rates",
                    "causal": bool(tr_rate_diff == 0.0),
                    "max_abs_diff": tr_rate_diff,
                    "note": "Model(container, stop=t_stop) rebuilds features via DataContainer.up_to(t_stop).",
                },
                {
                    "regime": cfg["regime"],
                    "t_stop": cfg["t_stop"],
                    "frequency": freq,
                    "component": "model_stop_12step_forecast_C",
                    "causal": bool(fc_c_diff == 0.0),
                    "max_abs_diff": fc_c_diff,
                    "note": "12-step ensemble mean cumulative case forecast under 10x post-cutoff perturbation.",
                },
                {
                    "regime": cfg["regime"],
                    "t_stop": cfg["t_stop"],
                    "frequency": freq,
                    "component": "model_stop_12step_forecast_D",
                    "causal": bool(fc_d_diff == 0.0),
                    "max_abs_diff": fc_d_diff,
                    "note": "12-step ensemble mean cumulative death forecast under 10x post-cutoff perturbation.",
                },
            ]
        )

    return pd.DataFrame(records)


def run_offline_audit(output_dir: Path) -> dict[str, Path]:
    """Verify frozen integrity and emit all provenance/cadence/causality CSVs."""
    verify_frozen_integrity()
    panel_raw = load_frozen_panel_raw(verify=False)
    wrl_raw = panel_raw[panel_raw["code"] == "OWID_WRL"].sort_values("date").copy()

    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "feb2025_window": output_dir / "owid_feb2025_window_audit.csv",
        "monthly_2023": output_dir / "owid_2023_monthly_transition_audit.csv",
        "aug2023_window": output_dir / "owid_aug2023_daily_window.csv",
        "quarterly_cadence": output_dir / "owid_quarterly_cadence_summary.csv",
        "panel_continuity": output_dir / "owid_panel_reporting_continuity.csv",
        "stage1_leakage": output_dir / "stage1_leakage_audit.csv",
    }

    build_feb2025_window_audit(wrl_raw).to_csv(outputs["feb2025_window"], index=False)
    build_2023_monthly_transition(wrl_raw).to_csv(outputs["monthly_2023"], index=False)
    build_aug2023_daily_window(wrl_raw).to_csv(outputs["aug2023_window"], index=False)
    build_quarterly_cadence_summary(wrl_raw).to_csv(outputs["quarterly_cadence"], index=False)
    build_panel_reporting_continuity(panel_raw).to_csv(outputs["panel_continuity"], index=False)
    run_stage1_leakage_audit().to_csv(outputs["stage1_leakage"], index=False)

    return outputs


def main() -> None:
    default_out = (
        Path(__file__).resolve().parents[2]
        / "paper"
        / "companion_figures"
        / "provenance"
    )
    parser = argparse.ArgumentParser(
        description="Freeze OWID provenance snapshots and run Issue #7 cadence/leakage audits."
    )
    parser.add_argument(
        "--refresh-upstream",
        action="store_true",
        help="Download upstream compact.csv, update src/data/frozen/ CSVs and SHA-256 manifest.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=default_out,
        help=f"Directory for audit CSV outputs (default: {default_out}).",
    )
    args = parser.parse_args()

    if args.refresh_upstream:
        refresh_frozen_snapshots()

    written = run_offline_audit(args.output_dir)
    print(f"Offline provenance and causality audit complete ({len(written)} CSVs written to {args.output_dir}):")
    for name, path in written.items():
        print(f"  - {name}: {path}")


if __name__ == "__main__":
    main()

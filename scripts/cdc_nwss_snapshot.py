#!/usr/bin/env python
"""Freeze a weekly United States SARS-CoV-2 wastewater snapshot from CDC NWSS (#54).

Queries the public CDC Socrata endpoint ``2ew6-ywp6`` (NWSS Public SARS-CoV-2
Wastewater Metric Data) over 2020-07-01 through 2023-04-30, aggregates
population-weighted metrics onto complete Monday-to-Sunday ``W-SUN`` weeks
(each record with ``date_end`` enters only the Sunday week ending on or after
``date_end``, preserving strict weekly causality), writes
``src/data/frozen/cdc_nwss_usa_weekly.csv`` with LF line endings, and records
the SHA-256 digest and query provenance in
``src/data/frozen/nwss_provenance_manifest.json``.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

REPO_ROOT = Path(__file__).resolve().parents[2]
FROZEN_DIR = REPO_ROOT / "src" / "data" / "frozen"
OUT_CSV = FROZEN_DIR / "cdc_nwss_usa_weekly.csv"
OUT_MANIFEST = FROZEN_DIR / "nwss_provenance_manifest.json"

ENDPOINT = "https://data.cdc.gov/resource/2ew6-ywp6.json"
DATASET_ID = "2ew6-ywp6"
START_DATE = "2020-07-01"
END_DATE = "2023-04-30"
WEEK_GRID_START = "2020-01-12"
WEEK_GRID_END = "2023-04-30"


def fetch_nwss_rows(
    start_date: str = START_DATE,
    end_date: str = END_DATE,
    page_size: int = 50000,
) -> list[dict]:
    """Download NWSS metric rows in deterministic pages from data.cdc.gov."""
    rows: list[dict] = []
    offset = 0
    where = f"date_end >= '{start_date}' AND date_end <= '{end_date}'"
    select = "date_end,population_served,percentile,ptc_15d,detect_prop_15d"
    while True:
        params = {
            "$select": select,
            "$where": where,
            "$order": "date_end ASC",
            "$limit": page_size,
            "$offset": offset,
        }
        resp = requests.get(ENDPOINT, params=params, timeout=60)
        resp.raise_for_status()
        batch = resp.json()
        if not batch:
            break
        rows.extend(batch)
        if len(batch) < page_size:
            break
        offset += page_size
    return rows


def aggregate_weekly_nwss(rows: list[dict]) -> pd.DataFrame:
    """Aggregate site-level NWSS records to complete W-SUN weeks causally."""
    df = pd.DataFrame(rows)
    df["date_end"] = pd.to_datetime(df["date_end"])
    for col in ("population_served", "percentile", "ptc_15d", "detect_prop_15d"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Sentinel -99 / missing values in CDC NWSS represent unavailable percentiles
    df.loc[df["percentile"] < 0.0, "percentile"] = np.nan
    df.loc[df["percentile"] > 100.0, "percentile"] = np.nan
    df.loc[df["detect_prop_15d"] < 0.0, "detect_prop_15d"] = np.nan
    df["pop"] = df["population_served"].fillna(0.0).clip(lower=0.0)
    # Assign each date_end to the Sunday ending its Monday-Sunday week
    days_to_sun = (6 - df["date_end"].dt.dayofweek) % 7
    df["week_end"] = df["date_end"] + pd.to_timedelta(days_to_sun, unit="D")

    records = []
    grid = pd.date_range(WEEK_GRID_START, WEEK_GRID_END, freq="W-SUN")
    grouped = dict(tuple(df.groupby("week_end")))
    for wk in grid:
        sub = grouped.get(wk)
        if sub is None or sub.empty:
            records.append(
                {
                    "date": wk.strftime("%Y-%m-%d"),
                    "ww_percentile": np.nan,
                    "ww_detect_prop": np.nan,
                    "n_sites": 0,
                    "pop_served": 0.0,
                }
            )
            continue
        valid_p = sub.dropna(subset=["percentile"])
        if valid_p.empty:
            ww_pct = np.nan
        elif float(valid_p["pop"].sum()) > 0.0:
            w = valid_p["pop"].to_numpy(dtype=float)
            ww_pct = float(np.average(valid_p["percentile"].to_numpy(dtype=float), weights=w))
        else:
            ww_pct = float(valid_p["percentile"].mean())

        valid_d = sub.dropna(subset=["detect_prop_15d"])
        if valid_d.empty:
            ww_det = np.nan
        elif float(valid_d["pop"].sum()) > 0.0:
            w_d = valid_d["pop"].to_numpy(dtype=float)
            ww_det = float(np.average(valid_d["detect_prop_15d"].to_numpy(dtype=float), weights=w_d))
        else:
            ww_det = float(valid_d["detect_prop_15d"].mean())

        records.append(
            {
                "date": wk.strftime("%Y-%m-%d"),
                "ww_percentile": round(ww_pct, 6) if np.isfinite(ww_pct) else np.nan,
                "ww_detect_prop": round(ww_det, 6) if np.isfinite(ww_det) else np.nan,
                "n_sites": int(len(sub)),
                "pop_served": round(float(sub["pop"].sum()), 1),
            }
        )

    out = pd.DataFrame(records)
    # Causal forward-fill after surveillance begins, 0.0 before first observation
    out["ww_percentile"] = out["ww_percentile"].ffill().fillna(0.0)
    out["ww_detect_prop"] = out["ww_detect_prop"].ffill().fillna(0.0)
    return out


def main() -> None:
    FROZEN_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Fetching CDC NWSS dataset {DATASET_ID} ({START_DATE} to {END_DATE})...")
    rows = fetch_nwss_rows()
    print(f"Fetched {len(rows)} site-level records; aggregating to W-SUN weeks...")
    weekly = aggregate_weekly_nwss(rows)
    csv_text = weekly.to_csv(index=False, lineterminator="\n")
    OUT_CSV.write_bytes(csv_text.encode("utf-8"))
    sha256 = hashlib.sha256(OUT_CSV.read_bytes()).hexdigest()

    manifest = {
        "dataset": "CDC NWSS Public SARS-CoV-2 Wastewater Metric Data",
        "dataset_id": DATASET_ID,
        "endpoint": ENDPOINT,
        "retrieved_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "query_start_date": START_DATE,
        "query_end_date": END_DATE,
        "week_grid_start": WEEK_GRID_START,
        "week_grid_end": WEEK_GRID_END,
        "raw_records_fetched": len(rows),
        "weekly_rows": int(len(weekly)),
        "csv_filename": OUT_CSV.name,
        "sha256": sha256,
    }
    OUT_MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {OUT_CSV} ({len(weekly)} rows, sha256={sha256[:12]}...)")


if __name__ == "__main__":
    main()

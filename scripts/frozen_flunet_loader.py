"""Offline loader and SHA-256 integrity verifier for the frozen WHO FluNet extract.

The second pathogen of Issue `#13` is seasonal influenza in the United States:
weekly counts of laboratory-confirmed influenza positives (``INF_ALL``)
reported to WHO FluNet. ``flunet_snapshot.py`` downloaded every United States
record once and froze it in ``src/data/frozen/flunet_usa_raw.csv``; this module
reads that file without network access, checks it against
``flunet_provenance_manifest.json``, and turns it into dynasir's cumulative
``[C, D, N]`` frame.

Series definition (``SERIES_DEFINITION``):
- Week ``t`` is the ISO week (Monday to Sunday); the frame is indexed by its
  Sunday, like the weekly COVID-19 series (``W-SUN``).
- Weekly positives are ``INF_ALL`` summed over the origin sources of the week.
  From the week starting 2015-10-05 the United States reports two sources
  (``SENTINEL`` and ``NONSENTINEL``); before that FluNet holds one
  undifferentiated record per week with about half the processed specimens of
  the later sum, a level shift. Windows must therefore start on or after
  2015-10-05, which ``load_frozen_flunet`` enforces.
- ``C(t)`` is the cumulative sum of weekly positives from the first week of
  the window, ``D(t) = 0`` (FluNet records no deaths), and ``N`` is the
  United States population of the pinned OWID panel, held constant. Over the
  evaluation window cumulative positives stay below 0.3% of ``N``, so the
  mixing factor ``S/N`` is above 0.997 and the choice of ``N`` is immaterial.

Positives are laboratory confirmations, not infections: they also move with
testing volume, which grew over the window.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

API_BASE_URL = "https://xmart-api-public.who.int/FLUMART"
API_ENTITY = "VIW_FNT"
COUNTRY_FILTER = "COUNTRY_CODE eq 'USA'"
ISO_CODE = "USA"

FROZEN_DIR = SCRIPT_DIR.parent / "data" / "frozen"
FROZEN_CSV_NAME = "flunet_usa_raw.csv"
MANIFEST_PATH = FROZEN_DIR / "flunet_provenance_manifest.json"

# First ISO week (Monday) with the two-source reporting used throughout the window.
TWO_SOURCE_START = "2015-10-05"
TWO_SOURCES: tuple[str, ...] = ("NONSENTINEL", "SENTINEL")
POSITIVES_COLUMN = "INF_ALL"

SERIES_DEFINITION: dict[str, str] = {
    "index": "Sunday ending each ISO week (W-SUN); ISO_WEEKSTARTDATE + 6 days",
    "weekly_positives": "INF_ALL summed over the origin sources of the ISO week",
    "C": "cumulative weekly positives from the first week of the evaluation window",
    "D": "0 (FluNet records no deaths)",
    "N": "United States population of the pinned OWID panel (owid_panel_raw_daily.csv), constant",
    "two_source_start": TWO_SOURCE_START,
}


def sha256_file(path: Path) -> str:
    """Hex SHA-256 digest of a file on disk."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_frozen_integrity(manifest_path: Path = MANIFEST_PATH) -> dict:
    """Check the SHA-256 digest and row count of the frozen FluNet CSV."""
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Frozen FluNet provenance manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    files_meta = manifest.get("files", {})
    if FROZEN_CSV_NAME not in files_meta:
        raise RuntimeError(f"The FluNet manifest does not track {FROZEN_CSV_NAME}")
    for fname, meta in files_meta.items():
        fpath = manifest_path.parent / fname
        if not fpath.is_file():
            raise RuntimeError(f"Missing frozen data file: {fpath}")
        actual = sha256_file(fpath)
        if actual != meta["sha256"]:
            raise RuntimeError(
                f"SHA-256 mismatch for {fname}: expected {meta['sha256']}, got {actual}"
            )
        n_rows = len(pd.read_csv(fpath, low_memory=False))
        if n_rows != int(meta["rows"]):
            raise RuntimeError(f"Row count mismatch for {fname}: expected {meta['rows']}, got {n_rows}")
    return manifest


def load_flunet_records(verify: bool = True) -> pd.DataFrame:
    """The frozen United States FluNet records (one row per ISO week and origin source)."""
    if verify:
        verify_frozen_integrity()
    df = pd.read_csv(FROZEN_DIR / FROZEN_CSV_NAME, low_memory=False)
    df["ISO_WEEKSTARTDATE"] = pd.to_datetime(df["ISO_WEEKSTARTDATE"])
    return df


def weekly_positives(records: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    """Weekly positives and specimens of the ISO weeks whose Sunday lies in ``[start, end]``.

    Input: FluNet records and inclusive Sunday bounds. Output: a frame indexed
    by Sunday with ``positives``, ``specimens_processed``, and ``n_sources``.
    Raises if a week is missing, if a week does not carry exactly the two
    origin sources, or if a positive count is missing or negative.
    """
    start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
    if start_ts.dayofweek != 6 or end_ts.dayofweek != 6:
        raise ValueError("Window bounds must be Sundays (ends of ISO weeks)")
    if start_ts - pd.Timedelta(days=6) < pd.Timestamp(TWO_SOURCE_START):
        raise ValueError(
            f"Window starts before {TWO_SOURCE_START}, when FluNet switched to two origin sources"
        )
    rec = records.copy()
    rec["week_end"] = rec["ISO_WEEKSTARTDATE"] + pd.Timedelta(days=6)
    rec = rec[(rec["week_end"] >= start_ts) & (rec["week_end"] <= end_ts)]
    if rec[POSITIVES_COLUMN].isna().any():
        raise RuntimeError("A FluNet record in the window has no positive count")
    if (rec[POSITIVES_COLUMN] < 0).any():
        raise RuntimeError("A FluNet record in the window has a negative positive count")
    sources = rec.groupby("week_end")["ORIGIN_SOURCE"].apply(lambda s: tuple(sorted(s)))
    if (sources != TWO_SOURCES).any():
        bad = sources[sources != TWO_SOURCES].index[0].date()
        raise RuntimeError(f"Week ending {bad} does not carry exactly the sources {TWO_SOURCES}")
    weekly = rec.groupby("week_end").agg(
        positives=(POSITIVES_COLUMN, "sum"),
        specimens_processed=("SPEC_PROCESSED_NB", "sum"),
        n_sources=("ORIGIN_SOURCE", "size"),
    )
    expected = pd.date_range(start_ts, end_ts, freq="W-SUN")
    if not weekly.index.equals(expected):
        missing = expected.difference(weekly.index)
        raise RuntimeError(f"{len(missing)} ISO weeks are missing from the FluNet window")
    weekly.index = pd.DatetimeIndex(weekly.index, name="date", freq="W-SUN")
    return weekly.astype({"positives": float, "specimens_processed": float, "n_sources": int})


def owid_population(verify: bool = True) -> float:
    """United States population of the pinned OWID panel (constant within the panel)."""
    from frozen_owid_loader import load_frozen_owid

    pop = load_frozen_owid(iso_code=ISO_CODE, cadence="raw_daily_full", verify=verify)["N"]
    values = np.unique(pop.to_numpy(dtype=float))
    if len(values) != 1:
        raise RuntimeError("The pinned OWID population of the United States is not constant")
    return float(values[0])


def load_frozen_flunet(start: str, end: str, verify: bool = True) -> pd.DataFrame:
    """Cumulative ``[C, D, N]`` influenza frame of the United States on ISO weeks.

    ``start`` and ``end`` are the Sundays of the first and the last ISO week of
    the window (inclusive). See the module docstring for the definitions.
    """
    weekly = weekly_positives(load_flunet_records(verify=verify), start, end)
    frame = pd.DataFrame(
        {
            "C": weekly["positives"].cumsum().to_numpy(dtype=float),
            "D": 0.0,
            "N": owid_population(verify=verify),
        },
        index=weekly.index,
    )
    frame.index.freq = "W-SUN"
    return frame

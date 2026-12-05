"""Offline loader and SHA-256 integrity verifier for frozen OWID COVID-19 inputs.

Provides reproducible access to the pinned Our World in Data compact CSV extract
stored in ``src/data/frozen/`` without performing live network requests during
model evaluation or unit tests.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Literal

import pandas as pd

OWID_COMPACT_URL = "https://catalog.ourworldindata.org/garden/covid/latest/compact/compact.csv"
OWID_LEGACY_URL = "https://covid.ourworldindata.org/data/owid-covid-data.csv"

PANEL_CODES: tuple[str, ...] = (
    "OWID_WRL",
    "GBR",
    "IND",
    "JPN",
    "MEX",
    "BRA",
    "ZAF",
    "USA",
)

VERIFIED_DAILY_END = "2023-04-30"
PRE_AUG2023_DAILY_END = "2023-07-31"
SUBMITTED_END_DATE = "2026-05-17"

FROZEN_DIR = Path(__file__).resolve().parent.parent / "data" / "frozen"
MANIFEST_PATH = FROZEN_DIR / "owid_provenance_manifest.json"

CadenceType = Literal[
    "daily_verified",
    "daily_pre_aug2023",
    "weekly_2020_2026",
    "raw_daily_full",
]


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 digest of a file on disk."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_frozen_integrity(manifest_path: Path = MANIFEST_PATH) -> dict:
    """Verify SHA-256 checksums and row counts for every frozen OWID CSV."""
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Frozen OWID provenance manifest not found: {manifest_path}"
        )

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    files_meta = manifest.get("files", {})
    if not files_meta:
        raise RuntimeError("Provenance manifest contains no tracked files.")

    base_dir = manifest_path.parent
    for fname, meta in files_meta.items():
        fpath = base_dir / fname
        if not fpath.is_file():
            raise RuntimeError(f"Missing frozen data file: {fpath}")
        actual_sha = sha256_file(fpath)
        expected_sha = meta["sha256"]
        if actual_sha != expected_sha:
            raise RuntimeError(
                f"SHA-256 mismatch for {fname}: expected {expected_sha}, got {actual_sha}"
            )
        df = pd.read_csv(fpath)
        if len(df) != int(meta["rows"]):
            raise RuntimeError(
                f"Row count mismatch for {fname}: expected {meta['rows']}, got {len(df)}"
            )
    return manifest


def resample_cumulative_weekly_wsun(df_daily_sird: pd.DataFrame) -> pd.DataFrame:
    """Convert daily cumulative SIRD columns to complete Mon-Sun W-SUN weeks.

    Only full 7-day Monday-to-Sunday ISO weeks are retained, eliminating
    partial edge weeks at the beginning or end of the daily record.
    """
    if not isinstance(df_daily_sird.index, pd.DatetimeIndex):
        raise TypeError("df_daily_sird must be indexed by a DatetimeIndex")

    ordered = df_daily_sird[["C", "D", "N"]].sort_index()
    mondays = ordered.index[ordered.index.dayofweek == 0]
    sundays = ordered.index[ordered.index.dayofweek == 6]
    if len(mondays) == 0 or len(sundays) == 0:
        raise ValueError("Input series does not span at least one full Mon-Sun week")

    first_monday = mondays.min()
    last_sunday = sundays.max()
    if first_monday > last_sunday:
        raise ValueError("Input series has no complete Mon-Sun week")

    clipped = ordered.loc[(ordered.index >= first_monday) & (ordered.index <= last_sunday)]
    counts = clipped.resample("W-SUN").count()
    complete_weeks = (counts["C"] == 7) & (counts["D"] == 7) & (counts["N"] == 7)
    weekly = clipped.resample("W-SUN").last().loc[complete_weeks].copy()
    weekly.index.name = "date"
    weekly.index.freq = "W-SUN"
    return weekly


def to_sird_frame(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Project raw compact OWID columns to dynasir's [C, D, N] DatetimeIndex format."""
    frame = df_raw.copy()
    frame["date"] = pd.to_datetime(frame["date"])
    frame = frame.sort_values("date").set_index("date")
    sird = frame[["total_cases", "total_deaths", "population"]].rename(
        columns={"total_cases": "C", "total_deaths": "D", "population": "N"}
    )
    # Country records include 2020-01-01..2020-01-03 with NaN cases/deaths before WHO reporting started.
    sird = sird.dropna(subset=["C", "D", "N"]).copy()
    sird.index.name = "date"
    return sird


def load_frozen_panel_raw(verify: bool = True) -> pd.DataFrame:
    """Load the pinned multi-entity daily raw table across all 8 panel codes."""
    if verify:
        verify_frozen_integrity()
    panel_path = FROZEN_DIR / "owid_panel_raw_daily.csv"
    return pd.read_csv(panel_path)


def _is_daily_index(index: pd.DatetimeIndex) -> bool:
    """Return True when ``index`` is strictly daily-spaced.

    ``pd.infer_freq`` needs at least three dates and raises ``ValueError``
    otherwise, so short slices (zero, one or two dates, for example a cutoff
    before the series starts) are checked directly: an empty or single-date
    index is compatible with a daily frequency, and two dates must be exactly
    one day apart.
    """
    if len(index) >= 3:
        return pd.infer_freq(index) == "D"
    if len(index) == 2:
        return bool(index[1] - index[0] == pd.Timedelta(days=1))
    return True


def load_frozen_owid(
    iso_code: str = "OWID_WRL",
    cadence: CadenceType = "weekly_2020_2026",
    end_date: str | None = None,
    verify: bool = True,
    as_sird: bool = True,
) -> pd.DataFrame:
    """Load an immutable, offline-verified OWID series for a panel entity and cadence.

    Parameters
    ----------
    iso_code : str
        Entity ISO/OWID code in ``PANEL_CODES``.
    cadence : {'daily_verified', 'daily_pre_aug2023', 'weekly_2020_2026', 'raw_daily_full'}
        - ``daily_verified``: daily observations through 2023-04-30 (pre-WHO PHEIC end).
        - ``daily_pre_aug2023``: daily observations through 2023-07-31 (transitional slice).
        - ``weekly_2020_2026``: complete Mon-Sun W-SUN weekly snapshots across 2020-2026.
        - ``raw_daily_full``: full frozen daily series (optionally raw columns when ``as_sird=False``).
    end_date : str, optional
        Inclusive ISO cutoff date applied after cadence selection.
    verify : bool
        When True (default), verify SHA-256 and row counts against ``owid_provenance_manifest.json``.
    as_sird : bool
        When True (default), return ``['C', 'D', 'N']`` with a DatetimeIndex named ``'date'``.
    """
    if iso_code not in PANEL_CODES:
        raise ValueError(f"Unsupported iso_code '{iso_code}'. Must be one of {PANEL_CODES}.")

    valid_cadences = {"daily_verified", "daily_pre_aug2023", "weekly_2020_2026", "raw_daily_full"}
    if cadence not in valid_cadences:
        raise ValueError(f"Unsupported cadence '{cadence}'. Must be one of {sorted(valid_cadences)}.")

    if verify:
        verify_frozen_integrity()

    if iso_code == "OWID_WRL" and as_sird and cadence != "raw_daily_full":
        file_map = {
            "daily_verified": FROZEN_DIR / "owid_wrl_daily_verified_2020_20230430.csv",
            "daily_pre_aug2023": FROZEN_DIR / "owid_wrl_daily_pre_aug2023_2020_20230731.csv",
            "weekly_2020_2026": FROZEN_DIR / "owid_wrl_weekly_2020_2026.csv",
        }
        df = pd.read_csv(file_map[cadence])
        df["date"] = pd.to_datetime(df["date"])
        df = df.set_index("date").sort_index()
        df.index.name = "date"
        if cadence == "weekly_2020_2026":
            df.index.freq = "W-SUN"
        else:
            df.index.freq = "D"
    else:
        raw_panel = pd.read_csv(FROZEN_DIR / "owid_panel_raw_daily.csv")
        entity_raw = raw_panel[raw_panel["code"] == iso_code].sort_values("date").copy()
        if as_sird:
            df = to_sird_frame(entity_raw)
            if cadence == "daily_verified":
                df = df.loc[df.index <= pd.Timestamp(VERIFIED_DAILY_END)].copy()
                df.index.freq = "D"
            elif cadence == "daily_pre_aug2023":
                df = df.loc[df.index <= pd.Timestamp(PRE_AUG2023_DAILY_END)].copy()
                df.index.freq = "D"
            elif cadence == "weekly_2020_2026":
                df = resample_cumulative_weekly_wsun(df)
            else:
                df.index.freq = "D"
        else:
            if cadence == "weekly_2020_2026":
                raise ValueError("as_sird=False cannot be combined with cadence='weekly_2020_2026'")
            entity_raw["date"] = pd.to_datetime(entity_raw["date"])
            df = entity_raw.set_index("date").sort_index()
            df.index.name = "date"
            if cadence == "daily_verified":
                df = df.loc[df.index <= pd.Timestamp(VERIFIED_DAILY_END)].copy()
            elif cadence == "daily_pre_aug2023":
                df = df.loc[df.index <= pd.Timestamp(PRE_AUG2023_DAILY_END)].copy()

    if end_date is not None:
        df = df.loc[df.index <= pd.Timestamp(end_date)].copy()
        if as_sird and cadence in {"daily_verified", "daily_pre_aug2023", "raw_daily_full"}:
            if _is_daily_index(df.index):
                df.index.freq = "D"

    return df

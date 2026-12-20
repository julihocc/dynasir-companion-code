"""Loader and SHA-256 verifier for the frozen CDC NWSS weekly snapshot (#54)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
FROZEN_DIR = REPO_ROOT / "src" / "data" / "frozen"
NWSS_CSV_PATH = FROZEN_DIR / "cdc_nwss_usa_weekly.csv"
NWSS_MANIFEST_PATH = FROZEN_DIR / "nwss_provenance_manifest.json"


def load_frozen_nwss_weekly(verify_hash: bool = True) -> pd.DataFrame:
    """Load the frozen weekly US SARS-CoV-2 wastewater series (W-SUN)."""
    if not NWSS_CSV_PATH.is_file():
        raise FileNotFoundError(f"Missing frozen NWSS snapshot: {NWSS_CSV_PATH}")
    if verify_hash:
        if not NWSS_MANIFEST_PATH.is_file():
            raise FileNotFoundError(f"Missing NWSS manifest: {NWSS_MANIFEST_PATH}")
        manifest = json.loads(NWSS_MANIFEST_PATH.read_text(encoding="utf-8"))
        actual = hashlib.sha256(NWSS_CSV_PATH.read_bytes()).hexdigest()
        expected = manifest["sha256"]
        if actual != expected:
            raise ValueError(
                f"NWSS SHA-256 mismatch: expected {expected}, got {actual}"
            )
    df = pd.read_csv(NWSS_CSV_PATH, parse_dates=["date"]).set_index("date")
    df.index = pd.DatetimeIndex(df.index, freq="W-SUN")
    return df

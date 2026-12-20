"""Provenance and integrity tests for the frozen CDC NWSS wastewater snapshot (#54)."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = REPO_ROOT / "src" / "scripts"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from frozen_nwss_loader import NWSS_CSV_PATH, NWSS_MANIFEST_PATH, load_frozen_nwss_weekly


def test_nwss_manifest_sha256_and_schema() -> None:
    manifest = json.loads(NWSS_MANIFEST_PATH.read_text(encoding="utf-8"))
    actual = hashlib.sha256(NWSS_CSV_PATH.read_bytes()).hexdigest()
    assert actual == manifest["sha256"]

    df = load_frozen_nwss_weekly(verify_hash=True)
    assert isinstance(df.index, pd.DatetimeIndex)
    assert df.index.is_monotonic_increasing
    assert len(df) == manifest["weekly_rows"]
    assert np.isfinite(df["ww_percentile"].to_numpy()).all()
    assert (df["ww_percentile"] >= 0.0).all() and (df["ww_percentile"] <= 100.0).all()


def test_nwss_cited_in_references_and_manuscript() -> None:
    bib = (REPO_ROOT / "paper" / "references.bib").read_text(encoding="utf-8")
    article = (REPO_ROOT / "paper" / "article.tex").read_text(encoding="utf-8")
    assert "cdc2026nwss" in bib
    assert "cdc2026nwss" in article

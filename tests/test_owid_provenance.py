"""Unit and regression tests for frozen OWID provenance and Stage 1 causality (Issue #7)."""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import pandas as pd
import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from dynasir import DataContainer  # noqa: E402
from frozen_owid_loader import (  # noqa: E402
    PANEL_CODES,
    PRE_AUG2023_DAILY_END,
    SUBMITTED_END_DATE,
    VERIFIED_DAILY_END,
    load_frozen_owid,
    verify_frozen_integrity,
)
from owid_provenance_audit import run_stage1_leakage_audit  # noqa: E402


def test_frozen_manifest_integrity() -> None:
    manifest = verify_frozen_integrity()
    assert tuple(manifest["panel_codes"]) == PANEL_CODES
    assert set(manifest["files"].keys()) == {
        "owid_panel_raw_daily.csv",
        "owid_wrl_daily_verified_2020_20230430.csv",
        "owid_wrl_daily_pre_aug2023_2020_20230731.csv",
        "owid_wrl_weekly_2020_2026.csv",
    }


def test_owid_wrl_daily_and_submitted_span() -> None:
    verified = load_frozen_owid("OWID_WRL", cadence="daily_verified")
    assert verified.index.min() == pd.Timestamp("2020-01-04")
    assert verified.index.max() == pd.Timestamp(VERIFIED_DAILY_END)
    assert (verified.index.to_series().diff().dropna() == pd.Timedelta(days=1)).all()
    assert not verified.isna().any().any()

    pre_aug = load_frozen_owid("OWID_WRL", cadence="daily_pre_aug2023")
    assert pre_aug.index.max() == pd.Timestamp(PRE_AUG2023_DAILY_END)
    assert (pre_aug.index.to_series().diff().dropna() == pd.Timedelta(days=1)).all()
    assert not pre_aug.isna().any().any()

    submitted_raw = load_frozen_owid(
        "OWID_WRL", cadence="raw_daily_full", end_date=SUBMITTED_END_DATE
    )
    assert len(submitted_raw) == 2326
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        submitted_container = DataContainer(submitted_raw, window=7)
    assert len(submitted_container.data) == 2319


def test_owid_wrl_native_weekly_eliminates_step_carried_zeros() -> None:
    weekly = load_frozen_owid("OWID_WRL", cadence="weekly_2020_2026")
    assert (weekly.index.dayofweek == 6).all()
    assert (weekly.index.to_series().diff().dropna() == pd.Timedelta(days=7)).all()
    assert (weekly["C"].diff().dropna() > 0).all()
    assert (weekly["D"].diff().dropna() > 0).all()

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        weekly_container = DataContainer(weekly, window=3, frequency="W")
    assert weekly_container.frequency == "W"
    assert len(weekly_container.data) == len(weekly) - 3


@pytest.mark.parametrize("iso_code", PANEL_CODES)
def test_all_panel_entities_load_cleanly(iso_code: str) -> None:
    for cadence, expected_max in (
        ("daily_verified", VERIFIED_DAILY_END),
        ("daily_pre_aug2023", PRE_AUG2023_DAILY_END),
    ):
        df = load_frozen_owid(iso_code, cadence=cadence)
        assert not df.empty
        assert not df.isna().any().any()
        assert df.index.max() == pd.Timestamp(expected_max)

    weekly = load_frozen_owid(iso_code, cadence="weekly_2020_2026")
    assert not weekly.empty
    assert not weekly.isna().any().any()
    assert (weekly.index.dayofweek == 6).all()
    assert (weekly.index.to_series().diff().dropna() == pd.Timedelta(days=7)).all()


def test_stage1_and_model_stop_causality_under_10x_perturbation() -> None:
    audit_df = run_stage1_leakage_audit()

    zero_leak_components = {
        "raw_pre_cutoff_input",
        "trailing_moving_average_C_D",
        "causal_one_sided_savgol_C",
        "compartment_reconstruction_SIRD",
        "model_stop_training_rates",
        "model_stop_12step_forecast_C",
        "model_stop_12step_forecast_D",
    }
    for comp in zero_leak_components:
        sub = audit_df[audit_df["component"] == comp]
        assert len(sub) == 3, f"Expected 3 regimes for {comp}"
        assert (sub["max_abs_diff"] == 0.0).all(), f"Non-zero leakage detected in {comp}: {sub}"
        assert sub["causal"].all()

    centered = audit_df[audit_df["component"] == "centered_savgol_sensitivity_C"]
    assert (centered["max_abs_diff"] > 0.0).all()
    assert not centered["causal"].any()

    unsplit = audit_df[audit_df["component"] == "unsplit_datacontainer_rate_at_t_stop"]
    verified_unsplit = unsplit[unsplit["regime"] == "verified_daily"]["max_abs_diff"].iloc[0]
    weekly_unsplit = unsplit[unsplit["regime"] == "native_weekly"]["max_abs_diff"].iloc[0]
    assert verified_unsplit > 0.0
    assert weekly_unsplit > 0.0

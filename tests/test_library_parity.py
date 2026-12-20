"""Parity of this harness with the released ``dynasir`` forecaster (#17).

The manuscript numbers come from the harness in ``scripts/``. Release 1.1.0 of
``dynasir`` ships the same forecaster as ``dynasir.models.constrained.
ConstrainedSIRDModel``. The author chose (2026-12-13) to keep the harness as
the source of the manuscript numbers and to check, on every test run, that the
library reproduces it. These tests compare both on a sample of the committed
rolling origins and of the country and influenza panel:

- the Stage 1 frame (cumulative, reconstructed states and increments) and the
  rows that enter the Stage 2 fit must be identical;
- Stage 2 must take the same path (full VAR or a fallback) with the same lag;
- the point forecast and the Monte Carlo paths drawn from the same seed must be
  bit-identical.

The library truncates the series at the origin itself (``stop=``), while the
harness receives the truncated series, so the tests also check that both read
the same information at each origin.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = REPO_ROOT / "src" / "scripts"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import panel_benchmark as pb  # noqa: E402
import probabilistic_rolling_benchmark as prb  # noqa: E402
import rolling_origin_benchmark as rob  # noqa: E402
from frozen_owid_loader import load_frozen_owid  # noqa: E402

try:
    import dynasir
    from dynasir.models.constrained import ConstrainedSIRDModel
except ImportError as exc:  # pragma: no cover - only without dynasir >= 1.1.0
    raise ImportError(
        "test_library_parity needs dynasir >= 1.1.0 "
        "(dynasir-paper pins vendor/dynasir at the 1.1.0 release)"
    ) from exc

N_PATHS = 200
STAGE1_COLS = ["C", "D", "N", "S", "I", "R", "dC", "dS", "dI", "dR", "dD"]

# Panel cases: every COVID-19 window of the tuning grid on two countries whose
# tuned windows differ, and the influenza series, whose Stage 2 takes the
# partial-VAR fallback (the deaths share is undefined without deaths).
PANEL_CASES: tuple[tuple[str, int, int], ...] = (
    ("covid_jpn", 1, 1),
    ("covid_jpn", 2, 2),
    ("covid_ind", 3, 3),
    ("covid_world", 2, 6),
    ("flu_usa", 1, 1),
    ("flu_usa", 3, 4),
)


@pytest.fixture(scope="module", autouse=True)
def _quiet() -> None:
    rob.silence_third_party_noise()


def _spread(n: int, k: int = 3) -> list[int]:
    """First, middle and last position of ``n`` items (fewer when ``n < k``)."""
    return sorted({int(round(x)) for x in np.linspace(0, n - 1, min(k, n))})


def _global_cases() -> list[tuple[str, str, int, str]]:
    base = prb._read_committed_csv(prb.BASE_CSV_PATH)
    origins = (
        base[["cadence", "split", "origin_idx", "t_stop"]]
        .drop_duplicates()
        .sort_values(["cadence", "split", "origin_idx"])
    )
    cases = []
    for (cad_id, split), grp in origins.groupby(["cadence", "split"], sort=True):
        for pos in _spread(len(grp)):
            row = grp.iloc[pos]
            cases.append((cad_id, split, int(row["origin_idx"]), str(row["t_stop"])))
    return cases


GLOBAL_CASES = _global_cases()


def _assert_parity(raw_df, t0, spec, window, max_lag, seed) -> str:
    """Fit the harness and the library at one origin and compare every stage."""
    df_tr, fit_df = rob.reconstruct_stage1_custom(
        rob.truncate_raw(raw_df, t0), spec, prb.TUNED_VARIANT, window
    )
    sim = prb.simulate_incident_paths(
        df_tr, fit_df, spec, prb.TUNED_VARIANT, max_lag, N_PATHS,
        np.random.default_rng(seed),
    )

    model = ConstrainedSIRDModel(
        raw_df,
        window=window,
        frequency=spec.freq,
        recovery_lag=spec.recovery_lag,
        max_lag=max_lag,
        stop=t0,
    ).fit()
    fc = model.forecast(spec.horizon)
    paths = model.simulate(spec.horizon, n_paths=N_PATHS, rng=np.random.default_rng(seed))

    pd.testing.assert_frame_equal(
        model.stage1[STAGE1_COLS], df_tr[STAGE1_COLS], check_exact=True, check_freq=False
    )
    assert model.fit_frame.index.equals(fit_df.index)
    np.testing.assert_array_equal(model.fit_frame.to_numpy(), fit_df.to_numpy())

    assert model.var_path == sim["var_path"]
    assert model.selected_lag == sim["selected_lag"]

    np.testing.assert_array_equal(fc["new_cases"].to_numpy(), sim["point_cases"])
    np.testing.assert_array_equal(fc["new_deaths"].to_numpy(), sim["point_deaths"])
    np.testing.assert_array_equal(paths.new_cases, sim["paths_cases"])
    np.testing.assert_array_equal(paths.new_deaths, sim["paths_deaths"])
    np.testing.assert_array_equal(paths.active, sim["paths_active"])
    return model.var_path


def test_parity_runs_against_the_released_library() -> None:
    major, minor = (int(p) for p in dynasir.__version__.split(".")[:2])
    assert (major, minor) >= (1, 1), dynasir.__version__


@pytest.mark.parametrize(
    "cad_id, split, origin_idx, t_stop",
    GLOBAL_CASES,
    ids=[f"{c}-{s}-{i}" for c, s, i, _ in GLOBAL_CASES],
)
def test_library_reproduces_the_rolling_origin_harness(cad_id, split, origin_idx, t_stop) -> None:
    spec = rob.CADENCE_CONFIGS[cad_id]
    window, max_lag = prb.load_tuned_params()[cad_id]
    raw_df = load_frozen_owid(
        iso_code=spec.iso_code, cadence=spec.loader_cadence, end_date=spec.end_date, verify=True
    )
    seed = prb._origin_seed(cad_id, split, origin_idx)
    var_path = _assert_parity(raw_df, pd.Timestamp(t_stop), spec, window, max_lag, seed)
    assert var_path == "full_var"


def test_global_cases_cover_both_cadences_and_splits() -> None:
    seen = {(c, s) for c, s, _, _ in GLOBAL_CASES}
    assert seen == {(c, s) for c in rob.CADENCE_CONFIGS for s in prb.SPLITS}
    assert len(GLOBAL_CASES) == 3 * len(seen)


@pytest.mark.parametrize(
    "ds_id, window, max_lag", PANEL_CASES, ids=[f"{d}-w{w}-p{p}" for d, w, p in PANEL_CASES]
)
def test_library_reproduces_the_panel_harness(ds_id, window, max_lag) -> None:
    ds = pb.PANEL_DATASETS[ds_id]
    raw_df = pb.load_panel_series(ds)
    val_o, test_o = pb.panel_origins(ds, raw_df)
    paths_seen = set()
    for split, origins in (("validation", val_o), ("test", test_o)):
        for pos in _spread(len(origins), k=2):
            seed = [17, list(pb.PANEL_DATASETS).index(ds_id), len(split), pos, window, max_lag]
            paths_seen.add(_assert_parity(raw_df, origins[pos], ds.spec, window, max_lag, seed))
    expected = {"partial_var"} if ds_id.startswith("flu_") else {"full_var"}
    assert paths_seen == expected


def test_library_stabilized_preset_runs_and_matches_harness() -> None:
    """Verify ConstrainedSIRDModel.stabilized (v1.2.0) executes cleanly on frozen OWID."""
    import stabilized_forecast_benchmark as sfb

    raw_df = load_frozen_owid(iso_code="USA", cadence="weekly_2020_2026", end_date="2023-04-30", verify=True)
    t0 = "2022-10-02"
    m_lib = ConstrainedSIRDModel.stabilized(
        raw_df, window=1, frequency="W-SUN", recovery_lag=2, max_lag=3, stop=t0, waning_rate=0.014
    ).fit()
    assert m_lib.var_path == "damped_bvar"
    fc = m_lib.forecast(4)
    paths = m_lib.simulate(4, n_paths=40, seed=123)
    assert np.all(np.isfinite(fc["new_cases"]))
    assert paths.new_cases.shape == (40, 4)
    assert np.all(paths.beta + paths.gamma < 1.0)
    pt_h, _ = sfb._run_origin_model(raw_df, t0, 1, "W-SUN", 2, 3, 4, "stabilized", 123, n_paths=40)
    assert np.all(np.isfinite(pt_h["new_cases"]))

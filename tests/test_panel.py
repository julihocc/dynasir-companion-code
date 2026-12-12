"""Offline tests for the cross-dataset validation panel (#13).

Covered: the dataset registry and the reporting-completeness rule that
selects the countries; the shared split and origin grid; regeneration of
every derived CSV and of the LaTeX macros from the three committed model-fit
tables; reproduction of committed rows at one origin; causality of the point
and interval forecasts on a country series; per-dataset calibration; the
paired-test families and the pooled-country differential; the fit-status
record and the guards against missing or infinite values; the claims made in
the manuscript; and the wiring of the manuscript and the supplementary
information.
"""

from __future__ import annotations

import re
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

GENERATED_DIR = REPO_ROOT / "paper" / "generated"


@pytest.fixture(scope="module")
def inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    return pb.read_committed_inputs()


@pytest.fixture(scope="module")
def frames(inputs) -> dict[str, pd.DataFrame]:
    return pb.derive_frames(*inputs)


def _country_ids() -> list[str]:
    return [ds.dataset_id for ds in pb.datasets_in_group("country")]


# ---------------------------------------------------------------------------
# Registry, completeness rule, and origin grid
# ---------------------------------------------------------------------------


def test_registry_holds_six_countries_and_the_global_contrast() -> None:
    countries = pb.datasets_in_group("country")
    assert [ds.iso_code for ds in countries] == ["BRA", "IND", "JPN", "MEX", "GBR", "USA"]
    assert 4 <= len(countries) <= 6
    assert [ds.label for ds in countries] == sorted(ds.label for ds in countries)
    contrast = pb.datasets_in_group("contrast")
    assert [ds.iso_code for ds in contrast] == ["OWID_WRL"]
    tags = [ds.tag for ds in pb.PANEL_DATASETS.values()]
    assert len(set(tags)) == len(tags) and all(t.isalpha() for t in tags)
    for ds in pb.PANEL_DATASETS.values():
        assert ds.spec.cadence_id == ds.dataset_id
    # One protocol for every COVID-19 series.
    covid = [ds for ds in pb.PANEL_DATASETS.values() if ds.source == "owid_covid_weekly"]
    reference = covid[0].spec
    for ds in covid:
        for field in (
            "end_date", "freq", "w_ref", "recovery_lag", "horizon", "stride_steps",
            "overlap_lag_q", "train_end", "val_end", "w_grid", "max_lag_grid",
            "recent_mean_steps", "season_steps",
        ):
            assert getattr(ds.spec, field) == getattr(reference, field), (ds.dataset_id, field)
    assert reference.w_ref == 1 and reference.end_date == pb.COVID_WINDOW_END


def test_reporting_completeness_rule_on_synthetic_series() -> None:
    idx = pd.date_range("2021-01-03", periods=20, freq="W-SUN")
    cases = np.arange(1, 21, dtype=float).cumsum()
    deaths = np.concatenate([np.arange(1, 11, dtype=float).cumsum(), np.full(10, 55.0)])
    raw = pd.DataFrame({"C": cases, "D": deaths, "N": 1e6}, index=idx)
    stats = pb.reporting_completeness(raw, idx[9].strftime("%Y-%m-%d"))
    assert stats["n_post_train"] == 10
    assert stats["zero_case_share"] == 0.0
    assert stats["zero_death_share"] == 1.0
    assert not pb.is_reporting_complete(stats)
    assert pb.is_reporting_complete({"zero_case_share": 0.1, "zero_death_share": 0.0})
    assert not pb.is_reporting_complete({"zero_case_share": 0.0, "zero_death_share": 0.11})


def test_inventory_applies_the_rule_to_every_pinned_country(inputs, frames) -> None:
    inv = frames["inventory"].set_index("dataset")
    pinned = {f"covid_{code.lower()}" for code, _, _ in pb.COUNTRY_CANDIDATES}
    assert pinned <= set(inv.index)
    limit = pb.MAX_ZERO_WEEK_SHARE * 100.0
    for ds_id in pinned:
        row = inv.loc[ds_id]
        complete = row["zero_case_share_pct"] <= limit and row["zero_death_share_pct"] <= limit
        assert bool(row["reporting_complete"]) == bool(complete)
        assert bool(row["evaluated"]) == bool(complete)
        assert (row["group"] == "country") == bool(complete)
    excluded = inv[inv["group"] == "excluded"]
    assert list(excluded["iso_code"]) == ["ZAF"]
    assert float(excluded["zero_death_share_pct"].iloc[0]) > limit
    # Tuned parameters in the inventory are the validation-selected ones.
    tuned = pb.tuned_params_from_grid(inputs[0])
    for ds_id in pb.PANEL_DATASETS:
        assert (int(inv.loc[ds_id, "stick_window"]), int(inv.loc[ds_id, "stick_max_lag"])) == tuned[
            ds_id
        ][pb.TUNED_VARIANT]


def test_inventory_rejects_a_country_list_that_ignores_the_rule(inputs, monkeypatch) -> None:
    monkeypatch.setattr(pb, "COUNTRY_CODES", ("BRA", "IND", "JPN", "MEX", "GBR"))
    monkeypatch.setattr(pb, "PANEL_DATASETS", pb._build_registry())
    grid = inputs[0][inputs[0]["dataset"] != "covid_usa"]
    with pytest.raises(RuntimeError, match="reporting-completeness"):
        pb.build_dataset_inventory(grid)


def test_countries_share_one_origin_grid_and_a_chronological_split() -> None:
    grids = {}
    for ds in pb.PANEL_DATASETS.values():
        if ds.source != "owid_covid_weekly":
            continue
        raw = pb.load_panel_series(ds)
        assert raw.index[-1] == pd.Timestamp(pb.COVID_WINDOW_END)
        val, test = pb.panel_origins(ds, raw)
        grids[ds.dataset_id] = (tuple(val), tuple(test))
        val_end = pd.Timestamp(ds.spec.val_end)
        step = pd.Timedelta(weeks=ds.spec.horizon)
        assert val[0] >= pd.Timestamp(ds.spec.train_end)
        assert max(val) + step <= val_end  # validation targets stay inside validation
        assert min(test) >= val_end  # held-out origins start at the boundary
        assert max(test) + step <= raw.index[-1]
    assert len(set(grids.values())) == 1
    val, test = next(iter(grids.values()))
    assert (len(val), len(test)) == (31, 32)


# ---------------------------------------------------------------------------
# Committed artifacts
# ---------------------------------------------------------------------------


def test_model_fit_tables_are_complete(inputs) -> None:
    val_grid, point_df, base_df = inputs
    n_ds = len(pb.PANEL_DATASETS)
    assert set(val_grid["dataset"]) == set(pb.PANEL_DATASETS)
    assert int(val_grid["is_selected"].astype(bool).sum()) == 2 * n_ds
    for ds_id, ds in pb.PANEL_DATASETS.items():
        raw = pb.load_panel_series(ds)
        val, test = pb.panel_origins(ds, raw)
        p_sub = point_df[point_df["dataset"] == ds_id]
        assert set(p_sub["model_key"]) == set(rob.model_keys_for(ds.spec))
        assert p_sub.groupby("model_key").size().eq(len(test)).all()
        b_sub = base_df[base_df["cadence"] == ds_id]
        expected = (len(val) + len(test)) * ds.spec.horizon * len(pb.OUTCOMES)
        assert len(b_sub) == expected
        assert set(b_sub["target_type"]) == {"raw"}
        assert (pd.to_datetime(b_sub["target_date"]) > pd.to_datetime(b_sub["t_stop"])).all()
    numeric = base_df.select_dtypes(include=[float])
    assert np.isfinite(numeric.to_numpy()).all()
    assert (base_df["y_obs"] >= 0.0).all()
    for col in ("smape_cases", "smape_deaths", "mae_cases", "mae_deaths"):
        assert np.isfinite(point_df[col].to_numpy(dtype=float)).all()


# Cross-platform tolerances. Rendering from the committed model-fit CSVs does
# no fitting, but BLAS kernels differ between CPUs, so derived floats can differ
# in the last digits (relative differences of order 1e-15 were seen in CI); the
# LaTeX macros are rounded and must match exactly. Refitting ARIMA or the ARMA
# on levels runs a numerical likelihood optimizer whose result can move by
# about 1e-5 relative across CPUs (as in the Issue 12 tests).
DERIVED_REL_TOL = 1e-10
OPTIMIZER_MODELS = frozenset({"arima", "arma_levels"})
OPTIMIZER_REL_TOL = 1e-3
REFIT_REL_TOL = 1e-6


def _assert_csv_matches(frame: pd.DataFrame, path: Path, key: str) -> None:
    """Same columns, rows, and non-float cells; floats equal up to ``DERIVED_REL_TOL``."""
    from io import StringIO

    got = pd.read_csv(StringIO(frame.to_csv(index=False)))
    ref = pd.read_csv(path)
    assert list(got.columns) == list(ref.columns), key
    assert len(got) == len(ref), key
    for col in ref.columns:
        if pd.api.types.is_float_dtype(ref[col]) or pd.api.types.is_float_dtype(got[col]):
            np.testing.assert_allclose(
                got[col].to_numpy(dtype=float),
                ref[col].to_numpy(dtype=float),
                rtol=DERIVED_REL_TOL,
                atol=1e-12,
                equal_nan=True,
                err_msg=f"{key}.{col}",
            )
        else:
            assert got[col].astype(str).tolist() == ref[col].astype(str).tolist(), f"{key}.{col}"


def test_derived_csvs_and_latex_regenerate_from_committed_inputs(inputs, frames) -> None:
    for key, path in pb.DERIVED_CSV_PATHS.items():
        assert path.is_file(), path
        _assert_csv_matches(frames[key], path, key)
    latex = pb.render_from_frames(inputs[1], frames)
    assert latex == pb.LATEX_PATH.read_text(encoding="utf-8")
    assert pb.FIG_PATH.is_file() and pb.FIG_PATH.stat().st_size > 50_000


def test_committed_rows_are_reproduced_at_one_origin(inputs) -> None:
    """A fresh run of one held-out origin reproduces its committed point and base rows."""
    val_grid, point_df, base_df = inputs
    ds_id = "covid_mex"
    ds = pb.PANEL_DATASETS[ds_id]
    raw = pb.load_panel_series(ds)
    _, test = pb.panel_origins(ds, raw)
    o_idx = 5
    t0_str = test[o_idx].strftime("%Y-%m-%d")
    best = pb.tuned_params_from_grid(val_grid)[ds_id]
    task = (ds_id, "test", o_idx, t0_str, raw, best, pb.M_REPLICATES)
    point_rows, base_rows = pb.run_panel_origin(task)

    got_p = pd.DataFrame(point_rows).set_index("model_key")
    ref_p = point_df[(point_df["dataset"] == ds_id) & (point_df["origin_idx"] == o_idx)].set_index(
        "model_key"
    )
    assert set(got_p.index) == set(ref_p.index)
    for model_key in ref_p.index:
        tol = OPTIMIZER_REL_TOL if model_key in OPTIMIZER_MODELS else REFIT_REL_TOL
        for col in ("smape_cases", "smape_deaths", "mae_cases", "mae_deaths"):
            np.testing.assert_allclose(
                float(got_p.loc[model_key, col]),
                float(ref_p.loc[model_key, col]),
                rtol=tol,
                err_msg=f"{model_key}.{col}",
            )

    keys = ["outcome", "horizon_step"]
    got_b = pd.DataFrame(base_rows).sort_values(keys).reset_index(drop=True)
    ref_b = (
        base_df[
            (base_df["cadence"] == ds_id)
            & (base_df["split"] == "test")
            & (base_df["origin_idx"] == o_idx)
        ]
        .sort_values(keys)
        .reset_index(drop=True)
    )
    assert list(got_b["t_stop"]) == list(ref_b["t_stop"])
    value_cols = [c for c in ref_b.columns if c.endswith("_point") or "_q" in c or c == "y_obs"]
    assert len(value_cols) > 15
    for col in value_cols:
        tol = OPTIMIZER_REL_TOL if col.startswith("arima_") else REFIT_REL_TOL
        np.testing.assert_allclose(
            got_b[col].to_numpy(dtype=float),
            ref_b[col].to_numpy(dtype=float),
            rtol=tol,
            err_msg=col,
        )

    # The same task gives the same sample; a different origin index gives another one.
    _, again = pb.run_panel_origin(task)
    pd.testing.assert_frame_equal(pd.DataFrame(again), pd.DataFrame(base_rows))
    assert pb._panel_seed(ds_id, "test", o_idx) != pb._panel_seed(ds_id, "test", o_idx + 1)
    assert pb._panel_seed(ds_id, "test", o_idx) != pb._panel_seed(ds_id, "validation", o_idx)
    assert pb._panel_seed(ds_id, "test", o_idx) != pb._panel_seed("covid_bra", "test", o_idx)


def test_point_and_interval_forecasts_ignore_post_origin_data(inputs) -> None:
    ds_id = "covid_jpn"
    ds = pb.PANEL_DATASETS[ds_id]
    raw = pb.load_panel_series(ds)
    _, test = pb.panel_origins(ds, raw)
    t0 = test[3]
    best = pb.tuned_params_from_grid(inputs[0])[ds_id]
    checked = rob.assert_post_origin_invariance(
        ds.spec, raw, t0, best_params=best, include_baselines=True
    )
    assert set(rob.model_keys_for(ds.spec)) <= set(checked)

    raw_pert = rob.perturb_post_origin(raw, t0)
    out = []
    for frame in (raw, raw_pert):
        rng = np.random.default_rng(pb._panel_seed(ds_id, "test", 3))
        out.append(
            prb.forecast_origin_probabilistic(
                frame, t0, ds.spec, best[pb.TUNED_VARIANT], 200, rng, comparator_window=ds.spec.w_ref
            )
        )
    for outcome in pb.OUTCOMES:
        for key, arr in out[0][outcome].items():
            assert np.array_equal(arr, out[1][outcome][key]), (outcome, key)


def test_comparator_window_defaults_to_the_tuned_window() -> None:
    """The Issue 12 call (no comparator window) is unchanged by the new argument."""
    ds = pb.PANEL_DATASETS["covid_gbr"]
    raw = pb.load_panel_series(ds)
    _, test = pb.panel_origins(ds, raw)
    tuned = (2, 2)
    res = [
        prb.forecast_origin_probabilistic(
            raw, test[0], ds.spec, tuned, 50, np.random.default_rng(7), **kwargs
        )
        for kwargs in ({}, {"comparator_window": 2}, {"comparator_window": 1})
    ]
    for outcome in pb.OUTCOMES:
        assert np.array_equal(res[0][outcome]["arima_point"], res[1][outcome]["arima_point"])
        assert np.array_equal(res[0][outcome]["dynasir_point"], res[2][outcome]["dynasir_point"])
    assert not np.array_equal(res[0]["cases"]["arima_point"], res[2]["cases"]["arima_point"])


# ---------------------------------------------------------------------------
# Derived statistics
# ---------------------------------------------------------------------------


def test_point_summary_matches_the_per_origin_table(inputs, frames) -> None:
    point_df = inputs[1]
    summary = frames["point_summary"].set_index(["dataset", "model_key"])
    for ds_id in pb.PANEL_DATASETS:
        assert summary.loc[(ds_id, pb.SCALE_MODEL), "rel_mae_cases"] == pytest.approx(1.0)
        assert summary.loc[(ds_id, pb.SCALE_MODEL), "rel_mae_deaths"] == pytest.approx(1.0)
        sub = point_df[(point_df["dataset"] == ds_id) & (point_df["model_key"] == pb.POINT_REFERENCE)]
        row = summary.loc[(ds_id, pb.POINT_REFERENCE)]
        assert row["mean_smape_cases"] == pytest.approx(sub["smape_cases"].mean())
        assert row["median_smape_deaths"] == pytest.approx(sub["smape_deaths"].median())
        assert row["mean_smape_cases_ci_lo"] <= row["mean_smape_cases"] <= row["mean_smape_cases_ci_hi"]
        ranks = frames["point_summary"][frames["point_summary"]["dataset"] == ds_id]
        assert ranks["rank_smape_cases"].min() == 1


def test_intervals_are_calibrated_within_each_dataset(inputs, frames) -> None:
    """Calibration scores never cross datasets: one dataset alone gives the same rows."""
    base_df = inputs[2]
    ds_id = "covid_bra"
    alone_origin, alone_summary, _ = pb.derive_interval_frames(base_df[base_df["cadence"] == ds_id])
    full = frames["interval_summary"]
    full = full[full["dataset"] == ds_id].reset_index(drop=True)
    pd.testing.assert_frame_equal(alone_summary.reset_index(drop=True), full)
    assert set(frames["interval_summary"]["method"]) == set(prb.METHOD_KEYS)
    cal = frames["interval_origin"]
    conf = cal[cal["method"] != "dynasir_mc"]
    conf = conf[conf["method"] != "arima_native"]
    assert (conf["n_calib_min"] >= 28).all()  # 31 validation origins minus the horizon overlap


def test_paired_families_holm_and_pooled_differential(inputs, frames) -> None:
    n_ds = len(pb.PANEL_DATASETS)
    for key, comparators, n_metrics in (
        ("point_paired", pb.POINT_COMPARATORS, len(pb.POINT_METRICS)),
        ("interval_paired", pb.INTERVAL_COMPARATORS, len(pb.INTERVAL_METRICS)),
    ):
        df = frames[key]
        pooled = df[df["family"] == "pooled"]
        per_ds = df[df["family"] == "per_dataset"]
        assert len(pooled) == len(comparators) * n_metrics
        assert len(per_ds) == len(comparators) * n_metrics * n_ds
        assert set(pooled["dataset"]) == {pb.POOLED_ID}
        for fam in (pooled, per_ds):
            np.testing.assert_allclose(
                fam["dm_p_holm"].to_numpy(dtype=float),
                rob.holm_adjust(fam["dm_p"].to_numpy(dtype=float)),
            )
            assert (fam["dm_p_holm"] >= fam["dm_p"] - 1e-15).all()
        # The pooled mean differential is the mean of the country mean differentials.
        countries = per_ds[per_ds["dataset"].isin(_country_ids())]
        for _, row in pooled.iterrows():
            sel = countries[(countries["metric"] == row["metric"]) & (countries["comp"] == row["comp"])]
            assert len(sel) == len(_country_ids())
            assert row["mean_diff"] == pytest.approx(sel["mean_diff"].mean(), rel=1e-9, abs=1e-12)
            assert int(row["n_origins"]) == int(sel["n_origins"].iloc[0])

    # Differentials are comparator minus reference.
    point_df = inputs[1]
    sub = point_df[point_df["dataset"] == "covid_usa"].pivot(
        index="t_stop", columns="model_key", values="smape_deaths"
    )
    expected = float((sub["arima"] - sub[pb.POINT_REFERENCE]).mean())
    got = frames["point_paired"]
    got = got[
        (got["dataset"] == "covid_usa") & (got["metric"] == "smape_deaths") & (got["comp"] == "arima")
    ]
    assert float(got["mean_diff"].iloc[0]) == pytest.approx(expected)


def test_pooling_requires_one_origin_grid() -> None:
    ids = _country_ids()
    idx = pd.Index(["2022-09-04", "2022-09-11", "2022-09-18"], name="t_stop")
    pivots = {
        ds_id: pd.DataFrame({"a": [1.0, 2.0, 3.0], "b": [2.0, 2.0, 2.0]}, index=idx) for ds_id in ids
    }
    diff, lag_q = pb._pooled_differential(pivots, "a", "b")
    np.testing.assert_allclose(diff, [1.0, 0.0, -1.0])
    assert lag_q == pb.PANEL_DATASETS[ids[0]].spec.overlap_lag_q
    pivots[ids[-1]] = pivots[ids[-1]].rename(index={"2022-09-18": "2022-09-25"})
    with pytest.raises(RuntimeError, match="origin grid"):
        pb._pooled_differential(pivots, "a", "b")


def test_worst_origin_share_identifies_the_dominant_origin() -> None:
    point_df = pd.DataFrame(
        {
            "dataset": ["x"] * 3,
            "model_key": ["m"] * 3,
            "t_stop": ["2022-12-04", "2022-12-11", "2022-12-18"],
            "mae_cases": [1.0, 2.0, 7.0],
        }
    )
    assert pb.worst_origin_share(point_df, "x", "m") == ("2022-12-18", 70.0)
    point_df["mae_cases"] = 0.0
    with pytest.raises(RuntimeError, match="summed case MAE"):
        pb.worst_origin_share(point_df, "x", "m")


def test_holm_adjust_matches_hand_computed_values() -> None:
    # Sorted p = 0.01, 0.03, 0.04 -> 3 x 0.01, 2 x 0.03, max(0.06, 1 x 0.04) = 0.03, 0.06, 0.06.
    np.testing.assert_allclose(rob.holm_adjust(np.array([0.01, 0.04, 0.03])), [0.03, 0.06, 0.06])
    # Step-down monotonicity and the cap at one.
    np.testing.assert_allclose(rob.holm_adjust(np.array([0.5, 0.2, 0.9])), [1.0, 0.6, 1.0])


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_paired_row_rejects_missing_or_infinite_differentials(bad: float) -> None:
    diff = np.array([1.0, -0.5, 2.0, 0.25, bad, 1.5, -1.0, 0.75])
    with pytest.raises(RuntimeError, match="missing or infinite"):
        pb._paired_row(diff, 3)
    with pytest.raises(RuntimeError, match="missing or infinite"):
        pb._paired_row(np.array([]), 3)


def test_point_summary_rejects_mismatched_or_zero_scale(inputs) -> None:
    point_df = inputs[1]
    dropped = point_df.drop(
        point_df[
            (point_df["dataset"] == "covid_mex")
            & (point_df["model_key"] == "arima")
            & (point_df["origin_idx"] == 5)
        ].index
    )
    with pytest.raises(RuntimeError, match="origins differ"):
        pb.summarize_point(dropped)
    zero_scale = point_df.copy()
    mask = (zero_scale["dataset"] == "covid_mex") & (zero_scale["model_key"] == pb.SCALE_MODEL)
    zero_scale.loc[mask, "mae_deaths"] = 0.0
    with pytest.raises(RuntimeError, match="finite and positive"):
        pb.summarize_point(zero_scale)


def test_unbounded_intervals_stop_the_derivation(inputs) -> None:
    """With too few calibration origins the conformal bound is infinite and must not be scored."""
    base_df = inputs[2]
    sub = base_df[base_df["cadence"] == "covid_gbr"]
    first_test = sub[sub["split"] == "test"]["t_stop"].min()
    starved = sub[(sub["split"] == "test") | (sub["t_stop"] >= "2022-07-31")]
    assert (starved["t_stop"] < first_test).any()
    with pytest.raises(RuntimeError, match="missing or infinite"):
        pb.derive_interval_frames(starved)


# ---------------------------------------------------------------------------
# Fit status
# ---------------------------------------------------------------------------


def test_covariance_fallback_flag() -> None:
    assert not prb.covariance_uses_psd_fallback(np.array([[2.0, 0.5], [0.5, 1.0]]))
    assert prb.covariance_uses_psd_fallback(np.array([[1.0, 1.0], [1.0, 1.0]]))
    assert not prb.covariance_uses_psd_fallback(np.empty((0, 0)))


def test_fit_status_record_leaves_the_forecasts_unchanged(inputs) -> None:
    ds_id = "covid_ind"
    ds = pb.PANEL_DATASETS[ds_id]
    raw = pb.load_panel_series(ds)
    val, _ = pb.panel_origins(ds, raw)
    tuned = pb.tuned_params_from_grid(inputs[0])[ds_id][pb.TUNED_VARIANT]
    diag: dict[str, object] = {}
    res = [
        prb.forecast_origin_probabilistic(
            raw, val[2], ds.spec, tuned, 50, np.random.default_rng(11),
            comparator_window=ds.spec.w_ref, **kwargs,
        )
        for kwargs in ({}, {"diagnostics": diag})
    ]
    for outcome in pb.OUTCOMES:
        for key, arr in res[0][outcome].items():
            assert np.array_equal(arr, res[1][outcome][key]), (outcome, key)
        info = diag[outcome]
        assert set(info) == {"order", "converged", "nonconverged_candidates"}
        assert re.fullmatch(r"\d-1-\d", str(info["order"]))
        assert 0 <= int(info["nonconverged_candidates"]) <= pb.ARIMA_CANDIDATE_ORDERS
    assert diag["var_path"] in {"full_var", "partial_var", "autoreg", "constant"}
    assert isinstance(diag["cov_psd_fallback"], bool)

    # The committed base rows of this origin carry the same Stage 2 path. (The
    # selected ARIMA order is compared with the point path, not with a refit,
    # because the likelihood optimizer can differ across CPUs.)
    base_df = inputs[2]
    rows = base_df[
        (base_df["cadence"] == ds_id) & (base_df["split"] == "validation") & (base_df["origin_idx"] == 2)
    ]
    assert set(rows["var_path"]) == {diag["var_path"]}


def test_fit_diagnostics_cover_every_origin(inputs, frames) -> None:
    fd = frames["fit_diagnostics"]
    assert len(fd) == len(pb.PANEL_DATASETS) * len(pb.SPLITS)
    inv = frames["inventory"].set_index("dataset")
    for _, row in fd.iterrows():
        col = "n_val_origins" if row["split"] == "validation" else "n_test_origins"
        assert int(row["n_origins"]) == int(inv.loc[row["dataset"], col])
        assert int(row["var_full"]) + int(row["var_other"]) == int(row["n_origins"])
        assert int(row["arima_fits"]) == len(pb.OUTCOMES) * int(row["n_origins"])
        assert 0 <= int(row["arima_selected_nonconverged"]) <= int(row["arima_fits"])
        assert 0 <= int(row["cov_psd_fallback"]) <= int(row["n_origins"])
    base_df = inputs[2]
    for col in pb.FIT_STATUS_COLUMNS:
        assert base_df[col].notna().all(), col
    # The held-out ARIMA orders of the interval path are those of the point path.
    point = inputs[1]
    arima = point[point["model_key"] == "arima"].set_index(["dataset", "origin_idx"])
    test_rows = base_df[(base_df["split"] == "test") & (base_df["horizon_step"] == 1)]
    for _, row in test_rows.iterrows():
        expected = arima.loc[(row["cadence"], int(row["origin_idx"])), f"arima_order_{row['outcome']}"]
        assert row["arima_order"] == expected


# ---------------------------------------------------------------------------
# Manuscript claims and wiring
# ---------------------------------------------------------------------------


def test_reported_panel_claims_hold_in_the_committed_results(inputs, frames) -> None:
    """Qualitative statements of the manuscript that are not carried by a macro."""
    pp = frames["point_paired"].set_index(["family", "dataset", "metric", "comp"])
    ip = frames["interval_paired"].set_index(["family", "dataset", "metric", "comp"])
    ps = frames["point_summary"].set_index(["dataset", "model_key"])
    isum = frames["interval_summary"].set_index(["dataset", "outcome", "method"])
    countries = _country_ids()

    # Supplementary note (iv): every selected ARIMA fit converged (non-converged
    # candidates were passed over), and the random walk was selected only on India.
    fd = frames["fit_diagnostics"]
    assert int(fd["arima_selected_nonconverged"].sum()) == 0
    assert set(fd.loc[fd["arima_random_walk"] > 0, "dataset"]) == {"covid_ind"}

    def pooled(metric: str, comp: str) -> pd.Series:
        return pp.loc[("pooled", pb.POOLED_ID, metric, comp)]

    # Cases: DynaSIR is not significantly different from ARIMA, last-observed
    # persistence, or the constant-rate ablation; it beats trailing-mean persistence.
    for comp in ("arima", "persist_last", "dynasir_const_last", "dynasir_const_mean"):
        assert pooled("smape_cases", comp)["dm_p_holm"] > 0.05, comp
        assert pooled("smape_cases", comp)["mean_diff"] > 0.0, comp
    assert pooled("smape_cases", "persist_mean")["dm_p_holm"] < 0.05
    # Deaths: lower pooled sMAPE than ARIMA and both persistence forecasts, and
    # no difference from the constant-rate ablation (the VAR adds nothing there).
    for comp in ("arima", "persist_last", "persist_mean"):
        assert pooled("smape_deaths", comp)["dm_p_holm"] < 0.05, comp
        assert pooled("smape_deaths", comp)["mean_diff"] > 0.0, comp
    for comp in ("dynasir_const_last", "dynasir_const_mean"):
        assert pooled("smape_deaths", comp)["dm_p_holm"] > 0.5, comp
        assert abs(pooled("smape_deaths", comp)["mean_diff"]) < 1.0, comp

    # Every significant per-dataset point test favours DynaSIR.
    per_ds = frames["point_paired"]
    sig = per_ds[(per_ds["family"] == "per_dataset") & (per_ds["dm_p_holm"] < 0.05)]
    assert len(sig) > 0 and (sig["mean_diff"] > 0.0).all()

    # Scaled errors: below last-observed persistence in every country for cases.
    assert all(ps.loc[(d, pb.POINT_REFERENCE), "rel_mae_cases"] < 1.0 for d in countries)
    # Japan is the country where the death forecast is worse than persistence on MAE.
    worse = [d for d in countries if ps.loc[(d, pb.POINT_REFERENCE), "rel_mae_deaths"] >= 1.0]
    assert worse == ["covid_jpn"]

    # Global contrast: the tuned model is worse than last-observed persistence,
    # and one origin carries most of its absolute case error.
    assert ps.loc[("covid_world", pb.POINT_REFERENCE), "mean_smape_cases"] > ps.loc[
        ("covid_world", "persist_last"), "mean_smape_cases"
    ]
    assert ps.loc[("covid_world", pb.POINT_REFERENCE), "rel_mae_cases"] > 5.0
    t_worst, share = pb.worst_origin_share(inputs[1], "covid_world", pb.POINT_REFERENCE)
    assert t_worst == "2022-12-18" and share > 80.0

    # Intervals: uncalibrated coverage is below nominal in all but one country
    # panel; CQR over-covers in most country panels and stays below nominal for
    # deaths in Brazil and Japan and for both outcomes of the global series.
    raw_cov = {(d, o): isum.loc[(d, o, "dynasir_mc"), "coverage_95"] for d in countries for o in pb.OUTCOMES}
    cqr_cov = {(d, o): isum.loc[(d, o, "dynasir_mc_cqr"), "coverage_95"] for d in countries for o in pb.OUTCOMES}
    assert sum(v < 95.0 for v in raw_cov.values()) == len(raw_cov) - 1
    below = sorted(k for k, v in cqr_cov.items() if v < 95.0)
    assert below == [("covid_bra", "deaths"), ("covid_jpn", "deaths")]
    assert all(cqr_cov[k] > raw_cov[k] for k in cqr_cov)
    for outcome in pb.OUTCOMES:
        assert isum.loc[("covid_world", outcome, "dynasir_mc_cqr"), "coverage_95"] < 90.0
        assert isum.loc[("covid_world", outcome, "dynasir_mc"), "coverage_95"] < 60.0

    # Log-scale WIS, pooled: no difference from ARIMA + CQR for cases, lower for deaths.
    assert ip.loc[("pooled", pb.POOLED_ID, "wis_log_cases", "arima_cqr"), "dm_p_holm"] > 0.05
    row = ip.loc[("pooled", pb.POOLED_ID, "wis_log_deaths", "arima_cqr")]
    assert row["dm_p_holm"] < 0.05 and row["mean_diff"] > 0.0
    for metric in ("wis_log_cases", "wis_log_deaths"):
        assert ip.loc[("pooled", pb.POOLED_ID, metric, "persist_last_conformal"), "dm_p_holm"] > 0.05

    # The calibration scores of the countries shrink from validation to test in
    # most panels, which is why CQR over-covers there.
    shift = frames["shift"].set_index(["dataset", "outcome", "model", "split"])
    q_col = f"abs_log_residual_{prb._qname(0.95)}"
    shrink = sum(
        shift.loc[(d, o, "dynasir", "test"), q_col] < shift.loc[(d, o, "dynasir", "validation"), q_col]
        for d in countries
        for o in pb.OUTCOMES
    )
    assert shrink >= 8
    # The two country panels that stay below nominal after CQR are those whose
    # signed CQR score grows most from validation to test origins.
    cqr_col = f"cqr95_score_{prb._qname(0.95)}"
    growth = {
        (d, o): shift.loc[(d, o, "dynasir", "test"), cqr_col]
        - shift.loc[(d, o, "dynasir", "validation"), cqr_col]
        for d in countries
        for o in pb.OUTCOMES
    }
    top_two = sorted(sorted(growth, key=growth.get, reverse=True)[:2])
    assert top_two == below


def test_reporting_artefacts_named_in_the_manuscript_are_in_the_pinned_data() -> None:
    """Dated statements of the failure-mode and protocol paragraphs."""
    # Japan: three consecutive zero-death weeks in January 2023, then a backlog
    # that is the largest weekly death count of the held-out period.
    jpn = pb.load_panel_series(pb.PANEL_DATASETS["covid_jpn"])
    deaths = jpn["D"].astype(float).diff()
    post_val = deaths.loc[pd.Timestamp(pb.COVID_VAL_END) + pd.Timedelta(days=1) :]
    zero_weeks = [t.strftime("%Y-%m-%d") for t in post_val.index[post_val <= 0.0]]
    assert zero_weeks == ["2023-01-15", "2023-01-22", "2023-01-29"]
    assert post_val.idxmax() == pd.Timestamp("2023-02-05")

    # Global aggregate: the last week before the worst origin roughly triples.
    world = pb.load_panel_series(pb.PANEL_DATASETS["covid_world"])
    cases = world["C"].astype(float).diff()
    ratio = cases.loc["2022-12-18"] / cases.loc["2022-12-11"]
    assert 2.5 < ratio < 3.5

    # South Africa: death reporting stops in January 2023.
    zaf = next(ds for ds in pb._candidate_datasets() if ds.iso_code == "ZAF")
    zaf_deaths = pb.load_panel_series(zaf)["D"].astype(float).diff()
    last_reported = zaf_deaths.index[zaf_deaths > 0.0].max()
    assert (last_reported.year, last_reported.month) == (2023, 1)

    # Validation origins fall in the first eight months of 2022.
    ds = pb.PANEL_DATASETS["covid_mex"]
    val_origins, test_origins = pb.panel_origins(ds, pb.load_panel_series(ds))
    assert min(val_origins) >= pd.Timestamp("2022-01-01")
    assert max(val_origins) <= pd.Timestamp("2022-08-31")
    assert min(test_origins) == pd.Timestamp(pb.COVID_VAL_END)


def test_manuscript_and_supplement_are_wired_to_the_panel_macros() -> None:
    article_tex = (REPO_ROOT / "paper" / "article.tex").read_text(encoding="utf-8")
    si_tex = (REPO_ROOT / "paper" / "supplementary_information.tex").read_text(encoding="utf-8")
    macros_tex = pb.LATEX_PATH.read_text(encoding="utf-8")

    for tex in (article_tex, si_tex):
        assert r"\input{generated/panel_metrics.tex}" in tex
    for needle in (
        r"\PanelPointTableRows",
        r"\PanelIntervalTableRows",
        r"\label{tab:panel_point}",
        r"\label{tab:panel_interval}",
        r"\label{fig:panel}",
        "companion_figures/panel/panel_evaluation.png",
    ):
        assert needle in article_tex, needle
    for needle in (
        r"\PanelDatasetTableRows",
        r"\PanelPointFullTableRows",
        r"\PanelPointPairedTableRows",
        r"\PanelIntervalFullTableRows",
        r"\PanelIntervalPairedTableRows",
        r"\PanelShiftTableRows",
        "panel_benchmark.py",
    ):
        assert needle in si_tex, needle

    names = re.findall(r"\\newcommand\{\\([A-Za-z]+)\}", macros_tex)
    assert len(names) == len(set(names))
    assert all(name.startswith("Panel") for name in names)
    defined = set(names)
    for name, tex in (("article", article_tex), ("si", si_tex)):
        used = set(re.findall(r"\\(Panel[A-Za-z]+)", tex))
        assert used <= defined, f"{name}: undefined macros {sorted(used - defined)}"
    # No macro of this file shadows one from another generated file.
    for other in sorted(GENERATED_DIR.glob("*.tex")):
        if other == pb.LATEX_PATH:
            continue
        other_names = set(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}", other.read_text(encoding="utf-8")))
        assert not (defined & other_names), other.name

    # K stays the number of origins and M the number of Monte Carlo replicates.
    for tex in (article_tex, si_tex):
        assert r"K = \PanelMCReplicates" not in tex
        assert r"M = \PanelTestOrigins" not in tex

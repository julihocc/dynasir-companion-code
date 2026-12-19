#!/usr/bin/env python
"""Cross-dataset validation panel: six countries, the global contrast, a second pathogen (#13).

Reviewer comment R2.7 and Editor concern 5 note that the evidence rests on one
globally aggregated COVID-19 series. This script runs the leak-free
rolling-origin protocol of Issues `#10` to `#12` on a panel of datasets, with
one configuration for all of them, and reports point accuracy, the
constant-rate ablation, and calibrated predictive intervals per dataset.

Datasets.
- Six countries of the pinned OWID panel (``owid_panel_raw_daily.csv``):
  Brazil, India, Japan, Mexico, the United Kingdom, and the United States.
  South Africa is in the pinned panel but fails the reporting-completeness
  rule below and is listed in the dataset inventory as excluded.
- The global aggregate (``OWID_WRL``) on the same window, as a contrast.
- A second pathogen: seasonal influenza in the United States, weekly counts of
  laboratory-confirmed positives from WHO FluNet (``flunet_usa_raw.csv``,
  frozen by ``flunet_snapshot.py``). FluNet records no deaths, so the
  influenza dataset has one outcome (new cases, that is, new positives); see
  the influenza protocol below.

Protocol for the COVID-19 datasets. Complete Monday-to-Sunday weeks
(``W-SUN``) of cumulative cases and deaths through 2023-04-30, the last
month-end before the WHO declared the end of the public health emergency.
Countries switch from daily to weekly reporting at different dates inside
this window, and weekly totals do not depend on that switch. The chronological
split is 60/20/20 with the same calendar boundaries as the verified daily
cadence of the global series (training through 2022-01-02, validation through
2022-08-28). Forecasts are ``H = 4`` weeks ahead from every weekly origin.
Targets are the raw weekly counts; every comparator is fitted to the raw
weekly series (``w_ref = 1``). The (window, lag bound) of each DynaSIR variant
is selected per dataset on its validation origins only.

Reporting-completeness rule (fixed from the reported counts alone, before any
forecast was run on the panel): a country is evaluated if at most 10% of the
weeks after the training boundary have zero (or negative) reported new cases
and at most 10% have zero (or negative) reported new deaths. These weeks run to
the end of the window and so include the held-out test weeks: the rule reads
reporting information from the test period, although it measures reporting
completeness and not forecast accuracy. Counting only the weeks up to the
validation boundary, South Africa would pass (the manuscript says so).

Protocol for the influenza dataset. The same weekly configuration (``H = 4``,
``w_ref = 1``, recovery lag of two weeks, the same grids), on the ISO weeks
from the week ending 2015-10-11 (the first week in which the United States
reports two origin sources to FluNet) to the week ending 2019-09-29 (ISO week
2019-W39, before COVID-19 disrupted influenza circulation and testing). The
split follows influenza seasons (ISO week 40 to week 39) instead of 60/20/20:
training covers the 2015-16 and 2016-17 seasons, validation the 2017-18
season, and the held-out test the 2018-19 season, so that validation and test
each contain one complete season. A one-week recovery lag would make the
removal rate identically one (each week's positives leave the infectious pool
the next week), the degeneracy that ruled out the annual measles series; the
two-week lag of the COVID-19 protocol avoids it. With no deaths, ``D = 0``;
the death rate is then constant at its lower clip and is held out of the VAR,
validation selects the (window, lag bound) on new cases alone, and only new
cases are scored. The influenza tests form their own Holm family, separate
from the COVID-19 families, so adding the pathogen leaves every COVID-19 result
unchanged.

Per origin the script computes (i) every point model of
``rolling_origin_benchmark.forecast_all_models`` on the held-out origins and
(ii) the probabilistic base forecasts of Issue `#12` (VAR Monte Carlo quantiles
of the tuned stick-breaking model, ARIMA quantiles, persistence points) on the
validation and held-out origins. Rolling conformal calibration, scoring, and
the paired tests are derived from these two tables.

Fit status. Third-party warnings are silenced in every worker, so the fit
status is recorded instead: each base-forecast row carries the Stage 2 path of
the tuned model, whether its Monte Carlo draws used the eigen fallback for the
innovation covariance, the selected ARIMA order, whether that ARIMA fit
converged, and the number of non-converged ARIMA candidate orders.
``panel_fit_diagnostics.csv`` counts them per dataset and split. Loss
differentials, scale errors, and calibrated intervals must be finite; a
missing or infinite value stops the run instead of entering a mean or a test.

Reproducibility. ``--stage render`` rebuilds every derived artifact from the
committed model-fit CSVs without fitting: the LaTeX macros reproduce exactly,
and the derived CSVs agree up to floating-point rounding in the last digits,
because BLAS kernels differ between CPUs. A refit (``--stage all``) also
repeats the ARIMA likelihood optimization, whose result can differ across CPUs
by about 1e-5 relative; the tests use the tolerances of Issue `#12`.

Symbols: ``K`` is the number of rolling origins, ``H`` the forecast horizon,
``M`` the number of Monte Carlo replicates.

Outputs (``paper/companion_figures/panel/``):
- panel_validation_grid.csv, panel_point_per_origin.csv,
  panel_base_forecasts.csv (the three files that need model fits)
- panel_datasets.csv, panel_point_summary.csv, panel_point_paired_tests.csv,
  panel_interval_per_origin.csv, panel_interval_summary.csv,
  panel_interval_paired_tests.csv, panel_score_shift.csv,
  panel_fit_diagnostics.csv
- panel_evaluation.png (300 DPI)
- paper/generated/panel_metrics.tex
"""

from __future__ import annotations

import os

# Single-threaded linear algebra: the origins are distributed over worker
# processes, and nested BLAS threads oversubscribe the cores. This must run
# before numpy is imported.
for _env_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_env_var, "1")

import argparse  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import figure_style as fs  # noqa: E402
import probabilistic_rolling_benchmark as prb  # noqa: E402
import rolling_origin_benchmark as rob  # noqa: E402
from benchmark_static_vs_dynamic import (  # noqa: E402
    ARIMA_LOGDIFF_MAX_ORDER,
    _backward_increments,
    _compute_metrics,
)
from frozen_flunet_loader import load_frozen_flunet  # noqa: E402
from frozen_owid_loader import load_frozen_owid  # noqa: E402
from rolling_origin_benchmark import CadenceSpec  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = REPO_ROOT / "paper" / "companion_figures" / "panel"
VAL_CSV_PATH = OUT_DIR / "panel_validation_grid.csv"
POINT_ORIGIN_CSV_PATH = OUT_DIR / "panel_point_per_origin.csv"
BASE_CSV_PATH = OUT_DIR / "panel_base_forecasts.csv"
DATASET_CSV_PATH = OUT_DIR / "panel_datasets.csv"
POINT_SUMMARY_CSV_PATH = OUT_DIR / "panel_point_summary.csv"
POINT_PAIRED_CSV_PATH = OUT_DIR / "panel_point_paired_tests.csv"
INTERVAL_ORIGIN_CSV_PATH = OUT_DIR / "panel_interval_per_origin.csv"
INTERVAL_SUMMARY_CSV_PATH = OUT_DIR / "panel_interval_summary.csv"
INTERVAL_PAIRED_CSV_PATH = OUT_DIR / "panel_interval_paired_tests.csv"
SHIFT_CSV_PATH = OUT_DIR / "panel_score_shift.csv"
FIT_DIAG_CSV_PATH = OUT_DIR / "panel_fit_diagnostics.csv"
FIG_PATH = OUT_DIR / "panel_evaluation.png"
LATEX_PATH = REPO_ROOT / "paper" / "generated" / "panel_metrics.tex"

M_REPLICATES = prb.M_REPLICATES
PANEL_BASE_SEED = 20261210
TUNED_VARIANT = prb.TUNED_VARIANT
SPLITS: tuple[str, ...] = prb.SPLITS
OUTCOMES: tuple[str, ...] = prb.OUTCOMES

# COVID-19 weekly protocol shared by the countries and the global contrast.
COVID_WINDOW_END = "2023-04-30"
COVID_TRAIN_END = "2022-01-02"
COVID_VAL_END = "2022-08-28"
MAX_ZERO_WEEK_SHARE = 0.10

# Influenza protocol (second pathogen): United States, WHO FluNet, ISO weeks
# indexed by their Sunday. Seasons run from ISO week 40 to ISO week 39.
FLU_WINDOW_START = "2015-10-11"  # first ISO week with two FluNet origin sources
FLU_WINDOW_END = "2019-09-29"  # ISO week 2019-W39, end of the 2018-19 season
FLU_TRAIN_END = "2017-10-01"  # ISO week 2017-W39, end of the 2016-17 season
FLU_VAL_END = "2018-09-30"  # ISO week 2018-W39, end of the 2017-18 season


# ---------------------------------------------------------------------------
# Dataset registry
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PanelDataset:
    """One evaluated series: identity, role in the panel, and protocol."""

    dataset_id: str
    group: str  # "country", "contrast", or "pathogen"
    label: str
    tag: str  # letters only; used in LaTeX macro names
    iso_code: str
    source: str  # key of ``_LOADERS``
    pathogen: str
    spec: CadenceSpec
    outcomes: tuple[str, ...] = OUTCOMES  # outcomes the dataset records and is scored on


def _covid_weekly_spec(dataset_id: str, iso_code: str, label: str) -> CadenceSpec:
    return CadenceSpec(
        cadence_id=dataset_id,
        iso_code=iso_code,
        loader_cadence="weekly_2020_2026",
        end_date=COVID_WINDOW_END,
        freq="W-SUN",
        w_ref=1,
        recovery_lag=2,
        horizon=4,
        stride_steps=1,
        overlap_lag_q=3,
        train_end=COVID_TRAIN_END,
        val_end=COVID_VAL_END,
        w_grid=(1, 2, 3),
        max_lag_grid=(1, 2, 3, 4, 6),
        label=label,
        horizon_unit="w",
        recent_mean_steps=4,
        season_steps=0,
    )


def _flu_weekly_spec() -> CadenceSpec:
    """Weekly COVID-19 configuration on the influenza seasons (see the module docstring)."""
    return CadenceSpec(
        cadence_id="flu_usa",
        iso_code="USA",
        loader_cadence="flunet_weekly",
        end_date=FLU_WINDOW_END,
        freq="W-SUN",
        w_ref=1,
        recovery_lag=2,
        horizon=4,
        stride_steps=1,
        overlap_lag_q=3,
        train_end=FLU_TRAIN_END,
        val_end=FLU_VAL_END,
        w_grid=(1, 2, 3),
        max_lag_grid=(1, 2, 3, 4, 6),
        label="Influenza, United States",
        horizon_unit="w",
        recent_mean_steps=4,
        season_steps=0,
    )


# (ISO code, label, macro tag), alphabetical by label.
COUNTRY_CANDIDATES: tuple[tuple[str, str, str], ...] = (
    ("BRA", "Brazil", "Bra"),
    ("IND", "India", "Ind"),
    ("JPN", "Japan", "Jpn"),
    ("MEX", "Mexico", "Mex"),
    ("ZAF", "South Africa", "Zaf"),
    ("GBR", "United Kingdom", "Gbr"),
    ("USA", "United States", "Usa"),
)
# Countries that pass ``reporting_completeness`` (asserted in ``build_dataset_inventory``).
COUNTRY_CODES: tuple[str, ...] = ("BRA", "IND", "JPN", "MEX", "GBR", "USA")


def _build_registry() -> dict[str, PanelDataset]:
    reg: dict[str, PanelDataset] = {}
    for code, label, tag in COUNTRY_CANDIDATES:
        if code not in COUNTRY_CODES:
            continue
        ds_id = f"covid_{code.lower()}"
        reg[ds_id] = PanelDataset(
            dataset_id=ds_id,
            group="country",
            label=label,
            tag=tag,
            iso_code=code,
            source="owid_covid_weekly",
            pathogen="COVID-19",
            spec=_covid_weekly_spec(ds_id, code, label),
        )
    reg["covid_world"] = PanelDataset(
        dataset_id="covid_world",
        group="contrast",
        label="World (aggregate)",
        tag="Wrl",
        iso_code="OWID_WRL",
        source="owid_covid_weekly",
        pathogen="COVID-19",
        spec=_covid_weekly_spec("covid_world", "OWID_WRL", "World (aggregate)"),
    )
    # Appended last so that the seeds of the COVID-19 datasets do not change.
    reg["flu_usa"] = PanelDataset(
        dataset_id="flu_usa",
        group="pathogen",
        label="Influenza, United States",
        tag="Flu",
        iso_code="USA",
        source="flunet_weekly",
        pathogen="Influenza",
        spec=_flu_weekly_spec(),
        outcomes=("cases",),
    )
    return reg


PANEL_DATASETS: dict[str, PanelDataset] = _build_registry()


def datasets_in_group(group: str) -> list[PanelDataset]:
    return [ds for ds in PANEL_DATASETS.values() if ds.group == group]


def _load_owid_covid_weekly(ds: PanelDataset) -> pd.DataFrame:
    return load_frozen_owid(
        iso_code=ds.iso_code,
        cadence=ds.spec.loader_cadence,
        end_date=ds.spec.end_date,
        verify=True,
    )


def _load_flunet_weekly(ds: PanelDataset) -> pd.DataFrame:
    return load_frozen_flunet(start=FLU_WINDOW_START, end=FLU_WINDOW_END, verify=True)


_LOADERS = {"owid_covid_weekly": _load_owid_covid_weekly, "flunet_weekly": _load_flunet_weekly}


def load_panel_series(ds: PanelDataset) -> pd.DataFrame:
    """Cumulative ``[C, D, N]`` frame of a dataset on its native index."""
    return _LOADERS[ds.source](ds)


def reporting_completeness(
    raw_df: pd.DataFrame, train_end: str, outcomes: tuple[str, ...] = OUTCOMES
) -> dict[str, float]:
    """Share of post-training periods with zero (or negative) reported increments.

    Input: a cumulative ``[C, D]`` frame, the training boundary, and the
    outcomes the dataset records. Output: the number of periods after the
    boundary and the shares of them with a non-positive increment of cases and
    of deaths (``nan`` for an outcome the dataset does not record).
    """
    inc = raw_df[["C", "D"]].astype(float).diff()
    post = inc.loc[inc.index > pd.Timestamp(train_end)]
    n_post = int(len(post))

    def share(col: str, outcome: str) -> float:
        if not n_post or outcome not in outcomes:
            return math.nan
        return float((post[col] <= 0.0).mean())

    return {
        "n_post_train": n_post,
        "zero_case_share": share("C", "cases"),
        "zero_death_share": share("D", "deaths"),
    }


def is_reporting_complete(stats: dict[str, float]) -> bool:
    """True if every recorded outcome has at most ``MAX_ZERO_WEEK_SHARE`` non-positive weeks."""
    shares = [
        float(stats[key])
        for key in ("zero_case_share", "zero_death_share")
        if not math.isnan(float(stats[key]))
    ]
    return bool(shares) and all(s <= MAX_ZERO_WEEK_SHARE for s in shares)


# ---------------------------------------------------------------------------
# Per-origin work
# ---------------------------------------------------------------------------


def panel_origins(ds: PanelDataset, raw_df: pd.DataFrame) -> tuple[list[pd.Timestamp], list[pd.Timestamp]]:
    """Validation and held-out origins of a dataset (same builder as the harness)."""
    return rob.build_origins(raw_df.index, ds.spec)


def observed_increments(raw_df: pd.DataFrame, t0: pd.Timestamp, horizon: int) -> dict[str, np.ndarray]:
    """Raw incident cases and deaths at steps 1..H after ``t0``."""
    loc0 = int(raw_df.index.get_loc(t0))
    sl = slice(loc0 + 1, loc0 + 1 + horizon)
    return {
        "cases": _backward_increments(
            raw_df["C"].iloc[sl].to_numpy(dtype=float), float(raw_df["C"].iloc[loc0])
        ),
        "deaths": _backward_increments(
            raw_df["D"].iloc[sl].to_numpy(dtype=float), float(raw_df["D"].iloc[loc0])
        ),
    }


def _panel_seed(dataset_id: str, split: str, origin_idx: int) -> list[int]:
    return [
        PANEL_BASE_SEED,
        list(PANEL_DATASETS).index(dataset_id),
        SPLITS.index(split),
        int(origin_idx),
    ]


_POINT_PARITY_RTOL = 1e-9


def _assert_same_forecast(name: str, a: np.ndarray, b: np.ndarray, where: str) -> None:
    if not np.allclose(a, b, rtol=_POINT_PARITY_RTOL, atol=1e-9):
        raise RuntimeError(f"{name} differs between the point and the interval path at {where}")


def run_panel_origin(
    task: tuple[object, ...],
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Worker: point-model scores (held-out origins) and base forecasts of one origin.

    Input: (dataset id, split, origin index, origin date, full raw frame,
    validation-selected parameters, number of Monte Carlo paths). The raw
    frame may extend beyond the origin; it is only read through
    ``truncate_raw`` inside the harness entry points. Output: per-model metric
    rows (empty on validation origins) and long-format base-forecast rows.
    """
    rob.silence_third_party_noise()
    ds_id, split, origin_idx, t0_str, raw_df, best_params, n_paths = task
    ds = PANEL_DATASETS[str(ds_id)]
    spec = ds.spec
    t0 = pd.Timestamp(t0_str)
    obs = observed_increments(raw_df, t0, spec.horizon)
    loc0 = int(raw_df.index.get_loc(t0))
    target_dates = [
        d.strftime("%Y-%m-%d") for d in raw_df.index[loc0 + 1 : loc0 + 1 + spec.horizon]
    ]

    rng = np.random.default_rng(_panel_seed(str(ds_id), str(split), int(origin_idx)))
    diag: dict[str, object] = {}
    fc = prb.forecast_origin_probabilistic(
        raw_df,
        t0,
        spec,
        best_params[TUNED_VARIANT],
        int(n_paths),
        rng,
        comparator_window=spec.w_ref,
        diagnostics=diag,
    )

    point_rows: list[dict[str, object]] = []
    if split == "test":
        preds = rob.forecast_all_models(raw_df, t0, spec, best_params, include_baselines=True)
        where = f"{ds_id} {t0_str}"
        for outcome, pos in (("cases", 2), ("deaths", 3)):
            _assert_same_forecast(
                "DynaSIR point", preds["dynasir_stick_tuned"][pos], fc[outcome]["dynasir_point"], where
            )
            _assert_same_forecast("ARIMA point", preds["arima"][pos], fc[outcome]["arima_point"], where)
            for pkey in ("persist_last", "persist_mean"):
                _assert_same_forecast(pkey, preds[pkey][pos], fc[outcome][f"{pkey}_point"], where)
        no_deaths = {"mae": math.nan, "rmse": math.nan, "smape": math.nan}
        for model_key in rob.model_keys_for(spec):
            _, _, pred_c, pred_d, info = preds[model_key]
            mc = _compute_metrics(obs["cases"], pred_c)
            md = _compute_metrics(obs["deaths"], pred_d) if "deaths" in ds.outcomes else no_deaths
            point_rows.append(
                {
                    "dataset": ds_id,
                    "origin_idx": int(origin_idx),
                    "t_stop": t0_str,
                    "target_end": target_dates[-1],
                    "horizon_steps": int(spec.horizon),
                    "model_key": model_key,
                    "model_label": rob.MODEL_LABEL_MAP[model_key],
                    "selected_var_lag": info.get("selected_lag"),
                    "var_lag_bound": info.get("lag_bound"),
                    "var_path": info.get("var_path", ""),
                    "arima_order_cases": info.get("arima_order_cases", ""),
                    "arima_order_deaths": info.get("arima_order_deaths", ""),
                    "de_success": info.get("de_success"),
                    "mae_cases": mc["mae"],
                    "rmse_cases": mc["rmse"],
                    "smape_cases": mc["smape"],
                    "mae_deaths": md["mae"],
                    "rmse_deaths": md["rmse"],
                    "smape_deaths": md["smape"],
                }
            )

    base_rows: list[dict[str, object]] = []
    for outcome in ds.outcomes:
        for h_idx in range(spec.horizon):
            row: dict[str, object] = {
                "cadence": ds_id,
                "target_type": "raw",
                "split": split,
                "origin_idx": int(origin_idx),
                "t_stop": t0_str,
                "horizon_step": h_idx + 1,
                "target_date": target_dates[h_idx],
                "outcome": outcome,
                "y_obs": float(obs[outcome][h_idx]),
            }
            for key, arr in fc[outcome].items():
                row[key] = float(arr[h_idx])
            arima_info = diag[outcome]
            row["var_path"] = str(diag["var_path"])
            row["cov_psd_fallback"] = bool(diag["cov_psd_fallback"])
            row["arima_order"] = str(arima_info["order"])
            row["arima_converged"] = bool(arima_info["converged"])
            row["arima_nonconverged_candidates"] = int(arima_info["nonconverged_candidates"])
            base_rows.append(row)
    return point_rows, base_rows


def select_on_cases(
    grid: pd.DataFrame, spec: CadenceSpec
) -> tuple[pd.DataFrame, dict[str, tuple[int, int]]]:
    """Validation selection on new cases alone, for a dataset that records no deaths.

    The harness selects on the mean of the case and death sMAPE. Without
    deaths the death columns carry no information, so they are blanked, the
    two composite columns are set to their case values, and the (window, lag
    bound) is re-selected per variant with the harness's tie-break (lowest
    sMAPE, then smaller lag bound, then window closest to ``w_ref``).
    """
    out = grid.copy()
    death_cols = [c for c in out.columns if c.endswith("_deaths")]
    out[death_cols] = np.nan
    out["val_mean_smape_raw"] = out["val_mean_smape_raw_cases"]
    out["val_mean_smape_smooth"] = out["val_mean_smape_smooth_cases"]
    out["is_selected"] = False
    params: dict[str, tuple[int, int]] = {}
    for variant in out["variant"].drop_duplicates():
        grp = out[out["variant"] == variant].copy()
        grp["_w_dist"] = (grp["window"] - spec.w_ref).abs()
        best_idx = grp.sort_values(
            by=["val_mean_smape_raw", "max_lag", "_w_dist", "window"], kind="stable"
        ).index[0]
        out.loc[best_idx, "is_selected"] = True
        params[str(variant)] = (int(out.loc[best_idx, "window"]), int(out.loc[best_idx, "max_lag"]))
    return out, params


def _validation_task(ds_id: str) -> tuple[pd.DataFrame, dict[str, tuple[int, int]]]:
    rob.silence_third_party_noise()
    ds = PANEL_DATASETS[ds_id]
    raw_df = load_panel_series(ds)
    val_origins, _ = panel_origins(ds, raw_df)
    df_ref = rob.preprocess_data(raw_df, window=ds.spec.w_ref, frequency=ds.spec.freq).copy()
    grid, params = rob.run_validation_grid(ds.spec, raw_df, df_ref, val_origins)
    if "deaths" not in ds.outcomes:
        grid, params = select_on_cases(grid, ds.spec)
    return grid, params


def run_validation(workers: int) -> tuple[pd.DataFrame, dict[str, dict[str, tuple[int, int]]]]:
    """Validation grid of every dataset; selection uses validation origins only."""
    ids = list(PANEL_DATASETS)
    if workers <= 1:
        results = [_validation_task(ds_id) for ds_id in ids]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_validation_task, ids, chunksize=1))
    grids = []
    best: dict[str, dict[str, tuple[int, int]]] = {}
    for ds_id, (grid, params) in zip(ids, results):
        grids.append(grid.rename(columns={"cadence": "dataset"}))
        best[ds_id] = params
        print(f"[validation] {ds_id}: {params}", flush=True)
    return pd.concat(grids, ignore_index=True), best


def tuned_params_from_grid(val_grid_df: pd.DataFrame) -> dict[str, dict[str, tuple[int, int]]]:
    """Validation-selected (window, lag bound) per dataset and variant, from the grid CSV."""
    sel = val_grid_df[val_grid_df["is_selected"].astype(bool)]
    out: dict[str, dict[str, tuple[int, int]]] = {}
    for ds_id in PANEL_DATASETS:
        out[ds_id] = {}
        for variant in ("stickbreaking_log_alpha", "stock_indep_logit"):
            row = sel[(sel["dataset"] == ds_id) & (sel["variant"] == variant)]
            if len(row) != 1:
                raise RuntimeError(f"Expected one selected {variant} row for {ds_id}")
            out[ds_id][variant] = (int(row["window"].iloc[0]), int(row["max_lag"].iloc[0]))
    return out


def build_tasks(
    best: dict[str, dict[str, tuple[int, int]]], n_paths: int = M_REPLICATES
) -> list[tuple[object, ...]]:
    """Deterministic task list over every dataset, both splits, and every origin."""
    tasks: list[tuple[object, ...]] = []
    for ds_id, ds in PANEL_DATASETS.items():
        raw_df = load_panel_series(ds)
        val_origins, test_origins = panel_origins(ds, raw_df)
        for split, origins in (("validation", val_origins), ("test", test_origins)):
            for o_idx, t0 in enumerate(origins):
                tasks.append(
                    (ds_id, split, o_idx, t0.strftime("%Y-%m-%d"), raw_df, best[ds_id], n_paths)
                )
    return tasks


def run_forecasts(
    best: dict[str, dict[str, tuple[int, int]]], workers: int, n_paths: int = M_REPLICATES
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Point-model scores and base forecasts at every origin of every dataset."""
    tasks = build_tasks(best, n_paths)
    point_rows: list[dict[str, object]] = []
    base_rows: list[dict[str, object]] = []
    if workers <= 1:
        for i, task in enumerate(tasks):
            p_rows, b_rows = run_panel_origin(task)
            point_rows.extend(p_rows)
            base_rows.extend(b_rows)
            print(f"[progress] {i + 1}/{len(tasks)} origins", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for i, (p_rows, b_rows) in enumerate(pool.map(run_panel_origin, tasks, chunksize=1)):
                point_rows.extend(p_rows)
                base_rows.extend(b_rows)
                if (i + 1) % 16 == 0 or i + 1 == len(tasks):
                    print(f"[progress] {i + 1}/{len(tasks)} origins", flush=True)

    ds_rank = {ds_id: i for i, ds_id in enumerate(PANEL_DATASETS)}
    model_rank = {k: i for i, (k, _) in enumerate(rob.MODEL_SPECS)}
    point_df = pd.DataFrame(point_rows)
    point_df["_d"] = point_df["dataset"].map(ds_rank)
    point_df["_m"] = point_df["model_key"].map(model_rank)
    point_df = (
        point_df.sort_values(["_d", "_m", "origin_idx"], kind="stable")
        .drop(columns=["_d", "_m"])
        .reset_index(drop=True)
    )
    base_df = pd.DataFrame(base_rows)
    base_df["_d"] = base_df["cadence"].map(ds_rank)
    base_df = (
        base_df.sort_values(["_d", "outcome", "split", "origin_idx", "horizon_step"], kind="stable")
        .drop(columns=["_d"])
        .reset_index(drop=True)
    )
    return point_df, base_df


# ---------------------------------------------------------------------------
# Dataset inventory
# ---------------------------------------------------------------------------


def _candidate_datasets() -> list[PanelDataset]:
    """Evaluated datasets plus the pinned countries that fail the completeness rule."""
    out: list[PanelDataset] = []
    for code, label, tag in COUNTRY_CANDIDATES:
        ds_id = f"covid_{code.lower()}"
        if ds_id in PANEL_DATASETS:
            out.append(PANEL_DATASETS[ds_id])
        else:
            out.append(
                PanelDataset(
                    dataset_id=ds_id,
                    group="excluded",
                    label=label,
                    tag=tag,
                    iso_code=code,
                    source="owid_covid_weekly",
                    pathogen="COVID-19",
                    spec=_covid_weekly_spec(ds_id, code, label),
                )
            )
    out.extend(ds for ds in PANEL_DATASETS.values() if ds.group != "country")
    return out


def build_dataset_inventory(val_grid_df: pd.DataFrame) -> pd.DataFrame:
    """One row per candidate dataset: window, split, completeness, tuned parameters.

    Raises if the hard-coded list of evaluated countries differs from the set
    of pinned countries that pass ``reporting_completeness``.
    """
    tuned = tuned_params_from_grid(val_grid_df)
    rows: list[dict[str, object]] = []
    passing: list[str] = []
    for ds in _candidate_datasets():
        raw_df = load_panel_series(ds)
        spec = ds.spec
        stats = reporting_completeness(raw_df, spec.train_end, ds.outcomes)
        complete = is_reporting_complete(stats)
        if ds.source == "owid_covid_weekly" and ds.iso_code != "OWID_WRL" and complete:
            passing.append(ds.iso_code)
        val_origins, test_origins = panel_origins(ds, raw_df)
        inc = raw_df[["C", "D"]].astype(float).diff()
        test_inc = inc.loc[inc.index > test_origins[0]]
        evaluated = ds.dataset_id in PANEL_DATASETS
        has_deaths = "deaths" in ds.outcomes
        row: dict[str, object] = {
            "dataset": ds.dataset_id,
            "group": ds.group,
            "label": ds.label,
            "iso_code": ds.iso_code,
            "pathogen": ds.pathogen,
            "freq": spec.freq,
            "population": float(raw_df["N"].iloc[-1]),
            "start_date": raw_df.index[0].strftime("%Y-%m-%d"),
            "end_date": raw_df.index[-1].strftime("%Y-%m-%d"),
            "n_periods": int(len(raw_df)),
            "train_end": spec.train_end,
            "val_end": spec.val_end,
            "horizon": int(spec.horizon),
            "n_val_origins": int(len(val_origins)),
            "n_test_origins": int(len(test_origins)),
            "first_test_origin": test_origins[0].strftime("%Y-%m-%d"),
            "last_test_origin": test_origins[-1].strftime("%Y-%m-%d"),
            "total_cases": float(raw_df["C"].iloc[-1]),
            "total_deaths": float(raw_df["D"].iloc[-1]) if has_deaths else math.nan,
            "test_cases": float(test_inc["C"].sum()),
            "test_deaths": float(test_inc["D"].sum()) if has_deaths else math.nan,
            "n_post_train": int(stats["n_post_train"]),
            "zero_case_share_pct": float(stats["zero_case_share"] * 100.0),
            "zero_death_share_pct": float(stats["zero_death_share"] * 100.0),
            "reporting_complete": bool(complete),
            "evaluated": bool(evaluated),
            "stick_window": tuned[ds.dataset_id][TUNED_VARIANT][0] if evaluated else np.nan,
            "stick_max_lag": tuned[ds.dataset_id][TUNED_VARIANT][1] if evaluated else np.nan,
            "stock_window": tuned[ds.dataset_id]["stock_indep_logit"][0] if evaluated else np.nan,
            "stock_max_lag": tuned[ds.dataset_id]["stock_indep_logit"][1] if evaluated else np.nan,
        }
        rows.append(row)
    if sorted(passing) != sorted(COUNTRY_CODES):
        raise RuntimeError(
            f"Evaluated countries {sorted(COUNTRY_CODES)} differ from the countries that pass "
            f"the reporting-completeness rule {sorted(passing)}"
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Point accuracy: summary and paired tests
# ---------------------------------------------------------------------------

POINT_REFERENCE = "dynasir_stick_tuned"
POINT_COMPARATORS: tuple[str, ...] = (
    "arima",
    "persist_last",
    "persist_mean",
    "dynasir_const_last",
    "dynasir_const_mean",
)
POINT_METRICS: tuple[str, ...] = ("smape_cases", "smape_deaths")
SCALE_MODEL = "persist_last"
POOLED_ID = "pooled_countries"


def summarize_point(point_df: pd.DataFrame) -> pd.DataFrame:
    """Across-origin point accuracy per dataset and model.

    ``rel_mae_*`` is the mean absolute error divided by the mean absolute
    error of last-observed incidence persistence on the same origins, so that
    datasets with different count scales can be compared. An outcome that a
    dataset does not record is left empty (``nan``).
    """
    rows: list[dict[str, object]] = []
    for ds_id in PANEL_DATASETS:
        ds_outcomes = PANEL_DATASETS[ds_id].outcomes
        sub = point_df[point_df["dataset"] == ds_id]
        scale = sub[sub["model_key"] == SCALE_MODEL]
        for model_key in rob.model_keys_for(PANEL_DATASETS[ds_id].spec):
            grp = sub[sub["model_key"] == model_key].sort_values("origin_idx")
            if set(grp["origin_idx"]) != set(scale["origin_idx"]):
                raise RuntimeError(f"{ds_id}/{model_key}: origins differ from the scale model")
            row: dict[str, object] = {
                "dataset": ds_id,
                "model_key": model_key,
                "model_label": rob.MODEL_LABEL_MAP[model_key],
                "n_origins": int(len(grp)),
                "block_len": int(rob.default_block_length(len(grp))),
            }
            for outcome in OUTCOMES:
                if outcome not in ds_outcomes:
                    for name in (
                        f"mean_smape_{outcome}",
                        f"median_smape_{outcome}",
                        f"mean_smape_{outcome}_ci_lo",
                        f"mean_smape_{outcome}_ci_hi",
                        f"mean_mae_{outcome}",
                        f"rel_mae_{outcome}",
                    ):
                        row[name] = math.nan
                    continue
                sm = grp[f"smape_{outcome}"].to_numpy(dtype=float)
                lo, hi = rob.moving_block_bootstrap_ci(sm)
                row[f"mean_smape_{outcome}"] = float(sm.mean())
                row[f"median_smape_{outcome}"] = float(np.median(sm))
                row[f"mean_smape_{outcome}_ci_lo"] = float(lo)
                row[f"mean_smape_{outcome}_ci_hi"] = float(hi)
                if not np.all(np.isfinite(sm)):
                    raise RuntimeError(f"{ds_id}/{model_key}: non-finite sMAPE ({outcome})")
                mae = float(grp[f"mae_{outcome}"].mean())
                mae_scale = float(scale[f"mae_{outcome}"].mean())
                if not (math.isfinite(mae) and math.isfinite(mae_scale) and mae_scale > 0.0):
                    raise RuntimeError(
                        f"{ds_id}/{model_key}: MAE {mae} or scale MAE {mae_scale} ({outcome}) "
                        "is not finite and positive"
                    )
                row[f"mean_mae_{outcome}"] = mae
                row[f"rel_mae_{outcome}"] = mae / mae_scale
            rows.append(row)
    out = pd.DataFrame(rows)
    for outcome in OUTCOMES:
        out[f"rank_smape_{outcome}"] = (
            out.groupby("dataset")[f"mean_smape_{outcome}"].rank(method="min").astype("Int64")
        )
    return out


def _paired_row(diff: np.ndarray, lag_q: int) -> dict[str, object]:
    """HLN-DM test, block-bootstrap interval, and win rate of one loss differential.

    A missing or infinite differential (a model absent at an origin, or an
    unbounded interval score) raises, because it would otherwise turn into a
    missing p-value that Holm's adjustment reports as 1.
    """
    diff = np.asarray(diff, dtype=float)
    if diff.size == 0 or not np.all(np.isfinite(diff)):
        raise RuntimeError("Loss differential is empty or contains a missing or infinite value")
    stat, pval, kernel = rob.hln_dm_test(diff, lag_q)
    lo, hi = rob.moving_block_bootstrap_ci(diff)
    return {
        "n_origins": int(len(diff)),
        "mean_diff": float(diff.mean()),
        "ci95_lo": float(lo),
        "ci95_hi": float(hi),
        "win_rate_pct": float((diff > 0.0).mean() * 100.0),
        "tie_rate_pct": float((diff == 0.0).mean() * 100.0),
        "dm_lag_q": int(lag_q),
        "dm_kernel": kernel,
        "dm_stat": float(stat),
        "dm_p": float(pval),
    }


def _pooled_differential(
    pivots: dict[str, pd.DataFrame], ref: str, comp: str
) -> tuple[np.ndarray, int]:
    """Cross-country mean of comparator-minus-reference losses at each origin.

    The countries share one weekly origin grid, so averaging over countries at
    a fixed origin date keeps the time ordering that the Diebold-Mariano test
    needs and absorbs the dependence between countries at the same date.
    """
    country_ids = [ds.dataset_id for ds in datasets_in_group("country")]
    stops = [tuple(pivots[ds_id].index) for ds_id in country_ids]
    if len(set(stops)) != 1:
        raise RuntimeError("Countries do not share one origin grid; pooling is undefined")
    diffs = np.vstack(
        [(pivots[ds_id][comp] - pivots[ds_id][ref]).to_numpy(dtype=float) for ds_id in country_ids]
    )
    lag_q = {PANEL_DATASETS[ds_id].spec.overlap_lag_q for ds_id in country_ids}
    if len(lag_q) != 1:
        raise RuntimeError("Countries do not share one forecast overlap order")
    return diffs.mean(axis=0), int(lag_q.pop())


PAIRED_FAMILIES: tuple[str, ...] = ("pooled", "per_dataset", "pathogen")


def paired_family(ds: PanelDataset) -> str:
    """Holm family of a dataset's per-dataset tests: COVID-19 datasets or the second pathogen."""
    return "pathogen" if ds.group == "pathogen" else "per_dataset"


def _metric_outcome(metric_label: str) -> str:
    for outcome in OUTCOMES:
        if metric_label.endswith(f"_{outcome}"):
            return outcome
    raise ValueError(f"Metric {metric_label} does not name an outcome")


def _paired_tests(
    loss_df: pd.DataFrame,
    key_col: str,
    reference: str,
    comparators: tuple[str, ...],
    metrics: tuple[tuple[str, str, str], ...],
) -> pd.DataFrame:
    """Per-dataset and pooled-country HLN Diebold-Mariano tests.

    ``metrics`` lists (label, loss column, outcome filter); an empty filter
    means the loss column already identifies the outcome. A dataset is tested
    only on the outcomes it records. Differentials are comparator minus
    reference, so a positive mean favours the reference. Holm adjustment is
    applied separately within the per-dataset COVID-19 family, within the
    pooled-country family, and within the second-pathogen family; all three
    are fixed here in code and were not pre-registered.
    """
    rows: list[dict[str, object]] = []
    for metric_label, loss_col, outcome in metrics:
        m_outcome = _metric_outcome(metric_label)
        pivots: dict[str, pd.DataFrame] = {}
        for ds_id, ds in PANEL_DATASETS.items():
            if m_outcome not in ds.outcomes:
                continue
            sub = loss_df[loss_df["dataset"] == ds_id]
            if outcome:
                sub = sub[sub["outcome"] == outcome]
            pivots[ds_id] = sub.pivot(index="t_stop", columns=key_col, values=loss_col).sort_index()
        for ds_id, ds in PANEL_DATASETS.items():
            if ds_id not in pivots:
                continue
            for comp in comparators:
                diff = (pivots[ds_id][comp] - pivots[ds_id][reference]).to_numpy(dtype=float)
                rows.append(
                    {
                        "family": paired_family(ds),
                        "dataset": ds_id,
                        "ref": reference,
                        "comp": comp,
                        "metric": metric_label,
                        **_paired_row(diff, ds.spec.overlap_lag_q),
                    }
                )
        for comp in comparators:
            diff, lag_q = _pooled_differential(pivots, reference, comp)
            rows.append(
                {
                    "family": "pooled",
                    "dataset": POOLED_ID,
                    "ref": reference,
                    "comp": comp,
                    "metric": metric_label,
                    **_paired_row(diff, lag_q),
                }
            )
    out = pd.DataFrame(rows)
    out["dm_p_holm"] = np.nan
    for family in PAIRED_FAMILIES:
        mask = (out["family"] == family).to_numpy()
        if mask.any():
            out.loc[mask, "dm_p_holm"] = rob.holm_adjust(out.loc[mask, "dm_p"].to_numpy(dtype=float))
    fam_rank = {family: i for i, family in enumerate(PAIRED_FAMILIES)}
    ds_rank = {POOLED_ID: -1, **{ds_id: i for i, ds_id in enumerate(PANEL_DATASETS)}}
    met_rank = {m[0]: i for i, m in enumerate(metrics)}
    comp_rank = {c: i for i, c in enumerate(comparators)}
    out["_f"] = out["family"].map(fam_rank)
    out["_d"] = out["dataset"].map(ds_rank)
    out["_m"] = out["metric"].map(met_rank)
    out["_c"] = out["comp"].map(comp_rank)
    return (
        out.sort_values(["_f", "_d", "_m", "_c"], kind="stable")
        .drop(columns=["_f", "_d", "_m", "_c"])
        .reset_index(drop=True)
    )


def compute_point_paired(point_df: pd.DataFrame) -> pd.DataFrame:
    """Paired tests of the tuned DynaSIR model against each comparator on sMAPE."""
    return _paired_tests(
        point_df,
        "model_key",
        POINT_REFERENCE,
        POINT_COMPARATORS,
        tuple((m, m, "") for m in POINT_METRICS),
    )


# ---------------------------------------------------------------------------
# Predictive intervals: calibration, summary, and paired tests
# ---------------------------------------------------------------------------

INTERVAL_REFERENCE = prb.PAIRED_REFERENCE
INTERVAL_COMPARATORS: tuple[str, ...] = prb.PAIRED_COMPARATORS
INTERVAL_METRICS: tuple[tuple[str, str, str], ...] = (
    ("wis_log_cases", "wis_log", "cases"),
    ("wis_log_deaths", "wis_log", "deaths"),
)


def _order_by_dataset(df: pd.DataFrame, extra: list[str]) -> pd.DataFrame:
    ds_rank = {ds_id: i for i, ds_id in enumerate(PANEL_DATASETS)}
    out = df.copy()
    out["_d"] = out["dataset"].map(ds_rank)
    if "method" in out.columns:
        out["_m"] = out["method"].map({m: i for i, m in enumerate(prb.METHOD_KEYS)})
    else:
        out["_m"] = 0
    return (
        out.sort_values(["_d", *extra], kind="stable").drop(columns=["_d", "_m"]).reset_index(drop=True)
    )


def derive_interval_frames(base_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Per-origin interval scores, their summary, and the calibration-score shift.

    Rolling conformal calibration and scoring are those of Issue `#12`
    (``probabilistic_rolling_benchmark``), applied to each dataset separately.
    """
    interval_df = prb.build_intervals(base_df)
    bounds = interval_df[[c for c in interval_df.columns if c.startswith(("lower_", "upper_"))]]
    if bounds.empty or not np.all(np.isfinite(bounds.to_numpy(dtype=float))):
        raise RuntimeError(
            "An interval bound is missing or infinite (too few calibration origins?)"
        )
    scored_df = prb.score_intervals(interval_df)
    per_origin_df = prb.aggregate_per_origin(scored_df).rename(columns={"cadence": "dataset"})
    summary_df = prb.summarize_scores(
        per_origin_df.rename(columns={"dataset": "cadence"})
    ).rename(columns={"cadence": "dataset"})
    shift_df = prb.calibration_score_shift(base_df).rename(columns={"cadence": "dataset"})
    per_origin_df = _order_by_dataset(per_origin_df, ["outcome", "_m", "origin_idx"])
    summary_df = _order_by_dataset(summary_df, ["outcome", "_m"])
    shift_df = _order_by_dataset(shift_df, [])
    return per_origin_df, summary_df, shift_df


def compute_interval_paired(per_origin_df: pd.DataFrame) -> pd.DataFrame:
    """Paired tests of CQR-calibrated DynaSIR against each comparator on log-scale WIS."""
    return _paired_tests(
        per_origin_df, "method", INTERVAL_REFERENCE, INTERVAL_COMPARATORS, INTERVAL_METRICS
    )


# ---------------------------------------------------------------------------
# Figure
# ---------------------------------------------------------------------------

# (model key, colour, marker, label) for the point-accuracy panels.
FIG_POINT_MODELS: list[tuple[str, str, str, str]] = [
    ("dynasir_stick_tuned", fs.OI["blue"], "o", "DynaSIR (val-tuned)"),
    ("dynasir_const_last", fs.OI["purple"], "s", "Const. rate (last)"),
    ("arima", fs.OI["orange"], "D", "ARIMA (log, d=1)"),
    ("persist_last", fs.OI["vermillion"], "^", "Pers. (last)"),
    ("persist_mean", fs.OI["grey"], "v", "Pers. (mean)"),
]
# (method key, colour, marker, label) for the interval panels.
FIG_COVERAGE_METHODS: list[tuple[str, str, str, str]] = [
    ("dynasir_mc", fs.OI["blue"], "o", "DynaSIR VAR-MC (uncal.)"),
    ("dynasir_mc_cqr", fs.OI["green"], "s", "DynaSIR VAR-MC + CQR"),
    ("arima_cqr", fs.OI["orange"], "D", "ARIMA + CQR"),
]
FIG_WIS_METHODS: list[tuple[str, str, str, str]] = [
    ("dynasir_mc_cqr", fs.OI["green"], "s", "DynaSIR VAR-MC + CQR"),
    ("arima_cqr", fs.OI["orange"], "D", "ARIMA + CQR"),
    ("persist_last_conformal", fs.OI["vermillion"], "^", "Pers. (last) + conf."),
]


def _fig_tick_label(ds: PanelDataset) -> str:
    if ds.group == "contrast":
        return "World"
    if ds.group == "pathogen":
        return f"Flu\n({ds.iso_code})"
    return ds.iso_code


def plot_panel_evaluation(
    point_summary_df: pd.DataFrame, interval_summary_df: pd.DataFrame, out_path: Path = FIG_PATH
) -> None:
    """Render the 2x2 cross-dataset figure at the printed manuscript width."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fs.apply_style()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    datasets = list(PANEL_DATASETS.values())
    xpos = np.arange(len(datasets), dtype=float)
    p_idx = point_summary_df.set_index(["dataset", "model_key"])
    i_idx = interval_summary_df.set_index(["dataset", "outcome", "method"])

    fig, axes = plt.subplots(2, 2, figsize=(fs.TEXT_WIDTH_IN, 4.85))
    boundaries = [i for i in range(1, len(datasets)) if datasets[i].group != datasets[i - 1].group]
    has = {(ds.dataset_id, o): o in ds.outcomes for ds in datasets for o in OUTCOMES}
    ticks = [_fig_tick_label(ds) for ds in datasets]

    def _finish(ax, title: str, ylabel: str) -> None:
        ax.set_xticks(xpos)
        ax.set_xticklabels(ticks, fontsize=6.5)
        for b_idx in boundaries:
            ax.axvline(b_idx - 0.5, color=fs.OI["grey"], linestyle="--", linewidth=0.6, alpha=0.7)
        ax.set_xlim(-0.55, len(datasets) - 0.45)
        ax.set_ylabel(ylabel, fontsize=7.5)
        ax.set_title(title, fontsize=8.0, fontweight="bold")
        ax.grid(True, axis="y", alpha=0.35)

    for ax, outcome, letter in ((axes[0, 0], "cases", "a"), (axes[0, 1], "deaths", "b")):
        offsets = np.linspace(-0.27, 0.27, len(FIG_POINT_MODELS))
        shown = [ds for ds in datasets if has[(ds.dataset_id, outcome)]]
        x_shown = np.array([xpos[datasets.index(ds)] for ds in shown], dtype=float)
        for off, (mkey, col, mk, _) in zip(offsets, FIG_POINT_MODELS):
            vals = [float(p_idx.loc[(ds.dataset_id, mkey), f"mean_smape_{outcome}"]) for ds in shown]
            lo = [
                float(p_idx.loc[(ds.dataset_id, mkey), f"mean_smape_{outcome}_ci_lo"])
                for ds in shown
            ]
            hi = [
                float(p_idx.loc[(ds.dataset_id, mkey), f"mean_smape_{outcome}_ci_hi"])
                for ds in shown
            ]
            ax.errorbar(
                x_shown + off,
                vals,
                yerr=[np.subtract(vals, lo), np.subtract(hi, vals)],
                fmt=mk,
                color=col,
                markersize=3.2,
                elinewidth=0.7,
                capsize=1.3,
                linestyle="none",
            )
        ax.set_ylim(0, None)
        for ds in datasets:
            if not has[(ds.dataset_id, outcome)]:
                ax.text(
                    xpos[datasets.index(ds)],
                    0.04,
                    "n/a",
                    transform=ax.get_xaxis_transform(),
                    ha="center",
                    va="bottom",
                    fontsize=6.5,
                    color=fs.OI["grey"],
                )
        _finish(ax, f"({letter}) New {outcome}", "Mean sMAPE (%)")

    ax = axes[1, 0]
    ax.axhline(95.0, color=fs.OI["grey"], linestyle=":", linewidth=0.8)
    offsets = np.linspace(-0.24, 0.24, len(FIG_COVERAGE_METHODS))
    for off, (mkey, col, mk, _) in zip(offsets, FIG_COVERAGE_METHODS):
        for outcome, face, shift in (("cases", col, -0.05), ("deaths", "white", 0.05)):
            vals = [
                float(i_idx.loc[(ds.dataset_id, outcome, mkey), "coverage_95"])
                if has[(ds.dataset_id, outcome)]
                else math.nan
                for ds in datasets
            ]
            ax.plot(
                xpos + off + shift,
                vals,
                linestyle="none",
                marker=mk,
                markersize=3.6,
                markerfacecolor=face,
                markeredgecolor=col,
                markeredgewidth=0.9,
            )
    ax.set_ylim(40, 103)
    _finish(ax, "(c) 95% interval coverage", "Empirical coverage (%)")

    ax = axes[1, 1]
    offsets = np.linspace(-0.24, 0.24, len(FIG_WIS_METHODS))
    for off, (mkey, col, mk, _) in zip(offsets, FIG_WIS_METHODS):
        for outcome, face, shift in (("cases", col, -0.05), ("deaths", "white", 0.05)):
            vals = [
                float(i_idx.loc[(ds.dataset_id, outcome, mkey), "mean_wis_log"])
                if has[(ds.dataset_id, outcome)]
                else math.nan
                for ds in datasets
            ]
            ax.plot(
                xpos + off + shift,
                vals,
                linestyle="none",
                marker=mk,
                markersize=3.6,
                markerfacecolor=face,
                markeredgecolor=col,
                markeredgewidth=0.9,
            )
    ax.set_ylim(0, None)
    _finish(ax, "(d) Log-scale WIS (lower better)", "Mean WIS")

    top_handles = [
        Line2D([0], [0], color=col, marker=mk, linestyle="none", markersize=3.8, label=lbl)
        for _, col, mk, lbl in FIG_POINT_MODELS
    ]
    fig.legend(
        handles=top_handles,
        loc="upper center",
        ncol=3,
        fontsize=6.5,
        frameon=False,
        columnspacing=1.0,
        handletextpad=0.35,
        bbox_to_anchor=(0.5, 1.01),
    )
    seen: dict[str, Line2D] = {}
    for mkey, col, mk, lbl in FIG_COVERAGE_METHODS + FIG_WIS_METHODS:
        seen.setdefault(
            mkey, Line2D([0], [0], color=col, marker=mk, linestyle="none", markersize=3.8, label=lbl)
        )
    bottom_handles = list(seen.values()) + [
        Line2D([0], [0], color=fs.OI["black"], marker="o", linestyle="none", markersize=3.8, label="Cases (filled)"),
        Line2D(
            [0],
            [0],
            color=fs.OI["black"],
            marker="o",
            linestyle="none",
            markersize=3.8,
            markerfacecolor="white",
            label="Deaths (open)",
        ),
        Line2D([0], [0], color=fs.OI["grey"], linestyle=":", linewidth=0.9, label="95% nominal"),
    ]
    fig.legend(
        handles=bottom_handles,
        loc="lower center",
        ncol=3,
        fontsize=6.5,
        frameon=False,
        columnspacing=1.0,
        handletextpad=0.35,
        bbox_to_anchor=(0.5, -0.02),
    )
    fig.tight_layout(rect=[0.0, 0.09, 1.0, 0.91], h_pad=1.0, w_pad=0.9)
    fs.save_figure(fig, out_path)


# ---------------------------------------------------------------------------
# LaTeX macros and tables
# ---------------------------------------------------------------------------

# Point models shown in the main-text table (key, macro tag, column label).
HEADLINE_POINT_MODELS: tuple[tuple[str, str, str], ...] = (
    ("dynasir_stick_tuned", "Dyn", "DynaSIR"),
    ("dynasir_const_last", "ConstLast", "Const.\\ rate"),
    ("arima", "Arima", "ARIMA"),
    ("persist_last", "PersLast", "Pers.\\ (last)"),
    ("persist_mean", "PersMean", "Pers.\\ (mean)"),
)
EXTRA_POINT_TAGS: dict[str, str] = {
    "dynasir_stick_default": "DynDef",
    "dynasir_const_mean": "ConstMean",
}
# Interval methods whose log-scale WIS is shown in the main-text table.
HEADLINE_WIS_METHODS: tuple[str, ...] = ("dynasir_mc_cqr", "arima_cqr", "persist_last_conformal")
OUTCOME_TAGS: dict[str, str] = {"cases": "Cases", "deaths": "Deaths"}
OUTCOME_TEX_LABELS: dict[str, str] = {"cases": "New cases", "deaths": "New deaths"}
GROUP_TEX_LABELS: dict[str, str] = {
    "country": "Country",
    "contrast": "Contrast",
    "pathogen": "Second pathogen",
    "excluded": "Excluded",
}
NOMINAL_PCT = (1.0 - prb.PRIMARY_ALPHA) * 100.0

_MONTHS = (
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
)


def _fmt_date(iso: str) -> str:
    ts = pd.Timestamp(iso)
    return f"{ts.day} {_MONTHS[ts.month - 1]} {ts.year}"


def _fmt_count(val: float) -> str:
    return f"{int(round(float(val))):,}"


def _fmt_p(p: float) -> str:
    return prb._fmt_p(p)


def _signed(value: float, dec: int) -> str:
    return f"${float(value):.{dec}f}$"


def _ci(lo: float, hi: float, dec: int) -> str:
    return f"$[{float(lo):.{dec}f}, {float(hi):.{dec}f}]$"


def _bold(text: str, flag: bool) -> str:
    return f"\\textbf{{{text}}}" if flag else text


def worst_origin_share(
    point_df: pd.DataFrame, dataset_id: str, model_key: str, outcome: str = "cases"
) -> tuple[str, float]:
    """Origin with the largest MAE of a model for one outcome and its share of the summed MAE (%)."""
    sub = point_df[(point_df["dataset"] == dataset_id) & (point_df["model_key"] == model_key)]
    col = f"mae_{outcome}"
    total = float(sub[col].sum())
    if not (math.isfinite(total) and total > 0.0):
        word = "case" if outcome == "cases" else "death"
        raise RuntimeError(f"{dataset_id}/{model_key}: summed {word} MAE is {total}")
    idx = sub[col].idxmax()
    return str(sub.loc[idx, "t_stop"]), float(sub.loc[idx, col] / total * 100.0)


def render_panel_latex(
    inventory_df: pd.DataFrame,
    point_df: pd.DataFrame,
    point_summary_df: pd.DataFrame,
    point_paired_df: pd.DataFrame,
    interval_summary_df: pd.DataFrame,
    interval_paired_df: pd.DataFrame,
    shift_df: pd.DataFrame,
    fit_diag_df: pd.DataFrame,
) -> str:
    """Render deterministic LaTeX macros and table rows from the derived frames."""
    inv_idx = inventory_df.set_index("dataset")
    p_idx = point_summary_df.set_index(["dataset", "model_key"])
    i_idx = interval_summary_df.set_index(["dataset", "outcome", "method"])
    pp_idx = point_paired_df.set_index(["family", "dataset", "metric", "comp"])
    ip_idx = interval_paired_df.set_index(["family", "dataset", "metric", "comp"])
    s_idx = shift_df.set_index(["dataset", "outcome", "model", "split"])
    countries = datasets_in_group("country")
    country_ids = [ds.dataset_id for ds in countries]
    point_tags = {k: t for k, t, _ in HEADLINE_POINT_MODELS} | EXTRA_POINT_TAGS

    lines: list[str] = [
        "% Auto-generated by src/scripts/panel_benchmark.py; do not edit manually.",
    ]

    def macro(name: str, body: str) -> None:
        if not name.isalpha():
            raise ValueError(f"Macro name must contain letters only: {name}")
        lines.append(f"\\newcommand{{\\{name}}}{{{body}}}")

    # Protocol and inventory
    first = inv_idx.loc[country_ids[0]]
    macro("PanelCountryCount", str(len(countries)))
    macro("PanelCandidateCount", str(len(COUNTRY_CANDIDATES)))
    macro("PanelDatasetCount", str(len(PANEL_DATASETS)))
    macro("PanelWeeks", str(int(first["n_periods"])))
    macro("PanelHorizon", str(int(first["horizon"])))
    macro("PanelValOrigins", str(int(first["n_val_origins"])))
    macro("PanelTestOrigins", str(int(first["n_test_origins"])))
    macro("PanelWindowStart", _fmt_date(str(first["start_date"])))
    macro("PanelWindowEnd", _fmt_date(str(first["end_date"])))
    macro("PanelTrainEnd", _fmt_date(str(first["train_end"])))
    macro("PanelValEnd", _fmt_date(str(first["val_end"])))
    macro("PanelFirstTestOrigin", _fmt_date(str(first["first_test_origin"])))
    macro("PanelLastTestOrigin", _fmt_date(str(first["last_test_origin"])))
    macro("PanelMCReplicates", str(int(M_REPLICATES)))
    first_spec = countries[0].spec
    macro("PanelRecoveryLag", str(int(first_spec.recovery_lag)))
    macro("PanelRecentMeanSteps", str(int(first_spec.recent_mean_steps)))
    macro("PanelDmLag", str(int(first_spec.overlap_lag_q)))
    macro("PanelZeroShareLimit", f"{MAX_ZERO_WEEK_SHARE * 100.0:.0f}")
    excluded = inventory_df[inventory_df["group"] == "excluded"]
    macro("PanelExcludedCount", str(len(excluded)))
    macro("PanelExcludedLabels", ", ".join(str(v) for v in excluded["label"]))
    macro("PanelExcludedZeroCaseShare", f"{float(excluded['zero_case_share_pct'].max()):.1f}")
    macro("PanelExcludedZeroDeathShare", f"{float(excluded['zero_death_share_pct'].max()):.1f}")
    populations = inv_idx.loc[country_ids, "population"].to_numpy(dtype=float) / 1e6
    macro("PanelCountryPopMin", f"{float(populations.min()):,.0f}")
    macro("PanelCountryPopMax", f"{float(populations.max()):,.0f}")

    for ds in PANEL_DATASETS.values():
        row = inv_idx.loc[ds.dataset_id]
        ds_tags = {o: t for o, t in OUTCOME_TAGS.items() if o in ds.outcomes}
        macro(f"Panel{ds.tag}TunedWindow", str(int(row["stick_window"])))
        macro(f"Panel{ds.tag}TunedLag", str(int(row["stick_max_lag"])))
        if "deaths" in ds.outcomes:
            macro(
                f"Panel{ds.tag}ZeroDeathWeeks",
                str(int(round(float(row["zero_death_share_pct"]) / 100.0 * int(row["n_post_train"])))),
            )
        for mkey, mtag in point_tags.items():
            prow = p_idx.loc[(ds.dataset_id, mkey)]
            for outcome, otag in ds_tags.items():
                macro(f"Panel{ds.tag}{mtag}Smape{otag}", f"{float(prow[f'mean_smape_{outcome}']):.1f}")
                macro(
                    f"Panel{ds.tag}{mtag}MedSmape{otag}",
                    f"{float(prow[f'median_smape_{outcome}']):.1f}",
                )
                macro(f"Panel{ds.tag}{mtag}RelMae{otag}", f"{float(prow[f'rel_mae_{outcome}']):.2f}")
        # Origin that carries the largest share of the tuned model's summed MAE, per outcome
        for outcome, otag in ds_tags.items():
            t_worst, share = worst_origin_share(point_df, ds.dataset_id, POINT_REFERENCE, outcome)
            macro(f"Panel{ds.tag}Worst{otag}Origin", _fmt_date(t_worst))
            macro(f"Panel{ds.tag}Worst{otag}Share", f"{share:.1f}")
        for outcome, otag in ds_tags.items():
            for mkey, mtag in prb.METHOD_TAGS.items():
                irow = i_idx.loc[(ds.dataset_id, outcome, mkey)]
                macro(f"Panel{ds.tag}{otag}{mtag}Cov", f"{float(irow['coverage_95']):.1f}")
                macro(f"Panel{ds.tag}{otag}{mtag}WisLog", f"{float(irow['mean_wis_log']):.3f}")
            for split, stag in (("validation", "Val"), ("test", "Test")):
                srow = s_idx.loc[(ds.dataset_id, outcome, "dynasir", split)]
                macro(
                    f"Panel{ds.tag}{otag}Score{stag}",
                    f"{float(srow[f'abs_log_residual_{prb._qname(0.95)}']):.2f}",
                )
                macro(
                    f"Panel{ds.tag}{otag}CqrScore{stag}",
                    _signed(float(srow[f"cqr95_score_{prb._qname(0.95)}"]), 2),
                )

    # Six-country aggregates of the headline point models
    headline_keys = [k for k, _, _ in HEADLINE_POINT_MODELS]
    for outcome, otag in OUTCOME_TAGS.items():
        col = f"mean_smape_{outcome}"
        for mkey, mtag, _ in HEADLINE_POINT_MODELS:
            mean_val = float(np.mean([float(p_idx.loc[(d, mkey), col]) for d in country_ids]))
            macro(f"PanelCountryMean{mtag}Smape{otag}", f"{mean_val:.1f}")
        dyn = {d: float(p_idx.loc[(d, POINT_REFERENCE), col]) for d in country_ids}
        for mkey, mtag, _ in HEADLINE_POINT_MODELS[1:]:
            n_lower = sum(dyn[d] < float(p_idx.loc[(d, mkey), col]) for d in country_ids)
            macro(f"PanelDynLowerThan{mtag}{otag}", str(int(n_lower)))
        n_lowest = sum(
            dyn[d] <= min(float(p_idx.loc[(d, k), col]) for k in headline_keys) for d in country_ids
        )
        macro(f"PanelDynLowest{otag}", str(int(n_lowest)))
        n_rel = sum(
            float(p_idx.loc[(d, POINT_REFERENCE), f"rel_mae_{outcome}"]) < 1.0 for d in country_ids
        )
        macro(f"PanelDynRelMaeBelowOne{otag}", str(int(n_rel)))

    # Paired point tests
    comp_tags = {k: t for k, t, _ in HEADLINE_POINT_MODELS} | EXTRA_POINT_TAGS
    for metric, otag in (("smape_cases", "Cases"), ("smape_deaths", "Deaths")):
        for comp in POINT_COMPARATORS:
            row = pp_idx.loc[("pooled", POOLED_ID, metric, comp)]
            base = f"PanelPool{comp_tags[comp]}{otag}"
            macro(f"{base}Diff", _signed(float(row["mean_diff"]), 1))
            macro(f"{base}Ci", _ci(float(row["ci95_lo"]), float(row["ci95_hi"]), 1))
            macro(f"{base}Win", f"{float(row['win_rate_pct']):.1f}")
            macro(f"{base}P", _fmt_p(float(row["dm_p"])))
            macro(f"{base}PHolm", _fmt_p(float(row["dm_p_holm"])))
            macro(f"{base}PHolmProse", prb._fmt_p_prose(float(row["dm_p_holm"]), "Holm"))

    def family_macros(df: pd.DataFrame, prefix: str) -> None:
        for family, ftag in (("pooled", "Pooled"), ("per_dataset", "Dataset"), ("pathogen", "Pathogen")):
            fam = df[df["family"] == family]
            if fam.empty:
                continue
            sig = fam[fam["dm_p_holm"] < 0.05]
            macro(f"{prefix}{ftag}FamilySize", str(len(fam)))
            macro(f"{prefix}{ftag}Significant", str(len(sig)))
            macro(f"{prefix}{ftag}SignificantFavourRef", str(int((sig["mean_diff"] > 0.0).sum())))
            macro(f"{prefix}{ftag}Unadjusted", str(int((fam["dm_p"] < 0.05).sum())))

    family_macros(point_paired_df, "PanelPoint")
    family_macros(interval_paired_df, "PanelInterval")

    # Paired interval tests (pooled)
    for metric, otag in (("wis_log_cases", "Cases"), ("wis_log_deaths", "Deaths")):
        for comp in INTERVAL_COMPARATORS:
            row = ip_idx.loc[("pooled", POOLED_ID, metric, comp)]
            base = f"PanelIntPool{prb.METHOD_TAGS[comp]}{otag}"
            macro(f"{base}Diff", _signed(float(row["mean_diff"]), 3))
            macro(f"{base}Ci", _ci(float(row["ci95_lo"]), float(row["ci95_hi"]), 3))
            macro(f"{base}P", _fmt_p(float(row["dm_p"])))
            macro(f"{base}PHolm", _fmt_p(float(row["dm_p_holm"])))
            macro(f"{base}PHolmProse", prb._fmt_p_prose(float(row["dm_p_holm"]), "Holm"))

    # Coverage of the country panels (two outcomes per country)
    c_sum = interval_summary_df[interval_summary_df["dataset"].isin(country_ids)]
    macro("PanelCountryPanelCount", str(len(country_ids) * len(OUTCOMES)))
    for mkey, mtag in (("dynasir_mc", "McRaw"), ("dynasir_mc_cqr", "McCqr"), ("arima_cqr", "ArimaCqr")):
        sub = c_sum[c_sum["method"] == mkey]
        cov = sub["coverage_95"].to_numpy(dtype=float)
        macro(f"PanelCountry{mtag}CovMin", f"{float(cov.min()):.1f}")
        macro(f"PanelCountry{mtag}CovMax", f"{float(cov.max()):.1f}")
        macro(f"PanelCountry{mtag}BelowNominal", str(int((cov < NOMINAL_PCT).sum())))
        macro(f"PanelCountry{mtag}AtLeastNominal", str(int((cov >= NOMINAL_PCT).sum())))
        inside = (sub["coverage_95_ci_lo"] <= NOMINAL_PCT) & (sub["coverage_95_ci_hi"] >= NOMINAL_PCT)
        macro(f"PanelCountry{mtag}CiCoverNominal", str(int(inside.sum())))
    for outcome, otag in OUTCOME_TAGS.items():
        n_better = sum(
            float(i_idx.loc[(d, outcome, "dynasir_mc_cqr"), "mean_wis_log"])
            < float(i_idx.loc[(d, outcome, "arima_cqr"), "mean_wis_log"])
            for d in country_ids
        )
        macro(f"PanelMcCqrLowerWisThanArimaCqr{otag}", str(int(n_better)))

    # Panels whose calibration scores shrink between validation and test origins
    for column, ctag in (
        (f"abs_log_residual_{prb._qname(0.95)}", "AbsScore"),
        (f"cqr95_score_{prb._qname(0.95)}", "CqrScore"),
    ):
        n_falls = sum(
            float(s_idx.loc[(d, outcome, "dynasir", "test"), column])
            < float(s_idx.loc[(d, outcome, "dynasir", "validation"), column])
            for d in country_ids
            for outcome in OUTCOMES
        )
        macro(f"PanelCountry{ctag}Falls", str(int(n_falls)))

    # Second pathogen: protocol, totals, and its own family of paired tests
    for ds in datasets_in_group("pathogen"):
        row = inv_idx.loc[ds.dataset_id]
        tag = ds.tag
        macro(f"Panel{tag}Weeks", str(int(row["n_periods"])))
        macro(f"Panel{tag}ValOrigins", str(int(row["n_val_origins"])))
        macro(f"Panel{tag}TestOrigins", str(int(row["n_test_origins"])))
        macro(f"Panel{tag}WindowStart", _fmt_date(str(row["start_date"])))
        macro(f"Panel{tag}WindowEnd", _fmt_date(str(row["end_date"])))
        macro(f"Panel{tag}TrainEnd", _fmt_date(str(row["train_end"])))
        macro(f"Panel{tag}ValEnd", _fmt_date(str(row["val_end"])))
        macro(f"Panel{tag}FirstTestOrigin", _fmt_date(str(row["first_test_origin"])))
        macro(f"Panel{tag}LastTestOrigin", _fmt_date(str(row["last_test_origin"])))
        macro(f"Panel{tag}TotalCases", _fmt_count(row["total_cases"]))
        macro(f"Panel{tag}TestCases", _fmt_count(row["test_cases"]))
        macro(f"Panel{tag}ZeroCaseShare", f"{float(row['zero_case_share_pct']):.1f}")
        macro(f"Panel{tag}CumShareOfPop", f"{float(row['total_cases']) / float(row['population']) * 100.0:.2f}")
        family = paired_family(ds)
        for comp in POINT_COMPARATORS:
            prow = pp_idx.loc[(family, ds.dataset_id, "smape_cases", comp)]
            base = f"Panel{tag}{comp_tags[comp]}Cases"
            macro(f"{base}Diff", _signed(float(prow["mean_diff"]), 1))
            macro(f"{base}Ci", _ci(float(prow["ci95_lo"]), float(prow["ci95_hi"]), 1))
            macro(f"{base}Win", f"{float(prow['win_rate_pct']):.1f}")
            macro(f"{base}P", _fmt_p(float(prow["dm_p"])))
            macro(f"{base}PHolm", _fmt_p(float(prow["dm_p_holm"])))
            macro(f"{base}PHolmProse", prb._fmt_p_prose(float(prow["dm_p_holm"]), "Holm"))
        for comp in INTERVAL_COMPARATORS:
            irow = ip_idx.loc[(family, ds.dataset_id, "wis_log_cases", comp)]
            base = f"Panel{tag}Int{prb.METHOD_TAGS[comp]}Cases"
            macro(f"{base}Diff", _signed(float(irow["mean_diff"]), 3))
            macro(f"{base}Ci", _ci(float(irow["ci95_lo"]), float(irow["ci95_hi"]), 3))
            macro(f"{base}P", _fmt_p(float(irow["dm_p"])))
            macro(f"{base}PHolm", _fmt_p(float(irow["dm_p_holm"])))
            macro(f"{base}PHolmProse", prb._fmt_p_prose(float(irow["dm_p_holm"]), "Holm"))
        rank = int(p_idx.loc[(ds.dataset_id, POINT_REFERENCE), "rank_smape_cases"])
        macro(f"Panel{tag}DynRankCases", str(rank))
        macro(f"Panel{tag}ModelCount", str(len(rob.model_keys_for(ds.spec))))
        t_worst, share = worst_origin_share(point_df, ds.dataset_id, POINT_REFERENCE)
        macro(f"Panel{tag}WorstOrigin", _fmt_date(t_worst))
        macro(f"Panel{tag}WorstShare", f"{share:.1f}")

    # Largest single-origin error of the tuned model on the global contrast
    for ds in datasets_in_group("contrast"):
        t_worst, share = worst_origin_share(point_df, ds.dataset_id, POINT_REFERENCE)
        macro(f"Panel{ds.tag}WorstOrigin", _fmt_date(t_worst))
        macro(f"Panel{ds.tag}WorstShare", f"{share:.1f}")

    def block(name: str, rows: list[str]) -> None:
        lines.append(f"\\newcommand{{\\{name}}}{{%")
        lines.extend(rows)
        lines.append("}")

    ordered = (
        countries + datasets_in_group("contrast") + datasets_in_group("pathogen")
    )

    # Main-text point table
    rows: list[str] = []
    n_cols = 2 + 2 * len(HEADLINE_POINT_MODELS)

    def point_cells(values: dict[str, dict[str, float]]) -> list[str]:
        cells: list[str] = []
        for outcome in OUTCOMES:
            if outcome not in values:
                cells += ["--"] * len(HEADLINE_POINT_MODELS)
                continue
            best = min(values[outcome].values())
            for mkey, _, _ in HEADLINE_POINT_MODELS:
                val = values[outcome][mkey]
                cells.append(_bold(f"{val:.1f}", val == best))
        return cells

    prev_group = ""
    for ds in ordered:
        if prev_group == "country" and ds.group != "country":
            rows.append("\\midrule")
            means = {
                outcome: {
                    mkey: float(
                        np.mean([float(p_idx.loc[(d, mkey), f"mean_smape_{outcome}"]) for d in country_ids])
                    )
                    for mkey, _, _ in HEADLINE_POINT_MODELS
                }
                for outcome in OUTCOMES
            }
            rows.append(
                " & ".join(["\\textit{Six-country mean}", "", *point_cells(means)]) + " \\\\"
            )
            rows.append("\\midrule")
        elif prev_group and ds.group != prev_group:
            rows.append("\\midrule")
        values = {
            outcome: {
                mkey: float(p_idx.loc[(ds.dataset_id, mkey), f"mean_smape_{outcome}"])
                for mkey, _, _ in HEADLINE_POINT_MODELS
            }
            for outcome in ds.outcomes
        }
        tuned = f"$({int(inv_idx.loc[ds.dataset_id, 'stick_window'])}, {int(inv_idx.loc[ds.dataset_id, 'stick_max_lag'])})$"
        rows.append(" & ".join([ds.label, tuned, *point_cells(values)]) + " \\\\")
        prev_group = ds.group
    block("PanelPointTableRows", rows)
    macro("PanelPointTableColumns", str(n_cols))

    # Main-text interval table
    rows = []
    prev_group = ""
    for ds in ordered:
        if prev_group and ds.group != prev_group:
            rows.append("\\midrule")
        cells = [ds.label]
        for outcome in OUTCOMES:
            if outcome not in ds.outcomes:
                cells += ["--"] * (2 + len(HEADLINE_WIS_METHODS))
                continue
            wis = {
                m: float(i_idx.loc[(ds.dataset_id, outcome, m), "mean_wis_log"])
                for m in HEADLINE_WIS_METHODS
            }
            best = min(wis.values())
            cells += [
                f"{float(i_idx.loc[(ds.dataset_id, outcome, 'dynasir_mc'), 'coverage_95']):.1f}",
                f"{float(i_idx.loc[(ds.dataset_id, outcome, 'dynasir_mc_cqr'), 'coverage_95']):.1f}",
            ]
            cells += [_bold(f"{wis[m]:.3f}", wis[m] == best) for m in HEADLINE_WIS_METHODS]
        rows.append(" & ".join(cells) + " \\\\")
        prev_group = ds.group
    block("PanelIntervalTableRows", rows)

    # Supplementary inventory
    rows = []
    for _, row in inventory_df.iterrows():
        tuned = (
            f"$({int(row['stick_window'])}, {int(row['stick_max_lag'])})$"
            if bool(row["evaluated"])
            else "--"
        )
        rows.append(
            " & ".join(
                [
                    str(row["label"]),
                    GROUP_TEX_LABELS[str(row["group"])],
                    f"{float(row['population']) / 1e6:,.1f}",
                    str(int(row["n_periods"])),
                    f"{int(row['n_val_origins'])} / {int(row['n_test_origins'])}",
                    _fmt_count(row["test_cases"]),
                    "--" if math.isnan(float(row["test_deaths"])) else _fmt_count(row["test_deaths"]),
                    f"{float(row['zero_case_share_pct']):.1f}",
                    "--"
                    if math.isnan(float(row["zero_death_share_pct"]))
                    else f"{float(row['zero_death_share_pct']):.1f}",
                    tuned,
                ]
            )
            + " \\\\"
        )
    block("PanelDatasetTableRows", rows)

    # Supplementary full point table
    rows = []
    for d_idx, ds in enumerate(ordered):
        if d_idx > 0:
            rows.append("\\midrule")
        k_origins = int(p_idx.loc[(ds.dataset_id, POINT_REFERENCE), "n_origins"])
        rows.append(f"\\multicolumn{{9}}{{l}}{{\\textit{{{ds.label}, $K = {k_origins}$}}}} \\\\")
        for mkey in rob.model_keys_for(ds.spec):
            prow = p_idx.loc[(ds.dataset_id, mkey)]
            cells = [rob.MODEL_TEX_LABELS[mkey]]
            for outcome in OUTCOMES:
                if outcome not in ds.outcomes:
                    cells += ["--"] * 4
                    continue
                rel = float(prow[f"rel_mae_{outcome}"])
                cells += [
                    f"{float(prow[f'mean_smape_{outcome}']):.1f}",
                    _ci(
                        float(prow[f"mean_smape_{outcome}_ci_lo"]),
                        float(prow[f"mean_smape_{outcome}_ci_hi"]),
                        1,
                    ),
                    f"{float(prow[f'median_smape_{outcome}']):.1f}",
                    f"{rel:.2f}" if rel < 1000.0 else f"{rel:,.0f}",
                ]
            rows.append(" & ".join(cells) + " \\\\")
    block("PanelPointFullTableRows", rows)

    def paired_rows(
        df_idx: pd.DataFrame,
        metrics: tuple[tuple[str, str], ...],
        comparators: tuple[str, ...],
        labels: dict[str, str],
        dec: int,
    ) -> list[str]:
        out_rows: list[str] = []
        blocks = [("pooled", POOLED_ID, f"Six countries pooled, $K = {int(first['n_test_origins'])}$")]
        blocks += [(paired_family(ds), ds.dataset_id, ds.label) for ds in ordered]
        for b_idx, (family, ds_id, title) in enumerate(blocks):
            if b_idx > 0:
                out_rows.append("\\midrule")
            out_rows.append(f"\\multicolumn{{8}}{{l}}{{\\textit{{{title}}}}} \\\\")
            ds_outcomes = PANEL_DATASETS[ds_id].outcomes if ds_id in PANEL_DATASETS else OUTCOMES
            for metric, olabel in metrics:
                if _metric_outcome(metric) not in ds_outcomes:
                    continue
                for comp in comparators:
                    row = df_idx.loc[(family, ds_id, metric, comp)]
                    kern = "" if str(row["dm_kernel"]) == "rectangular" else r"{}$^{\dagger}$"
                    out_rows.append(
                        " & ".join(
                            [
                                labels[comp],
                                olabel,
                                _signed(float(row["mean_diff"]), dec),
                                _ci(float(row["ci95_lo"]), float(row["ci95_hi"]), dec),
                                f"{float(row['win_rate_pct']):.1f}",
                                f"{_signed(float(row['dm_stat']), 2)}{kern}",
                                _fmt_p(float(row["dm_p"])),
                                _fmt_p(float(row["dm_p_holm"])),
                            ]
                        )
                        + " \\\\"
                    )
        return out_rows

    block(
        "PanelPointPairedTableRows",
        paired_rows(
            pp_idx,
            (("smape_cases", "Cases"), ("smape_deaths", "Deaths")),
            POINT_COMPARATORS,
            rob.MODEL_TEX_LABELS,
            1,
        ),
    )
    block(
        "PanelIntervalPairedTableRows",
        paired_rows(
            ip_idx,
            (("wis_log_cases", "Cases"), ("wis_log_deaths", "Deaths")),
            INTERVAL_COMPARATORS,
            prb.METHOD_TEX_LABELS,
            3,
        ),
    )

    # Supplementary full interval table
    rows = []
    first_block = True
    for ds in ordered:
        for outcome in ds.outcomes:
            if not first_block:
                rows.append("\\midrule")
            first_block = False
            rows.append(
                f"\\multicolumn{{8}}{{l}}{{\\textit{{{ds.label}, {OUTCOME_TEX_LABELS[outcome].lower()}}}}} \\\\"
            )
            for mkey in prb.METHOD_KEYS:
                irow = i_idx.loc[(ds.dataset_id, outcome, mkey)]
                rows.append(
                    " & ".join(
                        [
                            prb.METHOD_TEX_LABELS[mkey],
                            f"{float(irow['coverage_95']):.1f}",
                            _ci(float(irow["coverage_95_ci_lo"]), float(irow["coverage_95_ci_hi"]), 1),
                            f"{float(irow['coverage_80']):.1f}",
                            f"{float(irow['coverage_50']):.1f}",
                            f"{float(irow['median_rel_width_95']):.2f}",
                            f"{float(irow['mean_log_width_95']):.2f}",
                            f"{float(irow['mean_wis_log']):.3f}",
                        ]
                    )
                    + " \\\\"
                )
    block("PanelIntervalFullTableRows", rows)

    # Supplementary calibration-score shift (DynaSIR)
    rows = []
    q_col = f"abs_log_residual_{prb._qname(0.95)}"
    for ds in ordered:
        for outcome in ds.outcomes:
            val = s_idx.loc[(ds.dataset_id, outcome, "dynasir", "validation")]
            tst = s_idx.loc[(ds.dataset_id, outcome, "dynasir", "test")]
            rows.append(
                " & ".join(
                    [
                        ds.label,
                        OUTCOME_TEX_LABELS[outcome],
                        f"{float(val[q_col]):.2f}",
                        f"{float(tst[q_col]):.2f}",
                        _signed(float(val["cqr95_score_q950"]), 2),
                        _signed(float(tst["cqr95_score_q950"]), 2),
                        f"{float(val['raw_log_width_95_mean']):.2f}",
                        f"{float(tst['raw_log_width_95_mean']):.2f}",
                    ]
                )
                + " \\\\"
            )
    block("PanelShiftTableRows", rows)

    # Fit status (validation and held-out origins): the COVID-19 datasets
    # (``PanelFit*``) and each second-pathogen dataset (``Panel<tag>Fit*``).
    covid_ids = [ds.dataset_id for ds in PANEL_DATASETS.values() if ds.group != "pathogen"]
    fit_groups = [("PanelFit", covid_ids)] + [
        (f"Panel{ds.tag}Fit", [ds.dataset_id]) for ds in datasets_in_group("pathogen")
    ]
    macro("PanelFitArimaCandidateOrders", str(ARIMA_CANDIDATE_ORDERS))
    for prefix, ids in fit_groups:
        fd = fit_diag_df[fit_diag_df["dataset"].isin(ids)]
        macro(f"{prefix}Origins", _fmt_count(float(fd["n_origins"].sum())))
        macro(f"{prefix}VarOther", str(int(fd["var_other"].sum())))
        macro(f"{prefix}CovFallback", str(int(fd["cov_psd_fallback"].sum())))
        macro(f"{prefix}ArimaFits", _fmt_count(float(fd["arima_fits"].sum())))
        macro(f"{prefix}ArimaSelectedNonconverged", str(int(fd["arima_selected_nonconverged"].sum())))
        macro(f"{prefix}ArimaRandomWalk", str(int(fd["arima_random_walk"].sum())))
        total_cand = float(fd["arima_fits"].sum()) * ARIMA_CANDIDATE_ORDERS
        macro(
            f"{prefix}ArimaNonconvergedCandidatePct",
            f"{100.0 * float(fd['arima_nonconverged_candidates'].sum()) / total_cand:.1f}",
        )

    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Output pipeline and command line
# ---------------------------------------------------------------------------


FIT_STATUS_COLUMNS: tuple[str, ...] = (
    "var_path",
    "cov_psd_fallback",
    "arima_order",
    "arima_converged",
    "arima_nonconverged_candidates",
)
ARIMA_CANDIDATE_ORDERS = (ARIMA_LOGDIFF_MAX_ORDER + 1) ** 2


def _as_bool(series: pd.Series) -> pd.Series:
    """Booleans read back from a CSV (``True``/``False`` text or bool)."""
    return series.map(lambda v: str(v).strip().lower() == "true").astype(bool)


def summarize_fit_diagnostics(base_df: pd.DataFrame) -> pd.DataFrame:
    """Fit status of the tuned model and of ARIMA per dataset and split.

    Input: the base forecasts with the fit-status columns. Output: one row per
    dataset and split with the number of origins, how many Stage 2 fits used
    the full VAR, how many Monte Carlo samples used the covariance fallback,
    the number of ARIMA fits (one per origin and outcome), how many selected
    ARIMA fits did not converge, how many selected the random walk
    ARIMA(0,1,0), and the share of non-converged ARIMA candidate orders.
    """
    missing = [c for c in FIT_STATUS_COLUMNS if c not in base_df.columns]
    if missing:
        raise RuntimeError(f"Base forecasts lack the fit-status columns {missing}")
    first_step = base_df[base_df["horizon_step"] == 1]
    rows: list[dict[str, object]] = []
    for ds_id in PANEL_DATASETS:
        for split in SPLITS:
            sub = first_step[(first_step["cadence"] == ds_id) & (first_step["split"] == split)]
            per_origin = sub.drop_duplicates("origin_idx")
            n_origins = int(len(per_origin))
            n_arima = int(len(sub))
            if n_origins == 0 or n_arima != n_origins * len(PANEL_DATASETS[ds_id].outcomes):
                raise RuntimeError(f"{ds_id}/{split}: incomplete fit-status rows")
            n_bad_candidates = int(sub["arima_nonconverged_candidates"].astype(int).sum())
            rows.append(
                {
                    "dataset": ds_id,
                    "split": split,
                    "n_origins": n_origins,
                    "var_full": int((per_origin["var_path"] == "full_var").sum()),
                    "var_other": int((per_origin["var_path"] != "full_var").sum()),
                    "cov_psd_fallback": int(_as_bool(per_origin["cov_psd_fallback"]).sum()),
                    "arima_fits": n_arima,
                    "arima_selected_nonconverged": int((~_as_bool(sub["arima_converged"])).sum()),
                    "arima_random_walk": int((sub["arima_order"] == "0-1-0").sum()),
                    "arima_nonconverged_candidates": n_bad_candidates,
                    "arima_nonconverged_candidate_pct": 100.0
                    * n_bad_candidates
                    / (n_arima * ARIMA_CANDIDATE_ORDERS),
                }
            )
    return pd.DataFrame(rows)


def derive_frames(
    val_grid_df: pd.DataFrame, point_df: pd.DataFrame, base_df: pd.DataFrame
) -> dict[str, pd.DataFrame]:
    """Every derived table from the three committed model-fit tables."""
    interval_origin_df, interval_summary_df, shift_df = derive_interval_frames(base_df)
    return {
        "fit_diagnostics": summarize_fit_diagnostics(base_df),
        "inventory": build_dataset_inventory(val_grid_df),
        "point_summary": summarize_point(point_df),
        "point_paired": compute_point_paired(point_df),
        "interval_origin": interval_origin_df,
        "interval_summary": interval_summary_df,
        "interval_paired": compute_interval_paired(interval_origin_df),
        "shift": shift_df,
    }


def render_from_frames(point_df: pd.DataFrame, frames: dict[str, pd.DataFrame]) -> str:
    return render_panel_latex(
        frames["inventory"],
        point_df,
        frames["point_summary"],
        frames["point_paired"],
        frames["interval_summary"],
        frames["interval_paired"],
        frames["shift"],
        frames["fit_diagnostics"],
    )


DERIVED_CSV_PATHS: dict[str, Path] = {
    "inventory": DATASET_CSV_PATH,
    "point_summary": POINT_SUMMARY_CSV_PATH,
    "point_paired": POINT_PAIRED_CSV_PATH,
    "interval_origin": INTERVAL_ORIGIN_CSV_PATH,
    "interval_summary": INTERVAL_SUMMARY_CSV_PATH,
    "interval_paired": INTERVAL_PAIRED_CSV_PATH,
    "shift": SHIFT_CSV_PATH,
    "fit_diagnostics": FIT_DIAG_CSV_PATH,
}


def _write_derived_outputs(
    val_grid_df: pd.DataFrame, point_df: pd.DataFrame, base_df: pd.DataFrame
) -> None:
    """Derive every table, macro, and figure and write them.

    Every artifact is first rendered to a temporary sibling file; the renames
    happen only after all of them were produced.
    """
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    LATEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    frames = derive_frames(val_grid_df, point_df, base_df)
    latex_tex = render_from_frames(point_df, frames)

    staged: list[tuple[Path, Path]] = []

    def stage(path: Path, writer) -> None:
        tmp = path.with_name(path.stem + ".tmp" + path.suffix)
        writer(tmp)
        staged.append((tmp, path))

    tmp_fig = FIG_PATH.with_name(FIG_PATH.stem + ".tmp" + FIG_PATH.suffix)
    plot_panel_evaluation(frames["point_summary"], frames["interval_summary"], tmp_fig)
    staged.append((tmp_fig, FIG_PATH))
    staged.append((tmp_fig.with_suffix(".pdf"), FIG_PATH.with_suffix(".pdf")))
    for key, path in DERIVED_CSV_PATHS.items():
        stage(path, lambda t, k=key: frames[k].to_csv(t, index=False))
    stage(LATEX_PATH, lambda t: t.write_text(latex_tex, encoding="utf-8"))
    for tmp, path in staged:
        os.replace(tmp, path)
    for key, path in DERIVED_CSV_PATHS.items():
        print(f"[OK] Saved {path} ({len(frames[key])} rows)", flush=True)
    print(f"[OK] Saved {LATEX_PATH}", flush=True)
    print(f"[OK] Saved {FIG_PATH}", flush=True)


def read_committed_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """The three committed model-fit tables with exact float round-tripping."""
    return (
        rob._read_committed_csv(VAL_CSV_PATH),
        rob._read_committed_csv(POINT_ORIGIN_CSV_PATH),
        rob._read_committed_csv(BASE_CSV_PATH),
    )


def _run_render_stage() -> None:
    """Rebuild every derived artifact from the committed model-fit CSVs (no forecasting)."""
    _write_derived_outputs(*read_committed_inputs())


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Cross-dataset validation panel (#13): six countries, the global contrast, "
            "and a second pathogen under one rolling-origin protocol."
        )
    )
    parser.add_argument(
        "--stage",
        choices=("all", "render"),
        default="all",
        help=(
            "'all' reruns validation and every forecast; 'render' only rebuilds the derived "
            "tables, macros, and figure from the committed model-fit CSVs (no forecasting)."
        ),
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=min(4, os.cpu_count() or 1),
        help="Worker processes for the origins (results do not depend on it).",
    )
    args = parser.parse_args()
    rob.silence_third_party_noise()
    if args.stage == "render":
        _run_render_stage()
        return
    val_grid_df, best = run_validation(args.workers)
    point_df, base_df = run_forecasts(best, args.workers)
    # Round-trip through CSV text so that a full run and a later render agree byte for byte.
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rob._atomic_write(VAL_CSV_PATH, lambda t: val_grid_df.to_csv(t, index=False))
    rob._atomic_write(POINT_ORIGIN_CSV_PATH, lambda t: point_df.to_csv(t, index=False))
    rob._atomic_write(BASE_CSV_PATH, lambda t: base_df.to_csv(t, index=False))
    _run_render_stage()


if __name__ == "__main__":
    main()

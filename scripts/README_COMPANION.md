# Companion Analysis Scripts for the Dynamic-Parameter SIRD Paper

This directory contains reproducible benchmark and analysis scripts that support the empirical claims made in the paper:

> **"Dynamic-Parameter SIRD Forecasting: Reproducible Time-Varying Rate Estimation for COVID-19"**

## Scripts

### 1. `benchmark_static_vs_dynamic.py`

**Purpose**: Compare forecasting accuracy between multiple baselines and the dynamic SIRD model with time-varying parameters (dynasir).

**What it does**:
- Loads COVID-19 data from Our World in Data
- Uses an 80/20 train split with a fixed 12-step held-out evaluation horizon
- Fits the reference baselines:
  - Static SIRD (constant parameters, least-squares fit)
  - Naive persistence (last observed cumulative value carried forward, zero incidence)
  - Linear trend extrapolation
  - ARIMA incidence (`arima`): AIC-selected ARIMA(p,1,q), p,q <= 3, on `log1p` of the smoothed increments, the same specification as the rolling-origin harness (Issue `#11`)
  - ARMA on levels (`arma_levels`, legacy specification): the stationary ARMA(p,0,q) with a constant on untransformed increments that earlier versions reported as ARIMA incidence; kept as a labelled row for traceability
  - Incidence persistence from raw increments at or before the training endpoint: last observed (`persist_last`), 7-day mean (`persist_mean`), and 7-day seasonal naive (`seasonal_naive`) (Issue `#11`)
- Fits dynamic SIRD (dynasir inverse problem + VAR forecasting)
- Computes metrics: MAE, RMSE, MAPE for confirmed cases and deaths
- Computes dynamic 95% interval coverage (cases, deaths)
- Outputs ranked and comparison CSV tables

**Usage**:
```bash
python benchmark_static_vs_dynamic.py
```

**Output**:
- Console output with detailed ranked metrics
- `paper/companion_figures/benchmark/benchmark_multibaseline_results.csv`: metrics for all models
- `paper/companion_figures/benchmark/benchmark_summary_ranked.csv`: ranked summary by case/death MAPE
- `paper/benchmark_comparison.csv`: backward-compatible Static vs. Dynamic comparison table

**Expected Output** (12-step incident benchmark summary, February 8--19, 2025):
```
BENCHMARK: Multi-Baseline Comparison for Dynamic SIRD (2,319 smoothed days)
======================================================================
- Central forecast (point|point|point, VAR lag p=3) vs. 27-scenario ensemble mean,
  ARIMA(p,1,q) on log incidence, 7-day trailing-mean persistence, last-observed
  persistence, 7-day seasonal naive, cumulative persistence, Static SIRD,
  legacy ARMA on levels, and Linear Trend.
- Outputs written to paper/companion_figures/benchmark/ and paper/generated/benchmark_metrics.tex.
```

### 2. `companion_analysis.py`

**Purpose**: Generate publication-ready visualizations showing how dynasir extracts and evolves time-varying parameters.

**What it does**:
- Fits a dynamic SIRD model to COVID-19 data
- Extracts time series of α(t), β(t), γ(t) from the inverse problem solution
- Generates four high-resolution figures:
  1. **Parameter Trajectories**: Time series plots of infection, recovery, and mortality rates
  2. **R₀(t) Evolution**: Shows how the basic reproduction number varies over time
  3. **SIRD Compartments**: Visualization of S, I, R, D compartments
  4. **Parameter Drift**: Illustrates why static parameters fail (static assumption vs. actual variation)

**Usage**:
```bash
python companion_analysis.py
```

**Output**:
- Directory: `paper/companion_figures/`
- Four supplementary figures using `figure_style` at `TEXT_WIDTH_IN` (600 DPI PNG + vector PDF):
  - `01_parameter_trajectories.png` / `.pdf`
  - `02_R0_evolution.png` / `.pdf`
  - `03_compartments.png` / `.pdf`
  - `04_parameter_drift.png` / `.pdf`

### 3. `sensitivity_diagnostics.py` (Exploratory Single-Origin Diagnostic)

**Purpose**: Quantify exploratory sensitivity of the hybrid pipeline on the single `8--19 February 2025` split (`R3.3`) across smoothing window sizes and VAR maximum lag values (not used for hyperparameter selection).

**What it does**:
- Runs a post-hoc exploratory grid over Savitzky-Golay / trailing window sizes and VAR maximum lag values on the 80/20 split (`t_stop = 2025-02-07`)
- Computes MAE, RMSE, and MAPE for confirmed cases and deaths
- Writes summary CSV tables for manuscript reporting
- Produces publication-ready diagnostics:
  - Heatmap of case MAPE across window/lag grid
  - Lag tradeoff plot (cases vs. deaths)
  - Residual ACF/PACF for best configuration

**Usage**:
```bash
python sensitivity_diagnostics.py
```

**Output**:
- Directory: `paper/companion_figures/sensitivity/`
- Files:
  - `sensitivity_full_grid_results.csv`
  - `sensitivity_window_results.csv`
  - `sensitivity_lag_results.csv`
  - `sensitivity_window_heatmap_mape_cases.png`
  - `sensitivity_lag_tradeoff.png`
  - `residual_acf_pacf_cases.png`

### 4. `rolling_origin_benchmark.py`

**Purpose**: Run the causal expanding-window rolling-origin evaluation across the full held-out spans of both clean frozen `OWID_WRL` cadences (`daily_verified` through `2023-04-30`, `h = 1..14` days; `weekly_2020_2026` through `2026-05-17`, `h = 1..4` weeks) with chronological 60/20/20 splits (`R2.3`, `R3.3`).

**What it does**:
- Truncates raw records to `t <= t_0` at a single point (`truncate_raw`) before any smoothing, Stage 1 reconstruction, VAR fit, or baseline fit, and checks parity with stock `dynasir` at the first origin of each cadence. Causality is tested in `tests/test_rolling_origin.py` by passing untruncated original and perturbed frames through the production entry point, with a negative control (an injected one-step look-ahead must make the check fail)
- Selects `window` and `max_lag` on pre-test validation origins by raw-target mean sMAPE (`33` daily and `63` weekly validation origins). Raw-target selection favours short windows by construction
- Evaluates `stickbreaking_log_alpha` and stock `dynasir` (default and validation-tuned) against ARIMA(p,1,q) on log incidence, Static SIRD, Linear Trend, and cumulative persistence (zero incidence, sMAPE 200% by construction) across `33` daily and `63` weekly held-out origins, on smoothed and raw OWID incident targets. The stationary ARMA-on-levels specification of Table 1 is kept as `arma_levels` for continuity; it reverts to the full-history mean and is not a fair comparator after 2023.
- Adds the Issue `#11` comparators on the same origins and targets (`R3.4`, Editor concern 3). Incidence persistence from raw increments at or before `t_0`: last observed increment (`persist_last`), trailing mean over 7 days or 4 weeks (`persist_mean`; on the daily cadence this equals the last causally smoothed increment at `w_ref = 7`), and the 7-day seasonal naive forecast (`seasonal_naive`, daily cadence only). Constant-rate DynaSIR ablation: the Stage 1 rates of the validation-tuned stick-breaking configuration held constant over the horizon, either the last estimate (`dynasir_const_last`) or the trailing mean over 7 days or 4 weeks on the natural rate scale (`dynasir_const_mean`), with no Stage 2 VAR. Against the VAR model the ablation isolates Stage 2; against Static SIRD it isolates Stage 1 rate tracking
- Computes horizon-by-horizon errors and paired comparisons: Harvey-Leybourne-Newbold modified Diebold-Mariano tests with the rectangular kernel at the overlap order, Holm-adjusted within a primary family of 74 tests fixed in code (not pre-registered; 36 from Issue `#10` and 38 from Issue `#11`, adjusted together), a wider-window Bartlett sensitivity p-value, moving-block bootstrap 95% intervals (block length `ceil(2 K^(1/3))`), and descriptive Wilcoxon signed-rank p-values (the test assumes independent differentials)
- Writes `rolling_origin_diagnostics.csv`: platform and library versions, AIC-lag-at-bound share, VAR fallback and optimizer non-convergence counts, concentration of mean MAE in single origins, and the reporting-dump origin that dominates the tuned-stock death error

**Usage**:
```bash
python rolling_origin_benchmark.py                      # all stages, checkpointed
python rolling_origin_benchmark.py --stage validation   # or: daily, weekly, finalize
python rolling_origin_benchmark.py --stage daily --origin-range 0:16 --workers 4
```

Single-shot and staged runs share one checkpointed code path. Checkpoints live in `.rolling_origin_cache/` (ignored by git) and are keyed on a SHA-256 of the harness sources, the installed `dynasir` sources, library versions, the frozen inputs, and the tuned hyperparameters, so stale results are never reused. A full run takes about six minutes on four cores.

**Reproducibility**: DynaSIR, Static SIRD, Linear Trend, and persistence rows reproduce across platforms to floating-point noise. ARIMA rows depend on the likelihood optimizer and can differ slightly between platforms; the generating platform is recorded in `rolling_origin_diagnostics.csv`, and the consistency test compares the macro file with the committed CSVs.

**Output**:
- `paper/companion_figures/rolling_origin/rolling_origin_validation_grid.csv`
- `paper/companion_figures/rolling_origin/rolling_origin_per_origin.csv`
- `paper/companion_figures/rolling_origin/rolling_origin_summary.csv`
- `paper/companion_figures/rolling_origin/rolling_origin_by_horizon.csv`
- `paper/companion_figures/rolling_origin/rolling_origin_paired_tests.csv`
- `paper/companion_figures/rolling_origin/rolling_origin_diagnostics.csv`
- `paper/companion_figures/rolling_origin/rolling_origin_evaluation.png`
- `paper/generated/rolling_origin_metrics.tex`

### 5. `probabilistic_rolling_benchmark.py`

**Purpose**: Predictive intervals on incident outcomes and their evaluation across the rolling origins (Issue `#12`; `R2.4`, `R3.8`, Editor concern 6).

**What it does**:
- VAR Monte Carlo (VAR-MC): at every validation and test origin of both cadences the Stage 2 VAR of the validation-tuned stick-breaking model is simulated `M = 1000` times with Gaussian innovations drawn step by step from the estimated residual covariance; every latent path is mapped to admissible rates and integrated through the guarded SIRD recursion. The zero-innovation path must reproduce the point forecast of `rolling_origin_benchmark.py` (relative tolerance `1e-8`, checked at run time). VAR coefficient uncertainty, observation noise, and Stage 1 reconstruction error are not sampled
- Rolling conformal calibration on the `log(1 + y)` scale: for a test origin `t_k` and horizon `h` the calibration set is every validation or earlier test origin whose `h`-step target date is at or before `t_k`. Two variants: conformalized quantile regression (CQR) on model quantiles, and split-conformal intervals around a point forecast (also used for the incidence-persistence baselines). Levels are calibrated separately and then nested
- Each cadence is scored on the series that the tuned model reconstructs: 7-day smoothed daily incidence and raw weekly counts. The ARIMA(p,1,q) comparator is fitted to the same series and contributes its native Gaussian intervals on the log scale
- Scores at the 50%, 80%, and 95% levels: empirical coverage (with moving-block bootstrap intervals), interval width, the interval (Winkler) score, and the weighted interval score on the natural and on the `log(1 + y)` scale; paired HLN Diebold-Mariano tests of origin-level log-scale WIS, Holm-adjusted within a separate family of 16 tests fixed in code (not pre-registered)
- Simulates stock `dynasir` at the single-origin benchmark (training endpoint `2025-02-07`) and writes the 2.5th, 25th, 50th, 75th, and 97.5th percentiles that `regenerate_main_figures.py` draws in Figure 4, so that the figure, the tables, and the text share one percentile definition

**Usage**:
```bash
python probabilistic_rolling_benchmark.py                  # base forecasts at 192 origins, then all outputs
python probabilistic_rolling_benchmark.py --stage render   # rebuild tables, macros, and figure from the committed base CSVs
```

A full run takes about five minutes on four cores. Random streams are seeded per cadence, split, and origin, so results do not depend on `--workers`. `regenerate_main_figures.py` reads `single_origin_mc_bands.csv` (and lazily generates it via `run_single_origin_mc()` in under a second if missing, though running `probabilistic_rolling_benchmark.py` first produces the complete artifact set).

**Reproducibility**: DynaSIR VAR-MC and incidence-persistence rows in `probabilistic_base_forecasts.csv` reproduce across platforms up to BLAS floating-point tolerances (with RNG streams seeded per cadence, split, and origin independent of `--workers`). By contrast, `--stage all` ARIMA rows depend on `statsmodels`'s numerical likelihood optimizer and can vary slightly across platforms; `--stage render` rebuilds all derived CSVs, LaTeX macros, and `probabilistic_evaluation.png` from the committed base CSVs without refitting any model: the LaTeX macros reproduce exactly, the derived CSVs agree up to floating-point rounding in the last digits (relative differences of order 1e-14), and the PNG may differ byte for byte across platforms.

**Output** (`paper/companion_figures/probabilistic/`):
- `probabilistic_base_forecasts.csv`: point forecasts and model quantiles at every validation and test origin (the only file that requires model fitting)
- `probabilistic_intervals.csv`, `probabilistic_per_origin.csv`, `probabilistic_summary.csv`, `probabilistic_by_horizon.csv`, `probabilistic_paired_tests.csv`, `probabilistic_score_shift.csv`: derived deterministically from the base forecasts
- `single_origin_mc_bands.csv`: Monte Carlo percentile bands for Table 1 and Figure 4
- `probabilistic_evaluation.png` (Supplementary Fig. S10) and `paper/generated/probabilistic_metrics.tex`

### 6. `regenerate_main_figures.py` and `figure_style.py`

**Purpose**: Figures 1 to 4 of the manuscript, redesigned for readability (Issue `#14`; `R2.6`, `R3.8`, `R3.m3`).

**What it does**:
- Draws the compartments (Figure 1), the recovered rates (Figure 2), the transmission-rate drift (Figure 3), and the single-origin forecast with its VAR Monte Carlo bands (Figure 4) from the submitted global series and the committed benchmark outputs
- `figure_style.py` holds the shared style used by all six main figures and the supplementary companion figures: drawn at the printed text width (390 pt, about 5.40 in, the text width of the manuscript's elsarticle layout at 12 pt; 6.27 in before the move to elsarticle), 7 to 8.5 pt fonts, the Okabe-Ito colourblind-safe palette, and exports to PDF (embedded TrueType fonts, no timestamps) and to PNG at 600 DPI
- Figure 2 shows daily estimates with 14-day trailing means and shades the onset weeks; Figure 3 marks the end of the training window and the changes in the set of reporting countries (May 2023 stop, Brazil's return), taken from `aggregation_bias.py`; Figure 4 labels its percentile bands as uncalibrated

**Usage**:
```bash
python regenerate_main_figures.py
```

**Output** (`paper/figures/`): `sird_compartments_visualization`, `time_dependent_rates_visualization`, `parameter_drift_visualization`, and `forecasting_analysis_visualization`, each as `.pdf` (included by `article.tex`) and `.png`.

### 7. `panel_benchmark.py`

**Purpose**: Cross-dataset evaluation across six COVID-19 countries (Brazil, India, Japan, Mexico, United Kingdom, United States), the global aggregate contrast, and a second pathogen (United States weekly laboratory-confirmed influenza from WHO FluNet) under one weekly rolling-origin protocol (Issue `#13`; `R2.7`, Editor concern 5).

**What it does**:
- Evaluates 32 weekly held-out origins per COVID-19 dataset (`H = 4` weeks) and 49 held-out origins in the 2018--19 United States influenza season (`w`, lag bound selected per dataset on validation origins)
- Runs point accuracy, constant-rate ablation, VAR Monte Carlo predictive intervals (`M = 1000`), rolling CQR calibration, and Holm-adjusted HLN-DM paired tests (pooled across the six countries and per dataset)
- Draws Figure 5 (`panel_evaluation.pdf` and 600 DPI `panel_evaluation.png`) using `figure_style` at `TEXT_WIDTH_IN`

**Usage**:
```bash
python panel_benchmark.py --stage all      # full benchmark run
python panel_benchmark.py --stage render   # rebuild tables, macros, and Figure 5 from committed CSVs
```

**Output** (`paper/companion_figures/panel/`): `panel_datasets.csv`, `panel_point_per_origin.csv`, `panel_point_summary.csv`, `panel_point_paired_tests.csv`, `panel_interval_per_origin.csv`, `panel_interval_summary.csv`, `panel_interval_paired_tests.csv`, `panel_score_shift.csv`, `panel_fit_diagnostics.csv`, `panel_evaluation.pdf` / `.png` (Figure 5), and `paper/generated/panel_metrics.tex`.

### 8. `aggregation_bias.py`

**Purpose**: Country mix behind the global transmission rate of Figure 3 (Issue `#14`; `R3.6`, comparison with Rancati et al., 2025).

**What it does**:
- Splits the global aggregate into the six countries of the panel and the rest of the world (global minus the six countries) and runs every entity through the Stage 1 reconstruction of Figures 1 to 3 (window 7, recovery lag 14 days)
- Checks that reconstructed active infections and case increments add up across entities and that the global rate equals the mean of the entity rates weighted by their shares of active infections, up to a factor `1 + I/S`
- Decomposes the change of the weighted mean rate over 7, 14, 28, and 56 days into within-entity and composition terms (symmetric shift-share, exact), carrying forward the rate of an entity without active infections, and reports the composition share of the training window, of the period after it, and of the whole window; the rest of the world is one entity, so the share is a lower bound
- Lists first reports and reporting gaps of at least 28 days per country, and derives every number quoted in the manuscript

**Usage**:
```bash
python aggregation_bias.py   # about five seconds
```

**Output** (`paper/companion_figures/aggregation/`):
- `aggregation_daily.csv`, `aggregation_decomposition.csv`, `aggregation_reporting.csv`
- `aggregation_bias.pdf` and `aggregation_bias.png` (the last figure of the manuscript) and `paper/generated/aggregation_metrics.tex`

## Requirements

```
dynasir>=1.1.0
numpy
pandas
matplotlib
seaborn
scipy
scikit-learn
statsmodels
```

Install with:
```bash
pip install dynasir numpy pandas matplotlib seaborn scipy scikit-learn statsmodels
```

The scripts themselves run with `dynasir` 1.0.0; `tests/test_library_parity.py` needs 1.1.0, the release that ships the forecaster of the manuscript as `dynasir.models.constrained.ConstrainedSIRDModel`.

## Integration with Paper

Every table, figure, and headline number in the manuscript and Supplementary Information is generated from the frozen datasets by these scripts:

- **Main tables**: Table 1 (`benchmark_static_vs_dynamic.py` + `export_benchmark_latex.py`), Table 2 (`rolling_origin_benchmark.py`), Table 3 (`probabilistic_rolling_benchmark.py`), Tables 4 and 5 (`panel_benchmark.py`).
- **Main figures**: Figures 1 to 4 (`regenerate_main_figures.py`), Figure 5 (`panel_benchmark.py`), Figure 6 (`aggregation_bias.py`). All six are drawn at `TEXT_WIDTH_IN` (390 pt) using `figure_style.py` and included as vector PDFs.
- **Supplementary Information**: Supplementary Tables S1--S23 and Supplementary Figures S1--S10 are wired to `paper/generated/*.tex` and `paper/companion_figures/`.

## Reproducibility

**Parity with the `dynasir` library**: the manuscript numbers come from these scripts. Release 1.1.0 of `dynasir` ships the same stick-breaking forecaster as `ConstrainedSIRDModel`, and `tests/test_library_parity.py` checks on every test run that the library reproduces the harness: identical Stage 1 frames and Stage 2 fit rows, the same Stage 2 path and lag, and bit-identical point forecasts and Monte Carlo paths from the same seed. It covers the first, middle, and last validation and test origins of both global cadences and a sample of the country and influenza panel (windows 1 to 3, including the partial-VAR fallback of the influenza series).

These scripts use:
- **Our World in Data**: Publicly available COVID-19 dataset
- **dynasir**: Open-source Python package (GitHub: github.com/julihocc/dynasir)
- **Standard ML libraries**: scipy, scikit-learn, statsmodels

All results are fully reproducible. Run-to-run variations may occur due to:
- Optimization algorithm stochasticity (minimization starting point)
- Random seed in machine learning models

To reproduce exactly, set random seeds:
```python
import numpy as np
import random
np.random.seed(42)
random.seed(42)
```

### 11. Project #46 Stabilized Pipeline, Conformal PID, Ensemble, `mlVAR`, and CDC NWSS `VARX`

- `cdc_nwss_snapshot.py` and `frozen_nwss_loader.py`: download and SHA-256-verify the weekly population-weighted United States SARS-CoV-2 wastewater snapshot (`src/data/frozen/cdc_nwss_usa_weekly.csv`, `nwss_provenance_manifest.json`).
- `stabilized_forecast_benchmark.py`: runs the Project #46 stabilized pipeline (`ConstrainedSIRDModel.stabilized`), causal Conformal PID calibration, quantile-median ensemble, and hierarchical `mlVAR` bottom-up summation across all canonical splits, separating `daily_verified_smooth` (7-day smoothed daily incidence) from `daily_verified_raw` (causal weekday-adjusted raw daily incidence against strictly causal 7-day seasonal naive), selecting Stage 1 presets and raw daily smoothing windows strictly on `split == "validation"`, and running Harvey-Leybourne-Newbold modified Diebold-Mariano tests across four Holm-Bonferroni families (`global_rolling`, `pooled_panel`, `per_country_panel`, `pathogen`) for both `smape` and `wis_log`. Writes CSVs under `paper/companion_figures/stabilized/` (`stabilized_selection_summary.csv`, `stabilized_ablation_per_origin.csv`, `stabilized_point_summary.csv`, `stabilized_interval_per_origin.csv`, `stabilized_interval_summary.csv`, `stabilized_mlvar_summary.csv`, `stabilized_paired_tests.csv`), Figure 7 (`stabilized_evaluation.pdf` and `.png`), and `paper/generated/stabilized_metrics.tex` (supports `--stage render`).
- `wastewater_varx_benchmark.py`: evaluates stabilized DynaSIR with and without the frozen CDC NWSS wastewater covariate across the 32 held-out United States weekly origins, writing `paper/companion_figures/wastewater/` and `paper/generated/wastewater_varx_metrics.tex` (supports `--stage render`).

## Citation

If you use these scripts in your research, cite the paper:

```bibtex
@article{castillo2025hybrid,
  title={Dynamic-Parameter SIRD Forecasting: Reproducible Time-Varying Rate Estimation for COVID-19},
  author={Castillo Colmenares, Juliho David},
  year={2026}
}
```

## Troubleshooting

### "dynasir not installed" Error
Install the latest version: `pip install --upgrade dynasir`

### "data loading failed" Error
The script attempts to download from Our World in Data automatically. If this fails:
- Check internet connection
- Manually provide a local COVID-19 CSV file
- Update the `process_data_from_owid()` function call

### "Memory error" during simulation
Reduce simulation complexity by:
- Setting `n_jobs=1` (sequential) instead of parallel
- Using fewer forecast steps
- Reducing the max_lag parameter in VAR model

## Contact

For questions or issues, refer to the paper or dynasir documentation:
- Paper: DOI/URL to be added after journal acceptance
- dynasir: https://github.com/julihocc/dynasir
- Author: Juliho David Castillo Colmenares (julihocc@tec.mx)

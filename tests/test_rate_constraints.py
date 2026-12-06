"""Offline unit and consistency tests for Issue #9 rate constraints, edge guards, and R0/Reff."""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = REPO_ROOT / "src" / "scripts"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from frozen_owid_loader import PANEL_CODES, SUBMITTED_END_DATE, load_frozen_owid  # noqa: E402
from rate_constraints_ablation import (  # noqa: E402
    ABLATION_CSV_PATH,
    ABLATION_SLICES,
    AUDIT_CSV_PATH,
    EPS,
    FIG_PATH,
    LATEX_PATH,
    PARITY_REL_TOL,
    VARIANTS,
    bounded_inv_logit,
    bounded_logit,
    reconstruct_compartments_and_rates,
    render_rate_constraints_latex,
    simulate_sird_guarded,
    stick_breaking_forward,
    stick_breaking_inverse,
)


def test_stick_breaking_strict_bounds_and_roundtrip() -> None:
    """Verify stick-breaking stays strictly < 1 across float64 extremes and round-trips interior rates."""
    z_grid = np.linspace(-500.0, 500.0, 41)
    zr, zw = np.meshgrid(z_grid, z_grid)
    beta, gamma = stick_breaking_inverse(zr.ravel(), zw.ravel(), eps=EPS)

    assert np.all(np.isfinite(beta))
    assert np.all(np.isfinite(gamma))
    assert np.all(beta > 0.0)
    assert np.all(gamma > 0.0)
    assert np.all((beta + gamma) < 1.0)
    assert float(np.max(beta + gamma)) <= 1.0 - EPS + 1e-15

    # Check scalar clipping strictly below 1.0 even at extreme z_rho > +37
    b_hi, g_hi = stick_breaking_inverse(100.0, -5.0, eps=EPS)
    assert b_hi > 0.0 and g_hi > 0.0
    assert (b_hi + g_hi) < 1.0

    # Round-trip interior pairs
    for b_in, g_in in [(0.05, 0.01), (0.20, 0.005), (0.80, 0.14), (1e-4, 1e-6)]:
        z_r, z_w = stick_breaking_forward(b_in, g_in, eps=EPS)
        b_out, g_out = stick_breaking_inverse(z_r, z_w, eps=EPS)
        assert abs(b_out - b_in) < 1e-12
        assert abs(g_out - g_in) < 1e-12


def test_usa_float64_cancellation_fix() -> None:
    """Verify USA post-2023 float64 cancellation dust is eliminated without spurious onset spikes."""
    raw_usa = load_frozen_owid("USA", "raw_daily_full", end_date=SUBMITTED_END_DATE, verify=True)

    df_stock, _, _ = reconstruct_compartments_and_rates(raw_usa, "raw_daily_full", "stock_indep_logit")
    df_guard, z_guard, _ = reconstruct_compartments_and_rates(raw_usa, "raw_daily_full", "stickbreaking_log_alpha")

    # Stock cumulative reconstruction leaves float64 cancellation dust (negative I rows) on USA.
    # The exact count depends on rounding (pandas/BLAS/CPU), so only its presence is asserted;
    # the exact figure is reported through the generated TeX macros.
    stock_neg_i = int((df_stock["I"] < 0.0).sum())
    assert stock_neg_i > 0

    # Guarded reconstruction removes all negative I and R rows
    assert int((df_guard["I"] < 0.0).sum()) == 0
    assert int((df_guard["R"] < 0.0).sum()) == 0
    assert np.all(np.isfinite(bounded_inv_logit(z_guard["rho"].dropna())))

    # Check audit CSV metrics for USA raw_daily_full
    audit_df = pd.read_csv(AUDIT_CSV_PATH)
    usa_row = audit_df[(audit_df["iso_code"] == "USA") & (audit_df["cadence"] == "raw_daily_full")].iloc[0]
    assert int(usa_row["stock_neg_i"]) == stock_neg_i
    assert int(usa_row["stock_raw_bg_ge1"]) > 0
    assert int(usa_row["guarded_neg_i"]) == 0
    # The single switch into the frozen post-2023 period is a cohort-exit row whose
    # removal rate is masked, so no raw beta + gamma >= 1 row remains.
    assert int(usa_row["guarded_exit_rows"]) == 1
    assert int(usa_row["guarded_bg_ge1_raw"]) == 0
    assert int(usa_row["guarded_bg_ge1_inv_bycons"]) == 0

    # The submitted USA daily series is frozen (I(t_stop) == 0), so it is not a forecasting slice.
    assert "USA_sub" not in {s[0] for s in ABLATION_SLICES}


def _synthetic_raw(cases: np.ndarray, deaths: np.ndarray, population: float = 1e6) -> pd.DataFrame:
    idx = pd.date_range("2021-01-01", periods=len(cases), freq="D", name="date")
    return pd.DataFrame(
        {"C": cases, "D": deaths, "N": np.full(len(cases), population)},
        index=idx,
    )


def _synthetic_freeze_series() -> pd.DataFrame:
    n_grow, n_freeze = 80, 40
    grow = np.cumsum(np.linspace(50.0, 400.0, n_grow))
    cases = np.concatenate([grow, np.full(n_freeze, grow[-1])])
    deaths = 0.01 * cases
    return _synthetic_raw(cases, deaths)


def test_stage1_invariants_on_synthetic_freeze() -> None:
    """Guarded Stage 1 keeps I + R + D = C, I, R >= 0, and masks cohort-exit removal rates."""
    raw = _synthetic_freeze_series()
    df, z, meta = reconstruct_compartments_and_rates(raw, "raw_daily_full", "stickbreaking_log_alpha")

    assert np.allclose(df["I"] + df["R"] + df["D"], df["C"], rtol=0.0, atol=1e-6 * df["C"].max())
    assert (df["I"] >= 0.0).all()
    assert (df["R"] >= 0.0).all()

    exit_mask = (df["I"] > 0.0) & (df["I"].shift(-1) == 0.0)
    assert int(exit_mask.sum()) >= 1
    assert meta["exit_rows"] == float(exit_mask.iloc[:-1].sum())
    # Removal rates on cohort-exit rows are unobserved, never saturated at the clip boundary.
    assert z.loc[exit_mask, "rho"].isna().all()
    assert z.loc[exit_mask, "omega"].isna().all()
    assert (df["rho_raw"].dropna() < 1.0).all()

    # Without the mask, the same row would carry rho = 1 + dC / I >= 1 by construction.
    with np.errstate(divide="ignore", invalid="ignore"):
        rho_unmasked = ((df["dR"] + df["dD"]) / df["I"]).where(exit_mask)
    assert (rho_unmasked.dropna() >= 1.0 - 1e-12).all()


def test_stage1_rates_are_causal() -> None:
    """Rates at time t depend only on data up to t + 1 (the forward Euler step)."""
    raw = _synthetic_freeze_series().iloc[:70]
    _, z_full, _ = reconstruct_compartments_and_rates(raw, "raw_daily_full", "stickbreaking_log_alpha")
    perturbed = raw.copy()
    perturbed.iloc[60:, perturbed.columns.get_loc("C")] *= 1.5
    _, z_pert, _ = reconstruct_compartments_and_rates(perturbed, "raw_daily_full", "stickbreaking_log_alpha")
    # The trailing moving average (window 7) carries the perturbation to row 60 onward,
    # so rows up to 58 (which use t + 1 <= 59) must be identical.
    cutoff = raw.index[58]
    pd.testing.assert_frame_equal(z_full.loc[:cutoff], z_pert.loc[:cutoff])


def test_ablation_slices_have_positive_prevalence_and_variable_latents() -> None:
    """Every forecasting slice starts from I(t_stop) > 0 and fits non-constant latent columns."""
    ablation_df = pd.read_csv(ABLATION_CSV_PATH)
    guarded = ablation_df[ablation_df["variant"] != "stock_indep_logit"]
    assert float(guarded["min_latent_col_std"].min()) >= 1e-6
    # Forward fill is limited to the recovery lag, so filled rows stay a small share of the window.
    assert float((guarded["n_filled_rows"] / guarded["fit_rows"]).max()) < 0.05


def test_simulate_sird_guarded_nonnegativity_and_conservation() -> None:
    """Verify simulation guards preserve S,I,R,D >= 0 and S+I+R+D == N under adversarial rates."""
    n0 = 1_000_000.0
    s0, i0, r0, d0 = 200.0, 500.0, 990_000.0, 9_300.0
    alpha_adv = np.array([10.0, 5.0, -0.5, 2.0, 0.1])
    beta_adv = np.array([0.85, 0.90, 0.70, -0.2, 0.50])
    gamma_adv = np.array([0.45, 0.60, 0.50, 0.30, 0.60])

    for mode in ("active_pool", "total_pop"):
        S, I, R, D = simulate_sird_guarded(
            s0,
            i0,
            r0,
            d0,
            n0,
            alpha_adv,
            beta_adv,
            gamma_adv,
            mixing_mode=mode,
            guard_nonneg=True,
        )
        assert np.all(S >= 0.0)
        assert np.all(I >= 0.0)
        assert np.all(R >= 0.0)
        assert np.all(D >= 0.0)
        assert not np.any(np.signbit(I))
        assert float(np.max(np.abs((S + I + R + D) - n0))) < 1e-8

    # When i0 == 0, compartments remain stationary even under non-zero rates
    S0, I0, R0, D0 = simulate_sird_guarded(
        1_000.0,
        0.0,
        900.0,
        100.0,
        2_000.0,
        np.array([0.5, 0.5]),
        np.array([0.2, 0.2]),
        np.array([0.05, 0.05]),
        mixing_mode="active_pool",
        guard_nonneg=True,
    )
    assert np.allclose(S0, 1_000.0)
    assert np.allclose(I0, 0.0)
    assert np.allclose(R0, 900.0)
    assert np.allclose(D0, 100.0)


def test_historical_reff_invariance_across_mixing_denominators() -> None:
    """Prove historical R_eff(t) is identical across S+I and N mixing denominators."""
    for code, cad in [("OWID_WRL", "daily_verified"), ("OWID_WRL", "raw_daily_full"), ("GBR", "raw_daily_full")]:
        end_d = SUBMITTED_END_DATE if cad == "raw_daily_full" else None
        raw = load_frozen_owid(code, cad, end_date=end_d, verify=True)
        df, _, _ = reconstruct_compartments_and_rates(raw, cad, "stickbreaking_log_alpha")
        mask = (df["I"] > 0.0) & (df["S"] > 0.0) & ((df["dR"] + df["dD"]) > 0.0) & (df["dR"] >= 0.0) & (df["dD"] >= 0.0)
        sub = df.loc[mask]

        denom_rem = sub["dR"] + sub["dD"]
        beta = sub["dR"] / sub["I"]
        gamma = sub["dD"] / sub["I"]
        alpha_active = (sub["S"] + sub["I"]) * sub["dC"] / (sub["S"] * sub["I"])
        alpha_std = sub["N"] * sub["dC"] / (sub["S"] * sub["I"])

        r_eff_active = (alpha_active / (beta + gamma)) * (sub["S"] / (sub["S"] + sub["I"]))
        r_eff_std = (alpha_std / (beta + gamma)) * (sub["S"] / sub["N"])
        r_eff_direct = sub["dC"] / denom_rem

        assert float(np.max(np.abs(r_eff_active - r_eff_std))) < 1e-12
        assert float(np.max(np.abs(r_eff_active - r_eff_direct))) < 1e-12


def test_ablation_outputs_parity_and_manuscript_consistency() -> None:
    """Assert CSV/TeX parity, relative stock parity, and manuscript wiring for Issue #9."""
    audit_df = pd.read_csv(AUDIT_CSV_PATH)
    ablation_df = pd.read_csv(ABLATION_CSV_PATH)

    assert len(audit_df) == len(PANEL_CODES) * 3 == 24
    assert int(audit_df["guarded_neg_i"].sum()) == 0
    assert int(audit_df["guarded_neg_r"].sum()) == 0
    assert int(audit_df["guarded_bg_ge1_inv_bycons"].sum()) == 0

    assert len(ablation_df) == len(ABLATION_SLICES) * len(VARIANTS) == 30
    stock_rows = ablation_df[ablation_df["variant"] == "stock_indep_logit"]
    assert len(stock_rows) == len(ABLATION_SLICES)
    # Relative tolerance: absolute 1e-7 is below one float64 ULP at C ~ 7.7e8 (OWID_WRL).
    assert float(stock_rows["parity_rel_diff_vs_stock"].max()) <= PARITY_REL_TOL
    assert float(ablation_df["fit_min_col_std"].min()) > 0.0
    assert np.all(np.isfinite(ablation_df["fit_resid_cov_cond"]))

    stick_rows = ablation_df[ablation_df["variant"].str.startswith("stickbreaking_")]
    assert len(stick_rows) == len(ABLATION_SLICES) * 3
    assert float(stick_rows["max_forecast_bg_27"].max()) < 1.0
    assert float(stick_rows["min_sim_i_27"].min()) >= 0.0
    # At N ~ 8e9 (OWID_WRL), 1 float64 ULP is ~9.5e-7; <= 1e-5 verifies machine-epsilon (< 1.3e-15 relative) conservation
    assert float(stick_rows["max_mass_err_27"].max()) < 1e-5

    expected_tex = render_rate_constraints_latex(audit_df, ablation_df)
    assert LATEX_PATH.read_text(encoding="utf-8") == expected_tex
    assert FIG_PATH.exists() and FIG_PATH.stat().st_size > 10_000
    r0_fig = REPO_ROOT / "paper" / "companion_figures" / "02_R0_evolution.png"
    assert r0_fig.exists() and r0_fig.stat().st_size > 10_000

    article_tex = (REPO_ROOT / "paper" / "article.tex").read_text(encoding="utf-8")
    si_tex = (REPO_ROOT / "paper" / "supplementary_information.tex").read_text(encoding="utf-8")

    assert r"\input{generated/rate_constraints_metrics.tex}" in article_tex
    assert r"R_{\text{eff}}(t)" in article_tex
    assert r"\rho(t)" in article_tex
    assert r"\input{generated/rate_constraints_metrics.tex}" in si_tex
    assert "Supplementary Table S9" in si_tex
    assert "Supplementary Fig. S8" in si_tex
    assert "rate_constraints_diagnostics.png" in si_tex
    assert r"\RateEdgeCasesAuditRows" in si_tex
    assert r"\RateConstraintsAblationRows" in si_tex

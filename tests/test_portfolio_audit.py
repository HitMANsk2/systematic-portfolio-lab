"""Comprehensive Pytest Audit Suite for systematic-portfolio-lab (Phases 1–3, v1.2).

Structured into two clean tiers so CI runs completely offline on a fresh checkout
(where gitignored `data/` is absent) with zero network calls and zero warnings:

  * Offline / CI tests (run via `pytest -v -m "not local_data"`):
      1. Hand-rolled NumPy Ledoit-Wolf (2004) vs. sklearn.covariance.LedoitWolf (<= 1e-10) on synthetic data.
      2. Strict zero-lookahead truncation & shock-perturbation invariance on synthetic 50-stock returns.
      3. Closed-form unconstrained GMV exact first-order optimality (<= 1e-10) + tracked stress consistency.
      4. ERC risk-contribution parity (<= 1e-10) on synthetic covariance + tracked 131-month diagnostics.
      5. Analytical 2-asset drift-adjusted turnover, proportional cost & cash RF accrual proof.
      6. Synthetic Newey-West 6-factor OLS recovery & tracked OLS / Euler variance decomposition sanity.
      7. Tracked Active OLS linearity vs. Equal-Weight (active alpha & betas == strategy - EW within 1e-10).
      8. Analytical Ledoit-Wolf (2008) HAC Sharpe test sanity (identical -> Delta=0/p=1; dominant -> p<0.01) + tracked checks.
      9. Tracked 131-month weight constraints (budget=1, long-only, 10% GMV cap, unlevered vol-target).
     10. Tracked cost-sweep monotonicity & 37 trailing held-RF proxy dates audit.
     11. Tracked crash-stress & Dynamic Vol-Target vs. Static Matched-Cash ERC control invariants.
     12. Tracked 131-month GICS sector + Cash weight conservation (= 1.0 across all 786 strategy-months).
     13. Tracked 7-tab Excel workbook (live formulas, finite cached values, zero errors, embedded charts) & 5 PNG charts.

  * Local-data tests (`@pytest.mark.local_data`, executed in full local `pytest -v`):
     14. Hand-rolled Ledoit-Wolf vs. sklearn & unconstrained GMV FOC directly on real 252d/63d rolling windows.
     15. Zero-lookahead truncation/perturbation, T+1 schedule & determinism directly on real `returns_daily.csv`.
     16. Direct ERC risk-contribution recomputation & held-RF parity against real `ff5_mom_daily.csv`.
     17. Phase 1 cached data snapshot dimensions, zero NaNs & SHA-256 manifest integrity.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
import pytest
from sklearn.covariance import LedoitWolf

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
sys.path.insert(0, str(SRC_DIR))

import common as C  # noqa: E402


def _load_module(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, SRC_DIR / filename)
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


BT = _load_module("run_backtests", "02_run_backtests.py")
EC = _load_module("factor_attribution", "03_factor_attribution.py")
DG = _load_module("diagnostics", "03b_diagnostics.py")
EX = _load_module("export_report", "04_export_report.py")


@pytest.fixture(scope="module")
def returns_df() -> pd.DataFrame:
    return C.load_returns()


@pytest.fixture(scope="module")
def factors_df() -> pd.DataFrame:
    return C.load_factors()


def _synthetic_returns_panel(n_days: int = 320, seed: int = 2026) -> pd.DataFrame:
    """Deterministic synthetic 50-stock daily return panel (zero disk/network I/O)."""
    rng = np.random.default_rng(seed)
    n_assets = len(C.TICKERS)
    mkt = rng.normal(0.0004, 0.010, size=(n_days, 1))
    sec = rng.normal(0.0, 0.006, size=(n_days, 4))
    load = rng.normal(0.7, 0.25, size=(1, n_assets))
    s_load = rng.normal(0.0, 0.4, size=(4, n_assets))
    idio = rng.normal(0.0, 0.011, size=(n_days, n_assets))
    mat = np.clip(mkt @ load + sec @ s_load + idio, -0.20, 0.20)
    dates = pd.bdate_range("2020-01-02", periods=n_days)
    return pd.DataFrame(mat, index=dates, columns=C.TICKERS)


# ===========================================================================
# OFFLINE / CI TESTS (zero data/ dependency, zero network calls)
# ===========================================================================

# 1. Hand-rolled Ledoit-Wolf vs. scikit-learn Reference (Synthetic)
def test_ledoit_wolf_matches_sklearn_synthetic() -> None:
    rng = np.random.default_rng(42)
    for n, p in [(60, 15), (252, 50), (63, 50), (120, 40)]:
        factors = rng.normal(0.0, 0.015, size=(n, 3))
        loadings = rng.normal(0.0, 0.8, size=(3, p))
        noise = rng.normal(0.0, 0.01, size=(n, p))
        X = factors @ loadings + noise + rng.normal(0.0005, 0.0002, size=(1, p))

        cov_hand, delta_hand, _ = BT.ledoit_wolf_shrinkage(X)
        sk = LedoitWolf(assume_centered=False).fit(X)

        assert abs(delta_hand - float(sk.shrinkage_)) < 1e-10
        assert np.max(np.abs(cov_hand - sk.covariance_)) < 1e-10
        assert 0.0 <= delta_hand <= 1.0


# 2. Strict Zero-Lookahead Invariance & Determinism (Synthetic 50-Stock Panel)
def test_zero_lookahead_and_determinism_synthetic() -> None:
    synth = _synthetic_returns_panel(n_days=320, seed=2026)
    T = synth.index[270]

    base = BT.estimate_weights_as_of(synth, T)
    repeat = BT.estimate_weights_as_of(synth, T)

    # (A) Truncate all rows strictly after T
    res_trunc = BT.estimate_weights_as_of(synth.loc[synth.index <= T].copy(), T)

    # (B) Perturb all rows strictly after T with extreme +50% shocks
    perturbed = synth.copy()
    perturbed.loc[perturbed.index > T, :] = 0.50
    res_pert = BT.estimate_weights_as_of(perturbed, T)

    for sk in C.STRATEGY_KEYS:
        w0, c0 = base["weights"][sk]
        w_rep, c_rep = repeat["weights"][sk]
        w_tr, c_tr = res_trunc["weights"][sk]
        w_pt, c_pt = res_pert["weights"][sk]
        assert np.array_equal(w0, w_rep) and c0 == c_rep
        assert np.array_equal(w0, w_tr) and c0 == c_tr
        assert np.array_equal(w0, w_pt) and c0 == c_pt

    assert base["diagnostics"]["lw_delta"] == res_trunc["diagnostics"]["lw_delta"] == res_pert["diagnostics"]["lw_delta"]
    assert base["diagnostics"]["vt_vol_63d"] == res_trunc["diagnostics"]["vt_vol_63d"] == res_pert["diagnostics"]["vt_vol_63d"]


# 3. Unconstrained Closed-Form GMV Exact FOC Optimality + Tracked Stress Regimes
def test_unconstrained_gmv_foc_synthetic_and_tracked_stress() -> None:
    synth = _synthetic_returns_panel(n_days=260, seed=99)
    for win_len in (252, 63):
        X = synth.iloc[-win_len:].to_numpy(dtype=np.float64)
        cov_s = BT.sample_covariance(X)
        cov_lw, _, _ = BT.ledoit_wolf_shrinkage(X)
        for cov in (cov_s, cov_lw):
            w = DG.weights_gmv_unconstrained(cov)
            assert abs(float(np.sum(w)) - 1.0) < 1e-12
            g = cov @ w
            lam = float(w @ g)
            assert lam > 0.0
            assert float(np.max(np.abs(g - lam)) / lam) < 1e-10

    # Tracked stress table checks: baseline Regime (a) matches Phase 2A 0 bps GMV
    stress = pd.read_csv(C.PHASE3_OUT / "covariance_stress_regimes.csv")
    perf = pd.read_csv(C.PHASE2_OUT / "performance_summary.csv")
    p0 = perf[perf["cost_bps"] == 0].set_index("strategy")
    assert len(stress) == 8

    r1 = stress[stress["regime_key"] == "R1_T252_LO10"].set_index("estimator")
    for est, sk in [("Sample", "GMV_Sample"), ("Ledoit-Wolf", "GMV_LW")]:
        assert abs(r1.at[est, "oos_ann_vol"] - p0.at[sk, "ann_vol"]) < 1e-12
        assert abs(r1.at[est, "gross_sharpe"] - p0.at[sk, "sharpe"]) < 1e-12
        assert abs(r1.at[est, "ann_turnover"] - p0.at[sk, "ann_turnover"]) < 1e-12
        assert abs(r1.at[est, "mean_gross_leverage"] - 1.0) < 1e-12

    r4 = stress[stress["regime_key"] == "R4_T63_UNCON"].set_index("estimator")
    assert r4.at["Ledoit-Wolf", "oos_ann_vol"] < r4.at["Sample", "oos_ann_vol"]
    assert r4.at["Ledoit-Wolf", "ann_turnover"] < r4.at["Sample", "ann_turnover"]
    assert r4.at["Ledoit-Wolf", "mean_gross_leverage"] < r4.at["Sample", "mean_gross_leverage"]
    assert r4.at["Ledoit-Wolf", "mean_cond_num"] < r4.at["Sample", "mean_cond_num"]


# 4. ERC Risk-Contribution Parity (Synthetic + Tracked 131-Month Diagnostics)
def test_erc_risk_contribution_parity_synthetic_and_tracked() -> None:
    synth = _synthetic_returns_panel(n_days=252, seed=11)
    cov = BT.sample_covariance(synth.to_numpy(dtype=np.float64))
    w_erc, max_rel_err = BT.weights_erc(cov)
    rc = BT.risk_contributions(w_erc, cov)
    assert max_rel_err < 1e-10
    assert abs(float(w_erc.sum()) - 1.0) < 1e-12
    assert float(w_erc.min()) > 0.0
    assert np.max(np.abs(rc - 1.0 / len(C.TICKERS))) < 1e-10

    diag = pd.read_csv(C.PHASE2_OUT / "monthly_rebalance_diagnostics.csv")
    assert len(diag) == 131
    assert float(diag["erc_max_rel_rc_err"].max()) < 1e-10


# 5. Drift-Adjusted Turnover, Proportional Cost & Cash RF Accrual (Analytical)
def test_drift_adjusted_turnover_and_cost_analytical() -> None:
    dates = pd.DatetimeIndex(["2020-01-01", "2020-01-02", "2020-01-03", "2020-01-06"])
    rets = pd.DataFrame({"A": [0.0, 0.0, 0.20, 0.10], "B": [0.0, 0.0, -0.10, 0.00]}, index=dates)
    rf = pd.Series([0.0001] * 4, index=dates)
    sched = [(dates[0], dates[1]), (dates[1], dates[2])]
    w_eq = np.array([0.5, 0.5])
    targets = {dates[1]: (w_eq, 0.0), dates[2]: (w_eq, 0.0)}

    sim = BT.simulate_strategy(rets, rf, sched, targets, cost_bps=10.0)
    assert abs(float(sim["nav"].loc[dates[1]]) - 0.999) < 1e-14
    log1 = sim["rebalance_log"][1]
    assert abs(log1["one_way_turnover"] - (1.0 / 14.0)) < 1e-14
    assert abs(log1["two_way_notional"] - (1.0 / 7.0)) < 1e-14
    exp_r_net_1 = 1.05 * (1.0 - 0.001 / 7.0) - 1.0
    assert abs(float(sim["daily_ret_net"].loc[dates[2]]) - exp_r_net_1) < 1e-14
    assert abs(float(sim["daily_ret_net"].loc[dates[3]]) - 0.05) < 1e-14

    targets_cash = {dates[1]: (np.array([0.5, 0.0]), 0.5), dates[2]: (np.array([0.5, 0.0]), 0.5)}
    rf2 = pd.Series([0.0002] * 4, index=dates)
    sim_c = BT.simulate_strategy(rets, rf2, sched, targets_cash, cost_bps=0.0)
    assert abs(float(sim_c["daily_ret_gross"].loc[dates[2]]) - (0.5 * 0.20 + 0.5 * 0.0002)) < 1e-14


# 6. Synthetic Newey-West 6-Factor OLS Recovery + Tracked OLS / Variance Decomp
def test_newey_west_ols_synthetic_and_tracked() -> None:
    rng = np.random.default_rng(123)
    n = 2000
    dates = pd.bdate_range("2016-01-05", periods=n)
    F_mat = rng.normal(0.0, 0.008, size=(n, len(C.FACTOR_REGRESSORS)))
    rf_arr = np.full(n, 0.0001)
    synth_factors = pd.DataFrame(
        np.column_stack([F_mat, rf_arr]),
        index=dates,
        columns=C.FACTOR_REGRESSORS + ["RF"],
    )

    true_alpha_daily = 0.0001
    true_betas = np.array([1.05, -0.18, 0.25, 0.35, -0.12, 0.14])
    eps = np.zeros(n)
    innov = rng.normal(0.0, 1e-4, size=n)
    for t in range(1, n):
        eps[t] = 0.3 * eps[t - 1] + innov[t]

    r_port = pd.Series(true_alpha_daily + F_mat @ true_betas + eps + rf_arr, index=dates)
    ols = EC.run_factor_ols(r_port, synth_factors)
    assert abs(ols["alpha_daily"] - true_alpha_daily) < 2e-5
    for idx, f in enumerate(C.FACTOR_REGRESSORS):
        assert abs(ols[f"beta_{f}"] - true_betas[idx]) < 5e-3
    assert abs((ols["vc_factors_total"] + ols["vc_idiosyncratic"]) - 1.0) < 1e-12
    assert abs(ols["vc_factors_total"] - ols["r2"]) < 1e-12

    # Tracked attribution & Euler variance decomposition checks
    attr = pd.read_csv(C.PHASE3_OUT / "factor_attribution_all_costs.csv")
    assert set(attr["overlap_start"]) == {"2016-01-05"}
    assert set(attr["overlap_end"]) == {"2026-09-30"}
    assert set(attr["n_obs"]) == {2700}
    assert set(attr["hac_maxlags"]) == {8}

    spy_row = attr[attr["strategy"] == "SPY"].iloc[0]
    assert 0.95 < spy_row["beta_Mkt-RF"] < 1.02
    assert spy_row["r2"] > 0.98
    assert abs(spy_row["alpha_ann"]) < 0.01

    vd = pd.read_csv(C.PHASE3_OUT / "factor_variance_decomp.csv")
    vc_sum = vd[[f"vc_{f}" for f in C.FACTOR_REGRESSORS]].sum(axis=1)
    assert np.max(np.abs(vc_sum - vd["r2"])) < 1e-12
    assert np.max(np.abs((vd["vc_factors_total"] + vd["vc_idiosyncratic"]) - 1.0)) < 1e-12


# 7. Active Attribution OLS Linearity (Strategy - EW <= 1e-10)
def test_active_ols_linearity_vs_ew() -> None:
    attr = pd.read_csv(C.PHASE3_OUT / "factor_attribution_all_costs.csv")
    active = pd.read_csv(C.PHASE3_OUT / "active_factor_attribution_vs_ew.csv")

    a10 = attr[((attr["cost_bps"] == 10) & (attr["strategy"] != "SPY")) | (attr["strategy"] == "SPY")].set_index("strategy")
    ew_row = a10.loc["EW"]

    assert set(active["strategy"]) == {k for k in C.ALL_SERIES_KEYS if k != "EW"}
    assert set(active["n_obs"]) == {2700}
    assert set(active["hac_maxlags"]) == {8}

    for _, row in active.iterrows():
        sk = row["strategy"]
        s_row = a10.loc[sk]
        assert abs(row["alpha_daily"] - (s_row["alpha_daily"] - ew_row["alpha_daily"])) < 1e-10
        assert abs(row["alpha_ann"] - (s_row["alpha_ann"] - ew_row["alpha_ann"])) < 1e-10
        for f in C.FACTOR_REGRESSORS:
            assert abs(row[f"beta_{f}"] - (s_row[f"beta_{f}"] - ew_row[f"beta_{f}"])) < 1e-10


# 8. Analytical Ledoit-Wolf (2008) HAC Sharpe-Ratio Difference Test Sanity
def test_ledoit_wolf_2008_sharpe_test_sanity() -> None:
    rng = np.random.default_rng(7)
    n = 2500
    base = rng.normal(0.0003, 0.01, size=n)

    # Identical series => Delta-SR = 0, HAC SE = 0, z = 0, p = 1.0
    same = EC.ledoit_wolf_sharpe_test(base, base.copy(), maxlags=8)
    assert same["delta_sharpe"] == 0.0
    assert same["hac_se"] == 0.0
    assert same["z_stat"] == 0.0
    assert same["p_value"] == 1.0

    # Synthetic dominant return stream => p < 0.01
    dom = base + 0.0005 + rng.normal(0.0, 0.002, size=n)
    res_dom = EC.ledoit_wolf_sharpe_test(dom, base, maxlags=8)
    assert res_dom["delta_sharpe"] > 0.0
    assert res_dom["hac_se"] > 0.0
    assert res_dom["z_stat"] > 3.0
    assert res_dom["p_value"] < 0.01

    # Exact antisymmetry under argument swap
    res_rev = EC.ledoit_wolf_sharpe_test(base, dom, maxlags=8)
    assert abs(res_dom["delta_sharpe"] + res_rev["delta_sharpe"]) < 1e-14
    assert abs(res_dom["hac_se"] - res_rev["hac_se"]) < 1e-14
    assert abs(res_dom["z_stat"] + res_rev["z_stat"]) < 1e-14
    assert abs(res_dom["p_value"] - res_rev["p_value"]) < 1e-14

    # Tracked output consistency against performance_summary.csv (10 bps full sample)
    st = pd.read_csv(C.PHASE3_OUT / "lw2008_sharpe_tests.csv")
    perf = pd.read_csv(C.PHASE2_OUT / "performance_summary.csv")
    p10 = perf[(perf["cost_bps"] == 10) | (perf["strategy"] == "SPY")].set_index("strategy")
    assert set(st["n_obs"]) == {2737}
    assert set(st["hac_maxlags"]) == {8}
    assert len(st[st["comparison_group"] == "vs_EW"]) == 6
    assert len(st[st["comparison_group"] == "vs_SPY"]) == 6
    for _, r in st.iterrows():
        assert abs(r["sr_1"] - p10.at[r["strategy"], "sharpe"]) < 1e-10
        assert abs(r["sr_2"] - p10.at[r["benchmark"], "sharpe"]) < 1e-10
        assert abs(r["delta_sharpe"] - (r["sr_1"] - r["sr_2"])) < 1e-12
        assert 0.0 <= r["p_value"] <= 1.0


# 9. Budget, Single-Stock Cap, Long-Only & Unlevered Constraints (Tracked)
def test_weight_constraints_all_131_months() -> None:
    wh = pd.read_csv(C.PHASE2_OUT / "target_weights_history.csv")
    assert len(wh) == 131 * len(C.STRATEGY_KEYS)

    stock_mat = wh[C.TICKERS].to_numpy(dtype=np.float64)
    cash_vec = wh["Cash"].to_numpy(dtype=np.float64)

    assert np.min(stock_mat) >= -1e-12
    assert np.min(cash_vec) >= -1e-12
    assert np.max(np.abs((stock_mat.sum(axis=1) + cash_vec) - 1.0)) < 1e-10

    non_cash_mask = wh["strategy"] != "ERC_VolTarget_10pct"
    assert np.max(np.abs(cash_vec[non_cash_mask])) < 1e-12

    vt_risky = stock_mat[wh["strategy"] == "ERC_VolTarget_10pct"].sum(axis=1)
    assert np.all(vt_risky > 0.0) and np.all(vt_risky <= 1.0 + 1e-12)

    for sk in ("GMV_Sample", "GMV_LW"):
        assert np.max(stock_mat[wh["strategy"] == sk]) <= C.GMV_MAX_WEIGHT + 1e-9

    assert np.max(np.abs(stock_mat[wh["strategy"] == "EW"] - 0.02)) < 1e-12


# 10. Cost Sweep Monotonicity & Trailing 37 Held-RF Proxy Dates (Tracked)
def test_cost_sweep_monotonicity_and_rf_proxy_dates() -> None:
    perf = pd.read_csv(C.PHASE2_OUT / "performance_summary.csv")
    for sk in C.STRATEGY_KEYS:
        sub = perf[perf["strategy"] == sk].sort_values("cost_bps")
        assert np.all(np.diff(sub["cagr"].to_numpy()) < 0.0), f"CAGR not strictly decreasing for {sk}"
        assert np.all(np.diff(sub["ending_wealth"].to_numpy()) < 0.0), f"Wealth not strictly decreasing for {sk}"

    ret10 = C.read_timeseries_csv(C.PHASE2_OUT / "daily_returns_10bps.csv")
    proxy = ret10["rf_is_proxy"] == 1
    assert int(proxy.sum()) == 37
    assert proxy[proxy].index[0] == pd.Timestamp("2026-10-01")
    assert proxy[proxy].index[-1] == pd.Timestamp("2026-11-20")
    # Constant carry-forward RF on all 37 lag days equals 2026-09-30 RF
    last_non_proxy_rf = float(ret10.loc[pd.Timestamp("2026-09-30"), "RF"])
    assert np.allclose(ret10.loc[proxy, "RF"].to_numpy(), last_non_proxy_rf, atol=1e-15)


# 11. Crash Stress & Dynamic Vol-Target vs. Static Matched-Cash Control (Tracked)
def test_crash_stress_and_voltarget_control_invariants() -> None:
    crash = pd.read_csv(C.PHASE3_OUT / "crash_stress_tests.csv")
    c10 = crash[crash["eval_cost_bps"] == 10]
    assert set(c10["regime_key"]) == {"COVID_2020", "BEAR_2022", "YEN_CARRY_2024"}
    assert len(c10) == 3 * len(C.ALL_SERIES_KEYS)
    assert np.all(c10["peak_to_trough_dd"] <= 0.0)
    assert np.all(c10["peak_to_trough_dd"] <= c10["cum_return"] + 1e-12)

    for rk in ("COVID_2020", "BEAR_2022"):
        sub = c10[c10["regime_key"] == rk].set_index("strategy")
        assert sub.at["ERC_VolTarget_10pct", "peak_to_trough_dd"] > sub.at["ERC", "peak_to_trough_dd"]

    vt = pd.read_csv(C.PHASE3_OUT / "voltarget_vs_static_cash_control.csv").set_index("strategy")
    assert list(vt.index) == ["ERC_VolTarget_10pct", "ERC_Static_Matched_Cash", "ERC"]
    dyn = vt.loc["ERC_VolTarget_10pct"]
    sta = vt.loc["ERC_Static_Matched_Cash"]
    # Matched exposure within 0.25% (tiny intra-month drift)
    assert abs(dyn["avg_cash_weight"] - sta["avg_cash_weight"]) < 0.0025
    assert abs(dyn["lw2008_delta_sharpe_vs_static"] - (dyn["sharpe"] - sta["sharpe"])) < 1e-10
    assert 0.0 <= dyn["lw2008_p_value"] <= 1.0


# 12. GICS Sector Weights + Cash Conservation Across All 131 Months x 6 Strategies
def test_gics_sector_weights_conservation() -> None:
    sec_m = pd.read_csv(C.PHASE3_OUT / "gics_sector_weights_monthly.csv")
    sec_p = pd.read_csv(C.PHASE3_OUT / "gics_sector_weights_pivot.csv")
    sleeves = list(C.SECTORS.keys()) + ["Cash"]

    assert len(sec_m) == 131 * len(C.STRATEGY_KEYS)
    mat = sec_m[sleeves].to_numpy(dtype=np.float64)
    assert np.min(mat) >= -1e-12
    assert np.max(np.abs(mat.sum(axis=1) - 1.0)) < 1e-10

    assert len(sec_p) == len(sleeves)
    for sk in C.STRATEGY_KEYS:
        assert abs(float(sec_p[f"{sk}_mean"].sum()) - 1.0) < 1e-10
        assert np.all(sec_p[f"{sk}_min"] <= sec_p[f"{sk}_mean"] + 1e-12)
        assert np.all(sec_p[f"{sk}_mean"] <= sec_p[f"{sk}_max"] + 1e-12)


# 13. Excel Workbook (7 Tabs, Live Formulas, Zero Errors) & 5 PNG Chart Contracts
_XL_ERRORS = ("#REF!", "#DIV/0!", "#VALUE!", "#NAME?", "#N/A", "#NUM!", "#NULL!")


def test_excel_and_chart_contracts() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for key, p in EX.CHART_PATHS.items():
        assert p.exists(), f"Missing chart {key}: {p}"
        raw = p.read_bytes()
        assert raw[:8] == b"\x89PNG\r\n\x1a\n", f"Invalid PNG signature in {p.name}"
        assert len(raw) > 50_000, f"Chart {p.name} suspiciously small ({len(raw)} bytes)"
        assert f"outputs/charts/{p.name}" in readme, f"Chart {p.name} not embedded in README.md"

    wb_path = C.EXCEL_REPORT_FILE
    assert wb_path.exists(), f"Missing workbook {wb_path}"
    wb_f = openpyxl.load_workbook(wb_path, data_only=False)
    wb_v = openpyxl.load_workbook(wb_path, data_only=True)
    assert wb_f.sheetnames == EX.EXCEL_TABS

    formula_count = 0
    for sname in EX.EXCEL_TABS:
        ws_f = wb_f[sname]
        ws_v = wb_v[sname]
        assert ws_f.max_row >= 10 and ws_f.max_column >= 5
        for r in range(1, ws_f.max_row + 1):
            for c in range(1, ws_f.max_column + 1):
                vf = ws_f.cell(r, c).value
                vv = ws_v.cell(r, c).value
                for val in (vf, vv):
                    if isinstance(val, str):
                        for err in _XL_ERRORS:
                            assert err not in val, f"Excel error {err} in {sname}!R{r}C{c}: {val}"
                if isinstance(vf, str) and vf.startswith("="):
                    formula_count += 1
                    assert vf.count("(") == vf.count(")"), f"Unbalanced parens in {sname}!R{r}C{c}: {vf}"
                    assert isinstance(vv, (int, float)) and np.isfinite(vv), (
                        f"Formula cell {sname}!R{r}C{c} ({vf}) missing finite cached value: {vv!r}"
                    )

    assert formula_count >= 180, f"Expected substantial live formulas, found {formula_count}"
    for tab in ("Executive_Summary", "Cost_Drag_Sweep", "Factor_Attribution", "Ledoit_Wolf_Diagnostics"):
        assert len(wb_f[tab]._images) >= 1, f"Missing embedded chart on tab {tab}"


# ===========================================================================
# LOCAL-DATA TESTS (require gitignored data/ snapshot; excluded in offline CI)
# ===========================================================================

# 14. Real Rolling-Window Ledoit-Wolf vs. sklearn & Unconstrained GMV FOC
@pytest.mark.local_data
def test_local_data_ledoit_wolf_and_unconstrained_gmv_real(returns_df: pd.DataFrame) -> None:
    schedule = BT.build_rebalance_schedule(returns_df.index)
    for T in (schedule[0][0], schedule[30][0], schedule[50][0], schedule[90][0], schedule[-1][0]):
        for win_len in (252, 63):
            X = returns_df.loc[:T, C.TICKERS].iloc[-win_len:].to_numpy(dtype=np.float64)
            cov_s = BT.sample_covariance(X)
            cov_lw, delta_lw, _ = BT.ledoit_wolf_shrinkage(X)
            sk = LedoitWolf(assume_centered=False).fit(X)
            assert abs(delta_lw - float(sk.shrinkage_)) < 1e-10
            assert np.max(np.abs(cov_lw - sk.covariance_)) < 1e-10

            for cov in (cov_s, cov_lw):
                w = DG.weights_gmv_unconstrained(cov)
                assert abs(float(np.sum(w)) - 1.0) < 1e-12
                g = cov @ w
                lam = float(w @ g)
                assert float(np.max(np.abs(g - lam)) / lam) < 1e-10


# 15. Real Zero-Lookahead Truncation/Perturbation, T+1 Schedule & Determinism
@pytest.mark.local_data
def test_local_data_zero_lookahead_and_t_plus_1_real(returns_df: pd.DataFrame) -> None:
    schedule = BT.build_rebalance_schedule(returns_df.index)
    assert len(schedule) == 131
    assert schedule[0] == (pd.Timestamp("2015-12-31"), pd.Timestamp("2016-01-04"))
    assert schedule[-1] == (pd.Timestamp("2026-10-30"), pd.Timestamp("2026-11-02"))
    for T, E in schedule:
        assert int(returns_df.index.get_loc(E)) == int(returns_df.index.get_loc(T)) + 1

    for T in (schedule[0][0], schedule[49][0], schedule[80][0], schedule[-1][0]):
        base = BT.estimate_weights_as_of(returns_df, T)
        res_trunc = BT.estimate_weights_as_of(returns_df.loc[returns_df.index <= T].copy(), T)
        perturbed = returns_df.copy()
        perturbed.loc[perturbed.index > T, C.TICKERS] = 0.50
        res_pert = BT.estimate_weights_as_of(perturbed, T)
        for sk in C.STRATEGY_KEYS:
            w0, c0 = base["weights"][sk]
            assert np.array_equal(w0, res_trunc["weights"][sk][0]) and c0 == res_trunc["weights"][sk][1]
            assert np.array_equal(w0, res_pert["weights"][sk][0]) and c0 == res_pert["weights"][sk][1]


# 16. Direct ERC Risk-Contribution Recomputation & Held-RF Match vs. Ken French
@pytest.mark.local_data
def test_local_data_erc_parity_and_rf_lag_real(returns_df: pd.DataFrame, factors_df: pd.DataFrame) -> None:
    wh = pd.read_csv(C.PHASE2_OUT / "target_weights_history.csv")
    erc_wh = wh[wh["strategy"] == "ERC"].set_index("decision_date")
    for d_str in ["2015-12-31", "2020-02-28", "2022-09-30", "2026-10-30"]:
        T = pd.Timestamp(d_str)
        R = returns_df.loc[:T, C.TICKERS].iloc[-C.COV_WINDOW:].to_numpy(dtype=np.float64)
        cov = BT.sample_covariance(R)
        w = erc_wh.loc[d_str, C.TICKERS].to_numpy(dtype=np.float64)
        rc = BT.risk_contributions(w, cov)
        assert abs(float(rc.sum()) - 1.0) < 1e-12
        assert np.max(np.abs(rc - 1.0 / 50.0)) < 1e-10

    ret10 = C.read_timeseries_csv(C.PHASE2_OUT / "daily_returns_10bps.csv")
    proxy = ret10["rf_is_proxy"] == 1
    last_pub_rf = float(factors_df.loc[pd.Timestamp("2026-09-30"), "RF"])
    assert np.allclose(ret10.loc[proxy, "RF"].to_numpy(), last_pub_rf, atol=1e-15)


# 17. Phase 1 Cached Snapshot SHA-256 Integrity
@pytest.mark.local_data
def test_local_data_phase1_snapshot_integrity(returns_df: pd.DataFrame, factors_df: pd.DataFrame) -> None:
    prices = C.load_prices()
    assert prices.shape == (2990, 51)
    assert returns_df.shape == (2989, 51)
    assert int(prices.isna().sum().sum()) == 0
    assert int(returns_df.isna().sum().sum()) == 0
    assert int(factors_df.isna().sum().sum()) == 0

    manifest = json.loads((C.PHASE1_OUT / "data_manifest.json").read_text())
    assert manifest["gate_pass"] is True
    for rel_path, info in manifest["files"].items():
        full = ROOT / rel_path
        assert full.exists()
        assert C.sha256_file(full) == info["sha256"], f"SHA-256 mismatch for {rel_path}"

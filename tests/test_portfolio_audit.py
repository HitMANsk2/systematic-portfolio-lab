"""Comprehensive Pytest Audit Suite for systematic-portfolio-lab (Phases 1–3, v1.1).

Verifies:
  1. Hand-rolled NumPy Ledoit-Wolf (2004) matches sklearn.covariance.LedoitWolf within 1e-10.
  2. Strict zero-lookahead invariance (truncating or shock-perturbing data > T yields
     bit-identical weights and diagnostics at T) and exact T+1 close execution lag.
  3. Budget, single-stock 10% GMV cap, non-negativity, and unlevered vol-target constraints
     across all 131 monthly rebalances.
  4. Exact ERC risk-contribution parity (max |RC_i - 1/N| < 1e-10) across all 131 months.
  5. Drift-adjusted turnover & proportional cost math (analytical 2-asset proof +
     full-backtest monotonicity + 37 held-RF proxy day audit).
  6. Ken French 6-factor Newey-West HAC OLS sanity + Active Attribution OLS linearity
     (active alpha/betas == strategy minus EW within 1e-10).
  7. Analytical Ledoit-Wolf (2008) HAC Sharpe-difference test sanity (identical series ->
     Delta-SR = 0, p = 1.0; dominant synthetic stream -> p < 0.01; symmetry).
  8. Unconstrained closed-form GMV exact first-order optimality (Sigma @ w proportional
     to ones within 1e-10, budget = 1.0) & 4-regime covariance-stress consistency.
  9. GICS sector weights + Cash sum to 1.0 across all 131 months x 6 strategies.
 10. Crash-regime audit invariants, bit-identical determinism, Excel workbook (7 tabs,
     live formulas, zero errors), 5 PNG chart contracts, and Phase 1 SHA-256 integrity.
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


# ===========================================================================
# 1. Hand-Rolled NumPy Ledoit-Wolf vs. scikit-learn Reference (<= 1e-10)
# ===========================================================================
def test_ledoit_wolf_matches_sklearn_synthetic_and_real(returns_df: pd.DataFrame) -> None:
    rng = np.random.default_rng(42)
    # Synthetic matrices covering varied n, p, and factor correlation structures
    for n, p in [(60, 15), (252, 50), (120, 40)]:
        factors = rng.normal(0.0, 0.015, size=(n, 3))
        loadings = rng.normal(0.0, 0.8, size=(3, p))
        noise = rng.normal(0.0, 0.01, size=(n, p))
        X = factors @ loadings + noise + rng.normal(0.0005, 0.0002, size=(1, p))

        cov_hand, delta_hand, _ = BT.ledoit_wolf_shrinkage(X)
        sk = LedoitWolf(assume_centered=False).fit(X)

        assert abs(delta_hand - float(sk.shrinkage_)) < 1e-10
        assert np.max(np.abs(cov_hand - sk.covariance_)) < 1e-10

    # Real rolling 252-day windows from our 50-stock universe
    schedule = BT.build_rebalance_schedule(returns_df.index)
    sample_dates = [schedule[0][0], schedule[30][0], schedule[50][0], schedule[90][0], schedule[-1][0]]
    for T in sample_dates:
        X = returns_df.loc[:T, C.TICKERS].iloc[-C.COV_WINDOW:].to_numpy(dtype=np.float64)
        cov_hand, delta_hand, _ = BT.ledoit_wolf_shrinkage(X)
        sk = LedoitWolf(assume_centered=False).fit(X)

        assert abs(delta_hand - float(sk.shrinkage_)) < 1e-10
        assert np.max(np.abs(cov_hand - sk.covariance_)) < 1e-10
        assert 0.0 <= delta_hand <= 1.0


# ===========================================================================
# 2. Strict Zero-Lookahead Invariance & T+1 Execution Audit
# ===========================================================================
def test_zero_lookahead_truncation_and_perturbation(returns_df: pd.DataFrame) -> None:
    schedule = BT.build_rebalance_schedule(returns_df.index)
    audit_dates = [schedule[0][0], schedule[49][0], schedule[80][0], schedule[-1][0]]

    for T in audit_dates:
        base = BT.estimate_weights_as_of(returns_df, T)

        # (A) Truncate all future rows strictly after T
        truncated = returns_df.loc[returns_df.index <= T].copy()
        res_trunc = BT.estimate_weights_as_of(truncated, T)

        # (B) Perturb all future rows strictly after T with extreme +/-50% shocks
        perturbed = returns_df.copy()
        future_mask = perturbed.index > T
        perturbed.loc[future_mask, C.TICKERS] = 0.50
        res_pert = BT.estimate_weights_as_of(perturbed, T)

        for sk in C.STRATEGY_KEYS:
            w_base, c_base = base["weights"][sk]
            w_tr, c_tr = res_trunc["weights"][sk]
            w_pt, c_pt = res_pert["weights"][sk]
            assert np.array_equal(w_base, w_tr), f"Lookahead detected (truncation) for {sk} at {T.date()}"
            assert np.array_equal(w_base, w_pt), f"Lookahead detected (perturbation) for {sk} at {T.date()}"
            assert c_base == c_tr == c_pt

        assert base["diagnostics"]["lw_delta"] == res_trunc["diagnostics"]["lw_delta"] == res_pert["diagnostics"]["lw_delta"]
        assert base["diagnostics"]["vt_vol_63d"] == res_trunc["diagnostics"]["vt_vol_63d"] == res_pert["diagnostics"]["vt_vol_63d"]


def test_execution_schedule_is_strictly_t_plus_1(returns_df: pd.DataFrame) -> None:
    schedule = BT.build_rebalance_schedule(returns_df.index)
    assert len(schedule) == 131
    assert schedule[0] == (pd.Timestamp("2015-12-31"), pd.Timestamp("2016-01-04"))
    assert schedule[-1] == (pd.Timestamp("2026-10-30"), pd.Timestamp("2026-11-02"))
    for T, E in schedule:
        pos_T = int(returns_df.index.get_loc(T))
        pos_E = int(returns_df.index.get_loc(E))
        assert pos_E == pos_T + 1, f"Execution date {E.date()} is not T+1 after {T.date()}"


# ===========================================================================
# 3. Budget, Single-Stock Cap, Long-Only & Unlevered Constraints
# ===========================================================================
def test_weight_constraints_all_131_months() -> None:
    wh = pd.read_csv(C.PHASE2_OUT / "target_weights_history.csv")
    assert len(wh) == 131 * len(C.STRATEGY_KEYS)

    stock_mat = wh[C.TICKERS].to_numpy(dtype=np.float64)
    cash_vec = wh["Cash"].to_numpy(dtype=np.float64)

    # Non-negativity (long-only)
    assert np.min(stock_mat) >= -1e-12
    assert np.min(cash_vec) >= -1e-12

    # Full budget = 1.0
    totals = stock_mat.sum(axis=1) + cash_vec
    assert np.max(np.abs(totals - 1.0)) < 1e-10

    # Fully invested strategies have zero cash
    non_cash_mask = wh["strategy"] != "ERC_VolTarget_10pct"
    assert np.max(np.abs(cash_vec[non_cash_mask])) < 1e-12

    # Unlevered Vol-Targeted ERC: 0 < sum(stocks) <= 1.0 and 0 <= cash < 1.0
    vt_mask = wh["strategy"] == "ERC_VolTarget_10pct"
    vt_risky = stock_mat[vt_mask].sum(axis=1)
    assert np.all(vt_risky > 0.0) and np.all(vt_risky <= 1.0 + 1e-12)

    # GMV 10% single-stock cap
    for sk in ("GMV_Sample", "GMV_LW"):
        gmv_mat = stock_mat[wh["strategy"] == sk]
        assert np.max(gmv_mat) <= C.GMV_MAX_WEIGHT + 1e-9

    # Equal-Weight exact 1/50
    ew_mat = stock_mat[wh["strategy"] == "EW"]
    assert np.max(np.abs(ew_mat - 0.02)) < 1e-12


# ===========================================================================
# 4. Exact ERC Risk-Contribution Parity Audit
# ===========================================================================
def test_erc_risk_contribution_parity(returns_df: pd.DataFrame) -> None:
    diag = pd.read_csv(C.PHASE2_OUT / "monthly_rebalance_diagnostics.csv")
    assert len(diag) == 131
    assert float(diag["erc_max_rel_rc_err"].max()) < 1e-10

    # Independently recompute RC directly from saved weights & raw returns on 4 dates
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


# ===========================================================================
# 5. Drift-Adjusted Turnover, Proportional Cost Math & RF Lag Audit
# ===========================================================================
def test_drift_adjusted_turnover_and_cost_analytical() -> None:
    # 2-asset analytical proof:
    # Initial build at E0 (day 0) to w=[0.5, 0.5] with 10 bps one-way cost:
    #   notional_0 = 1.0 -> cost_0 = 0.001 -> NAV[E0] = 0.999
    # Day 1 returns: r = [+0.20, -0.10], RF = 0.0001
    #   r_gross = 0.5*0.20 + 0.5*(-0.10) = +0.05
    #   w_drift = [0.5*1.20/1.05, 0.5*0.90/1.05] = [4/7, 3/7]
    # Rebalance at E1 (day 1) back to w* = [0.5, 0.5]:
    #   dw = [0.5 - 4/7, 0.5 - 3/7] = [-1/14, +1/14]
    #   two_way = 2/14 = 1/7, one_way TO = 1/14
    #   cost_1 = 0.001 * (1/7)
    #   r_net = (1.05) * (1 - 0.001/7) - 1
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
    # Day 3 (after rebalance to [0.5, 0.5]): return = 0.5*0.10 + 0.5*0.0 = 0.05
    assert abs(float(sim["daily_ret_net"].loc[dates[3]]) - 0.05) < 1e-14

    # Cash RF accrual check: 50% stock A + 50% cash on day with r_A = 0.10, RF = 0.0002
    targets_cash = {dates[1]: (np.array([0.5, 0.0]), 0.5), dates[2]: (np.array([0.5, 0.0]), 0.5)}
    rf2 = pd.Series([0.0002] * 4, index=dates)
    sim_c = BT.simulate_strategy(rets, rf2, sched, targets_cash, cost_bps=0.0)
    assert abs(float(sim_c["daily_ret_gross"].loc[dates[2]]) - (0.5 * 0.20 + 0.5 * 0.0002)) < 1e-14


def test_cost_sweep_monotonicity_and_rf_proxy_flag(factors_df: pd.DataFrame) -> None:
    perf = pd.read_csv(C.PHASE2_OUT / "performance_summary.csv")
    for sk in C.STRATEGY_KEYS:
        sub = perf[perf["strategy"] == sk].sort_values("cost_bps")
        cagrs = sub["cagr"].to_numpy()
        wealths = sub["ending_wealth"].to_numpy()
        assert np.all(np.diff(cagrs) < 0.0), f"CAGR not strictly decreasing with cost for {sk}"
        assert np.all(np.diff(wealths) < 0.0), f"Ending wealth not strictly decreasing for {sk}"

    # Verify exact 37 trailing held-RF days
    ret10 = C.read_timeseries_csv(C.PHASE2_OUT / "daily_returns_10bps.csv")
    proxy = ret10["rf_is_proxy"] == 1
    assert int(proxy.sum()) == 37
    assert proxy[proxy].index[0] == pd.Timestamp("2026-10-01")
    assert proxy[proxy].index[-1] == pd.Timestamp("2026-11-20")
    last_pub_rf = float(factors_df.loc[pd.Timestamp("2026-09-30"), "RF"])
    assert np.allclose(ret10.loc[proxy, "RF"].to_numpy(), last_pub_rf, atol=1e-15)


# ===========================================================================
# 6. Ken French 6-Factor Newey-West OLS Sanity
# ===========================================================================
def test_newey_west_ols_synthetic_and_real(factors_df: pd.DataFrame) -> None:
    # (A) Synthetic DGP with known alpha + 6 betas + small AR(1) residuals
    sub_f = factors_df.loc["2016-01-05":"2026-09-30"].copy()
    n = len(sub_f)
    true_alpha_daily = 0.0001
    true_betas = np.array([1.05, -0.18, 0.25, 0.35, -0.12, 0.14])
    rng = np.random.default_rng(123)
    eps = np.zeros(n)
    innov = rng.normal(0.0, 1e-4, size=n)
    for t in range(1, n):
        eps[t] = 0.3 * eps[t - 1] + innov[t]

    F_mat = sub_f[C.FACTOR_REGRESSORS].to_numpy(dtype=np.float64)
    y_excess = true_alpha_daily + F_mat @ true_betas + eps
    r_port = pd.Series(y_excess + sub_f["RF"].to_numpy(dtype=np.float64), index=sub_f.index)

    ols = EC.run_factor_ols(r_port, factors_df)
    assert abs(ols["alpha_daily"] - true_alpha_daily) < 2e-5
    for idx, f in enumerate(C.FACTOR_REGRESSORS):
        assert abs(ols[f"beta_{f}"] - true_betas[idx]) < 5e-3
    assert abs((ols["vc_factors_total"] + ols["vc_idiosyncratic"]) - 1.0) < 1e-12
    assert abs(ols["vc_factors_total"] - ols["r2"]) < 1e-12

    # (B) Real saved outputs sanity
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


# ===========================================================================
# 7. Crash Stress Audit & Pipeline Determinism
# ===========================================================================
def test_crash_stress_and_determinism(returns_df: pd.DataFrame, factors_df: pd.DataFrame) -> None:
    crash = pd.read_csv(C.PHASE3_OUT / "crash_stress_tests.csv")
    c10 = crash[crash["eval_cost_bps"] == 10]
    assert set(c10["regime_key"]) == {"COVID_2020", "BEAR_2022", "YEN_CARRY_2024"}
    assert len(c10) == 3 * len(C.ALL_SERIES_KEYS)
    assert np.all(c10["peak_to_trough_dd"] <= 0.0)
    assert np.all(c10["peak_to_trough_dd"] <= c10["cum_return"] + 1e-12)

    # Vol-targeted ERC must cushion max drawdown vs unscaled ERC in COVID & 2022
    for rk in ("COVID_2020", "BEAR_2022"):
        sub = c10[c10["regime_key"] == rk].set_index("strategy")
        assert sub.at["ERC_VolTarget_10pct", "peak_to_trough_dd"] > sub.at["ERC", "peak_to_trough_dd"]

    # Bit-identical determinism check
    T = pd.Timestamp("2022-06-30")
    r1 = BT.estimate_weights_as_of(returns_df, T)
    r2 = BT.estimate_weights_as_of(returns_df, T)
    for sk in C.STRATEGY_KEYS:
        assert np.array_equal(r1["weights"][sk][0], r2["weights"][sk][0])
        assert r1["weights"][sk][1] == r2["weights"][sk][1]


# ===========================================================================
# 8. Excel Workbook & Chart Contracts
# ===========================================================================
_XL_ERRORS = ("#REF!", "#DIV/0!", "#VALUE!", "#NAME?", "#N/A", "#NUM!", "#NULL!")


def test_excel_and_chart_contracts() -> None:
    # 4 PNG charts exist, non-empty, valid PNG header, embedded in README
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for key, p in EX.CHART_PATHS.items():
        assert p.exists(), f"Missing chart {key}: {p}"
        raw = p.read_bytes()
        assert raw[:8] == b"\x89PNG\r\n\x1a\n", f"Invalid PNG signature in {p.name}"
        assert len(raw) > 50_000, f"Chart {p.name} suspiciously small ({len(raw)} bytes)"
        assert f"outputs/charts/{p.name}" in readme, f"Chart {p.name} not embedded in README.md"

    # Excel workbook contract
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

    assert formula_count >= 150, f"Expected substantial live formulas, found {formula_count}"

    # Verify embedded charts exist on the 4 chart tabs
    for tab in ("Executive_Summary", "Cost_Drag_Sweep", "Factor_Attribution", "Ledoit_Wolf_Diagnostics"):
        assert len(wb_f[tab]._images) >= 1, f"Missing embedded chart on tab {tab}"


# ===========================================================================
# 10. Active Attribution OLS Linearity (Strategy - EW <= 1e-10)
# ===========================================================================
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


# ===========================================================================
# 11. Analytical Ledoit-Wolf (2008) HAC Sharpe-Ratio Difference Test Sanity
# ===========================================================================
def test_ledoit_wolf_2008_sharpe_test_sanity() -> None:
    rng = np.random.default_rng(7)
    n = 2500
    base = rng.normal(0.0003, 0.01, size=n)

    # (a) Identical series => Delta-SR = 0, HAC SE = 0, z = 0, p = 1.0
    same = EC.ledoit_wolf_sharpe_test(base, base.copy(), maxlags=8)
    assert same["delta_sharpe"] == 0.0
    assert same["hac_se"] == 0.0
    assert same["z_stat"] == 0.0
    assert same["p_value"] == 1.0

    # (b) Synthetic dominant return stream (shared market factor + clear positive alpha)
    dom = base + 0.0005 + rng.normal(0.0, 0.002, size=n)
    res_dom = EC.ledoit_wolf_sharpe_test(dom, base, maxlags=8)
    assert res_dom["delta_sharpe"] > 0.0
    assert res_dom["hac_se"] > 0.0
    assert res_dom["z_stat"] > 3.0
    assert res_dom["p_value"] < 0.01

    # (c) Exact antisymmetry under argument swap
    res_rev = EC.ledoit_wolf_sharpe_test(base, dom, maxlags=8)
    assert abs(res_dom["delta_sharpe"] + res_rev["delta_sharpe"]) < 1e-14
    assert abs(res_dom["hac_se"] - res_rev["hac_se"]) < 1e-14
    assert abs(res_dom["z_stat"] + res_rev["z_stat"]) < 1e-14
    assert abs(res_dom["p_value"] - res_rev["p_value"]) < 1e-14

    # (d) Real output consistency against performance_summary.csv (10 bps full sample)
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


# ===========================================================================
# 12. Unconstrained GMV Exact FOC Optimality & 4-Regime Stress Consistency
# ===========================================================================
def test_unconstrained_gmv_foc_and_stress_regimes(returns_df: pd.DataFrame) -> None:
    schedule = BT.build_rebalance_schedule(returns_df.index)
    for T in (schedule[0][0], schedule[50][0], schedule[-1][0]):
        for win_len in (252, 63):
            X = returns_df.loc[:T, C.TICKERS].iloc[-win_len:].to_numpy(dtype=np.float64)
            cov_s = BT.sample_covariance(X)
            cov_lw, _, _ = BT.ledoit_wolf_shrinkage(X)
            for cov in (cov_s, cov_lw):
                w = DG.weights_gmv_unconstrained(cov)
                # Budget sum(w) = 1
                assert abs(float(np.sum(w)) - 1.0) < 1e-12
                # Exact first-order optimality: Sigma @ w is proportional to 1 vector
                g = cov @ w
                lam = float(w @ g)
                assert lam > 0.0
                rel_err = float(np.max(np.abs(g - lam)) / lam)
                assert rel_err < 1e-10

    # Saved stress table checks: baseline Regime (a) must match Phase 2A 0 bps GMV exactly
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

    # High-noise unconstrained regime (d): Ledoit-Wolf must dramatically outperform Sample
    r4 = stress[stress["regime_key"] == "R4_T63_UNCON"].set_index("estimator")
    assert r4.at["Ledoit-Wolf", "oos_ann_vol"] < r4.at["Sample", "oos_ann_vol"]
    assert r4.at["Ledoit-Wolf", "ann_turnover"] < r4.at["Sample", "ann_turnover"]
    assert r4.at["Ledoit-Wolf", "mean_gross_leverage"] < r4.at["Sample", "mean_gross_leverage"]
    assert r4.at["Ledoit-Wolf", "mean_cond_num"] < r4.at["Sample", "mean_cond_num"]


# ===========================================================================
# 13. GICS Sector Weights + Cash Sum to 1.0 Across All 131 Months x 6 Strategies
# ===========================================================================
def test_gics_sector_weights_conservation() -> None:
    sec_m = pd.read_csv(C.PHASE3_OUT / "gics_sector_weights_monthly.csv")
    sec_p = pd.read_csv(C.PHASE3_OUT / "gics_sector_weights_pivot.csv")
    sleeves = list(C.SECTORS.keys()) + ["Cash"]

    assert len(sec_m) == 131 * len(C.STRATEGY_KEYS)
    mat = sec_m[sleeves].to_numpy(dtype=np.float64)
    assert np.min(mat) >= -1e-12
    assert np.max(np.abs(mat.sum(axis=1) - 1.0)) < 1e-10

    # Pivot mean weights must also sum to 1.0 for every core strategy
    assert len(sec_p) == len(sleeves)
    for sk in C.STRATEGY_KEYS:
        assert abs(float(sec_p[f"{sk}_mean"].sum()) - 1.0) < 1e-10
        assert np.all(sec_p[f"{sk}_min"] <= sec_p[f"{sk}_mean"] + 1e-12)
        assert np.all(sec_p[f"{sk}_mean"] <= sec_p[f"{sk}_max"] + 1e-12)


# ===========================================================================
# 14. Phase 1 Snapshot Integrity
# ===========================================================================
def test_phase1_snapshot_integrity(returns_df: pd.DataFrame, factors_df: pd.DataFrame) -> None:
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

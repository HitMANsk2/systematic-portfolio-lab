"""Phase 2C — Standalone Covariance-Stress Regimes, GICS Sector Allocation &
Dynamic Vol-Targeting vs. Static-Cash Exposure Control Diagnostics.

Preserves all 6 core baseline backtest return series in outputs/phase2/ completely
untouched while running three institutional diagnostics on the exact same 2016–2026
monthly T+1 walk-forward schedule (zero look-ahead, 100% deterministic):

1. Covariance-Stress Diagnostic (Jagannathan & Ma 2003 / Ledoit & Wolf 2004 Proof):
   Compares Sample GMV vs. Hand-Rolled Ledoit-Wolf (2004) GMV across 4 regimes:
     (a) Baseline                  : T = 252d (N/T = 0.20), Long-Only (10% cap)
     (b) High-Noise Long-Only      : T =  63d (N/T = 0.79), Long-Only (10% cap)
     (c) Unconstrained Long-Short  : T = 252d (N/T = 0.20), closed-form no bounds
     (d) High-Noise Long-Short     : T =  63d (N/T = 0.79), closed-form no bounds

2. GICS Sector Allocation Breakdown:
   Computes monthly, mean, min, max, and std GICS sector weights (10 sectors + Cash)
   across all 131 rebalances for all 6 core strategies from target_weights_history.csv.

3. Dynamic Vol-Targeting vs. Static-Cash Exposure Control:
   Compares Vol-Targeted ERC (10%, Unlev.) against a matched-average-exposure static
   blend ((1 - mean_cash) * ERC + mean_cash * RF, rebalanced monthly on the identical
   2016–2026 T+1 schedule at 10 bps) with full-sample metrics, COVID-19 & 2022 crash
   drawdowns, and the analytical Ledoit-Wolf (2008) HAC Sharpe-ratio difference test.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC_DIR))
import common as C  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

log = C.get_logger("phase2_diagnostics")


def _load_local_module(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, SRC_DIR / filename)
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


BT = _load_local_module("run_backtests_mod", "02_run_backtests.py")
EC = _load_local_module("factor_attribution_mod", "03_factor_attribution.py")

STRESS_REGIMES: list[dict] = [
    {
        "key": "R1_T252_LO10",
        "label": "(a) Baseline: T=252, Long-Only (10% Cap)",
        "short_label": "T=252\nLong-Only\n(10% Cap)",
        "window_days": 252,
        "constrained": True,
        "constraint_label": "Long-Only (10% Cap)",
    },
    {
        "key": "R2_T63_LO10",
        "label": "(b) High-Noise: T=63, Long-Only (10% Cap)",
        "short_label": "T=63\nLong-Only\n(10% Cap)",
        "window_days": 63,
        "constrained": True,
        "constraint_label": "Long-Only (10% Cap)",
    },
    {
        "key": "R3_T252_UNCON",
        "label": "(c) Unconstrained L/S: T=252, No Bounds",
        "short_label": "T=252\nUnconstrained\nLong-Short",
        "window_days": 252,
        "constrained": False,
        "constraint_label": "Unconstrained L/S",
    },
    {
        "key": "R4_T63_UNCON",
        "label": "(d) High-Noise L/S: T=63, No Bounds",
        "short_label": "T=63\nUnconstrained\nLong-Short",
        "window_days": 63,
        "constrained": False,
        "constraint_label": "Unconstrained L/S",
    },
]

SECTOR_SLEEVES: list[str] = list(C.SECTORS.keys()) + ["Cash"]


# ===========================================================================
# 1. Closed-Form Unconstrained Global Minimum Variance Solver
# ===========================================================================
def weights_gmv_unconstrained(cov: np.ndarray) -> np.ndarray:
    """Closed-form unconstrained GMV: w = (Sigma^-1 1) / (1' Sigma^-1 1), sum(w) = 1.

    Solves the scaled symmetric linear system directly via np.linalg.solve (no explicit
    matrix inversion) and audits exact first-order optimality Sigma @ w == lambda * 1.
    """
    S = np.asarray(cov, dtype=np.float64)
    S = 0.5 * (S + S.T)
    n = S.shape[0]
    min_eig = float(np.linalg.eigvalsh(S)[0])
    if min_eig <= 0.0:
        raise RuntimeError(f"Unconstrained GMV requires PD covariance; min eig={min_eig:.3e}")

    scale = float(np.trace(S) / n)
    S_scaled = S / scale
    ones = np.ones(n, dtype=np.float64)
    z = np.linalg.solve(S_scaled, ones)
    denom = float(np.sum(z))
    if abs(denom) <= 1e-15:
        raise RuntimeError("Degenerate denominator 1' Sigma^-1 1 in unconstrained GMV")
    w = z / denom

    # Audit exact first-order optimality: Sigma @ w = lam * 1 and sum(w) = 1
    if abs(float(np.sum(w)) - 1.0) > 1e-12:
        raise RuntimeError(f"Unconstrained GMV budget error: {abs(float(np.sum(w)) - 1.0):.3e}")
    g = S @ w
    lam = float(w @ g)
    foc_rel_err = float(np.max(np.abs(g - lam)) / max(abs(lam), 1e-15))
    if foc_rel_err > 1e-10:
        raise RuntimeError(f"Unconstrained GMV FOC violation: rel err {foc_rel_err:.3e}")
    return w


# ===========================================================================
# 2. 4-Regime Covariance-Stress Walk-Forward Diagnostic
# ===========================================================================
def run_covariance_stress_diagnostics(returns_df: pd.DataFrame, factors_df: pd.DataFrame) -> pd.DataFrame:
    """Run Sample vs. Ledoit-Wolf GMV across the 4 stress regimes (gross 0 bps, T+1 close)."""
    schedule = BT.build_rebalance_schedule(returns_df.index)
    rf_aligned = BT.build_aligned_rf(returns_df.index, factors_df)
    stock_rets = returns_df[C.TICKERS]

    e0 = schedule[0][1]
    e0_pos = int(returns_df.index.get_loc(e0))
    oos_dates = returns_df.index[e0_pos + 1:]
    rf_oos = rf_aligned.loc[oos_dates, "RF"]

    n_assets = len(C.TICKERS)
    rows: list[dict] = []

    for reg in STRESS_REGIMES:
        win_len = int(reg["window_days"])
        constrained = bool(reg["constrained"])

        targets: dict[str, dict[pd.Timestamp, tuple[np.ndarray, float]]] = {"Sample": {}, "Ledoit-Wolf": {}}
        gross_lev: dict[str, list[float]] = {"Sample": [], "Ledoit-Wolf": []}
        cond_nums: dict[str, list[float]] = {"Sample": [], "Ledoit-Wolf": []}
        eff_ns: dict[str, list[float]] = {"Sample": [], "Ledoit-Wolf": []}
        lw_deltas: list[float] = []

        for T, E in schedule:
            hist = returns_df.loc[returns_df.index <= T, C.TICKERS]
            win = hist.iloc[-win_len:].to_numpy(dtype=np.float64)

            cov_s = BT.sample_covariance(win)
            cov_lw, delta, _ = BT.ledoit_wolf_shrinkage(win)
            lw_deltas.append(delta)
            cond_nums["Sample"].append(float(np.linalg.cond(cov_s)))
            cond_nums["Ledoit-Wolf"].append(float(np.linalg.cond(cov_lw)))

            if constrained:
                w_s = BT.weights_gmv(cov_s, max_weight=C.GMV_MAX_WEIGHT)
                w_lw = BT.weights_gmv(cov_lw, max_weight=C.GMV_MAX_WEIGHT)
            else:
                w_s = weights_gmv_unconstrained(cov_s)
                w_lw = weights_gmv_unconstrained(cov_lw)

            for est_name, w in (("Sample", w_s), ("Ledoit-Wolf", w_lw)):
                targets[est_name][E] = (w, 0.0)
                gross_lev[est_name].append(float(np.sum(np.abs(w))))
                eff_ns[est_name].append(BT.effective_n(w, 0.0))

        for est_name in ("Sample", "Ledoit-Wolf"):
            sim = BT.simulate_strategy(
                stock_returns=stock_rets,
                rf_series=rf_aligned["RF"],
                schedule=schedule,
                targets_by_exec=targets[est_name],
                cost_bps=0.0,
            )
            ret = sim["daily_ret_gross"]
            nav = sim["nav"]
            if float(ret.min()) <= -1.0:
                raise RuntimeError(f"Bankruptcy encountered in {reg['key']} {est_name}")

            ann_vol = float(ret.std(ddof=1) * np.sqrt(C.TRADING_DAYS))
            cagr = float(nav.iloc[-1] ** (C.TRADING_DAYS / len(ret)) - 1.0)
            excess = ret - rf_oos
            gross_sharpe = float((excess.mean() / excess.std(ddof=1)) * np.sqrt(C.TRADING_DAYS))
            dd_stats = BT.compute_drawdown_stats(nav)

            log_df = pd.DataFrame(sim["rebalance_log"])
            ongoing_to = float(log_df.loc[~log_df["is_initial_build"], "one_way_turnover"].mean())

            rows.append({
                "regime_key": reg["key"],
                "regime_label": reg["label"],
                "short_label": reg["short_label"],
                "window_days": win_len,
                "n_over_t": float(n_assets / win_len),
                "constraint_type": reg["constraint_label"],
                "estimator": est_name,
                "oos_ann_vol": ann_vol,
                "gross_cagr": cagr,
                "gross_sharpe": gross_sharpe,
                "max_dd": float(dd_stats["max_dd"]),
                "ann_turnover": float(12.0 * ongoing_to),
                "mean_gross_leverage": float(np.mean(gross_lev[est_name])),
                "max_gross_leverage": float(np.max(gross_lev[est_name])),
                "mean_eff_n": float(np.mean(eff_ns[est_name])),
                "mean_lw_delta": 0.0 if est_name == "Sample" else float(np.mean(lw_deltas)),
                "mean_cond_num": float(np.mean(cond_nums[est_name])),
                "max_cond_num": float(np.max(cond_nums[est_name])),
            })

    return pd.DataFrame(rows)


# ===========================================================================
# 3. GICS Sector Weights Across All 131 Rebalances
# ===========================================================================
def compute_gics_sector_weights(weight_history_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Aggregate all 131 monthly rebalances x 6 strategies into 10 GICS sectors + Cash."""
    monthly_rows: list[dict] = []
    for _, row in weight_history_df.iterrows():
        m = {
            "decision_date": row["decision_date"],
            "exec_date": row["exec_date"],
            "strategy": row["strategy"],
        }
        total = 0.0
        for sector, tickers in C.SECTORS.items():
            w_sec = float(sum(float(row[t]) for t in tickers))
            m[sector] = w_sec
            total += w_sec
        w_cash = float(row["Cash"])
        m["Cash"] = w_cash
        total += w_cash
        if abs(total - 1.0) > 1e-10:
            raise RuntimeError(f"Sector + Cash sum violation ({total}) for {row['strategy']} on {row['decision_date']}")
        monthly_rows.append(m)

    monthly_df = pd.DataFrame(monthly_rows)

    summary_rows: list[dict] = []
    for sk in C.STRATEGY_KEYS:
        sub = monthly_df[monthly_df["strategy"] == sk]
        for sleeve in SECTOR_SLEEVES:
            s = sub[sleeve]
            summary_rows.append({
                "strategy": sk,
                "label": C.STRATEGY_LABELS[sk],
                "sector": sleeve,
                "n_stocks": len(C.SECTORS[sleeve]) if sleeve in C.SECTORS else 0,
                "mean_weight": float(s.mean()),
                "min_weight": float(s.min()),
                "max_weight": float(s.max()),
                "std_weight": float(s.std(ddof=1)),
            })
    summary_df = pd.DataFrame(summary_rows)

    pivot_rows: list[dict] = []
    for sleeve in SECTOR_SLEEVES:
        prow: dict = {
            "sector": sleeve,
            "n_stocks": len(C.SECTORS[sleeve]) if sleeve in C.SECTORS else 0,
        }
        for sk in C.STRATEGY_KEYS:
            s = monthly_df.loc[monthly_df["strategy"] == sk, sleeve]
            prow[f"{sk}_mean"] = float(s.mean())
            prow[f"{sk}_min"] = float(s.min())
            prow[f"{sk}_max"] = float(s.max())
        pivot_rows.append(prow)
    pivot_df = pd.DataFrame(pivot_rows)
    return monthly_df, summary_df, pivot_df


# ===========================================================================
# 4. Dynamic Vol-Targeting vs. Static Matched-Cash Exposure Control (10 bps)
# ===========================================================================
def _window_dd_and_ret(nav_full: pd.Series, start_str: str, end_str: str) -> tuple[float, float, int | None]:
    start = pd.Timestamp(start_str)
    end = pd.Timestamp(end_str)
    nav_win = nav_full.loc[start:end]
    cum_ret = float(nav_win.iloc[-1] / nav_win.iloc[0] - 1.0)
    run_max = nav_win.cummax()
    dd_win = nav_win / run_max - 1.0
    trough_date = dd_win.idxmin()
    max_dd = float(dd_win.loc[trough_date])
    peak_val = float(run_max.loc[trough_date])
    post = nav_full.loc[trough_date:]
    rec = post[(post.index > trough_date) & (post >= peak_val - 1e-12)]
    rec_days = int(nav_full.index.get_loc(rec.index[0]) - nav_full.index.get_loc(trough_date)) if not rec.empty else None
    return cum_ret, max_dd, rec_days


def run_voltarget_static_cash_control(
    returns_df: pd.DataFrame,
    factors_df: pd.DataFrame,
    weight_history_df: pd.DataFrame,
) -> pd.DataFrame:
    """Compare Dynamic Vol-Targeted ERC (10%, Unlev.) against a Static Matched-Cash ERC
    control ((1 - mean_cash) * ERC + mean_cash * RF, monthly T+1 rebalanced, 10 bps).

    Uses the exact realized mean cash weight of Vol-Targeted ERC from Phase 2A and tests
    the Sharpe-ratio difference via the analytical Ledoit-Wolf (2008) HAC test (maxlags=8).
    """
    ret10 = C.read_timeseries_csv(C.PHASE2_OUT / "daily_returns_10bps.csv")
    nav10 = C.read_timeseries_csv(C.PHASE2_OUT / "daily_nav_10bps.csv")
    cash_df = C.read_timeseries_csv(C.PHASE2_OUT / "daily_cash_weights.csv")
    perf_df = pd.read_csv(C.PHASE2_OUT / "performance_summary.csv")

    mean_cash = float(cash_df["ERC_VolTarget_10pct_cash_weight"].mean())
    risky_scale = 1.0 - mean_cash

    schedule = BT.build_rebalance_schedule(returns_df.index)
    rf_aligned = BT.build_aligned_rf(returns_df.index, factors_df)
    erc_wh = weight_history_df[weight_history_df["strategy"] == "ERC"].set_index("exec_date")

    static_targets: dict[pd.Timestamp, tuple[np.ndarray, float]] = {}
    for _, E in schedule:
        w_erc = erc_wh.loc[E.strftime("%Y-%m-%d"), C.TICKERS].to_numpy(dtype=np.float64)
        static_targets[E] = (risky_scale * w_erc, mean_cash)

    sim_static = BT.simulate_strategy(
        stock_returns=returns_df[C.TICKERS],
        rf_series=rf_aligned["RF"],
        schedule=schedule,
        targets_by_exec=static_targets,
        cost_bps=float(C.BASE_COST_BPS),
    )

    ret_static = sim_static["daily_ret_net"]
    nav_static = sim_static["nav"]
    cash_static = sim_static["daily_cash_wt"]
    log_static = pd.DataFrame(sim_static["rebalance_log"])
    ann_to_static = float(12.0 * log_static.loc[~log_static["is_initial_build"], "one_way_turnover"].mean())

    ret_dyn = ret10["ERC_VolTarget_10pct"]
    nav_dyn = nav10["ERC_VolTarget_10pct"]
    rf_oos = ret10["RF"]

    # Analytical Ledoit-Wolf (2008) HAC Sharpe test: Dynamic Vol-Target ERC minus Static Matched-Cash ERC
    lw_test = EC.ledoit_wolf_sharpe_test(ret_dyn - rf_oos, ret_static - rf_oos, maxlags=8)

    def _summarize(key: str, label: str, nav: pd.Series, ret: pd.Series, avg_cash: float, ann_to: float) -> dict:
        n_days = len(ret)
        cagr = float(nav.iloc[-1] ** (C.TRADING_DAYS / n_days) - 1.0)
        ann_vol = float(ret.std(ddof=1) * np.sqrt(C.TRADING_DAYS))
        ex = ret - rf_oos
        sharpe = float((ex.mean() / ex.std(ddof=1)) * np.sqrt(C.TRADING_DAYS))
        down = np.minimum(ex.to_numpy(dtype=np.float64), 0.0)
        sortino = float((ex.mean() * C.TRADING_DAYS) / (np.sqrt(np.mean(down * down)) * np.sqrt(C.TRADING_DAYS)))
        dd_all = BT.compute_drawdown_stats(nav)
        calmar = float(cagr / abs(dd_all["max_dd"])) if dd_all["max_dd"] < 0.0 else 0.0

        cov_ret, cov_dd, cov_rec = _window_dd_and_ret(nav, "2020-02-19", "2020-03-23")
        b22_ret, b22_dd, b22_rec = _window_dd_and_ret(nav, "2022-01-03", "2022-10-12")
        yen_ret, yen_dd, yen_rec = _window_dd_and_ret(nav, "2024-07-16", "2024-08-05")

        return {
            "strategy": key,
            "label": label,
            "cost_bps": int(C.BASE_COST_BPS),
            "target_static_cash": mean_cash if key == "ERC_Static_Matched_Cash" else np.nan,
            "avg_cash_weight": float(avg_cash),
            "ending_wealth": float(nav.iloc[-1]),
            "cagr": cagr,
            "ann_vol": ann_vol,
            "sharpe": sharpe,
            "sortino": sortino,
            "max_dd": float(dd_all["max_dd"]),
            "calmar": calmar,
            "ann_turnover": float(ann_to),
            "covid_cum_return": cov_ret,
            "covid_max_dd": cov_dd,
            "covid_recovery_days": cov_rec,
            "bear2022_cum_return": b22_ret,
            "bear2022_max_dd": b22_dd,
            "bear2022_recovery_days": b22_rec,
            "yencarry2024_cum_return": yen_ret,
            "yencarry2024_max_dd": yen_dd,
            "yencarry2024_recovery_days": yen_rec,
            "lw2008_delta_sharpe_vs_static": float(lw_test["delta_sharpe"]) if key == "ERC_VolTarget_10pct" else 0.0,
            "lw2008_hac_se": float(lw_test["hac_se"]) if key == "ERC_VolTarget_10pct" else 0.0,
            "lw2008_z_stat": float(lw_test["z_stat"]) if key == "ERC_VolTarget_10pct" else 0.0,
            "lw2008_p_value": float(lw_test["p_value"]) if key == "ERC_VolTarget_10pct" else 1.0,
        }

    p10_vt = perf_df[(perf_df["strategy"] == "ERC_VolTarget_10pct") & (perf_df["cost_bps"] == C.BASE_COST_BPS)].iloc[0]
    p10_erc = perf_df[(perf_df["strategy"] == "ERC") & (perf_df["cost_bps"] == C.BASE_COST_BPS)].iloc[0]

    rows = [
        _summarize("ERC_VolTarget_10pct", "Dynamic Vol-Targeted ERC (10%, Unlev.)",
                   nav_dyn, ret_dyn, mean_cash, float(p10_vt["ann_turnover"])),
        _summarize("ERC_Static_Matched_Cash", f"Static Matched-Cash ERC ({risky_scale:.1%} ERC / {mean_cash:.1%} RF)",
                   nav_static, ret_static, float(cash_static.mean()), ann_to_static),
        _summarize("ERC", "Unscaled ERC (100% Equity Reference)",
                   nav10["ERC"], ret10["ERC"], 0.0, float(p10_erc["ann_turnover"])),
    ]
    return pd.DataFrame(rows)


# ===========================================================================
# 5. Main Runner
# ===========================================================================
def run_diagnostics() -> dict:
    returns_df = C.load_returns()
    factors_df = C.load_factors()
    wh_df = pd.read_csv(C.PHASE2_OUT / "target_weights_history.csv")

    stress_df = run_covariance_stress_diagnostics(returns_df, factors_df)
    sec_monthly_df, sec_summary_df, sec_pivot_df = compute_gics_sector_weights(wh_df)
    vt_ctrl_df = run_voltarget_static_cash_control(returns_df, factors_df, wh_df)

    return {
        "stress_df": stress_df,
        "sec_monthly_df": sec_monthly_df,
        "sec_summary_df": sec_summary_df,
        "sec_pivot_df": sec_pivot_df,
        "vt_ctrl_df": vt_ctrl_df,
    }


def save_outputs(res: dict) -> None:
    out = C.PHASE3_OUT
    out.mkdir(parents=True, exist_ok=True)
    res["stress_df"].to_csv(out / "covariance_stress_regimes.csv", index=False, lineterminator="\n")
    res["sec_monthly_df"].to_csv(out / "gics_sector_weights_monthly.csv", index=False, lineterminator="\n")
    res["sec_summary_df"].to_csv(out / "gics_sector_weights_summary.csv", index=False, lineterminator="\n")
    res["sec_pivot_df"].to_csv(out / "gics_sector_weights_pivot.csv", index=False, lineterminator="\n")
    res["vt_ctrl_df"].to_csv(out / "voltarget_vs_static_cash_control.csv", index=False, lineterminator="\n")
    log.info("Phase 2C diagnostic outputs written to %s", out.relative_to(C.ROOT))


def print_summary(res: dict) -> None:
    stress = res["stress_df"]
    vt = res["vt_ctrl_df"]
    bar = "=" * 124

    print(f"\n{bar}")
    print("4-REGIME COVARIANCE-STRESS DIAGNOSTIC: SAMPLE GMV vs. LEDOIT-WOLF (2004) GMV (2016–2026, Gross 0 bps)")
    print(bar)
    disp = pd.DataFrame({
        "Regime": stress["regime_label"],
        "Est": stress["estimator"],
        "OOS_Vol": stress["oos_ann_vol"].map(lambda x: f"{x:.2%}"),
        "Gross_SR": stress["gross_sharpe"].map(lambda x: f"{x:.2f}"),
        "Ann_TO": stress["ann_turnover"].map(lambda x: f"{x:.1%}"),
        "Mean_Lev": stress["mean_gross_leverage"].map(lambda x: f"{x:.2f}x"),
        "LW_Delta": stress["mean_lw_delta"].map(lambda x: "—" if x == 0.0 else f"{x:.4f}"),
        "Mean_Cond": stress["mean_cond_num"].map(lambda x: f"{x:,.1f}"),
    })
    print(disp.to_string(index=False))

    print(f"\n{bar}")
    print("DYNAMIC VOL-TARGETING vs. STATIC MATCHED-CASH ERC EXPOSURE CONTROL (10 bps, 2016-01-05 .. 2026-11-20)")
    print(bar)
    vdisp = pd.DataFrame({
        "Strategy": vt["label"],
        "Avg_Cash": vt["avg_cash_weight"].map(lambda x: f"{x:.2%}"),
        "CAGR": vt["cagr"].map(lambda x: f"{x:.2%}"),
        "Ann_Vol": vt["ann_vol"].map(lambda x: f"{x:.2%}"),
        "Sharpe": vt["sharpe"].map(lambda x: f"{x:.3f}"),
        "Max_DD": vt["max_dd"].map(lambda x: f"{x:.2%}"),
        "COVID_DD": vt["covid_max_dd"].map(lambda x: f"{x:.2%}"),
        "2022_DD": vt["bear2022_max_dd"].map(lambda x: f"{x:.2%}"),
        "Ann_TO": vt["ann_turnover"].map(lambda x: f"{x:.1%}"),
    })
    print(vdisp.to_string(index=False))
    dyn = vt.iloc[0]
    print(f"\nLedoit-Wolf (2008) HAC Sharpe Test (Dynamic Vol-Target ERC minus Static Matched-Cash ERC, maxlags=8):")
    print(f"  Delta-Sharpe = {dyn['lw2008_delta_sharpe_vs_static']:+.3f} | HAC SE = {dyn['lw2008_hac_se']:.3f} | "
          f"z = {dyn['lw2008_z_stat']:+.2f} | two-sided p = {dyn['lw2008_p_value']:.4f}")
    print(f"{bar}\n")


def main() -> int:
    C.ensure_dirs()
    res = run_diagnostics()
    save_outputs(res)
    print_summary(res)
    return 0


if __name__ == "__main__":
    sys.exit(main())

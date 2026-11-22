"""Phase 2C — Standalone Covariance-Stress Regimes & GICS Sector Allocation Diagnostics.

Preserves all 6 core baseline backtest return series in outputs/phase2/ completely
untouched while running two institutional diagnostics on the exact same 2016–2026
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


def _load_backtest_module():
    spec = importlib.util.spec_from_file_location("run_backtests_mod", SRC_DIR / "02_run_backtests.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


BT = _load_backtest_module()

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
        actual_obs_list: list[int] = []

        for T, E in schedule:
            # Strict zero-lookahead slice <= T
            hist = returns_df.loc[returns_df.index <= T, C.TICKERS]
            win = hist.iloc[-win_len:].to_numpy(dtype=np.float64)
            actual_obs_list.append(win.shape[0])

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

    # Compact pivot: rows = 10 GICS sectors + Cash; columns = mean/min/max per strategy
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
# 4. Main Runner
# ===========================================================================
def run_diagnostics() -> dict:
    returns_df = C.load_returns()
    factors_df = C.load_factors()
    wh_df = pd.read_csv(C.PHASE2_OUT / "target_weights_history.csv")

    stress_df = run_covariance_stress_diagnostics(returns_df, factors_df)
    sec_monthly_df, sec_summary_df, sec_pivot_df = compute_gics_sector_weights(wh_df)

    return {
        "stress_df": stress_df,
        "sec_monthly_df": sec_monthly_df,
        "sec_summary_df": sec_summary_df,
        "sec_pivot_df": sec_pivot_df,
    }


def save_outputs(res: dict) -> None:
    out = C.PHASE3_OUT
    out.mkdir(parents=True, exist_ok=True)
    res["stress_df"].to_csv(out / "covariance_stress_regimes.csv", index=False, lineterminator="\n")
    res["sec_monthly_df"].to_csv(out / "gics_sector_weights_monthly.csv", index=False, lineterminator="\n")
    res["sec_summary_df"].to_csv(out / "gics_sector_weights_summary.csv", index=False, lineterminator="\n")
    res["sec_pivot_df"].to_csv(out / "gics_sector_weights_pivot.csv", index=False, lineterminator="\n")
    log.info("Phase 2C diagnostic outputs written to %s", out.relative_to(C.ROOT))


def print_summary(res: dict) -> None:
    stress = res["stress_df"]
    piv = res["sec_pivot_df"]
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
    print("MEAN GICS SECTOR ALLOCATION ACROSS ALL 131 REBALANCES (2016-01 .. 2026-11)")
    print(bar)
    s_disp = pd.DataFrame({"Sector": piv["sector"], "N": piv["n_stocks"]})
    for sk in C.STRATEGY_KEYS:
        s_disp[sk] = piv[f"{sk}_mean"].map(lambda x: f"{x:.1%}")
    print(s_disp.to_string(index=False))
    print(f"{bar}\n")


def main() -> int:
    C.ensure_dirs()
    res = run_diagnostics()
    save_outputs(res)
    print_summary(res)
    return 0


if __name__ == "__main__":
    sys.exit(main())

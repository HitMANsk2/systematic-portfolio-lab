"""Phase 2B — Ken French 6-Factor Newey-West HAC Attribution & Crash-Regime Audit.

Consumes Phase 2A walk-forward outputs (outputs/phase2/) and Phase 1 QA-gated
Ken French daily factors (data/processed/ff5_mom_daily.csv):
  1. Daily excess-return OLS against Fama-French 5-Factor + Momentum
     (Mkt-RF, SMB, HML, RMW, CMA, Mom) strictly over the exact stock/factor
     overlap window (2016-01-05 .. 2026-09-30; zero held-RF proxy days in OLS),
     using Newey-West HAC standard errors (Bartlett kernel,
     maxlags = floor(4 * (T / 100)^(2/9))).
  2. Exact Euler variance decomposition into factor-explained shares (summing to R^2)
     and idiosyncratic share (1 - R^2).
  3. Crash-regime stress audits for three fixed ex-ante windows (close-to-close):
       - COVID-19 Crash              : 2020-02-19 to 2020-03-23
       - 2022 Rate-Hike Bear Market  : 2022-01-03 to 2022-10-12
       - Aug 2024 Yen-Carry Unwind   : 2024-07-16 to 2024-08-05
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import statsmodels.api as sm  # noqa: E402

log = C.get_logger("phase2_econometrics")


# ===========================================================================
# 1. Daily Excess-Return 6-Factor OLS with Newey-West HAC SEs
# ===========================================================================
def newey_west_maxlags(n_obs: int) -> int:
    """Newey-West (1994) automatic plug-in lag rule: floor(4 * (T / 100)^(2/9))."""
    return int(np.floor(4.0 * (float(n_obs) / 100.0) ** (2.0 / 9.0)))


def run_factor_ols(
    port_ret: pd.Series,
    factors_df: pd.DataFrame,
    factor_cols: list[str] = C.FACTOR_REGRESSORS,
) -> dict:
    """Daily excess-return OLS against Ken French 5F+Mom with Newey-West HAC SEs.

    Aligns strictly on the exact date intersection (excluding any trailing RF-lag days).
    """
    common = port_ret.index.intersection(factors_df.index)
    if len(common) < 30:
        raise ValueError(f"Insufficient overlapping dates for OLS: {len(common)}")

    y = (port_ret.loc[common] - factors_df.loc[common, "RF"]).astype(np.float64)
    F = factors_df.loc[common, factor_cols].astype(np.float64)
    X = sm.add_constant(F, has_constant="add")

    maxlags = newey_west_maxlags(len(common))
    fit = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": maxlags})

    alpha_daily = float(fit.params["const"])
    alpha_se_daily = float(fit.bse["const"])
    alpha_ann = alpha_daily * C.TRADING_DAYS
    alpha_se_ann = alpha_se_daily * C.TRADING_DAYS
    ci = fit.conf_int(alpha=0.05)

    res: dict = {
        "overlap_start": common[0].strftime("%Y-%m-%d"),
        "overlap_end": common[-1].strftime("%Y-%m-%d"),
        "n_obs": int(len(common)),
        "hac_maxlags": int(maxlags),
        "alpha_daily": alpha_daily,
        "alpha_ann": alpha_ann,
        "alpha_se_ann": alpha_se_ann,
        "alpha_ci95_lo_ann": float(ci.loc["const", 0] * C.TRADING_DAYS),
        "alpha_ci95_hi_ann": float(ci.loc["const", 1] * C.TRADING_DAYS),
        "alpha_t": float(fit.tvalues["const"]),
        "alpha_p": float(fit.pvalues["const"]),
        "r2": float(fit.rsquared),
        "adj_r2": float(fit.rsquared_adj),
        "resid_vol_ann": float(np.sqrt(fit.mse_resid * C.TRADING_DAYS)),
    }

    var_y = float(np.var(y.to_numpy(dtype=np.float64), ddof=1))
    vc_total = 0.0
    for f in factor_cols:
        beta = float(fit.params[f])
        res[f"beta_{f}"] = beta
        res[f"se_{f}"] = float(fit.bse[f])
        res[f"t_{f}"] = float(fit.tvalues[f])
        res[f"p_{f}"] = float(fit.pvalues[f])
        comp = beta * F[f].to_numpy(dtype=np.float64)
        vc = float(np.cov(y.to_numpy(dtype=np.float64), comp, ddof=1)[0, 1] / var_y) if var_y > 0 else 0.0
        res[f"vc_{f}"] = vc
        vc_total += vc

    res["vc_factors_total"] = float(vc_total)
    res["vc_idiosyncratic"] = float(1.0 - vc_total)
    return res


# ===========================================================================
# 2. Crash-Regime Stress Audits
# ===========================================================================
def evaluate_crash_regime(
    regime: dict[str, str],
    nav_df: pd.DataFrame,
    ret_df: pd.DataFrame,
    cash_wt: pd.Series,
    cost_bps: int,
) -> list[dict]:
    """Compute crash stress metrics for all 6 strategies + SPY in a fixed window."""
    start = pd.Timestamp(regime["start"])
    end = pd.Timestamp(regime["end"])
    if start not in nav_df.index or end not in nav_df.index:
        raise ValueError(f"Crash window {regime['key']} ({start.date()}..{end.date()}) not in NAV index")

    ret_win_mask = (ret_df.index > start) & (ret_df.index <= end)
    spy_r_win = ret_df.loc[ret_win_mask, C.BENCHMARK]
    spy_cum = float(nav_df.at[end, C.BENCHMARK] / nav_df.at[start, C.BENCHMARK] - 1.0)
    ew_cum = float(nav_df.at[end, "EW"] / nav_df.at[start, "EW"] - 1.0)
    spy_var = float(np.var(spy_r_win.to_numpy(dtype=np.float64), ddof=1))

    rows: list[dict] = []
    for sk in C.ALL_SERIES_KEYS:
        nav_full = nav_df[sk]
        nav_win = nav_full.loc[start:end]
        cum_ret = float(nav_win.iloc[-1] / nav_win.iloc[0] - 1.0)

        run_max = nav_win.cummax()
        dd_win = nav_win / run_max - 1.0
        trough_date = dd_win.idxmin()
        max_dd = float(dd_win.loc[trough_date])
        peak_val = float(run_max.loc[trough_date])
        peak_date = nav_win.loc[:trough_date].idxmax()

        post = nav_full.loc[trough_date:]
        rec = post[(post.index > trough_date) & (post >= peak_val - 1e-12)]
        if max_dd >= 0.0:
            rec_date = trough_date
            rec_days_trough = 0
            rec_days_peak = 0
        elif not rec.empty:
            rec_date = rec.index[0]
            rec_days_trough = int(nav_full.index.get_loc(rec_date) - nav_full.index.get_loc(trough_date))
            rec_days_peak = int(nav_full.index.get_loc(rec_date) - nav_full.index.get_loc(peak_date))
        else:
            rec_date = None
            rec_days_trough = None
            rec_days_peak = None

        r_win = ret_df.loc[ret_win_mask, sk]
        ann_vol = float(r_win.std(ddof=1) * np.sqrt(C.TRADING_DAYS))
        beta_spy = float(np.cov(r_win.to_numpy(dtype=np.float64),
                                spy_r_win.to_numpy(dtype=np.float64), ddof=1)[0, 1] / spy_var)
        avg_cash = float(cash_wt.loc[ret_win_mask].mean()) if sk == "ERC_VolTarget_10pct" else 0.0

        rows.append({
            "regime_key": regime["key"],
            "regime_label": regime["label"],
            "window_start": regime["start"],
            "window_end": regime["end"],
            "n_window_days": int(len(r_win)),
            "cost_bps": int(cost_bps if sk != C.BENCHMARK else 0),
            "strategy": sk,
            "label": C.STRATEGY_LABELS[sk],
            "cum_return": cum_ret,
            "peak_to_trough_dd": max_dd,
            "peak_date": peak_date.strftime("%Y-%m-%d"),
            "trough_date": trough_date.strftime("%Y-%m-%d"),
            "recovery_date": rec_date.strftime("%Y-%m-%d") if rec_date is not None else "Unrecovered",
            "recovery_days_from_trough": rec_days_trough,
            "recovery_days_from_peak": rec_days_peak,
            "window_ann_vol": ann_vol,
            "beta_to_spy": beta_spy,
            "excess_vs_spy": cum_ret - spy_cum,
            "excess_vs_ew": cum_ret - ew_cum,
            "avg_cash_weight": avg_cash,
        })
    return rows


# ===========================================================================
# 3. Main Runner
# ===========================================================================
def run_econometrics() -> dict:
    factors_df = C.load_factors()
    cash_df = C.read_timeseries_csv(C.PHASE2_OUT / "daily_cash_weights.csv")
    cash_wt = cash_df["ERC_VolTarget_10pct_cash_weight"]

    # 1. Factor attribution across all cost tiers + SPY
    attr_rows: list[dict] = []
    for bps in C.COST_BPS_GRID:
        ret_df = C.read_timeseries_csv(C.PHASE2_OUT / f"daily_returns_{bps}bps.csv")
        # Sanity audit: ensure overlap contains zero proxy-RF dates
        common = ret_df.index.intersection(factors_df.index)
        if int(ret_df.loc[common, "rf_is_proxy"].sum()) != 0:
            raise RuntimeError("Proxy RF date leaked into factor OLS overlap window!")

        for sk in C.STRATEGY_KEYS:
            ols = run_factor_ols(ret_df[sk], factors_df)
            attr_rows.append({"strategy": sk, "label": C.STRATEGY_LABELS[sk], "cost_bps": bps, **ols})

    # SPY (0 bps buy-and-hold)
    ret0 = C.read_timeseries_csv(C.PHASE2_OUT / "daily_returns_0bps.csv")
    spy_ols = run_factor_ols(ret0[C.BENCHMARK], factors_df)
    attr_rows.append({"strategy": C.BENCHMARK, "label": C.STRATEGY_LABELS[C.BENCHMARK], "cost_bps": 0, **spy_ols})
    attr_all_df = pd.DataFrame(attr_rows)

    # Clean summary subset (0 bps, 10 bps, SPY)
    attr_summary_df = attr_all_df[
        (attr_all_df["cost_bps"].isin([0, C.BASE_COST_BPS])) | (attr_all_df["strategy"] == C.BENCHMARK)
    ].reset_index(drop=True)

    # Variance decomposition table at 10 bps base case + SPY
    vd_cols = ["strategy", "label", "cost_bps", "r2"] + [f"vc_{f}" for f in C.FACTOR_REGRESSORS] + [
        "vc_factors_total", "vc_idiosyncratic"
    ]
    vd_df = attr_all_df[
        ((attr_all_df["cost_bps"] == C.BASE_COST_BPS) & (attr_all_df["strategy"] != C.BENCHMARK))
        | (attr_all_df["strategy"] == C.BENCHMARK)
    ][vd_cols].reset_index(drop=True)

    # 2. Crash-regime stress audits at 0 bps and 10 bps
    crash_rows: list[dict] = []
    for bps in (0, C.BASE_COST_BPS):
        nav_df = C.read_timeseries_csv(C.PHASE2_OUT / f"daily_nav_{bps}bps.csv")
        ret_df = C.read_timeseries_csv(C.PHASE2_OUT / f"daily_returns_{bps}bps.csv")
        for reg in C.CRASH_REGIMES:
            crash_rows.extend(evaluate_crash_regime(reg, nav_df, ret_df, cash_wt, bps))
    crash_df = pd.DataFrame(crash_rows)
    # Deduplicate SPY across cost sweeps when saving clean base-case views (keep bps tag on sheet)
    # Actually keep both bps=0 and bps=10 blocks cleanly labeled via regime_cost_bps!
    # Wait: let's add explicit `eval_cost_bps` column so SPY appears cleanly in BOTH 0-bps and 10-bps tables.
    eval_tags = []
    for bps in (0, C.BASE_COST_BPS):
        for _ in C.CRASH_REGIMES:
            for _ in C.ALL_SERIES_KEYS:
                eval_tags.append(bps)
    crash_df.insert(5, "eval_cost_bps", eval_tags)

    return {
        "attr_all_df": attr_all_df,
        "attr_summary_df": attr_summary_df,
        "vd_df": vd_df,
        "crash_df": crash_df,
    }


def save_outputs(res: dict) -> None:
    out = C.PHASE3_OUT
    out.mkdir(parents=True, exist_ok=True)
    res["attr_all_df"].to_csv(out / "factor_attribution_all_costs.csv", index=False, lineterminator="\n")
    res["attr_summary_df"].to_csv(out / "factor_attribution_summary.csv", index=False, lineterminator="\n")
    res["vd_df"].to_csv(out / "factor_variance_decomp.csv", index=False, lineterminator="\n")
    res["crash_df"].to_csv(out / "crash_stress_tests.csv", index=False, lineterminator="\n")

    first = res["attr_all_df"].iloc[0]
    meta = {
        "ols_overlap_start": first["overlap_start"],
        "ols_overlap_end": first["overlap_end"],
        "ols_n_obs": int(first["n_obs"]),
        "hac_kernel": "Bartlett (Newey-West)",
        "hac_maxlags": int(first["hac_maxlags"]),
        "proxy_rf_days_in_ols": 0,
        "crash_regimes": C.CRASH_REGIMES,
    }
    C.write_json(meta, out / "econometrics_meta.json")
    log.info("Phase 2B econometric outputs written to %s", out.relative_to(C.ROOT))


def print_summary(res: dict) -> None:
    attr = res["attr_all_df"]
    crash = res["crash_df"]
    bar = "=" * 124
    first = attr.iloc[0]
    print(f"\n{bar}")
    print(f"PHASE 2B — KEN FRENCH 5-FACTOR + MOMENTUM OLS (NEWEY-WEST HAC, maxlags={int(first['hac_maxlags'])}, "
          f"overlap {first['overlap_start']} .. {first['overlap_end']}, N={int(first['n_obs'])})")
    print(bar)
    for bps in (0, C.BASE_COST_BPS):
        sub = attr[(attr["cost_bps"] == bps) | (attr["strategy"] == C.BENCHMARK)].copy()
        rows = []
        for _, r in sub.iterrows():
            rows.append({
                "strategy": r["strategy"],
                "alpha_ann": f"{r['alpha_ann']:+.2%}",
                "alpha_t": f"{r['alpha_t']:+.2f}",
                "alpha_p": f"{r['alpha_p']:.4f}",
                "Mkt-RF": f"{r['beta_Mkt-RF']:+.3f} ({r['t_Mkt-RF']:+.1f})",
                "SMB": f"{r['beta_SMB']:+.3f} ({r['t_SMB']:+.1f})",
                "HML": f"{r['beta_HML']:+.3f} ({r['t_HML']:+.1f})",
                "RMW": f"{r['beta_RMW']:+.3f} ({r['t_RMW']:+.1f})",
                "CMA": f"{r['beta_CMA']:+.3f} ({r['t_CMA']:+.1f})",
                "Mom": f"{r['beta_Mom']:+.3f} ({r['t_Mom']:+.1f})",
                "R2": f"{r['r2']:.4f}",
            })
        print(f"\n--- Factor Attribution ({bps} bps one-way; SPY cost-free) ---")
        print(pd.DataFrame(rows).to_string(index=False))

    print(f"\n{bar}")
    print("CRASH-REGIME STRESS AUDITS (10 bps Base Case; SPY cost-free)")
    print(bar)
    c10 = crash[crash["eval_cost_bps"] == C.BASE_COST_BPS]
    for reg in C.CRASH_REGIMES:
        sub = c10[c10["regime_key"] == reg["key"]].copy()
        disp = pd.DataFrame({
            "strategy": sub["strategy"],
            "cum_ret": sub["cum_return"].map(lambda x: f"{x:+.2%}"),
            "max_dd": sub["peak_to_trough_dd"].map(lambda x: f"{x:+.2%}"),
            "rec_days": sub["recovery_days_from_trough"].map(lambda x: "Unrec." if pd.isna(x) else f"{int(x)}d"),
            "rec_date": sub["recovery_date"],
            "ann_vol": sub["window_ann_vol"].map(lambda x: f"{x:.1%}"),
            "beta_SPY": sub["beta_to_spy"].map(lambda x: f"{x:.2f}"),
            "vs_SPY": sub["excess_vs_spy"].map(lambda x: f"{x:+.2%}"),
            "avg_cash": sub["avg_cash_weight"].map(lambda x: f"{x:.1%}"),
        })
        print(f"\n[{reg['label']}: {reg['start']} .. {reg['end']}]")
        print(disp.to_string(index=False))
    print(f"{bar}\n")


def main() -> int:
    C.ensure_dirs()
    res = run_econometrics()
    save_outputs(res)
    print_summary(res)
    return 0


if __name__ == "__main__":
    sys.exit(main())

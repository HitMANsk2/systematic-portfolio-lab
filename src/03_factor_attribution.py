"""Phase 2B — Ken French 6-Factor Newey-West HAC Attribution, Active Attribution,
Ledoit-Wolf (2008) HAC Sharpe Tests & Crash-Regime Audit.

Consumes Phase 2A walk-forward outputs (outputs/phase2/) and Phase 1 QA-gated
Ken French daily factors (data/processed/ff5_mom_daily.csv):
  1. Daily excess-return OLS against Fama-French 5-Factor + Momentum
     (Mkt-RF, SMB, HML, RMW, CMA, Mom) strictly over the exact stock/factor
     overlap window (2016-01-05 .. 2026-09-30; zero held-RF proxy days in OLS),
     using Newey-West HAC standard errors (Bartlett kernel,
     maxlags = floor(4 * (T / 100)^(2/9)) = 8).
  2. Active Factor Attribution vs. Equal-Weight (1/N): daily OLS of active returns
     (R_strategy - R_EW) at 10 bps base case on the exact overlap window with
     Newey-West HAC SEs (maxlags = 8), canceling first-order universe survivorship
     bias to isolate pure allocation alpha and active factor tilts.
  3. Analytical Ledoit-Wolf (2008) HAC Sharpe-Ratio Difference Test: deterministic
     delta-method HAC test (Bartlett/Newey-West kernel, maxlags = 8; zero random
     bootstrap) comparing full-sample 10 bps excess-return Sharpe ratios against
     Equal-Weight (1/N) and against SPY.
  4. Exact Euler variance decomposition into factor-explained shares (summing to R^2)
     and idiosyncratic share (1 - R^2).
  5. Crash-regime stress audits for three fixed ex-ante windows (close-to-close):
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
from scipy.stats import norm  # noqa: E402
import statsmodels.api as sm  # noqa: E402

log = C.get_logger("phase2_econometrics")


# ===========================================================================
# 1. Daily Excess-Return & Active 6-Factor OLS with Newey-West HAC SEs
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


def run_active_factor_ols(
    port_ret: pd.Series,
    bench_ret: pd.Series,
    factors_df: pd.DataFrame,
    factor_cols: list[str] = C.FACTOR_REGRESSORS,
    maxlags: int | None = None,
) -> dict:
    """Daily active-return OLS (R_strategy - R_bench) against Ken French 6 factors.

    Cancels RF and first-order universe survivorship bias identically by OLS linearity:
      alpha_active = alpha_strategy - alpha_bench
      beta_active  = beta_strategy  - beta_bench
    while delivering sharper Newey-West HAC standard errors on the spread residual.
    """
    common = port_ret.index.intersection(bench_ret.index).intersection(factors_df.index)
    if len(common) < 30:
        raise ValueError(f"Insufficient overlapping dates for active OLS: {len(common)}")

    y = (port_ret.loc[common] - bench_ret.loc[common]).astype(np.float64)
    F = factors_df.loc[common, factor_cols].astype(np.float64)
    X = sm.add_constant(F, has_constant="add")

    lags = newey_west_maxlags(len(common)) if maxlags is None else int(maxlags)
    fit = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": lags})

    alpha_daily = float(fit.params["const"])
    alpha_se_daily = float(fit.bse["const"])
    ci = fit.conf_int(alpha=0.05)

    res: dict = {
        "overlap_start": common[0].strftime("%Y-%m-%d"),
        "overlap_end": common[-1].strftime("%Y-%m-%d"),
        "n_obs": int(len(common)),
        "hac_maxlags": int(lags),
        "active_return_ann": float(y.mean() * C.TRADING_DAYS),
        "active_te_ann": float(y.std(ddof=1) * np.sqrt(C.TRADING_DAYS)),
        "alpha_daily": alpha_daily,
        "alpha_ann": alpha_daily * C.TRADING_DAYS,
        "alpha_se_ann": alpha_se_daily * C.TRADING_DAYS,
        "alpha_ci95_lo_ann": float(ci.loc["const", 0] * C.TRADING_DAYS),
        "alpha_ci95_hi_ann": float(ci.loc["const", 1] * C.TRADING_DAYS),
        "alpha_t": float(fit.tvalues["const"]),
        "alpha_p": float(fit.pvalues["const"]),
        "r2": float(fit.rsquared),
        "adj_r2": float(fit.rsquared_adj),
        "resid_vol_ann": float(np.sqrt(fit.mse_resid * C.TRADING_DAYS)),
    }
    for f in factor_cols:
        res[f"beta_{f}"] = float(fit.params[f])
        res[f"se_{f}"] = float(fit.bse[f])
        res[f"t_{f}"] = float(fit.tvalues[f])
        res[f"p_{f}"] = float(fit.pvalues[f])
    return res


# ===========================================================================
# 2. Analytical Ledoit-Wolf (2008) Delta-Method HAC Sharpe-Difference Test
# ===========================================================================
def ledoit_wolf_sharpe_test(
    excess_ret_1: np.ndarray | pd.Series,
    excess_ret_2: np.ndarray | pd.Series,
    maxlags: int = 8,
    ann_factor: int = C.TRADING_DAYS,
) -> dict:
    """Deterministic Ledoit & Wolf (2008) HAC test for difference of two Sharpe ratios.

    Implements Section 3.1 of Ledoit & Wolf (2008), 'Robust performance hypothesis
    testing with the Sharpe ratio', Journal of Empirical Finance 15(5), 850-859,
    using the Newey-West / Bartlett kernel with fixed lag `maxlags` (no bootstrap,
    100% deterministic).

    Parameters:
        excess_ret_1 : daily excess returns (R_1 - RF) of strategy 1
        excess_ret_2 : daily excess returns (R_2 - RF) of benchmark / strategy 2
        maxlags      : Bartlett/Newey-West kernel truncation lag (default 8)
        ann_factor   : trading days per year for annualization (default 252)

    Returns dict with sr_1, sr_2, delta_sharpe (sr_1 - sr_2), hac_se, z_stat, p_value.
    """
    x = np.asarray(excess_ret_1, dtype=np.float64)
    y = np.asarray(excess_ret_2, dtype=np.float64)
    if x.ndim != 1 or y.ndim != 1 or len(x) != len(y):
        raise ValueError("Inputs must be 1D arrays of equal length")
    T = len(x)
    if T < 10:
        raise ValueError(f"Need >= 10 observations for Sharpe test, got {T}")

    mu1 = float(np.mean(x))
    mu2 = float(np.mean(y))
    g1 = float(np.mean(x * x))
    g2 = float(np.mean(y * y))

    v1 = g1 - mu1 * mu1
    v2 = g2 - mu2 * mu2
    if v1 <= 0.0 or v2 <= 0.0:
        raise ValueError("Excess return series must have strictly positive variance")

    # Match sample ddof=1 Sharpe convention via constant scale sqrt(ann * (T-1)/T);
    # z-stat and p-value are strictly invariant to this positive constant.
    scale = float(np.sqrt(ann_factor * (T - 1.0) / T))
    sr1_daily = mu1 / np.sqrt(v1)
    sr2_daily = mu2 / np.sqrt(v2)
    sr1_ann = scale * sr1_daily
    sr2_ann = scale * sr2_daily
    delta_daily = sr1_daily - sr2_daily
    delta_ann = sr1_ann - sr2_ann

    # Identical-series guard
    if np.array_equal(x, y):
        return {
            "n_obs": int(T),
            "hac_maxlags": int(maxlags),
            "sr_1": float(sr1_ann),
            "sr_2": float(sr2_ann),
            "delta_sharpe": 0.0,
            "hac_se": 0.0,
            "z_stat": 0.0,
            "p_value": 1.0,
        }

    # Gradient of f(mu1, mu2, g1, g2) = mu1/sqrt(g1 - mu1^2) - mu2/sqrt(g2 - mu2^2)
    v1_32 = v1 ** 1.5
    v2_32 = v2 ** 1.5
    grad = np.array([
        g1 / v1_32,
        -g2 / v2_32,
        -0.5 * mu1 / v1_32,
        0.5 * mu2 / v2_32,
    ], dtype=np.float64)

    # Demeaned moment contributions H (T x 4) and projected scalar influence d_t = H_t @ grad
    H = np.column_stack([x - mu1, y - mu2, x * x - g1, y * y - g2])
    d = H @ grad

    # Bartlett / Newey-West long-run variance of d_t:
    #   omega_hat = gamma_0 + 2 * sum_{j=1}^{L} (1 - j/(L+1)) * gamma_j
    L = min(int(maxlags), T - 1)
    omega = float(np.dot(d, d) / T)
    for j in range(1, L + 1):
        w_j = 1.0 - float(j) / float(L + 1)
        gamma_j = float(np.dot(d[j:], d[:-j]) / T)
        omega += 2.0 * w_j * gamma_j

    omega = max(0.0, omega)
    se_daily = float(np.sqrt(omega / T))
    se_ann = scale * se_daily

    if se_daily <= 1e-15:
        if abs(delta_daily) <= 1e-15:
            z_stat, p_val = 0.0, 1.0
        else:
            z_stat = float(np.sign(delta_daily) * np.inf)
            p_val = 0.0
    else:
        z_stat = float(delta_daily / se_daily)
        p_val = float(2.0 * norm.sf(abs(z_stat)))

    return {
        "n_obs": int(T),
        "hac_maxlags": int(L),
        "sr_1": float(sr1_ann),
        "sr_2": float(sr2_ann),
        "delta_sharpe": float(delta_ann),
        "hac_se": float(se_ann),
        "z_stat": float(z_stat),
        "p_value": float(p_val),
    }


# ===========================================================================
# 3. Crash-Regime Stress Audits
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
# 4. Main Runner
# ===========================================================================
def run_econometrics() -> dict:
    factors_df = C.load_factors()
    cash_df = C.read_timeseries_csv(C.PHASE2_OUT / "daily_cash_weights.csv")
    cash_wt = cash_df["ERC_VolTarget_10pct_cash_weight"]

    # 1. Standalone 6-factor attribution across all cost tiers + SPY
    attr_rows: list[dict] = []
    for bps in C.COST_BPS_GRID:
        ret_df = C.read_timeseries_csv(C.PHASE2_OUT / f"daily_returns_{bps}bps.csv")
        common = ret_df.index.intersection(factors_df.index)
        if int(ret_df.loc[common, "rf_is_proxy"].sum()) != 0:
            raise RuntimeError("Proxy RF date leaked into factor OLS overlap window!")

        for sk in C.STRATEGY_KEYS:
            ols = run_factor_ols(ret_df[sk], factors_df)
            attr_rows.append({"strategy": sk, "label": C.STRATEGY_LABELS[sk], "cost_bps": bps, **ols})

    ret0 = C.read_timeseries_csv(C.PHASE2_OUT / "daily_returns_0bps.csv")
    spy_ols = run_factor_ols(ret0[C.BENCHMARK], factors_df)
    attr_rows.append({"strategy": C.BENCHMARK, "label": C.STRATEGY_LABELS[C.BENCHMARK], "cost_bps": 0, **spy_ols})
    attr_all_df = pd.DataFrame(attr_rows)

    attr_summary_df = attr_all_df[
        (attr_all_df["cost_bps"].isin([0, C.BASE_COST_BPS])) | (attr_all_df["strategy"] == C.BENCHMARK)
    ].reset_index(drop=True)

    vd_cols = ["strategy", "label", "cost_bps", "r2"] + [f"vc_{f}" for f in C.FACTOR_REGRESSORS] + [
        "vc_factors_total", "vc_idiosyncratic"
    ]
    vd_df = attr_all_df[
        ((attr_all_df["cost_bps"] == C.BASE_COST_BPS) & (attr_all_df["strategy"] != C.BENCHMARK))
        | (attr_all_df["strategy"] == C.BENCHMARK)
    ][vd_cols].reset_index(drop=True)

    # 2. Active Factor Attribution vs. Equal-Weight (10 bps base case, exact overlap N=2700)
    ret10 = C.read_timeseries_csv(C.PHASE2_OUT / f"daily_returns_{C.BASE_COST_BPS}bps.csv")
    active_rows: list[dict] = []
    for sk in [k for k in C.ALL_SERIES_KEYS if k != "EW"]:
        a_ols = run_active_factor_ols(ret10[sk], ret10["EW"], factors_df, maxlags=8)
        active_rows.append({
            "strategy": sk,
            "label": C.STRATEGY_LABELS[sk],
            "benchmark": "EW",
            "cost_bps": 0 if sk == C.BENCHMARK else C.BASE_COST_BPS,
            **a_ols,
        })
    active_ew_df = pd.DataFrame(active_rows)

    # 3. Analytical Ledoit-Wolf (2008) HAC Sharpe-Ratio Difference Tests
    #    Full OOS sample (2016-01-05 .. 2026-11-20, N=2737, 10 bps base case, maxlags=8)
    rf_full = ret10["RF"]
    sharpe_rows: list[dict] = []
    # (a) vs. Equal-Weight (1/N)
    ex_ew = ret10["EW"] - rf_full
    for sk in [k for k in C.ALL_SERIES_KEYS if k != "EW"]:
        st = ledoit_wolf_sharpe_test(ret10[sk] - rf_full, ex_ew, maxlags=8)
        sharpe_rows.append({
            "comparison_group": "vs_EW",
            "strategy": sk,
            "label": C.STRATEGY_LABELS[sk],
            "benchmark": "EW",
            "benchmark_label": C.STRATEGY_LABELS["EW"],
            "cost_bps": 0 if sk == C.BENCHMARK else C.BASE_COST_BPS,
            "sample_start": ret10.index[0].strftime("%Y-%m-%d"),
            "sample_end": ret10.index[-1].strftime("%Y-%m-%d"),
            **st,
        })
    # (b) vs. SPY Benchmark
    ex_spy = ret10[C.BENCHMARK] - rf_full
    for sk in C.STRATEGY_KEYS:
        st = ledoit_wolf_sharpe_test(ret10[sk] - rf_full, ex_spy, maxlags=8)
        sharpe_rows.append({
            "comparison_group": "vs_SPY",
            "strategy": sk,
            "label": C.STRATEGY_LABELS[sk],
            "benchmark": C.BENCHMARK,
            "benchmark_label": C.STRATEGY_LABELS[C.BENCHMARK],
            "cost_bps": C.BASE_COST_BPS,
            "sample_start": ret10.index[0].strftime("%Y-%m-%d"),
            "sample_end": ret10.index[-1].strftime("%Y-%m-%d"),
            **st,
        })
    sharpe_tests_df = pd.DataFrame(sharpe_rows)

    # 4. Crash-regime stress audits at 0 bps and 10 bps
    crash_rows: list[dict] = []
    for bps in (0, C.BASE_COST_BPS):
        nav_df = C.read_timeseries_csv(C.PHASE2_OUT / f"daily_nav_{bps}bps.csv")
        ret_df = C.read_timeseries_csv(C.PHASE2_OUT / f"daily_returns_{bps}bps.csv")
        for reg in C.CRASH_REGIMES:
            crash_rows.extend(evaluate_crash_regime(reg, nav_df, ret_df, cash_wt, bps))
    crash_df = pd.DataFrame(crash_rows)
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
        "active_ew_df": active_ew_df,
        "sharpe_tests_df": sharpe_tests_df,
        "crash_df": crash_df,
    }


def save_outputs(res: dict) -> None:
    out = C.PHASE3_OUT
    out.mkdir(parents=True, exist_ok=True)
    res["attr_all_df"].to_csv(out / "factor_attribution_all_costs.csv", index=False, lineterminator="\n")
    res["attr_summary_df"].to_csv(out / "factor_attribution_summary.csv", index=False, lineterminator="\n")
    res["vd_df"].to_csv(out / "factor_variance_decomp.csv", index=False, lineterminator="\n")
    res["active_ew_df"].to_csv(out / "active_factor_attribution_vs_ew.csv", index=False, lineterminator="\n")
    res["sharpe_tests_df"].to_csv(out / "lw2008_sharpe_tests.csv", index=False, lineterminator="\n")
    res["crash_df"].to_csv(out / "crash_stress_tests.csv", index=False, lineterminator="\n")

    first = res["attr_all_df"].iloc[0]
    first_st = res["sharpe_tests_df"].iloc[0]
    meta = {
        "ols_overlap_start": first["overlap_start"],
        "ols_overlap_end": first["overlap_end"],
        "ols_n_obs": int(first["n_obs"]),
        "hac_kernel": "Bartlett (Newey-West)",
        "hac_maxlags": int(first["hac_maxlags"]),
        "proxy_rf_days_in_ols": 0,
        "lw2008_sharpe_test": {
            "method": "Analytical Delta-Method HAC (Ledoit & Wolf 2008, Sec. 3.1; deterministic, no bootstrap)",
            "kernel": "Bartlett (Newey-West)",
            "maxlags": int(first_st["hac_maxlags"]),
            "sample_start": first_st["sample_start"],
            "sample_end": first_st["sample_end"],
            "n_obs": int(first_st["n_obs"]),
        },
        "crash_regimes": C.CRASH_REGIMES,
    }
    C.write_json(meta, out / "econometrics_meta.json")
    log.info("Phase 2B econometric outputs written to %s", out.relative_to(C.ROOT))


def print_summary(res: dict) -> None:
    active = res["active_ew_df"]
    st = res["sharpe_tests_df"]
    bar = "=" * 124

    print(f"\n{bar}")
    print("ACTIVE 6-FACTOR ATTRIBUTION vs. EQUAL-WEIGHT (10 bps Base Case; 2016-01-05 .. 2026-09-30, N=2700, NW maxlags=8)")
    print(bar)
    a_rows = []
    for _, r in active.iterrows():
        a_rows.append({
            "strategy": r["strategy"],
            "act_ret": f"{r['active_return_ann']:+.2%}",
            "act_alpha": f"{r['alpha_ann']:+.2%}",
            "alpha_t": f"{r['alpha_t']:+.2f}",
            "alpha_p": f"{r['alpha_p']:.4f}",
            "dMkt": f"{r['beta_Mkt-RF']:+.3f} ({r['t_Mkt-RF']:+.1f})",
            "dSMB": f"{r['beta_SMB']:+.3f} ({r['t_SMB']:+.1f})",
            "dHML": f"{r['beta_HML']:+.3f} ({r['t_HML']:+.1f})",
            "dRMW": f"{r['beta_RMW']:+.3f} ({r['t_RMW']:+.1f})",
            "dCMA": f"{r['beta_CMA']:+.3f} ({r['t_CMA']:+.1f})",
            "dMom": f"{r['beta_Mom']:+.3f} ({r['t_Mom']:+.1f})",
            "R2": f"{r['r2']:.4f}",
        })
    print(pd.DataFrame(a_rows).to_string(index=False))

    print(f"\n{bar}")
    print("LEDOIT-WOLF (2008) ANALYTICAL HAC SHARPE-RATIO DIFFERENCE TESTS (10 bps Full Sample, N=2737, Bartlett maxlags=8)")
    print(bar)
    for grp, title in [("vs_EW", "vs. Equal-Weight (1/N)"), ("vs_SPY", "vs. SPY Benchmark")]:
        sub = st[st["comparison_group"] == grp]
        disp = pd.DataFrame({
            "strategy": sub["strategy"],
            "SR_strat": sub["sr_1"].map(lambda x: f"{x:.3f}"),
            "SR_bench": sub["sr_2"].map(lambda x: f"{x:.3f}"),
            "Delta_SR": sub["delta_sharpe"].map(lambda x: f"{x:+.3f}"),
            "HAC_SE": sub["hac_se"].map(lambda x: f"{x:.3f}"),
            "z_stat": sub["z_stat"].map(lambda x: f"{x:+.2f}"),
            "p_value": sub["p_value"].map(lambda x: f"{x:.4f}"),
        })
        print(f"\n--- {title} ---")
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

"""Phase 2A — Deterministic Portfolio Construction & Walk-Forward Backtest Engine.

Implements 6 long-only systematic portfolio strategies + SPY benchmark with strict
zero-lookahead discipline (SPEC.md §4):
  1. EW                  : Equal-Weight (1/N)
  2. IVP                 : Inverse-Volatility (trailing 252d sample std)
  3. GMV_Sample          : Global Minimum Variance, 252d sample cov, long-only, 10% cap
  4. GMV_LW              : Global Minimum Variance, hand-rolled Ledoit-Wolf (2004), 10% cap
  5. ERC                 : Equal Risk Contribution / Risk Parity (convex log-barrier Newton)
  6. ERC_VolTarget_10pct : Unlevered 10% Vol-Targeted ERC (63d realized vol <= T; cash earns RF)

Walk-forward timing:
  - Decision date T = last NYSE session of month m (strictly using returns <= T).
  - Execution date E = T+1 = first NYSE session of month m+1 (traded at close of E).
  - Day E return accrues to pre-trade drifted weights; new target weights earn returns from E+1.
  - True drift-adjusted monthly turnover & proportional one-way cost sweep: 0, 5, 10, 25 bps.
  - Zero ML, zero LLM, zero randomness.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402  (sets single-thread BLAS before numpy)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

log = C.get_logger("phase2_backtest")


# ===========================================================================
# 1. Pure Deterministic Covariance Estimators & Portfolio Optimizers
# ===========================================================================
def sample_covariance(returns: np.ndarray) -> np.ndarray:
    """Unbiased sample covariance matrix (ddof=1), symmetrized for numerical hygiene."""
    arr = np.asarray(returns, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 2:
        raise ValueError(f"Expected 2D array with >=2 rows, got shape {arr.shape}")
    cov = np.cov(arr, rowvar=False, ddof=1)
    return 0.5 * (cov + cov.T)


def ledoit_wolf_shrinkage(returns: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Hand-rolled NumPy Ledoit & Wolf (2004) shrinkage toward scaled identity mu * I_p.

    Follows Ledoit & Wolf (2004), 'A Well-Conditioned Estimator for Large-Dimensional
    Covariance Matrices', Journal of Multivariate Analysis 88(2), 365-411, using the
    MLE empirical covariance S = (1/n) X_c' X_c (matching sklearn.covariance.LedoitWolf).

    Returns:
        cov_shrunk : (p, p) shrunk covariance matrix (1 - delta) * S + delta * mu * I
        delta      : optimal shrinkage intensity in [0, 1]
        mu         : scalar target tr(S) / p
    """
    X = np.asarray(returns, dtype=np.float64)
    if X.ndim != 2 or X.shape[0] < 2:
        raise ValueError(f"Expected 2D array with >=2 rows, got shape {X.shape}")
    n, p = X.shape
    if p == 1:
        Xc = X - X.mean(axis=0, keepdims=True)
        var = float((Xc.T @ Xc)[0, 0] / n)
        return np.array([[var]], dtype=np.float64), 0.0, var

    Xc = X - np.mean(X, axis=0, keepdims=True)
    S = (Xc.T @ Xc) / float(n)
    S = 0.5 * (S + S.T)

    mu = float(np.trace(S) / p)
    diff = S - mu * np.eye(p, dtype=np.float64)
    d2 = float(np.sum(diff * diff) / p)

    # b^2 = (1 / (p * n^2)) * sum_t ||x_t x_t' - S||_F^2
    #     = (1 / (p * n)) * ( (1/n) * sum_t ||x_t||_2^4 - ||S||_F^2 )
    row_sq_norm = np.sum(Xc * Xc, axis=1)
    sum_norm4 = float(np.sum(row_sq_norm * row_sq_norm))
    s_frob2 = float(np.sum(S * S))
    b2_unclipped = (sum_norm4 / float(n) - s_frob2) / float(p * n)
    b2 = max(0.0, min(b2_unclipped, d2))

    delta = 0.0 if (d2 == 0.0 or b2 == 0.0) else float(b2 / d2)
    cov_shrunk = (1.0 - delta) * S + delta * mu * np.eye(p, dtype=np.float64)
    cov_shrunk = 0.5 * (cov_shrunk + cov_shrunk.T)
    return cov_shrunk, delta, mu


def weights_equal_weight(n_assets: int) -> np.ndarray:
    """Equal-weight (1/N) portfolio."""
    return np.full(n_assets, 1.0 / n_assets, dtype=np.float64)


def weights_inverse_vol(returns: np.ndarray) -> np.ndarray:
    """Inverse-volatility portfolio using sample standard deviation (ddof=1)."""
    vols = np.std(np.asarray(returns, dtype=np.float64), axis=0, ddof=1)
    if np.any(vols <= 0.0) or not np.all(np.isfinite(vols)):
        raise ValueError("Non-positive or non-finite volatility encountered in IVP")
    inv = 1.0 / vols
    return inv / np.sum(inv)


def weights_gmv(cov: np.ndarray, max_weight: float = C.GMV_MAX_WEIGHT) -> np.ndarray:
    """Long-only capped Global Minimum Variance portfolio:
        min 0.5 * w' Sigma w   s.t.  sum(w) = 1,  0 <= w_i <= max_weight.

    Scales Sigma by its average diagonal variance so the Hessian is O(1) across regimes,
    solves via deterministic SLSQP from an equal-weight start, and audits KKT optimality.
    """
    S = np.asarray(cov, dtype=np.float64)
    S = 0.5 * (S + S.T)
    n = S.shape[0]
    if max_weight * n < 1.0 - 1e-12:
        raise ValueError(f"Infeasible cap {max_weight} for {n} assets")

    scale = float(np.trace(S) / n)
    if scale <= 0.0 or not np.isfinite(scale):
        raise ValueError("Covariance matrix has non-positive or non-finite trace")
    S_scaled = S / scale

    x0 = np.full(n, 1.0 / n, dtype=np.float64)
    bounds = [(0.0, float(max_weight))] * n
    constraints = [{
        "type": "eq",
        "fun": lambda w: float(np.sum(w) - 1.0),
        "jac": lambda w: np.ones(n, dtype=np.float64),
    }]

    res = minimize(
        fun=lambda w: 0.5 * float(w @ S_scaled @ w),
        x0=x0,
        jac=lambda w: S_scaled @ w,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-14, "maxiter": 1000},
    )
    if not res.success:
        raise RuntimeError(f"GMV SLSQP failed to converge: {res.message}")

    w = res.x.astype(np.float64)
    if np.min(w) < -1e-9 or np.max(w) > max_weight + 1e-7 or abs(np.sum(w) - 1.0) > 1e-8:
        raise RuntimeError(
            f"GMV constraint violation: min={np.min(w):.3e}, max={np.max(w):.6f}, sum={np.sum(w):.10f}"
        )

    # Clean negligible floating-point dust at bounds without altering optimality.
    w = np.clip(w, 0.0, max_weight)
    # Re-normalize strictly on interior entries if tiny rounding changed sum by ~1e-15
    sum_err = float(np.sum(w) - 1.0)
    if abs(sum_err) > 0.0:
        interior = (w > 1e-12) & (w < max_weight - 1e-12)
        if np.any(interior):
            w[interior] -= sum_err * (w[interior] / np.sum(w[interior]))
        else:
            w = w / np.sum(w)

    # Verify KKT stationarity on interior / active sets
    g = S_scaled @ w
    interior = (w > 1e-7) & (w < max_weight - 1e-7)
    if np.any(interior):
        lam = float(np.median(g[interior]))
        kkt_int = float(np.max(np.abs(g[interior] - lam)))
        kkt_lo = float(np.max(np.maximum(0.0, lam - g[w <= 1e-7]))) if np.any(w <= 1e-7) else 0.0
        kkt_hi = float(np.max(np.maximum(0.0, g[w >= max_weight - 1e-7] - lam))) if np.any(w >= max_weight - 1e-7) else 0.0
        kkt_err = max(kkt_int, kkt_lo, kkt_hi)
        if kkt_err > 1e-5:
            raise RuntimeError(f"GMV KKT optimality check failed: max residual {kkt_err:.3e}")

    return w


def risk_contributions(weights: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """Fractional risk contributions RC_i = w_i * (Sigma w)_i / (w' Sigma w), summing to 1."""
    w = np.asarray(weights, dtype=np.float64)
    S = np.asarray(cov, dtype=np.float64)
    marginal = S @ w
    port_var = float(w @ marginal)
    if port_var <= 0.0:
        raise ValueError("Portfolio variance must be strictly positive")
    return (w * marginal) / port_var


def weights_erc(cov: np.ndarray, tol: float = 1e-12, max_iter: int = 200) -> tuple[np.ndarray, float]:
    """Exact Equal Risk Contribution (Risk Parity) via convex log-barrier Newton method.

    Solves the strictly convex problem (Spinu 2013):
        min_{y > 0}  f(y) = 0.5 * y' S_scaled y - (1/N) * sum_i ln(y_i)
    At the unique global minimum, y_i (S_scaled y)_i = 1/N for all i, so
    w = y / sum(y) satisfies RC_i = 1/N identically.

    Returns:
        w               : (N,) long-only ERC weights summing to 1
        max_rel_rc_err  : max_i |RC_i / (1/N) - 1|
    """
    S = np.asarray(cov, dtype=np.float64)
    S = 0.5 * (S + S.T)
    n = S.shape[0]
    min_eig = float(np.linalg.eigvalsh(S)[0])
    if min_eig <= 0.0:
        raise RuntimeError(f"ERC requires positive-definite covariance; min eigenvalue={min_eig:.3e}")

    scale = float(np.trace(S) / n)
    S_scaled = S / scale
    b = 1.0 / float(n)

    # Deterministic positive starting point: inverse-vol normalized to y' S_scaled y = 1
    inv_vol = 1.0 / np.sqrt(np.diag(S_scaled))
    w0 = inv_vol / np.sum(inv_vol)
    y = w0 / np.sqrt(float(w0 @ S_scaled @ w0))

    def obj(vec: np.ndarray) -> float:
        return 0.5 * float(vec @ S_scaled @ vec) - b * float(np.sum(np.log(vec)))

    max_rel_err = np.inf
    for _ in range(max_iter):
        Sy = S_scaled @ y
        grad = Sy - b / y
        rc = (y * Sy) / float(y @ Sy)
        max_rel_err = float(np.max(np.abs(rc / b - 1.0)))
        if max_rel_err < tol and float(np.linalg.norm(grad, ord=np.inf)) < tol:
            break

        hess = S_scaled + np.diag(b / (y * y))
        step = -np.linalg.solve(hess, grad)

        # Damped backtracking line search preserving y > 0.
        # Near the minimum, delta-f ~ O(||g||^2) falls below float64 epsilon (~1e-16),
        # so accept a step that either satisfies Armijo OR strictly reduces ||grad||_inf.
        f0 = obj(y)
        g0_norm = float(np.linalg.norm(grad, ord=np.inf))
        slope = float(grad @ step)
        alpha = 1.0
        while np.any(y + alpha * step <= 0.0):
            alpha *= 0.5
            if alpha < 1e-16:
                raise RuntimeError("ERC line search could not maintain positivity")
        while alpha >= 1e-16:
            y_cand = y + alpha * step
            g_cand_norm = float(np.linalg.norm(S_scaled @ y_cand - b / y_cand, ord=np.inf))
            if obj(y_cand) <= f0 + 1e-4 * alpha * slope or g_cand_norm < g0_norm:
                y = y_cand
                break
            alpha *= 0.5
        else:
            break

    w = y / np.sum(y)
    rc_final = risk_contributions(w, S)
    max_rel_err = float(np.max(np.abs(rc_final / b - 1.0)))
    if max_rel_err >= 1e-8 or np.min(w) <= 0.0 or abs(np.sum(w) - 1.0) > 1e-10:
        raise RuntimeError(
            f"ERC failed strict parity gate: max_rel_rc_err={max_rel_err:.3e}, min_w={np.min(w):.3e}"
        )
    return w, max_rel_err


def effective_n(risky_weights: np.ndarray, cash_weight: float = 0.0) -> float:
    """Inverse Herfindahl index 1 / sum(w^2) including cash sleeve when present."""
    w = np.asarray(risky_weights, dtype=np.float64)
    denom = float(np.sum(w * w) + cash_weight * cash_weight)
    return 1.0 / denom if denom > 0.0 else 0.0


def compute_rebalance_weights(ret_252: np.ndarray, ret_63: np.ndarray) -> dict:
    """Compute target weights & diagnostics for all 6 strategies from strictly historical arrays."""
    R252 = np.asarray(ret_252, dtype=np.float64)
    R63 = np.asarray(ret_63, dtype=np.float64)
    n_obs_252, n_assets = R252.shape
    if n_obs_252 < C.COV_MIN_OBS:
        raise ValueError(f"Need >= {C.COV_MIN_OBS} obs for covariance window, got {n_obs_252}")
    if R63.shape[0] != C.VOL_TARGET_WINDOW or R63.shape[1] != n_assets:
        raise ValueError(f"Expected 63d window shape ({C.VOL_TARGET_WINDOW}, {n_assets}), got {R63.shape}")

    cov_sample = sample_covariance(R252)
    cov_lw, lw_delta, lw_mu = ledoit_wolf_shrinkage(R252)

    w_ew = weights_equal_weight(n_assets)
    w_ivp = weights_inverse_vol(R252)
    w_gmv_sample = weights_gmv(cov_sample, max_weight=C.GMV_MAX_WEIGHT)
    w_gmv_lw = weights_gmv(cov_lw, max_weight=C.GMV_MAX_WEIGHT)
    w_erc, erc_max_rel_rc_err = weights_erc(cov_sample)

    # S6: Unlevered 10% Vol-Targeted ERC using trailing 63d realized vol of w_erc <= T
    erc_port_63 = R63 @ w_erc
    vt_vol_63d = float(np.std(erc_port_63, ddof=1) * np.sqrt(C.TRADING_DAYS))
    if vt_vol_63d <= 0.0 or not np.isfinite(vt_vol_63d):
        raise RuntimeError(f"Invalid 63d realized vol for ERC vol-target: {vt_vol_63d}")
    vt_scale = float(min(1.0, C.VOL_TARGET / vt_vol_63d))
    w_vt = vt_scale * w_erc
    vt_cash = float(1.0 - vt_scale)

    sample_cond = float(np.linalg.cond(cov_sample))
    lw_cond = float(np.linalg.cond(cov_lw))

    weights = {
        "EW": (w_ew, 0.0),
        "IVP": (w_ivp, 0.0),
        "GMV_Sample": (w_gmv_sample, 0.0),
        "GMV_LW": (w_gmv_lw, 0.0),
        "ERC": (w_erc, 0.0),
        "ERC_VolTarget_10pct": (w_vt, vt_cash),
    }
    diagnostics = {
        "n_obs_252": int(n_obs_252),
        "lw_delta": float(lw_delta),
        "lw_mu_daily": float(lw_mu),
        "lw_mu_ann_vol": float(np.sqrt(lw_mu * C.TRADING_DAYS)),
        "sample_cond": sample_cond,
        "lw_cond": lw_cond,
        "cond_reduction_ratio": float(sample_cond / lw_cond),
        "erc_max_rel_rc_err": float(erc_max_rel_rc_err),
        "vt_vol_63d": vt_vol_63d,
        "vt_scale": vt_scale,
        "vt_cash": vt_cash,
        "gmv_sample_n_cap": int(np.sum(w_gmv_sample >= C.GMV_MAX_WEIGHT - 1e-6)),
        "gmv_lw_n_cap": int(np.sum(w_gmv_lw >= C.GMV_MAX_WEIGHT - 1e-6)),
        "gmv_sample_n_zero": int(np.sum(w_gmv_sample <= 1e-6)),
        "gmv_lw_n_zero": int(np.sum(w_gmv_lw <= 1e-6)),
        "cov_sample": cov_sample,
    }
    for k, (w_r, w_c) in weights.items():
        diagnostics[f"eff_n_{k}"] = effective_n(w_r, w_c)
        w_sum = float(np.sum(w_r))
        w_norm = w_r / w_sum if w_sum > 0.0 else w_r
        diagnostics[f"eq_eff_n_{k}"] = effective_n(w_norm, 0.0)

    return {"weights": weights, "diagnostics": diagnostics}


def estimate_weights_as_of(returns_df: pd.DataFrame, decision_date: pd.Timestamp) -> dict:
    """Zero-lookahead wrapper: strictly slices returns_df <= decision_date before optimizing."""
    hist = returns_df.loc[returns_df.index <= decision_date, C.TICKERS]
    if hist.empty or hist.index[-1] != decision_date:
        raise ValueError(f"Decision date {decision_date.date()} not present in returns_df")
    win_252 = hist.iloc[-C.COV_WINDOW:].to_numpy(dtype=np.float64)
    win_63 = hist.iloc[-C.VOL_TARGET_WINDOW:].to_numpy(dtype=np.float64)
    return compute_rebalance_weights(win_252, win_63)


# ===========================================================================
# 2. Schedule, RF Alignment & Buy-and-Hold Walk-Forward Simulator
# ===========================================================================
def build_rebalance_schedule(return_dates: pd.DatetimeIndex) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Pairs (T, E) where T = month-end session >= 2015-12-31 and E = T+1 execution session."""
    me = C.month_end_sessions(return_dates)
    decision_dates = me[(me >= C.BURN_IN_END) & (me < return_dates[-1])]
    schedule: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    for T in decision_dates:
        pos = return_dates.get_loc(T)
        if not isinstance(pos, (int, np.integer)):
            raise RuntimeError(f"Duplicate date {T}")
        E = return_dates[int(pos) + 1]
        if E <= T:
            raise RuntimeError(f"Execution date {E} must be strictly after decision date {T}")
        schedule.append((T, E))
    return schedule


def build_aligned_rf(return_dates: pd.DatetimeIndex, factors_df: pd.DataFrame) -> pd.DataFrame:
    """Align daily Ken French RF to return dates; carry forward last published RF on lag days."""
    kf_end = factors_df.index.max()
    last_rf = float(factors_df.loc[kf_end, "RF"])
    rf_vals = np.empty(len(return_dates), dtype=np.float64)
    is_proxy = np.zeros(len(return_dates), dtype=bool)
    for idx, d in enumerate(return_dates):
        if d <= kf_end:
            if d not in factors_df.index:
                raise RuntimeError(f"Missing Ken French RF for date {d.date()} <= {kf_end.date()}")
            rf_vals[idx] = float(factors_df.at[d, "RF"])
        else:
            rf_vals[idx] = last_rf
            is_proxy[idx] = True
    return pd.DataFrame({"RF": rf_vals, "rf_is_proxy": is_proxy}, index=return_dates)


def simulate_strategy(
    stock_returns: pd.DataFrame,
    rf_series: pd.Series,
    schedule: list[tuple[pd.Timestamp, pd.Timestamp]],
    targets_by_exec: dict[pd.Timestamp, tuple[np.ndarray, float]],
    cost_bps: float,
) -> dict:
    """Simulate buy-and-hold portfolio with T+1 close execution, exact drift, and cost drag.

    Args:
        stock_returns   : DataFrame (dates x N_stocks), covering at least E_0 .. end
        rf_series       : Series of daily risk-free rates indexed by return dates
        schedule        : list of (T, E) pairs; E_0 is initial build date
        targets_by_exec : dict mapping E -> (w_risky_target, w_cash_target)
        cost_bps        : one-way transaction cost in basis points (applied to equity buys + sells)

    Returns dict with:
        nav             : Series indexed from E_0 .. end (starting NAV before E_0 cost = 1.0)
        daily_ret_net   : Series indexed from E_0+1 .. end (OOS daily net returns)
        daily_ret_gross : Series indexed from E_0+1 .. end (OOS daily gross returns)
        daily_cash_wt   : Series indexed from E_0+1 .. end (active cash weight entering day t)
        rebalance_log   : list of dicts per execution date (turnover, notional, cost, drifted sum)
    """
    c = float(cost_bps) / 10_000.0
    all_dates = stock_returns.index
    e0 = schedule[0][1]
    e0_pos = int(all_dates.get_loc(e0))
    oos_dates = all_dates[e0_pos + 1:]

    R_oos = stock_returns.loc[oos_dates].to_numpy(dtype=np.float64)
    rf_oos = rf_series.loc[oos_dates].to_numpy(dtype=np.float64)

    # Initial build at close of E_0 from 100% cash (NAV = 1.0 -> 1.0 - cost_0)
    w_init, cash_init = targets_by_exec[e0]
    notional_0 = float(np.sum(np.abs(w_init)))  # buying w_init from 0
    to_0 = 0.5 * notional_0
    cost_0 = c * notional_0
    nav_e0 = 1.0 - cost_0

    rebal_log: list[dict] = [{
        "decision_date": schedule[0][0],
        "exec_date": e0,
        "is_initial_build": True,
        "one_way_turnover": to_0,
        "two_way_notional": notional_0,
        "cost_frac": cost_0,
        "pre_trade_cash_drift": 1.0,
        "post_trade_cash": float(cash_init),
    }]

    exec_to_decision = {E: T for T, E in schedule[1:]}
    w_curr = w_init.copy()
    cash_curr = float(cash_init)
    nav_curr = nav_e0

    n_oos = len(oos_dates)
    nav_arr = np.empty(n_oos + 1, dtype=np.float64)
    nav_arr[0] = nav_e0
    ret_net_arr = np.empty(n_oos, dtype=np.float64)
    ret_gross_arr = np.empty(n_oos, dtype=np.float64)
    cash_wt_arr = np.empty(n_oos, dtype=np.float64)

    for i, d in enumerate(oos_dates):
        r_vec = R_oos[i]
        rf_t = rf_oos[i]
        cash_wt_arr[i] = cash_curr

        r_gross = float(w_curr @ r_vec + cash_curr * rf_t)
        ret_gross_arr[i] = r_gross

        denom = 1.0 + r_gross
        w_drift = (w_curr * (1.0 + r_vec)) / denom
        cash_drift = (cash_curr * (1.0 + rf_t)) / denom

        if d in targets_by_exec:
            w_tgt, cash_tgt = targets_by_exec[d]
            dw = w_tgt - w_drift
            two_way = float(np.sum(np.abs(dw)))
            one_way = 0.5 * two_way
            cost_t = c * two_way
            r_net = (1.0 + r_gross) * (1.0 - cost_t) - 1.0

            rebal_log.append({
                "decision_date": exec_to_decision[d],
                "exec_date": d,
                "is_initial_build": False,
                "one_way_turnover": one_way,
                "two_way_notional": two_way,
                "cost_frac": cost_t,
                "pre_trade_cash_drift": float(cash_drift),
                "post_trade_cash": float(cash_tgt),
            })
            w_curr = w_tgt.copy()
            cash_curr = float(cash_tgt)
        else:
            r_net = r_gross
            w_curr = w_drift
            cash_curr = cash_drift

        ret_net_arr[i] = r_net
        nav_curr = nav_curr * (1.0 + r_net)
        nav_arr[i + 1] = nav_curr

    nav_index = all_dates[e0_pos:]
    return {
        "nav": pd.Series(nav_arr, index=nav_index, dtype=np.float64),
        "daily_ret_net": pd.Series(ret_net_arr, index=oos_dates, dtype=np.float64),
        "daily_ret_gross": pd.Series(ret_gross_arr, index=oos_dates, dtype=np.float64),
        "daily_cash_wt": pd.Series(cash_wt_arr, index=oos_dates, dtype=np.float64),
        "rebalance_log": rebal_log,
    }


# ===========================================================================
# 3. Full-Sample Performance Metrics
# ===========================================================================
def compute_drawdown_stats(nav: pd.Series) -> dict:
    """Compute max drawdown, peak/trough/recovery dates and duration from NAV series.

    Running peak starts at max(1.0, nav[0]) so initial build costs are reflected accurately.
    """
    running_peak = np.maximum(1.0, nav.cummax())
    dd = nav / running_peak - 1.0
    trough_date = dd.idxmin()
    max_dd = float(dd.loc[trough_date])

    pre = nav.loc[:trough_date]
    peak_val = float(running_peak.loc[trough_date])
    if peak_val <= float(pre.max()) + 1e-15:
        peak_date = pre.idxmax()
    else:
        peak_date = nav.index[0]

    post = nav.loc[trough_date:]
    recovered = post[post >= peak_val - 1e-12]
    # Exclude trough_date itself if max_dd < 0
    recovered = recovered[recovered.index > trough_date] if max_dd < 0.0 else recovered
    if not recovered.empty:
        rec_date = recovered.index[0]
        rec_days_from_trough = int(nav.index.get_loc(rec_date) - nav.index.get_loc(trough_date))
        dd_duration_days = int(nav.index.get_loc(rec_date) - nav.index.get_loc(peak_date))
    else:
        rec_date = None
        rec_days_from_trough = None
        dd_duration_days = int(len(nav) - 1 - nav.index.get_loc(peak_date))

    return {
        "max_dd": max_dd,
        "peak_date": peak_date,
        "trough_date": trough_date,
        "recovery_date": rec_date,
        "recovery_days_from_trough": rec_days_from_trough,
        "max_dd_duration_days": dd_duration_days,
    }


def compute_performance_metrics(
    strategy_key: str,
    cost_bps: int,
    nav: pd.Series,
    daily_ret: pd.Series,
    rf_oos: pd.Series,
    spy_ret: pd.Series,
    cagr_0bps: float,
    avg_monthly_to: float,
    avg_eff_n: float,
    avg_eq_eff_n: float,
    avg_cash_wt: float,
) -> dict:
    """Compute institutional OOS performance metrics."""
    n_days = len(daily_ret)
    total_ret = float(nav.iloc[-1] - 1.0)
    cagr = float(nav.iloc[-1] ** (C.TRADING_DAYS / n_days) - 1.0)
    ann_vol = float(daily_ret.std(ddof=1) * np.sqrt(C.TRADING_DAYS))

    excess = daily_ret - rf_oos
    ex_mean = float(excess.mean())
    ex_std = float(excess.std(ddof=1))
    sharpe = float((ex_mean / ex_std) * np.sqrt(C.TRADING_DAYS)) if ex_std > 0.0 else 0.0

    downside = np.minimum(excess.to_numpy(dtype=np.float64), 0.0)
    downside_dev = float(np.sqrt(np.mean(downside * downside)) * np.sqrt(C.TRADING_DAYS))
    sortino = float((ex_mean * C.TRADING_DAYS) / downside_dev) if downside_dev > 0.0 else 0.0

    dd_stats = compute_drawdown_stats(nav)
    calmar = float(cagr / abs(dd_stats["max_dd"])) if dd_stats["max_dd"] < 0.0 else 0.0

    active = daily_ret - spy_ret
    te = float(active.std(ddof=1) * np.sqrt(C.TRADING_DAYS))
    ir = float((active.mean() * C.TRADING_DAYS) / te) if te > 0.0 else 0.0

    spy_var = float(np.var(spy_ret.to_numpy(dtype=np.float64), ddof=1))
    beta_spy = float(np.cov(daily_ret.to_numpy(dtype=np.float64),
                            spy_ret.to_numpy(dtype=np.float64), ddof=1)[0, 1] / spy_var)

    # Monthly hit rate vs SPY
    m_port = (1.0 + daily_ret).resample("ME").prod() - 1.0
    m_spy = (1.0 + spy_ret).resample("ME").prod() - 1.0
    hit_rate_spy = float(np.mean(m_port > m_spy)) if strategy_key != C.BENCHMARK else np.nan

    return {
        "strategy": strategy_key,
        "label": C.STRATEGY_LABELS[strategy_key],
        "cost_bps": int(cost_bps),
        "oos_start": daily_ret.index[0].strftime("%Y-%m-%d"),
        "oos_end": daily_ret.index[-1].strftime("%Y-%m-%d"),
        "n_oos_days": int(n_days),
        "total_return": total_ret,
        "ending_wealth": float(nav.iloc[-1]),
        "cagr": cagr,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
        "sortino": sortino,
        "max_dd": dd_stats["max_dd"],
        "calmar": calmar,
        "max_dd_peak": dd_stats["peak_date"].strftime("%Y-%m-%d"),
        "max_dd_trough": dd_stats["trough_date"].strftime("%Y-%m-%d"),
        "max_dd_recovery": dd_stats["recovery_date"].strftime("%Y-%m-%d") if dd_stats["recovery_date"] is not None else "Unrecovered",
        "max_dd_duration_days": int(dd_stats["max_dd_duration_days"]),
        "avg_monthly_turnover": float(avg_monthly_to),
        "ann_turnover": float(12.0 * avg_monthly_to),
        "ann_cost_drag": float(cagr_0bps - cagr),
        "ann_cost_drag_bps": float((cagr_0bps - cagr) * 10_000.0),
        "avg_effective_n": float(avg_eff_n),
        "avg_equity_effective_n": float(avg_eq_eff_n),
        "avg_cash_weight": float(avg_cash_wt),
        "beta_vs_spy": beta_spy,
        "tracking_error_vs_spy": te,
        "info_ratio_vs_spy": ir,
        "monthly_hit_rate_vs_spy": hit_rate_spy,
    }


# ===========================================================================
# 4. Main Pipeline Runner
# ===========================================================================
def run_full_backtest(returns_df: pd.DataFrame, factors_df: pd.DataFrame) -> dict:
    """Execute the full walk-forward backtest across all 6 strategies and 4 cost levels."""
    schedule = build_rebalance_schedule(returns_df.index)
    rf_aligned = build_aligned_rf(returns_df.index, factors_df)

    log.info("Walk-forward schedule: %d monthly rebalances (%s -> %s to %s -> %s)",
             len(schedule),
             schedule[0][0].date(), schedule[0][1].date(),
             schedule[-1][0].date(), schedule[-1][1].date())

    targets_by_strategy: dict[str, dict[pd.Timestamp, tuple[np.ndarray, float]]] = {
        k: {} for k in C.STRATEGY_KEYS
    }
    diag_rows: list[dict] = []
    weight_history_rows: list[dict] = []
    latest_cov_sample: np.ndarray | None = None
    latest_erc_w: np.ndarray | None = None

    for idx_m, (T, E) in enumerate(schedule):
        out = estimate_weights_as_of(returns_df, T)
        diag = out["diagnostics"]
        row = {
            "decision_date": T.strftime("%Y-%m-%d"),
            "exec_date": E.strftime("%Y-%m-%d"),
            "is_initial_build": idx_m == 0,
        }
        for key, val in diag.items():
            if key != "cov_sample":
                row[key] = val
        diag_rows.append(row)

        for sk in C.STRATEGY_KEYS:
            w_r, w_c = out["weights"][sk]
            targets_by_strategy[sk][E] = (w_r, w_c)
            wrow = {
                "decision_date": T.strftime("%Y-%m-%d"),
                "exec_date": E.strftime("%Y-%m-%d"),
                "strategy": sk,
                "Cash": float(w_c),
            }
            for t_idx, ticker in enumerate(C.TICKERS):
                wrow[ticker] = float(w_r[t_idx])
            weight_history_rows.append(wrow)

        if idx_m == len(schedule) - 1:
            latest_cov_sample = diag["cov_sample"]
            latest_erc_w = out["weights"]["ERC"][0]

    # Simulate across all cost levels
    stock_rets = returns_df[C.TICKERS]
    e0 = schedule[0][1]
    e0_pos = int(returns_df.index.get_loc(e0))
    oos_dates = returns_df.index[e0_pos + 1:]
    nav_dates = returns_df.index[e0_pos:]

    spy_oos_ret = returns_df.loc[oos_dates, C.BENCHMARK]
    spy_nav = pd.Series(
        np.concatenate([[1.0], np.cumprod(1.0 + spy_oos_ret.to_numpy(dtype=np.float64))]),
        index=nav_dates,
        name=C.BENCHMARK,
    )
    rf_oos = rf_aligned.loc[oos_dates, "RF"]
    rf_proxy_oos = rf_aligned.loc[oos_dates, "rf_is_proxy"]

    diag_df = pd.DataFrame(diag_rows)
    sim_results: dict[int, dict[str, dict]] = {}
    turnover_recorded = False

    for bps in C.COST_BPS_GRID:
        sim_results[bps] = {}
        for sk in C.STRATEGY_KEYS:
            res = simulate_strategy(
                stock_returns=stock_rets,
                rf_series=rf_aligned["RF"],
                schedule=schedule,
                targets_by_exec=targets_by_strategy[sk],
                cost_bps=bps,
            )
            sim_results[bps][sk] = res
            if not turnover_recorded:
                log_df = pd.DataFrame(res["rebalance_log"])
                diag_df[f"to_{sk}"] = log_df["one_way_turnover"].to_numpy(dtype=np.float64)
                diag_df[f"notional_{sk}"] = log_df["two_way_notional"].to_numpy(dtype=np.float64)
        turnover_recorded = True

    # Build performance summary across full strategy x cost grid + SPY
    ongoing_mask = ~diag_df["is_initial_build"]
    cagr_gross_map: dict[str, float] = {}
    for sk in C.STRATEGY_KEYS:
        nav0 = sim_results[0][sk]["nav"]
        cagr_gross_map[sk] = float(nav0.iloc[-1] ** (C.TRADING_DAYS / len(oos_dates)) - 1.0)

    perf_rows: list[dict] = []
    for bps in C.COST_BPS_GRID:
        for sk in C.STRATEGY_KEYS:
            res = sim_results[bps][sk]
            avg_m_to = float(diag_df.loc[ongoing_mask, f"to_{sk}"].mean())
            avg_eff = float(diag_df[f"eff_n_{sk}"].mean())
            avg_eq_eff = float(diag_df[f"eq_eff_n_{sk}"].mean())
            avg_cash = float(res["daily_cash_wt"].mean())
            perf_rows.append(compute_performance_metrics(
                strategy_key=sk,
                cost_bps=bps,
                nav=res["nav"],
                daily_ret=res["daily_ret_net"],
                rf_oos=rf_oos,
                spy_ret=spy_oos_ret,
                cagr_0bps=cagr_gross_map[sk],
                avg_monthly_to=avg_m_to,
                avg_eff_n=avg_eff,
                avg_eq_eff_n=avg_eq_eff,
                avg_cash_wt=avg_cash,
            ))

    # Add SPY benchmark row (cost-free buy-and-hold)
    spy_cagr = float(spy_nav.iloc[-1] ** (C.TRADING_DAYS / len(oos_dates)) - 1.0)
    perf_rows.append(compute_performance_metrics(
        strategy_key=C.BENCHMARK,
        cost_bps=0,
        nav=spy_nav,
        daily_ret=spy_oos_ret,
        rf_oos=rf_oos,
        spy_ret=spy_oos_ret,
        cagr_0bps=spy_cagr,
        avg_monthly_to=0.0,
        avg_eff_n=np.nan,
        avg_eq_eff_n=np.nan,
        avg_cash_wt=0.0,
    ))

    # Latest weights table & latest ERC risk contributions
    last_T, last_E = schedule[-1]
    latest_rows = []
    for i, ticker in enumerate(C.TICKERS):
        r = {"Ticker": ticker, "Sector": C.TICKER_SECTOR[ticker]}
        for sk in C.STRATEGY_KEYS:
            r[sk] = float(targets_by_strategy[sk][last_E][0][i])
        latest_rows.append(r)
    cash_row = {"Ticker": "Cash", "Sector": "Cash / T-Bill (Ken French RF)"}
    for sk in C.STRATEGY_KEYS:
        cash_row[sk] = float(targets_by_strategy[sk][last_E][1])
    latest_rows.append(cash_row)
    latest_weights_df = pd.DataFrame(latest_rows)

    assert latest_cov_sample is not None and latest_erc_w is not None
    rc_latest = risk_contributions(latest_erc_w, latest_cov_sample)
    port_vol_ann = float(np.sqrt(latest_erc_w @ latest_cov_sample @ latest_erc_w) * np.sqrt(C.TRADING_DAYS))
    mrc_ann = ((latest_cov_sample @ latest_erc_w) / np.sqrt(latest_erc_w @ latest_cov_sample @ latest_erc_w)) * np.sqrt(C.TRADING_DAYS)
    erc_rc_df = pd.DataFrame({
        "Ticker": C.TICKERS,
        "Sector": [C.TICKER_SECTOR[t] for t in C.TICKERS],
        "ERC_Weight": latest_erc_w,
        "Marginal_Risk_Contrib_Ann": mrc_ann,
        "Component_Risk_Contrib_Ann": latest_erc_w * mrc_ann,
        "Risk_Share": rc_latest,
        "Target_Risk_Share": 1.0 / len(C.TICKERS),
        "Abs_Error_vs_Target": np.abs(rc_latest - 1.0 / len(C.TICKERS)),
    })

    return {
        "schedule": schedule,
        "oos_dates": oos_dates,
        "nav_dates": nav_dates,
        "rf_aligned": rf_aligned,
        "rf_oos": rf_oos,
        "rf_proxy_oos": rf_proxy_oos,
        "spy_nav": spy_nav,
        "spy_oos_ret": spy_oos_ret,
        "sim_results": sim_results,
        "diag_df": diag_df,
        "weight_history_df": pd.DataFrame(weight_history_rows),
        "latest_weights_df": latest_weights_df,
        "erc_rc_df": erc_rc_df,
        "perf_df": pd.DataFrame(perf_rows),
        "latest_port_vol_ann": port_vol_ann,
    }


def save_outputs(res: dict) -> None:
    out = C.PHASE2_OUT
    out.mkdir(parents=True, exist_ok=True)

    for bps in C.COST_BPS_GRID:
        ret_cols = {sk: res["sim_results"][bps][sk]["daily_ret_net"] for sk in C.STRATEGY_KEYS}
        ret_cols[C.BENCHMARK] = res["spy_oos_ret"]
        ret_cols["RF"] = res["rf_oos"]
        ret_cols["rf_is_proxy"] = res["rf_proxy_oos"].astype(int)
        C.write_csv(pd.DataFrame(ret_cols, index=res["oos_dates"]), out / f"daily_returns_{bps}bps.csv")

        nav_cols = {sk: res["sim_results"][bps][sk]["nav"] for sk in C.STRATEGY_KEYS}
        nav_cols[C.BENCHMARK] = res["spy_nav"]
        C.write_csv(pd.DataFrame(nav_cols, index=res["nav_dates"]), out / f"daily_nav_{bps}bps.csv")

    cash_df = pd.DataFrame({
        "ERC_VolTarget_10pct_cash_weight": res["sim_results"][0]["ERC_VolTarget_10pct"]["daily_cash_wt"],
        "RF_daily": res["rf_oos"],
        "rf_is_proxy": res["rf_proxy_oos"].astype(int),
    }, index=res["oos_dates"])
    C.write_csv(cash_df, out / "daily_cash_weights.csv")

    res["diag_df"].to_csv(out / "monthly_rebalance_diagnostics.csv", index=False, lineterminator="\n")
    res["weight_history_df"].to_csv(out / "target_weights_history.csv", index=False, lineterminator="\n")
    res["latest_weights_df"].to_csv(out / "latest_weights.csv", index=False, lineterminator="\n")
    res["erc_rc_df"].to_csv(out / "latest_erc_risk_contributions.csv", index=False, lineterminator="\n")
    res["perf_df"].to_csv(out / "performance_summary.csv", index=False, lineterminator="\n")

    # Meta summary JSON
    n_proxy = int(res["rf_proxy_oos"].sum())
    proxy_dates = res["rf_proxy_oos"][res["rf_proxy_oos"]].index
    meta = {
        "n_rebalances": len(res["schedule"]),
        "first_decision_date": res["schedule"][0][0],
        "first_exec_date": res["schedule"][0][1],
        "last_decision_date": res["schedule"][-1][0],
        "last_exec_date": res["schedule"][-1][1],
        "oos_return_start": res["oos_dates"][0],
        "oos_return_end": res["oos_dates"][-1],
        "n_oos_days": len(res["oos_dates"]),
        "n_held_rf_days": n_proxy,
        "held_rf_start": proxy_dates[0] if n_proxy else None,
        "held_rf_end": proxy_dates[-1] if n_proxy else None,
        "held_rf_daily_value": float(res["rf_oos"].iloc[-1]),
        "max_erc_rel_rc_err_all_months": float(res["diag_df"]["erc_max_rel_rc_err"].max()),
        "lw_delta_mean": float(res["diag_df"]["lw_delta"].mean()),
        "lw_delta_min": float(res["diag_df"]["lw_delta"].min()),
        "lw_delta_max": float(res["diag_df"]["lw_delta"].max()),
        "sample_cond_mean": float(res["diag_df"]["sample_cond"].mean()),
        "lw_cond_mean": float(res["diag_df"]["lw_cond"].mean()),
    }
    C.write_json(meta, out / "backtest_meta.json")
    log.info("Phase 2A outputs written to %s", out.relative_to(C.ROOT))


def print_summary(res: dict) -> None:
    perf = res["perf_df"]
    diag = res["diag_df"]
    n_proxy = int(res["rf_proxy_oos"].sum())
    bar = "=" * 124
    print(f"\n{bar}")
    print(f"PHASE 2A — WALK-FORWARD BACKTEST SUMMARY ({res['oos_dates'][0].date()} .. {res['oos_dates'][-1].date()}, "
          f"{len(res['oos_dates'])} OOS days, {len(res['schedule'])} rebalances, {n_proxy} held-RF days)")
    print(bar)
    for bps in (0, 10):
        sub = perf[(perf["cost_bps"] == bps) | (perf["strategy"] == C.BENCHMARK)].copy()
        cols = ["strategy", "cagr", "ann_vol", "sharpe", "sortino", "max_dd", "calmar",
                "ann_turnover", "ann_cost_drag_bps", "avg_effective_n", "avg_cash_weight"]
        disp = sub[cols].copy()
        for c in ("cagr", "ann_vol", "max_dd", "ann_turnover", "avg_cash_weight"):
            disp[c] = disp[c].map(lambda x: f"{x:.2%}")
        for c in ("sharpe", "sortino", "calmar"):
            disp[c] = disp[c].map(lambda x: f"{x:.2f}")
        disp["ann_cost_drag_bps"] = disp["ann_cost_drag_bps"].map(lambda x: f"{x:.1f}")
        disp["avg_effective_n"] = disp["avg_effective_n"].map(lambda x: "—" if pd.isna(x) else f"{x:.1f}")
        print(f"\n--- One-way Transaction Cost: {bps} bps ---")
        print(disp.to_string(index=False))

    print(f"\nLedoit-Wolf Shrinkage delta: mean={diag['lw_delta'].mean():.4f}, "
          f"min={diag['lw_delta'].min():.4f}, max={diag['lw_delta'].max():.4f}")
    print(f"Covariance Condition Number: Sample mean={diag['sample_cond'].mean():.1f} vs "
          f"LW mean={diag['lw_cond'].mean():.1f} (mean reduction {diag['cond_reduction_ratio'].mean():.2f}x)")
    print(f"ERC Parity Audit: max relative RC error across all {len(diag)} months = "
          f"{diag['erc_max_rel_rc_err'].max():.3e}")
    print(f"{bar}\n")


def main() -> int:
    C.ensure_dirs()
    returns_df = C.load_returns()
    factors_df = C.load_factors()
    res = run_full_backtest(returns_df, factors_df)
    save_outputs(res)
    print_summary(res)
    return 0


if __name__ == "__main__":
    sys.exit(main())

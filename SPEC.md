# SPEC — US Institutional Portfolio Construction & Factor Risk-Attribution Engine

**Status:** LOCKED (v1.1) · **Scope:** 3 phases · **Determinism:** 100% (no ML, no LLM, no randomness, no look-ahead)

This document is the single source of truth for the engine. Any change to a rule below requires a version bump of this file and a note in the changelog at the bottom.

---

## 0. Design principles

| Principle | Rule |
|---|---|
| Deterministic | Pure closed-form / convex-optimisation math. No random seeds, no stochastic solvers, no machine learning, no LLM calls. BLAS thread count pinned to 1 (`OMP_NUM_THREADS=1` etc.) for bit-identical floating-point reductions. |
| Zero look-ahead | Every quantity used at decision date *T* is computed from data with timestamp ≤ *T*. Trades execute at the close of *T+1*. Enforced by a perturbation test in the audit suite (Phase 3). |
| Zero silent drops | No `dropna`, no forward-fill, no interpolation of prices. Any missing value, missing ticker or calendar mismatch is a **hard failure** of the Phase 1 QA Gate. |
| Snapshot reproducibility | yfinance back-adjusts historical prices whenever new dividends/splits occur, so a re-download on a later date can differ. Phase 1 therefore caches the raw snapshot in `data/` and writes SHA-256 fingerprints to the tracked `outputs/phase1/data_manifest.json`. Downstream phases read only the cached snapshot. |

## 1. Sample period

| Item | Value |
|---|---|
| Price window | 2015-01-01 → 2026-11-20 (inclusive; first NYSE session 2015-01-02, last 2026-11-20) |
| Burn-in (estimation only, no P&L) | calendar year 2015 |
| Out-of-sample (OOS) evaluation | first rebalance executes at close of 2016-01-04; OOS daily P&L 2016-01-05 → 2026-11-20 |
| Calendar | NYSE (XNYS) via `pandas_market_calendars`; includes ad-hoc closures (e.g. 2018-12-05 G.H.W. Bush, 2025-01-09 J. Carter) |
| Annualisation | 252 trading days |

## 2. Universe

50 US large-caps, continuously listed over the whole window, across 10 GICS sectors, plus **SPY** as benchmark (benchmark is *not* investable by the strategies).

| GICS Sector | n | Tickers |
|---|---|---|
| Information Technology | 8 | AAPL, MSFT, NVDA, AVGO, ORCL, CRM, CSCO, IBM |
| Financials | 7 | JPM, BAC, WFC, GS, MS, BLK, AXP |
| Health Care | 7 | UNH, JNJ, LLY, MRK, ABBV, TMO, AMGN |
| Consumer Discretionary | 5 | AMZN, HD, MCD, NKE, LOW |
| Consumer Staples | 5 | WMT, PG, KO, PEP, COST |
| Industrials | 6 | CAT, HON, UNP, UPS, DE, LMT |
| Communication Services | 4 | GOOGL, META, DIS, VZ |
| Energy | 3 | XOM, CVX, COP |
| Utilities | 3 | NEE, DUK, SO |
| Materials | 2 | APD, SHW |
| **Total** | **50** | + SPY benchmark |

Sector labels are *current* GICS classifications held fixed through time (e.g. GOOGL/META/DIS were reclassified into Communication Services in Sept 2018; we do not model the reclassification).

### 2.1 Survivorship bias — explicit disclosure

> **The universe is selected ex-post.** These 50 names are *today's* liquid blue chips that survived, stayed listed and remained large over 2015–2026. A real investor on 2015-01-01 could not have known this list (it excludes later-delisted, acquired, shrunk or bankrupt firms, and includes firms whose ex-post success — e.g. NVDA, AVGO, LLY — is the reason they are large today).

Consequences we accept and disclose:
1. Absolute returns of **all** strategies (especially Equal-Weight, which tilts toward smaller winners) are biased **upward** vs. a point-in-time index.
2. Comparisons *between* construction methods on the same universe (EW vs. IV vs. GMV vs. ERC) are the object of study; these relative comparisons are less (but not entirely) affected.
3. Alpha vs. Fama-French factors is likely overstated; reported alphas must not be interpreted as investable skill.
4. Ticker continuity: META traded as FB until 2022-06-09; yfinance returns the continuous history under `META`. GOOGL is Class A only.

A point-in-time constituent database (CRSP/Compustat) would be required to remove this bias; it is out of scope.

## 3. Data (Phase 1)

### 3.1 Prices
* Source: Yahoo Finance via `yfinance`, `auto_adjust=True` (closes adjusted for splits **and** dividends ⇒ simple close-to-close returns are total returns).
* Request: `start=2015-01-01`, `end=2026-11-21` (yfinance `end` is exclusive). Rows after 2026-11-20 are rejected.
* Daily simple returns: `r_t = P_t / P_{t-1} − 1`. First return date = 2015-01-05.

### 3.2 Kenneth French factors (official Dartmouth data library)
* `F-F_Research_Data_5_Factors_2x3_daily_CSV.zip` → Mkt-RF, SMB, HML, RMW, CMA, RF
* `F-F_Momentum_Factor_daily_CSV.zip` → Mom
* Parsed from the raw CSV (no third-party reader), percent → decimal (`/100`). Sentinel values (−99.99 / −999) are a hard failure.
* **Publication lag:** the library is updated with a lag (typically 1–2 months). The factor end date is recorded and reported; the stock data is **not** truncated to it.
  * Factor regressions (Phase 3) use only the exact overlap window `[OOS start, KF end]`.
  * For daily RF on cash / Sharpe ratios on dates after the KF end date, RF is carried forward at the **last published** daily RF value (a backward-looking, no-look-ahead proxy). These dates are flagged `rf_is_proxy=True` and counted in every report.

### 3.3 Zero-Silent-Drop QA Gate (hard pass/fail)

| # | Check | Pass condition | Severity |
|---|---|---|---|
| 1 | Ticker coverage | 51/51 series returned (50 stocks + SPY) | FAIL |
| 2 | NYSE calendar | price index == XNYS session list 2015-01-02…2026-11-20 (exact set equality and exact count) | FAIL |
| 3 | Missing values | 0 NaN / non-positive / non-finite prices across 51 × N cells | FAIL |
| 4 | Date span per ticker | every ticker's first valid date = 2015-01-02 and last = 2026-11-20 | FAIL |
| 5 | Stale prices | no run of **>5 consecutive identical closes** (i.e. ≥ 6 equal closes, compared at 1e-8 relative tolerance) | FAIL |
| 6 | Extreme jumps | every \|daily return\| > 25% is **listed** in `outputs/phase1/qa_extreme_returns.csv` with date, ticker, prices and return | AUDIT (listed, not dropped) |
| 7 | KF integrity | 5F and Mom files share identical dates; 0 NaN/sentinel; every KF date is an XNYS session; no XNYS session missing inside KF span | FAIL |
| 8 | Stock ↔ factor overlap | set(stock-return dates ∩ ≤ KF end) == set(KF dates ≥ first return date) exactly | FAIL |
| 9 | KF lag | KF end date, lag in NYSE sessions and calendar days vs. 2026-11-20 | AUDIT (reported) |

The gate writes `outputs/phase1/qa_summary.csv`, `qa_ticker_coverage.csv`, `qa_extreme_returns.csv`, `qa_stale_runs.csv`, `qa_report.json`, `data_manifest.json`, and exits non-zero on any FAIL.

## 4. Portfolio construction (Phase 2)

### 4.1 Walk-forward timing (exact)

```
T      = last NYSE session of month m           (signal / estimation date)
E      = T+1 = first NYSE session of month m+1  (execution date)
```
1. **Estimation:** at *T*, using only daily returns with date ≤ *T* (the window includes `r_T`).
2. **Execution:** target weights are traded at the **close of E**. The return on day *E* (close T → close E) accrues to the **old** (drifted) portfolio. New weights earn returns from E+1.
3. **Between rebalances:** buy-and-hold — weights drift with relative performance (no implicit daily rebalancing):
   `w_{i,t} = w_{i,t-1}(1+r_{i,t}) / Σ_j w_{j,t-1}(1+r_{j,t})` (cash leg included where applicable).
4. **First rebalance:** T = 2015-12-31, E = 2016-01-04 (initial build from 100% cash, costs charged). **Last rebalance:** T = 2026-10-30, E = 2026-11-02.
5. **Drift-adjusted turnover** at E: `TO_E = ½ Σ_i |w*_{i,E} − w^{drift}_{i,E}|` (one-way), where `w^{drift}` are pre-trade weights after drifting through close of E. Cash is the residual and is not counted.

### 4.2 Estimation windows

| Quantity | Window |
|---|---|
| Covariance / volatility for IV, GMV-Sample, GMV-LW, ERC | trailing 252 daily returns ending at *T* (min 250 obs; the first rebalance has 251) |
| Ex-ante vol for vol-targeting | trailing 63 daily returns ending at *T* |
| Sample covariance | unbiased (`ddof=1`), non-annualised daily, annualised ×252 where reported |

### 4.3 Strategies (all long-only, fully invested unless stated)

| # | Strategy | Rule |
|---|---|---|
| S1 | **Equal-Weight (EW)** | `w_i = 1/50` at each rebalance |
| S2 | **Inverse-Volatility (IV)** | `w_i ∝ 1/σ_i`, σ from 252d sample |
| S3 | **GMV-Sample** | `min w'Σw` s.t. `Σw=1, 0 ≤ w_i ≤ 10%`; Σ = 252d sample covariance |
| S4 | **GMV-Ledoit-Wolf** | as S3 with Σ = Ledoit-Wolf (2004) shrinkage toward scaled identity, closed-form shrinkage intensity, hand-implemented in NumPy (cross-checked vs. scikit-learn in tests only) |
| S5 | **ERC / Risk Parity** | `w_i (Σw)_i = w'Σw / N` ∀i; Σ = 252d sample; solved via convex log-barrier formulation `min ½y'Σy − (1/N)Σ ln y_i`, `w = y/Σy` (unique solution); convergence: max \|RC_i/RC̄ − 1\| < 1e-8 |
| S6 | **Vol-Targeted ERC (10%, unlevered)** | `s_T = min(1, 0.10 / σ̂_T)`, `σ̂_T = √(252 · w_ERC' Σ_63 w_ERC)`; risky weights `s_T·w_ERC`, cash `1 − s_T` earning daily Ken French RF. No leverage, no borrowing. |

Optimiser: `scipy.optimize` SLSQP (QP) / Newton-type (ERC) from a fixed equal-weight starting point, fixed tolerances (`ftol=1e-12`, `maxiter=1000`); non-convergence is a hard error, never a silent fallback.

### 4.4 Transaction costs

* One-way cost `c ∈ {0, 5, 10, 25}` bps per unit of notional traded.
* Cost at execution date E: `cost_E = c · Σ_i |w*_{i,E} − w^{drift}_{i,E}|` (= `2c · TO_E`), deducted from NAV at close of E. Cash leg is free.
* Full strategy × cost grid (6 × 4 = 24 NAV paths) is produced. SPY benchmark is buy-and-hold, cost-free.

### 4.5 Performance metrics
CAGR, annualised vol, Sharpe (excess over daily RF), Sortino, max drawdown & duration, Calmar, average annual turnover, annual cost drag, hit-rate vs. SPY, tracking error and information ratio vs. SPY, ex-post beta to SPY.

## 5. Risk attribution & reporting (Phase 3)

### 5.1 Factor attribution
* Daily OLS: `r_{p,t} − RF_t = α + β_MKT·MktRF_t + β_SMB·SMB_t + β_HML·HML_t + β_RMW·RMW_t + β_CMA·CMA_t + β_MOM·Mom_t + ε_t`
* Window: exact stock/factor overlap within OOS (2016-01-05 → KF end).
* Standard errors: Newey-West HAC, Bartlett kernel, `maxlags = floor(4·(T/100)^{2/9})`, via `statsmodels`.
* Reported: α (daily and ×252 annualised), betas, HAC t-stats/p-values, R², adj-R², residual vol, and **variance decomposition** of each strategy into factor and idiosyncratic shares.

### 5.2 Crash-regime audit (fixed ex-ante windows, close-to-close)

| Regime | Start (close) | End (close) |
|---|---|---|
| COVID-19 crash | 2020-02-19 | 2020-03-23 |
| 2022 Rate-Hike Bear | 2022-01-03 | 2022-10-12 |
| Aug 2024 Yen-Carry Unwind | 2024-07-16 | 2024-08-05 |

Per strategy and SPY: cumulative return, max drawdown within window, annualised vol, beta to SPY, excess return vs. SPY and vs. EW, and (S6) average cash weight.

### 5.3 Deliverables
* `outputs/portfolio_lab_report.xlsx` — formatted 7-tab workbook: `Executive_Summary`, `Cost_Drag_Sweep`, `Factor_Attribution`, `Crash_Stress_Tests`, `Monthly_Weights_&_Turnover`, `Ledoit_Wolf_Diagnostics`, `Methodology_&_QA`, with live formulas and **embedded charts** (cumulative wealth & drawdowns, Sample vs. Ledoit-Wolf GMV diagnostics, Ken French 6-factor heatmap & Newey-West alpha, cost-sweep Sharpe decay).
* `outputs/charts/*.png` — the 4 charts as standalone PNGs, embedded in `README.md`.
* `tests/test_portfolio_audit.py` — pytest audit suite, minimum coverage:
  - no-look-ahead truncation & perturbation test (dropping or mutating returns after *T* leaves weights at *T* bit-identical);
  - weights: sum to 1 (including cash for S6), long-only, GMV 10% cap respected across all 131 months;
  - ERC equal risk contributions within tolerance (`< 1e-10`); hand-rolled LW estimator matches `sklearn.covariance.LedoitWolf` within `1e-10`;
  - drift-adjusted turnover/cost analytical proof and monotonicity across the cost sweep;
  - vol-target scale ∈ (0, 1]; cash accrues RF; exact 37 held-RF proxy days flagged;
  - factor regression recovers known alpha/betas on synthetic data and passes SPY / variance-decomposition sanity;
  - full-pipeline determinism and Excel/chart contracts;
  - Phase 1 QA invariants & SHA-256 manifest verification on the cached snapshot.

## 6. Phase plan

| Phase | Code | Output | Exit criterion |
|---|---|---|---|
| 1 — Data Ingestion & Zero-Silent-Drop QA Gate | `src/common.py`, `src/01_ingest_data.py` | `data/` snapshot, `outputs/phase1/` QA artefacts | all FAIL-severity checks pass |
| 2 — Portfolio Construction, Frictions & Econometrics | `src/02_run_backtests.py`, `src/03_factor_attribution.py` | `outputs/phase2/` NAVs/weights/turnover/cost sweep, `outputs/phase3/` OLS & crash audits | all S1–S6 & econometrics checks pass |
| 3 — Reporting, Charts & Audit Suite | `src/04_export_report.py`, `tests/test_portfolio_audit.py`, `README.md` | `outputs/portfolio_lab_report.xlsx`, `outputs/charts/*.png` | `pytest` green, determinism verified |

## 7. Changelog
* v1.0 (2026-11-21) — initial locked specification.
* v1.1 (2026-11-21) — finalized Phase 2–3 script filenames and consolidated Excel workbook into the 7 institutional tabs (all mathematical rules unchanged).

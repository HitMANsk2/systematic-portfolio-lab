# SPEC — US Institutional Portfolio Construction & Factor Risk-Attribution Engine

**Status:** LOCKED (v1.2) · **Scope:** 3 phases · **Determinism:** 100% (no ML, no LLM, no randomness, no look-ahead)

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
2. Active attribution (`Strategy − Equal-Weight`) cancels the common average universe return level, while differential survivorship bias across beta/volatility segments cannot be fully removed without historical delisted-constituent data.
3. Standalone alpha vs. Fama-French factors is overstated; reported alphas must not be interpreted as investable skill.
4. Ticker continuity: META traded as FB until 2022-06-09; yfinance returns the continuous history under `META`. GOOGL is Class A only.

A point-in-time constituent database (CRSP/Compustat) with delisted constituents would be required to remove this bias; it is out of scope.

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

### 5.1 Factor attribution, active EW attribution & Ledoit-Wolf (2008) Sharpe tests
* Standalone daily OLS: `r_{p,t} − RF_t = α + β_MKT·MktRF_t + β_SMB·SMB_t + β_HML·HML_t + β_RMW·RMW_t + β_CMA·CMA_t + β_MOM·Mom_t + ε_t`
* Active daily OLS vs. Equal-Weight (10 bps base case): `r_{p,t} − r_{EW,t} = α_act + β_act' F_t + u_t` — cancels RF and the common average universe return level identically by OLS linearity (`α_act = α_p − α_EW`, `β_act = β_p − β_EW`) while delivering sharper Newey-West HAC SEs on the active spread residual; differential survivorship bias across beta/volatility segments cannot be fully removed without historical delisted-constituent data.
* Window: exact stock/factor overlap within OOS (2016-01-05 → 2026-09-30, N = 2,700; zero held-RF proxy days).
* Standard errors: Newey-West HAC, Bartlett kernel, `maxlags = floor(4·(T/100)^{2/9}) = 8`, via `statsmodels`.
* Reported: α (daily and ×252 annualised), betas, HAC t-stats/p-values, R², adj-R², residual vol, and **Euler variance decomposition** of each strategy into factor and idiosyncratic shares.
* **Ledoit-Wolf (2008) Analytical HAC Sharpe-Ratio Difference Test:** deterministic delta-method HAC test (Ledoit & Wolf 2008, Sec. 3.1; Bartlett/Newey-West kernel, `maxlags = 8`, no random bootstrap) comparing full-sample 10 bps excess-return Sharpe ratios (`N = 2,737`) against Equal-Weight (1/N), against SPY, and Dynamic Vol-Target ERC against Static Matched-Cash ERC.

### 5.2 Crash-regime audit (fixed ex-ante windows, close-to-close)

| Regime | Start (close) | End (close) |
|---|---|---|
| COVID-19 crash | 2020-02-19 | 2020-03-23 |
| 2022 Rate-Hike Bear | 2022-01-03 | 2022-10-12 |
| Aug 2024 Yen-Carry Unwind | 2024-07-16 | 2024-08-05 |

Per strategy and SPY: cumulative return, max drawdown within window, recovery trading days & date, annualised vol, beta to SPY, excess return vs. SPY and vs. EW, and (S6) average cash weight.

### 5.3 Standalone covariance-stress, GICS sector & vol-target control diagnostics (`src/03b_diagnostics.py`)
* **4-Regime Covariance-Stress Diagnostic** (Jagannathan & Ma 2003 / Ledoit & Wolf 2004 proof; gross 0 bps on the exact 131-month T+1 schedule without altering the 6 core baseline strategies):
  - (a) Baseline: `T = 252`, Long-Only (10% cap)
  - (b) High-Noise Window: `T = 63` (`N/T = 50/63 ≈ 0.79`), Long-Only (10% cap)
  - (c) Unconstrained Long-Short GMV: `T = 252`, closed-form `w = Σ⁻¹1 / (1'Σ⁻¹1)` (`Σw = 1`, no bounds)
  - (d) High-Noise Unconstrained Long-Short GMV: `T = 63`, closed-form, no bounds
* **131-Month GICS Sector Breakdown:** monthly, mean, min, max, and std weights across all 10 GICS sectors + Cash for all 6 core strategies (`sum == 1.0` verified every month).
* **Dynamic Vol-Targeting vs. Static Matched-Cash ERC Exposure Control:** compares `Vol-Targeted ERC (10%, Unlev.)` against a static blend `(1 − mean_cash) · ERC + mean_cash · RF` rebalanced monthly on the identical 2016–2026 T+1 schedule at 10 bps, reporting full-sample metrics, COVID-19 & 2022 drawdowns, and the analytical Ledoit-Wolf (2008) HAC Sharpe-ratio difference test.

### 5.4 Deliverables & Offline CI
* `outputs/portfolio_lab_report.xlsx` — formatted 7-tab workbook: `Executive_Summary` (incl. Ledoit-Wolf 2008 HAC Sharpe tests), `Cost_Drag_Sweep`, `Factor_Attribution` (incl. Active EW attribution & linearity check), `Crash_Stress_Tests` (incl. Dynamic Vol-Target vs. Static Matched-Cash ERC control), `Monthly_Weights_&_Turnover` (incl. 131-month GICS sector mean/min/max tables), `Ledoit_Wolf_Diagnostics` (incl. 4-regime Covariance-Stress table & LW gains), `Methodology_&_QA`, with live formulas and **embedded charts**.
* `outputs/charts/*.png` — 5 standalone publication PNGs (`01_cumulative_wealth_drawdown.png`, `02_gmv_sample_vs_lw.png`, `03_factor_attribution.png`, `04_cost_sharpe_decay.png`, `covariance_stress_and_sectors.png`), embedded in `README.md`.
* `tests/test_portfolio_audit.py`, `pytest.ini` & `.github/workflows/ci.yml` — 17-test audit suite (13 offline CI tests + 4 `@pytest.mark.local_data` local-snapshot tests; 0 warnings):
  - Offline CI (`pytest -v -m "not local_data"` on Python 3.11 on every push/PR to `main`, zero `data/` access and zero network calls): synthetic Ledoit-Wolf vs. sklearn (`< 1e-10`), synthetic zero-lookahead truncation & perturbation, synthetic unconstrained GMV FOC (`< 1e-10`) & tracked stress checks, synthetic ERC parity (`< 1e-10`), analytical 2-asset turnover/cost/cash-RF proof, synthetic Newey-West OLS & tracked variance decomposition, Active OLS linearity (`<= 1e-10`), synthetic & tracked Ledoit-Wolf (2008) HAC Sharpe tests, tracked weight constraints, cost monotonicity & 37 held-RF proxy dates, crash & vol-target static-cash control invariants, 131-month GICS sector conservation, and Excel/chart contracts.
  - Full local audit (`pytest -v`): adds real rolling-window Ledoit-Wolf/unconstrained GMV, real zero-lookahead & T+1 schedule checks, direct ERC RC & Ken French RF checks, and Phase 1 SHA-256 snapshot integrity.

## 6. Phase plan

| Phase | Code | Output | Exit criterion |
|---|---|---|---|
| 1 — Data Ingestion & Zero-Silent-Drop QA Gate | `src/common.py`, `src/01_ingest_data.py` | `data/` snapshot, `outputs/phase1/` QA artefacts | all FAIL-severity checks pass |
| 2 — Portfolio Construction, Frictions, Econometrics & Diagnostics | `src/02_run_backtests.py`, `src/03_factor_attribution.py`, `src/03b_diagnostics.py` | `outputs/phase2/` NAVs/weights/turnover/cost sweep, `outputs/phase3/` OLS, active OLS, LW 2008 tests, stress regimes, GICS sectors, vol-target control, crash audits | all S1–S6, econometrics & diagnostics pass |
| 3 — Reporting, Charts, Audit Suite & CI | `src/04_export_report.py`, `tests/test_portfolio_audit.py`, `pytest.ini`, `.github/workflows/ci.yml`, `README.md` | `outputs/portfolio_lab_report.xlsx`, `outputs/charts/*.png` (5 charts) | local & offline CI `pytest` green (0 warnings) |

## 7. Changelog
* v1.0 (2026-11-21) — initial locked specification.
* v1.1 (2026-11-22) — finalized Phase 2–3 script filenames and 7-tab Excel workbook; added surgical econometric & diagnostic upgrade (Active EW 6-factor attribution, deterministic Ledoit-Wolf 2008 delta-method HAC Sharpe tests, 4-regime Covariance-Stress proof via `src/03b_diagnostics.py`, 131-month GICS sector breakdown, `covariance_stress_and_sectors.png`, and expanded audit suite; Phase 1 ingestion and 6 core baseline backtest return series unchanged).
* v1.2 (2026-11-24) — tightened survivorship-bias wording precision across docs & workbook; added Dynamic Vol-Target vs. Static Matched-Cash ERC exposure control (`src/03b_diagnostics.py`, Excel & README); added offline-safe Python 3.11 GitHub Actions CI (`.github/workflows/ci.yml`, `pytest.ini`, `local_data` marker split; Phase 1 ingestion and 6 core baseline backtest return series unchanged).

# systematic-portfolio-lab

A **100% deterministic, zero-ML/LLM, zero-lookahead** US Institutional Portfolio Construction & Factor Risk-Attribution Engine spanning **2015-01-01 to 2026-11-20** (2015 burn-in; **2016-01-05 to 2026-11-20** out-of-sample across 2,737 NYSE trading sessions and 131 monthly T+1 rebalances).

All 3 phases are implemented, executed, and audited via `pytest` (`tests/test_portfolio_audit.py`). See [SPEC.md](SPEC.md) for the locked design specification and [outputs/portfolio_lab_report.xlsx](outputs/portfolio_lab_report.xlsx) for the 7-tab institutional Excel report.

> [!WARNING]
> **Explicit Methodological Caveats**
> 1. **Ex-Post Survivorship Bias ([SPEC §2.1](SPEC.md#21-survivorship-bias--explicit-disclosure)):** The 50-stock universe consists of *today's* liquid US large-cap leaders backtested over 2015–2026 (including ex-post mega-winners such as NVDA, AVGO, and LLY). Absolute CAGRs and Fama-French alphas are **biased upward** relative to a point-in-time index and **must not be interpreted as investable skill**. The valid object of study is the *relative* risk, turnover, factor footprint, and crash-resilience comparison across construction rules on the same fixed universe.
> 2. **Ken French RF Publication Lag ([SPEC §3.2](SPEC.md#32-kenneth-french-factors-official-dartmouth-data-library)):** Official Dartmouth daily 5-Factor and Momentum files end **2026-09-30** (37 NYSE sessions / 51 calendar days before the 2026-11-20 price cutoff).
>    - All Ken French 6-factor OLS regressions run strictly on the **exact overlap window** (`2016-01-05` to `2026-09-30`, $N = 2{,}700$ daily observations, **0 held-RF proxy days**).
>    - For the final 37 trading days (`2026-10-01` to `2026-11-20`), the cash sleeve of Vol-Targeted ERC and daily Sharpe excess returns carry forward the last published Ken French daily RF (`0.0100%`/day on 2026-09-30, zero look-ahead) and explicitly flag every such day (`rf_is_proxy=1`).

---

## Key Out-of-Sample Results (2016-01-05 to 2026-11-20)

### 1. Performance, Risk & Turnover Summary (10 bps Institutional Base Case vs. 0 bps Gross)

| Strategy | CAGR (0 bps) | CAGR (10 bps) | Ann. Vol | Sharpe (0 / 10 bps) | Sortino (10 bps) | Max DD (10 bps) | Calmar (10 bps) | Ann. Turnover (One-Way) | Cost Drag @ 10 bps | Avg. Eff. N | Avg. Cash |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Equal-Weight (1/N)** | 18.02% | 17.94% | 16.54% | 0.95 / 0.94 | 1.34 | −32.85% | 0.55 | 28.61% | 7.8 bps/yr | 50.0 | 0.00% |
| **Inverse-Volatility (IVP)** | 16.56% | 16.48% | 15.69% | 0.91 / 0.91 | 1.28 | −32.22% | 0.51 | 30.36% | 8.1 bps/yr | 47.0 | 0.00% |
| **GMV — Sample Cov (10% Cap)** | 13.52% | 13.17% | 13.44% | 0.84 / 0.82 | 1.16 | −29.19% | 0.45 | 150.34% | 35.0 bps/yr | 13.7 | 0.00% |
| **GMV — Ledoit-Wolf (10% Cap)** | 13.45% | 13.12% | 13.44% | 0.84 / 0.82 | 1.15 | −29.21% | 0.45 | 141.94% | 33.1 bps/yr | 14.8 | 0.00% |
| **Equal Risk Contribution (ERC)** | 16.70% | 16.61% | 15.24% | 0.94 / 0.94 | 1.33 | −31.70% | 0.52 | 36.83% | 9.6 bps/yr | 44.1 | 0.00% |
| **Vol-Targeted ERC (10%, Unlev.)** | 12.71% | 12.57% | 11.32% | 0.91 / 0.90 | 1.25 | −24.25% | 0.52 | 57.81% | 13.7 bps/yr | 29.9 | 16.09% |
| **SPY Benchmark (Buy & Hold)** | 13.82% | 13.82% | 17.76% | 0.69 / 0.69 | 0.96 | −33.72% | 0.41 | 0.00% | 0.0 bps/yr | — | 0.00% |

*Turnover is `12 × mean(monthly drift-adjusted one-way turnover)` across the 130 ongoing monthly rebalances; the initial 2016-01-04 funding cost is deducted from starting NAV and included in total CAGR drag. ERC achieves exact risk-contribution parity across all 131 rebalances (`max relative RC error = 9.82e-13`).*

![Out-of-Sample Cumulative Wealth and Drawdowns vs. SPY](outputs/charts/01_cumulative_wealth_drawdown.png)

---

### 2. Sample Covariance vs. Hand-Rolled Ledoit-Wolf (2004) Shrinkage GMV

The hand-rolled NumPy Ledoit-Wolf estimator matches `sklearn.covariance.LedoitWolf` to `< 1e-10` on both covariance matrices and optimal shrinkage intensities $\delta_t$. Across 131 monthly estimation windows ($p=50$, $n=252$):
* **Shrinkage intensity $\delta_t$:** mean **0.0733** (range `0.0264` to `0.1372`).
* **Covariance conditioning:** mean condition number drops **2.85×**, from **447.3** (Sample) to **175.9** (Ledoit-Wolf).
* **Portfolio impact:** With the 10% single-stock cap binding on both optimizers, Ledoit-Wolf matches OOS volatility (**13.43%** vs. **13.44%**), raises diversification (**Effective N 14.8** vs. **13.7**), and cuts annualized drift-adjusted turnover by **8.4 percentage points** (**141.94%** vs. **150.34%**, saving 4.8 bps/yr at 25 bps costs).

![Sample Covariance vs. Ledoit-Wolf GMV Diagnostics](outputs/charts/02_gmv_sample_vs_lw.png)

---

### 3. Ken French 5-Factor + Momentum Attribution (Newey-West HAC)

Daily excess-return OLS (`r_p - RF`) strictly on the exact stock/factor overlap (**2016-01-05 to 2026-09-30**, $N = 2{,}700$, Bartlett kernel `maxlags = 8`, **10 bps base case**, SPY cost-free):

| Strategy | Ann. Alpha (t-stat, p-val) | Mkt-RF β (t) | SMB β (t) | HML β (t) | RMW β (t) | CMA β (t) | Mom β (t) | R² |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Equal-Weight (1/N)** | +3.40% (+3.16, 0.0016) | +0.907 (+58.2) | −0.088 (−6.7) | +0.118 (+9.1) | +0.132 (+8.4) | +0.124 (+4.7) | −0.048 (−6.4) | 0.9463 |
| **Inverse-Volatility (IVP)** | +2.36% (+1.81, 0.0704) | +0.855 (+39.9) | −0.101 (−6.2) | +0.106 (+6.4) | +0.170 (+9.2) | +0.175 (+5.1) | −0.039 (−4.1) | 0.9168 |
| **GMV — Sample Cov** | +1.62% (+0.70, 0.4825) | +0.654 (+17.4) | −0.210 (−8.9) | +0.012 (+0.5) | +0.207 (+7.2) | +0.331 (+6.9) | +0.010 (+0.6) | 0.6889 |
| **GMV — Ledoit-Wolf** | +1.51% (+0.66, 0.5079) | +0.658 (+17.8) | −0.208 (−9.0) | +0.011 (+0.4) | +0.204 (+7.2) | +0.335 (+7.0) | +0.010 (+0.6) | 0.6965 |
| **Equal Risk Contribution** | +2.86% (+2.07, 0.0388) | +0.829 (+34.8) | −0.115 (−7.0) | +0.088 (+5.2) | +0.170 (+8.7) | +0.197 (+5.7) | −0.036 (−3.7) | 0.9018 |
| **Vol-Targeted ERC (10%)** | +2.08% (+1.42, 0.1569) | +0.588 (+31.3) | −0.076 (−4.7) | +0.039 (+2.2) | +0.100 (+4.4) | +0.194 (+6.5) | +0.006 (+0.5) | 0.8132 |
| **SPY Benchmark** | −0.17% (−0.57, 0.5717) | +0.985 (+161.4) | −0.106 (−26.5) | +0.015 (+2.7) | +0.044 (+8.0) | +0.038 (+4.3) | −0.009 (−2.4) | 0.9947 |

*Interpretation:* Moving from EW → IVP → ERC → GMV cuts market beta monotonically (`0.907 → 0.654`) while loading strongly on defensive **Quality (`RMW` up to +0.207)** and **Conservative Investment (`CMA` up to +0.335)** factors. Positive strategy alphas reflect survivorship bias of the 50-stock list; SPY itself registers a textbook −0.17% alpha (t = −0.57), Mkt-RF β = +0.985, and R² = 0.9947.

![Ken French 6-Factor Loadings and Annualized Newey-West Alpha](outputs/charts/03_factor_attribution.png)

---

### 4. Transaction-Cost Decay & Crash-Regime Stress Audits

![Transaction-Cost Sharpe Decay and Turnover Drag](outputs/charts/04_cost_sharpe_decay.png)

**Crash-Regime Stress Tests (10 bps Base Case; SPY cost-free; close-to-close cumulative return / max DD / trading days to recover from trough):**

| Strategy | COVID-19 (`2020-02-19..03-23`) | 2022 Rate-Hike Bear (`2022-01-03..10-12`) | Aug 2024 Yen-Carry (`2024-07-16..08-05`) |
|---|---|---|---|
| **Equal-Weight (1/N)** | −32.85% / −32.85% / 95d | −17.12% / −18.31% / 168d | −4.69% / −4.75% / 8d |
| **Inverse-Volatility (IVP)** | −32.22% / −32.22% / 95d | −15.71% / −16.72% / 172d | −3.65% / −4.08% / 8d |
| **GMV — Sample Cov** | −28.93% / −28.96% / 91d | −9.57% / −15.72% / 37d | −1.13% / −2.35% / 6d |
| **GMV — Ledoit-Wolf** | −28.96% / −28.99% / 91d | −9.88% / −15.69% / 37d | −1.60% / −2.51% / 7d |
| **Equal Risk Contribution** | −31.67% / −31.67% / 93d | −14.34% / −15.53% / 42d | −3.60% / −3.99% / 8d |
| **Vol-Targeted ERC (10%)** | −24.21% / −24.21% / 260d *(21.9% cash)* | −9.97% / −10.79% / 133d *(35.9% cash)* | −3.60% / −3.99% / 8d *(0.0% cash)* |
| **SPY Benchmark** | −33.72% / −33.72% / 97d | −24.50% / −24.50% / 294d | −8.41% / −8.41% / 32d |

*Note on Vol-Targeted ERC dynamics:* Cash de-risking cushioned COVID-19 by +9.50% vs. SPY and 2022 by +14.52% vs. SPY (max DD −10.79%), while illustrating the classic vol-targeting trade-off: slower post-COVID V-bottom recovery (260d) as elevated trailing 63d vol kept cash high during the sharp rebound, and 0.0% cash entering Aug 2024 following a sub-10% low-vol summer.

---

## Quick Start & End-to-End Reproduction

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Phase 1 — Data ingestion & Zero-Silent-Drop QA gate (reuses cached data/ snapshot unless --refresh)
python src/01_ingest_data.py

# Phase 2A — Monthly T+1 walk-forward portfolio construction & transaction-cost sweep
python src/02_run_backtests.py

# Phase 2B — Ken French 6-factor Newey-West HAC attribution & crash-regime stress audits
python src/03_factor_attribution.py

# Phase 3 — Publication charts (outputs/charts/) & 7-tab Excel workbook (outputs/portfolio_lab_report.xlsx)
python src/04_export_report.py

# Audit Suite — Verify Ledoit-Wolf, zero-lookahead, constraints, ERC parity, turnover math, OLS, Excel & charts
pytest -v
```

### Reproducibility Note
`yfinance` back-adjusts historical close prices whenever new dividends or splits occur. Downstream scripts therefore consume only the QA-gated snapshot stored in `data/processed/`, whose SHA-256 digests are locked and tracked in [outputs/phase1/data_manifest.json](outputs/phase1/data_manifest.json). Single-threaded BLAS (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, etc.) is pinned prior to NumPy import for bit-identical execution.

---

## Repository Layout

```
SPEC.md                              Locked 3-phase specification (single source of truth)
requirements.txt                     Pinned Python 3.12 dependencies
src/
  common.py                          Shared config: 50-stock universe, dates, NYSE calendar, I/O helpers
  01_ingest_data.py                  Phase 1: yfinance + Dartmouth Ken French ingestion & QA gate
  02_run_backtests.py                Phase 2A: 6 optimizers, drift-adjusted turnover, 0/5/10/25 bps sweep
  03_factor_attribution.py           Phase 2B: Ken French 6-factor Newey-West HAC OLS & crash-regime audit
  04_export_report.py                Phase 3: 4 matplotlib charts & 7-tab Excel workbook export
tests/
  test_portfolio_audit.py            Pytest audit suite (Ledoit-Wolf, look-ahead, constraints, OLS, Excel)
data/                                (git-ignored) Raw & QA-gated price/return/factor snapshots
outputs/                             (tracked)
  phase1/                            QA summary, ticker coverage, 6 verified >25% moves, SHA-256 manifest
  phase2/                            Daily returns/NAVs (0/5/10/25 bps), weights, turnover, LW diagnostics
  phase3/                            Newey-West OLS tables, Euler variance decomposition, crash audits
  charts/                            4 publication PNG charts (embedded above & inside Excel)
  portfolio_lab_report.xlsx          Formatted 7-tab Excel workbook with live formulas & embedded charts
```

## Data Sources & License
* Market Prices: Yahoo Finance via [`yfinance`](https://github.com/ranaroussi/yfinance) (`auto_adjust=True`, research use).
* Factor Returns: Kenneth R. French Data Library, Tuck School of Business, Dartmouth (`F-F_Research_Data_5_Factors_2x3_daily` & `F-F_Momentum_Factor_daily`).
* License: MIT — see [LICENSE](LICENSE).
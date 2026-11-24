# systematic-portfolio-lab

A **100% deterministic, zero-ML/LLM, zero-lookahead** US Institutional Portfolio Construction & Factor Risk-Attribution Engine spanning **2015-01-01 to 2026-11-20** (2015 burn-in; **2016-01-05 to 2026-11-20** out-of-sample across 2,737 NYSE trading sessions and 131 monthly T+1 rebalances).

All 3 phases plus the **v1.2 econometric, diagnostic & CI suite** (Active EW attribution, analytical Ledoit-Wolf 2008 HAC Sharpe tests, 4-regime covariance-stress proof, Dynamic Vol-Target vs. Static Matched-Cash ERC control, 131-month GICS sector architecture, and offline GitHub Actions CI) are implemented, verified bit-identically deterministic, and audited via `pytest` (`tests/test_portfolio_audit.py`). See [SPEC.md](SPEC.md) for the locked specification and [outputs/portfolio_lab_report.xlsx](outputs/portfolio_lab_report.xlsx) for the formatted 7-tab Excel workbook.

> [!WARNING]
> **Explicit Methodological Caveats**
> 1. **Ex-Post Survivorship Bias ([SPEC §2.1](SPEC.md#21-survivorship-bias--explicit-disclosure)):** The 50-stock universe consists of *today's* liquid US large-cap leaders backtested over 2015–2026 (including ex-post mega-winners such as NVDA, AVGO, and LLY). Absolute CAGRs and standalone Fama-French alphas are **biased upward** relative to a point-in-time index and **must not be interpreted as investable skill**. Active attribution (`Strategy − Equal-Weight`) in Section 3 cancels the common average universe return level, while differential survivorship bias across beta/volatility segments cannot be fully removed without historical delisted-constituent data.
> 2. **Ken French RF Publication Lag ([SPEC §3.2](SPEC.md#32-kenneth-french-factors-official-dartmouth-data-library)):** Official Dartmouth daily 5-Factor and Momentum files end **2026-09-30** (37 NYSE sessions / 51 calendar days before the 2026-11-20 price cutoff).
>    - All Ken French 6-factor OLS regressions (standalone and active vs. EW) run strictly on the **exact overlap window** (`2016-01-05` to `2026-09-30`, $N = 2{,}700$ daily observations, **0 held-RF proxy days**).
>    - For the final 37 trading days (`2026-10-01` to `2026-11-20`), the Vol-Targeted ERC cash sleeve and full-sample daily Sharpe ratios carry forward the last published Ken French daily RF (`0.0100%`/day on 2026-09-30, zero look-ahead) and explicitly flag every such day (`rf_is_proxy=1`).

---

## Key Out-of-Sample Results (2016-01-05 to 2026-11-20)

### 1. Core Performance, Risk & Turnover Summary (10 bps Base Case vs. 0 bps Gross)

| Strategy | CAGR (0 bps) | CAGR (10 bps) | Ann. Vol | Sharpe (0 / 10 bps) | Sortino (10 bps) | Max DD (10 bps) | Calmar (10 bps) | Ann. Turnover (One-Way) | Cost Drag @ 10 bps | Avg. Eff. N | Avg. Cash |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Equal-Weight (1/N)** | 18.02% | 17.94% | 16.54% | 0.95 / 0.94 | 1.34 | −32.85% | 0.55 | 28.61% | 7.8 bps/yr | 50.0 | 0.00% |
| **Inverse-Volatility (IVP)** | 16.56% | 16.48% | 15.69% | 0.91 / 0.91 | 1.28 | −32.22% | 0.51 | 30.36% | 8.1 bps/yr | 47.0 | 0.00% |
| **GMV — Sample Cov (10% Cap)** | 13.52% | 13.17% | 13.44% | 0.84 / 0.82 | 1.16 | −29.19% | 0.45 | 150.34% | 35.0 bps/yr | 13.7 | 0.00% |
| **GMV — Ledoit-Wolf (10% Cap)** | 13.45% | 13.12% | 13.44% | 0.84 / 0.82 | 1.15 | −29.21% | 0.45 | 141.94% | 33.1 bps/yr | 14.8 | 0.00% |
| **Equal Risk Contribution (ERC)** | 16.70% | 16.61% | 15.24% | 0.94 / 0.94 | 1.33 | −31.70% | 0.52 | 36.83% | 9.6 bps/yr | 44.1 | 0.00% |
| **Vol-Targeted ERC (10%, Unlev.)** | 12.71% | 12.57% | 11.32% | 0.91 / 0.90 | 1.25 | −24.25% | 0.52 | 57.81% | 13.7 bps/yr | 29.9 | 16.09% |
| **SPY Benchmark (Buy & Hold)** | 13.82% | 13.82% | 17.76% | 0.69 / 0.69 | 0.96 | −33.72% | 0.41 | 0.00% | 0.0 bps/yr | — | 0.00% |

*Turnover is `12 × mean(monthly drift-adjusted one-way turnover)` across the 130 ongoing monthly rebalances; initial 2016-01-04 funding cost is included in NAV and total CAGR drag. ERC achieves exact risk-contribution parity across all 131 rebalances (`max relative RC error = 9.82e-13`).*

![Out-of-Sample Cumulative Wealth and Drawdowns vs. SPY](outputs/charts/01_cumulative_wealth_drawdown.png)

---

### 2. Covariance-Stress Proof (Jagannathan–Ma 2003 / Ledoit–Wolf 2004) & GICS Sector Architecture

In our baseline (`T = 252`, long-only 10% cap), Sample GMV and hand-rolled Ledoit-Wolf (2004) GMV exhibit nearly identical out-of-sample volatility (`13.44%` vs. `13.43%`) even though Ledoit-Wolf cuts the mean covariance condition number **2.85×** (`447.3 → 175.9`) and trims turnover by **8.4 pp** (`150.3% → 141.9%`). That near-parity is the classic **Jagannathan & Ma (2003)** effect: non-negativity and upper weight caps *implicitly shrink* extreme covariance eigenvalues, masking sample estimation error in well-populated (`N/T = 50/252 ≈ 0.20`) windows.

To isolate the true statistical power of **Ledoit & Wolf (2004)** shrinkage, `src/03b_diagnostics.py` stress-tests Sample vs. Ledoit-Wolf GMV across four walk-forward regimes on the exact same 2016–2026 monthly T+1 schedule (gross 0 bps):

| Regime | Estimator | N/T | OOS Ann. Vol | Gross Sharpe | Ann. Turnover (One-Way) | Mean Gross Leverage | Mean LW δ | Mean Cond. κ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **(a) Baseline: T=252, Long-Only (10% Cap)** | Sample | 0.20 | 13.44% | 0.84 | 150.3% | 1.00× | — | 447.3 |
| **(a) Baseline: T=252, Long-Only (10% Cap)** | **Ledoit-Wolf** | 0.20 | **13.43%** | **0.84** | **141.9%** | 1.00× | 0.0733 | **175.9** |
| **(b) High-Noise: T=63, Long-Only (10% Cap)** | Sample | 0.79 | 13.47% | 0.83 | 419.4% | 1.00× | — | 7,116.1 |
| **(b) High-Noise: T=63, Long-Only (10% Cap)** | **Ledoit-Wolf** | 0.79 | **13.41%** | **0.87** | **349.5%** | 1.00× | 0.2265 | **97.4** |
| **(c) Unconstrained L/S: T=252, No Bounds** | Sample | 0.20 | 14.36% | 0.59 | 630.5% | 2.88× | — | 447.3 |
| **(c) Unconstrained L/S: T=252, No Bounds** | **Ledoit-Wolf** | 0.20 | **13.67%** | **0.67** | **421.1%** | **2.29×** | 0.0733 | **175.9** |
| **(d) High-Noise L/S: T=63, No Bounds** | Sample | 0.79 | 24.94% | 0.31 | 5,477.8% | 7.75× | — | 7,116.1 |
| **(d) High-Noise L/S: T=63, No Bounds** | **Ledoit-Wolf** | 0.79 | **13.32%** | **0.73** | **890.4%** | **2.11×** | 0.2265 | **97.4** |

*Economic takeaway:* Once Jagannathan-Ma long-only bounds are removed and the dimensionality ratio climbs to $N/T = 50/63 \approx 0.79$ (Regime d), Sample GMV's ill-conditioned covariance ($\kappa = 7{,}116$) explodes into **24.94% OOS volatility**, **7.75× gross leverage**, **5,478% annual turnover**, and a collapsed **0.31 Sharpe**. Hand-rolled Ledoit-Wolf shrinkage automatically adapts ($\bar{\delta} = 0.2265$, slashing $\kappa$ by **73×** to `97.4`), achieving the **lowest OOS volatility of any regime (`13.32%`)**, cutting turnover **6.2×** (`890.4%`), and more than doubling Sharpe (`0.73`).

**131-Month Average GICS Sector & Cash Allocation (Min–Max Ranges for GMV-LW, ERC & VT-ERC):**

| GICS Sector / Sleeve | # Stocks | EW | IVP | GMV-Sample | GMV-LW (Min–Max) | ERC (Min–Max) | Vol-Tgt ERC (Min–Max) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Information Technology | 8 | 16.0% | 13.3% | 6.5% | 6.6% (0.0%–21.5%) | 13.0% (10.5%–16.7%) | 10.9% (2.3%–16.7%) |
| Financials | 7 | 14.0% | 12.6% | 3.7% | 3.8% (0.0%–15.5%) | 10.1% (8.6%–12.2%) | 8.5% (1.7%–12.0%) |
| Health Care | 7 | 14.0% | 14.6% | 18.8% | 18.8% (1.8%–40.0%) | 15.8% (11.5%–21.0%) | 13.2% (2.8%–20.8%) |
| Consumer Discretionary | 5 | 10.0% | 9.8% | 9.5% | 9.5% (0.0%–16.5%) | 9.3% (7.2%–10.9%) | 7.8% (1.7%–10.9%) |
| Consumer Staples | 5 | 10.0% | 13.2% | 22.9% | 22.6% (5.8%–37.9%) | 13.5% (11.8%–15.4%) | 11.4% (2.2%–15.4%) |
| Industrials | 6 | 12.0% | 11.9% | 9.0% | 9.1% (0.0%–22.9%) | 11.1% (9.2%–13.3%) | 9.3% (2.0%–12.7%) |
| Communication Services | 4 | 8.0% | 7.6% | 10.0% | 10.1% (4.6%–16.1%) | 8.0% (6.5%–9.5%) | 6.7% (1.6%–9.3%) |
| Energy | 3 | 6.0% | 5.4% | 5.1% | 5.0% (0.0%–13.7%) | 5.7% (3.6%–11.9%) | 4.9% (0.8%–11.9%) |
| Utilities | 3 | 6.0% | 7.5% | 13.4% | 13.3% (0.0%–30.0%) | 9.8% (5.5%–16.5%) | 8.3% (1.0%–15.8%) |
| Materials | 2 | 4.0% | 4.0% | 1.1% | 1.2% (0.0%–7.7%) | 3.5% (2.9%–4.3%) | 2.9% (0.6%–4.3%) |
| **Cash (Ken French RF)** | 0 | 0.0% | 0.0% | 0.0% | 0.0% (0.0%–0.0%) | 0.0% (0.0%–0.0%) | **16.1% (0.0%–83.1%)** |

![Covariance Stress Regimes and GICS Sector Allocation](outputs/charts/covariance_stress_and_sectors.png)

![Sample Covariance vs. Ledoit-Wolf GMV Diagnostics](outputs/charts/02_gmv_sample_vs_lw.png)

---

### 3. Ken French 6-Factor Attribution, Active Attribution vs. EW & Ledoit-Wolf (2008) Sharpe Tests

#### (a) Standalone Excess-Return 6-Factor OLS (10 bps Base Case; Exact Overlap `2016-01-05..2026-09-30`, N = 2,700, NW `maxlags = 8`)
| Strategy | Ann. Alpha (t, p) | Mkt-RF β (t) | SMB β (t) | HML β (t) | RMW β (t) | CMA β (t) | Mom β (t) | R² |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Equal-Weight (1/N)** | +3.40% (+3.16, 0.0016) | +0.907 (+58.2) | −0.088 (−6.7) | +0.118 (+9.1) | +0.132 (+8.4) | +0.124 (+4.7) | −0.048 (−6.4) | 0.9463 |
| **Inverse-Volatility (IVP)** | +2.36% (+1.81, 0.0704) | +0.855 (+39.9) | −0.101 (−6.2) | +0.106 (+6.4) | +0.170 (+9.2) | +0.175 (+5.1) | −0.039 (−4.1) | 0.9168 |
| **GMV — Sample Cov** | +1.62% (+0.70, 0.4825) | +0.654 (+17.4) | −0.210 (−8.9) | +0.012 (+0.5) | +0.207 (+7.2) | +0.331 (+6.9) | +0.010 (+0.6) | 0.6889 |
| **GMV — Ledoit-Wolf** | +1.51% (+0.66, 0.5079) | +0.658 (+17.8) | −0.208 (−9.0) | +0.011 (+0.4) | +0.204 (+7.2) | +0.335 (+7.0) | +0.010 (+0.6) | 0.6965 |
| **Equal Risk Contribution** | +2.86% (+2.07, 0.0388) | +0.829 (+34.8) | −0.115 (−7.0) | +0.088 (+5.2) | +0.170 (+8.7) | +0.197 (+5.7) | −0.036 (−3.7) | 0.9018 |
| **Vol-Targeted ERC (10%)** | +2.08% (+1.42, 0.1569) | +0.588 (+31.3) | −0.076 (−4.7) | +0.039 (+2.2) | +0.100 (+4.4) | +0.194 (+6.5) | +0.006 (+0.5) | 0.8132 |
| **SPY Benchmark (0 bps)** | −0.17% (−0.57, 0.5717) | +0.985 (+161.4) | −0.106 (−26.5) | +0.015 (+2.7) | +0.044 (+8.0) | +0.038 (+4.3) | −0.009 (−2.4) | 0.9947 |

#### (b) Active Factor Attribution vs. Equal-Weight (`R_strategy − R_EW`, 10 bps, N = 2,700, NW `maxlags = 8`)
Regressing active returns over Equal-Weight cancels the common average universe return level identically by OLS linearity ($\hat{\alpha}_{\text{active}} = \hat{\alpha}_p - \hat{\alpha}_{\text{EW}}$, $\hat{\beta}_{\text{active}} = \hat{\beta}_p - \hat{\beta}_{\text{EW}}$) while sharpening HAC inference on the spread residual (differential survivorship bias across beta/volatility segments cannot be fully removed without historical delisted-constituent data):

| Strategy (vs. EW) | Ann. Active Ret | Active Alpha (t, p) | ΔMkt-RF (t) | ΔSMB (t) | ΔHML (t) | ΔRMW (t) | ΔCMA (t) | ΔMom (t) | Active R² |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Inverse-Volatility (IVP)** | −1.63% | −1.04% (−2.26, 0.0241) | −0.052 (−8.3) | −0.013 (−2.9) | −0.012 (−2.1) | +0.038 (+7.7) | +0.051 (+5.1) | +0.010 (+3.1) | 0.4698 |
| **GMV — Sample Cov** | −4.71% | −1.78% (−0.94, 0.3491) | −0.253 (−10.8) | −0.122 (−7.5) | −0.105 (−5.8) | +0.075 (+3.8) | +0.207 (+7.0) | +0.058 (+4.6) | 0.5211 |
| **GMV — Ledoit-Wolf** | −4.77% | −1.89% (−1.01, 0.3140) | −0.250 (−10.9) | −0.121 (−7.6) | −0.107 (−6.0) | +0.072 (+3.7) | +0.212 (+7.2) | +0.059 (+4.8) | 0.5266 |
| **Equal Risk Contribution** | −1.45% | −0.53% (−0.84, 0.4031) | −0.078 (−8.7) | −0.028 (−4.8) | −0.030 (−4.6) | +0.038 (+5.7) | +0.073 (+6.4) | +0.012 (+3.1) | 0.4917 |
| **Vol-Targeted ERC (10%)** | −5.55% | −1.32% (−1.29, 0.1987) | −0.319 (−16.5) | +0.012 (+1.1) | −0.078 (−7.3) | −0.032 (−2.2) | +0.070 (+3.8) | +0.054 (+7.6) | 0.7420 |
| **SPY Benchmark (0 bps)** | −2.49% | −3.56% (−3.39, 0.0007) | +0.078 (+3.8) | −0.018 (−1.3) | −0.102 (−6.7) | −0.088 (−4.7) | −0.086 (−3.0) | +0.039 (+4.4) | 0.3978 |

#### (c) Analytical Ledoit-Wolf (2008) HAC Sharpe-Ratio Difference Tests (Full Sample 10 bps, N = 2,737, Bartlett `maxlags = 8`)
| Strategy | Sharpe (10 bps) | ΔSR vs. EW | HAC SE (vs. EW) | z-stat (vs. EW) | p-val (vs. EW) | ΔSR vs. SPY | HAC SE (vs. SPY) | z-stat (vs. SPY) | p-val (vs. SPY) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Equal-Weight (1/N)** | 0.943 | — | — | — | — | +0.254 | 0.090 | +2.81 | 0.0050 |
| **Inverse-Volatility (IVP)** | 0.906 | −0.037 | 0.033 | −1.14 | 0.2550 | +0.216 | 0.109 | +1.98 | 0.0479 |
| **GMV — Sample Cov** | 0.819 | −0.125 | 0.158 | −0.79 | 0.4298 | +0.129 | 0.192 | +0.67 | 0.5002 |
| **GMV — Ledoit-Wolf** | 0.815 | −0.128 | 0.156 | −0.82 | 0.4106 | +0.126 | 0.190 | +0.66 | 0.5078 |
| **Equal Risk Contribution** | 0.935 | −0.008 | 0.046 | −0.17 | 0.8614 | +0.246 | 0.115 | +2.13 | 0.0331 |
| **Vol-Targeted ERC (10%)** | 0.902 | −0.041 | 0.098 | −0.42 | 0.6729 | +0.212 | 0.144 | +1.47 | 0.1412 |
| **SPY Benchmark (0 bps)** | 0.689 | −0.254 | 0.090 | −2.81 | 0.0050 | — | — | — | — |

*Economic takeaway (**DeMiguel, Garlappi & Uppal 2009**; **Ledoit & Wolf 2008**):* Once the common average universe return level is canceled via active attribution against 1/N (bearing in mind that differential survivorship across beta/volatility segments cannot be fully removed without historical delisted-constituent data), **no risk-based optimizer produces statistically positive active alpha** (`−0.53%` to `−1.89%`) or beats 1/N's Sharpe ratio (`all p ≥ 0.255`). Instead, the genuine institutional value of ERC, GMV, and Vol-Targeted ERC lies in **risk engineering**: slashing market beta (`0.907 → 0.588`), loading cleanly onto defensive Quality (`RMW`) and Conservative Investment (`CMA`) factors via Staples/Health Care/Utilities tilts, and cutting crash drawdowns (`−33.72% → −24.25%`) without surrendering statistically distinguishable risk-adjusted efficiency relative to 1/N (`ERC vs. EW: ΔSR = −0.008, p = 0.861`).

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

**Dynamic Vol-Targeting vs. Static Matched-Cash ERC Exposure Control (10 bps, Monthly T+1 Schedule, 2016–2026):**

To test whether monthly 63-day volatility targeting adds genuine downside timing beyond simply holding less equity, `src/03b_diagnostics.py` compares `Vol-Targeted ERC (10%, Unlev.)` against a static matched-average-exposure blend (`83.9% ERC + 16.1% RF`, rebalanced monthly on the exact same schedule at 10 bps):

| Portfolio | Avg. Cash | CAGR (10 bps) | Ann. Vol | Sharpe | Max DD | COVID-19 Max DD | 2022 Bear Max DD | Ann. Turnover |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Dynamic Vol-Targeted ERC (10%, Unlev.)** | 16.09% | 12.57% | 11.32% | 0.902 | −24.25% | −24.21% | −10.79% | 57.8% |
| **Static Matched-Cash ERC (83.9% ERC / 16.1% RF)** | 16.02% | 14.33% | 12.69% | 0.940 | −26.87% | −26.84% | −13.01% | 31.0% |
| **Unscaled ERC (100% Equity Reference)** | 0.00% | 16.61% | 15.24% | 0.935 | −31.70% | −31.67% | −15.53% | 36.8% |
| **Difference (Dynamic − Static Matched-Cash)** | +0.07% | **−1.76%** | **−1.37%** | **−0.038** | **+2.62%** | **+2.63%** | **+2.22%** | +26.8% |

*Ledoit-Wolf (2008) HAC Sharpe-Difference Test (`Dynamic − Static`, $N = 2{,}737$, Bartlett `maxlags = 8`):* **$\Delta\text{SR} = -0.038$**, $\text{HAC SE} = 0.091$, $z = -0.42$, **two-sided $p = 0.6753$**.
*Honest empirical takeaway:* Dynamic volatility targeting genuinely delivers tighter realized volatility (`−1.37 pp`) and shallower left-tail crash drawdowns (`+2.63 pp` in COVID-19, `+2.22 pp` in 2022) than holding the same average cash statically. However, it **does not** improve full-sample Sharpe or CAGR — reactive cash de-risking (peaking at `83.1%` cash after the March 2020 shock) lagged rapid V-shaped recoveries and incurred `+26.8 pp` higher annual turnover, leaving Sharpe slightly lower and statistically indistinguishable from the static blend ($p = 0.6753$). Monthly 63-day unlevered vol targeting acts as a genuine **volatility/tail-risk governor**, not a free-lunch Sharpe enhancer.

---

## Quick Start, Offline CI & End-to-End Reproduction

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Phase 1 — Data ingestion & Zero-Silent-Drop QA gate (reuses cached data/ snapshot unless --refresh)
python src/01_ingest_data.py

# Phase 2A — Monthly T+1 walk-forward portfolio construction & transaction-cost sweep
python src/02_run_backtests.py

# Phase 2B — Ken French 6-factor OLS, Active EW attribution, Ledoit-Wolf (2008) Sharpe tests & crash audits
python src/03_factor_attribution.py

# Phase 2C — 4-regime Covariance-Stress diagnostic, GICS sector breakdown & Vol-Target static-cash control
python src/03b_diagnostics.py

# Phase 3 — 5 publication charts (outputs/charts/) & 7-tab Excel workbook (outputs/portfolio_lab_report.xlsx)
python src/04_export_report.py

# Audit Suite — Full local run (17 tests incl. local data/ snapshot SHA-256 verification)
pytest -v

# Offline CI Mode — Runs on a fresh git checkout with zero data/ and zero network calls (13 tests, 0 warnings)
pytest -v -m "not local_data"
```

GitHub Actions (`.github/workflows/ci.yml`) automatically runs the offline audit suite (`pytest -v -m "not local_data"`) on Python 3.11 on every push and pull request to `main`.

### Reproducibility Note
`yfinance` back-adjusts historical close prices whenever new dividends or splits occur. Downstream scripts consume only the QA-gated snapshot in `data/processed/`, whose SHA-256 digests are locked and tracked in [outputs/phase1/data_manifest.json](outputs/phase1/data_manifest.json). Single-threaded BLAS (`OMP_NUM_THREADS=1`, etc.) is pinned prior to NumPy import, and all statistical tests (including the analytical Ledoit-Wolf 2008 delta-method HAC test) use zero randomness/bootstrap for bit-identical execution.

---

## Repository Layout

```
SPEC.md                              Locked 3-phase specification (v1.2)
requirements.txt                     Pinned Python 3.12 dependencies
pytest.ini                           Pytest configuration & local_data marker registry
.github/workflows/ci.yml             Offline Python 3.11 GitHub Actions CI workflow
src/
  common.py                          Shared config: 50-stock universe, 10 GICS sectors, NYSE calendar, I/O helpers
  01_ingest_data.py                  Phase 1: yfinance + Dartmouth Ken French ingestion & QA gate
  02_run_backtests.py                Phase 2A: 6 core optimizers, drift-adjusted turnover, 0/5/10/25 bps sweep
  03_factor_attribution.py           Phase 2B: Ken French 6F OLS, Active EW attribution, LW (2008) Sharpe tests & crashes
  03b_diagnostics.py                 Phase 2C: 4-regime Covariance-Stress proof, GICS sectors & Vol-Target static-cash control
  04_export_report.py                Phase 3: 5 matplotlib charts & 7-tab Excel workbook export
tests/
  test_portfolio_audit.py            Pytest audit suite (13 offline CI tests + 4 local_data tests, 0 warnings)
data/                                (git-ignored) Raw & QA-gated price/return/factor snapshots
outputs/                             (tracked)
  phase1/                            QA summary, ticker coverage, 6 verified >25% moves, SHA-256 manifest
  phase2/                            Daily returns/NAVs (0/5/10/25 bps), weights, turnover, LW diagnostics
  phase3/                            Newey-West OLS, active EW OLS, LW 2008 Sharpe tests, stress regimes, GICS sectors, vol-target control, crashes
  charts/                            5 publication PNG charts (embedded above & inside Excel)
  portfolio_lab_report.xlsx          Formatted 7-tab Excel workbook with live formulas & embedded charts
```

## References, Data Sources & License
* Jagannathan, R., & Ma, T. (2003). Risk reduction in large portfolios: Why imposing the wrong constraints helps. *Journal of Finance*, 58(4), 1651–1683.
* Ledoit, O., & Wolf, M. (2004). A well-conditioned estimator for large-dimensional covariance matrices. *Journal of Multivariate Analysis*, 88(2), 365–411.
* Ledoit, O., & Wolf, M. (2008). Robust performance hypothesis testing with the Sharpe ratio. *Journal of Empirical Finance*, 15(5), 850–859.
* DeMiguel, V., Garlappi, L., & Uppal, R. (2009). Optimal versus naive diversification: How inefficient is the 1/N portfolio strategy? *Review of Financial Studies*, 22(5), 1915–1953.
* Market Prices: Yahoo Finance via [`yfinance`](https://github.com/ranaroussi/yfinance) (`auto_adjust=True`). Factor Returns: Kenneth R. French Data Library, Tuck School of Business, Dartmouth.
* License: MIT — see [LICENSE](LICENSE).
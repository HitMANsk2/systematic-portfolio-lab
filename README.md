# systematic-portfolio-lab

> **DRAFT** — Phase 1 (data ingestion & QA gate) is implemented. Phases 2–3 are specified in [SPEC.md](SPEC.md) but not yet built.

A 100% deterministic, zero-ML/LLM, zero-look-ahead **US institutional portfolio construction & factor risk-attribution engine**.

* **Universe:** 50 continuously listed US large-caps across 10 GICS sectors, plus SPY as benchmark
* **Period:** 2015-01-01 → 2026-11-20 (2015 is burn-in; 2016–2026 is out-of-sample)
* **Strategies (Phase 2):** Equal-Weight, Inverse-Volatility, GMV-Sample, GMV-Ledoit-Wolf, Equal Risk Contribution, and unlevered 10% vol-targeted ERC (cash earns Ken French RF)
* **Walk-forward:** weights are estimated at month-end *T* using returns up to and including *T*, and traded at the close of *T+1*. Turnover accounts for drift; the cost sweep covers 0/5/10/25 bps one-way.
* **Attribution (Phase 3):** daily Fama-French 5-Factor + Momentum OLS with Newey-West HAC standard errors, a crash-regime audit (COVID-19 2020, the 2022 rate-hike bear market, the Aug 2024 yen-carry unwind), a multi-tab Excel workbook with embedded charts, and a pytest audit suite

> [!WARNING]
> **Survivorship bias:** the universe is today's surviving blue chips, backtested over 2015–2026. Absolute returns and alphas are biased upward. See SPEC §2.1.

## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Phase 1 — download data + run the Zero-Silent-Drop QA gate
python src/01_ingest_data.py            # reuses cached snapshot in data/ if present
python src/01_ingest_data.py --refresh  # force a fresh download
```

The script exits with a non-zero code if any QA check fails. When that happens, the processed files are **not** written.

## Repository layout

```
SPEC.md                  locked design specification (single source of truth)
requirements.txt         pinned dependencies
src/common.py            shared config: universe, dates, paths, NYSE calendar, I/O helpers
src/01_ingest_data.py    Phase 1: yfinance + Ken French ingestion and QA gate
data/                    (git-ignored) raw + processed data snapshot
  raw/yf_adj_close_raw.csv
  raw/kenneth_french/*.zip
  processed/prices_adj_close.csv   QA-gated adjusted closes (51 cols)
  processed/returns_daily.csv      simple daily total returns
  processed/ff5_mom_daily.csv      Mkt-RF, SMB, HML, RMW, CMA, Mom, RF (decimal)
outputs/phase1/          (tracked) QA artefacts
  qa_summary.csv  qa_ticker_coverage.csv  qa_extreme_returns.csv
  qa_stale_runs.csv  qa_report.json  data_manifest.json (SHA-256 of every data file)
```

## Phase 1 — Zero-Silent-Drop QA Gate

| # | Check | Severity |
|---|---|---|
| 1 | All 51 series present (50 stocks + SPY) | FAIL |
| 2 | Price dates match the NYSE session calendar exactly (same set, same count) | FAIL |
| 3 | No NaN, non-positive or infinite prices | FAIL |
| 4 | Every ticker covers the full date span | FAIL |
| 5 | No run of more than 5 identical consecutive closes | FAIL |
| 6 | Every \|daily return\| > 25% is listed for audit and kept in the data | AUDIT |
| 7 | Ken French files are clean: no NaNs or sentinels, matching 5F/Mom dates, NYSE dates only | FAIL |
| 8 | Stock-return dates and factor dates match exactly in the overlap window | FAIL |
| 9 | Ken French publication lag vs. the price end date is reported | AUDIT |

### Reproducibility note
yfinance revises adjusted prices backwards every time a new dividend is paid, so downloading again later can give slightly different history. Downstream phases therefore read only the cached snapshot in `data/`. The SHA-256 fingerprints of that snapshot are tracked in `outputs/phase1/data_manifest.json`.

## Roadmap
- [x] Phase 1 — data ingestion & Zero-Silent-Drop QA gate
- [ ] Phase 2 — portfolio construction, walk-forward backtest, cost sweep
- [ ] Phase 3 — factor attribution, crash audit, Excel report, pytest audit suite

## Data sources
* Yahoo Finance via [`yfinance`](https://github.com/ranaroussi/yfinance) (unofficial; for research use)
* Kenneth R. French Data Library, Tuck School of Business, Dartmouth

## License
MIT — see [LICENSE](LICENSE).
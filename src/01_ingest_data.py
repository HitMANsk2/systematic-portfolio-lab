"""Phase 1 — Data Ingestion & Zero-Silent-Drop QA Gate.

* Pulls daily split/dividend-adjusted closes (yfinance, auto_adjust=True) for the
  50-stock universe + SPY, 2015-01-01 .. 2026-11-20 (inclusive).
* Downloads and parses the official Kenneth French daily 5-Factor (2x3) and daily
  Momentum CSV zips from the Dartmouth data library (percent -> decimal).
* Runs the strict QA gate defined in SPEC.md §3.3. Any FAIL => exit code 1 and the
  processed files consumed by Phase 2/3 are NOT written.

Usage:
    python src/01_ingest_data.py            # use cached snapshot in data/raw if present
    python src/01_ingest_data.py --refresh  # force re-download of prices and factors
"""
from __future__ import annotations

import argparse
import io
import re
import sys
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402  (sets BLAS thread env vars before numpy import)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

log = C.get_logger("phase1")

MAX_RETRIES = 3


# ===========================================================================
# 1. Prices (yfinance)
# ===========================================================================
def _normalise_index(df: pd.DataFrame) -> pd.DataFrame:
    idx = pd.DatetimeIndex(df.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    df = df.copy()
    df.index = idx.normalize()
    df.index.name = "Date"
    return df


def _yf_close(symbols: list[str]) -> pd.DataFrame:
    import yfinance as yf

    raw = yf.download(
        tickers=symbols,
        start=C.START_DATE.strftime("%Y-%m-%d"),
        end=C.YF_END_EXCLUSIVE.strftime("%Y-%m-%d"),
        auto_adjust=True,
        actions=False,
        interval="1d",
        group_by="column",
        progress=False,
        threads=False,
        multi_level_index=True,
    )
    if raw is None or raw.empty:
        return pd.DataFrame(columns=symbols, dtype=float)
    close = raw["Close"]
    if isinstance(close, pd.Series):
        close = close.to_frame(symbols[0])
    close = close.reindex(columns=symbols)
    return _normalise_index(close.astype(float))


def download_prices() -> tuple[pd.DataFrame, dict]:
    import yfinance as yf

    try:
        yf.set_tz_cache_location(str(C.CACHE_DIR))
    except Exception:  # pragma: no cover - cache location is best-effort
        pass

    log.info("Downloading adjusted closes for %d symbols from yfinance ...", len(C.ALL_SYMBOLS))
    close = _yf_close(C.ALL_SYMBOLS)
    retry_log: list[dict] = []

    # Explicit per-ticker retries for any ticker missing or with NaNs.  The retried
    # column replaces the batch column only if it is strictly more complete.  NaNs
    # that survive retries are left in place so the QA gate FAILS (never filled).
    for attempt in range(1, MAX_RETRIES + 1):
        bad = [s for s in C.ALL_SYMBOLS if s not in close.columns or close[s].isna().any()]
        if not bad:
            break
        log.warning("Attempt %d: re-downloading %d incomplete symbol(s): %s", attempt, len(bad), bad)
        for s in bad:
            time.sleep(1.0)
            single = _yf_close([s])
            before = int(close[s].isna().sum()) if s in close.columns else len(close)
            merged_idx = close.index.union(single.index)
            close = close.reindex(merged_idx)
            cand = single[s].reindex(merged_idx) if s in single.columns else pd.Series(np.nan, index=merged_idx)
            after = int(cand.isna().sum())
            if after < before:
                close[s] = cand
            retry_log.append({"attempt": attempt, "symbol": s, "nan_before": before, "nan_after": after,
                              "replaced": after < before})

    close = close.sort_index()
    meta = {
        "source": "Yahoo Finance via yfinance",
        "yfinance_version": yf.__version__,
        "auto_adjust": True,
        "request_start": C.START_DATE,
        "request_end_exclusive": C.YF_END_EXCLUSIVE,
        "downloaded_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "symbols": C.ALL_SYMBOLS,
        "retries": retry_log,
    }
    return close, meta


def get_prices(refresh: bool) -> tuple[pd.DataFrame, dict]:
    if C.RAW_PRICES_FILE.exists() and C.RAW_PRICES_META.exists() and not refresh:
        import json

        log.info("Using cached raw price snapshot %s (pass --refresh to re-download)",
                 C.RAW_PRICES_FILE.relative_to(C.ROOT))
        prices = C.read_timeseries_csv(C.RAW_PRICES_FILE)
        meta = json.loads(C.RAW_PRICES_META.read_text())
        meta["loaded_from_cache"] = True
        return prices, meta
    prices, meta = download_prices()
    C.write_csv(prices, C.RAW_PRICES_FILE)
    C.write_json(meta, C.RAW_PRICES_META)
    meta["loaded_from_cache"] = False
    # Reload from disk so the in-memory frame is exactly what downstream will see.
    return C.read_timeseries_csv(C.RAW_PRICES_FILE), meta


# ===========================================================================
# 2. Kenneth French factors
# ===========================================================================
def download_kf(refresh: bool) -> dict[str, Path]:
    import requests

    paths: dict[str, Path] = {}
    for key, fname in C.KF_FILES.items():
        dest = C.KF_RAW_DIR / fname
        if dest.exists() and not refresh:
            log.info("Using cached Ken French file %s", dest.relative_to(C.ROOT))
        else:
            url = C.KF_BASE_URL + fname
            log.info("Downloading %s", url)
            resp = requests.get(url, timeout=60)
            resp.raise_for_status()
            if not resp.content.startswith(b"PK"):
                raise RuntimeError(f"{url} did not return a zip archive")
            dest.write_bytes(resp.content)
        paths[key] = dest
    return paths


_DATA_ROW = re.compile(r"^\s*(\d{8})\s*,(.*)$")


def parse_kf_zip(path: Path, expected_cols: list[str]) -> tuple[pd.DataFrame, dict]:
    """Parse a Ken French daily CSV zip without third-party readers.

    Returns decimal daily returns indexed by date, plus parse metadata.
    """
    with zipfile.ZipFile(path) as zf:
        members = [m for m in zf.namelist() if m.lower().endswith(".csv")]
        if len(members) != 1:
            raise RuntimeError(f"{path.name}: expected exactly 1 CSV, found {members}")
        text = zf.read(members[0]).decode("latin-1")

    lines = text.splitlines()
    data_idx = [i for i, ln in enumerate(lines) if _DATA_ROW.match(ln)]
    if not data_idx:
        raise RuntimeError(f"{path.name}: no daily data rows found")
    first, last = data_idx[0], data_idx[-1]
    # Daily files contain a single contiguous block of YYYYMMDD rows.
    if data_idx != list(range(first, last + 1)):
        raise RuntimeError(f"{path.name}: daily data block is not contiguous")

    header_line = next(lines[i] for i in range(first - 1, -1, -1) if lines[i].strip())
    header = [h.strip() for h in header_line.split(",")][1:]
    if header != expected_cols:
        raise RuntimeError(f"{path.name}: header {header} != expected {expected_cols}")

    dates, rows = [], []
    for ln in lines[first:last + 1]:
        m = _DATA_ROW.match(ln)
        vals = [v.strip() for v in m.group(2).split(",")]
        if len(vals) != len(expected_cols):
            raise RuntimeError(f"{path.name}: malformed row {ln!r}")
        dates.append(m.group(1))
        rows.append([float(v) for v in vals])

    pct = pd.DataFrame(rows, columns=expected_cols,
                       index=pd.DatetimeIndex(pd.to_datetime(dates, format="%Y%m%d"), name="Date"))
    n_sentinel = int(((pct <= -99.99) | (pct >= 999)).sum().sum())
    dec = pct / 100.0
    meta = {
        "file": path.name,
        "csv_member": members[0],
        "sha256": C.sha256_file(path),
        "rows_total": len(dec),
        "first_date": dec.index.min(),
        "last_date": dec.index.max(),
        "n_sentinel_values": n_sentinel,
        "n_nan": int(dec.isna().sum().sum()),
        "duplicate_dates": int(dec.index.duplicated().sum()),
        "monotonic_dates": bool(dec.index.is_monotonic_increasing),
    }
    return dec, meta


# ===========================================================================
# 3. QA gate
# ===========================================================================
def stale_runs(series: pd.Series) -> list[tuple[pd.Timestamp, pd.Timestamp, int]]:
    """All runs of identical consecutive closes; returns (start, end, n_identical_closes)."""
    v = series.to_numpy(dtype=float)
    same = np.zeros(len(v), dtype=bool)
    same[1:] = np.isclose(v[1:], v[:-1], rtol=C.STALE_REL_TOL, atol=0.0) & np.isfinite(v[1:]) & np.isfinite(v[:-1])
    runs, i, n = [], 1, len(v)
    while i < n:
        if same[i]:
            j = i
            while j + 1 < n and same[j + 1]:
                j += 1
            runs.append((series.index[i - 1], series.index[j], j - i + 2))
            i = j + 1
        else:
            i += 1
    return runs


def run_qa(prices_raw: pd.DataFrame, factors_full: pd.DataFrame, ff5_meta: dict, mom_meta: dict,
           ff5_full: pd.DataFrame, mom_full: pd.DataFrame) -> dict:
    checks: list[dict] = []

    def add(check: str, passed: bool | None, detail: str, severity: str = "FAIL") -> None:
        status = "AUDIT" if passed is None else ("PASS" if passed else "FAIL")
        checks.append({"check": check, "status": status, "severity": severity, "detail": detail})

    # --- rows beyond the requested window are reported, never silently dropped
    out_of_window = prices_raw.index[(prices_raw.index < C.START_DATE) | (prices_raw.index > C.END_DATE)]
    add("0. Request window", len(out_of_window) == 0,
        f"{len(out_of_window)} row(s) outside {C.START_DATE.date()}..{C.END_DATE.date()}"
        + (f": {[d.date().isoformat() for d in out_of_window]}" if len(out_of_window) else ""))
    prices = prices_raw.loc[(prices_raw.index >= C.START_DATE) & (prices_raw.index <= C.END_DATE)]

    # --- 1. ticker coverage
    present = [s for s in C.ALL_SYMBOLS if s in prices.columns and prices[s].notna().any()]
    missing_syms = sorted(set(C.ALL_SYMBOLS) - set(present))
    n_stock = sum(s in present for s in C.TICKERS)
    add("1. Ticker coverage", not missing_syms,
        f"stocks {n_stock}/50, benchmark SPY {'1/1' if C.BENCHMARK in present else '0/1'}"
        + (f"; missing: {missing_syms}" if missing_syms else ""))
    prices = prices.reindex(columns=C.ALL_SYMBOLS)

    # --- 2. NYSE calendar
    sessions = C.nyse_sessions()
    miss_days = sessions.difference(prices.index)
    extra_days = prices.index.difference(sessions)
    add("2. NYSE trading-day calendar",
        len(miss_days) == 0 and len(extra_days) == 0 and len(prices.index) == len(sessions),
        f"expected {len(sessions)} XNYS sessions {sessions[0].date()}..{sessions[-1].date()}, "
        f"got {len(prices.index)}; missing {len(miss_days)}, extra {len(extra_days)}"
        + (f"; missing={[d.date().isoformat() for d in miss_days[:10]]}" if len(miss_days) else "")
        + (f"; extra={[d.date().isoformat() for d in extra_days[:10]]}" if len(extra_days) else ""))

    # --- 3. missing / invalid values (on the exact NYSE grid: missing rows count as NaN)
    grid = prices.reindex(sessions)
    n_cells = grid.size
    n_nan = int(grid.isna().sum().sum())
    n_nonpos = int((grid <= 0).sum().sum())
    n_inf = int(np.isinf(grid.to_numpy(dtype=float)).sum())
    add("3. Missing / invalid values", n_nan == 0 and n_nonpos == 0 and n_inf == 0,
        f"{n_cells:,} cells (51 x {len(sessions)}): NaN={n_nan}, non-positive={n_nonpos}, inf={n_inf}")

    # --- returns (simple, from adjusted closes; NO fill)
    rets = grid.pct_change(fill_method=None).iloc[1:]

    # --- per-ticker table, 4. spans, 5. stale, 6. extremes
    cov_rows, stale_rows, ext_rows = [], [], []
    for s in C.ALL_SYMBOLS:
        col = grid[s]
        valid = col.dropna()  # used only for reporting the observed span; NaNs already counted above
        runs = stale_runs(col)
        max_run = max((r[2] for r in runs), default=1)
        for (a, b, k) in runs:
            if k > C.STALE_RUN_MAX:
                stale_rows.append({"ticker": s, "start": a, "end": b, "identical_closes": k,
                                   "price": float(col.loc[a])})
        r = rets[s]
        ext = r[r.abs() > C.EXTREME_RET_THRESHOLD]
        for d, v in ext.items():
            prev_d = grid.index[grid.index.get_loc(d) - 1]
            ext_rows.append({"date": d, "ticker": s, "sector": C.TICKER_SECTOR.get(s, "Benchmark"),
                             "prev_date": prev_d, "prev_close": float(grid.at[prev_d, s]),
                             "close": float(grid.at[d, s]), "return": float(v)})
        span_ok = (len(valid) > 0 and valid.index[0] == sessions[0] and valid.index[-1] == sessions[-1])
        row_ok = span_ok and col.isna().sum() == 0 and (col <= 0).sum() == 0 and max_run <= C.STALE_RUN_MAX
        cov_rows.append({
            "ticker": s, "sector": C.TICKER_SECTOR.get(s, "Benchmark"),
            "first_date": valid.index[0] if len(valid) else pd.NaT,
            "last_date": valid.index[-1] if len(valid) else pd.NaT,
            "n_obs": int(len(valid)), "n_expected": len(sessions), "n_nan": int(col.isna().sum()),
            "max_identical_run": int(max_run), "n_extreme_gt25pct": int(len(ext)),
            "min_ret": float(r.min()), "max_ret": float(r.max()),
            "ann_vol": float(r.std(ddof=1) * np.sqrt(C.TRADING_DAYS)),
            "status": "PASS" if row_ok else "FAIL",
        })
    coverage = pd.DataFrame(cov_rows)
    bad_span = coverage.loc[(coverage["first_date"] != sessions[0]) | (coverage["last_date"] != sessions[-1]), "ticker"].tolist()
    add("4. Per-ticker date span", not bad_span,
        f"all 51 series span {sessions[0].date()}..{sessions[-1].date()}" if not bad_span else f"bad span: {bad_span}")
    stale_df = pd.DataFrame(stale_rows, columns=["ticker", "start", "end", "identical_closes", "price"])
    add("5. Stale prices (>5 identical closes)", stale_df.empty,
        f"max identical-close run across universe = {int(coverage['max_identical_run'].max())}; "
        f"{len(stale_df)} flagged run(s)")
    ext_df = pd.DataFrame(ext_rows, columns=["date", "ticker", "sector", "prev_date", "prev_close", "close", "return"])
    ext_df = ext_df.sort_values(["date", "ticker"]).reset_index(drop=True)
    add("6. Extreme |daily return| > 25%", None,
        f"{len(ext_df)} event(s) listed for audit (kept, not dropped)", severity="AUDIT")

    # --- 7. Ken French integrity
    ff5_w = ff5_full.loc[ff5_full.index >= C.START_DATE]
    mom_w = mom_full.loc[mom_full.index >= C.START_DATE]
    same_dates_full = ff5_full.index.equals(mom_full.index[mom_full.index >= ff5_full.index.min()])
    same_dates_win = ff5_w.index.equals(mom_w.index)
    kf = factors_full.loc[factors_full.index >= C.START_DATE]
    kf_end = kf.index.max()
    kf_sessions = C.nyse_sessions(C.START_DATE, min(kf_end, C.END_DATE))
    kf_in_win = kf.loc[kf.index <= C.END_DATE]
    kf_not_session = kf_in_win.index.difference(sessions)
    kf_missing_session = kf_sessions.difference(kf_in_win.index)
    kf_bad = int(kf.isna().sum().sum()) + ff5_meta["n_sentinel_values"] + mom_meta["n_sentinel_values"]
    kf_dupes = ff5_meta["duplicate_dates"] + mom_meta["duplicate_dates"]
    rf_neg = int((kf["RF"] < 0).sum())
    max_abs = float(kf.abs().max().max())
    add("7. Ken French factor integrity",
        same_dates_win and kf_bad == 0 and kf_dupes == 0 and len(kf_not_session) == 0
        and len(kf_missing_session) == 0 and ff5_meta["monotonic_dates"] and mom_meta["monotonic_dates"]
        and rf_neg == 0 and max_abs < 0.25,
        f"5F/Mom identical dates since 2015: {same_dates_win} (since 5F start {ff5_full.index.min().date()}: {same_dates_full}); "
        f"NaN+sentinel={kf_bad}; dup dates={kf_dupes}; non-NYSE dates={len(kf_not_session)}; "
        f"NYSE sessions missing in KF span={len(kf_missing_session)}; RF<0: {rf_neg}; max|factor|={max_abs:.4f}")

    # --- 8. exact stock-return <-> factor overlap
    ov_start = rets.index.min()
    ov_end = min(rets.index.max(), kf_end)
    r_dates = rets.index[(rets.index >= ov_start) & (rets.index <= ov_end)]
    k_dates = kf.index[(kf.index >= ov_start) & (kf.index <= ov_end)]
    only_r = r_dates.difference(k_dates)
    only_k = k_dates.difference(r_dates)
    add("8. Stock-return / factor date overlap",
        len(only_r) == 0 and len(only_k) == 0 and kf.index.min() <= ov_start,
        f"overlap {ov_start.date()}..{ov_end.date()}: {len(r_dates)} return days vs {len(k_dates)} factor days; "
        f"only-in-returns={len(only_r)}, only-in-factors={len(only_k)}")

    # --- 9. publication lag (audit)
    lag_sessions = sessions[sessions > kf_end]
    lag_cal_days = (C.END_DATE - kf_end).days
    add("9. Ken French publication lag", None,
        f"KF end {kf_end.date()} vs price end {C.END_DATE.date()}: lag = {len(lag_sessions)} NYSE sessions "
        f"({lag_cal_days} calendar days). Regressions use overlap only; RF carried forward on lag days (SPEC §3.2)",
        severity="AUDIT")

    summary = pd.DataFrame(checks)
    gate_pass = bool((summary["status"] != "FAIL").all())
    return {
        "summary": summary, "coverage": coverage, "stale": stale_df, "extremes": ext_df,
        "prices": grid, "returns": rets, "factors": kf_in_win, "sessions": sessions,
        "kf_end": kf_end, "lag_sessions": len(lag_sessions), "lag_cal_days": lag_cal_days,
        "overlap": (ov_start, ov_end, len(r_dates)), "gate_pass": gate_pass,
    }


# ===========================================================================
# 4. Reporting
# ===========================================================================
def print_report(qa: dict, ff5_meta: dict, mom_meta: dict, price_meta: dict) -> None:
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.max_rows", 200)
    pd.set_option("display.max_colwidth", 140)
    bar = "=" * 120
    print(f"\n{bar}\nPHASE 1 — ZERO-SILENT-DROP QA GATE  |  window {C.START_DATE.date()} .. {C.END_DATE.date()}"
          f"  |  prices {'from cache' if price_meta.get('loaded_from_cache') else 'freshly downloaded'}"
          f" ({price_meta.get('downloaded_at_utc')})\n{bar}")
    print(qa["summary"][["check", "status", "detail"]].to_string(index=False))

    print(f"\n{bar}\nTICKER COVERAGE (51 series = 50 stocks + SPY)\n{bar}")
    cov = qa["coverage"].copy()
    for c in ("first_date", "last_date"):
        cov[c] = pd.to_datetime(cov[c]).dt.strftime("%Y-%m-%d")
    for c in ("min_ret", "max_ret", "ann_vol"):
        cov[c] = cov[c].map(lambda x: f"{x:+.2%}" if c != "ann_vol" else f"{x:.1%}")
    print(cov.to_string(index=False))

    print(f"\n{bar}\nEXTREME SINGLE-DAY MOVES |r| > 25% (listed for audit, retained in data)\n{bar}")
    ext = qa["extremes"]
    if ext.empty:
        print("None.")
    else:
        e = ext.copy()
        for c in ("date", "prev_date"):
            e[c] = pd.to_datetime(e[c]).dt.strftime("%Y-%m-%d")
        e["prev_close"] = e["prev_close"].map(lambda x: f"{x:.4f}")
        e["close"] = e["close"].map(lambda x: f"{x:.4f}")
        e["return"] = e["return"].map(lambda x: f"{x:+.2%}")
        print(e.to_string(index=False))

    print(f"\n{bar}\nKEN FRENCH FACTOR COVERAGE\n{bar}")
    kf = qa["factors"]
    ov_start, ov_end, n_ov = qa["overlap"]
    rows = [
        ("5-Factor file", ff5_meta["file"], f"{ff5_meta['first_date'].date()} .. {ff5_meta['last_date'].date()}",
         f"{ff5_meta['rows_total']:,} rows"),
        ("Momentum file", mom_meta["file"], f"{mom_meta['first_date'].date()} .. {mom_meta['last_date'].date()}",
         f"{mom_meta['rows_total']:,} rows"),
        ("Stored window", "ff5_mom_daily.csv", f"{kf.index.min().date()} .. {kf.index.max().date()}",
         f"{len(kf):,} rows x {kf.shape[1]} cols"),
        ("Stock/factor overlap", "exact date match", f"{ov_start.date()} .. {ov_end.date()}", f"{n_ov:,} days"),
        ("KF coverage END DATE", "vs price end 2026-11-20", f"{qa['kf_end'].date()}",
         f"lag {qa['lag_sessions']} NYSE sessions / {qa['lag_cal_days']} cal. days"),
    ]
    print(pd.DataFrame(rows, columns=["item", "source", "date span", "size"]).to_string(index=False))
    stats = pd.DataFrame({
        "mean_ann": kf.mean() * C.TRADING_DAYS,
        "vol_ann": kf.std(ddof=1) * np.sqrt(C.TRADING_DAYS),
        "min_daily": kf.min(), "max_daily": kf.max(),
    }).T
    print("\nFactor sanity stats (decimal, 2015-01-02 .. KF end):")
    print(stats.map(lambda x: f"{x:+.4f}").to_string())

    verdict = "PASSED" if qa["gate_pass"] else "FAILED"
    n_fail = int((qa["summary"]["status"] == "FAIL").sum())
    print(f"\n{bar}\nPHASE 1 QA GATE {verdict}  ({n_fail} failing check(s))\n{bar}\n")


def write_outputs(qa: dict, ff5_meta: dict, mom_meta: dict, price_meta: dict) -> dict:
    out = C.PHASE1_OUT
    qa["summary"].to_csv(out / "qa_summary.csv", index=False, lineterminator="\n")
    qa["coverage"].to_csv(out / "qa_ticker_coverage.csv", index=False, date_format="%Y-%m-%d", lineterminator="\n")
    qa["extremes"].to_csv(out / "qa_extreme_returns.csv", index=False, date_format="%Y-%m-%d", lineterminator="\n")
    qa["stale"].to_csv(out / "qa_stale_runs.csv", index=False, date_format="%Y-%m-%d", lineterminator="\n")

    manifest_files = {}
    if qa["gate_pass"]:
        C.write_csv(qa["prices"], C.PRICES_FILE)
        C.write_csv(qa["returns"], C.RETURNS_FILE)
        C.write_csv(qa["factors"], C.FACTORS_FILE)
        for p in (C.PRICES_FILE, C.RETURNS_FILE, C.FACTORS_FILE):
            df = C.read_timeseries_csv(p)
            manifest_files[str(p.relative_to(C.ROOT))] = {
                "sha256": C.sha256_file(p), "rows": len(df), "cols": df.shape[1],
                "first_date": df.index.min(), "last_date": df.index.max(),
            }
    for p in [C.RAW_PRICES_FILE, *(C.KF_RAW_DIR / f for f in C.KF_FILES.values())]:
        manifest_files[str(p.relative_to(C.ROOT))] = {"sha256": C.sha256_file(p)}

    import pandas_market_calendars as mcal
    import yfinance as yf

    manifest = {
        "phase": 1,
        "gate_pass": qa["gate_pass"],
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "window": {"start": C.START_DATE, "end": C.END_DATE, "nyse_sessions": len(qa["sessions"])},
        "price_download": {k: v for k, v in price_meta.items() if k != "symbols"},
        "kenneth_french": {"ff5": ff5_meta, "mom": mom_meta, "coverage_end": qa["kf_end"],
                           "lag_nyse_sessions": qa["lag_sessions"], "lag_calendar_days": qa["lag_cal_days"]},
        "versions": {"python": sys.version.split()[0], "pandas": pd.__version__, "numpy": np.__version__,
                     "yfinance": yf.__version__, "pandas_market_calendars": mcal.__version__},
        "files": manifest_files,
    }
    C.write_json(manifest, out / "data_manifest.json")
    report = {
        "gate_pass": qa["gate_pass"],
        "checks": qa["summary"].to_dict(orient="records"),
        "n_extreme_events": len(qa["extremes"]),
        "n_stale_runs": len(qa["stale"]),
        "kf_coverage_end": qa["kf_end"],
        "overlap": {"start": qa["overlap"][0], "end": qa["overlap"][1], "days": qa["overlap"][2]},
    }
    C.write_json(report, out / "qa_report.json")
    return manifest


# ===========================================================================
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--refresh", action="store_true", help="force re-download of prices and factors")
    args = ap.parse_args()

    C.ensure_dirs()
    prices_raw, price_meta = get_prices(args.refresh)
    kf_paths = download_kf(args.refresh)
    ff5, ff5_meta = parse_kf_zip(kf_paths["ff5"], C.FF5_COLUMNS)
    mom, mom_meta = parse_kf_zip(kf_paths["mom"], C.MOM_COLUMNS)

    # Inner alignment ONLY for building the combined table; any date mismatch between
    # the two files is caught explicitly by QA check 7 (not silently dropped).
    common_idx = ff5.index.intersection(mom.index)
    factors = pd.concat([ff5.loc[common_idx], mom.loc[common_idx]], axis=1)[C.FACTOR_COLUMNS]

    qa = run_qa(prices_raw, factors, ff5_meta, mom_meta, ff5, mom)
    write_outputs(qa, ff5_meta, mom_meta, price_meta)
    print_report(qa, ff5_meta, mom_meta, price_meta)
    if not qa["gate_pass"]:
        log.error("QA gate FAILED — processed data NOT written. See outputs/phase1/qa_summary.csv")
        return 1
    log.info("QA gate PASSED — processed data written to %s", C.PROCESSED_DIR.relative_to(C.ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())

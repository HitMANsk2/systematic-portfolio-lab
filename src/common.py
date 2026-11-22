"""Shared configuration and helpers for the systematic-portfolio-lab engine.

Everything here is deterministic. See SPEC.md for the locked design.
"""
from __future__ import annotations

import os

# Pin BLAS / OpenMP threads BEFORE numpy is imported anywhere so floating-point
# reductions are bit-for-bit reproducible across runs (SPEC §0).
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "1")

import hashlib
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
KF_RAW_DIR = RAW_DIR / "kenneth_french"
PROCESSED_DIR = DATA_DIR / "processed"
CACHE_DIR = DATA_DIR / ".yf_cache"
OUTPUTS_DIR = ROOT / "outputs"
PHASE1_OUT = OUTPUTS_DIR / "phase1"

# Raw snapshot files
RAW_PRICES_FILE = RAW_DIR / "yf_adj_close_raw.csv"
RAW_PRICES_META = RAW_DIR / "yf_download_meta.json"

# Processed, QA-gated files consumed by Phase 2 / 3
PRICES_FILE = PROCESSED_DIR / "prices_adj_close.csv"
RETURNS_FILE = PROCESSED_DIR / "returns_daily.csv"
FACTORS_FILE = PROCESSED_DIR / "ff5_mom_daily.csv"

# ---------------------------------------------------------------------------
# Sample period (SPEC §1)
# ---------------------------------------------------------------------------
START_DATE = pd.Timestamp("2015-01-01")
END_DATE = pd.Timestamp("2026-11-20")           # inclusive
YF_END_EXCLUSIVE = END_DATE + pd.Timedelta(days=1)
BURN_IN_END = pd.Timestamp("2015-12-31")
OOS_START = pd.Timestamp("2016-01-01")
TRADING_DAYS = 252

# ---------------------------------------------------------------------------
# Universe (SPEC §2) — 50 stocks, 10 GICS sectors, + SPY benchmark
# ---------------------------------------------------------------------------
SECTORS: dict[str, list[str]] = {
    "Information Technology": ["AAPL", "MSFT", "NVDA", "AVGO", "ORCL", "CRM", "CSCO", "IBM"],
    "Financials": ["JPM", "BAC", "WFC", "GS", "MS", "BLK", "AXP"],
    "Health Care": ["UNH", "JNJ", "LLY", "MRK", "ABBV", "TMO", "AMGN"],
    "Consumer Discretionary": ["AMZN", "HD", "MCD", "NKE", "LOW"],
    "Consumer Staples": ["WMT", "PG", "KO", "PEP", "COST"],
    "Industrials": ["CAT", "HON", "UNP", "UPS", "DE", "LMT"],
    "Communication Services": ["GOOGL", "META", "DIS", "VZ"],
    "Energy": ["XOM", "CVX", "COP"],
    "Utilities": ["NEE", "DUK", "SO"],
    "Materials": ["APD", "SHW"],
}
TICKERS: list[str] = [t for names in SECTORS.values() for t in names]
TICKER_SECTOR: dict[str, str] = {t: s for s, names in SECTORS.items() for t in names}
BENCHMARK = "SPY"
ALL_SYMBOLS: list[str] = TICKERS + [BENCHMARK]

assert len(TICKERS) == 50 and len(set(TICKERS)) == 50, "Universe must be 50 unique tickers"
assert len(SECTORS) == 10, "Universe must span 10 GICS sectors"

# ---------------------------------------------------------------------------
# Kenneth French data library (official Dartmouth host)
# ---------------------------------------------------------------------------
KF_BASE_URL = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
KF_FILES: dict[str, str] = {
    "ff5": "F-F_Research_Data_5_Factors_2x3_daily_CSV.zip",
    "mom": "F-F_Momentum_Factor_daily_CSV.zip",
}
FF5_COLUMNS = ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF"]
MOM_COLUMNS = ["Mom"]
FACTOR_COLUMNS = ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom", "RF"]

# ---------------------------------------------------------------------------
# QA thresholds (SPEC §3.3)
# ---------------------------------------------------------------------------
STALE_RUN_MAX = 5              # a run of MORE than 5 identical closes fails
STALE_REL_TOL = 1e-8
EXTREME_RET_THRESHOLD = 0.25   # |r| > 25% is listed for audit

# Strategy constants (Phase 2, locked in SPEC §4 — referenced here for one source)
COV_WINDOW = 252
COV_MIN_OBS = 250
VOL_TARGET_WINDOW = 63
VOL_TARGET = 0.10
GMV_MAX_WEIGHT = 0.10
COST_BPS_GRID = [0, 5, 10, 25]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s",
                                               "%H:%M:%S"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


def ensure_dirs() -> None:
    for d in (RAW_DIR, KF_RAW_DIR, PROCESSED_DIR, CACHE_DIR, PHASE1_OUT):
        d.mkdir(parents=True, exist_ok=True)


def nyse_sessions(start: pd.Timestamp = START_DATE, end: pd.Timestamp = END_DATE) -> pd.DatetimeIndex:
    """Exact NYSE (XNYS) trading sessions in [start, end], tz-naive, normalised."""
    import pandas_market_calendars as mcal

    cal = mcal.get_calendar("NYSE")
    sched = cal.schedule(start_date=start.strftime("%Y-%m-%d"), end_date=end.strftime("%Y-%m-%d"))
    idx = pd.DatetimeIndex(sched.index).tz_localize(None).normalize()
    idx.name = "Date"
    return idx


def month_end_sessions(sessions: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Last NYSE session of each calendar month contained in `sessions`."""
    s = pd.Series(sessions, index=sessions)
    return pd.DatetimeIndex(s.groupby([sessions.year, sessions.month]).max().values, name="Date")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_csv(df: pd.DataFrame, path: Path) -> None:
    """Deterministic, lossless CSV writer (shortest round-trip float repr, ISO dates, LF)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, date_format="%Y-%m-%d", lineterminator="\n")


def read_timeseries_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0, parse_dates=True, float_precision="round_trip")
    df.index = pd.DatetimeIndex(df.index).normalize()
    df.index.name = "Date"
    return df


def write_json(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    def _default(o):
        if isinstance(o, (pd.Timestamp,)):
            return o.strftime("%Y-%m-%d")
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, (np.bool_,)):
            return bool(o)
        raise TypeError(f"Not JSON serialisable: {type(o)}")

    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(obj, fh, indent=2, sort_keys=False, default=_default)
        fh.write("\n")


def load_prices() -> pd.DataFrame:
    return read_timeseries_csv(PRICES_FILE)[ALL_SYMBOLS]


def load_returns() -> pd.DataFrame:
    return read_timeseries_csv(RETURNS_FILE)[ALL_SYMBOLS]


def load_factors() -> pd.DataFrame:
    return read_timeseries_csv(FACTORS_FILE)[FACTOR_COLUMNS]

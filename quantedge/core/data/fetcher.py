"""
Data fetcher — wraps yfinance with caching so you don't burn API calls.
Run locally: pip install yfinance pandas numpy
"""

import os
import json
import hashlib
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path

CACHE_DIR = Path(__file__).parent / "cache"
CACHE_DIR.mkdir(exist_ok=True)


def _cache_path(ticker: str, start: str, end: str) -> Path:
    key = hashlib.md5(f"{ticker}{start}{end}".encode()).hexdigest()[:10]
    return CACHE_DIR / f"{ticker}_{key}.parquet"


def fetch_ohlcv(
    ticker: str,
    start: str = "2018-01-01",
    end: str | None = None,
    use_cache: bool = True,
) -> pd.DataFrame:
    """
    Fetch OHLCV data for a ticker.

    Returns a DataFrame with columns:
        Open, High, Low, Close, Volume, Adj Close
    Index: DatetimeIndex (UTC)

    Args:
        ticker:    e.g. "AAPL", "MSFT", "SPY"
        start:     ISO date string "YYYY-MM-DD"
        end:       ISO date string, defaults to today
        use_cache: skip download if parquet cache exists
    """
    end_str = end or datetime.today().strftime("%Y-%m-%d")
    cache_file = _cache_path(ticker, start, end_str)

    if use_cache and cache_file.exists():
        # Check if the cache file is from today. If so, it's fresh enough.
        mtime = datetime.fromtimestamp(cache_file.stat().st_mtime).date()
        if mtime == datetime.today().date():
            print(f"[cache] Loading {ticker} from {cache_file.name} (fresh)")
            return pd.read_parquet(cache_file)
        else:
            print(f"[cache] Cache for {ticker} is stale ({mtime}). Refreshing...")

    try:
        import yfinance as yf
        download_end = end or (datetime.today() + timedelta(days=1)).strftime("%Y-%m-%d")
        print(f"[fetch] Downloading {ticker} {start} -> {download_end}")
        df = yf.download(ticker, start=start, end=download_end, auto_adjust=True, progress=False)
        if df.empty:
            raise ValueError(f"No data returned for {ticker}")
        # Fix for newer yfinance versions that return MultiIndex columns
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df.index = pd.to_datetime(df.index, utc=True)
        if use_cache:
            df.to_parquet(cache_file)
        return df
    except ImportError:
        raise ImportError("Run: pip install yfinance")


def fetch_multiple(
    tickers: list[str],
    start: str = "2018-01-01",
    end: str | None = None,
) -> dict[str, pd.DataFrame]:
    """Fetch OHLCV for multiple tickers. Returns {ticker: DataFrame}."""
    return {t: fetch_ohlcv(t, start, end) for t in tickers}


def load_csv(path: str) -> pd.DataFrame:
    """
    Load your own CSV data if you have a custom data source.
    Expected columns: Date, Open, High, Low, Close, Volume
    """
    df = pd.read_csv(path, parse_dates=["Date"], index_col="Date")
    df.index = pd.to_datetime(df.index, utc=True)
    return df

"""
News fetcher — pulls headlines for a ticker from two free sources:
  1. yfinance .news  (primary — built-in, no API key)
  2. Google News RSS (fallback via feedparser)

Results are cached to disk as JSON so repeat runs don't re-fetch.

Usage:
    from core.sentiment.news_fetcher import fetch_news
    headlines = fetch_news("AAPL", max_items=50)
"""

import json
import hashlib
import time
from datetime import datetime, timezone
from pathlib import Path

import yfinance as yf

CACHE_DIR = Path(__file__).parent / "cache"
CACHE_DIR.mkdir(exist_ok=True)

# Cache for 12 hours — news doesn't need to refresh every run
CACHE_TTL_SECONDS = 12 * 3600


def _cache_path(ticker: str) -> Path:
    key = hashlib.md5(ticker.encode()).hexdigest()[:8]
    return CACHE_DIR / f"news_{ticker}_{key}.json"


def _load_cache(ticker: str) -> list[dict] | None:
    path = _cache_path(ticker)
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    age = time.time() - data.get("fetched_at", 0)
    if age > CACHE_TTL_SECONDS:
        return None
    return data["headlines"]


def _save_cache(ticker: str, headlines: list[dict]) -> None:
    path = _cache_path(ticker)
    path.write_text(
        json.dumps({"fetched_at": time.time(), "headlines": headlines}, ensure_ascii=False),
        encoding="utf-8",
    )


def _fetch_yfinance(ticker: str, max_items: int) -> list[dict]:
    """Pull news from yfinance (most reliable, no API key needed)."""
    headlines = []
    try:
        t = yf.Ticker(ticker)
        news = t.news or []
        for item in news[:max_items]:
            content = item.get("content", {})
            if not content:
                continue
                
            title = content.get("title", "")
            if not title:
                continue
                
            # Parse new pubDate format (ISO string)
            pub = content.get("pubDate", "")
            try:
                dt = pub[:10] if pub else "unknown" # YYYY-MM-DD
            except Exception:
                dt = "unknown"
                
            provider = content.get("provider", {}).get("displayName", "yfinance")
            
            headlines.append({
                "title":  title,
                "date":   dt,
                "source": provider,
            })
    except Exception as e:
        print(f"[news] yfinance fetch failed for {ticker}: {e}")
    return headlines


def _fetch_google_rss(ticker: str, max_items: int) -> list[dict]:
    """Fallback: Google News RSS feed."""
    headlines = []
    try:
        import feedparser
        url = f"https://news.google.com/rss/search?q={ticker}+news&hl=en-US&gl=US&ceid=US:en"
        # Add User-Agent to prevent bot-blocking
        user_agent = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
        feed = feedparser.parse(url, agent=user_agent)
        for entry in feed.entries[:max_items]:
            pub = entry.get("published", "")
            try:
                dt = datetime(*entry.published_parsed[:3]).strftime("%Y-%m-%d") if entry.get("published_parsed") else "unknown"
            except Exception:
                dt = "unknown"
            title = entry.get("title", "")
            if title:
                headlines.append({
                    "title":  title,
                    "date":   dt,
                    "source": "Google News RSS",
                })
    except ImportError:
        print("[news] feedparser not installed — skipping Google RSS feed")
    except Exception as e:
        print(f"[news] Google RSS fetch failed for {ticker}: {e}")
    return headlines


def fetch_news(
    ticker: str,
    max_items: int = 100,
    use_cache: bool = True,
) -> list[dict]:
    """
    Fetch news headlines for a ticker.

    Returns a list of dicts:
        [{"title": str, "date": "YYYY-MM-DD", "source": str}, ...]

    Args:
        ticker:    Stock ticker e.g. "AAPL"
        max_items: Max number of headlines to return
        use_cache: Use disk cache (12h TTL) to avoid re-fetching

    Note:
        yfinance only returns recent news (~30 days).
        For backtesting over years, we use the scored sentiment as a
        *representative signal* (i.e., current market sentiment toward the company),
        not perfectly time-aligned historical news.
    """
    if use_cache:
        cached = _load_cache(ticker)
        if cached is not None:
            print(f"[news] Loaded {len(cached)} cached headlines for {ticker}")
            return cached

    print(f"[news] Fetching headlines for {ticker}...")
    headlines = _fetch_yfinance(ticker, max_items)

    if len(headlines) < 5:
        print(f"[news] yfinance returned only {len(headlines)} items, trying Google RSS...")
        headlines += _fetch_google_rss(ticker, max_items - len(headlines))

    print(f"[news] Got {len(headlines)} headlines for {ticker}")

    if use_cache:
        _save_cache(ticker, headlines)

    return headlines


def fetch_news_multiple(tickers: list[str], max_items: int = 100) -> dict[str, list[dict]]:
    """Fetch news for multiple tickers. Returns {ticker: [headlines]}."""
    return {t: fetch_news(t, max_items) for t in tickers}

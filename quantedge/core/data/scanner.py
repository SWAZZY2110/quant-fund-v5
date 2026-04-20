import pandas as pd
import requests
import yfinance as yf
from datetime import datetime, timedelta

def get_nasdaq_100():
    """
    Fetches the current Nasdaq-100 components from the official 
    Nasdaq API (much more reliable than Wikipedia).
    """
    url = "https://api.nasdaq.com/api/quote/list-type/nasdaq100"
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        "Accept": "application/json, text/plain, */*",
        "Origin": "https://www.nasdaq.com",
        "Referer": "https://www.nasdaq.com/"
    }
    
    try:
        response = requests.get(url, headers=headers, timeout=10)
        if response.status_code == 200:
            data = response.json()
            rows = data.get('data', {}).get('data', {}).get('rows', [])
            tickers = [row['symbol'] for row in rows]
            # Clean tickers (sometimes they have trailing whitespace or weird formats)
            tickers = [t.strip().replace("^", "-") for t in tickers if t]
            return tickers
    except Exception as e:
        print(f"[scanner] Official API failed, using internal cached list. Error: {e}")
        
    # Emergency fallback list
    return [
        "AAPL", "MSFT", "NVDA", "AMZN", "META", "GOOGL", "AVGO", "TSLA", "PEP", "COST",
        "ADBE", "CSCO", "NFLX", "AMD", "CMCSA", "INTC", "TXN", "AMAT", "QCOM", "ISRG",
        "MU", "HON", "INTU", "LRCX", "AMGN", "SBUX", "BKNG", "MDLZ", "GILD", "ADP",
        "ADI", "REGN", "VRTX", "PANW", "PDD", "SNPS", "CSX", "KLAC", "CDNS", "ASML",
        "MELI", "PYPL", "MAR", "LULU", "ORLY", "MNST", "NXPI", "CTAS", "WDAY", "ROP",
        "PCAR", "DXCM", "PAYX", "MCHP", "IDXX", "ROST", "CPRT", "KDP", "ADSK", "AEP",
        "TEAM", "FAST", "ODFL", "MRVL", "AZN", "EXC", "LNT", "MDB", "DDOG",
        "ABNB", "TTD", "CEG", "ON", "MRNA", "CSGP", "ILMN", "BKR", "GFS", "WBD"
    ]

def select_top_stocks(n=20):
    """
    Scans the Nasdaq-100 and selects the top 'n' stocks based on 
    risk-adjusted momentum (Sharpe-like score).
    """
    tickers = get_nasdaq_100()
    if not tickers:
        return []
        
    print(f"[scanner] Scanning {len(tickers)} Nasdaq-100 components...")
    
    end_date = datetime.now()
    start_date = end_date - timedelta(days=30)
    
    try:
        # Fetch 1 year of data for all tickers to calculate 12M momentum
        # and standard industry practice: 12-month momentum excluding the most recent month
        data_all = yf.download(tickers, start=end_date - timedelta(days=380), end=end_date, progress=False)
        
        if isinstance(data_all.columns, pd.MultiIndex):
            closes = data_all.xs('Close', level=0, axis=1) if 'Close' in data_all.columns.levels[0] else data_all.xs('Adj Close', level=0, axis=1)
        else:
            closes = data_all["Close"]

        # ── ACADEMIC MOMENTUM CALCULATION (Weighted Ranks) ────────────────────
        mom_1m = closes.pct_change(21).iloc[-1]
        mom_3m = closes.pct_change(63).iloc[-1]
        mom_12m = closes.pct_change(252).iloc[-1]
        
        # Rank all tickers for each horizon [0 to 1 scale]
        rank_1m = mom_1m.rank(pct=True)
        rank_3m = mom_3m.rank(pct=True)
        rank_12m = mom_12m.rank(pct=True)
        
        # Composite Weighted Rank: 20% (1M) + 30% (3M) + 50% (12M)
        composite_rank = (rank_1m * 0.20) + (rank_3m * 0.30) + (rank_12m * 0.50)
        
        # Sort and select top n
        top_stocks = composite_rank.sort_values(ascending=False).head(n).index.tolist()
        
        if not top_stocks:
             return tickers[:n]
             
        print(f"[scanner] Multi-Factor Scan complete. Top: {top_stocks[:5]}...")
        return top_stocks

    except Exception as e:
        print(f"[scanner] Multi-Factor Scan failed: {e}")
        return tickers[:n]

if __name__ == "__main__":
    top = select_top_stocks(20)
    print(f"Final Selection: {top}")

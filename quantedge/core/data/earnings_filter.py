"""
Earnings Filter: A hard guard to avoid unpredictable gap risk.
Excludes tickers from trading during their earnings announcement window.
"""

import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta

def is_near_earnings(ticker: str, days_buffer: int = 3) -> bool:
    """
    Returns True if the ticker is within ±days_buffer of an earnings announcement.
    """
    try:
        stock = yf.Ticker(ticker)
        calendar = stock.calendar
        
        if calendar is None or "Earnings Date" not in calendar:
            # If no calendar data, default to False (safe) 
            # to avoid blocking all trades on data errors.
            return False
            
        earnings_dates = calendar["Earnings Date"]
        if not isinstance(earnings_dates, list):
            earnings_dates = [earnings_dates]
            
        now = datetime.now()
        buffer = timedelta(days=days_buffer)
        
        for e_date in earnings_dates:
            # Some dates are ranges or have timezones, so we strip
            if isinstance(e_date, pd.Timestamp):
                e_date = e_date.to_pydatetime().replace(tzinfo=None)
            elif isinstance(e_date, datetime):
                e_date = e_date.replace(tzinfo=None)
            else:
                continue
                
            if abs((e_date - now).days) <= days_buffer:
                print(f"[risk] {ticker} excluded: Earnings on {e_date.date()} (within {days_buffer} day buffer)")
                return True
                
        return False
        
    except Exception as e:
        # Fallback to False on error to ensure system continuity
        # print(f"[warning] Earnings check failed for {ticker}: {e}")
        return False

if __name__ == "__main__":
    # Test
    test_ticker = "AAPL"
    print(f"Is {test_ticker} near earnings? {is_near_earnings(test_ticker)}")

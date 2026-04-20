"""
Convert raw NLP scores from individual headlines into a
daily sentiment time-series that aligns with price data.
"""

import pandas as pd
import numpy as np

def build_daily_sentiment(
    scored_news_df: pd.DataFrame, 
    price_index: pd.DatetimeIndex, 
    smoothing_window: int = 3
) -> pd.Series:
    """
    Takes a DataFrame of scored headlines, groups them by day, applies a smoothing
    average, and aligns the result exactly to the `price_index` trading days.
    
    Args:
        scored_news_df: DataFrame output from analyzer.score_headlines
        price_index:    The `.index` from your OHLCV DataFrame 
                        (so we have sentiment for exact trading days)
        smoothing_window: Number of days to apply rolling mean (news impacts linger)
        
    Returns:
        pd.Series aligned with price_index, containing 'BULLISH', 'BEARISH', or 'NEUTRAL'
    """
    if scored_news_df.empty:
        # Return all neutral if we have no news
        return pd.Series("NEUTRAL", index=price_index, name="sentiment_class")

    # 1. Group by calendar date and get mean compound score
    # We must normalize Datetime properties to just the date, but keep it in UTC to match price_index.
    news_df = scored_news_df.copy()
    news_df["date"] = pd.to_datetime(news_df["date"]).dt.normalize()
    
    daily_scores = news_df.groupby("date")["compound"].mean()

    # 2. Reindex to the trading calendar explicitly
    # This fills weekends or days with no news as NaN
    aligned_scores = daily_scores.reindex(price_index.normalize())

    # 3. Fill forward missing days (up to 5 days, assume sentiment holds for a week)
    # Then apply a rolling window so isolated spikes are smoothed out
    smoothed_scores = aligned_scores.ffill(limit=5).rolling(window=smoothing_window, min_periods=1).mean()

    # 4. Classify
    def classify_score(s):
        if pd.isna(s):
            return "NEUTRAL"
        if s > 0.05:
            return "BULLISH"
        elif s < -0.05:
            return "BEARISH"
        return "NEUTRAL"

    sentiment_class = smoothed_scores.apply(classify_score)
    sentiment_class.index = price_index  # restore the exact original index (with any time components)
    sentiment_class.name = "sentiment_class"
    
    return sentiment_class

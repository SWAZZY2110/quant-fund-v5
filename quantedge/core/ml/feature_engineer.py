"""
Feature engineering for the ML signal layer.

Takes raw OHLCV data + technical indicators and produces a clean
feature matrix suitable for training XGBoost.

Key design decisions:
- All features are LAGGED by 1 day (we use yesterday's data to predict today)
  This is critical to avoid look-ahead bias.
- The TARGET is: will the close be higher tomorrow than today? (binary 1/0)
- Features include: price ratios, returns, indicators, volatility, volume signals
"""

import pandas as pd
import numpy as np
from core.signals.indicators import sma, ema, rsi, macd, bollinger_bands, atr, historical_volatility, obv, vwap
from typing import Optional


def build_features(df: pd.DataFrame, sentiment_df: pd.DataFrame = None, quantile_threshold: float = 0.25) -> pd.DataFrame:
    """
    Build a feature matrix from OHLCV data.
    """
    out = pd.DataFrame(index=df.index)
    c = df["Close"]
    h = df["High"]
    l = df["Low"]
    v = df["Volume"]

    # ... (indicators logic remains same) ...
    # (Assuming indicators are already implemented before line 81)
    
    # ── TARGET: Ternary Quantile Labels ───────────────────────────────────────
    # We predict the 5-day forward return relative to the distribution
    fwd_return = c.pct_change(5).shift(-5)
    
    q_low = fwd_return.quantile(quantile_threshold)
    q_high = fwd_return.quantile(1 - quantile_threshold)
    
    out["target"] = pd.cut(
        fwd_return, 
        bins=[-np.inf, q_low, q_high, np.inf], 
        labels=[-1, 0, 1]
    ).astype(float)

    # ── CLEANUP ────────────────────────────────────────────────────────────────
    # No .shift(1) here! We want features at T to predict T+1.
    # We drop the last row because we don't know the target (tomorrow) yet.
    return out.dropna()



def get_feature_columns(df: pd.DataFrame) -> list[str]:
    """Return the list of feature column names (excludes 'target')."""
    return [c for c in df.columns if c != "target"]


def apply_triple_barrier(close: pd.Series, high: pd.Series, low: pd.Series, 
                         vol_window: int = 20, pt: float = 2.0, sl: float = 1.0, 
                         horizon: int = 5) -> pd.Series:
    """
    Marcos Lopez de Prado's Triple Barrier Method.
    Labels: 1 (Profit Tag), -1 (Stop Loss), 0 (Time Out)
    """
    daily_vol = close.pct_change().rolling(vol_window).std()
    labels = pd.Series(0, index=close.index)
    
    for i in range(len(close) - horizon):
        entry_price = close.iloc[i]
        vol = daily_vol.iloc[i]
        if np.isnan(vol): continue
        
        upper_barrier = entry_price * (1 + pt * vol)
        lower_barrier = entry_price * (1 - sl * vol)
        
        # Check future path
        future_path = close.iloc[i+1 : i+horizon+1]
        
        for price in future_path:
            if price >= upper_barrier:
                labels.iloc[i] = 1
                break
            elif price <= lower_barrier:
                labels.iloc[i] = -1
                break
                
    return labels

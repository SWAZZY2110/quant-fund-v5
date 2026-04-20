"""
Technical indicators — all pure pandas/numpy, no TA-lib dependency.
Every function takes a pd.Series or pd.DataFrame and returns a pd.Series.
"""

import pandas as pd
import numpy as np
import itertools


# ── Trend ─────────────────────────────────────────────────────────────────────

def sma(close: pd.Series, period: int) -> pd.Series:
    """Simple Moving Average."""
    return close.rolling(period).mean()


def ema(close: pd.Series, period: int) -> pd.Series:
    """Exponential Moving Average."""
    return close.ewm(span=period, adjust=False).mean()


def macd(
    close: pd.Series,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> pd.DataFrame:
    """
    MACD — returns DataFrame with columns:
        macd, signal, histogram
    """
    fast_ema = ema(close, fast)
    slow_ema = ema(close, slow)
    macd_line = fast_ema - slow_ema
    signal_line = ema(macd_line, signal)
    return pd.DataFrame({
        "macd":      macd_line,
        "signal":    signal_line,
        "histogram": macd_line - signal_line,
    })


# ── Momentum ──────────────────────────────────────────────────────────────────

def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Relative Strength Index (0-100)."""
    delta = close.diff()
    # Wilder's Smoothing: alpha = 1 / period
    gain = delta.clip(lower=0).ewm(alpha=1/period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/period, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def roc(close: pd.Series, period: int = 10) -> pd.Series:
    """Rate of Change — % price change over N periods."""
    return close.pct_change(period) * 100


# ── Volatility ─────────────────────────────────────────────────────────────────

def bollinger_bands(
    close: pd.Series,
    period: int = 20,
    std_dev: float = 2.0,
) -> pd.DataFrame:
    """
    Bollinger Bands — returns DataFrame with:
        upper, middle, lower, bandwidth, %b
    """
    middle = sma(close, period)
    std = close.rolling(period).std()
    upper = middle + std_dev * std
    lower = middle - std_dev * std
    bandwidth = (upper - lower) / middle
    pct_b = (close - lower) / (upper - lower)
    return pd.DataFrame({
        "upper":     upper,
        "middle":    middle,
        "lower":     lower,
        "bandwidth": bandwidth,
        "pct_b":     pct_b,
    })


def atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    """Average True Range — key metric for position sizing."""
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(span=period, adjust=False).mean()


def historical_volatility(close: pd.Series, period: int = 20) -> pd.Series:
    """Annualised historical volatility (log returns std × sqrt(252))."""
    log_returns = np.log(close / close.shift(1))
    return log_returns.rolling(period).std() * np.sqrt(252)


# ── Volume ────────────────────────────────────────────────────────────────────

def obv(close: pd.Series, volume: pd.Series) -> pd.Series:
    """On-Balance Volume."""
    direction = np.sign(close.diff())
    return (direction * volume).cumsum()


def vwap(high: pd.Series, low: pd.Series, close: pd.Series, volume: pd.Series, period: int = 20) -> pd.Series:
    """
    Volume Weighted Average Price.
    For daily data, uses a rolling window to avoid 'infinite' cumsum.
    """
    typical = (high + low + close) / 3
    tp_vol = typical * volume
    return tp_vol.rolling(window=period).sum() / volume.rolling(window=period).sum()


def relative_strength(ticker_close: pd.Series, benchmark_close: pd.Series, period: int = 63) -> pd.Series:
    """
    Relative Strength: performance of ticker vs benchmark over N periods.
    A score > 1 means the ticker is outperforming.
    """
    ticker_ret = ticker_close.pct_change(period)
    bench_ret = benchmark_close.pct_change(period)
    return (1 + ticker_ret) / (1 + bench_ret)


def kalman_filter(close: pd.Series, process_noise: float = 1e-5, meas_noise: float = 1e-2) -> pd.DataFrame:
    """
    2D Kalman Filter for trend extraction (Price + Velocity).
    
    Returns DataFrame with:
        kalman_price: Denoised price
        kalman_vel:   Denoised velocity (trend momentum)
    """
    # State Vector: [Price, Velocity]^T
    # Transition: x_t = [[1, 1], [0, 1]] x_{t-1}
    # Measurement: z_t = [1, 0] x_t
    
    n = len(close)
    state_est = np.zeros((n, 2))
    cov_est = np.zeros((n, 2, 2))
    
    # Init
    state_est[0] = [close.iloc[0], 0]
    cov_est[0] = np.eye(2) * 0.1
    
    A = np.array([[1, 1], [0, 1]])
    C = np.array([[1, 0]])
    Q = np.eye(2) * process_noise
    R = np.array([[meas_noise]])
    
    curr_state = state_est[0]
    curr_cov = cov_est[0]
    
    # Vectorized prices
    prices = close.fillna(method='ffill').values
    
    for i in range(1, n):
        # 1. Predict
        state_pred = A @ curr_state
        cov_pred = A @ curr_cov @ A.T + Q
        
        # 2. Update
        meas = prices[i]
        innovation = meas - (C @ state_pred)
        s_inv = 1.0 / (C @ cov_pred @ C.T + R)
        kalman_gain = cov_pred @ C.T * s_inv
        
        curr_state = state_pred + kalman_gain.flatten() * innovation
        curr_cov = (np.eye(2) - kalman_gain @ C) @ cov_pred
        
        state_est[i] = curr_state
        cov_est[i] = curr_cov
        
    return pd.DataFrame({
        "kalman_price": state_est[:, 0],
        "kalman_vel":   state_est[:, 1]
    }, index=close.index)


def permutation_entropy(series: pd.Series, order: int = 3, delay: int = 1) -> float:
    """
    Measures the complexity/randomness of a time series.
    Low PE (~0.3) = trending/ordered. High PE (~0.9) = random/chaotic.
    """
    n = len(series)
    permutations = np.array(list(itertools.permutations(range(order))))
    counts = np.zeros(len(permutations))
    
    # Iterate through sequence segments to find pattern matches
    for i in range(n - delay * (order - 1)):
        # Extract segment and its ordinal pattern
        segment = series.iloc[i : i + delay * order : delay].values
        pattern = np.argsort(segment)
        
        # Increment frequency count for this permutation
        for j, perm in enumerate(permutations):
            if np.all(pattern == perm):
                counts[j] += 1
                break
                
    counts /= counts.sum()
    # Normalize entropy to [0, 1] range
    return -np.sum(counts[counts > 0] * np.log(counts[counts > 0])) / np.log(len(permutations))


def hurst_exponent(series: pd.Series, max_lag: int = 20) -> float:
    """
    Estimates the Hurst Exponent (H) using Rescaled Range (R/S) analysis.
    H < 0.5: Mean Reverting
    H = 0.5: Random Walk
    H > 0.5: Trending
    """
    lags = range(2, max_lag)
    # Calculate variance of difference at each lag
    tau = [np.sqrt(np.std(np.subtract(series[lag:], series[:-lag]))) for lag in lags]
    # Linear fit of log(tau) vs log(lags)
    poly = np.polyfit(np.log(lags), np.log(tau), 1)
    return poly[0] * 2.0


# ── Composite signals ─────────────────────────────────────────────────────────

def all_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute all indicators and attach to a copy of the OHLCV DataFrame.
    Expects columns: Open, High, Low, Close, Volume
    """
    out = df.copy()
    c, h, l, v = out["Close"], out["High"], out["Low"], out["Volume"]

    out["sma_20"]  = sma(c, 20)
    out["sma_50"]  = sma(c, 50)
    out["sma_200"] = sma(c, 200)
    out["ema_12"]  = ema(c, 12)
    out["ema_26"]  = ema(c, 26)
    out["rsi_14"]  = rsi(c, 14)
    out["roc_10"]  = roc(c, 10)
    out["atr_14"]  = atr(h, l, c, 14)
    out["hist_vol"] = historical_volatility(c, 20)
    out["obv"]     = obv(c, v)

    macd_df = macd(c)
    out["macd"]      = macd_df["macd"]
    out["macd_sig"]  = macd_df["signal"]
    out["macd_hist"] = macd_df["histogram"]

    bb = bollinger_bands(c)
    out["bb_upper"] = bb["upper"]
    out["bb_lower"] = bb["lower"]
    out["bb_pct_b"] = bb["pct_b"]

    return out

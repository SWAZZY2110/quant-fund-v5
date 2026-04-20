"""
Risk management — position sizing, drawdown limits, exposure controls.
This is the module that keeps you from blowing up your account.

Key principle: No single trade should risk more than `max_risk_pct` of capital.
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass, field


@dataclass
class RiskConfig:
    """Central risk parameters. Change these, not the logic."""
    max_risk_pct: float = 0.01        # Max % of capital risked per trade (1%)
    max_position_pct: float = 0.10    # Max % of capital in any single position (10%)
    max_portfolio_heat: float = 0.06  # Max total risk across all open positions (6%)
    max_drawdown_limit: float = 0.15  # Kill switch: halt if drawdown hits 15%
    atr_stop_multiplier: float = 2.0  # Stop-loss = entry - (ATR × multiplier)
    min_rr_ratio: float = 2.0         # Only take trades with reward:risk ≥ 2:1


def position_size(
    capital: float,
    entry_price: float,
    stop_price: float,
    config: RiskConfig = RiskConfig(),
) -> dict:
    """
    Calculate how many shares to buy using the ATR/fixed-stop method.

    Risk per share = entry - stop
    Position size  = (capital × max_risk_pct) / risk_per_share

    Args:
        capital:     Total account value
        entry_price: Price you plan to enter at
        stop_price:  Your stop-loss price
        config:      RiskConfig instance

    Returns dict with:
        shares        - number of shares to buy
        dollar_risk   - total $ at risk
        position_value - total position cost
        risk_pct       - % of capital at risk
    """
    risk_per_share = entry_price - stop_price
    if risk_per_share <= 0:
        return {"error": "Stop must be below entry price"}

    dollar_risk = capital * config.max_risk_pct
    shares = int(dollar_risk / risk_per_share)

    # Cap at max position size
    max_shares = int((capital * config.max_position_pct) / entry_price)
    shares = min(shares, max_shares)

    position_value = shares * entry_price
    actual_risk = shares * risk_per_share

    return {
        "shares":         shares,
        "dollar_risk":    round(actual_risk, 2),
        "position_value": round(position_value, 2),
        "risk_pct":       round(actual_risk / capital * 100, 3),
        "stop_price":     stop_price,
        "entry_price":    entry_price,
    }


def atr_stop(entry_price: float, atr_value: float, config: RiskConfig = RiskConfig()) -> float:
    """Calculate stop-loss price using ATR."""
    return entry_price - (atr_value * config.atr_stop_multiplier)


def hurst_adjusted_stop(entry_price: float, atr_value: float, hurst_val: float, config: RiskConfig = RiskConfig()) -> float:
    """
    Adjusts ATR stop multiplier based on the Hurst exponent.
    - H < 0.45 (Mean Reverting): Wider multiplier (e.g. 3.0x) to allow for oscillation.
    - H > 0.55 (Trending): Tighter multiplier (e.g. 1.5x) to trail closely.
    """
    if hurst_val < 0.45:
        multiplier = config.atr_stop_multiplier * 1.5
    elif hurst_val > 0.55:
        multiplier = config.atr_stop_multiplier * 0.75
    else:
        multiplier = config.atr_stop_multiplier
        
    return entry_price - (atr_value * multiplier)


def check_drawdown(equity_curve: pd.Series, config: RiskConfig = RiskConfig()) -> dict:
    """
    Analyse drawdown on an equity curve.

    Returns:
        current_drawdown  - % drawdown from peak right now
        max_drawdown      - worst drawdown ever seen
        kill_switch       - True if max_drawdown_limit breached
        peak              - highest equity value seen
    """
    peak = equity_curve.cummax()
    drawdown = (equity_curve - peak) / peak
    current_dd = float(drawdown.iloc[-1])
    max_dd = float(drawdown.min())

    return {
        "current_drawdown": round(current_dd * 100, 2),
        "max_drawdown":     round(max_dd * 100, 2),
        "kill_switch":      abs(max_dd) >= config.max_drawdown_limit,
        "peak_equity":      round(float(peak.iloc[-1]), 2),
    }


def portfolio_heat(open_trades: list[dict]) -> float:
    """
    Calculate total portfolio heat (% of capital at risk across all open trades).
    Each trade dict must have 'risk_pct' key from position_size().
    Returns float (e.g. 0.04 = 4% heat).
    """
    return sum(t.get("risk_pct", 0) / 100 for t in open_trades)


def reward_risk_ratio(entry: float, target: float, stop: float) -> float:
    """Calculate reward:risk ratio. Should be ≥ 2.0 to take a trade."""
    risk = entry - stop
    reward = target - entry
    if risk <= 0:
        return 0.0
    return round(reward / risk, 2)


def check_correlation_risk(new_ticker: str, current_tickers: list[str], price_data: pd.DataFrame, threshold: float = 0.7) -> dict:
    """
    Checks if a new ticker is too correlated with existing positions.
    Returns:
        is_risky: True if avg correlation > threshold or any single correlation > 0.9
        avg_correlation: The average correlation with current portfolio
    """
    if not current_tickers:
        return {"is_risky": False, "avg_correlation": 0.0}

    # Ensure all tickers are in price_data
    valid_tickers = [t for t in current_tickers if t in price_data.columns]
    if new_ticker not in price_data.columns:
        return {"is_risky": False, "avg_correlation": 0.0}

    # Calculate returns
    all_tickers = valid_tickers + [new_ticker]
    rets = price_data[all_tickers].pct_change().dropna()
    
    if len(rets) < 10:
        return {"is_risky": False, "avg_correlation": 0.0}

    corr_matrix = rets.corr()
    correlations = corr_matrix[new_ticker].drop(new_ticker)
    
    avg_corr = correlations.mean()
    max_corr = correlations.max()
    
    is_risky = (avg_corr > threshold) or (max_corr > 0.9)
    
    return {
        "is_risky": is_risky,
        "avg_correlation": avg_corr,
        "max_correlation": max_corr
    }


def kelly_position_size(
    capital: float,
    win_rate: float,
    profit_factor: float,
    num_trades: int,
    half_kelly: bool = True,
    prior_win_rate: float = 0.5,
    prior_weight: int = 10
) -> float:
    """
    Calculates the optimal Kelly stake with Bayesian shrinkage.
    
    f* = p - (1-p)/b
    
    p = win_rate (Bayesian adjusted)
    b = profit_factor (win_avg / loss_avg)
    """
    # 1. Bayesian Win Rate Estimation (Shrinkage)
    # p_adj = (hits + prior_hits) / (total + prior_total)
    adj_win_rate = (win_rate * num_trades + prior_win_rate * prior_weight) / (num_trades + prior_weight)
    
    p = adj_win_rate
    b = max(profit_factor, 0.01)
    q = 1 - p
    
    # Kelly Formula: f* = p - q/b
    f_star = p - (q / b)
    
    # Apply Half-Kelly and safety caps
    stake = f_star * 0.5 if half_kelly else f_star
    
    return max(0, min(stake, 0.25)) # Cap at 25% to prevent total ruin

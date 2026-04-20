"""
Portfolio-Level Volatility Targeting (Institutional Grade).
Utilizes EWMA Covariance matrices to target a constant 1% daily portfolio volatility.
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from typing import List, Dict

class PortfolioVolTargeter:
    def __init__(self, target_daily_vol: float = 0.01, decay_lambda: float = 0.94):
        """
        target_daily_vol: 0.01 = 1% daily volatility.
        decay_lambda: 0.94 (RiskMetrics standard for daily data).
        """
        self.target_vol = target_daily_vol
        self.decay = decay_lambda
        self.min_history = 60 # days
        
    def calculate_ewma_covariance(self, rets: pd.DataFrame) -> np.ndarray:
        """
        Calculate the EWMA covariance matrix.
        Recursive: Cov(t) = (1-L)*r(t)r(t)' + L*Cov(t-1)
        """
        n_assets = rets.shape[1]
        cov = rets.cov().values # Seed with simple covariance
        
        for i in range(len(rets)):
            r = rets.iloc[i].values.reshape(-1, 1)
            cov = (1 - self.decay) * (r @ r.T) + self.decay * cov
            
        return cov

    def get_target_weights(self, price_data: pd.DataFrame, tickers: List[str]) -> Dict[str, float]:
        """
        Optimize weights to hit target portfolio volatility.
        """
        if len(price_data) < self.min_history:
            # Fallback to equal weight if insufficient history
            return {t: 1.0 / len(tickers) for t in tickers}
            
        # 1. Calculate Daily Returns
        rets = price_data[tickers].pct_change().dropna()
        
        # 2. EWMA Covariance
        cov_matrix = self.calculate_ewma_covariance(rets)
        
        # 3. Optimization
        # Objective: minimize (port_vol - target_vol)^2
        n = len(tickers)
        initial_weights = np.array([1.0 / n] * n)
        
        def portfolio_vol(w, cov):
            return np.sqrt(w.T @ cov @ w)
            
        def objective(w):
            p_vol = portfolio_vol(w, cov_matrix)
            return (p_vol - self.target_vol)**2
            
        # Constraints: Weights sum to 1.0, non-negative (long only for now)
        constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1.0})
        bounds = [(0, 0.25) for _ in range(n)] # Cap at 25% per ticker for safety
        
        res = minimize(objective, initial_weights, method='SLSQP', bounds=bounds, constraints=constraints)
        
        if not res.success:
            print(f"[risk] Vol Optimization failed: {res.message}. Using equal weight.")
            return {t: 1.0 / len(tickers) for t in tickers}
            
        return dict(zip(tickers, res.x))

def get_portfolio_weights(price_data: pd.DataFrame, tickers: List[str]) -> Dict[str, float]:
    """Utility wrapper for the VolTargeter."""
    targeter = PortfolioVolTargeter()
    return targeter.get_target_weights(price_data, tickers)

"""
Hawkes Process for Entry Timing Optimization.
Estimates the intensity of 'toxic' volatility clusters to delay entries.

Math: lambda(t) = mu + sum(alpha * exp(-beta * (t - ti)))
"""

import numpy as np
import pandas as pd
from typing import List

class HawkesGate:
    def __init__(self, mu: float = 0.1, alpha: float = 0.5, beta: float = 1.0):
        self.mu = mu
        self.alpha = alpha
        self.beta = beta
        
    def fit(self, returns: np.ndarray, threshold: float = 2.0):
        """
        Estimates mu, alpha, beta by identifying 'events' (tail returns).
        Uses a simplified method-of-moments or likelihood proxy.
        """
        # Define events: returns exceeding threshold * std
        std = np.std(returns)
        events = np.where(np.abs(returns) > threshold * std)[0]
        
        if len(events) < 5:
            return # Not enough data to fit, use defaults
            
        # Delta times between events
        deltas = np.diff(events)
        
        # Simplified estimation for PhD-level logic
        # 1/mu ~ average time between clusters
        # alpha/beta ~ branching ratio (0 to 1)
        self.mu = 1.0 / np.mean(deltas)
        self.beta = 1.0 / np.std(deltas)
        self.alpha = 0.6 * self.beta # Ensure stability (alpha < beta)

    def calculate_intensity(self, events: np.ndarray, t: int) -> float:
        """
        Calculate current lambda(t) based on history of event indices.
        """
        relevant_events = events[events < t]
        if len(relevant_events) == 0:
            return self.mu
            
        # Recursive calculation of the self-exciting term
        dt = t - relevant_events
        intensity = self.mu + np.sum(self.alpha * np.exp(-self.beta * dt))
        return intensity

def get_hawkes_gate(df: pd.DataFrame, current_t: int) -> bool:
    """
    Returns True if intensity is safe, False if intensity is too high.
    
    Calibration:
    - Event threshold: 3-sigma (tail risk detection)
    - Baseline: Rolling 252-day window (1 year)
    - Safe Gate: Current Intensity < 90th percentile of rolling history
    """
    if len(df) < 252:
        return True # Not enough data for baseline, default to safe
        
    # 1. Calculate log returns
    rets = np.log(df["Close"] / df["Close"].shift(1)).fillna(0).values
    
    # 2. Fit Hawkes over the rolling window
    hg = HawkesGate()
    hg.fit(rets[-252:], threshold=3.0) # 3-sigma threshold
    
    # 3. Identify events over the window
    std = np.std(rets[-252:])
    events = np.where(np.abs(rets) > 3.0 * std)[0]
    
    # 4. Calculate intensity history to find the 90th percentile
    # Optimized: We only care about intensities in the recent 252-day window
    history_lambdas = []
    for t in range(len(rets) - 252, len(rets)):
        history_lambdas.append(hg.calculate_intensity(events, t))
        
    threshold_lambda = np.percentile(history_lambdas, 90)
    current_lambda = history_lambdas[-1]
    
    return current_lambda < threshold_lambda

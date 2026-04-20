"""
Continuous Market Regime Manifold Model.

Calculates momentum/volatility manifold coordinates to detect global market states.
Used to gate entry/exit and adjust position sizing across the entire portfolio.
"""

import numpy as np
import pandas as pd

# Regime Constants
BEAR_CRASH = "BEAR_CRASH"
BEAR_DRIFT = "BEAR_DRIFT"
WANDERING = "WANDERING"
BULL_TREND = "BULL_TREND"
BULL_MOMENTUM = "BULL_MOMENTUM"

class RegimeManifold:
    """
    Manages the detection and smoothing of market regimes using the 
    Manifold mapping logic (Momentum Latitude / Volatility Longitude).
    """
    def __init__(
        self, 
        momentum_window=63, 
        vol_window=21, 
        regime_smooth=5
    ):
        self.momentum_window = momentum_window
        self.vol_window = vol_window
        self.regime_smooth = regime_smooth

    def calculate_regime(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Takes an OHLCV DataFrame (usually SPY or QQQ) and appends regime data.
        """
        out = df.copy()
        # Use log returns for more statistical stability in regime detection
        out["log_ret"] = np.log(out["Close"] / out["Close"].shift(1))

        # 1. Annualised rolling volatility
        out["vol_ann"] = out["log_ret"].rolling(self.vol_window).std() * np.sqrt(252)

        # 2. Risk-scaled momentum: M_t = sum(returns) / (vol * sqrt(N))
        # This standardises momentum by the recent volatility context
        net_ret = out["log_ret"].rolling(self.momentum_window).sum()
        daily_vol = out["vol_ann"] / np.sqrt(252)
        out["momentum_raw"] = net_ret / (daily_vol * np.sqrt(self.momentum_window) + 1e-8)
        out["momentum_raw"] = out["momentum_raw"].clip(-4, 4)
        
        # Smooth momentum to kill high-frequency noise
        out["momentum_smooth"] = out["momentum_raw"].rolling(5).mean()

        # 3. Volatility Rank (Percentile)
        # Identifies if vol is high/low relative to its own history
        out["vol_rank"] = out["vol_ann"].rolling(252).rank(pct=True)

        # 4. Manifold Coordinates (theta: latitude, phi: longitude)
        # Theta (Latitude) is driven by momentum
        out["theta"] = (1 - out["momentum_smooth"] / 2) * (np.pi / 2) + (np.pi / 4)
        out["theta"] = out["theta"].clip(0, np.pi)

        # Phi (Longitude) is driven by vol and a slow 4-year cycle rotation
        T = len(out)
        omega_t = 2 * np.pi * np.arange(T) / (252 * 4) 
        vol_phase = out["vol_rank"] * 2 * np.pi
        out["phi"] = (vol_phase.values - 0.5 * np.pi + omega_t) % (2 * np.pi)

        # 5. Regime Classification (Vectorized)
        conditions = [
            (out["momentum_smooth"] < -1.5) & (out["vol_rank"] > 0.75),   # BEAR_CRASH
            (out["momentum_smooth"] < -0.75),                           # BEAR_DRIFT
            (out["momentum_smooth"] > 1.5)  & (out["vol_rank"] < 0.50),  # BULL_MOMENTUM
            (out["momentum_smooth"] > 0.75),                            # BULL_TREND
        ]
        choices = [BEAR_CRASH, BEAR_DRIFT, BULL_MOMENTUM, BULL_TREND]
        raw_regime = np.select(conditions, choices, default=WANDERING)
        
        # 6. Regime Smoothing (Sticky regimes to prevent cost blowouts)
        smoothed = self._smooth_regimes(raw_regime)
        out["regime"] = smoothed
        
        return out.dropna(subset=["regime"])

    def _smooth_regimes(self, raw_regimes: np.ndarray) -> np.ndarray:
        """
        New regime must persist for N days before we switch to it.
        """
        smoothed = raw_regimes.copy()
        if len(smoothed) == 0:
            return smoothed
            
        current_regime = raw_regimes[0]
        potential_regime = None
        persistence_count = 0
        
        for i in range(1, len(raw_regimes)):
            new_val = raw_regimes[i]
            
            if new_val == current_regime:
                potential_regime = None
                persistence_count = 0
            else:
                if new_val == potential_regime:
                    persistence_count += 1
                else:
                    potential_regime = new_val
                    persistence_count = 1
                
                if persistence_count >= self.regime_smooth:
                    current_regime = potential_regime
                    potential_regime = None
                    persistence_count = 0
            
            smoothed[i] = current_regime
            
        return smoothed

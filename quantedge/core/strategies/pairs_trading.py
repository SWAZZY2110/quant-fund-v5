"""
Cointegration-based Pairs Trading Strategy.
Implements the Engle-Granger two-step methodology.
"""

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import coint, adfuller
from sklearn.linear_model import LinearRegression

class PairsTradingStrategy:
    """
    Market-neutral strategy that trades the spread between cointegrated pairs.
    """
    name = "Cointegrated Pairs"
    
    def __init__(self, z_entry: float = 2.0, z_exit: float = 0.5):
        self.z_entry = z_entry
        self.z_exit = z_exit
        self.beta = None
        self.mean_spread = None
        self.std_spread = None

    def find_cointegrated_pairs(self, df_dict: dict[str, pd.DataFrame]) -> list[tuple[str, str]]:
        """
        Scans a dictionary of dataframes to find cointegrated pairs.
        """
        tickers = list(df_dict.keys())
        pairs = []
        
        for i in range(len(tickers)):
            for j in range(i + 1, len(tickers)):
                t1, t2 = tickers[i], tickers[j]
                
                # Align data
                y = df_dict[t1]["Close"]
                x = df_dict[t2]["Close"]
                common_index = y.index.intersection(x.index)
                
                if len(common_index) < 100: continue
                
                score, pvalue, _ = coint(y.loc[common_index], x.loc[common_index])
                
                if pvalue < 0.05:
                    pairs.append((t1, t2))
                    
        return pairs

    def calculate_signals(self, y: pd.Series, x: pd.Series) -> pd.DataFrame:
        """
        Calculate mean-reversion signals on the spread.
        z = (spread - mean) / std
        """
        # Linear regression to find hedge ratio beta
        model = LinearRegression()
        X_reg = x.values.reshape(-1, 1)
        model.fit(X_reg, y.values)
        self.beta = model.coef_[0]
        
        spread = y - self.beta * x
        self.mean_spread = spread.mean()
        self.std_spread = spread.std()
        
        z_score = (spread - self.mean_spread) / self.std_spread
        
        signals = pd.Series(0, index=y.index)
        # Entry Long Spread (Buy Y, Sell X)
        signals[z_score < -self.z_entry] = 1
        # Entry Short Spread (Sell Y, Buy X)
        signals[z_score > self.z_entry] = -1
        # Exit
        signals[z_score.abs() < self.z_exit] = 0
        
        return pd.DataFrame({
            "z_score": z_score,
            "signal": signals,
            "spread": spread
        })

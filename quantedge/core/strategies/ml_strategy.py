"""
ML-driven Strategy.

Uses the trained XGBoost model to make trading decisions.
"""

import pandas as pd
from core.strategies.base import BaseStrategy
from core.ml.model import MLModel

class XGBoostStrategy(BaseStrategy):
    """
    Pure ML Strategy.
    
    BUY  when the model predicts tomorrow's return will be positive.
    SELL when the model predicts tomorrow's return will be negative.
    
    Args:
        model: A trained MLModel instance.
    """
    name = "XGBoost ML"

    def __init__(self, model: MLModel, sentiment_df: pd.DataFrame = None):
        self.model = model
        self.sentiment_df = sentiment_df

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        
        # Get predictions and confidence (passing sentiment time-series)
        preds_df = self.model.predict_signals(df, sentiment_df=self.sentiment_df)
        
        # Consistent Signal Logic:
        # 1: Open Long, -1: Open Short/Close Long, 0: No action
        # Ensure we don't have ±2 values in our signals
        holding = preds_df["signal"]
        change = holding.diff().fillna(0)
        
        # If change is 2 (from -1 to 1) -> set to 1
        # If change is -2 (from 1 to -1) -> set to -1
        out["signal"] = (change / 2).where(change.abs() == 2, change)
        out["holding"] = holding
        
        return out

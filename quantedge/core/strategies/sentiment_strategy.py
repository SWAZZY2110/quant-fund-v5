"""
Strategy wrapper that applies a Sentiment NLP filter to any base strategy.
"""

import pandas as pd
from core.strategies.base import BaseStrategy

class SentimentFilterStrategy(BaseStrategy):
    """
    Wraps an existing strategy and gates its signals using sentiment.
    
    Logic:
      - If underlying says BUY, but sentiment is BEARISH -> Cancel the buy (Hold)
      - If underlying says SELL, execute SELL.
      - If holding long, and sentiment turns BEARISH -> Sell immediately (Early exit)
    """
    
    def __init__(self, base_strategy: BaseStrategy, sentiment_series: pd.Series):
        self.base_strategy = base_strategy
        self.sentiment_series = sentiment_series
        self.name = f"{base_strategy.name} + Sentiment Filter"

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        # Get the signals from the underlying strategy
        out = self.base_strategy.generate_signals(df)
        
        # Merge sentiment
        out["sentiment"] = self.sentiment_series
        
        # We will override the 'signal' and 'holding' columns
        filtered_signal = pd.Series(0, index=out.index)
        bearish_count = 0
        position = 0
        for i in range(len(out)):
            b_sig = out["signal"].iloc[i]
            sent = out["sentiment"].iloc[i]
            
            # Rule 1: Allow buy only if sentiment is not BEARISH
            if b_sig == 1 and position == 0:
                if sent != "BEARISH":
                    filtered_signal.iloc[i] = 1
                    position = 1
            
            # Rule 2: Normal sell
            elif b_sig == -1 and position == 1:
                filtered_signal.iloc[i] = -1
                position = 0
                
            # Rule 3: Sentiment-induced early emergency exit (Softened)
            elif position == 1:
                if sent == "BEARISH":
                    bearish_count += 1
                else:
                    bearish_count = 0
                
                if bearish_count >= 3:
                    filtered_signal.iloc[i] = -1
                    position = 0
                    bearish_count = 0

        out["signal"] = filtered_signal
        out["holding"] = filtered_signal.replace(-1, 0).cumsum().clip(0, 1)
        
        return out

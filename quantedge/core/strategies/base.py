"""
Strategy definitions.

Each strategy is a class with a single method:
    generate_signals(df) -> pd.DataFrame

The returned DataFrame must have a 'signal' column:
    +1 = BUY
     0 = HOLD / flat
    -1 = SELL / short

Add your own strategies by inheriting from BaseStrategy.
"""

import pandas as pd
import numpy as np
from abc import ABC, abstractmethod
from core.signals.indicators import all_indicators, sma, ema, rsi, macd, bollinger_bands


class BaseStrategy(ABC):
    """All strategies inherit from this."""

    name: str = "unnamed"

    @abstractmethod
    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Takes OHLCV DataFrame, returns same DataFrame with 'signal' column.
        signal: +1 (buy), 0 (hold), -1 (sell)
        """
        ...

    def __repr__(self):
        return f"<Strategy: {self.name}>"


# ── Strategy 1: Moving Average Crossover ──────────────────────────────────────

class MACrossover(BaseStrategy):
    """
    Classic dual moving average crossover.

    BUY  when fast MA crosses above slow MA
    SELL when fast MA crosses below slow MA

    This is the "hello world" of quant strategies. Simple, interpretable,
    and a useful baseline to beat.

    Args:
        fast: Fast MA period (default 50)
        slow: Slow MA period (default 200)
        ma_type: "sma" or "ema"
    """
    name = "MA Crossover"

    def __init__(self, fast: int = 50, slow: int = 200, ma_type: str = "sma"):
        self.fast = fast
        self.slow = slow
        self.ma_type = ma_type
        self.name = f"{ma_type.upper()}({fast}/{slow}) Crossover"

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        fn = sma if self.ma_type == "sma" else ema
        out["ma_fast"] = fn(out["Close"], self.fast)
        out["ma_slow"] = fn(out["Close"], self.slow)

        # Position: 1 when fast > slow, 0 otherwise (long-only for now)
        out["position"] = np.where(out["ma_fast"] > out["ma_slow"], 1, 0)

        # Signal fires only on the crossover candle, not the whole trend
        out["signal"] = out["position"].diff().fillna(0)
        # +1 on crossover up, -1 on crossover down
        out["signal"] = out["signal"].clip(-1, 1).astype(int)
        # Position column: what we're currently holding
        out["holding"] = out["position"]

        return out.dropna(subset=["ma_fast", "ma_slow"])


# ── Strategy 2: RSI Mean Reversion ───────────────────────────────────────────

class RSIMeanReversion(BaseStrategy):
    """
    RSI-based mean reversion (counter-trend strategy).

    BUY  when RSI drops below oversold threshold (stock beaten up)
    SELL when RSI rises above overbought threshold (stock extended)
    EXIT when RSI crosses back through midpoint (50)

    Works best on range-bound / non-trending assets.

    Args:
        rsi_period: RSI period (default 14)
        oversold:   RSI level to enter long (default 30)
        overbought: RSI level to exit long (default 70)
    """
    name = "RSI Mean Reversion"

    def __init__(
        self,
        rsi_period: int = 14,
        oversold: float = 30,
        overbought: float = 70,
    ):
        self.rsi_period = rsi_period
        self.oversold = oversold
        self.overbought = overbought
        self.name = f"RSI({rsi_period}) MR [{oversold}/{overbought}]"

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        out["rsi"] = rsi(out["Close"], self.rsi_period)

        signal = pd.Series(0, index=out.index)
        position = 0

        for i in range(1, len(out)):
            r = out["rsi"].iloc[i]
            if position == 0 and r < self.oversold:
                signal.iloc[i] = 1   # Enter long
                position = 1
            elif position == 1 and r > self.overbought:
                signal.iloc[i] = -1  # Exit long
                position = 0

        out["signal"] = signal
        out["holding"] = signal.replace(-1, 0).cumsum().clip(0, 1)
        return out.dropna(subset=["rsi"])


# ── Strategy 3: MACD + RSI Combo ─────────────────────────────────────────────

class MACDRSICombo(BaseStrategy):
    """
    Trend-following strategy that combines MACD and RSI for confirmation.

    BUY  when MACD crosses above signal line AND RSI is not overbought
    SELL when MACD crosses below signal line OR RSI goes overbought

    Using two indicators for confirmation reduces false signals vs MACD alone.

    Args:
        fast, slow, signal_period: MACD parameters
        rsi_period: RSI period
        rsi_max: Don't buy if RSI is above this (default 65)
    """
    name = "MACD + RSI Combo"

    def __init__(
        self,
        fast: int = 12,
        slow: int = 26,
        signal_period: int = 9,
        rsi_period: int = 14,
        rsi_max: float = 65,
    ):
        self.fast = fast
        self.slow = slow
        self.signal_period = signal_period
        self.rsi_period = rsi_period
        self.rsi_max = rsi_max

    def generate_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        macd_df = macd(out["Close"], self.fast, self.slow, self.signal_period)
        out["macd"]     = macd_df["macd"]
        out["macd_sig"] = macd_df["signal"]
        out["rsi"]      = rsi(out["Close"], self.rsi_period)

        # MACD crossover: True when macd just crossed above signal
        out["macd_cross_up"]   = (out["macd"] > out["macd_sig"]) & (out["macd"].shift(1) <= out["macd_sig"].shift(1))
        out["macd_cross_down"] = (out["macd"] < out["macd_sig"]) & (out["macd"].shift(1) >= out["macd_sig"].shift(1))

        signal = pd.Series(0, index=out.index)
        position = 0

        for i in range(1, len(out)):
            row = out.iloc[i]
            if position == 0 and row["macd_cross_up"] and row["rsi"] < self.rsi_max:
                signal.iloc[i] = 1
                position = 1
            elif position == 1 and (row["macd_cross_down"] or row["rsi"] > 80):
                signal.iloc[i] = -1
                position = 0

        out["signal"] = signal
        out["holding"] = signal.replace(-1, 0).cumsum().clip(0, 1)
        return out.dropna(subset=["macd", "rsi"])

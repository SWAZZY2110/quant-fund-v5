import pandas as pd
from core.risk.manager import RiskConfig, position_size, atr_stop, check_correlation_risk

class Portfolio:
    def __init__(self, initial_capital: float, pairs_split: float = 0.3):
        self.initial_capital = initial_capital
        
        # Capital Bucketing (Phase 3 Upgrade)
        self.pairs_capital = initial_capital * pairs_split
        self.momentum_capital = initial_capital * (1 - pairs_split)
        
        # Separate positions for different managers
        self.momentum_positions = {}
        self.pairs_positions = {}
        
        self.history = []

    def total_value(self, prices: dict):
        total_momentum = self.momentum_capital
        for ticker, pos in self.momentum_positions.items():
            total_momentum += pos["shares"] * prices[ticker]
            
        total_pairs = self.pairs_capital
        for pair, pos in self.pairs_positions.items():
            # pos = {'shares_y': int, 'shares_x': int, 'ticker_y': str, 'ticker_x': str}
            total_pairs += pos["shares_y"] * prices[pos["ticker_y"]]
            total_pairs += pos["shares_x"] * prices[pos["ticker_x"]]
            
        return total_momentum + total_pairs

    def buy_momentum(self, ticker, price, atr_value=None, config=RiskConfig(), price_data: pd.DataFrame = None):
        """Strategic Momentum Allocation (70% Bucket)"""
        # 1. Check Correlation Risk (Cluster risk)
        allocation_multiplier = 1.0
        if price_data is not None and len(self.momentum_positions) > 0:
            corr_check = check_correlation_risk(ticker, list(self.momentum_positions.keys()), price_data)
            if corr_check["is_risky"]:
                allocation_multiplier = 0.5

        # 2. Position Sizing
        if atr_value:
            stop = atr_stop(price, atr_value, config)
            sizing = position_size(self.momentum_capital, price, stop, config)
            shares = int(sizing["shares"] * allocation_multiplier)
        else:
            allocation = self.momentum_capital * 0.1 * allocation_multiplier
            shares = int(allocation // price)

        if shares <= 0: return

        self.momentum_capital -= shares * price
        self.momentum_positions[ticker] = {"shares": int(shares), "entry_price": price}

    def buy_pair(self, ticker_y, ticker_x, price_y, price_x, beta, stake_pct: float = 0.05):
        """Market-Neutral Pairs Allocation (30% Bucket)"""
        allocation = self.pairs_capital * stake_pct
        
        # Dollar-neutral entry (approx)
        shares_y = int(allocation // price_y)
        shares_x = int((shares_y * price_y * beta) // price_x)
        
        if shares_y <= 0 or shares_x <= 0: return
        
        self.pairs_capital -= (shares_y * price_y + shares_x * price_x)
        self.pairs_positions[f"{ticker_y}_{ticker_x}"] = {
            "ticker_y": ticker_y, "ticker_x": ticker_x,
            "shares_y": shares_y, "shares_x": -shares_x, # Short X
            "beta": beta
        }

    def update_equity(self, timestamp, prices: dict):
        self.history.append({
            "time": timestamp,
            "equity": self.total_value(prices)
        })

    def get_equity_curve(self):
        return pd.DataFrame(self.history).set_index("time")

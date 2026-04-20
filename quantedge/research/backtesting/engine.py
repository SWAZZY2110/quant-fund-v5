"""
Backtesting engine — the heart of the system.

Simulates trading a strategy on historical data and computes
a full suite of performance metrics. No look-ahead bias.

Usage:
    from quantedge.backtesting.engine import Backtest
    from quantedge.strategies.base import MACrossover

    bt = Backtest(df, MACrossover(50, 200), initial_capital=10_000)
    results = bt.run()
    print(results.summary())
    results.plot()
"""

import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from typing import Optional
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import re
plt.close('all')


@dataclass
class BacktestResults:
    """All outputs from a single backtest run."""
    equity_curve:  pd.Series
    trades:        pd.DataFrame
    metrics:       dict
    signals_df:    pd.DataFrame
    strategy_name: str
    ticker:        str

    def summary(self) -> str:
        m = self.metrics
        lines = [
            f"\n{'-'*50}",
            f"  {self.strategy_name} | {self.ticker}",
            f"{'-'*50}",
            f"  Total Return:        {m['total_return_pct']:>8.2f}%",
            f"  CAGR:                {m['cagr_pct']:>8.2f}%",
            f"  Sharpe Ratio:        {m['sharpe']:>8.2f}",
            f"  Sortino Ratio:       {m['sortino']:>8.2f}",
            f"  Max Drawdown:        {m['max_drawdown_pct']:>8.2f}%",
            f"  Win Rate:            {m['win_rate_pct']:>8.1f}%",
            f"  Profit Factor:       {m['profit_factor']:>8.2f}",
            f"  Total Trades:        {m['total_trades']:>8d}",
            f"  Avg Trade Duration:  {m['avg_hold_days']:>5.1f} days",
            f"  Best Trade:          {m['best_trade_pct']:>8.2f}%",
            f"  Worst Trade:         {m['worst_trade_pct']:>8.2f}%",
            f"  Buy & Hold Return:   {m['buy_hold_return_pct']:>8.2f}%",
            f"{'-'*50}",
            f"  Alpha vs QQQ:        {m.get('alpha_vs_qqq_pct', 0):>8.2f}%",
            f"  Information Ratio:   {m.get('information_ratio', 0):>8.2f}",
            f"{'-'*50}",
        ]
        return "\n".join(lines)

    def plot(self):
        """Plot equity curve vs buy-and-hold. Requires matplotlib."""
        try:


            fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
            fig.suptitle(f"{self.strategy_name} | {self.ticker}", fontsize=14, fontweight="bold")

            # ── Panel 1: Equity curve ──
            ax1 = axes[0]
            self.equity_curve.plot(ax=ax1, label="Strategy", color="#2563eb", linewidth=1.5)
            # Buy & hold
            start_price = self.signals_df["Close"].iloc[0]
            bh = self.signals_df["Close"] / start_price * self.equity_curve.iloc[0]
            bh.plot(ax=ax1, label="Buy & Hold", color="#94a3b8", linewidth=1, linestyle="--")
            ax1.set_ylabel("Portfolio Value ($)")
            ax1.legend()
            ax1.grid(alpha=0.3)

            # ── Panel 2: Drawdown ──
            ax2 = axes[1]
            peak = self.equity_curve.cummax()
            drawdown = (self.equity_curve - peak) / peak * 100
            ax2.fill_between(drawdown.index, drawdown, 0, color="#ef4444", alpha=0.4)
            ax2.plot(drawdown, color="#ef4444", linewidth=0.8)
            ax2.set_ylabel("Drawdown (%)")
            ax2.grid(alpha=0.3)

            # ── Panel 3: Signals on price ──
            ax3 = axes[2]
            self.signals_df["Close"].plot(ax=ax3, color="#64748b", linewidth=1, label="Price")
            buys  = self.signals_df[self.signals_df["signal"] == 1]
            sells = self.signals_df[self.signals_df["signal"] == -1]
            ax3.scatter(buys.index,  buys["Close"],  marker="^", color="#22c55e", s=80, zorder=5, label="Buy")
            ax3.scatter(sells.index, sells["Close"], marker="v", color="#ef4444", s=80, zorder=5, label="Sell")
            ax3.set_ylabel("Price ($)")
            ax3.legend()
            ax3.grid(alpha=0.3)

            plt.tight_layout()
            safe_name = re.sub(r'[^\w\-]', '_', self.strategy_name)
            plt.savefig(f"backtest_{self.ticker}_{safe_name}.png", dpi=150)
            plt.show()
            print("[plot] Saved to disk as PNG")

        except ImportError:
            print("[plot] Install matplotlib: pip install matplotlib")


class Backtest:
    """
    Event-driven backtester with realistic assumptions:
    - Trades execute at next open (no look-ahead bias)
    - Commission charged on every trade
    - Slippage modelled as fixed % of price
    - Long-only by default (short support coming in Phase 2)
    """

    def __init__(
        self,
        df: pd.DataFrame,
        strategy,
        initial_capital: float = 10_000.0,
        commission_pct: float = 0.0,      # Alpaca paper/liquid tier is commission-free
        spread_pct: float = 0.0003,       # 0.03% spread for liquid Nasdaq stocks
        slippage_pct: float = 0.001,      # 0.1% slippage budget (conservative)
        ticker: str = "UNKNOWN",
        allow_shorts: bool = False       # Institutional-grade short support
    ):
        self.df = df.copy()
        self.strategy = strategy
        self.initial_capital = initial_capital
        self.commission_pct = commission_pct
        self.spread_pct = spread_pct
        self.slippage_pct = slippage_pct
        self.ticker = ticker
        self.allow_shorts = allow_shorts

    def run(self) -> BacktestResults:
        """Run the full backtest. Returns BacktestResults."""
        # 1. Generate signals from strategy
        signals_df = self.strategy.generate_signals(self.df)

        # 2. Simulate trades
        capital = self.initial_capital
        shares_held = 0
        entry_price = 0.0
        entry_date = None
        equity = []
        trades = []

        # Total cost per side (Spread + Slippage)
        cost_per_side = self.spread_pct + self.slippage_pct

        for i in range(len(signals_df)):
            row = signals_df.iloc[i]
            date = signals_df.index[i]

            # Execute at next open — use open price if available, else close
            exec_price = row.get("Open", row["Close"])

            # Apply spread and slippage
            buy_price  = exec_price * (1 + cost_per_side)
            sell_price = exec_price * (1 - cost_per_side)

            sig = row.get("signal", 0)

            # BUY signal (Long Entry or Short Exit)
            if sig == 1:
                if shares_held < 0: # Close short
                    commission = abs(shares_held) * buy_price * self.commission_pct
                    proceeds = abs(shares_held) * buy_price + commission # Cost to buy back
                    capital -= proceeds
                    shares_held = 0
                elif shares_held == 0: # Open long
                    commission = capital * self.commission_pct
                    investable = capital - commission
                    shares_held = investable // buy_price
                    if shares_held > 0:
                        capital -= (shares_held * buy_price + commission)
                        entry_price = buy_price
                        entry_date = date

            # SELL signal (Long Exit or Short Entry)
            elif sig == -1:
                if shares_held > 0: # Close long
                    commission = shares_held * sell_price * self.commission_pct
                    proceeds = shares_held * sell_price - commission
                    capital += proceeds
                    shares_held = 0
                elif shares_held == 0 and self.allow_shorts: # Open short
                    commission = capital * self.commission_pct
                    investable = capital - commission
                    shares_held = -(investable // sell_price)
                    if abs(shares_held) > 0:
                        capital += abs(shares_held) * sell_price - commission
                        entry_price = sell_price
                        entry_date = date

            # Mark-to-market equity
            market_value = shares_held * row["Close"]
            equity.append(capital + market_value)

        equity_curve = pd.Series(equity, index=signals_df.index, name="equity")
        trades_df = pd.DataFrame(trades)
        metrics = self._compute_metrics(equity_curve, trades_df, signals_df)

        return BacktestResults(
            equity_curve=equity_curve,
            trades=trades_df,
            metrics=metrics,
            signals_df=signals_df,
            strategy_name=self.strategy.name,
            ticker=self.ticker,
        )

    def _compute_metrics(
        self,
        equity: pd.Series,
        trades: pd.DataFrame,
        signals_df: pd.DataFrame,
    ) -> dict:
        # Returns
        if equity.empty or len(equity) == 0:
            return {k: 0 for k in ["total_return_pct","cagr_pct","sharpe","sortino",
                "max_drawdown_pct","win_rate_pct","profit_factor","total_trades",
                "avg_hold_days","best_trade_pct","worst_trade_pct",
                "buy_hold_return_pct","final_equity"]}
        total_return = (equity.iloc[-1] - self.initial_capital) / self.initial_capital
        years = (equity.index[-1] - equity.index[0]).days / 365.25
        cagr = (equity.iloc[-1] / self.initial_capital) ** (1 / max(years, 0.01)) - 1

        # Risk-adjusted returns
        daily_returns = equity.pct_change().dropna()
        excess = daily_returns - (0.05 / 252)  # Assume 5% risk-free rate
        sharpe = (excess.mean() / daily_returns.std()) * np.sqrt(252) if daily_returns.std() > 0 else 0

        downside = daily_returns[daily_returns < 0].std()
        sortino = (excess.mean() / downside) * np.sqrt(252) if downside > 0 else 0

        # Drawdown
        peak = equity.cummax()
        drawdown = (equity - peak) / peak
        max_drawdown = float(drawdown.min())

        # Trade stats
        if len(trades) > 0:
            winners = trades[trades["pnl"] > 0]
            losers  = trades[trades["pnl"] <= 0]
            win_rate = len(winners) / len(trades)
            gross_profit = winners["pnl"].sum() if len(winners) > 0 else 0
            gross_loss   = abs(losers["pnl"].sum()) if len(losers) > 0 else 1
            profit_factor = gross_profit / max(gross_loss, 0.01)
            avg_hold = trades["hold_days"].mean()
            best  = trades["pnl_pct"].max()
            worst = trades["pnl_pct"].min()
        else:
            win_rate = profit_factor = avg_hold = best = worst = 0

        # ── BENCHMARKING (QQQ Alignment) ──────────────────────────────────────
        from core.data.fetcher import fetch_ohlcv
        alpha_pct = 0
        info_ratio = 0
        try:
            # Sync Benchmark start to the day of the first trade (or first signal)
            # Find the first non-zero signal or trade
            first_trade_idx = 0
            if len(trades) > 0:
                first_trade_date = trades["entry_date"].iloc[0]
                first_trade_idx = signals_df.index.get_loc(first_trade_date)
            
            qqq_df = fetch_ohlcv("QQQ", signals_df.index[0].strftime("%Y-%m-%d"), signals_df.index[-1].strftime("%Y-%m-%d"))
            qqq_returns = qqq_df["Close"].pct_change().reindex(signals_df.index).fillna(0)
            
            # Aligned benchmark return from first trade onwards
            active_returns = daily_returns.iloc[first_trade_idx:] - qqq_returns.iloc[first_trade_idx:]
            
            alpha_pct = (total_return - (qqq_df["Close"].iloc[-1] / qqq_df["Close"].iloc[max(0, first_trade_idx)] - 1)) * 100
            
            tracking_error = active_returns.std()
            if tracking_error > 0:
                info_ratio = (active_returns.mean() / tracking_error) * np.sqrt(252)
        except Exception as e:
            print(f"[backtest] Info Ratio calculation failed: {e}")

        return {
            "total_return_pct":  round(total_return * 100, 2),
            "cagr_pct":          round(cagr * 100, 2),
            "sharpe":            round(float(sharpe), 3),
            "sortino":           round(float(sortino), 3),
            "max_drawdown_pct":  round(max_drawdown * 100, 2),
            "win_rate_pct":      round(win_rate * 100, 1),
            "profit_factor":     round(profit_factor, 3),
            "total_trades":      len(trades),
            "avg_hold_days":     round(float(avg_hold), 1),
            "best_trade_pct":    round(float(best), 2),
            "worst_trade_pct":   round(float(worst), 2),
            "buy_hold_return_pct": round(bh_return * 100, 2),
            "final_equity":      round(float(equity.iloc[-1]), 2),
            "alpha_vs_qqq_pct":  round(alpha_pct, 2),
            "information_ratio": round(float(info_ratio), 3)
        }

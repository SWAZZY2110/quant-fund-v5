import sys, os

# Add root directory to path to allow 'core' imports
root_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from core.data.fetcher import fetch_multiple
from research.backtesting.engine import Backtest
from core.strategies.base import MACrossover, RSIMeanReversion, MACDRSICombo
from core.risk.manager import RiskConfig, position_size, reward_risk_ratio, check_drawdown

from core.portfolio.portfolio import Portfolio
try:
    from research.live_sim import run_portfolio_sim
except ImportError:
    print("[warning] research.live_sim not found, skipping sim imports")

import matplotlib
matplotlib.use("Agg")


def run_backtests():
    TICKERS = ["AAPL", "MSFT", "GOOGL", "AMZN", "TSLA", "META", "NVDA"]
    START = "2018-01-01"
    END = "2024-01-01"
    INITIAL_CAPITAL = 10_000

    strategies = [
        MACrossover(fast=50, slow=200, ma_type="sma"),
        RSIMeanReversion(),
        MACDRSICombo(),
    ]

    print("\n[BACKTESTING]")

    data = fetch_multiple(TICKERS, START, END)

    all_results = []

    for ticker in TICKERS:
        df = data[ticker]

        for s in strategies:
            bt = Backtest(df, s, INITIAL_CAPITAL, ticker=ticker)
            result = bt.run()

            print(result.summary())
            all_results.append(result)

    best = max(all_results, key=lambda r: r.metrics["sharpe"])

    print("\nBEST STRATEGY:", best.strategy_name)
    print("Ticker:", best.ticker)


def run_live_sim():
    TICKERS = ["AAPL", "MSFT"]
    START = "2018-01-01"
    END = "2024-01-01"

    data = fetch_multiple(TICKERS, START, END)

    portfolio = run_portfolio_sim(
        data_dict=data,
        strategies=None,
        initial_capital=10_000
    )

    print(portfolio.get_equity_curve().tail())


if __name__ == "__main__":
    run_backtests()
    run_live_sim()
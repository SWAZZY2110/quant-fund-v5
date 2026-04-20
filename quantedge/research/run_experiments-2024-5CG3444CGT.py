import sys, os
# Add project root and core to path
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)
sys.path.insert(0, os.path.join(ROOT_DIR, 'core'))

from core.data.fetcher import fetch_multiple
from research.backtesting.engine import Backtest
from core.strategies.base import MACrossover, RSIMeanReversion, MACDRSICombo
from core.risk.manager import RiskConfig, position_size, reward_risk_ratio, check_drawdown

from core.portfolio.portfolio import Portfolio
from research.live_sim import run_portfolio_sim 

from core.sentiment.news_fetcher import fetch_news
from core.sentiment.analyzer import score_headlines
from core.sentiment.sentiment_signal import build_daily_sentiment
from core.strategies.sentiment_strategy import SentimentFilterStrategy

from core.ml.model import MLModel
from core.strategies.ml_strategy import XGBoostStrategy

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

def run_sentiment_backtest():
    print("\n[SENTIMENT BACKTESTING]")
    TICKER = "AAPL" # we'll just test one to be quick
    START = "2020-01-01"
    END = "2024-01-01"
    
    data = fetch_multiple([TICKER], START, END)
    df = data[TICKER]
    
    headlines = fetch_news(TICKER, max_items=200)
    scored = score_headlines(headlines, engine="finbert") # Try finbert if installed
    sentiment_series = build_daily_sentiment(scored, df.index)
    
    base_strategy = MACDRSICombo()
    sentiment_strategy = SentimentFilterStrategy(base_strategy, sentiment_series)
    
    res_plain = Backtest(df, base_strategy, 10000, ticker=TICKER).run()
    res_sent = Backtest(df, sentiment_strategy, 10000, ticker=TICKER).run()
    
    print("\n--- BASE STRATEGY ---")
    print(res_plain.summary())
    print("\n--- SENTIMENT FILTERED STRATEGY ---")
    print(res_sent.summary())

def run_ml_backtest():
    print("\n[ML BACKTESTING]")
    TICKER = "TSLA"  # Tesla is volatile, good for ML testing
    START = "2018-01-01"
    END = "2024-01-01"
    
    data = fetch_multiple([TICKER], START, END)
    df = data[TICKER]
    
    # Train the model
    # We will use the first 80% for training, 20% for testing
    model = MLModel(TICKER)
    metrics = model.train(df, train_ratio=0.8)
    
    # CRITICAL FIX: Only backtest on the 20% OUT-OF-SAMPLE data
    # Otherwise, the model trades on data it already saw during training!
    from core.ml.feature_engineer import build_features
    # Determine the exact dates the model was tested on
    usable_data = build_features(df)
    split_idx = int(len(usable_data) * 0.8)
    test_start_date = usable_data.index[split_idx]
    
    out_of_sample_df = df.loc[test_start_date:]
    
    # Backtest using the trained model on unseen data
    ml_strategy = XGBoostStrategy(model)
    res = Backtest(out_of_sample_df, ml_strategy, 10000, ticker=TICKER).run()
    
    print("\n--- XGBOOST ML STRATEGY ---")
    print(res.summary())


if __name__ == "__main__":
    # run_backtests()
    # run_sentiment_backtest()
    run_ml_backtest()
    # run_live_sim()

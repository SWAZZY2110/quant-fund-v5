"""
Streamlit Dashboard for QuantEdge.
Visualises backtests, metrics, and equity curves interactively.
"""

import streamlit as st
import pandas as pd
import yfinance as yf
import traceback
import sys, os
# Add project root and core to path
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT_DIR)
sys.path.insert(0, os.path.join(ROOT_DIR, 'core'))
sys.path.insert(0, os.path.join(ROOT_DIR, 'research'))

from core.data.fetcher import fetch_ohlcv
from research.backtesting.engine import Backtest
from core.strategies.base import MACrossover, RSIMeanReversion, MACDRSICombo
from core.strategies.sentiment_strategy import SentimentFilterStrategy
from core.sentiment.news_fetcher import fetch_news
from core.sentiment.analyzer import score_headlines
from core.sentiment.sentiment_signal import build_daily_sentiment
from core.ml.model import MLModel
from core.strategies.ml_strategy import XGBoostStrategy

st.set_page_config(page_title="QuantEdge Dashboard", layout="wide")

st.title("📈 QuantEdge — Backtesting Dashboard")
st.markdown("Phase 4 Interactive Dashboard. Test strategies on historical data.")

# --- SIDEBAR CONTROLS ---
st.sidebar.header("Backtest Configuration")

ticker = st.sidebar.text_input("Ticker Symbol", value="AAPL", max_chars=10).upper()
col1, col2 = st.sidebar.columns(2)
start_date = col1.date_input("Start Date", pd.to_datetime("2020-01-01"))
end_date = col2.date_input("End Date", pd.to_datetime("2024-01-01"))
initial_capital = st.sidebar.number_input("Initial Capital ($)", min_value=1000, value=10000, step=1000)

strategy_choice = st.sidebar.selectbox(
    "Strategy",
    [
        "SMA Crossover (50/200)",
        "RSI Mean Reversion",
        "MACD + RSI Combo",
        "Sentiment Filtered (MACD+RSI)",
        "XGBoost ML"
    ]
)

run_button = st.sidebar.button("▶ Run Backtest", type="primary")

# --- MAIN LOGIC ---
if run_button:
    if not ticker:
        st.warning("Please enter a valid ticker.")
        st.stop()
        
    start_str = start_date.strftime("%Y-%m-%d")
    end_str = end_date.strftime("%Y-%m-%d")

    with st.spinner(f"Fetching data for {ticker}..."):
        try:
            df = fetch_ohlcv(ticker, start=start_str, end=end_str, use_cache=True)
            if df.empty:
                st.error("No data found. Check ticker and date range.")
                st.stop()
        except Exception as e:
            st.error(f"Error fetching data: {e}")
            st.stop()

    st.success(f"Data loaded: {len(df)} trading days.")

    with st.spinner("Preparing strategy..."):
        try:
            if strategy_choice == "SMA Crossover (50/200)":
                strategy = MACrossover(fast=50, slow=200, ma_type="sma")
                test_df = df
            
            elif strategy_choice == "RSI Mean Reversion":
                strategy = RSIMeanReversion()
                test_df = df
            
            elif strategy_choice == "MACD + RSI Combo":
                strategy = MACDRSICombo()
                test_df = df
            
            elif strategy_choice == "Sentiment Filtered (MACD+RSI)":
                st.info("Fetching and scoring news for sentiment analysis...")
                headlines = fetch_news(ticker, max_items=200, use_cache=True)
                scored = score_headlines(headlines, engine="vader") # default to vader for speed in UI
                sentiment_series = build_daily_sentiment(scored, df.index)
                
                base_strategy = MACDRSICombo()
                strategy = SentimentFilterStrategy(base_strategy, sentiment_series)
                test_df = df
                
            elif strategy_choice == "XGBoost ML":
                st.info("Training ML model on first 80% of data...")
                model = MLModel(ticker)
                # We need a longer timeline to train the model properly if possible, 
                # but we'll use the selected window for simplicity.
                metrics = model.train(df, train_ratio=0.8)
                
                # Slicing the data for out-of-sample backtest
                from core.ml.feature_engineer import build_features
                usable_data = build_features(df)
                split_idx = int(len(usable_data) * 0.8)
                test_start_date = usable_data.index[split_idx]
                
                test_df = df.loc[test_start_date:]
                strategy = XGBoostStrategy(model)
                st.info(f"Model trained. Accuracy on test set: {metrics.get('accuracy', 0):.1%}")
                st.info(f"Running backtest strictly out-of-sample ({len(test_df)} days)...")

            # Run Backtest
            bt = Backtest(test_df, strategy, initial_capital, ticker=ticker)
            result = bt.run()
            
            # --- DISPLAY RESULTS ---
            st.divider()
            st.subheader(f"Results: {result.strategy_name} on {ticker}")
            
            m = result.metrics
            
            # Top metrics cards
            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric("Total Return", f"{m['total_return_pct']:.2f}%")
            c2.metric("CAGR", f"{m['cagr_pct']:.2f}%")
            c3.metric("Sharpe Ratio", f"{m['sharpe']:.2f}")
            c4.metric("Win Rate", f"{m['win_rate_pct']:.1f}%")
            c5.metric("Buy & Hold", f"{m['buy_hold_return_pct']:.2f}%")

            # Plotly Equity Curve
            st.markdown("### Equity Curve vs Baseline")
            import plotly.graph_objects as go
            
            fig = go.Figure()
            
            # Strategy curve
            fig.add_trace(go.Scatter(
                x=result.equity_curve.index, 
                y=result.equity_curve.values,
                mode='lines',
                name='Strategy Equity',
                line=dict(color='#2563eb', width=2)
            ))
            
            # Buy & Hold curve
            start_price = result.signals_df["Close"].iloc[0]
            bh = result.signals_df["Close"] / start_price * result.equity_curve.iloc[0]
            fig.add_trace(go.Scatter(
                x=bh.index, 
                y=bh.values,
                mode='lines',
                name='Buy & Hold',
                line=dict(color='#94a3b8', width=1, dash='dash')
            ))
            
            fig.update_layout(
                yaxis_title='Account Value ($)',
                hovermode='x unified',
                template='plotly_white',
                margin=dict(l=0, r=0, t=30, b=0),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
            )
            st.plotly_chart(fig, use_container_width=True)
            
            # Trade Log
            st.markdown("### Trade Log")
            if not result.trades.empty:
                # Format dates to drop time exactly
                formatted_trades = result.trades.copy()
                formatted_trades['entry_date'] = pd.to_datetime(formatted_trades['entry_date']).dt.strftime('%Y-%m-%d')
                formatted_trades['exit_date'] = pd.to_datetime(formatted_trades['exit_date']).dt.strftime('%Y-%m-%d')
                st.dataframe(formatted_trades, use_container_width=True)
            else:
                st.info("No trades executed during this period.")

        except Exception as e:
            st.error(f"Backtest engine failed: {e}")
            st.code(traceback.format_exc())

else:
    st.info("Configure your backtest in the sidebar and click **Run**.")


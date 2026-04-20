"""
Master trading bot script.

Runs on a daily basis (cron job) to:
1. Download latest historical data.
2. Train XGBoost ML models dynamically.
3. Fetch daily news for sentiment NLP filtering.
4. Execute trades via Alpaca Paper API.
"""
import sys, os
import time
import argparse
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta

# Add project root and core to path
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)
sys.path.insert(0, os.path.join(ROOT_DIR, 'core'))

from core.data.fetcher import fetch_ohlcv
from core.ml.model import MLModel
from core.strategies.ml_strategy import XGBoostStrategy
from core.sentiment.news_fetcher import fetch_news
from core.sentiment.analyzer import score_headlines
from core.sentiment.sentiment_signal import build_daily_sentiment
from core.strategies.sentiment_strategy import SentimentFilterStrategy
from core.data.scanner import select_top_stocks
from core.regime.manifold import RegimeManifold, BEAR_CRASH, BEAR_DRIFT, BULL_MOMENTUM, BULL_TREND
from core.signals.indicators import atr
from production.alpaca_trader import AlpacaTrader

def get_local_time(dt):
    """Converts an aware datetime (standard or pandas) to local machine time."""
    if hasattr(dt, 'to_pydatetime'):
        return dt.to_pydatetime().astimezone()
    return dt.astimezone()

def smart_sleep(seconds: float, reason: str = "Market is closed"):
    """
    Sleeps in segments, providing a status update every hour.
    """
    while seconds > 0:
        # If more than an hour, sleep 1 hour. If less, sleep the remainder.
        sleep_chunk = min(seconds, 3600)
        
        if seconds > 3600:
            print(f"[DAEMON] {reason}. Heartbeat: {seconds/3600:.1f} hours left...")
        elif seconds > 60:
            print(f"[DAEMON] {reason}. Heartbeat: {seconds/60:.1f} minutes left...")
            
        time.sleep(sleep_chunk)
        seconds -= sleep_chunk

def run_daily_cycle(tickers: list[str], trader: AlpacaTrader, target_risk_pct: float = 0.05):
    """Executes a single cycle over the required tickers."""
    print("="*60)
    print(f"QuantEdge Event Trigger - {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print("="*60)

    # Date ranges: We fetch 4 years of history to train the ML properly
    end_date = datetime.now()
    start_date = end_date - timedelta(days=365*4)
    start_str = start_date.strftime("%Y-%m-%d")
    end_str = end_date.strftime("%Y-%m-%d")

    # ── GLOBAL REGIME CHECK (SPY) ─────────────────────────────────────────────
    print("\n[DAEMON] Evaluating Global Market Regime (SPY)...")
    try:
        spy_df = fetch_ohlcv("SPY", start_str, end_str, use_cache=False)
        rm = RegimeManifold()
        regime_df = rm.calculate_regime(spy_df)
        global_regime = regime_df["regime"].iloc[-1]
    except Exception as e:
        print(f"[DAEMON] Failed to detect Global Regime: {e}. Defaulting to WANDERING.")
        global_regime = "WANDERING"
    
    # Regime Multipliers: 
    # CRASH = No longs | DRIFT = 25% exposure | BULL = 100% exposure
    regime_multipliers = {
        "BEAR_CRASH": 0.0,
        "BEAR_DRIFT": 0.25,
        "WANDERING": 0.60,
        "BULL_TREND": 1.0,
        "BULL_MOMENTUM": 1.2
    }
    regime_mult = regime_multipliers.get(global_regime, 0.60)
    print(f"[DAEMON] Global Regime: {global_regime} (Exposure Multiplier: {regime_mult}x)")

    # ── PORTFOLIO VOLATILITY TARGETING (Phase 4) ─────────────────────────────
    print("[DAEMON] Calculating Optimal Portfolio Weights (1% Vol Target)...")
    from core.risk.vol_targeting import get_portfolio_weights
    from core.data.fetcher import fetch_multiple
    
    # Pre-fetch history for ALL tickers to build covariance matrix
    # (Using 60-day window as specified)
    cov_start = (end_date - timedelta(days=90)).strftime("%Y-%m-%d")
    all_prices = fetch_multiple(tickers, start=cov_start, end=end_str)
    
    # Convert dict of DFs to a single Close price DataFrame
    price_matrix = pd.DataFrame({
        t: all_prices[t]["Close"] for t in tickers if not all_prices[t].empty
    }).ffill()
    
    valid_tickers = price_matrix.columns.tolist()
    optimal_weights = get_portfolio_weights(price_matrix, valid_tickers)
    
    trade_intents = []

    for ticker in tickers:
        print(f"\n>> Assessing: {ticker}")
        
        # 1. Fetch OHLCV Market Data
        try:
            df = fetch_ohlcv(ticker, start_str, end_str, use_cache=False)
        except Exception as e:
            print(f"Failed to fetch data for {ticker}: {e}")
            continue
            
        # 1b. Earnings Guard (Skip trading near announcement window)
        from core.data.earnings_filter import is_near_earnings
        if is_near_earnings(ticker, days_buffer=3):
            print(f"[{ticker}] Skipping cycle: Near earnings announcement.")
            continue
            
        print(f"[{ticker}] Processing Signal Pipeline...")
            
        if len(df) < 100:
            print(f"[{ticker}] Insufficient data. Skipping.")
            continue

        # 2. News Sentiment Feature
        headlines = fetch_news(ticker, max_items=20, use_cache=False)
        scored = score_headlines(headlines, engine="vader")
        sentiment_score = scored["compound"].mean() if not scored.empty else 0.5
        norm_sentiment = (sentiment_score + 1) / 2
        sentiment_series = build_daily_sentiment(scored, df.index)
        
        # 3. Alpha Intelligence (Genetic Hyper-Tuning for each stock)
        model = MLModel(ticker)
        print(f"[{ticker}] Self-Optimizing Brain with News Pulse ({norm_sentiment:.2f})...")
        metrics = model.train(df, sentiment_df=sentiment_series, train_ratio=0.90) 
        
        accuracy = metrics.get("accuracy", 0)
        calibration = metrics.get("calibration", 0.5) # New calibration metric
        
        if accuracy < 0.50 or calibration < 0.70:
            status = "Low Confidence" if accuracy < 0.5 else "Poor Calibration"
            print(f"[{ticker}] AI {status} ({accuracy:.1%}/{calibration:.2f}). Going Flat.")
            trader.sync_position(ticker, 0, 0)
            continue
            
        ml_strat = XGBoostStrategy(model, sentiment_score=norm_sentiment)
        final_strategy = SentimentFilterStrategy(ml_strat, sentiment_series)
        
        # 4. Signal Generation
        signals_df = final_strategy.generate_signals(df)
        target_holding = int(signals_df["holding"].iloc[-1])
        confidence = signals_df["confidence"].iloc[-1]
        
        # 5. Position Sizing & Portfolio-Level Risk (Phase 4)
        # Replaces old vol_multiplier and kelly_multiplier
        # optimal_weights already targets 1% daily vol globally
        base_weight = optimal_weights.get(ticker, 0)
        
        # Calculate ATR for Dynamic Stops (Still needed for trade execution)
        atr_val = atr(df["High"], df["Low"], df["Close"], 14).iloc[-1]
        current_price = df["Close"].iloc[-1]
        
        # Composite dynamic risk adjusted by Global Regime
        dynamic_risk = base_weight * regime_mult
        
        # Apply Regime-based gating: In BEAR_CRASH, only allow exits or shorts
        if global_regime == "BEAR_CRASH" and target_holding == 1:
            print(f"[{ticker}] !! REGIME LOCK !! No Longs allowed in {global_regime}. Going Flat.")
            target_holding = 0
            dynamic_risk = 0
            
        # Stop/TP prices (Technical Guardrails)
        atr_sl_dist = atr_val * 2.0
        atr_tp_dist = atr_val * 4.0
        stop_price = round(current_price - atr_sl_dist, 2) if target_holding == 1 else round(current_price + atr_sl_dist, 2)
        tp_price = round(current_price + atr_tp_dist, 2) if target_holding == 1 else round(current_price - atr_tp_dist, 2)

        print(f"[{ticker}] Signal: {target_holding} | Conf: {confidence:.1%} | Adj Risk: {dynamic_risk:.1%} (Stability: {calibration:.2f})")
        print(f"[{ticker}] ATR ({atr_val:.2f}) -> Dynamic Stop: {stop_price} | Target: {tp_price}")
        
        trade_intents.append({
            'ticker': ticker,
            'holding': target_holding,
            'risk': dynamic_risk,
            'stop_price': stop_price,
            'tp_price': tp_price
        })

    # 6. Global Exposure Management
    total_requested_risk = sum(item['risk'] for item in trade_intents if item['holding'] != 0)
    scaling_factor = 1.0
    if total_requested_risk > 1.0:
        scaling_factor = 1.0 / total_requested_risk
        print(f"\n[DAEMON] Total Risk ({total_requested_risk:.1%}) exceeds Buying Power limit! Scaling down by {scaling_factor:.2f}x...")

    # 7. Final Execution Cycle
    print(f"\n[DAEMON] Executing Multi-Stock Rebalance...")
    for intent in trade_intents:
        final_risk = intent['risk'] * scaling_factor
        trader.sync_position(
            intent['ticker'], 
            intent['holding'], 
            final_risk, 
            stop_price=intent.get('stop_price'), 
            tp_price=intent.get('tp_price')
        )

    print("\n" + "="*60)
    print("Event Cycle Completed.")
    print("="*60)

# Global configuration for rebalancing frequency
REBALANCE_EVERY = 5 # trading days (matches the 5-day prediction horizon)

def main_loop(tickers: list[str], target_risk_pct: float = 0.05, daemon: bool = False, trader=None):
    if trader is None:
        try:
            trader = AlpacaTrader()
        except Exception as e:
            print(f"[FATAL] Could not connect to Alpaca Brokerage: {e}")
            return
            
    while True:
        clock = trader.api.get_clock()
        
        if not clock.is_open and daemon:
            # Market is closed AND we are in continuous mode
            # Calculate EXACT seconds until the market opens tomorrow/after weekend
            time_until_open = clock.next_open - clock.timestamp
            # Buffer: 10 minutes after open (as requested)
            wait_seconds = time_until_open.total_seconds() + (10 * 60)
            
            local_wakeup = get_local_time(clock.next_open + timedelta(minutes=10))
            wakeup_str = local_wakeup.strftime("%Y-%m-%d %H:%M:%S")
            
            print(f"\n[DAEMON] Market is closed. SLEEPING until sniper window (10m after open).")
            print(f"[DAEMON] Targeted Wake-up: {wakeup_str} (Local Time)")
            
            smart_sleep(wait_seconds, reason="Sleeping until market open")
            continue
            
        print("[DAEMON] Market is evaluated as active! Proceeding with algorithmic cycle...")
        run_daily_cycle(tickers, trader, target_risk_pct)
        
        if not daemon:
            print("[INFO] Daemon mode is OFF. Exiting after a single run.")
            break
            
        # Synchronize with the next day's opening bell
        new_clock = trader.api.get_clock()
        time_until_open = new_clock.next_open - new_clock.timestamp
        # Wait until the next open + 10 minute 'sniper' buffer
        wait_seconds = time_until_open.total_seconds() + (10 * 60)
        
        local_wakeup = get_local_time(new_clock.next_open + timedelta(minutes=10))
        wakeup_str = local_wakeup.strftime("%Y-%m-%d %H:%M:%S")
        
        print(f"\n[DAEMON] Cycle complete. Sleeping until tomorrow's opening (10m buffer).")
        print(f"[DAEMON] Targeted Wake-up: {wakeup_str} (Local Time)")
        smart_sleep(wait_seconds, reason="Daily wait")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="QuantEdge Alpha Bot")
    
    TOP_20_SPY = [
        "AAPL", "MSFT", "NVDA", "AMZN", "META", "GOOGL", "BRK-B", "JPM", "XOM",
        "UNH", "V", "PG", "MA", "JNJ", "HD", "CVX", "ABBV", "PEP", "AVGO", "COST"
    ]
    
    parser.add_argument("--tickers", nargs='+', default=TOP_20_SPY, 
                        help="List of tickers to process")
    parser.add_argument("--risk_pct", type=float, default=0.05, 
                        help="Percentage of total portfolio value to risk per trade (e.g. 0.05 for 5 percent)")
    parser.add_argument("--daemon", action="store_true", 
                        help="Run the script continuously, evaluating every day during market hours.")
    args = parser.parse_args()
    
    # If no tickers provided (manually via CLI), run the Daily Scanner
    tickers = args.tickers
    if not tickers or tickers == TOP_20_SPY:
        print("[DAEMON] No custom tickers provided. Running Daily Nasdaq-100 Scanner...")
        tickers = select_top_stocks(20)
        if not tickers:
            print("[DAEMON] Scanner failed. Falling back to TOP_20 list.")
            tickers = TOP_20_SPY
            
    trader = AlpacaTrader()
    main_loop(tickers, args.risk_pct, args.daemon, trader)

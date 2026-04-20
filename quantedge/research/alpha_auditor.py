"""
Alpha Reliability Auditor
-------------------------
Verifies the mathematical "Edge" of the AI system using a Walk-Forward method.
Proves if the confidence scores are 'calibrated' and if the strategy survives 
aggressive (100% bankroll) allocation.
"""

import sys, os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
from tqdm import tqdm

# Add project root to path
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

from core.data.fetcher import fetch_ohlcv
from core.ml.model import MLModel
from core.strategies.ml_strategy import XGBoostStrategy

def run_audit(ticker: str, months: int = 12):
    print(f"\n[AUDITOR] Initiating Stress Test for {ticker} ({months} months)...")
    
    # 1. Fetch deep history (4 years total: 3 for training, 1 for audit)
    end_date = datetime.now()
    start_date = end_date - timedelta(days=365*4)
    df = fetch_ohlcv(ticker, start_date.strftime("%Y-%m-%d"), end_date.strftime("%Y-%m-%d"))
    
    if len(df) < 500:
        print("[ERROR] Insufficient data for audit.")
        return

    # 2. Setup Walk-Forward Windows
    # We move forward 1 week at a time
    audit_start_idx = len(df) - (months * 21) # Approx 21 trading days per month
    
    audit_results = []
    
    print(f"[AUDITOR] Running {months * 4} walk-forward iterations...")
    
    for i in tqdm(range(audit_start_idx, len(df) - 5, 5)):
        window_df = df.iloc[:i]
        
        # FIX: The test set needs context (padding) to calculate indicators (SMA, RSI, etc.)
        # Otherwise, build_features returns empty data because it can't calculate a 50-day SMA on 5 days of data.
        pad = 200
        active_test_df = df.iloc[max(0, i - pad) : i + 5] 
        
        # Train Model
        model = MLModel(ticker)
        model.train(window_df, train_ratio=0.85)
        
        # Predict on Test Set (with context)
        full_preds = model.predict_signals(active_test_df)
        # Squeeze out only the new 5 days we are auditing
        preds_df = full_preds.iloc[-5:]
        
        if preds_df["signal"].abs().sum() == 0:
            # Still zero? Log it.
            pass

        # Record results
        for idx, row in preds_df.iterrows():
            if idx in df.index:
                try:
                    next_idx = df.index.get_loc(idx) + 1
                    if next_idx < len(df):
                        after_price = df.iloc[next_idx]["Close"]
                        current_price = df.loc[idx, "Close"]
                        win = 1 if after_price > current_price else 0
                        
                        ret = (after_price / current_price) - 1
                        
                        audit_results.append({
                            "date": idx,
                            "confidence": row["confidence"],
                            "signal": row["signal"],
                            "win": win,
                            "return": ret
                        })
                except Exception as e:
                    continue
    
    audit_df = pd.DataFrame(audit_results)
    if audit_df.empty:
        print("[ERROR] Audit produced NO results! Check if feature engineering is dropping all rows.")
        return

    # Debug: Check signal distribution
    print(f"[DEBUG] Signals: {audit_df['signal'].value_counts().to_dict()}")
    print(f"[DEBUG] Avg Confidence: {audit_df['confidence'].mean():.2f}")

    # 3. Analyze Calibration
    # Group by confidence buckets
    audit_df["conf_bucket"] = (audit_df["confidence"] // 0.1) * 10
    calibration = audit_df.groupby("conf_bucket")["win"].mean()
    
    # 4. Simulate Aggressive Equity
    initial_cap = 100000.0
    equity = [initial_cap]
    for _, row in audit_df.iterrows():
        # Aggressive Kelly-like scaling: if confidence > 0.6, bet 100%
        # (This is what the user requested to test)
        allocation = 1.0 if row["confidence"] > 0.6 else 0.2
        trade_return = row["return"] * row["signal"] * allocation
        new_equity = equity[-1] * (1 + trade_return)
        equity.append(new_equity)
    
    # 5. Reporting
    print("\n" + "="*40)
    print(f"AUDIT REPORT: {ticker}")
    print("="*40)
    print(f"Final Equity:  ${equity[-1]:,.2f}")
    print(f"Total Return:  {(equity[-1]/initial_cap - 1)*100:.2f}%")
    print(f"Win Rate:      {audit_df['win'].mean()*100:.1f}%")
    
    # Calibration Proximity
    print("\nCalibration Audit:")
    for bucket, rate in calibration.items():
        print(f"  {bucket}%-{bucket+10}% Conf -> Real Win Rate: {rate*100:.1f}%")

    # 6. Plotting
    plt.figure(figsize=(12, 6))
    
    # Plot equity curve
    plt.subplot(1, 2, 1)
    plt.plot(equity, color='green')
    plt.title(f"{ticker} Aggressive Equity Curve")
    plt.ylabel("Portfolio Value ($)")
    
    # Plot Calibration
    plt.subplot(1, 2, 2)
    plt.bar(calibration.index.astype(str), calibration.values, color='blue', alpha=0.6)
    plt.axhline(0.5, color='red', linestyle='--')
    plt.title("Calibration (Confidence vs reality)")
    plt.ylabel("Actual Win Rate")
    
    plt.tight_layout()
    plt.savefig(f"audit_{ticker}.png")
    print(f"\n[AUDITOR] Report saved to audit_{ticker}.png")
    plt.show()

if __name__ == "__main__":
    ticker = sys.argv[1] if len(sys.argv) > 1 else "NVDA"
    run_audit(ticker)

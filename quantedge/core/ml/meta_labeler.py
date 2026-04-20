"""
Meta-Labeler: A secondary ML layer to filter primary model signals.
Learns to predict when the primary model's prediction is likely to be correct.
"""

import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import recall_score, precision_score

class MetaLabeler:
    def __init__(self, ticker: str):
        self.ticker = ticker
        self.meta_model = None
        self.features = []

    def train(self, X: pd.DataFrame, y_true: pd.Series, y_pred: pd.Series):
        """
        Train the meta-labeler.
        X: features
        y_true: actual ground truth (binary)
        y_pred: primary model binary predictions
        """
        self.features = X.columns.tolist()
        
        # Meta-target: 1 if primary model was correct, 0 otherwise
        y_meta = (y_pred == y_true).astype(int)
        
        # Calculate balance
        num_pos = (y_meta == 1).sum()
        num_neg = (y_meta == 0).sum()
        balance_ratio = num_neg / num_pos if num_pos > 0 else 1.0

        params = {
            'n_estimators': 100,
            'max_depth': 4,
            'learning_rate': 0.05,
            'scale_pos_weight': balance_ratio,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'eval_metric': 'logloss',
            'random_state': 42
        }

        # ── 70/30 OUT-OF-SAMPLE VALIDATION ────────────────────────────────────
        split_idx = int(len(X) * 0.7)
        X_train, X_val = X.iloc[:split_idx], X.iloc[split_idx:]
        y_m_train, y_m_val = y_meta.iloc[:split_idx], y_meta.iloc[split_idx:]

        print(f"[meta] Training Meta-Labeler for {self.ticker} (70/30 Split)...")
        self.meta_model = xgb.XGBClassifier(**params)
        self.meta_model.fit(X_train, y_m_train)
        
        # OOS Evaluation
        meta_preds = self.meta_model.predict(X_val)
        val_recall = recall_score(y_m_val, meta_preds)
        val_precision = precision_score(y_m_val, meta_preds)
        
        print(f"[meta] OOS Evaluation -> Recall: {val_recall:.2f} | Precision: {val_precision:.2f}")
        
        if val_recall < 0.55:
            print(f"[meta] WARNING: Meta-Labeler recall ({val_recall:.2f}) below 0.55 threshold. Risk of signal decay.")

    def filter_signals(self, X: pd.DataFrame, primary_signals: pd.Series, threshold: float = 0.6) -> pd.DataFrame:
        """
        Filters primary signals based on meta-labeler confidence.
        threshold: required confidence for the meta-labeler to 'approve' the trade.
        """
        if self.meta_model is None:
            return pd.DataFrame({'filtered_signal': primary_signals, 'meta_confidence': 1.0}, index=X.index)

        probs = self.meta_model.predict_proba(X[self.features])[:, 1]
        
        # Only keep the signal if meta-labeler is confident the primary is correct
        filtered = np.where(probs >= threshold, primary_signals, 0)
        
        return pd.DataFrame({
            'filtered_signal': filtered,
            'meta_confidence': probs
        }, index=X.index)

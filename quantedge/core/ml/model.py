"""
Train an XGBoost classifier to predict next-day price movement.
"""

import pandas as pd
import numpy as np
import xgboost as xgb
import optuna
from sklearn.metrics import accuracy_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.calibration import CalibratedClassifierCV
from core.ml.feature_engineer import build_features, get_feature_columns

class MLModel:
    def __init__(self, ticker: str):
        self.ticker = ticker
        self.model = None
        self.features = []
        self.best_params = {
            'n_estimators': 150,
            'learning_rate': 0.05,
            'max_depth': 4,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'objective': 'multi:softprob', # Ternary Support (-1, 0, 1)
            'num_class': 3,
            'eval_metric': 'mlogloss'
        }

    def train(self, df: pd.DataFrame, sentiment_df: pd.DataFrame = None, train_ratio: float = 0.8) -> dict:
        """
        Train the ML model with financial objective optimization.
        """
        data = build_features(df, sentiment_df=sentiment_df)
        if data.empty:
            print(f"[ml] Error: feature engineering returned empty for {self.ticker}")
            return {}

        self.features = get_feature_columns(data)
        
        # Split train/test temporally + EMBARGO (5 days)
        split_idx = int(len(data) * train_ratio)
        embargo = 5
        train_data = data.iloc[:split_idx]
        test_data = data.iloc[split_idx + embargo:] # EMBARGO

        X_train = train_data[self.features]
        # Map labels [-1, 0, 1] -> [0, 1, 2] for XGBoost
        y_train = (train_data["target"] + 1).astype(int) 
        X_test = test_data[self.features]
        y_test = (test_data["target"] + 1).astype(int)

        # Calculate class balance for scale_pos_weight
        num_pos = (y_train == 1).sum()
        num_neg = (y_train == 0).sum()
        balance_ratio = num_neg / num_pos if num_pos > 0 else 1.0
        
        # ── RISK-ADJUSTED OPTUNA TUNING (TimeSeriesSplit) ──────────────────────
        tscv = TimeSeriesSplit(n_splits=3)

        def objective(trial):
            params = {
                'n_estimators': trial.suggest_int('n_estimators', 50, 300),
                'max_depth': trial.suggest_int('max_depth', 3, 6),
                'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.1),
                'subsample': trial.suggest_float('subsample', 0.6, 0.9),
                'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 0.9),
                'scale_pos_weight': balance_ratio,
                'eval_metric': 'logloss',
                'random_state': 42
            }
            
            sharpe_scores = []
            
            # Walk-forward validation
            for train_idx, val_idx in tscv.split(X_train):
                X_t, y_t = X_train.iloc[train_idx], y_train.iloc[train_idx]
                X_v, y_v = X_train.iloc[val_idx], y_train.iloc[val_idx]
                
                clf = xgb.XGBClassifier(**params)
                clf.fit(X_t, y_t)
                
                # Financial Objective: Sharpe Ratio of the signals
                probs = clf.predict_proba(X_v)[:, 1]
                # Map [0,1] to [-1, 1] for returns
                signals = np.where(probs > 0.5, 1, -1)
                
                # Mock returns based on target (binary but used as proxy for direction)
                returns = signals * (y_v.values * 2 - 1) 
                
                if returns.std() > 0:
                    sharpe = (returns.mean() / returns.std()) * np.sqrt(252)
                else:
                    sharpe = 0
                sharpe_scores.append(sharpe)
            
            return np.mean(sharpe_scores)

        print(f"[ml] Optimising {self.ticker} for Sharpe Ratio...")
        study = optuna.create_study(direction='maximize')
        study.optimize(objective, n_trials=30)
        
        self.best_params = study.best_params
        
        # ── FINAL CALIBRATED FIT ──────────────────────────────────────────────
        print(f"[ml] Fitting final calibrated model...")
        base_clf = xgb.XGBClassifier(**self.best_params, random_state=42)
        
        # Use Platt Scaling (sigmoid) for calibration
        self.model = CalibratedClassifierCV(base_clf, method='sigmoid', cv=3)
        self.model.fit(X_train, y_train)

        # Report on Test Set
        probs = self.model.predict_proba(X_test)[:, 1]
        preds = (probs > 0.5).astype(int)
        
        # Accuracy & Calibration Score (Simplified)
        acc = accuracy_score(y_test, preds)
        cal_error = np.mean(np.abs(probs - y_test))
        
        print(f"[ml] {self.ticker} Final -> Acc: {acc:.2f} | Calib: {1-cal_error:.2f}")
        return {
            "accuracy": acc,
            "calibration": 1 - cal_error,
            "params": self.best_params
        }


    def predict_signals(self, df: pd.DataFrame, sentiment_df: pd.DataFrame = None) -> pd.DataFrame:
        """
        Predict signals + confidence using technical features + sentiment.
        Returns DataFrame with 'signal' (+1/-1) and 'confidence' (0.5 to 1.0).
        """
        data = build_features(df, sentiment_df=sentiment_df)
        if data.empty:
            out = pd.DataFrame({'signal': 0, 'confidence': 0.5}, index=df.index)
            return out

        X = data[self.features]
        
        # Get raw probabilities: [0 (Short), 1 (Neutral), 2 (Long)]
        probs = self.model.predict_proba(X)
        
        # Signal: Map probabilities to high-conviction ternary signal
        # We only take non-neutral if confidence > 0.4
        signals = []
        for p in probs:
            if p[2] > 0.4:   # Long confidence
                signals.append(1)
            elif p[0] > 0.4: # Short confidence 
                signals.append(-1)
            else:
                signals.append(0)
        
        signals = np.array(signals)
        
        # Confidence: The probability of the chosen class
        confidences = np.max(probs, axis=1)
        
        sig_data = pd.DataFrame({
            'signal': signals,
            'confidence': confidences
        }, index=data.index)
        
        # ── SIGNAL SMOOTHING ──────────────────────────────────────────────────
        # Reduce flip-flopping by smoothing confidence over a 3-day window
        sig_data["confidence"] = sig_data["confidence"].rolling(window=3, min_periods=1).mean()
        
        # Align with the original input DataFrame
        out = pd.DataFrame({'signal': 0, 'confidence': 0.5}, index=df.index)
        out.update(sig_data)
        
        return out

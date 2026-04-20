"""
Gaussian Hidden Markov Model (HMM) for Market Regime Detection.
Optimized for SPY and QQQ to act as a global portfolio gate.

Uses Viterbi algorithm for decoding hidden states (Bull, Bear, Volatile).
"""

import numpy as np
import pandas as pd
from typing import Tuple

class MarketHMM:
    """
    A pure-numpy implementation of a Gaussian HMM for regime detection.
    Avoids external dependencies while providing high-fidelity state classification.
    """
    def __init__(self, n_states: int = 3, max_iter: int = 50):
        self.n_states = n_states
        self.max_iter = max_iter
        
        # HMM Parameters
        self.pi = None      # Initial state distribution
        self.A = None       # Transition probability matrix
        self.means = None   # Means of the Gaussian distributions
        self.covs = None    # Covariances of the Gaussian distributions

    def _gaussian_pdf(self, x: np.ndarray, mean: np.ndarray, cov: np.ndarray) -> np.ndarray:
        """Calculate multivariate Gaussian PDF."""
        n = x.shape[0] if x.ndim > 1 else 1
        d = len(mean)
        det = np.linalg.det(cov)
        inv = np.linalg.inv(cov)
        norm = 1.0 / (np.sqrt((2 * np.pi)**d * det))
        
        diff = x - mean
        exponent = -0.5 * np.sum(diff @ inv * diff, axis=1 if x.ndim > 1 else 0)
        return norm * np.exp(exponent)

    def train(self, X: np.ndarray):
        """
        Train the HMM using the EM (Expectation-Maximization) algorithm.
        X is assumed to be log-returns + volatility features.
        """
        n_samples, n_features = X.shape
        
        # 1. Initialize parameters randomly
        self.pi = np.full(self.n_states, 1.0 / self.n_states)
        self.A = np.full((self.n_states, self.n_states), 1.0 / self.n_states)
        
        # Initialize means using percentiles of data
        self.means = np.array([np.percentile(X, 100 * (i+1)/(self.n_states+1), axis=0) for i in range(self.n_states)])
        self.covs = np.array([np.eye(n_features) for _ in range(self.n_states)])

        for _ in range(self.max_iter):
            # --- Expectation Step (E-Step) ---
            # Forward algorithm
            alpha = np.zeros((n_samples, self.n_states))
            emissions = np.zeros((n_samples, self.n_states))
            for s in range(self.n_states):
                emissions[:, s] = self._gaussian_pdf(X, self.means[s], self.covs[s])
            
            alpha[0] = self.pi * emissions[0]
            for t in range(1, n_samples):
                alpha[t] = (alpha[t-1] @ self.A) * emissions[t]
                # Scale to prevent underflow
                alpha[t] /= np.sum(alpha[t])
                
            # Backward algorithm
            beta = np.zeros((n_samples, self.n_states))
            beta[-1] = 1.0
            for t in range(n_samples - 2, -1, -1):
                beta[t] = (self.A @ (emissions[t+1] * beta[t+1]))
                beta[t] /= np.sum(beta[t])

            # Gammas (Probability of being in state s at time t)
            gamma = alpha * beta
            gamma /= np.sum(gamma, axis=1, keepdims=True)
            
            # --- Maximization Step (M-Step) ---
            self.pi = gamma[0]
            self.means = (gamma.T @ X) / np.sum(gamma, axis=0, keepdims=True).T
            
            for s in range(self.n_states):
                diff = X - self.means[s]
                self.covs[s] = (gamma[:, s] * diff.T @ diff) / np.sum(gamma[:, s])
                # Regularization to prevent singular covariance
                self.covs[s] += np.eye(n_features) * 1e-6
                
            # Update transitions (A)
            xi = np.zeros((n_samples - 1, self.n_states, self.n_states))
            for t in range(n_samples - 1):
                denom = np.sum(alpha[t] * (self.A @ (emissions[t+1] * beta[t+1])))
                for i in range(self.n_states):
                    xi[t, i, :] = alpha[t, i] * self.A[i, :] * emissions[t+1, :] * beta[t+1, :] / denom
            
            self.A = np.sum(xi, axis=0) / np.sum(gamma[:-1], axis=0, keepdims=True).T

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Uses the Viterbi algorithm to find the most likely state sequence.
        """
        n_samples, n_features = X.shape
        viterbi = np.zeros((n_samples, self.n_states))
        backpointer = np.zeros((n_samples, self.n_states), dtype=int)
        
        emissions = np.zeros((n_samples, self.n_states))
        for s in range(self.n_states):
            emissions[:, s] = self._gaussian_pdf(X, self.means[s], self.covs[s])
            
        viterbi[0] = np.log(self.pi + 1e-10) + np.log(emissions[0] + 1e-10)
        
        for t in range(1, n_samples):
            for s in range(self.n_states):
                prob = viterbi[t-1] + np.log(self.A[:, s] + 1e-10)
                backpointer[t, s] = np.argmax(prob)
                viterbi[t, s] = np.max(prob) + np.log(emissions[t, s] + 1e-10)
                
        # Backtrack
        states = np.zeros(n_samples, dtype=int)
        states[-1] = np.argmax(viterbi[-1])
        for t in range(n_samples - 2, -1, -1):
            states[t] = backpointer[t+1, states[t+1]]
            
        return states

def get_market_regime(spy_df: pd.DataFrame, qqq_df: pd.DataFrame) -> pd.Series:
    """
    Combined Market HMM Gate.
    Labels: 0 (Bear/Volatile), 1 (Neutral), 2 (Bullish)
    """
    # 1. Feature Engineering for HMM
    spy_ret = np.log(spy_df["Close"] / spy_df["Close"].shift(1)).fillna(0)
    qqq_ret = np.log(qqq_df["Close"] / qqq_df["Close"].shift(1)).fillna(0)
    
    spy_vol = spy_ret.rolling(20).std().fillna(0)
    
    # Combined Feature Matrix
    X = np.stack([spy_ret.values, qqq_ret.values, spy_vol.values], axis=1)
    
    hmm = MarketHMM(n_states=3)
    hmm.train(X)
    
    states = hmm.predict(X)
    
    # Map states to regimes based on average return
    avg_retes = [spy_ret.values[states == s].mean() for s in range(3)]
    order = np.argsort(avg_retes) # [Bear, Neutral, Bull]
    
    regime_map = {order[0]: 0, order[1]: 1, order[2]: 2}
    final_regimes = [regime_map[s] for s in states]
    
    return pd.Series(final_regimes, index=spy_df.index)

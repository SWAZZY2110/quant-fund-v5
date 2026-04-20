"""
Pooled Time-Series Transformer for QuantEdge.
Architecture: 2 Attention Heads, 2 Encoder Layers, 20-day sequence length.
Optimized for CPU execution.
"""

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader, Dataset

class TimeSeriesTransformer(nn.Module):
    def __init__(self, input_dim: int, d_model: int = 64, n_heads: int = 2, n_layers: int = 2):
        super(TimeSeriesTransformer, self).__init__()
        
        self.encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, 
            nhead=n_heads, 
            dim_feedforward=d_model * 2,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(self.encoder_layer, num_layers=n_layers)
        
        self.input_proj = nn.Linear(input_dim, d_model)
        self.output_proj = nn.Linear(d_model, 1) # Binary classification (up/down)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x, mask=None):
        # x shape: [batch, seq_len, input_dim]
        x = self.input_proj(x)
        
        # Apply Causal Masking to ensure no lookahead bias within the sequence
        if mask is None:
            seq_len = x.size(1)
            mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1).bool().to(x.device)
            
        x = self.transformer(x, mask=mask)
        
        # Predict based on the last time step
        out = self.output_proj(x[:, -1, :])
        return self.sigmoid(out)

class PooledFinanceDataset(Dataset):
    def __init__(self, ticker_data_list: list[pd.DataFrame], seq_len: int = 20):
        """
        Pools data from multiple tickers into a single dataset.
        Each element is a (sequence, target) pair.
        """
        self.sequences = []
        self.targets = []
        
        for df in ticker_data_list:
            if len(df) < seq_len + 1: continue
            
            # features = df.drop(columns=['target']).values
            # target = df['target'].values
            
            # Using specific OHLCV + indicators as per feature_engineer.py
            # For simplicity, we assume the input DFs are already engineered.
            features = df.values # Expects [samples, features]
            
            # Target is the next day's movement (already shifted in build_features)
            # Wait, build_features returns target for THAT day. 
            # We want to predict the target associated with the LAST day in the sequence.
            
            for i in range(len(df) - seq_len):
                seq = features[i : i + seq_len, :-1] # all but the target col
                target = features[i + seq_len - 1, -1] # target for the final day in sequence
                self.sequences.append(seq)
                self.targets.append(target)
                
        self.sequences = torch.tensor(np.array(self.sequences), dtype=torch.float32)
        self.targets = torch.tensor(np.array(self.targets), dtype=torch.float32).unsqueeze(1)

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        return self.sequences[idx], self.targets[idx]

def train_pooled_transformer(ticker_data_list: list[pd.DataFrame], epochs: int = 10):
    """
    Trains the global transformer on pooled Nasdaq-100 data.
    """
    print(f"[ml] Training Pooled Transformer on {len(ticker_data_list)} tickers...")
    
    dataset = PooledFinanceDataset(ticker_data_list)
    loader = DataLoader(dataset, batch_size=64, shuffle=True)
    
    # Input dim is num of features
    input_dim = ticker_data_list[0].shape[1] - 1
    model = TimeSeriesTransformer(input_dim=input_dim)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.BCELoss()
    
    model.train()
    for epoch in range(epochs):
        total_loss = 0
        for seq, target in loader:
            optimizer.zero_grad()
            output = model(seq)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
        print(f"Epoch {epoch+1}/{epochs} | Loss: {total_loss/len(loader):.4f}")
        
    return model

def predict_series(model: TimeSeriesTransformer, df: pd.DataFrame, seq_len: int = 20) -> pd.Series:
    """
    Generate a series of probabilities for a full DataFrame using a sliding window.
    Ensures feature parity by calling build_features on padded windows.
    
    Context: (seq_len + 50) days to ensure SMA-50 and other indicators are valid.
    """
    from core.ml.feature_engineer import build_features, get_feature_columns
    
    model.eval()
    device = next(model.parameters()).device
    
    padding = 50 # max_indicator_lookback (SMA-50)
    window_size = seq_len + padding # 70 days
    
    # Probabilities for each day in the index
    # We can only predict from day 'window_size' onwards
    probs = pd.Series(0.5, index=df.index)
    
    print(f"[ml] Running Transformer inference on {len(df)} days...")
    
    for i in range(window_size, len(df) + 1):
        # Extract window: [i-window_size : i]
        window_raw = df.iloc[i - window_size : i]
        
        # Build features on this 70-day slice
        # Note: build_features drops rows with NaNs (the first 50)
        # Leaving exactly 20 rows (seq_len)
        window_features = build_features(window_raw)
        
        if len(window_features) < seq_len:
            # This handles cases where some indicators need more than 50 days 
            # or if build_features drops more rows than expected.
            continue
            
        # Get the feature columns (excluding target)
        feature_cols = get_feature_columns(window_features)
        
        # Take the LAST seq_len rows to match Transformer expectation
        seq_df = window_features[feature_cols].tail(seq_len)
        
        # Prepare tensor [1, seq_len, input_dim]
        seq_tensor = torch.tensor(seq_df.values, dtype=torch.float32).unsqueeze(0).to(device)
        
        with torch.no_grad():
            prob = model(seq_tensor).item()
            
        # Map back to the last date in the window
        # (The date associated with the last row in window_raw)
        target_date = window_raw.index[-1]
        probs.loc[target_date] = prob
        
    return probs

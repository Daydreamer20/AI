import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import torch
from torch.utils.data import Dataset, DataLoader, TensorDataset
from .features import add_technical_indicators


class TradingDataset(Dataset):
    """Creates sequence dataset from OHLCV CSV with optional feature engineering."""

    def __init__(self, csv_path, seq_len=32, feature_cols=None, scaler=None):
        df = pd.read_csv(csv_path, parse_dates=['timestamp'])
        df = df.sort_values('timestamp').reset_index(drop=True)
        df = add_technical_indicators(df)

        if feature_cols is None:
            # choose a reasonable default (close, returns, logret, sma10, rsi14, atr14, volume)
            feature_cols = ['close', 'ret', 'logret', 'sma10', 'rsi14', 'atr14', 'volume']

        X = df[feature_cols].values.astype(float)
        if scaler is None:
            self.scaler = StandardScaler()
            Xs = self.scaler.fit_transform(X)
        else:
            self.scaler = scaler
            Xs = self.scaler.transform(X)

        seqs = []
        targets = []
        for i in range(len(Xs) - seq_len - 1):
            seq = Xs[i:i+seq_len]
            next_close = df['close'].values[i+seq_len]
            last_close = df['close'].values[i+seq_len-1]
            target = 1.0 if next_close > last_close else 0.0
            seqs.append(seq)
            targets.append(target)

        self.X = torch.tensor(np.stack(seqs), dtype=torch.float32)
        self.y = torch.tensor(np.array(targets).astype(float), dtype=torch.float32)
        self.feature_cols = feature_cols
        self.seq_len = seq_len

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

    def get_dataloader(self, batch_size=64, shuffle=True):
        ds = TensorDataset(self.X, self.y)
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


def save_scaler(path, scaler):
    # scaler is picklable; use torch.save to keep single dependency
    torch.save(scaler, path)


def load_scaler(path):
    return torch.load(path)

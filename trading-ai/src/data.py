import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import torch


def load_ohlcv_csv(path):
    df = pd.read_csv(path, parse_dates=['timestamp'])
    # minimal validation
    required = set(['timestamp','open','high','low','close','volume'])
    if not required.issubset(df.columns):
        raise ValueError('CSV must contain timestamp,open,high,low,close,volume')
    df = df.sort_values('timestamp').reset_index(drop=True)
    return df


def make_sequences(df, seq_len=32, feature_cols=None, scaler=None):
    if feature_cols is None:
        feature_cols = ['open','high','low','close','volume']
    X = df[feature_cols].values.astype(float)
    if scaler is None:
        scaler = StandardScaler()
        X = scaler.fit_transform(X)
    else:
        X = scaler.transform(X)

    seqs = []
    targets = []
    for i in range(len(X) - seq_len - 1):
        seq = X[i:i+seq_len]
        # target: whether close in next step is higher than last close in seq
        next_close = df['close'].values[i+seq_len]
        last_close = df['close'].values[i+seq_len-1]
        target = 1.0 if next_close > last_close else 0.0
        seqs.append(seq)
        targets.append(target)
    Xt = np.stack(seqs)
    yt = np.array(targets).astype(float)
    return torch.tensor(Xt, dtype=torch.float32), torch.tensor(yt, dtype=torch.float32), scaler

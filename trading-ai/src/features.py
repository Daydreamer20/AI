import numpy as np
import pandas as pd


def add_returns(df, price_col='close'):
    df = df.copy()
    df['ret'] = df[price_col].pct_change().fillna(0.0)
    df['logret'] = np.log1p(df['ret']).fillna(0.0)
    return df


def sma(series, window):
    return series.rolling(window).mean()


def ema(series, window):
    return series.ewm(span=window, adjust=False).mean()


def rsi(series, window=14):
    delta = series.diff()
    up = delta.clip(lower=0).rolling(window).mean()
    down = -delta.clip(upper=0).rolling(window).mean()
    rs = up / (down + 1e-9)
    return 100 - (100 / (1 + rs))


def atr(df, window=14):
    high = df['high']
    low = df['low']
    close = df['close']
    tr1 = high - low
    tr2 = (high - close.shift()).abs()
    tr3 = (low - close.shift()).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr.rolling(window).mean()


def add_technical_indicators(df):
    df = df.copy()
    df = add_returns(df)
    df['sma10'] = sma(df['close'], 10)
    df['sma50'] = sma(df['close'], 50)
    df['ema12'] = ema(df['close'], 12)
    df['ema26'] = ema(df['close'], 26)
    df['rsi14'] = rsi(df['close'], 14)
    df['atr14'] = atr(df, 14)
    # fill nans simply
    df = df.fillna(method='bfill').fillna(0.0)
    return df

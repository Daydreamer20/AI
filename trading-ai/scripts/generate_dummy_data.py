import pandas as pd
import numpy as np
from pathlib import Path

def generate(path='data/dummy_ohlcv.csv', rows=2000):
    Path('data').mkdir(exist_ok=True)
    t0 = pd.Timestamp.now().floor('min') - pd.Timedelta(minutes=rows)
    timestamps = [t0 + pd.Timedelta(minutes=i) for i in range(rows)]
    prices = np.cumsum(np.random.randn(rows) * 0.2) + 100.0
    high = prices + np.random.rand(rows) * 0.2
    low = prices - np.random.rand(rows) * 0.2
    open_ = prices + np.random.randn(rows) * 0.05
    close = prices + np.random.randn(rows) * 0.05
    volume = np.random.randint(1, 1000, size=rows)
    df = pd.DataFrame({'timestamp': timestamps, 'open': open_, 'high': high, 'low': low, 'close': close, 'volume': volume})
    df.to_csv(path, index=False)
    print('Wrote', path)

if __name__ == '__main__':
    generate()

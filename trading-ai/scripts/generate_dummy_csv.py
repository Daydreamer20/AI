import pandas as pd
import numpy as np
from pathlib import Path
p = Path('data')
p.mkdir(exist_ok=True)
dates = pd.date_range(end=pd.Timestamp.utcnow(), periods=200, freq='T')
price = 20000 + np.cumsum(np.random.randn(len(dates)))*2
openp = price + np.random.randn(len(dates))*0.5
high = price + np.abs(np.random.randn(len(dates))*1.5)
low = price - np.abs(np.random.randn(len(dates))*1.5)
close = price
volume = np.abs(np.random.randn(len(dates))*10)
df = pd.DataFrame({'timestamp':dates, 'open':openp, 'high':high, 'low':low, 'close':close, 'volume':volume})
out = p / 'bybit_latest.csv'
df.to_csv(out, index=False)
print('Wrote', out)

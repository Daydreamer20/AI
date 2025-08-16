import requests
import pandas as pd
import time
from datetime import datetime

DEFAULT_HEADERS = {'User-Agent': 'trading-ai/0.1 (+https://example.com)'}


def _call_kline(symbol, interval, limit=200, _from=None):
    """Attempt multiple Bybit public endpoints and return parsed list of kline dicts.

    Returns empty list on failure.
    """
    candidates = [
        'https://api.bybit.com/public/linear/kline',
        'https://api.bybit.com/v2/public/kline/list',
        'https://api.bybit.com/public/spot/quote/v1/kline'
    ]
    params = {'symbol': symbol, 'interval': str(interval), 'limit': limit}
    if _from is not None:
        params['from'] = int(_from)

    # honor HTTP(S)_PROXY env vars
    import os
    proxies = None
    proxy = os.environ.get('HTTPS_PROXY') or os.environ.get('HTTP_PROXY')
    if proxy:
        proxies = {'http': proxy, 'https': proxy}

    last_exc = None
    for url in candidates:
        try:
            r = requests.get(url, params=params, timeout=10, headers=DEFAULT_HEADERS, proxies=proxies)
            r.raise_for_status()
            j = r.json()
            data = j.get('result') or j.get('data') or j.get('list') or j.get('result', {}).get('list') or []
            if isinstance(data, dict) and 'list' in data:
                data = data['list']
            # if we got a non-empty result, return it
            if data:
                return data
            # else maybe format differs; try to inspect keys
            # fallthrough to next candidate
        except requests.exceptions.HTTPError as e:
            last_exc = e
            # if forbidden, keep trying other endpoints
            continue
        except Exception as e:
            last_exc = e
            continue

    # if we reach here, nothing worked
    if last_exc is not None:
        raise last_exc
    return []


def fetch_klines(symbol='BTCUSDT', interval='1', limit=200, start_unix=None):
    """Fetch klines from Bybit and return a DataFrame with columns:
    timestamp, open, high, low, close, volume

    interval: Bybit interval string (1,3,5,15,30,60,240,1D,1W...). Use numeric minute values like '1','15','60'.
    start_unix: optional unix timestamp to start from
    """
    raw = _call_kline(symbol, interval, limit=limit, _from=start_unix)
    if not raw:
        return pd.DataFrame(columns=['timestamp','open','high','low','close','volume'])
    rows = []
    for r in raw:
        # fields vary; handle common formats
        ts = r.get('open_time') or r.get('start_at') or r.get('t') or r.get('timestamp')
        if ts is None:
            # sometimes the key is 'open_time' string
            ts = r.get('id') or r.get('period')
        # ensure integer unix
        try:
            ts = int(ts)
            ts_dt = datetime.utcfromtimestamp(ts)
        except Exception:
            try:
                ts_dt = pd.to_datetime(ts)
            except Exception:
                ts_dt = None
        open_p = float(r.get('open', r.get('o', 0)))
        high_p = float(r.get('high', r.get('h', 0)))
        low_p = float(r.get('low', r.get('l', 0)))
        close_p = float(r.get('close', r.get('c', 0)))
        vol = float(r.get('volume', r.get('v', 0)))
        rows.append({'timestamp': ts_dt, 'open': open_p, 'high': high_p, 'low': low_p, 'close': close_p, 'volume': vol})
    df = pd.DataFrame(rows).sort_values('timestamp').reset_index(drop=True)
    return df


if __name__ == '__main__':
    df = fetch_klines('BTCUSDT', interval='1', limit=200)
    print(df.tail())

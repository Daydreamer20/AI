"""Bybit client that tries to use ccxt if available, otherwise falls back to simple requests.

Usage:
  from src.bybit_client import BybitClient
  c = BybitClient()
  df = c.fetch_klines('BTC/USDT', timeframe='1m', limit=200)
"""
from pathlib import Path
import importlib
import importlib.util
import os
import pandas as pd
from .config import get_config
from .logging_setup import setup_logging

try:
    import ccxt
except Exception:
    ccxt = None

# Allow configuring an outbound HTTP proxy via env vars (HTTP_PROXY or HTTPS_PROXY)
_OUTBOUND_PROXY = os.environ.get('HTTP_PROXY') or os.environ.get('HTTPS_PROXY')
if _OUTBOUND_PROXY:
    # set in env so requests and third-party libraries pick it up
    os.environ['HTTP_PROXY'] = _OUTBOUND_PROXY
    os.environ['HTTPS_PROXY'] = _OUTBOUND_PROXY

_cfg = get_config()
_logger = setup_logging('bybit_client')


class BybitClient:
    def __init__(self, api_key=None, api_secret=None, testnet=False):
        # If api_key/secret omitted, try environment variables
        if api_key is None:
            api_key = os.environ.get('BYBIT_API_KEY')
        if api_secret is None:
            api_secret = os.environ.get('BYBIT_API_SECRET')

        # allow environment to control testnet mode
        env_test = os.environ.get('BYBIT_TESTNET')
        if env_test is not None:
            try:
                testnet = bool(int(env_test))
            except Exception:
                testnet = env_test.lower() in ('1', 'true', 'yes')

        self.api_key = api_key
        self.api_secret = api_secret
        self.testnet = testnet
        self._ccxt_ex = None
        if ccxt:
            try:
                # Initialize ccxt exchange with credentials if provided
                params = {}
                if api_key and api_secret:
                    params = {'apiKey': api_key, 'secret': api_secret}
                # pass explicit proxy settings to ccxt if outbound proxy configured
                if _OUTBOUND_PROXY:
                    params['proxies'] = {'http': _OUTBOUND_PROXY, 'https': _OUTBOUND_PROXY}
                # enable rate limit handling in ccxt by default
                params.setdefault('enableRateLimit', True)
                from typing import Any, cast
                self._ccxt_ex = ccxt.bybit(cast(Any, params))
                if testnet:
                    try:
                        self._ccxt_ex.set_sandbox_mode(True)
                    except Exception:
                        pass
            except Exception:
                self._ccxt_ex = None

    def fetch_klines(self, symbol='BTC/USDT', timeframe='1m', limit=200, since=None):
        """Return a pandas DataFrame of klines with columns timestamp, open, high, low, close, volume."""
        # Add a simple retry/backoff around the whole fetch process (ccxt + HTTP fallback)
        import time
        max_attempts = _cfg.get('backoff_max_attempts', 4)
        backoff_base = _cfg.get('backoff_base', 1.5)
        last_exc = None
        for attempt in range(1, max_attempts + 1):
            try:
                # try ccxt if available
                if self._ccxt_ex:
                    _logger.debug('Fetching via ccxt %s %s', symbol, timeframe)
                    ohlcv = self._ccxt_ex.fetch_ohlcv(symbol, timeframe=timeframe, since=since, limit=limit)
                    df = pd.DataFrame(ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
                    df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
                    return df

                # otherwise fall back to local HTTP fetcher
                repo_root = Path(__file__).resolve().parents[1]
                mod_path = repo_root / 'src' / 'bybit.py'
                if not mod_path.exists():
                    raise FileNotFoundError(f'Expected local bybit.py at {mod_path}')
                spec = importlib.util.spec_from_file_location('local_bybit', str(mod_path))
                if spec is None or spec.loader is None:
                    raise ImportError(f'Could not load local bybit module at {mod_path}')
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                fb = mod.fetch_klines

                s2 = symbol.replace('/', '')
                interval = timeframe.replace('m', '')
                try:
                    df = fb(symbol=s2, interval=interval, limit=limit, start_unix=since)
                except TypeError:
                    df = fb(s2, interval, limit, since)
                return df

            except Exception as e:
                last_exc = e
                # if not last attempt, back off and retry
                if attempt < max_attempts:
                    wait = backoff_base ** attempt
                    _logger.warning('Fetch attempt %s failed: %s; retrying in %.1fs', attempt, e, wait)
                    time.sleep(wait)
                    continue
                # else raise the last exception
                _logger.error('Fetch failed after %s attempts: %s', attempt, last_exc)
                raise last_exc
"""Test Bybit API authentication locally.

Usage (Windows cmd):
  set BYBIT_API_KEY=your_api_key_here
  set BYBIT_API_SECRET=your_api_secret_here
  python scripts/test_bybit_auth.py

This script will try ccxt first, then pybit as a fallback. It will not print your keys.
If authentication succeeds it prints a short success message; otherwise you'll see the error returned by the exchange.

Security note: Do NOT paste API keys into public chat. Revoke/rotate keys if you already shared them publicly.
"""
import os
import sys

try:
    import ccxt
except Exception:
    ccxt = None


def main():
    api_key = os.environ.get('BYBIT_API_KEY')
    api_secret = os.environ.get('BYBIT_API_SECRET')
    if not api_key or not api_secret:
        print('Missing environment variables BYBIT_API_KEY and BYBIT_API_SECRET')
        sys.exit(1)

    # Try ccxt first
    if ccxt:
        try:
            ex = ccxt.bybit({'apiKey': api_key, 'secret': api_secret})
            # fetch balance as a light authenticated call
            bal = ex.fetch_balance()
            # Print a minimal success message without exposing sensitive data
            print('Authenticated with ccxt.bybit — balance keys:', list(bal.keys())[:6])
            return
        except Exception as e:
            print('ccxt authentication failed:', str(e))

    # Fallback to pybit (import dynamically so static analyzer doesn't require pybit at analysis time)
    try:
        pybit_mod = __import__('pybit', fromlist=['HTTP'])
        HTTP = getattr(pybit_mod, 'HTTP')
        client = HTTP('https://api.bybit.com', api_key=api_key, api_secret=api_secret)
        res = client.get_wallet_balance(coin='USDT')
        print('Authenticated with pybit — wallet response keys:', list(res.keys())[:6])
        return
    except Exception as e:
        print('pybit authentication failed:', str(e))
        sys.exit(2)


if __name__ == '__main__':
    main()

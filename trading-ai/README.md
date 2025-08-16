Trading AI — small starter project

Overview

This project provides a minimal, open-ended starting point for building a neural-network-based trading agent and integrating it with TradingView for live signals/observation.

Main ideas
- A small LSTM-based PyTorch model lives in `src/model.py` for sequence prediction (price movement / direction).
- `src/data.py` contains data loading and sequence batching for OHLCV CSVs.
- `src/train.py` contains a training loop to train on historical data and save the model.
- `src/server.py` is a FastAPI webhook that accepts TradingView alert POSTs and logs them to disk for later training/labeling.
- `scripts/generate_dummy_data.py` creates synthetic OHLCV CSV for quick experiments.

Integration with TradingView
- Recommended: use TradingView Alerts to POST to the webhook in `src/server.py` (host with ngrok or a public endpoint). Alerts can include symbol, timeframe, and custom JSON payload.
- Alternative: use the TradingView Charting Library or browser automation to capture screenshots, but Alerts via webhook is simpler and safe.

Proxy usage and secure proxy configuration

If your network is blocked from Bybit endpoints, you can route outbound requests through an HTTP(S) proxy.

- Quick run with proxy (Windows cmd):

```
python scripts/fetch_and_train.py --proxy http://PROXY_HOST:PORT --symbol BTC/USDT --timeframe 1m
```

- Or set env vars (Windows cmd):

```
set HTTPS_PROXY=http://PROXY_HOST:PORT
set HTTP_PROXY=http://PROXY_HOST:PORT
python scripts/fetch_and_train.py
```

- Secure proxy guidance:
	- Use corporate or private proxy that you trust. Avoid pasting credentials into public chat.
	- For proxies requiring auth, include credentials in the URL (e.g. http://user:pass@host:port) but keep `.env` private and never commit it.
	- The code honors `HTTPS_PROXY`/`HTTP_PROXY` env vars and will also pass proxies explicitly to ccxt when available.

Quick start (local)
1. Create a Python venv and install packages from `requirements.txt`.
2. Generate a small CSV: `python scripts/generate_dummy_data.py`.
3. Train a tiny model: `python src/train.py --data data/dummy_ohlcv.csv --epochs 3`.
4. Run webhook server: `uvicorn src.server:app --reload --port 8000` and point TradingView alerts to `http://<host>:8000/alert`.

Notes and next steps
- This is intentionally minimal. Next steps: add richer feature engineering, a Transformer-based model, reinforcement-learning loop, proper backtesting, position sizing and risk controls.

---

Benchmarks and quick commands

Run training (example):

```cmd
python trading-ai\scripts\run_train.py --data data\bybit_latest.csv --model transformer --epochs 3 --batch 64 --seq 32 --out model.pt --scaler-out scaler.pt --device cuda
```

Verify model:

```cmd
python trading-ai\scripts\verify_model.py --device cuda
```

Run benchmark sweep (writes JSON/CSV to `trading-ai/benchmarks`):

```cmd
python trading-ai\scripts\benchmark_sweep.py --device cuda --batches 1,2,4,8,16,32,64 --iters 200 --warmup 20
```

Run tests:

```cmd
pytest trading-ai\tests\test_verify_model.py -q
```

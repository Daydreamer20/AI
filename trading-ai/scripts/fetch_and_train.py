import os
import sys
from pathlib import Path

# ensure local repo root is first on sys.path so `import src` resolves to local package
repo_root = Path(__file__).resolve().parents[1]
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

# optionally load .env
try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

import importlib.util
import datetime
import json
from src.config import get_config
from src.logging_setup import setup_logging


def load_local_bybit_client():
    repo_root = Path(__file__).resolve().parents[1]
    mod_path = repo_root / 'src' / 'bybit_client.py'
    if not mod_path.exists():
        raise FileNotFoundError(f'Local bybit_client not found at {mod_path}')
    spec = importlib.util.spec_from_file_location('local_bybit_client', str(mod_path))
    if spec is None or spec.loader is None:
        raise ImportError(f'Could not load local module spec for {mod_path}')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.BybitClient


def main(symbol='BTC/USDT', timeframe='1m', limit=500, out_csv='data/bybit_latest.csv', device='cpu'):
    cfg = get_config()
    logger = setup_logging('fetch_and_train')

    data_dir = Path('data')
    data_dir.mkdir(exist_ok=True)
    try:
        BybitClientClass = load_local_bybit_client()
    except Exception as e:
        logger.error('Failed to load local BybitClient: %s', e)
        return
    client = BybitClientClass()
    df = client.fetch_klines(symbol=symbol, timeframe=timeframe, limit=limit)
    if df is None or df.empty:
        logger.warning('No data fetched')
        return
    df.to_csv(out_csv, index=False)
    logger.info('Wrote %s', out_csv)

    # programmatic training invocation
    from src.train import train as train_func

    # rotate logs: keep N recent logs
    log_dir = Path(cfg.get('log_dir', 'logs'))
    log_dir.mkdir(exist_ok=True)
    retention = int(cfg.get('log_retention', 10))
    ts = datetime.datetime.utcnow().strftime('%Y%m%dT%H%M%SZ')
    log_file = log_dir / f'fetch_train_{ts}.log'

    # run training programmatically, stream output to log file and console
    with open(log_file, 'w', encoding='utf8') as lf:
        header = f'=== Fetch/Train run {ts} ===\nFetch symbol={symbol} timeframe={timeframe} limit={limit} out={out_csv}\n'
        logger.info(header.strip())
        lf.write(header)
        try:
            # call train (uses PyTorch) and use logging inside train
            train_func(data_path=out_csv, model_type='transformer', epochs=1, batch_size=64, lr=1e-3, seq_len=32, device=device, model_out='model.pt', scaler_out='scaler.pt')
            lf.write('\nTRAIN SUCCEEDED\n')
            logger.info('TRAIN SUCCEEDED')
            status = {'last_run': ts, 'status': 'success', 'log': str(log_file)}
        except Exception as e:
            lf.write('\nTRAIN FAILED: ' + str(e) + '\n')
            logger.exception('TRAIN FAILED')
            status = {'last_run': ts, 'status': 'failed', 'error': str(e), 'log': str(log_file)}

    # prune old logs
    logs = sorted(log_dir.glob('fetch_train_*.log'), key=lambda p: p.stat().st_mtime, reverse=True)
    for old in logs[retention:]:
        try:
            old.unlink()
        except Exception:
            logger.debug('Failed to remove old log %s', old)

    # write status file for the server health endpoint
    status_file = Path(cfg.get('log_dir', 'logs')) / 'last_status.json'
    with open(status_file, 'w', encoding='utf8') as sf:
        json.dump(status, sf)
    logger.info('Logged run to %s', log_file)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--symbol', default='BTC/USDT')
    parser.add_argument('--timeframe', default='1m')
    parser.add_argument('--limit', type=int, default=500)
    parser.add_argument('--out', default='data/bybit_latest.csv')
    parser.add_argument('--proxy', help='Optional HTTP proxy, e.g. http://host:port')
    parser.add_argument('--device', default='cpu', help='Device to use for training, e.g. cpu or cuda')
    args = parser.parse_args()
    if args.proxy:
        os.environ['HTTPS_PROXY'] = args.proxy
        os.environ['HTTP_PROXY'] = args.proxy
    main(symbol=args.symbol, timeframe=args.timeframe, limit=args.limit, out_csv=args.out, device=args.device)

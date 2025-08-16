"""Batch-size sweep benchmark

Measures per-iteration latency and throughput for a range of batch sizes and writes CSV/JSON reports.
"""
import argparse
import time
import sys
from pathlib import Path
import importlib.util
import types
import os
import json
import csv
import numpy as np
import torch

parser = argparse.ArgumentParser()
parser.add_argument('--batches', default='1,2,4,8,16,32,64', help='Comma-separated batch sizes')
parser.add_argument('--iters', type=int, default=200)
parser.add_argument('--warmup', type=int, default=20)
parser.add_argument('--device', choices=['cpu', 'cuda'], default=None)
parser.add_argument('--model', default='model_fresh.pt')
parser.add_argument('--outdir', default='trading-ai/benchmarks')
args = parser.parse_args()

repo_root = Path(os.getcwd())
local_src_parent = repo_root / 'trading-ai'
if not (local_src_parent / 'src').exists():
    local_src_parent = repo_root
if not (local_src_parent / 'src').exists():
    raise FileNotFoundError(f'Local src package not found at {local_src_parent / "src"}')

sys.path.insert(0, str(local_src_parent))

# load dataset and models (safe spec checks)
existing_src = sys.modules.get('src')
try:
    pkg = types.ModuleType('src')
    pkg.__path__ = [str(local_src_parent / 'src')]
    sys.modules['src'] = pkg

    dataset_spec = importlib.util.spec_from_file_location('src.dataset', str(local_src_parent / 'src' / 'dataset.py'))
    if dataset_spec is None or dataset_spec.loader is None:
        raise ImportError('Could not create spec for src.dataset')
    ds_mod = importlib.util.module_from_spec(dataset_spec)
    sys.modules['src.dataset'] = ds_mod
    dataset_spec.loader.exec_module(ds_mod)

    model_spec = importlib.util.spec_from_file_location('src.model', str(local_src_parent / 'src' / 'model.py'))
    if model_spec is None or model_spec.loader is None:
        raise ImportError('Could not create spec for src.model')
    model_mod = importlib.util.module_from_spec(model_spec)
    sys.modules['src.model'] = model_mod
    model_spec.loader.exec_module(model_mod)

    transformer_spec = importlib.util.spec_from_file_location('src.transformer_model', str(local_src_parent / 'src' / 'transformer_model.py'))
    if transformer_spec is None or transformer_spec.loader is None:
        raise ImportError('Could not create spec for src.transformer_model')
    transformer_mod = importlib.util.module_from_spec(transformer_spec)
    sys.modules['src.transformer_model'] = transformer_mod
    transformer_spec.loader.exec_module(transformer_mod)

finally:
    if existing_src is not None:
        sys.modules['src'] = existing_src

# resolve model path
model_path = Path(args.model)
if not model_path.exists():
    model_path = repo_root / args.model
if not model_path.exists():
    model_path = repo_root / 'trading-ai' / args.model
if not model_path.exists():
    raise FileNotFoundError(f'Model file not found: {args.model}')

checkpoint = torch.load(str(model_path), map_location='cpu')
model_type = checkpoint.get('model_type', 'transformer')
if model_type == 'lstm':
    ModelClass = model_mod.PricePredictor
else:
    ModelClass = transformer_mod.TransformerPredictor

# dataset to get seq_len and input_size
csv_path = repo_root / 'data' / 'bybit_latest.csv'
if not csv_path.exists():
    csv_path = repo_root / 'trading-ai' / 'data' / 'bybit_latest.csv'
if not csv_path.exists():
    raise FileNotFoundError('Data CSV not found for determining feature dims')

ds = ds_mod.TradingDataset(str(csv_path), seq_len=32)
input_size = len(ds.feature_cols)
seq_len = ds.seq_len

# instantiate model
model = ModelClass(input_size=input_size)
model.load_state_dict(checkpoint['model_state'])
model.eval()

# device selection
if args.device is None:
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
else:
    device = args.device

outdir = Path(args.outdir)
outdir.mkdir(parents=True, exist_ok=True)

batch_sizes = [int(x) for x in args.batches.split(',') if x.strip()]
results = []

for b in batch_sizes:
    # prepare model copy on device
    m = ModelClass(input_size=input_size)
    m.load_state_dict(checkpoint['model_state'])
    m.eval()
    if device == 'cuda' and torch.cuda.is_available():
        m.to('cuda')
        dev = torch.device('cuda')
    else:
        dev = torch.device('cpu')

    dummy = torch.zeros((b, seq_len, input_size), dtype=torch.float32).to(dev)

    # warmup
    with torch.no_grad():
        for _ in range(args.warmup):
            _ = m(dummy)

    # timed
    times = []
    with torch.no_grad():
        for _ in range(args.iters):
            t0 = time.perf_counter()
            _ = m(dummy)
            t1 = time.perf_counter()
            times.append(t1 - t0)
    arr = np.array(times)
    mean = float(arr.mean())
    std = float(arr.std())
    median = float(np.median(arr))
    throughput_mean = float(b / mean) if mean > 0 else float('inf')

    results.append({
        'batch_size': b,
        'device': str(dev),
        'iters': args.iters,
        'warmup': args.warmup,
        'mean_s': mean,
        'std_s': std,
        'median_s': median,
        'throughput_samples_per_s': throughput_mean
    })

# write JSON and CSV
import datetime
now = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
json_path = outdir / f'benchmark_sweep_{now}.json'
csv_path = outdir / f'benchmark_sweep_{now}.csv'
with open(json_path, 'w', encoding='utf-8') as f:
    json.dump({'meta': {'model': str(model_path), 'device': device, 'seq_len': seq_len, 'input_size': input_size}, 'results': results}, f, indent=2)

with open(csv_path, 'w', newline='', encoding='utf-8') as f:
    writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
    writer.writeheader()
    for r in results:
        writer.writerow(r)

print('Wrote:', json_path)
print('Wrote:', csv_path)
print('Results:')
for r in results:
    print(r)

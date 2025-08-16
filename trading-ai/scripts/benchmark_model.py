import argparse
import time
import sys
from pathlib import Path
import importlib.util
import importlib
import types
import os
import torch
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument('--model', default='model_fresh.pt')
parser.add_argument('--iters', type=int, default=100)
parser.add_argument('--warmup', type=int, default=10)
parser.add_argument('--device', choices=['cpu', 'cuda'], default=None)
args = parser.parse_args()

repo_root = Path(os.getcwd())
local_src_parent = repo_root / 'trading-ai'
if not (local_src_parent / 'src').exists():
    local_src_parent = repo_root
if not (local_src_parent / 'src').exists():
    raise FileNotFoundError(f'Local src package not found at {local_src_parent / "src"}')

sys.path.insert(0, str(local_src_parent))

# load dataset and model classes similarly to verify_model.py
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

model_path = Path(args.model)
if not model_path.exists():
    model_path = Path('trading-ai') / model_path
if not model_path.exists():
    raise FileNotFoundError(f'Model file not found: {model_path}')

checkpoint = torch.load(str(model_path), map_location='cpu')
model_type = checkpoint.get('model_type', 'transformer')
if model_type == 'lstm':
    ModelClass = model_mod.PricePredictor
else:
    ModelClass = transformer_mod.TransformerPredictor

# determine device
if args.device is None:
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
else:
    device = args.device

ds = ds_mod.TradingDataset(str(Path('data') / 'bybit_latest.csv'), seq_len=32)
input_size = len(ds.feature_cols)
model = ModelClass(input_size=input_size)
model.load_state_dict(checkpoint['model_state'])
model.eval()

if device == 'cuda' and torch.cuda.is_available():
    model.to('cuda')
    dev = torch.device('cuda')
else:
    dev = torch.device('cpu')

# create dummy batch
dummy = torch.zeros((1, ds.seq_len, input_size), dtype=torch.float32).to(dev)

# warmup
with torch.no_grad():
    for _ in range(args.warmup):
        _ = model(dummy)

# timed runs
times = []
with torch.no_grad():
    for _ in range(args.iters):
        t0 = time.perf_counter()
        _ = model(dummy)
        t1 = time.perf_counter()
        times.append(t1 - t0)

arr = np.array(times)
print(f"Device: {dev}")
print(f"Iters: {args.iters}, warmup: {args.warmup}")
print(f"Mean inference time (s): {arr.mean():.6f}")
print(f"Std inference time (s): {arr.std():.6f}")
print(f"Median (s): {np.median(arr):.6f}")

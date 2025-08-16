import sys
from pathlib import Path
import importlib.util
import importlib
import types
import os
import torch
import numpy as np
import argparse
import time

# simple verifier: loads local src package, loads scaler and model, and runs a single forward pass with dummy data
parser = argparse.ArgumentParser()
parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
args = parser.parse_args()

repo_root = Path(os.getcwd())
local_src_parent = repo_root / 'trading-ai'
if not (local_src_parent / 'src').exists():
    local_src_parent = repo_root
if not (local_src_parent / 'src').exists():
    raise FileNotFoundError(f'Local src package not found at {local_src_parent / "src"}')

sys.path.insert(0, str(local_src_parent))

# load dataset to know feature count and scaler loader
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

# locate model/scaler
model_path = Path('model_gpu_smoke.pt')
scaler_path = Path('scaler_gpu_smoke.pt')
if not model_path.exists() or not scaler_path.exists():
    # try trading-ai/ paths
    model_path = Path('trading-ai') / model_path
    scaler_path = Path('trading-ai') / scaler_path

if not model_path.exists():
    raise FileNotFoundError(f'Model file not found: {model_path}')
if not scaler_path.exists():
    raise FileNotFoundError(f'Scaler file not found: {scaler_path}')

# load model
checkpoint = torch.load(str(model_path), map_location='cpu')
model_type = checkpoint.get('model_type', 'transformer')
if model_type == 'lstm':
    ModelClass = model_mod.PricePredictor
else:
    ModelClass = transformer_mod.TransformerPredictor

# create model instance
# we need input_size - load dataset columns by instantiating TradingDataset on the CSV if available
csv_path = Path('data/bybit_latest.csv')
if not csv_path.exists():
    csv_path = Path('trading-ai') / csv_path
if not csv_path.exists():
    raise FileNotFoundError('Data CSV not found for determining feature dims')

ds = ds_mod.TradingDataset(str(csv_path), seq_len=32)
input_size = len(ds.feature_cols)
model = ModelClass(input_size=input_size)
model.load_state_dict(checkpoint['model_state'])
model.eval()

# move model to device if requested
device = args.device
if device == 'cuda' and torch.cuda.is_available():
    model.to('cuda')
    dev = torch.device('cuda')
else:
    dev = torch.device('cpu')


# create dummy batch: seq_len x feature_size -> batch_size=1
dummy = torch.tensor(np.zeros((1, ds.seq_len, input_size)), dtype=torch.float32).to(dev)
with torch.no_grad():
    start = time.time()
    out = model(dummy)
    end = time.time()
print('Device used:', dev)
print('Inference time (s):', end - start)
print('Inference output shape:', out.shape)
print('Output (first 5):', out.flatten()[:5].cpu().numpy())

import sys
from pathlib import Path
import os
import importlib
import importlib.util
import types

repo_root = Path(os.getcwd())
# Ensure local 'src' package (trading-ai/src) is preferred over any installed package named 'src'
local_src_parent = repo_root / 'trading-ai'
if not (local_src_parent / 'src').exists():
    # fallback when cwd is already trading-ai
    local_src_parent = repo_root
if not (local_src_parent / 'src').exists():
    raise FileNotFoundError(f'Local src package not found at {local_src_parent / "src"}')

sys.path.insert(0, str(local_src_parent))

# To avoid importing the installed 'src' package from site-packages, create a temporary
# package module named 'src' that points to the local src directory and load train.py as
# 'src.train' from file. This preserves relative imports inside train.py (e.g. from .dataset import ...).
local_src_dir = str(local_src_parent / 'src')
# Save any existing 'src' entry
existing_src = sys.modules.get('src')
try:
    pkg = types.ModuleType('src')
    pkg.__path__ = [local_src_dir]
    sys.modules['src'] = pkg

    train_path = Path(local_src_dir) / 'train.py'
    if not train_path.exists():
        raise FileNotFoundError(f'Local train.py not found at {train_path}')

    spec = importlib.util.spec_from_file_location('src.train', str(train_path))
    if spec is None or spec.loader is None:
        raise ImportError('Could not create spec for src.train')
    train_mod = importlib.util.module_from_spec(spec)
    # ensure it's registered under the package name so relative imports work
    sys.modules['src.train'] = train_mod
    spec.loader.exec_module(train_mod)
finally:
    # If there was an existing 'src' package, restore it; otherwise keep the one we injected
    if existing_src is not None:
        sys.modules['src'] = existing_src

train = getattr(train_mod, 'train')

print('Starting GPU smoke train...')
train('data/bybit_latest.csv', model_type='transformer', epochs=1, batch_size=64, lr=1e-3, seq_len=32, device='cuda', model_out='model_gpu_smoke.pt', scaler_out='scaler_gpu_smoke.pt')
print('GPU smoke run finished')

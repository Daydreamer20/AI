import argparse
import sys
from pathlib import Path
import importlib.util
import importlib
import types
import os

parser = argparse.ArgumentParser()
parser.add_argument('--data', required=True)
parser.add_argument('--model', choices=['lstm', 'transformer'], default='transformer')
parser.add_argument('--epochs', type=int, default=3)
parser.add_argument('--batch', type=int, default=64)
parser.add_argument('--seq', type=int, default=32)
parser.add_argument('--out', default='model.pt')
parser.add_argument('--scaler-out', default='scaler.pt')
parser.add_argument('--device', default=None, help="cuda or cpu; if omitted, will use cuda if available")
args = parser.parse_args()

repo_root = Path(os.getcwd())
local_src_parent = repo_root / 'trading-ai'
if not (local_src_parent / 'src').exists():
    local_src_parent = repo_root
if not (local_src_parent / 'src').exists():
    raise FileNotFoundError(f'Local src package not found at {local_src_parent / "src"}')

sys.path.insert(0, str(local_src_parent))

# inject temporary src package and load train module from file so relative imports work and we avoid installed 'src'
local_src_dir = str(local_src_parent / 'src')
existing_src = sys.modules.get('src')
try:
    pkg = types.ModuleType('src')
    pkg.__path__ = [local_src_dir]
    sys.modules['src'] = pkg

    train_path = Path(local_src_dir) / 'train.py'
    spec = importlib.util.spec_from_file_location('src.train', str(train_path))
    if spec is None or spec.loader is None:
        raise ImportError('Could not create spec for src.train')
    train_mod = importlib.util.module_from_spec(spec)
    sys.modules['src.train'] = train_mod
    spec.loader.exec_module(train_mod)
finally:
    if existing_src is not None:
        sys.modules['src'] = existing_src

train = getattr(train_mod, 'train')

# determine device
device = args.device
if device is None:
    try:
        import torch
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    except Exception:
        device = 'cpu'

print(f"Running training: data={args.data}, model={args.model}, epochs={args.epochs}, batch={args.batch}, seq={args.seq}, device={device}")
train(args.data, model_type=args.model, epochs=args.epochs, batch_size=args.batch, lr=1e-3, seq_len=args.seq, device=device, model_out=args.out, scaler_out=args.scaler_out)
print('Training finished')

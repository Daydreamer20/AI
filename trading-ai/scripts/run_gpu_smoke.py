import importlib.util
from pathlib import Path
repo_root = Path(__file__).resolve().parents[1]
train_path = repo_root / 'src' / 'train.py'
if not train_path.exists():
	raise FileNotFoundError(f'Local train.py not found at {train_path}')
spec = importlib.util.spec_from_file_location('local_train', str(train_path))
if spec is None or spec.loader is None:
	raise ImportError('Could not load local train spec')
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
train = mod.train

# small smoke run on GPU
train('data/bybit_latest.csv', model_type='transformer', epochs=1, batch_size=64, lr=1e-3, seq_len=32, device='cuda', model_out='model_gpu_smoke.pt', scaler_out='scaler_gpu_smoke.pt')
print('GPU smoke run finished')

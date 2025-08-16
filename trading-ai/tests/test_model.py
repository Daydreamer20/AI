import sys
import importlib.util
from pathlib import Path
import torch

# Load the local src/model.py by file path to avoid name collisions with an installed
# package called `src` in site-packages.
model_path = Path(__file__).resolve().parents[1] / 'src' / 'model.py'
spec = importlib.util.spec_from_file_location('local_model', str(model_path))
if spec is None or spec.loader is None:
    raise ImportError('Could not load local model spec for tests')
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
PricePredictor = mod.PricePredictor


def test_forward():
    model = PricePredictor()
    x = torch.randn(4, 32, 5)
    y = model(x)
    assert y.shape == (4,)

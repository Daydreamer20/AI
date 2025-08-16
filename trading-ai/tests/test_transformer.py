import importlib.util
from pathlib import Path
import torch

# import local transformer by path
model_path = Path(__file__).resolve().parents[1] / 'src' / 'transformer_model.py'
spec = importlib.util.spec_from_file_location('local_transformer', str(model_path))
if spec is None or spec.loader is None:
    raise ImportError('Could not load local transformer spec for tests')
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
TransformerPredictor = mod.TransformerPredictor


def test_transformer_forward():
    m = TransformerPredictor(input_size=7)
    x = torch.randn(2, 32, 7)
    y = m(x)
    assert y.shape == (2,)

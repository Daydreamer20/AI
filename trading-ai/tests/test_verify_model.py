import os
import pytest
import torch
from pathlib import Path

ROOT = Path(os.getcwd())
MODEL = ROOT / 'model_fresh.pt'
SCALER = ROOT / 'scaler_fresh.pt'
CSV = ROOT / 'data' / 'bybit_latest.csv'

@pytest.fixture(scope='module')
def checkpoint():
    if not MODEL.exists():
        pytest.skip('model_fresh.pt not found')
    return torch.load(str(MODEL), map_location='cpu')

def test_model_shape_and_dtype_cpu(checkpoint):
    model_type = checkpoint.get('model_type', 'transformer')
    # import model classes from local src
    import importlib.util, importlib, types
    pkg = types.ModuleType('src')
    pkg.__path__ = [str(ROOT / 'trading-ai' / 'src')]
    import sys
    sys.modules['src'] = pkg
    try:
        dataset_spec = importlib.util.spec_from_file_location('src.dataset', str(ROOT / 'trading-ai' / 'src' / 'dataset.py'))
        assert dataset_spec is not None and dataset_spec.loader is not None
        ds_mod = importlib.util.module_from_spec(dataset_spec)
        dataset_spec.loader.exec_module(ds_mod)

        model_spec = importlib.util.spec_from_file_location('src.model', str(ROOT / 'trading-ai' / 'src' / 'model.py'))
        assert model_spec is not None and model_spec.loader is not None
        model_mod = importlib.util.module_from_spec(model_spec)
        model_spec.loader.exec_module(model_mod)

        transformer_spec = importlib.util.spec_from_file_location('src.transformer_model', str(ROOT / 'trading-ai' / 'src' / 'transformer_model.py'))
        assert transformer_spec is not None and transformer_spec.loader is not None
        transformer_mod = importlib.util.module_from_spec(transformer_spec)
        transformer_spec.loader.exec_module(transformer_mod)
    finally:
        sys.modules.pop('src', None)

    ds = ds_mod.TradingDataset(str(CSV), seq_len=32)
    input_size = len(ds.feature_cols)
    if model_type == 'lstm':
        ModelClass = model_mod.PricePredictor
    else:
        ModelClass = transformer_mod.TransformerPredictor
    model = ModelClass(input_size=input_size)
    model.load_state_dict(checkpoint['model_state'])
    model.eval()

    dummy = torch.zeros((1, ds.seq_len, input_size), dtype=torch.float32)
    with torch.no_grad():
        out = model(dummy)
    assert out.shape[0] == 1
    assert out.dtype == torch.float32

@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA not available')
def test_model_shape_and_dtype_gpu(checkpoint):
    model_type = checkpoint.get('model_type', 'transformer')
    import importlib.util, importlib, types
    pkg = types.ModuleType('src')
    pkg.__path__ = [str(ROOT / 'trading-ai' / 'src')]
    import sys
    sys.modules['src'] = pkg
    try:
        dataset_spec = importlib.util.spec_from_file_location('src.dataset', str(ROOT / 'trading-ai' / 'src' / 'dataset.py'))
        assert dataset_spec is not None and dataset_spec.loader is not None
        ds_mod = importlib.util.module_from_spec(dataset_spec)
        dataset_spec.loader.exec_module(ds_mod)

        model_spec = importlib.util.spec_from_file_location('src.model', str(ROOT / 'trading-ai' / 'src' / 'model.py'))
        assert model_spec is not None and model_spec.loader is not None
        model_mod = importlib.util.module_from_spec(model_spec)
        model_spec.loader.exec_module(model_mod)

        transformer_spec = importlib.util.spec_from_file_location('src.transformer_model', str(ROOT / 'trading-ai' / 'src' / 'transformer_model.py'))
        assert transformer_spec is not None and transformer_spec.loader is not None
        transformer_mod = importlib.util.module_from_spec(transformer_spec)
        transformer_spec.loader.exec_module(transformer_mod)
    finally:
        sys.modules.pop('src', None)

    ds = ds_mod.TradingDataset(str(CSV), seq_len=32)
    input_size = len(ds.feature_cols)
    if model_type == 'lstm':
        ModelClass = model_mod.PricePredictor
    else:
        ModelClass = transformer_mod.TransformerPredictor
    model = ModelClass(input_size=input_size)
    model.load_state_dict(checkpoint['model_state'])
    model.to('cuda')
    model.eval()

    dummy = torch.zeros((1, ds.seq_len, input_size), dtype=torch.float32).to('cuda')
    with torch.no_grad():
        out = model(dummy)
    assert out.shape[0] == 1
    assert out.dtype == torch.float32

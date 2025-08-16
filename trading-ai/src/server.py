from fastapi import FastAPI, Request, HTTPException, Header
from pydantic import BaseModel
from typing import Optional
from pathlib import Path
import json
import datetime
import torch
import importlib.util
from typing import Optional

app = FastAPI()

from .config import get_config
from .logging_setup import setup_logging

_cfg = get_config()
logger = setup_logging('server')

storage = Path('data')
storage.mkdir(exist_ok=True)
alerts_file = storage / 'alerts.jsonl'

# simple token-based auth for webhook (config or env)
WEBHOOK_TOKEN = _cfg.get('webhook_token', 'changeme-token')
HEALTH_TOKEN = _cfg.get('health_token')


class TVAlert(BaseModel):
    symbol: Optional[str] = None
    timeframe: Optional[str] = None
    price: Optional[float] = None
    message: Optional[str] = None
    when: Optional[str] = None
    extra: Optional[dict] = None


def load_model(model_path='model.pt', scaler_path='scaler.pt'):
    if not Path(model_path).exists():
        return None, None
    payload = torch.load(model_path, map_location='cpu')
    model_type = payload.get('model_type', 'transformer')
    if model_type == 'lstm':
        spec = importlib.util.spec_from_file_location('local_model', str(Path(__file__).resolve().parents[0] / 'model.py'))
        if spec is None or spec.loader is None:
            raise ImportError('Could not load local model spec')
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        ModelClass = mod.PricePredictor
    else:
        spec = importlib.util.spec_from_file_location('local_transformer', str(Path(__file__).resolve().parents[0] / 'transformer_model.py'))
        if spec is None or spec.loader is None:
            raise ImportError('Could not load local transformer spec')
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        ModelClass = mod.TransformerPredictor

    model = ModelClass(input_size=7)
    model.load_state_dict(payload['model_state'])
    model.eval()
    scaler = None
    if Path(scaler_path).exists():
        scaler = torch.load(scaler_path)
    return model, scaler


@app.post('/alert')
async def receive_alert(req: Request, x_token: Optional[str] = Header(None)):
    # simple header token auth
    if x_token != WEBHOOK_TOKEN:
        logger.warning('Invalid webhook token attempt')
        raise HTTPException(status_code=401, detail='Invalid token')
    body = await req.json()
    now = datetime.datetime.utcnow().isoformat() + 'Z'
    entry = {'received_at': now, 'payload': body}
    with open(alerts_file, 'a', encoding='utf8') as f:
        f.write(json.dumps(entry) + '\n')
    logger.info('Received alert for %s', body.get('symbol'))
    return {'status': 'ok'}


@app.get('/alerts')
def list_alerts(limit: int = 100):
    if not alerts_file.exists():
        return {'count': 0, 'alerts': []}
    lines = alerts_file.read_text(encoding='utf8').strip().splitlines()[-limit:]
    entries = [json.loads(l) for l in lines if l.strip()]
    return {'count': len(entries), 'alerts': entries}


@app.get('/health')
def health(log_lines: int = 80, x_token: Optional[str] = Header(None)):
    # optional token protection for health endpoint
    if HEALTH_TOKEN is not None:
        if x_token != HEALTH_TOKEN:
            logger.warning('Invalid health token attempt')
            raise HTTPException(status_code=401, detail='Invalid token')
    import json
    status_file = storage.parent.joinpath(_cfg.get('log_dir', 'logs')) / 'last_status.json'
    result: dict = {'ok': True}
    if status_file.exists():
        try:
            result['status'] = json.loads(status_file.read_text(encoding='utf8'))
        except Exception as e:
            result['status_error'] = str(e)
    # attach tail of latest log if present
    log_dir = Path(_cfg.get('log_dir', 'logs'))
    if log_dir.exists():
        logs = sorted(log_dir.glob('fetch_train_*.log'), key=lambda p: p.stat().st_mtime, reverse=True)
        if logs:
            latest = logs[0]
            try:
                with open(latest, 'r', encoding='utf8') as f:
                    lines = f.read().splitlines()[-log_lines:]
                result['latest_log'] = '\n'.join(lines)
                result['latest_log_path'] = str(latest)
            except Exception as e:
                result['latest_log_error'] = str(e)
    return result


class PredictRequest(BaseModel):
    sequence: list


@app.post('/predict')
def predict(req: PredictRequest):
    # expects sequence: list of rows each matching features [close, ret, logret, sma10, rsi14, atr14, volume]
    model, scaler = load_model()
    if model is None:
        raise HTTPException(status_code=500, detail='Model not available')
    import numpy as np
    seq = np.array(req.sequence, dtype=float)
    if scaler is not None:
        # scaler is sklearn object saved via torch.save; need to call .transform
        try:
            seq = scaler.transform(seq)
        except Exception:
            pass
    import torch
    xb = torch.tensor(seq, dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        logits = model(xb)
        prob = torch.sigmoid(logits).item()
    return {'probability': prob}

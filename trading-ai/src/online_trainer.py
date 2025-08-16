import time
import json
from pathlib import Path
from threading import Thread
from .dataset import TradingDataset, save_scaler
from .transformer_model import TransformerPredictor
import torch


class OnlineTrainer:
    """Monitors `data/alerts.jsonl` and when new alerts appear, pairs them with subsequent
    price moves to create training examples and performs incremental training steps.

    This is a minimal prototype and assumes the environment updating data files externally.
    """

    def __init__(self, alerts_path='data/alerts.jsonl', price_csv='data/dummy_ohlcv.csv', seq_len=32, device='cpu'):
        self.alerts_path = Path(alerts_path)
        self.price_csv = price_csv
        self.seq_len = seq_len
        self.device = device
        self._stop = False

    def start(self, interval=5.0):
        self._stop = False
        t = Thread(target=self._run, args=(interval,), daemon=True)
        t.start()
        return t

    def stop(self):
        self._stop = True

    def _run(self, interval):
        last_size = 0
        while not self._stop:
            if self.alerts_path.exists():
                size = self.alerts_path.stat().st_size
                if size > last_size:
                    # new alerts appended
                    with open(self.alerts_path, 'r', encoding='utf8') as f:
                        lines = f.read().strip().splitlines()
                    # simple strategy: retrain on full data each time; in prod, append incremental
                    ds = TradingDataset(self.price_csv, seq_len=self.seq_len)
                    dl = ds.get_dataloader(batch_size=64)
                    model = TransformerPredictor(input_size=len(ds.feature_cols)).to(self.device)
                    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
                    loss_fn = torch.nn.BCEWithLogitsLoss()
                    # one epoch quick pass
                    model.train()
                    for xb, yb in dl:
                        xb = xb.to(self.device)
                        yb = yb.to(self.device)
                        logits = model(xb)
                        loss = loss_fn(logits, yb)
                        opt.zero_grad()
                        loss.backward()
                        opt.step()
                    # save model and scaler
                    torch.save({'model_state': model.state_dict()}, 'model_transformer.pt')
                    save_scaler('scaler.pt', ds.scaler)
                    last_size = size
            time.sleep(interval)

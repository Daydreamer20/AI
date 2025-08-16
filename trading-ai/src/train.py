import argparse
import torch
from pathlib import Path
from .dataset import TradingDataset, save_scaler
from .model import PricePredictor
from .transformer_model import TransformerPredictor
from .logging_setup import setup_logging
from .config import get_config

_cfg = get_config()
logger = setup_logging('train')


def train(data_path, model_type='transformer', epochs=5, batch_size=64, lr=1e-3, seq_len=32, device='cpu', model_out='model.pt', scaler_out='scaler.pt'):
    ds = TradingDataset(data_path, seq_len=seq_len)
    dl = ds.get_dataloader(batch_size=batch_size)

    if model_type == 'lstm':
        model = PricePredictor(input_size=len(ds.feature_cols)).to(device)
    else:
        model = TransformerPredictor(input_size=len(ds.feature_cols)).to(device)

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = torch.nn.BCEWithLogitsLoss()

    for ep in range(epochs):
        model.train()
        total_loss = 0.0
        for xb, yb in dl:
            xb = xb.to(device)
            yb = yb.to(device)
            logits = model(xb)
            loss = loss_fn(logits, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += loss.item() * xb.size(0)
        avg = total_loss / len(ds)
        logger.info('Epoch %s/%s loss=%.6f', ep+1, epochs, avg)

    # save model and scaler
    Path(model_out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({'model_state': model.state_dict(), 'model_type': model_type}, model_out)
    save_scaler(scaler_out, ds.scaler)
    logger.info('Saved %s and %s', model_out, scaler_out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', required=True)
    parser.add_argument('--model', choices=['lstm', 'transformer'], default='transformer')
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--batch', type=int, default=64)
    parser.add_argument('--seq', type=int, default=32)
    parser.add_argument('--out', default='model.pt')
    parser.add_argument('--scaler-out', default='scaler.pt')
    args = parser.parse_args()
    train(args.data, model_type=args.model, epochs=args.epochs, batch_size=args.batch, seq_len=args.seq, model_out=args.out, scaler_out=args.scaler_out)

import torch
import torch.nn as nn

class PricePredictor(nn.Module):
    """Simple LSTM-based sequence model predicting next-step price movement (up/down).

    Input: batch x seq_len x features (features like open, high, low, close, volume)
    Output: batch x 1 (logit for probability of price up next step)
    """
    def __init__(self, input_size=5, hidden_size=64, num_layers=2, dropout=0.1):
        super().__init__()
        self.lstm = nn.LSTM(input_size=input_size, hidden_size=hidden_size,
                            num_layers=num_layers, batch_first=True, dropout=dropout)
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        # x: (batch, seq_len, input_size)
        out, (hn, cn) = self.lstm(x)
        # take last hidden state
        last = out[:, -1, :]
        return self.fc(last).squeeze(-1)


if __name__ == "__main__":
    # quick smoke test
    model = PricePredictor()
    x = torch.randn(8, 32, 5)
    y = model(x)
    print('output shape', y.shape)

import pandas as pd
import numpy as np


class Backtester:
    def __init__(self, df, transaction_cost=0.0005):
        # df must contain timestamp and close, and optionally returns
        self.df = df.copy().reset_index(drop=True)
        if 'ret' not in self.df.columns:
            self.df['ret'] = self.df['close'].pct_change().fillna(0.0)
        self.tc = transaction_cost

    def run(self, signals, threshold=0.5, long_only=True):
        # signals: array-like of probabilities aligned to df rows (one per timestamp)
        # ensure signals are a numeric numpy array (avoids pandas ExtensionArray operator issues)
        s = np.asarray(pd.Series(signals).fillna(0.0), dtype=float)
        positions = (s > threshold).astype(float)
        if not long_only:
            # map prob to [-1,1]
            positions = (s - 0.5) * 2
        # shift position to avoid lookahead (enter at next bar)
        pos_shifted = np.concatenate([[0.0], positions[:-1]])
        trade_costs = np.abs(np.diff(np.concatenate([[0.0], pos_shifted]))) * self.tc
        # pnl per bar = position * return - trade_cost
        # ensure returns are a numpy float array
        returns = self.df['ret'].to_numpy(dtype=float)
        pnl = pos_shifted * returns - np.concatenate([trade_costs, [0.0]])
        cum_pnl = np.cumsum(pnl)
        # running max and drawdown (numpy-friendly)
        running_max = np.maximum.accumulate(cum_pnl)
        max_drawdown = np.max(running_max - cum_pnl) if len(cum_pnl) else 0.0
        stats = {
            'total_return': float(cum_pnl[-1]) if len(cum_pnl) else 0.0,
            'sharpe': float(np.mean(pnl) / (np.std(pnl) + 1e-9) * np.sqrt(252 * 24 * 60)),
            'max_drawdown': float(max_drawdown),
        }
        return cum_pnl, stats

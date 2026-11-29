"""LogKeyGRU - next-log-event language model for unsupervised anomaly detection.

Given the last ``w`` log keys of a session, the GRU predicts a probability
distribution over the next key. A session is flagged as anomalous as soon as
one observed key is not among the model's top-``g`` candidates (DeepLog
criterion, Du et al. 2017), with the original LSTM replaced by a GRU.
"""
from __future__ import annotations

import torch
from torch import nn


class LogKeyGRU(nn.Module):
    def __init__(self, num_keys: int, emb_dim: int = 32, hidden: int = 64,
                 num_layers: int = 2, cell: str = "gru", dropout: float = 0.1):
        super().__init__()
        self.config = {"num_keys": num_keys, "emb_dim": emb_dim, "hidden": hidden,
                       "num_layers": num_layers, "cell": cell, "dropout": dropout}
        rnn = nn.GRU if cell == "gru" else nn.LSTM
        self.emb = nn.Embedding(num_keys, emb_dim, padding_idx=0)
        self.rnn = rnn(emb_dim, hidden, num_layers=num_layers, batch_first=True,
                       dropout=dropout if num_layers > 1 else 0.0)
        self.fc = nn.Linear(hidden, num_keys)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.rnn(self.emb(x))
        return self.fc(out[:, -1])                          # [B, num_keys]


"""HDFS log-key sessions for GRU-based delivery/log anomaly detection.

The data are sequences of log *event keys* (templates parsed from raw HDFS
logs), one sequence per block session, as released with the DeepLog
replication (Du et al., CCS 2017). The model is trained on normal sessions
only (self-supervised next-event prediction), so it needs no anomaly labels
for training - exactly the setting of a CI/CD pipeline where failures are rare
and unlabeled.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import torch
from torch.utils.data import Dataset

NUM_KEYS = 30   # 0 = padding, 1..28 = HDFS log templates, 29 = end-of-session
EOS = 29        # lets the model learn how sessions normally END, so truncated/aborted
                # sessions (a frequent failure mode) become detectable


def with_eos(session: list[int] | tuple[int, ...]) -> list[int]:
    return [*session, EOS]


def read_sessions(path: str | Path) -> list[list[int]]:
    sessions = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            ids = [int(t) for t in line.split()]
            if ids:
                sessions.append(ids)
    return sessions


def unique_with_counts(sessions: list[list[int]]) -> list[tuple[tuple[int, ...], int]]:
    """Many HDFS sessions are identical; scoring unique ones is ~10x faster."""
    return list(Counter(tuple(s) for s in sessions).items())


class NextKeyDataset(Dataset):
    """Sliding windows (history of `window` keys -> next key) over normal sessions."""

    def __init__(self, sessions: list[list[int]], window: int = 10):
        xs, ys = [], []
        for s in sessions:
            s = with_eos(s)
            padded = [0] * window + s          # allow predicting the first events too
            for i in range(len(s)):
                xs.append(padded[i:i + window])
                ys.append(padded[i + window])
        self.x = torch.tensor(xs, dtype=torch.long)
        self.y = torch.tensor(ys, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, i: int):
        return self.x[i], self.y[i]

"""ApacheJIT data pipeline for just-in-time (JIT) change risk prediction.

Each sample combines three views of a code change:

* ``msg``      - token ids of the commit message (sequence for the BiGRU)
* ``metrics``  - 14 standard change metrics (Kamei et al.) of the commit
* ``history``  - the K previous changes of the same project, each described by
                 its metrics + time gap (sequence for the history GRU).
                 Only *features* of past commits are used, never their labels,
                 so there is no label leakage.

Splits follow the official ApacheJIT protocol: train on 2003-2016 (balanced),
test on the unbalanced 2017-2019 commits ("train on the past, predict the
future"). The validation split is the most recent 10 % of the training period.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from changeguard.text import Vocab

METRICS = ["la", "ld", "nf", "nd", "ns", "ent", "ndev", "age",
           "nuc", "aexp", "arexp", "asexp", "fix"]
LOG_METRICS = ["la", "ld", "nf", "nd", "ns", "ndev", "age", "nuc", "aexp", "arexp", "asexp"]
HIST_FEATURES = METRICS + ["dt"]


@dataclass
class Scaler:
    mean: np.ndarray
    std: np.ndarray

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / self.std

    def to_dict(self) -> dict:
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}

    @classmethod
    def from_dict(cls, d: dict) -> Scaler:
        return cls(np.asarray(d["mean"], dtype=np.float32), np.asarray(d["std"], dtype=np.float32))


def transform_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """Log-transform heavy-tailed count metrics (standard practice in JIT-DP)."""
    out = df[METRICS].astype(np.float32).copy()
    out[LOG_METRICS] = np.log1p(out[LOG_METRICS].clip(lower=0))
    return out


def load_apachejit(root: str | Path, messages_path: str | Path) -> dict[str, pd.DataFrame]:
    root = Path(root) / "dataset"
    total = pd.read_csv(root / "apachejit_total.csv")
    msgs = pd.read_parquet(messages_path)
    total = total.merge(msgs, on="commit_id", how="left")
    total["message"] = total["message"].fillna("")
    total["fix"] = total["fix"].astype(np.float32)
    total["buggy"] = total["buggy"].astype(np.int64)
    total = total.sort_values(["project", "author_date"]).reset_index(drop=True)

    train_ids = set(pd.read_csv(root / "apachejit_train.csv").commit_id)
    test_ids = set(pd.read_csv(root / "apachejit_test_large.csv").commit_id)
    train = total[total.commit_id.isin(train_ids)].sort_values("author_date")
    cut = int(len(train) * 0.9)
    return {
        "total": total,
        "train": train.iloc[:cut].reset_index(drop=True),
        "val": train.iloc[cut:].reset_index(drop=True),
        "test": total[total.commit_id.isin(test_ids)].reset_index(drop=True),
    }


def build_history_index(total: pd.DataFrame, k: int) -> dict[str, np.ndarray]:
    """For every commit, indices (into ``total``) of the k previous commits of its project."""
    index: dict[str, np.ndarray] = {}
    for _, grp in total.groupby("project", sort=False):
        rows = grp.index.to_numpy()
        for pos, ridx in enumerate(rows):
            index[total.at[ridx, "commit_id"]] = rows[max(0, pos - k):pos]
    return index


def history_matrix(total: pd.DataFrame) -> np.ndarray:
    """Per-commit history features: metrics + log time gap (hours) to previous commit."""
    m = transform_metrics(total)
    dt = total.groupby("project")["author_date"].diff().fillna(0).clip(lower=0) / 3600.0
    m["dt"] = np.log1p(dt.to_numpy(np.float32))
    return m[HIST_FEATURES].to_numpy(np.float32)


class JITDataset(Dataset):
    def __init__(self, df: pd.DataFrame, total: pd.DataFrame, hist_feats: np.ndarray,
                 hist_index: dict[str, np.ndarray], vocab: Vocab, metric_scaler: Scaler,
                 hist_scaler: Scaler, max_len: int = 48, k: int = 8):
        self.labels = df.buggy.to_numpy(np.int64)
        self.effort = (df.la + df.ld).to_numpy(np.float32)
        self.metrics = metric_scaler(transform_metrics(df).to_numpy(np.float32)).astype(np.float32)
        self.msg = np.array([vocab.encode(m, max_len) for m in df.message], dtype=np.int64)
        scaled_hist = hist_scaler(hist_feats).astype(np.float32)
        self.hist = np.zeros((len(df), k, scaled_hist.shape[1]), dtype=np.float32)
        self.hist_mask = np.zeros((len(df), k), dtype=bool)
        for i, cid in enumerate(df.commit_id):
            idx = hist_index.get(cid, np.empty(0, dtype=int))
            if len(idx):
                self.hist[i, -len(idx):] = scaled_hist[idx]      # right-aligned (most recent last)
                self.hist_mask[i, -len(idx):] = True

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        return {
            "msg": torch.from_numpy(self.msg[i]),
            "metrics": torch.from_numpy(self.metrics[i]),
            "history": torch.from_numpy(self.hist[i]),
            "history_mask": torch.from_numpy(self.hist_mask[i]),
            "label": torch.tensor(self.labels[i], dtype=torch.float32),
        }


def fit_scaler(x: np.ndarray) -> Scaler:
    return Scaler(x.mean(0).astype(np.float32), (x.std(0) + 1e-6).astype(np.float32))

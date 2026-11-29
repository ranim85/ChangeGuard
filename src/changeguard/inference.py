"""High-level inference API used by the CLI, the REST service and the demo UI."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from changeguard.data.jit import HIST_FEATURES, METRICS, Scaler, transform_metrics
from changeguard.data.logs import EOS
from changeguard.models.jit_model import ChangeRiskNet
from changeguard.models.log_model import LogKeyGRU
from changeguard.text import Vocab, tokenize


def risk_level(p: float, threshold: float) -> str:
    if p >= max(threshold, 0.75):
        return "HIGH"
    if p >= threshold:
        return "MEDIUM"
    return "LOW"


@dataclass
class RiskReport:
    probability: float
    level: str
    threshold: float
    top_tokens: list[tuple[str, float]] = field(default_factory=list)
    metrics: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"probability": round(self.probability, 4), "level": self.level,
                "threshold": round(self.threshold, 4),
                "top_tokens": [{"token": t, "weight": round(w, 4)} for t, w in self.top_tokens],
                "metrics": self.metrics}


class ChangeRiskPredictor:
    def __init__(self, artifact_dir: str | Path = "artifacts/jit",
                 experiment: str = "changeguard_bigru_attn", device: str = "cpu"):
        d = Path(artifact_dir)
        ckpt = torch.load(d / "checkpoints" / f"{experiment}.pt", map_location=device)
        self.model = ChangeRiskNet(**ckpt["config"]).to(device).eval()
        self.model.load_state_dict(ckpt["state_dict"])
        self.threshold = float(ckpt["threshold"])
        self.vocab = Vocab.load(d / "vocab.json")
        prep = json.loads((d / "preprocessing.json").read_text())
        self.metric_scaler = Scaler.from_dict(prep["metrics"])
        self.hist_scaler = Scaler.from_dict(prep["history"])
        self.max_len, self.k = prep["max_len"], prep["history_k"]
        self.device = device

    def _metrics_row(self, metrics: dict[str, float]) -> np.ndarray:
        row = pd.DataFrame([{m: float(metrics.get(m, 0.0)) for m in METRICS}])
        return transform_metrics(row).to_numpy(np.float32)[0]

    @torch.no_grad()
    def predict(self, message: str, metrics: dict[str, float],
                history: list[dict[str, float]] | None = None) -> RiskReport:
        """history: previous changes (oldest first), each a metrics dict with optional 'dt_hours'."""
        x_metrics = self.metric_scaler(self._metrics_row(metrics))
        hist = np.zeros((self.k, len(HIST_FEATURES)), dtype=np.float32)
        mask = np.zeros(self.k, dtype=bool)
        for i, h in enumerate((history or [])[-self.k:][::-1]):
            row = np.append(self._metrics_row(h), np.log1p(max(h.get("dt_hours", 0.0), 0.0)))
            hist[self.k - 1 - i] = self.hist_scaler(row)
            mask[self.k - 1 - i] = True
        ids = self.vocab.encode(message, self.max_len)
        logits, attn = self.model(
            torch.tensor([ids], device=self.device),
            torch.tensor(x_metrics[None], dtype=torch.float32, device=self.device),
            torch.tensor(hist[None], device=self.device),
            torch.tensor(mask[None], device=self.device), return_attention=True)
        p = float(torch.sigmoid(logits)[0])
        tokens = tokenize(message)[: self.max_len]
        top: list[tuple[str, float]] = []
        if attn is not None and tokens:
            w = attn[0, : len(tokens)].cpu().numpy()
            agg: dict[str, float] = {}
            for t, wi in zip(tokens, w):
                agg[t] = agg.get(t, 0.0) + float(wi)
            top = sorted(agg.items(), key=lambda kv: -kv[1])[:5]
        return RiskReport(p, risk_level(p, self.threshold), self.threshold, top,
                          {m: float(metrics.get(m, 0.0)) for m in METRICS})


class LogAnomalyDetector:
    def __init__(self, checkpoint: str | Path = "artifacts/logs/logkey_gru.pt", device: str = "cpu"):
        ckpt = torch.load(checkpoint, map_location=device)
        self.model = LogKeyGRU(**ckpt["config"]).to(device).eval()
        self.model.load_state_dict(ckpt["state_dict"])
        self.window, self.top_g, self.device = ckpt["window"], ckpt["top_g"], device

    @torch.no_grad()
    def score(self, keys: list[int], session_complete: bool = True) -> dict:
        """Score a session. If `session_complete`, also check that it ends the way normal
        sessions end (an aborted session is reported at position len(keys))."""
        keys = [int(k) for k in keys if 0 < int(k) < EOS]
        if not keys:
            return {"anomalous": False, "unexpected_positions": [], "top_g": self.top_g,
                    "event_probabilities": []}
        n_events = len(keys)
        if session_complete:
            keys = [*keys, EOS]
        padded = [0] * self.window + keys
        x = torch.tensor([padded[i:i + self.window] for i in range(len(keys))], device=self.device)
        probs = torch.softmax(self.model(x), -1)
        topk = probs.topk(self.top_g, -1).indices
        y = torch.tensor(keys, device=self.device)
        miss = ~(topk == y[:, None]).any(1)
        pos = miss.nonzero().flatten().tolist()
        return {"anomalous": bool(pos), "unexpected_positions": pos, "top_g": self.top_g,
                "abnormal_ending": n_events in pos,
                "event_probabilities": [round(float(probs[i, k]), 4) for i, k in enumerate(keys)]}


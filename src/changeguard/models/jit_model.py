"""ChangeRiskNet - multi-view recurrent model for just-in-time change risk.

    commit message ──► Embedding ──► BiGRU ──► additive attention ─┐
    change metrics ──────────────────────────► MLP ─────────────────┼──► fusion MLP ──► P(bug)
    project history (K prev. changes) ──► GRU ──► last hidden ──────┘

The recurrent cell is configurable (``gru`` | ``lstm``) so that the GRU vs LSTM
comparison is a controlled ablation (same architecture, same budget).
Each branch can be switched off to run ablation studies.
"""
from __future__ import annotations

import torch
from torch import nn

RNN = {"gru": nn.GRU, "lstm": nn.LSTM}


class AdditiveAttention(nn.Module):
    """Bahdanau-style attention pooling over a padded sequence."""

    def __init__(self, dim: int, attn_dim: int = 64):
        super().__init__()
        self.proj = nn.Linear(dim, attn_dim)
        self.score = nn.Linear(attn_dim, 1, bias=False)

    def forward(self, h: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        scores = self.score(torch.tanh(self.proj(h))).squeeze(-1)          # [B, T]
        scores = scores.masked_fill(~mask, -1e4)
        weights = torch.softmax(scores, dim=-1)
        return torch.bmm(weights.unsqueeze(1), h).squeeze(1), weights      # [B, D], [B, T]


class MessageEncoder(nn.Module):
    def __init__(self, vocab_size: int, emb_dim: int, hidden: int, cell: str,
                 bidirectional: bool, attention: bool, dropout: float):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.rnn = RNN[cell](emb_dim, hidden, batch_first=True, bidirectional=bidirectional)
        self.out_dim = hidden * (2 if bidirectional else 1)
        self.attention = AdditiveAttention(self.out_dim) if attention else None
        self.drop = nn.Dropout(dropout)

    def forward(self, ids: torch.Tensor):
        mask = ids != 0
        mask[:, 0] = True                                   # empty messages: attend to slot 0
        h, _ = self.rnn(self.drop(self.emb(ids)))
        if self.attention is not None:
            pooled, w = self.attention(h, mask)
            return pooled, w
        # masked mean pooling fallback
        m = mask.unsqueeze(-1).float()
        return (h * m).sum(1) / m.sum(1).clamp(min=1.0), None


class HistoryEncoder(nn.Module):
    def __init__(self, in_dim: int, hidden: int, cell: str):
        super().__init__()
        self.rnn = RNN[cell](in_dim + 1, hidden, batch_first=True)   # +1: validity flag
        self.out_dim = hidden

    def forward(self, hist: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = torch.cat([hist * mask.unsqueeze(-1), mask.unsqueeze(-1).float()], dim=-1)
        out, _ = self.rnn(x)
        return out[:, -1]                                   # sequences are right-aligned


class ChangeRiskNet(nn.Module):
    def __init__(self, vocab_size: int, n_metrics: int, n_hist_features: int,
                 cell: str = "gru", emb_dim: int = 64, hidden: int = 64,
                 bidirectional: bool = True, attention: bool = True, dropout: float = 0.3,
                 use_message: bool = True, use_metrics: bool = True, use_history: bool = True):
        super().__init__()
        if not (use_message or use_metrics or use_history):
            raise ValueError("At least one input view must be enabled")
        self.config = {k: v for k, v in locals().items() if k not in {"self", "__class__"}}
        self.msg_enc = (MessageEncoder(vocab_size, emb_dim, hidden, cell, bidirectional,
                                       attention, dropout) if use_message else None)
        self.hist_enc = HistoryEncoder(n_hist_features, hidden, cell) if use_history else None
        self.metric_enc = (nn.Sequential(nn.Linear(n_metrics, hidden), nn.ReLU(), nn.Dropout(dropout))
                           if use_metrics else None)
        fused = ((self.msg_enc.out_dim if self.msg_enc else 0)
                 + (hidden if self.hist_enc else 0) + (hidden if self.metric_enc else 0))
        self.head = nn.Sequential(nn.Linear(fused, hidden), nn.ReLU(), nn.Dropout(dropout),
                                  nn.Linear(hidden, 1))

    def forward(self, msg, metrics, history, history_mask, return_attention: bool = False):
        parts, attn = [], None
        if self.msg_enc is not None:
            m, attn = self.msg_enc(msg)
            parts.append(m)
        if self.metric_enc is not None:
            parts.append(self.metric_enc(metrics))
        if self.hist_enc is not None:
            parts.append(self.hist_enc(history, history_mask))
        logits = self.head(torch.cat(parts, dim=-1)).squeeze(-1)
        return (logits, attn) if return_attention else logits

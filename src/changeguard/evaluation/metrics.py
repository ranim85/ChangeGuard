"""Classification and effort-aware metrics used in JIT defect prediction."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)


def best_threshold(y_true: np.ndarray, prob: np.ndarray) -> float:
    """Threshold maximising F1 - tuned on the validation set only."""
    grid = np.linspace(0.05, 0.95, 91)
    scores = [f1_score(y_true, prob >= t, zero_division=0) for t in grid]
    return float(grid[int(np.argmax(scores))])


def _cum_curve(y: np.ndarray, effort: np.ndarray, order: np.ndarray):
    e = np.cumsum(effort[order]) / max(effort.sum(), 1e-9)
    r = np.cumsum(y[order]) / max(y.sum(), 1e-9)
    return np.concatenate([[0], e]), np.concatenate([[0], r])


def _review_order(prob: np.ndarray, effort: np.ndarray) -> np.ndarray:
    """Effort-aware triage: review first the changes with the highest risk per changed line."""
    return np.argsort(-(prob / np.maximum(effort, 1.0)), kind="stable")


def recall_at_effort(y: np.ndarray, prob: np.ndarray, effort: np.ndarray, budget: float = 0.2) -> float:
    """Share of buggy commits found when reviewing changes in effort-aware risk order until
    `budget` of all changed lines (LOC) has been inspected."""
    effort = np.maximum(effort, 1.0)
    e, r = _cum_curve(y, effort, _review_order(prob, effort))
    return float(np.interp(budget, e, r))


def popt(y: np.ndarray, prob: np.ndarray, effort: np.ndarray) -> float:
    """Normalised area between optimal and model effort-aware curves (Kamei 2013). 1 = optimal."""
    effort = np.maximum(effort, 1.0)
    area = lambda order: np.trapezoid(*_cum_curve(y, effort, order)[::-1])  # noqa: E731
    opt = area(np.argsort(-(y / effort), kind="stable"))
    worst = area(np.argsort(y / effort, kind="stable"))
    model = area(_review_order(prob, effort))
    return float((model - worst) / max(opt - worst, 1e-9))


def classification_report(y: np.ndarray, prob: np.ndarray, threshold: float,
                          effort: np.ndarray | None = None) -> dict[str, float]:
    pred = prob >= threshold
    out = {
        "auc": roc_auc_score(y, prob),
        "pr_auc": average_precision_score(y, prob),
        "f1": f1_score(y, pred, zero_division=0),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "mcc": matthews_corrcoef(y, pred),
        "threshold": threshold,
    }
    if effort is not None:
        out["recall@20%effort"] = recall_at_effort(y, prob, effort)
        out["popt"] = popt(y, prob, effort)
    return {k: float(v) for k, v in out.items()}

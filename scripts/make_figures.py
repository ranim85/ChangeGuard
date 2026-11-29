"""Generate the figures and the results table used in the README.

    python scripts/make_figures.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

JIT, LOGS, OUT = Path("artifacts/jit"), Path("artifacts/logs"), Path("docs/images")
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.dpi": 140, "axes.spines.top": False, "axes.spines.right": False,
                     "font.size": 10, "axes.titleweight": "bold"})
MAIN = "changeguard_bigru_attn"
LABELS = {
    "logreg_metrics": "LogReg (metrics)",
    "random_forest_metrics": "Random Forest (metrics)",
    "gru_history_metrics": "GRU (history + metrics)",
    "bigru_message_only": "BiGRU (message only)",
    "bilstm_attn_full": "BiLSTM + attn (full)",
    "bigru_noattn_full": "BiGRU, no attn (full)",
    MAIN: "ChangeGuard: BiGRU + attn (full)",
}
COLORS = {MAIN: "#2563eb"}


def jit_figures() -> pd.DataFrame:
    res = pd.read_csv(JIT / "results.csv")
    res["label"] = res.experiment.map(LABELS)
    # 1) benchmark bars
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    for ax, col, title in zip(axes, ["auc", "f1", "recall@20%effort"],
                              ["ROC-AUC", "F1 (bug-inducing class)", "Recall @ 20 % review effort"]):
        r = res.sort_values(col)
        colors = [COLORS.get(e, "#94a3b8") for e in r.experiment]
        ax.barh(r.label, r[col], color=colors)
        for y, v in enumerate(r[col]):
            ax.text(v + 0.005, y, f"{v:.3f}", va="center", fontsize=8)
        ax.set_title(title)
        ax.set_xlim(r[col].min() * 0.85, min(1.0, r[col].max() * 1.08))
        if ax is not axes[0]:
            ax.set_yticklabels([])
    fig.suptitle("Change risk prediction on ApacheJIT - test 2017-2019 (30,111 unseen commits)")
    fig.tight_layout()
    fig.savefig(OUT / "jit_benchmark.png")
    plt.close(fig)

    # 2) ROC curves
    y = np.load(JIT / "preds" / "y_test.npy")
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    for e in res.experiment:
        p = np.load(JIT / "preds" / f"{e}.npy")
        fpr, tpr, _ = roc_curve(y, p)
        auc = res.set_index("experiment").at[e, "auc"]
        ax.plot(fpr, tpr, lw=2.4 if e == MAIN else 1.1, color=COLORS.get(e),
                label=f"{LABELS[e]} ({auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC - test set")
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "jit_roc.png")
    plt.close(fig)

    # 3) training curves GRU vs LSTM
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    for e, c in [(MAIN, "#2563eb"), ("bilstm_attn_full", "#f97316"), ("bigru_noattn_full", "#64748b")]:
        f = JIT / "curves" / f"{e}.json"
        if f.exists():
            h = pd.DataFrame(json.loads(f.read_text()))
            ax.plot(h.epoch, h.val_auc, marker="o", color=c, label=LABELS[e])
    ax.set_xlabel("epoch")
    ax.set_ylabel("validation ROC-AUC")
    ax.set_title("Learning curves (validation 2015-2016)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "jit_learning_curves.png")
    plt.close(fig)
    return res


def log_figures() -> pd.DataFrame:
    res = pd.read_csv(LOGS / "results.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for cell, c in [("gru", "#2563eb"), ("lstm", "#f97316")]:
        sw = pd.DataFrame(json.loads((LOGS / f"g_sweep_{cell}.json").read_text()))
        axes[0].plot(sw.g, sw.f1, marker="o", color=c, label=f"{cell.upper()} F1")
        axes[0].plot(sw.g, sw.precision, ls="--", color=c, alpha=0.6, label=f"{cell.upper()} precision")
        axes[0].plot(sw.g, sw.recall, ls=":", color=c, alpha=0.6, label=f"{cell.upper()} recall")
        cv = pd.DataFrame(json.loads((LOGS / f"curve_{cell}.json").read_text()))
        axes[1].plot(cv.epoch, cv.val_loss, color=c, label=f"{cell.upper()} validation loss")
    g = int(res.set_index("cell").at["gru", "g"])
    axes[0].axvline(g, color="k", lw=0.8, ls="--")
    axes[0].text(g + 0.15, 0.55, f"selected g={g}\n(val FPR ≤ 1 %)", fontsize=8)
    axes[0].set_xlabel("top-g candidates")
    axes[0].set_title("Detection quality vs. top-g (HDFS test)")
    axes[0].legend(fontsize=7, ncol=2)
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("cross-entropy")
    axes[1].set_title("Next-event model training")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "logs_detection.png")
    plt.close(fig)
    return res


def write_results_md(jit: pd.DataFrame, logs: pd.DataFrame) -> None:
    cols = ["auc", "pr_auc", "f1", "mcc", "recall@20%effort", "popt", "params", "sec_per_epoch"]
    j = jit.set_index("label")[cols].copy()
    j["params"] = j["params"].map(lambda v: "-" if pd.isna(v) else f"{int(v) / 1e3:.0f}k")
    j["sec_per_epoch"] = j["sec_per_epoch"].map(lambda v: f"{v:.1f}")
    lines = ["# Results", "", "## Change risk prediction (ApacheJIT, test 2017-2019)", "",
             j.to_markdown(floatfmt=".3f"), "",
             "## Log anomaly detection (HDFS)", "",
             logs[["cell", "g", "precision", "recall", "f1", "fpr", "params", "sec_per_epoch",
                   "test_sessions"]].to_markdown(index=False, floatfmt=".4f"), ""]
    Path("reports/results.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    jit = jit_figures()
    logs = log_figures()
    write_results_md(jit, logs)
    print(Path("reports/results.md").read_text())

"""Train and benchmark change-risk models on ApacheJIT.

    python -m changeguard.training.train_jit --config configs/jit.yaml
    python -m changeguard.training.train_jit --config configs/jit.yaml --only changeguard_bigru_attn
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from torch import nn
from torch.utils.data import DataLoader

from changeguard.data.jit import (
    HIST_FEATURES,
    METRICS,
    JITDataset,
    build_history_index,
    fit_scaler,
    history_matrix,
    load_apachejit,
    transform_metrics,
)
from changeguard.evaluation.metrics import best_threshold, classification_report
from changeguard.models.jit_model import ChangeRiskNet
from changeguard.text import Vocab
from changeguard.utils import (
    count_parameters,
    get_device,
    get_logger,
    load_config,
    save_json,
    seed_everything,
)

log = get_logger("train_jit")


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    probs = []
    for b in loader:
        logits = model(b["msg"].to(device), b["metrics"].to(device),
                       b["history"].to(device), b["history_mask"].to(device))
        probs.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(probs)


def train_neural(exp: dict, cfg: dict, data: dict, vocab: Vocab, device: torch.device,
                 out_dir: Path) -> dict:
    seed_everything(cfg["seed"])
    tc, mc = cfg["train"], cfg["model"]
    model = ChangeRiskNet(
        vocab_size=len(vocab), n_metrics=len(METRICS), n_hist_features=len(HIST_FEATURES),
        cell=exp.get("cell", "gru"), emb_dim=mc["emb_dim"], hidden=mc["hidden"],
        bidirectional=exp.get("bidirectional", True), attention=exp.get("attention", True),
        dropout=mc["dropout"], use_message=exp.get("use_message", True),
        use_metrics=exp.get("use_metrics", True), use_history=exp.get("use_history", True),
    ).to(device)
    loaders = {s: DataLoader(data[s], batch_size=tc["batch_size"], shuffle=(s == "train"))
               for s in ("train", "val", "test")}
    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=1)
    loss_fn = nn.BCEWithLogitsLoss()
    best_auc, best_state, bad, history, epoch_times = -1.0, None, 0, [], []

    for epoch in range(1, tc["epochs"] + 1):
        model.train()
        t0, total = time.perf_counter(), 0.0
        for b in loaders["train"]:
            opt.zero_grad()
            logits = model(b["msg"].to(device), b["metrics"].to(device),
                           b["history"].to(device), b["history_mask"].to(device))
            loss = loss_fn(logits, b["label"].to(device))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), tc["grad_clip"])
            opt.step()
            total += loss.item() * len(b["label"])
        epoch_times.append(time.perf_counter() - t0)
        val_prob = predict(model, loaders["val"], device)
        val_auc = classification_report(data["val"].labels, val_prob, 0.5)["auc"]
        sched.step(val_auc)
        train_loss = total / len(data["train"])
        history.append({"epoch": epoch, "train_loss": train_loss, "val_auc": val_auc})
        log.info(f"[{exp['name']}] epoch {epoch:02d} loss={train_loss:.4f} "
                 f"val_auc={val_auc:.4f} ({epoch_times[-1]:.1f}s)")
        if val_auc > best_auc + 1e-4:
            best_auc, bad = val_auc, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= tc["patience"]:
                log.info(f"[{exp['name']}] early stopping")
                break

    model.load_state_dict(best_state)
    val_prob = predict(model, loaders["val"], device)
    thr = best_threshold(data["val"].labels, val_prob)
    test_prob = predict(model, loaders["test"], device)
    result = classification_report(data["test"].labels, test_prob, thr, data["test"].effort)
    result.update({"params": count_parameters(model), "sec_per_epoch": float(np.mean(epoch_times)),
                   "epochs_run": len(history), "best_val_auc": best_auc})
    save_json(history, out_dir / "curves" / f"{exp['name']}.json")
    np.save(out_dir / "preds" / f"{exp['name']}.npy", test_prob)
    torch.save({"state_dict": best_state, "config": model.config, "threshold": thr},
               out_dir / "checkpoints" / f"{exp['name']}.pt")
    return result


def train_baseline(exp: dict, cfg: dict, splits: dict, out_dir: Path) -> dict:
    x = {s: transform_metrics(splits[s]).to_numpy() for s in ("train", "val", "test")}
    y = {s: splits[s].buggy.to_numpy() for s in ("train", "val", "test")}
    scaler = fit_scaler(x["train"])
    x = {s: scaler(v) for s, v in x.items()}
    est = (LogisticRegression(max_iter=2000) if exp["estimator"] == "logreg"
           else RandomForestClassifier(n_estimators=300, min_samples_leaf=5, n_jobs=-1,
                                       random_state=cfg["seed"]))
    t0 = time.perf_counter()
    est.fit(x["train"], y["train"])
    fit_time = time.perf_counter() - t0
    thr = best_threshold(y["val"], est.predict_proba(x["val"])[:, 1])
    prob = est.predict_proba(x["test"])[:, 1]
    np.save(out_dir / "preds" / f"{exp['name']}.npy", prob)
    effort = (splits["test"].la + splits["test"].ld).to_numpy(np.float32)
    res = classification_report(y["test"], prob, thr, effort)
    res.update({"params": None, "sec_per_epoch": fit_time, "epochs_run": None})
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/jit.yaml")
    ap.add_argument("--only", nargs="*", help="run only these experiment names")
    ap.add_argument("--epochs", type=int, help="override number of epochs (smoke tests)")
    ap.add_argument("--limit", type=int, help="subsample N training rows (smoke tests)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.epochs:
        cfg["train"]["epochs"] = args.epochs
    seed_everything(cfg["seed"])
    device = get_device(cfg["device"])
    out_dir = Path(cfg["output_dir"])
    for sub in ("curves", "preds", "checkpoints"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    dc = cfg["data"]
    splits = load_apachejit(dc["apachejit_dir"], dc["messages"])
    if args.limit:
        splits["train"] = splits["train"].sample(args.limit, random_state=cfg["seed"])
    for s in ("train", "val", "test"):
        log.info(f"{s:5s}: {len(splits[s]):6,d} commits, buggy rate {splits[s].buggy.mean():.1%}")

    total = splits["total"]
    vocab = Vocab.build(splits["train"].message, min_freq=dc["min_freq"])
    hist_feats = history_matrix(total)
    hist_index = build_history_index(total, dc["history_k"])
    train_rows = total.commit_id.isin(set(splits["train"].commit_id)).to_numpy()
    metric_scaler = fit_scaler(transform_metrics(splits["train"]).to_numpy(np.float32))
    hist_scaler = fit_scaler(hist_feats[train_rows])
    data = {s: JITDataset(splits[s], total, hist_feats, hist_index, vocab, metric_scaler,
                          hist_scaler, dc["max_len"], dc["history_k"])
            for s in ("train", "val", "test")}
    vocab.save(out_dir / "vocab.json")
    save_json({"metrics": metric_scaler.to_dict(), "history": hist_scaler.to_dict(),
               "max_len": dc["max_len"], "history_k": dc["history_k"]}, out_dir / "preprocessing.json")
    np.save(out_dir / "preds" / "y_test.npy", data["test"].labels)
    np.save(out_dir / "preds" / "effort_test.npy", data["test"].effort)
    log.info(f"vocab size {len(vocab):,} | device {device}")

    results_path = out_dir / "results.csv"
    previous = pd.read_csv(results_path).set_index("experiment") if results_path.exists() else None
    rows = []
    for exp in cfg["experiments"]:
        if args.only and exp["name"] not in args.only:
            if previous is not None and exp["name"] in previous.index:
                rows.append({"experiment": exp["name"], **previous.loc[exp["name"]].to_dict()})
            continue
        log.info(f"=== {exp['name']} ===")
        res = (train_baseline(exp, cfg, splits, out_dir) if exp["kind"] == "baseline"
               else train_neural(exp, cfg, data, vocab, device, out_dir))
        log.info(f"[{exp['name']}] TEST " + " ".join(f"{k}={v:.3f}" for k, v in res.items()
                                                      if isinstance(v, float)))
        rows.append({"experiment": exp["name"], **res})
    df = pd.DataFrame(rows)
    df.to_csv(results_path, index=False)
    log.info("\n" + df.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()

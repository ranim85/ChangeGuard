"""Train the GRU log-key model on normal HDFS sessions and evaluate anomaly detection.

    python -m changeguard.training.train_logs --config configs/logs.yaml
"""
from __future__ import annotations

import argparse
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from changeguard.data.logs import NUM_KEYS, NextKeyDataset, read_sessions, unique_with_counts, with_eos
from changeguard.models.log_model import LogKeyGRU
from changeguard.utils import (
    count_parameters,
    get_device,
    get_logger,
    load_config,
    save_json,
    seed_everything,
)

log = get_logger("train_logs")


@torch.no_grad()
def first_miss_rank(model: LogKeyGRU, sessions: list[tuple[tuple[int, ...], int]], window: int,
                    device: torch.device, batch: int = 4096) -> np.ndarray:
    """For each session, the worst rank (1-based) the model gave to an observed event.

    A session is anomalous under top-g detection iff this rank > g, so one forward
    pass yields the detection outcome for every g at once."""
    model.eval()
    xs, ys, owner = [], [], []
    for sid, (s, _) in enumerate(sessions):
        s = with_eos(s)
        padded = [0] * window + list(s)
        for i in range(len(s)):
            xs.append(padded[i:i + window])
            ys.append(s[i])
            owner.append(sid)
    owner_t = torch.tensor(owner)
    worst = torch.zeros(len(sessions), dtype=torch.long)
    for i in range(0, len(xs), batch):
        x = torch.tensor(xs[i:i + batch], device=device)
        y = torch.tensor(ys[i:i + batch], device=device)
        logits = model(x)
        rank = (logits > logits.gather(1, y.unsqueeze(1))).sum(1) + 1      # 1 = top prediction
        worst.scatter_reduce_(0, owner_t[i:i + batch], rank.cpu(), reduce="amax")
    return worst.numpy()


def detection_metrics(rank_normal, w_normal, rank_abn, w_abn, g: int) -> dict:
    fp = float(w_normal[rank_normal > g].sum())
    tp = float(w_abn[rank_abn > g].sum())
    fn = float(w_abn.sum() - tp)
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    return {"g": g, "precision": p, "recall": r, "f1": 2 * p * r / max(p + r, 1e-9),
            "fpr": fp / w_normal.sum(), "tp": tp, "fp": fp, "fn": fn}


def run(cell: str, cfg: dict, device: torch.device, out_dir: Path) -> dict:
    seed_everything(cfg["seed"])
    dc, tc, mc = cfg["data"], cfg["train"], cfg["model"]
    sessions = read_sessions(Path(dc["dir"]) / "hdfs_train")
    random.Random(cfg["seed"]).shuffle(sessions)
    n_val = int(len(sessions) * dc["val_fraction"])
    val_s, train_s = sessions[:n_val], sessions[n_val:]
    tr = DataLoader(NextKeyDataset(train_s, dc["window"]), batch_size=tc["batch_size"], shuffle=True)
    va = DataLoader(NextKeyDataset(val_s, dc["window"]), batch_size=tc["batch_size"])

    model = LogKeyGRU(NUM_KEYS, mc["emb_dim"], mc["hidden"], mc["num_layers"], cell,
                      mc["dropout"]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=tc["lr"])
    loss_fn = nn.CrossEntropyLoss()
    best, best_state, bad, curve, times = 1e9, None, 0, [], []
    for epoch in range(1, tc["epochs"] + 1):
        model.train()
        t0, tot, n = time.perf_counter(), 0.0, 0
        for x, y in tr:
            opt.zero_grad()
            loss = loss_fn(model(x.to(device)), y.to(device))
            loss.backward()
            opt.step()
            tot, n = tot + loss.item() * len(y), n + len(y)
        times.append(time.perf_counter() - t0)
        model.eval()
        with torch.no_grad():
            vl = sum(loss_fn(model(x.to(device)), y.to(device)).item() * len(y) for x, y in va)
        vl /= len(va.dataset)
        curve.append({"epoch": epoch, "train_loss": tot / n, "val_loss": vl})
        if epoch % 5 == 0 or epoch == 1:
            log.info(f"[{cell}] epoch {epoch:02d} train={tot / n:.4f} val={vl:.4f}")
        if vl < best - 1e-4:
            best, bad = vl, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= tc["patience"]:
                log.info(f"[{cell}] early stopping at epoch {epoch}")
                break
    model.load_state_dict(best_state)

    # choose g on held-out NORMAL sessions only (no anomaly labels used for model selection)
    val_u = unique_with_counts(val_s)
    rank_val = first_miss_rank(model, val_u, dc["window"], device)
    w_val = np.array([c for _, c in val_u], dtype=float)
    g = next((g for g in cfg["detection"]["g_grid"]
              if w_val[rank_val > g].sum() / w_val.sum() <= cfg["detection"]["max_val_fpr"]),
             cfg["detection"]["g_grid"][-1])

    t0 = time.perf_counter()
    normal = unique_with_counts(read_sessions(Path(dc["dir"]) / "hdfs_test_normal"))
    abnormal = unique_with_counts(read_sessions(Path(dc["dir"]) / "hdfs_test_abnormal"))
    rn = first_miss_rank(model, normal, dc["window"], device)
    ra = first_miss_rank(model, abnormal, dc["window"], device)
    wn = np.array([c for _, c in normal], dtype=float)
    wa = np.array([c for _, c in abnormal], dtype=float)
    infer_s = time.perf_counter() - t0
    sweep = [detection_metrics(rn, wn, ra, wa, gg) for gg in cfg["detection"]["g_grid"]]
    res = detection_metrics(rn, wn, ra, wa, g)
    res.update({"cell": cell, "params": count_parameters(model),
                "sec_per_epoch": float(np.mean(times)), "epochs_run": len(curve),
                "test_sessions": int(wn.sum() + wa.sum()), "inference_sec": infer_s})
    save_json(curve, out_dir / f"curve_{cell}.json")
    save_json(sweep, out_dir / f"g_sweep_{cell}.json")
    torch.save({"state_dict": best_state, "config": model.config, "window": dc["window"], "top_g": g},
               out_dir / f"logkey_{cell}.pt")
    log.info(f"[{cell}] g={g} P={res['precision']:.3f} R={res['recall']:.3f} F1={res['f1']:.3f} "
             f"FPR={res['fpr']:.4f} on {res['test_sessions']:,} sessions")
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/logs.yaml")
    ap.add_argument("--epochs", type=int)
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.epochs:
        cfg["train"]["epochs"] = args.epochs
    device = get_device(cfg["device"])
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [run(c, cfg, device, out_dir) for c in cfg["cells"]]
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "results.csv", index=False)
    log.info("\n" + df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""BME1322 Assignment 5 -- training (Part A/B/C, plus the ablation arms).

The protocol is fixed by handout 2.3 and must be *literally* the same for all three
models so that a difference in the metrics can only come from the architecture:
AdamW(lr=1e-3, weight_decay=0.05), 3-epoch linear warmup then cosine decay to 0
stepped **per iteration**, batch 128, 40 epochs, label_smoothing=0.1,
RandomResizedCrop(28, scale=(0.7,1.0)) + H/V flip + ColorJitter(0.1,0.1,0.1,0.02),
model selected on validation macro-F1. The original experiments use the fast local
loader (0 workers); --reference-loader restores the course's exact loader settings.

Usage
-----
    python train.py --model cnn --seed 0
    python train.py --model mlp --seed 1 --reference-loader --cpu
    python train.py --model mlp --seed 0 --hidden 512 --tag mlp_wide_s0
    python train.py --model vit --seed 0 --zero-pos-embed --tag vit_nopos_s0
    python train.py --model cnn --seed 0 --mask border --tag cnn_border_s0
    python train.py --model cnn --seed 0 --frac 0.25 --tag cnn_s0_frac25
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score

import data as D
from models import build_model, n_params

# --------------------------------------------------------------------------- RNG


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch; make cudnn deterministic.

    num_workers=4 is part of the protocol: worker processes get their own seeds from
    the loader iterator, so changing it changes the augmentation stream (handout 2.5).
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# --------------------------------------------------------------------------- metrics


@torch.no_grad()
def predict(model: nn.Module, loader, device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    probs, ys = [], []
    for x, y in loader:
        probs.append(F.softmax(model(x.to(device)).float(), 1).cpu())
        ys.append(y)
    return torch.cat(probs).numpy(), torch.cat(ys).numpy()


def ece(probs: np.ndarray, y: np.ndarray, bins: int = 15) -> float:
    """Expected calibration error, 15 equal-width confidence bins (handout 4.6.1)."""
    conf, pred = probs.max(1), probs.argmax(1)
    acc = (pred == y).astype(float)
    edges, e = np.linspace(0, 1, bins + 1), 0.0
    for i in range(bins):
        m = (conf > edges[i]) & (conf <= edges[i + 1])
        if m.sum():
            e += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(e)


def metrics(probs: np.ndarray, y: np.ndarray) -> dict:
    """The six reported metrics plus per-class recall / F1 and the confusion matrix.

    Note: the reference baseline stores ``per_class_recall`` from
    ``f1_score(average=None)``, i.e. per-class *F1*.  We report both, under names
    that say which is which.
    """
    pred = probs.argmax(1)
    labels = list(range(D.N_CLASSES))
    out = {
        "acc": float((pred == y).mean()),
        "bacc": float(balanced_accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", labels=labels)),
        "auc_ovr": float(roc_auc_score(y, probs, multi_class="ovr", average="macro", labels=labels)),
        "auc_mel": float(roc_auc_score((y == 4).astype(int), probs[:, 4])),
        "ece": ece(probs, y),
        "per_class_recall": f1_score(y, pred, average=None, labels=labels,
                                     zero_division=0).tolist(),  # replaced below
        "confusion": confusion_matrix(y, pred, labels=labels).tolist(),
    }
    recall = confusion_matrix(y, pred, labels=labels)
    out["per_class_recall"] = (np.diag(recall) / np.maximum(recall.sum(1), 1)).tolist()
    out["per_class_f1"] = f1_score(y, pred, average=None, labels=labels, zero_division=0).tolist()
    return out


# --------------------------------------------------------------------------- train


def train(model: nn.Module, loaders, device, epochs: int = 40, lr: float = 1e-3,
          wd: float = 0.05, label_smooth: float = 0.1, warmup: float = 3, log=print,
          log_rows: list | None = None) -> dict:
    """Train with the fixed protocol; return the best checkpoint payload + history."""
    tr, va, te = loaders
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    total, warm = len(tr) * epochs, len(tr) * warmup

    def lr_at(s):
        if s < warm:
            return (s + 1) / max(warm, 1)
        p = (s - warm) / max(total - warm, 1)
        return 0.5 * (1 + math.cos(math.pi * p))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    crit = nn.CrossEntropyLoss(label_smoothing=label_smooth)
    amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    best, best_state, best_epoch = -1.0, None, -1
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        run, n = 0.0, 0
        for x, y in tr:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=amp):
                loss = crit(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            run += loss.item() * y.size(0)
            n += y.size(0)
        vp, vy = predict(model, va, device)
        f1 = f1_score(vy, vp.argmax(1), average="macro")
        vacc = float((vp.argmax(1) == vy).mean())
        if f1 > best:
            best, best_epoch = f1, ep
            best_state = copy.deepcopy(model.state_dict())
        secs = time.time() - t0
        if log_rows is not None:
            log_rows.append({"epoch": ep + 1, "train_loss": run / n, "val_acc": vacc,
                             "val_macro_f1": f1, "lr": opt.param_groups[0]["lr"],
                             "seconds": secs})
        log(f"  epoch {ep+1:02d}  loss {run/n:.4f}  val_acc {vacc:.4f}  "
            f"val_macro_f1 {f1:.4f}  lr {opt.param_groups[0]['lr']:.2e}  ({secs:.0f}s)")

    model.load_state_dict(best_state)
    tp, ty = predict(model, te, device)
    return {"state_dict": best_state, "best_val_macro_f1": best,
            "best_epoch": best_epoch + 1, "seconds": time.time() - t0,
            "test_metrics": metrics(tp, ty)}


# --------------------------------------------------------------------------- main


def run(args) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    set_seed(args.seed)

    path = D.find_data(args.data)
    arrays = D.load_arrays(path)

    # nested training subset for the data-scaling ablation (4.8.1)
    subset = None
    if args.frac is not None and args.frac < 1.0:
        subset = D.nested_subset(len(arrays["train_y"]), args.frac, seed=args.seed)
        print(f"  training subset: {len(subset)}/{len(arrays['train_y'])} images "
              f"(fraction {args.frac:.2f}, nested)")

    if args.reference_loader:
        # A replication run must change the loader, not the experimental arm.
        if subset is not None or args.mask != "none" or args.zero_pos_embed or (
                args.model == "mlp" and args.hidden != 256):
            raise ValueError("--reference-loader requires the unmodified main model and full training split")
        loaders = D.make_reference_loaders(arrays)
    else:
        loaders = D.make_loaders(arrays, num_workers=args.num_workers, train_subset=subset,
                                 mask=args.mask, pin_memory=device.type == "cuda",
                                 persistent_workers=not args.no_persistent_workers,
                                 prefetch=args.prefetch)

    train_loader, val_loader, test_loader = loaders
    loader_protocol = {
        "reference_loader": args.reference_loader,
        "num_workers": train_loader.num_workers,
        "persistent_workers": train_loader.persistent_workers,
        "prefetch_factor": train_loader.prefetch_factor,
        "pin_memory_train": train_loader.pin_memory,
        "pin_memory_val": val_loader.pin_memory,
        "pin_memory_test": test_loader.pin_memory,
        "eval_batch_size": val_loader.batch_size,
        "drop_last_train": train_loader.drop_last,
    }
    print(f"loader protocol: {json.dumps(loader_protocol)}", flush=True)

    arch = {"name": args.model, "kwargs": {}}
    if args.model == "mlp":
        arch["kwargs"]["hidden"] = args.hidden
    model = build_model(args.model, **arch["kwargs"]).to(device)
    if args.model == "vit" and args.zero_pos_embed:
        model.freeze_pos_embed()
        print("  pos_embed zeroed and frozen")

    np_ = n_params(model)
    print(f"model={args.model}  params={np_/1e6:.3f}M  device={device}  seed={args.seed}  "
          f"tag={args.tag}")

    log_rows: list[dict] = []
    out = train(model, loaders, device, epochs=args.epochs, lr=args.lr,
                log_rows=log_rows)
    res = out["test_metrics"]

    # ---------------------------------------------------------------- checkpoint
    ckpt = {
        "state_dict": out["state_dict"],
        "arch": arch,
        "classes": D.CLASSES,
        "norm": {"mean": list(D.MEAN), "std": list(D.STD)},
        "seed": args.seed,
        "best_epoch": out["best_epoch"],
        "val_macro_f1": out["best_val_macro_f1"],
        "params": np_,
        "protocol": {"epochs": args.epochs, "lr": args.lr, "weight_decay": 0.05,
                     "batch_size": 128, "label_smoothing": 0.1, "warmup_epochs": 3,
                     **loader_protocol, "optimizer": "AdamW",
                     "scheduler": "linear warmup + cosine, per step",
                     "augmentation": "RandomResizedCrop(28,0.7-1.0)+HFlip+VFlip+ColorJitter(0.1,0.1,0.1,0.02)"},
        # input-space / architecture modifications that a predictor has to reproduce
        "input_mask": args.mask,
        "pos_embed_frozen": bool(args.zero_pos_embed),
        "train_fraction": args.frac,
        "variant": args.tag,
    }

    run_dir = Path(args.out) if args.out else Path("runs") / args.tag
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, run_dir / "best.pt")

    res.update({"model": args.model, "seed": args.seed, "params": np_,
                "best_val_macro_f1": out["best_val_macro_f1"],
                "best_epoch": out["best_epoch"], "seconds": out["seconds"],
                "tag": args.tag, "protocol": ckpt["protocol"],
                "train_fraction": args.frac, "input_mask": args.mask,
                "pos_embed_frozen": bool(args.zero_pos_embed), "device": str(device)})
    with open(run_dir / "metrics.json", "w") as f:
        json.dump(res, f, indent=1)

    import csv
    with open(run_dir / "log.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "val_acc",
                                          "val_macro_f1", "lr", "seconds"])
        w.writeheader()
        for row in log_rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in row.items()})

    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v)
                      for k, v in res.items() if k not in ("confusion",)}, indent=2))
    print(f"  -> {run_dir/'best.pt'}")
    return res


def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=["mlp", "cnn", "vit"], required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--data", default=None)
    ap.add_argument("--out", default=None, help="run directory (default runs/<tag>)")
    ap.add_argument("--tag", default=None, help="run name (default <model>_s<seed>)")
    ap.add_argument("--threads", type=int, default=8, help="torch CPU threads per run")
    ap.add_argument("--num-workers", type=int, default=0,
                    help="local loader workers (use --reference-loader for strict replication)")
    ap.add_argument("--reference-loader", action="store_true",
                    help="use the exact course DataLoader protocol (4 workers, non-persistent)")
    ap.add_argument("--no-persistent-workers", action="store_true",
                    help="respawn loader workers every epoch (much slower on Windows)")
    ap.add_argument("--prefetch", type=int, default=4)
    ap.add_argument("--hidden", type=int, default=256, help="MLP width (512 = wide variant)")
    ap.add_argument("--frac", type=float, default=1.0, help="training fraction (data-scaling arm)")
    ap.add_argument("--mask", choices=["none", "border", "center"], default="none",
                    help="input corruption for the mask probe (4.8.3)")
    ap.add_argument("--zero-pos-embed", action="store_true",
                    help="zero + freeze ViT pos_embed (4.8.2)")
    ap.add_argument("--cpu", action="store_true", help="force CPU")
    return ap


def main(argv=None):
    args = build_argparser().parse_args(argv)
    if args.tag is None:
        prefix = "ref_" if args.reference_loader else ""
        args.tag = f"{prefix}{args.model}_s{args.seed}"
    if args.reference_loader:
        # Never overwrite an original experiment, even if --out is supplied.
        target = (Path(args.out) if args.out else Path("runs") / args.tag).resolve()
        original = {(Path("runs") / f"{m}_s{s}").resolve()
                    for m in ("mlp", "cnn", "vit") for s in range(3)}
        if target in original:
            raise ValueError("Reference-loader runs must use an independent output directory (e.g. ref_mlp_s1)")
        if (target / "best.pt").is_file() or (target / "metrics.json").is_file():
            meta = target / "metrics.json"
            old = json.loads(meta.read_text(encoding="utf-8")) if meta.is_file() else {}
            if old.get("protocol", {}).get("reference_loader") is not True:
                raise ValueError(f"Refusing to overwrite an existing non-reference experiment: {target}")
        if args.epochs != 40 and target.name in {
                f"ref_{m}_s{s}" for m in ("mlp", "cnn", "vit") for s in range(3)}:
            raise ValueError("Short tests need a separate --tag or --out; reserved ref_* directories require 40 epochs")
    if args.threads:
        torch.set_num_threads(args.threads)
    run(args)


if __name__ == "__main__":
    main()

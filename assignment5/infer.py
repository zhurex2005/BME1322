#!/usr/bin/env python3
"""BME1322 Assignment 5 -- Part D: inference contract, calibration, selective prediction.

The point of this module is that a checkpoint is *self-sufficient*: given only
``best.pt`` (state_dict + architecture hyper-parameters + class order + normalisation
statistics + seed + best epoch + its validation macro-F1) this file rebuilds the
model, reproduces the predictions bit-for-bit and writes the fixed-column CSV.

    python infer.py --ckpt runs/cnn_s0/best.pt --split test --out preds/cnn_s0.csv
    python infer.py --stage preds        # all main checkpoints -> preds/, results/metrics.json
    python infer.py --stage calibration  # reliability diagrams, ECE, temperature scaling
    python infer.py --stage selective    # risk-coverage curves
    python infer.py --stage mel          # the derived mel / not-mel task (handout 3.2)
    python infer.py --stage checks       # batch-size invariance, rerun determinism, row sums
    python infer.py --stage all
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import data as D
from models import build_model
from train import ece, metrics

BASE = Path(__file__).resolve().parent
RUNS, PREDS, FIG, RESULTS = BASE / "runs", BASE / "preds", BASE / "figures", BASE / "results"

#: the nine runs of the main experiment (3 models x 3 seeds) -- everything else is an ablation
MAIN_TAGS = [f"{m}_s{s}" for m in ("mlp", "cnn", "vit") for s in range(3)]
MODELS = ("mlp", "cnn", "vit")
MODEL_LABEL = {"mlp": "MLP", "cnn": "CNN", "vit": "ViT"}

CSV_COLUMNS = ["index"] + [f"prob_{c}" for c in D.CLASSES] + ["pred", "confidence"]


# --------------------------------------------------------------------------- inference


def load_ckpt(path: str | Path, device: torch.device | None = None):
    """Rebuild a model from a checkpoint alone.  No global variable of train.py is used."""
    device = device or torch.device("cpu")
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build_model(ckpt["arch"]["name"], **ckpt["arch"].get("kwargs", {}))
    if ckpt.get("pos_embed_frozen"):
        model.freeze_pos_embed()
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, ckpt


def eval_loader(arrays, split: str, mask: str = "none", batch_size: int = 256):
    x = arrays[f"{split}_x"]
    y = arrays[f"{split}_y"]
    return torch.utils.data.DataLoader(
        D.Derma(x, y, mask=mask), batch_size=batch_size, shuffle=False, num_workers=0), y


@torch.no_grad()
def infer(model, loader, device, return_logits: bool = True) -> dict:
    """Deterministic forward pass: eval() + no_grad(), sample order preserved."""
    model.eval()
    logits, probs, ys = [], [], []
    t0 = time.time()
    for x, y in loader:
        z = model(x.to(device))
        logits.append(z.float().cpu())
        probs.append(F.softmax(z.float(), 1).cpu())
        ys.append(y)
    secs = time.time() - t0
    out = {"probs": torch.cat(probs).numpy(), "y": torch.cat(ys).numpy(),
           "seconds": secs, "n": int(sum(len(t) for t in ys))}
    out["logits"] = torch.cat(logits).numpy() if return_logits else None
    return out


@torch.no_grad()
def predict_ckpt(ckpt_path, split: str, batch_size: int = 256, device=None,
                 arrays=None) -> dict:
    device = device or torch.device("cpu")
    model, ckpt = load_ckpt(ckpt_path, device)
    arrays = arrays if arrays is not None else D.load_arrays(D.find_data())
    loader, y = eval_loader(arrays, split, mask=ckpt.get("input_mask", "none"),
                            batch_size=batch_size)
    res = infer(model, loader, device)
    res["index"] = np.arange(len(y))
    res["ckpt"] = ckpt
    return res


def write_preds_csv(path: str | Path, res: dict) -> None:
    """The fixed column order of handout 4.6; probabilities written at full precision."""
    probs, pred = res["probs"], res["probs"].argmax(1)
    conf = probs.max(1)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(CSV_COLUMNS)
        for i in range(len(pred)):
            w.writerow([i] + [f"{p:.8f}" for p in probs[i]] + [int(pred[i]), f"{conf[i]:.8f}"])


def mel_binary(probs: np.ndarray, y: np.ndarray, threshold: float = 0.5) -> dict:
    """mel (class 4) vs. everything else, using the 7-class model's mel probability."""
    p = probs[:, 4]
    pos = y == 4
    pred = p >= threshold
    tp = int((pred & pos).sum())
    fn = int((~pred & pos).sum())
    tn = int((~pred & ~pos).sum())
    fp = int((pred & ~pos).sum())
    return {"threshold": float(threshold),
            "sensitivity": tp / max(tp + fn, 1), "specificity": tn / max(tn + fp, 1),
            "precision": tp / max(tp + fp, 1),
            "auc": float(_auc(pos, p)), "missed": fn, "false_pos": fp,
            "n_pos": int(pos.sum())}


def _auc(y_true: np.ndarray, score: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y_true.astype(int), score))


# --------------------------------------------------------------------------- calibration


def reliability(probs: np.ndarray, y: np.ndarray, bins: int = 15):
    """Per-bin (mean confidence, accuracy, count) for a reliability diagram."""
    conf, pred = probs.max(1), probs.argmax(1)
    acc = (pred == y).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    out = []
    for i in range(bins):
        m = (conf > edges[i]) & (conf <= edges[i + 1])
        out.append({"lo": edges[i], "hi": edges[i + 1], "count": int(m.sum()),
                    "conf": float(conf[m].mean()) if m.sum() else float("nan"),
                    "acc": float(acc[m].mean()) if m.sum() else float("nan")})
    return out


def nll(logits: np.ndarray, y: np.ndarray, T: float = 1.0) -> float:
    z = logits / T
    z = z - z.max(1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(1, keepdims=True))
    return float(-logp[np.arange(len(y)), y].mean())


def fit_temperature(val_logits: np.ndarray, val_y: np.ndarray) -> float:
    """One scalar T fitted on the *validation* split by minimising NLL (handout 4.6.1)."""
    from scipy.optimize import minimize_scalar
    r = minimize_scalar(lambda lt: nll(val_logits, val_y, np.exp(lt)),
                        bounds=(-3.0, 3.0), method="bounded", options={"xatol": 1e-6})
    return float(np.exp(r.x))


# --------------------------------------------------------------------------- selective


def risk_coverage(probs: np.ndarray, y: np.ndarray):
    """Error rate as a function of the covered fraction, most confident first."""
    conf, pred = probs.max(1), probs.argmax(1)
    wrong = (pred != y).astype(float)
    order = np.argsort(-conf, kind="stable")
    cum = np.cumsum(wrong[order])
    cov = np.arange(1, len(y) + 1) / len(y)
    return cov, cum / np.arange(1, len(y) + 1)


def coverage_at_error(probs, y, target: float = 0.10) -> float:
    cov, err = risk_coverage(probs, y)
    ok = np.where(err <= target)[0]
    return float(cov[ok[-1]]) if len(ok) else 0.0


# --------------------------------------------------------------------------- aggregation


def collect(tags=None, split: str = "test") -> dict:
    """Run the 9 (or the given) checkpoints and return arrays + metrics keyed by tag."""
    tags = tags or MAIN_TAGS
    arrays = D.load_arrays(D.find_data())
    out = {}
    for tag in tags:
        ckpt_path = RUNS / tag / "best.pt"
        if not ckpt_path.is_file():
            print(f"  [skip] {ckpt_path} not found")
            continue
        r = predict_ckpt(ckpt_path, split, arrays=arrays)
        out[tag] = r
        print(f"  {tag:12s} macro_f1 {metrics(r['probs'], r['y'])['macro_f1']:.4f}")
    return out


def mean_std(values: list[float]) -> tuple[float, float]:
    a = np.asarray(values, dtype=float)
    return float(a.mean()), float(a.std(ddof=0))

# --------------------------------------------------------------------------- plotting


def setup_mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.dpi": 130, "savefig.dpi": 160, "font.size": 9,
        "axes.grid": True, "grid.alpha": 0.25, "axes.spines.top": False,
        "axes.spines.right": False,
    })
    return plt


COLORS = {"mlp": "#4c72b0", "cnn": "#dd8452", "vit": "#55a868"}


def fig_reliability(cal: dict, out: Path) -> None:
    """Reliability diagrams: before vs. after temperature scaling, one panel per model."""
    plt = setup_mpl()
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharex=True, sharey=True)
    for ax, name in zip(axes, MODELS):
        tags = [t for t in cal if t.startswith(f"{name}_s")]
        if not tags:
            continue
        ax.plot([0, 1], [0, 1], "--", color="0.55", lw=1, label="perfect calibration")
        for variant, style in (("before", "-"), ("after", "--")):
            xs, accs = [], []
            for b in range(15):
                confs = [cal[t][variant]["bins"][b]["conf"] for t in tags
                         if cal[t][variant]["bins"][b]["count"] > 0]
                a = [cal[t][variant]["bins"][b]["acc"] for t in tags
                     if cal[t][variant]["bins"][b]["count"] > 0]
                if confs:
                    xs.append(float(np.mean(confs)))
                    accs.append(float(np.mean(a)))
            ax.plot(xs, accs, style, marker="o", ms=3.5, color=COLORS[name],
                    label=f"{variant}")
        e0 = np.mean([cal[t]["before"]["ece"] for t in tags])
        e1 = np.mean([cal[t]["after"]["ece"] for t in tags])
        ax.set_title(f"{MODEL_LABEL[name]}  ECE {e0:.3f} -> {e1:.3f}")
        ax.set_xlabel("confidence")
        if ax is axes[0]:
            ax.set_ylabel("empirical accuracy")
        ax.legend(loc="lower right", fontsize=7, frameon=False)
    fig.suptitle("Reliability diagrams, test split (15 equal-width bins, mean over 3 seeds)")
    fig.tight_layout()
    fig.savefig(out / "fig_reliability.png", bbox_inches="tight")
    plt.close(fig)


def fig_risk_coverage(curves: dict, out: Path) -> None:
    plt = setup_mpl()
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    for name in MODELS:
        tags = [t for t in curves if t.startswith(f"{name}_s")]
        if not tags:
            continue
        cov = np.linspace(0.02, 1.0, 200)
        errs = []
        for t in tags:
            c, e = np.asarray(curves[t]["cov"]), np.asarray(curves[t]["err"])
            errs.append(np.interp(cov, c, e))
        errs = np.asarray(errs)
        ax.plot(cov, errs.mean(0), color=COLORS[name],
                label=f"{MODEL_LABEL[name]} (mean of 3 seeds)")
        ax.fill_between(cov, errs.min(0), errs.max(0), color=COLORS[name], alpha=0.15, lw=0)
    ax.axhline(0.10, color="crimson", ls=":", lw=1.2)
    ax.text(0.02, 0.105, "target 10 % error", color="crimson", fontsize=7)
    ax.set_xlabel("coverage (fraction answered, most confident first)")
    ax.set_ylabel("error rate on the covered part")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 0.6)
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("Risk-coverage curves (selective prediction)")
    fig.tight_layout()
    fig.savefig(out / "fig_risk_coverage.png", bbox_inches="tight")
    plt.close(fig)


def fig_mel_scatter(mel: dict, main: dict, out: Path) -> None:
    """Is the better 7-class model also the better melanoma detector?  (handout 3.2)"""
    plt = setup_mpl()
    fig, ax = plt.subplots(figsize=(4.8, 3.8))
    for name in MODELS:
        ok = [t for t in mel if t.startswith(f"{name}_s")]
        if ok:
            xs = [main[t]["macro_f1"] for t in ok]
            ys = [mel[t]["auc"] for t in ok]
            ax.scatter(xs, ys, s=42, color=COLORS[name], label=MODEL_LABEL[name], zorder=3)
    ax.set_xlabel("7-class macro-F1")
    ax.set_ylabel("mel vs. rest AUC (same weights)")
    ax.set_title("Two tasks, one set of weights")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "fig_mel_vs_macro_f1.png", bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- stages


def _logits_path(tag: str) -> Path:
    return RUNS / tag / "logits.npz"


def stage_preds(tags=None, split: str = "test", batch_size: int = 256, device=None) -> dict:
    """CSV + metrics.json for every checkpoint; caches probabilities for later stages."""
    tags = tags or MAIN_TAGS
    device = device or torch.device("cpu")
    arrays = D.load_arrays(D.find_data())
    aggregate = {}
    for tag in tags:
        ckpt_path = RUNS / tag / "best.pt"
        if not ckpt_path.is_file():
            print(f"  [skip] {ckpt_path} not found")
            continue
        model, ckpt = load_ckpt(ckpt_path, device)
        mask = ckpt.get("input_mask", "none")
        vals = {}
        for sp in ("val", split):
            loader, y = eval_loader(arrays, sp, mask=mask, batch_size=batch_size)
            vals[sp] = infer(model, loader, device)
            vals[sp]["y"] = y
        res = vals[split]
        write_preds_csv(PREDS / f"{tag}.csv", res)
        np.savez_compressed(_logits_path(tag),
                            val_logits=vals["val"]["logits"], val_y=vals["val"]["y"],
                            test_logits=res["logits"], test_y=res["y"])
        m = metrics(res["probs"], res["y"])
        m.update({"model": ckpt["arch"]["name"], "seed": ckpt["seed"], "tag": tag,
                  "params": ckpt["params"], "best_epoch": ckpt["best_epoch"],
                  "val_macro_f1": ckpt["val_macro_f1"],
                  "throughput_img_s": res["n"] / res["seconds"],
                  "device": str(device), "batch_size": batch_size})
        aggregate[tag] = m
        print(f"  {tag:12s} acc {m['acc']:.4f}  macro_f1 {m['macro_f1']:.4f}  "
              f"auc {m['auc_ovr']:.4f}  ece {m['ece']:.4f}  "
              f"{m['throughput_img_s']:.0f} img/s")
    _write_json(RESULTS / "metrics.json", aggregate)
    _write_summary_table(aggregate)
    return aggregate


def _write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1)


def _write_summary_table(agg: dict) -> None:
    """results/table_main.md -- the 2.4-style table of this implementation."""
    keys = [("acc", "accuracy"), ("bacc", "balanced acc"), ("macro_f1", "macro-F1"),
            ("auc_ovr", "AUC (OvR)"), ("auc_mel", "AUC (mel)"), ("ece", "ECE")]
    lines = ["| model | " + " | ".join(lbl for _, lbl in keys) + " |",
             "|---" * (len(keys) + 1) + "|"]
    lines.append("| majority class | 0.669 | 0.143 | 0.115 | 0.500 | 0.500 | -- |")
    for name in MODELS:
        tags = [t for t in agg if t.startswith(f"{name}_s")]
        if not tags:
            continue
        cells = []
        for k, _ in keys:
            mu, sd = mean_std([agg[t][k] for t in tags])
            cells.append(f"{mu:.3f} ± {sd:.3f}")
        lines.append(f"| {MODEL_LABEL[name]} | " + " | ".join(cells) + " |")
    rec = ["| model | " + " | ".join(D.CLASSES) + " |", "|---" * (len(D.CLASSES) + 1) + "|"]
    for name in MODELS:
        tags = [t for t in agg if t.startswith(f"{name}_s")]
        if not tags:
            continue
        mu = np.mean([agg[t]["per_class_recall"] for t in tags], axis=0)
        rec.append(f"| {MODEL_LABEL[name]} | " + " | ".join(f"{v:.3f}" for v in mu) + " |")
    (RESULTS / "table_main.md").write_text("\n".join(lines) + "\n\n" + "\n".join(rec) + "\n",
                                           encoding="utf-8")


def stage_calibration(tags=None) -> dict:
    tags = tags or MAIN_TAGS
    out = {}
    for tag in tags:
        p = _logits_path(tag)
        if not p.is_file():
            print(f"  [skip] {p} not found (run --stage preds first)")
            continue
        z = np.load(p)
        vz, vy = z["val_logits"], z["val_y"]
        tz, ty = z["test_logits"], z["test_y"]
        T = fit_temperature(vz, vy)
        pv = F.softmax(torch.tensor(vz), 1).numpy()
        pt = F.softmax(torch.tensor(tz), 1).numpy()
        pT = F.softmax(torch.tensor(tz) / T, 1).numpy()
        out[tag] = {
            "temperature": T,
            "before": {"ece": ece(pt, ty), "nll": nll(tz, ty), "bins": reliability(pt, ty),
                       "acc": float((pt.argmax(1) == ty).mean()),
                       "mean_conf": float(pt.max(1).mean())},
            "after": {"ece": ece(pT, ty), "nll": nll(tz, ty, T), "bins": reliability(pT, ty),
                      "acc": float((pT.argmax(1) == ty).mean()),
                      "mean_conf": float(pT.max(1).mean())},
            "val_ece_before": ece(pv, vy),
        }
        b, a = out[tag]["before"], out[tag]["after"]
        print(f"  {tag:12s} T {T:.3f}  test ECE {b['ece']:.4f} -> {a['ece']:.4f}  "
              f"NLL {b['nll']:.4f} -> {a['nll']:.4f}  "
              f"conf {b['mean_conf']:.3f} vs acc {b['acc']:.3f}")
    _write_json(RESULTS / "calibration.json", out)
    if out:
        fig_reliability(out, FIG)
    return out


def stage_selective(tags=None) -> dict:
    tags = tags or MAIN_TAGS
    curves, summary = {}, {}
    for tag in tags:
        p = _logits_path(tag)
        if not p.is_file():
            continue
        z = np.load(p)
        probs = F.softmax(torch.tensor(z["test_logits"]), 1).numpy()
        ty = z["test_y"]
        cov, err = risk_coverage(probs, ty)
        keep = np.unique(np.linspace(0, len(cov) - 1, 400).astype(int))
        curves[tag] = {"cov": cov[keep].tolist(), "err": err[keep].tolist()}
        summary[tag] = {"coverage_at_10pct_error": coverage_at_error(probs, ty, 0.10),
                        "coverage_at_5pct_error": coverage_at_error(probs, ty, 0.05),
                        "acc_at_80pct_coverage": float(1 - err[int(0.8 * len(err)) - 1])}
        print(f"  {tag:12s} coverage@10%err {summary[tag]['coverage_at_10pct_error']:.3f}  "
              f"acc@80%cov {summary[tag]['acc_at_80pct_coverage']:.3f}")
    _write_json(RESULTS / "selective.json", {"curves": curves, "summary": summary})
    if curves:
        fig_risk_coverage(curves, FIG)
    return summary


def stage_mel(tags=None) -> dict:
    tags = tags or MAIN_TAGS
    out = {}
    for tag in tags:
        p = _logits_path(tag)
        if not p.is_file():
            continue
        z = np.load(p)
        vp = F.softmax(torch.tensor(z["val_logits"]), 1).numpy()
        tp = F.softmax(torch.tensor(z["test_logits"]), 1).numpy()
        vy, ty = z["val_y"], z["test_y"]
        # threshold picked on validation by Youden's J, then frozen for the test set
        ths = np.linspace(0.02, 0.98, 97)
        sens, spec = [], []
        for t in ths:
            m = vp[:, 4] >= t
            sens.append(float((m & (vy == 4)).sum() / max((vy == 4).sum(), 1)))
            spec.append(float(((~m) & (vy != 4)).sum() / max((vy != 4).sum(), 1)))
        best_t = float(ths[int(np.argmax(np.array(sens) + np.array(spec) - 1))])
        out[tag] = {"at_0.5": mel_binary(tp, ty, 0.5),
                    "at_val_youden": mel_binary(tp, ty, best_t),
                    "val_youden_threshold": best_t,
                    "macro_f1": metrics(tp, ty)["macro_f1"]}
        a, b = out[tag]["at_0.5"], out[tag]["at_val_youden"]
        print(f"  {tag:12s} mel AUC {a['auc']:.4f}  sens@0.5 {a['sensitivity']:.3f}  "
              f"spec@0.5 {a['specificity']:.3f} | sens@{best_t:.2f} {b['sensitivity']:.3f}  "
              f"spec {b['specificity']:.3f}")
    _write_json(RESULTS / "mel_binary.json", out)
    if out:
        main = {t: {"macro_f1": out[t]["macro_f1"]} for t in out}
        fig_mel_scatter({t: out[t]["at_0.5"] for t in out}, main, FIG)
    return out


def stage_checks(batch_sizes=(32, 256, 512), tags=("cnn_s0", "vit_s0")) -> dict:
    """The reproducibility contract of handout 4.6, verified rather than asserted."""
    device = torch.device("cpu")
    arrays = D.load_arrays(D.find_data())
    out = {}
    for tag in tags:
        ckpt_path = RUNS / tag / "best.pt"
        if not ckpt_path.is_file():
            continue
        model, ckpt = load_ckpt(ckpt_path, device)
        res, probs = {}, {}
        for bs in batch_sizes:
            loader, y = eval_loader(arrays, "test", mask=ckpt.get("input_mask", "none"),
                                    batch_size=bs)
            r = infer(model, loader, device)
            probs[bs] = r["probs"]
            res[f"batch_{bs}"] = {"row_sum_max_dev": float(np.abs(r["probs"].sum(1) - 1).max())}
        ref = probs[batch_sizes[0]]
        res["max_abs_diff_across_batch_sizes"] = float(
            max(np.abs(probs[b] - ref).max() for b in batch_sizes))
        res["pred_equal_across_batch_sizes"] = bool(all(
            (probs[b].argmax(1) == ref.argmax(1)).all() for b in batch_sizes))
        loader, y = eval_loader(arrays, "test", mask=ckpt.get("input_mask", "none"), batch_size=256)
        r1 = infer(model, loader, device)["probs"]
        r2 = infer(model, loader, device)["probs"]
        res["rerun_max_abs_diff"] = float(np.abs(r1 - r2).max())
        out[tag] = res
        print(f"  {tag}: batch-size max|dp| {res['max_abs_diff_across_batch_sizes']:.2e}  "
              f"rerun max|dp| {res['rerun_max_abs_diff']:.2e}")
    _write_json(RESULTS / "infer_checks.json", out)
    return out


# --------------------------------------------------------------------------- CLI


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default=None, help="single checkpoint -> one CSV")
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--out", default=None, help="CSV path for --ckpt mode")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--stage", default="all",
                    choices=["preds", "calibration", "selective", "mel", "checks", "all"])
    ap.add_argument("--tags", default=None,
                    help="comma separated run tags (default: the 9 main runs)")
    a = ap.parse_args(argv)

    torch.set_num_threads(8)
    device = torch.device("cpu")
    tags = a.tags.split(",") if a.tags else None

    if a.ckpt:                                     # single-checkpoint contract (4.6)
        res = predict_ckpt(a.ckpt, a.split, batch_size=a.batch_size, device=device)
        out = Path(a.out or (PREDS / f"{Path(a.ckpt).parent.name}_{a.split}.csv"))
        write_preds_csv(out, res)
        m = metrics(res["probs"], res["y"])
        m.update({"ckpt": str(a.ckpt), "split": a.split,
                  "throughput_img_s": res["n"] / res["seconds"], "device": str(device)})
        with open(out.with_suffix(".metrics.json"), "w") as f:
            json.dump(m, f, indent=1)
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v)
                          for k, v in m.items() if k != "confusion"}, indent=2))
        print(f"  -> {out}")
        return

    if a.stage in ("preds", "all"):
        stage_preds(tags)
    if a.stage in ("calibration", "all"):
        stage_calibration(tags)
    if a.stage in ("selective", "all"):
        stage_selective(tags)
    if a.stage in ("mel", "all"):
        stage_mel(tags)
    if a.stage in ("checks", "all"):
        stage_checks(tags=tags or ("cnn_s0", "vit_s0"))


if __name__ == "__main__":
    main()

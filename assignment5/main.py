"""main.py -- one entry point for the whole of Assignment 5.

    python main.py --stage all      # train -> infer -> explain -> ablations -> report
    python main.py --stage infer    # re-derive every table/figure from the checkpoints
    python main.py --stage train    # (re)train the 22 original checkpoints
    python main.py --stage report   # only the report tables and figures
    python main.py --stage replication  # refresh the per-seed checks, no training
    python main.py --stage ref-train --only ref_mlp_s1  # separate reference run

`--stage all` regenerates the original experiments and their report figures/tables;
the independent reference-loader experiment is opt-in. Training runs are launched one at a time through train.py so
that the protocol lives in exactly one place; with 8 threads and no loader workers a
40-epoch run takes ~12 min on this machine.  Existing checkpoints
are reused unless --force is given.
The optional reference-loader runs are kept separate from the original 22 runs.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

import data as D
import infer as I
from models import n_params

BASE = Path(__file__).resolve().parent
RUNS, FIG, RESULTS, PREDS, LOGS = (BASE / "runs", BASE / "figures", BASE / "results",
                                   BASE / "preds", BASE / "logs")
MODELS = ("mlp", "cnn", "vit")
MODEL_LABEL = {"mlp": "MLP", "cnn": "CNN", "vit": "ViT"}

#: reference numbers transcribed from handout section 2.4 (mean +- sd over seeds 0/1/2)
REFERENCE = {
    "mlp": {"params": 0.671, "acc": (0.747, 0.002), "bacc": (0.408, 0.013),
            "macro_f1": (0.449, 0.011), "auc_ovr": (0.917, 0.004),
            "auc_mel": (0.863, 0.002), "ece": (0.076, 0.004),
            "recall": [0.340, 0.518, 0.480, 0.127, 0.318, 0.876, 0.481]},
    "cnn": {"params": 0.647, "acc": (0.775, 0.007), "bacc": (0.562, 0.013),
            "macro_f1": (0.576, 0.018), "auc_ovr": (0.942, 0.002),
            "auc_mel": (0.886, 0.001), "ece": (0.076, 0.001),
            "recall": [0.426, 0.582, 0.524, 0.310, 0.501, 0.894, 0.793]},
    "vit": {"params": 0.544, "acc": (0.778, 0.004), "bacc": (0.542, 0.008),
            "macro_f1": (0.555, 0.009), "auc_ovr": (0.934, None),
            "auc_mel": (0.891, 0.002), "ece": (0.068, 0.004),
            "recall": [0.430, 0.569, 0.530, 0.183, 0.498, 0.897, 0.781]},
    "majority": {"acc": 0.669, "bacc": 0.143, "macro_f1": 0.115, "auc_ovr": 0.500,
                 "auc_mel": 0.500},
}
TOLERANCE = 0.015

#: every training run of the assignment: (tag, model, seed, extra CLI args)
TRAIN_PLAN = ([("mlp_s0", "mlp", 0, ()), ("mlp_s1", "mlp", 1, ()), ("mlp_s2", "mlp", 2, ()),
               ("cnn_s0", "cnn", 0, ()), ("cnn_s1", "cnn", 1, ()), ("cnn_s2", "cnn", 2, ()),
               ("vit_s0", "vit", 0, ()), ("vit_s1", "vit", 1, ()), ("vit_s2", "vit", 2, ())]
              + [("mlp_wide_s0", "mlp", 0, ("--hidden", "512"))                    # 4.2
                 , ("vit_nopos_s0", "vit", 0, ("--zero-pos-embed",))               # 4.8.2
                 , ("cnn_border_s0", "cnn", 0, ("--mask", "border"))               # 4.8.3
                 , ("cnn_center_s0", "cnn", 0, ("--mask", "center"))]              # 4.8.3
              + [(f"curve_{m}_f{int(f*100)}", m, 0, ("--frac", str(f)))            # 4.8.1
                 for m in MODELS for f in (0.10, 0.25, 0.50)])

# Optional reference-loader diagnostics. These are never part of TRAIN_PLAN,
# original main results, ablations, or --stage all.
REFERENCE_TRAIN_PLAN = [
    (f"ref_{model}_s{seed}", model, seed, ("--reference-loader", "--cpu"))
    for model, seed in (("mlp", 1), ("cnn", 2), ("vit", 1), ("cnn", 0),
                        ("mlp", 0), ("mlp", 2), ("cnn", 1), ("vit", 0), ("vit", 2))]


# --------------------------------------------------------------------------- helpers


def mean_std(vals: list[float]) -> tuple[float, float]:
    a = np.asarray([v for v in vals if v is not None], dtype=float)
    if len(a) == 0:
        return float("nan"), float("nan")
    # baseline_scores.json uses population standard deviation over seeds 0/1/2.
    return float(a.mean()), float(a.std(ddof=0))


def load_json(p: Path, default=None):
    if not p.is_file():
        return default
    with open(p) as f:
        return json.load(f)


def _tag_metrics(tag: str) -> dict | None:
    return load_json(RUNS / tag / "metrics.json")


def model_seed_metrics(model: str) -> list[dict]:
    """The three seeds of a model, as metrics.json dicts.

    Values recomputed by ``infer.py`` from the CSV predictions win over the ones
    ``train.py`` wrote at the end of training: the report's numbers must come from
    the inference pipeline (handout 4.6), not from a training-context shortcut.
    """
    agg = load_json(RESULTS / "metrics.json", {}) or {}
    out = []
    for s in range(3):
        tag = f"{model}_s{s}"
        m = _tag_metrics(tag)
        if m is None:
            continue
        a = agg.get(tag)
        if a:
            m = {**m, **{k: v for k, v in a.items() if k not in ("tag", "model", "seed")}}
        out.append(m)
    return out


def load_reference_scores() -> dict:
    """Read the official per-seed scores, not the rounded means in the handout."""
    path = D.find_data().with_name("baseline_scores.json")
    if not path.is_file():
        raise FileNotFoundError(f"Official per-seed reference scores are required: {path}")
    reference = load_json(path)
    for model in MODELS:
        for seed in range(3):
            row = reference[model]["seeds"][str(seed)]
            if not all(np.isfinite(float(row[key])) for key in ("macro_f1", "acc")):
                raise ValueError(f"Invalid reference for {model} seed {seed}: {path}")
    return reference


def reference_protocol_error(metrics: dict) -> str | None:
    """Exclude smoke tests, ablations and non-reference loaders from the verdict."""
    expected = {"reference_loader": True, "epochs": 40, "num_workers": 4,
                "persistent_workers": False, "prefetch_factor": 2,
                "pin_memory_train": True, "pin_memory_val": False,
                "pin_memory_test": False, "batch_size": 128, "eval_batch_size": 256,
                "drop_last_train": True, "lr": 0.001, "weight_decay": 0.05,
                "label_smoothing": 0.1, "warmup_epochs": 3, "optimizer": "AdamW"}
    protocol = metrics.get("protocol", {})
    for key, value in expected.items():
        if protocol.get(key) != value:
            return f"{key}: expected {value!r}, found {protocol.get(key)!r}"
    if (metrics.get("train_fraction") != 1.0 or metrics.get("input_mask") != "none"
            or metrics.get("pos_embed_frozen") is not False):
        return "not an unmodified full-data main run"
    return None


def check_replication(prefix: str = "", reference: dict | None = None) -> list[dict]:
    """One verdict per matching model and seed; absent results are PENDING."""
    reference = load_reference_scores() if reference is None else reference
    rows = []
    for model in MODELS:
        original = {m["seed"]: m for m in model_seed_metrics(model)} if not prefix else {}
        for seed in range(3):
            tag = f"{prefix}{model}_s{seed}"
            ref = reference[model]["seeds"][str(seed)]
            actual = _tag_metrics(tag) if prefix else original.get(seed)
            row = {"tag": tag, "model": model, "seed": seed,
                   "reference_f1": ref["macro_f1"], "reference_acc": ref["acc"]}
            if actual is None:
                row["status"] = "PENDING"
            else:
                error = None
                if actual.get("model") != model or actual.get("seed") != seed:
                    error = "model or seed mismatch"
                elif prefix:
                    error = reference_protocol_error(actual)
                    if not error and actual.get("params") != reference[model]["params"]:
                        error = "model parameter count differs from the reference"
                    if not error and not (RUNS / tag / "best.pt").is_file():
                        error = "checkpoint missing"
                if error:
                    row.update(status="INVALID", reason=error)
                else:
                    f1 = float(actual["macro_f1"])
                    acc = float(actual["acc"])
                    if not np.isfinite([f1, acc]).all():
                        row.update(status="INVALID", reason="non-finite metric")
                    else:
                        df, da = f1 - ref["macro_f1"], acc - ref["acc"]
                        f1_ok = abs(df) <= TOLERANCE + 1e-12
                        acc_ok = abs(da) <= TOLERANCE + 1e-12
                        row.update(macro_f1=f1, acc=acc, delta_f1=df, delta_acc=da,
                                   f1_pass=f1_ok, acc_pass=acc_ok,
                                   status="PASS" if f1_ok and acc_ok else "FAIL")
            rows.append(row)
    return rows


def replication_summary(rows: list[dict]) -> dict:
    verdicts = {}
    for model in MODELS:
        group = [r for r in rows if r["model"] == model]
        passed = sum(r["status"] == "PASS" for r in group)
        tested = sum(r["status"] in ("PASS", "FAIL") for r in group)
        status = ("INVALID" if any(r["status"] == "INVALID" for r in group) else
                  "FAIL" if any(r["status"] == "FAIL" for r in group) else
                  "PASS" if passed == 3 else "PENDING")
        verdicts[model] = {"status": status, "passed": passed, "tested": tested,
                           "pass": passed == 3}
    return verdicts


def write_replication_tables() -> tuple[str, dict]:
    """Generate both tables and sync the explicitly marked report section."""
    reference = load_reference_scores()
    original = check_replication(reference=reference)
    supplement = check_replication("ref_", reference)
    summaries = {}
    L = ["### 主实验（原始 0-worker 协议）的逐种子核对", "",
         "以原始 9 次主实验为正式结果；参考值来自课程 `baseline_scores.json` 对应的模型和种子。两项绝对偏差均不超过 0.015 才通过；每个模型必须 3/3 通过。",
         "`PENDING` 表示尚无结果；`INVALID` 表示结果或配置不符合要求。", ""]
    for title, key, rows in (("原始主实验（`<model>_s<seed>`）", "original", original),):
        summaries[key] = replication_summary(rows)
        tested = [r for r in rows if r["status"] in ("PASS", "FAIL")]
        L += [f"#### {title}", ""]
        for model in MODELS:
            L += [f"**{MODEL_LABEL[model]}**", "",
                  "| seed | macro-F1 | reference F1 | ΔF1 | accuracy | reference acc | Δacc | status |",
                  "|---|---|---|---|---|---|---|---|"]
            invalid_notes = []
            for r in (x for x in rows if x["model"] == model):
                if r["status"] in ("PASS", "FAIL"):
                    L.append(f"| {r['seed']} | {r['macro_f1']:.4f} | {r['reference_f1']:.4f} | "
                             f"{r['delta_f1']:+.4f} | {r['acc']:.4f} | {r['reference_acc']:.4f} | "
                             f"{r['delta_acc']:+.4f} | {r['status']} |")
                else:
                    L.append(f"| {r['seed']} | — | {r['reference_f1']:.4f} | — | — | "
                             f"{r['reference_acc']:.4f} | — | {r['status']} |")
                    if r['status'] == 'INVALID':
                        invalid_notes.append(f"- {r['tag']}: {r['reason']}")
            v = summaries[key][model]
            L += ["", f"判定：**{v['status']}**（{v['passed']}/3 通过，{v['tested']}/3 已核对）。", ""]
            if invalid_notes:
                L += invalid_notes + [""]
        f1_pass = sum(r["f1_pass"] for r in tested)
        acc_pass = sum(r["acc_pass"] for r in tested)
        L += [f"**汇总：** Macro-F1 {f1_pass}/9 通过；Accuracy {acc_pass}/9 通过；"
              f"{len(tested)}/9 已核对。", ""]
    # Preserve all nine statuses in the JSON; present only actual diagnostic attempts
    # in the report, so unrun optional arms cannot be mistaken for missing main runs.
    summaries["reference_loader"] = replication_summary(supplement)
    attempted = [r for r in supplement if r["status"] != "PENDING"]
    tested = [r for r in attempted if r["status"] in ("PASS", "FAIL")]
    L += ["#### 独立诊断对照（4 worker，非主实验）", "",
          "此处仅记录实际尝试的参考 DataLoader 对照，检验 loader 差异是否能解释偏差。不替换任何原始主实验种子，也不纳入主实验均值、标准差或消融比较。", ""]
    if attempted:
        L += ["| run | macro-F1 | reference F1 | ΔF1 | accuracy | reference acc | Δacc | status |",
              "|---|---|---|---|---|---|---|---|"]
        invalid_notes = []
        for r in attempted:
            if r["status"] in ("PASS", "FAIL"):
                L.append(f"| `{r['tag']}` | {r['macro_f1']:.4f} | {r['reference_f1']:.4f} | "
                         f"{r['delta_f1']:+.4f} | {r['acc']:.4f} | {r['reference_acc']:.4f} | "
                         f"{r['delta_acc']:+.4f} | {r['status']} |")
            else:
                L.append(f"| `{r['tag']}` | — | {r['reference_f1']:.4f} | — | — | "
                         f"{r['reference_acc']:.4f} | — | INVALID |")
                invalid_notes.append(f"- {r['tag']}: {r['reason']}")
        L += [""] + invalid_notes + ([""] if invalid_notes else [])
    else:
        L += ["尚无已运行的诊断实验。", ""]
    L += [f"诊断覆盖：{len(tested)} 组已核对，{9 - len(attempted)} 组未运行；未运行的可选对照不计为通过，也不改变原始 9 组的判定。"
          "完整状态保存在 `results/replication_check.json`。", ""]
    body = "\n".join(L).rstrip() + "\n"
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "replication_check.md").write_text(body, encoding="utf-8")
    (RESULTS / "replication_check.json").write_text(
        json.dumps({"tolerance": TOLERANCE, "original": original,
                    "reference_loader": supplement, "verdicts": summaries},
                   ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    report_path = BASE / "report.md"
    start, end = "<!-- REPLICATION_TABLES_BEGIN -->", "<!-- REPLICATION_TABLES_END -->"
    if report_path.is_file():
        report_text = report_path.read_text(encoding="utf-8")
        if report_text.count(start) == report_text.count(end) == 1:
            before, tail = report_text.split(start, 1)
            _, after = tail.split(end, 1)
            updated = before + start + "\n\n" + body + "\n" + end + after
            if updated != report_text:
                report_path.write_text(updated, encoding="utf-8")
    return body, summaries


# --------------------------------------------------------------------------- train


def train_all(force: bool = False, only: list[str] | None = None,
              plan=None, threads: int = 8) -> None:
    LOGS.mkdir(parents=True, exist_ok=True)
    plan = TRAIN_PLAN if plan is None else plan
    if only:
        unknown = set(only) - {tag for tag, *_ in plan}
        if unknown:
            raise ValueError(f"Unknown run tag(s): {', '.join(sorted(unknown))}")
        plan = [run for run in plan if run[0] in only]
    t0 = time.time()
    for i, (tag, model, seed, extra) in enumerate(plan, 1):
        ckpt = RUNS / tag / "best.pt"
        if ckpt.is_file() and not force:
            m = _tag_metrics(tag)
            if m is None:
                raise RuntimeError(f"{tag}: checkpoint has no metrics.json; inspect it before using --force")
            if tag.startswith("ref_"):
                error = reference_protocol_error(m)
                if error:
                    raise RuntimeError(f"{tag}: {error}; inspect it before using --force")
            print(f"[{i}/{len(plan)}] {tag}: exists, skip")
            continue
        cmd = [sys.executable, "-u", "train.py", "--model", model, "--seed", str(seed),
               "--tag", tag, "--threads", str(threads), *extra]
        log = LOGS / f"{tag}.stdout.log"
        print(f"[{i}/{len(plan)}] {tag}: {' '.join(cmd[2:])}  -> {log.name}",
              flush=True)
        with open(log, "w") as f:
            subprocess.run(cmd, cwd=BASE, stdout=f, stderr=subprocess.STDOUT, check=True)
        m = _tag_metrics(tag)
        if m is None:
            raise RuntimeError(f"{tag} produced no metrics.json (see {log})")
        else:
            print(f"    acc {m['acc']:.4f}  macro-F1 {m['macro_f1']:.4f}  "
                  f"({m['seconds']/60:.1f} min)", flush=True)
    print(f"training finished in {(time.time() - t0) / 60:.1f} min", flush=True)


# --------------------------------------------------------------------------- infer


def infer_all(threads: int = 8) -> None:
    torch.set_num_threads(threads)
    I.stage_preds()
    I.stage_calibration()
    I.stage_selective()
    I.stage_mel()
    I.stage_checks()


# --------------------------------------------------------------------------- report


def fig_samples(arrays: dict) -> None:
    """Report section 2: three training images per class."""
    plt = I.setup_mpl()
    fig, axes = plt.subplots(7, 3, figsize=(3.1, 7.4))
    rng = np.random.RandomState(0)
    for c in range(D.N_CLASSES):
        idx = np.where(arrays["train_y"] == c)[0]
        pick = rng.choice(idx, size=3, replace=False)
        for j, k in enumerate(pick):
            ax = axes[c, j]
            ax.imshow(E_denorm(arrays["train_x"][k]), interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            if j == 0:
                ax.set_ylabel(f"{c} {D.CLASSES[c]}\n(n={len(idx)})", fontsize=7)
    fig.suptitle("DermaMNIST 28x28: three training images per class", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "fig_samples.png", bbox_inches="tight")
    plt.close(fig)


def E_denorm(img: np.ndarray) -> np.ndarray:
    return np.clip(img.astype(np.float32) / 255.0, 0, 1)


def fig_training() -> None:
    plt = I.setup_mpl()
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.3))
    for model in MODELS:
        m = _tag_metrics(f"{model}_s0")
        if m is None:
            continue
        rows = [r.split(",") for r in (RUNS / f"{model}_s0" / "log.csv").read_text()
                .splitlines()[1:] if r.strip()]
        ep = [int(r[0]) for r in rows]
        loss = [float(r[1]) for r in rows]
        f1 = [float(r[3]) for r in rows]
        axes[0].plot(ep, loss, color=I.COLORS[model], label=MODEL_LABEL[model])
        axes[1].plot(ep, f1, color=I.COLORS[model], label=MODEL_LABEL[model])
    axes[0].set_xlabel("epoch"); axes[0].set_ylabel("training loss")
    axes[1].set_xlabel("epoch"); axes[1].set_ylabel("validation macro-F1")
    axes[0].set_title("3-epoch warmup + cosine decay, AdamW, label smoothing 0.1")
    axes[1].set_title("model selection criterion (best epoch kept)")
    for ax in axes:
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "fig_training.png", bbox_inches="tight")
    plt.close(fig)


def fig_confusion() -> None:
    plt = I.setup_mpl()
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.7))
    for ax, model in zip(axes, MODELS):
        ms = model_seed_metrics(model)
        if not ms:
            continue
        cm = np.mean([np.asarray(m["confusion"], float).reshape(7, 7) for m in ms], axis=0)
        cm = cm / np.clip(cm.sum(1, keepdims=True), 1e-9, None)
        im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(7)); ax.set_yticks(range(7))
        ax.set_xticklabels(D.CLASSES, rotation=45, fontsize=7)
        ax.set_yticklabels(D.CLASSES, fontsize=7)
        ax.set_xlabel("predicted"); ax.set_ylabel("true")
        ax.set_title(f"{MODEL_LABEL[model]}  (row-normalised, mean of 3 seeds)")
        ax.grid(False)
        for i in range(7):
            for j in range(7):
                ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=5.5,
                        color="white" if cm[i, j] > 0.55 else "black")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    fig.tight_layout()
    fig.savefig(FIG / "fig_confusion.png", bbox_inches="tight")
    plt.close(fig)


def fig_perclass() -> None:
    plt = I.setup_mpl()
    fig, ax = plt.subplots(figsize=(8.2, 3.4))
    x = np.arange(7)
    w = 0.26
    for k, model in enumerate(MODELS):
        ms = model_seed_metrics(model)
        if not ms:
            continue
        rec = np.mean([m["per_class_recall"] for m in ms], axis=0)
        sd = np.std([m["per_class_recall"] for m in ms], axis=0)
        ref_f1 = REFERENCE[model]["macro_f1"][0]
        ax.bar(x + (k - 1) * w, rec, w, yerr=sd, capsize=2, color=I.COLORS[model],
               label=f"{MODEL_LABEL[model]} (reference {ref_f1:.3f} macro-F1)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{c}" for c in D.CLASSES])
    ax.set_ylabel("per-class recall")
    ax.set_title("Where the models fail: recall per class, test split (mean ± sd of 3 seeds)")
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "fig_perclass_recall.png", bbox_inches="tight")
    plt.close(fig)


def write_tables() -> dict:
    """results/report_tables.md -- every table quoted in report.md."""
    agg = load_json(RESULTS / "metrics.json", {}) or {}
    cal = load_json(RESULTS / "calibration.json", {}) or {}
    sel = load_json(RESULTS / "selective.json", {}) or {}
    mel = load_json(RESULTS / "mel_binary.json", {}) or {}
    abl = load_json(RESULTS / "ablations.json", {}) or {}
    L: list[str] = []
    rep: dict = {}

    # ---------------------------------------------------------------- replication
    block, verdicts = write_replication_tables()
    L += ["## 3. Replication check against handout sections 2.4 and 2.5", "", block, ""]

    # ---------------------------------------------------------------- main table
    L += ["## 4. Main results, test split, mean ± sd over seeds 0/1/2", "",
          "| model | params | accuracy | balanced acc | macro-F1 | AUC (OvR) | AUC (mel) "
          "| ECE |", "|---|---|---|---|---|---|---|---|"]
    for model in MODELS:
        ms = model_seed_metrics(model)
        if not ms:
            continue
        cells = []
        for k in ("acc", "bacc", "macro_f1", "auc_ovr", "auc_mel", "ece"):
            mu, sd = mean_std([m[k] for m in ms])
            cells.append(f"{mu:.3f} ± {sd:.3f}")
        L.append(f"| {MODEL_LABEL[model]} | {ms[0]['params']/1e6:.3f}M | "
                 + " | ".join(cells) + " |")
    L.append(f"| majority class | -- | {REFERENCE['majority']['acc']:.3f} | "
             f"{REFERENCE['majority']['bacc']:.3f} | {REFERENCE['majority']['macro_f1']:.3f} "
             f"| {REFERENCE['majority']['auc_ovr']:.3f} | {REFERENCE['majority']['auc_mel']:.3f} | -- |")
    L += ["", "Reference (handout 2.4): MLP 0.449, CNN 0.576, ViT 0.555 macro-F1; "
          "AUC (OvR) 0.917 / 0.942 / 0.934.", ""]

    # ---------------------------------------------------------------- per class
    L += ["### Per-class scores (mean of 3 seeds)", "",
          "`per_class_recall` here is the true recall (diagonal / row sum).  The reference "
          "implementation of 2.4 fills that key with `f1_score(average=None)` -- i.e. per-class "
          "**F1** -- so the replication comparison below uses F1, and both are reported.", "",
          "| model | " + " | ".join(D.CLASSES) + " |", "|---" * 8 + "|"]
    for model in MODELS:
        ms = model_seed_metrics(model)
        if not ms:
            continue
        mu_r = np.mean([m["per_class_recall"] for m in ms], axis=0)
        mu_f = np.mean([m["per_class_f1"] for m in ms], axis=0)
        L.append(f"| {MODEL_LABEL[model]} recall | " + " | ".join(f"{v:.3f}" for v in mu_r)
                 + " |")
        L.append(f"| {MODEL_LABEL[model]} F1 | " + " | ".join(f"{v:.3f}" for v in mu_f)
                 + " |")
    for model in MODELS:
        L.append(f"| ref {MODEL_LABEL[model]} (F1) | " + " | ".join(
            f"{v:.3f}" for v in REFERENCE[model]["recall"]) + " |")
    L.append("")

    # ---------------------------------------------------------------- ablations
    if abl:
        ds = abl.get("data_scaling", {})
        L += ["### 4.8.1 Data-scaling curves (macro-F1, seed 0)", "",
              "| model | 10 % | 25 % | 50 % | 100 % |", "|---|---|---|---|---|"]
        for m in MODELS:
            L.append(f"| {m.upper()} | " + " | ".join(
                "--" if v is None else f"{v:.3f}" for v in ds.get("macro_f1", {}).get(m, []))
                + " |")
        for c in ds.get("crossings", []):
            L.append(f"\n- {c['pair']} crosses between {c['between'][0]:.0%} and "
                     f"{c['between'][1]:.0%} of the training data "
                     f"(gap {c['gap_before']:+.3f} -> {c['gap_after']:+.3f}).")
        L.append("")
        pe = abl.get("pos_embed", {})
        L += ["### 4.8.2 Positional-encoding ablation (ViT, seed 0)", ""]
        if pe.get("base") and pe.get("ablated"):
            L += ["| | macro-F1 | accuracy | balanced acc | AUC | ECE |",
                  "|---|---|---|---|---|---|",
                  f"| with pos-embed | {pe['base']['macro_f1']:.3f} | {pe['base']['acc']:.3f} | "
                  f"{pe['base']['bacc']:.3f} | {pe['base']['auc_ovr']:.3f} | "
                  f"{pe['base']['ece']:.3f} |",
                  f"| pos-embed = 0 | {pe['ablated']['macro_f1']:.3f} | "
                  f"{pe['ablated']['acc']:.3f} | {pe['ablated']['bacc']:.3f} | "
                  f"{pe['ablated']['auc_ovr']:.3f} | {pe['ablated']['ece']:.3f} |",
                  f"| Δ | {pe['delta_macro_f1']:+.3f} | {pe['delta_acc']:+.3f} | | | |"]
        st = pe.get("rollout_structure")
        if st:
            L += ["", f"Rollout-grid statistics over all n={st['n']} test images:", "",
                  "| map | normalised entropy (0 = one cell, 1 = uniform) | total variation |",
                  "|---|---|---|",
                  f"| with pos-embed | {st['with_pos_embed']['entropy_mean']:.3f} ± "
                  f"{st['with_pos_embed']['entropy_sd']:.3f} | "
                  f"{st['with_pos_embed']['tv_mean']:.3f} ± {st['with_pos_embed']['tv_sd']:.3f} |",
                  f"| pos-embed = 0 | {st['zeroed_pos_embed']['entropy_mean']:.3f} ± "
                  f"{st['zeroed_pos_embed']['entropy_sd']:.3f} | "
                  f"{st['zeroed_pos_embed']['tv_mean']:.3f} ± "
                  f"{st['zeroed_pos_embed']['tv_sd']:.3f} |",
                  f"| ratio | {st['entropy_ratio_zeroed_over_base']:.2f}x | "
                  f"{st['tv_ratio_zeroed_over_base']:.2f}x |"]
        L.append("")
        mp = abl.get("mask_probe", {})
        if mp.get("arms"):
            L += ["### 4.8.3 Input-masking probe (CNN, seed 0)", "",
                  "| arm | macro-F1 | accuracy | balanced acc | AUC | mel recall |",
                  "|---|---|---|---|---|---|"]
            for arm, v in mp["arms"].items():
                L.append(f"| {arm} | {v['macro_f1']:.3f} | {v['acc']:.3f} | {v['bacc']:.3f} | "
                         f"{v['auc_ovr']:.3f} | {v['per_class_recall'][4]:.3f} |")
            L.append(f"| majority class | {REFERENCE['majority']['macro_f1']:.3f} | "
                     f"{REFERENCE['majority']['acc']:.3f} | {REFERENCE['majority']['bacc']:.3f} "
                     f"| 0.500 | -- |")
            L.append("")

    # ---------------------------------------------------------------- calibration
    if cal:
        L += ["### 4.6.1 Calibration before/after temperature scaling (test split)", "",
              "| run | T | ECE before | ECE after | NLL before | NLL after | "
              "mean conf vs accuracy |", "|---|---|---|---|---|---|---|"]
        for tag in sorted(cal):
            b, a = cal[tag]["before"], cal[tag]["after"]
            L.append(f"| {tag} | {cal[tag]['temperature']:.3f} | {b['ece']:.4f} | "
                     f"{a['ece']:.4f} | {b['nll']:.4f} | {a['nll']:.4f} | "
                     f"{b['mean_conf']:.3f} vs {b['acc']:.3f} |")
        for model in MODELS:
            tags = [t for t in cal if t.startswith(f"{model}_s")]
            if tags:
                L.append(f"| **{MODEL_LABEL[model]} mean** | "
                         f"{np.mean([cal[t]['temperature'] for t in tags]):.3f} | "
                         f"{np.mean([cal[t]['before']['ece'] for t in tags]):.4f} | "
                         f"{np.mean([cal[t]['after']['ece'] for t in tags]):.4f} | "
                         f"{np.mean([cal[t]['before']['nll'] for t in tags]):.4f} | "
                         f"{np.mean([cal[t]['after']['nll'] for t in tags]):.4f} | |")
        L.append("")

    # ---------------------------------------------------------------- selective
    if sel:
        summ = sel.get("summary", {})
        L += ["### 4.6.2 Selective prediction", "",
              "| run | coverage at ≤10 % error | coverage at ≤5 % error | "
              "accuracy at 80 % coverage |", "|---|---|---|---|"]
        for tag in sorted(summ):
            s = summ[tag]
            L.append(f"| {tag} | {s['coverage_at_10pct_error']:.3f} | "
                     f"{s['coverage_at_5pct_error']:.3f} | "
                     f"{s['acc_at_80pct_coverage']:.3f} |")
        for model in MODELS:
            tags = [t for t in summ if t.startswith(f"{model}_s")]
            if tags:
                L.append(f"| **{MODEL_LABEL[model]} mean** | " + " | ".join(
                    f"{np.mean([summ[t][k] for t in tags]):.3f}" for k in
                    ("coverage_at_10pct_error", "coverage_at_5pct_error",
                     "acc_at_80pct_coverage")) + " |")
        L.append("")

    # ---------------------------------------------------------------- melanoma
    if mel:
        L += ["### 3.2 Derived task: melanoma vs. the rest (same weights)", "",
              "| run | 7-class macro-F1 | mel AUC | sens @0.5 | spec @0.5 | "
              "sens @val-Youden | spec @val-Youden | threshold |", "|---|---|---|---|---|---|---|---|"]
        for tag in sorted(mel):
            v = mel[tag]
            a, b = v["at_0.5"], v["at_val_youden"]
            L.append(f"| {tag} | {v['macro_f1']:.3f} | {a['auc']:.3f} | "
                     f"{a['sensitivity']:.3f} | {a['specificity']:.3f} | "
                     f"{b['sensitivity']:.3f} | {b['specificity']:.3f} | "
                     f"{v['val_youden_threshold']:.2f} |")
        L.append("")

    # ---------------------------------------------------------------- throughput
    L += ["### Compute budget", "", "| run | params | s / epoch | total min | device | "
          "throughput (img/s) |", "|---|---|---|---|---|---|"]
    for model in MODELS:
        ms = model_seed_metrics(model)
        if not ms:
            continue
        s = mean_std([m["seconds"] / 40.0 for m in ms])[0]
        L.append(f"| {MODEL_LABEL[model]} seed 0 | {ms[0]['params']/1e6:.3f}M | "
                 f"{s:.1f} | {ms[0]['seconds']/60:.1f} | {ms[0].get('device', 'cpu')} | "
                 f"{ms[0].get('throughput_img_s', float('nan')):.0f} |")
    L.append("")

    text = "\n".join(L) + "\n"
    (RESULTS / "report_tables.md").write_text(text, encoding="utf-8")
    rep["verdicts"] = verdicts
    rep["n_runs"] = sum((RUNS / tag / "metrics.json").is_file() for tag, *_ in TRAIN_PLAN)
    rep["n_reference_runs"] = sum((RUNS / tag / "metrics.json").is_file()
                                  for tag, *_ in REFERENCE_TRAIN_PLAN)
    return rep


def n_params_from(model: str) -> float:
    ms = model_seed_metrics(model)
    if ms:
        return ms[0]["params"] / 1e6
    return {"mlp": 0.671, "cnn": 0.647, "vit": 0.544}[model]


def report(arrays: dict | None = None) -> dict:
    FIG.mkdir(parents=True, exist_ok=True)
    arrays = arrays or D.load_arrays(D.find_data())
    fig_samples(arrays)
    fig_training()
    fig_confusion()
    fig_perclass()
    rep = write_tables()
    print(f"  figures -> {FIG}")
    print(f"  tables  -> {RESULTS / 'report_tables.md'}")
    print_replication_summary(rep["verdicts"])
    return rep


def print_replication_summary(verdicts: dict) -> None:
    print("Original 0-worker main experiment:")
    for model, v in verdicts["original"].items():
        print(f"  {model}: {v['status']} ({v['passed']}/3 passed; {v['tested']}/3 checked)")
    print("Optional 4-worker diagnostics (excluded from main results):")
    diagnostics = verdicts["reference_loader"]
    for model, v in diagnostics.items():
        if v['tested'] or v['status'] == 'INVALID':
            print(f"  {model}: {v['status']} ({v['tested']} checked, {v['passed']} passed)")
    print(f"  Total diagnostic runs checked: {sum(v['tested'] for v in diagnostics.values())}/9; "
          "unrun optional diagnostics do not change the main verdicts.")



# --------------------------------------------------------------------------- CLI


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", default="all",
                    choices=["all", "train", "infer", "explain", "ablations", "report",
                             "replication", "ref-train"])
    ap.add_argument("--force", action="store_true", help="retrain even if checkpoints exist")
    ap.add_argument("--only", default=None, help="comma separated run tags to train")
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    only = a.only.split(",") if a.only else None

    if a.stage in ("all", "train"):
        train_all(force=a.force, only=only, threads=a.threads)
    if a.stage == "ref-train":
        train_all(force=a.force, only=only, plan=REFERENCE_TRAIN_PLAN, threads=a.threads)
    if a.stage in ("replication", "ref-train"):
        print_replication_summary(write_tables()["verdicts"])
    if a.stage in ("all", "infer"):
        infer_all(threads=a.threads)
    if a.stage in ("all", "explain"):
        import explain
        explain.main([])
    if a.stage in ("all", "ablations"):
        import ablations
        ablations.main()
    if a.stage in ("all", "report", "infer"):
        report()


if __name__ == "__main__":
    main()

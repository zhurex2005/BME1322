"""ablations.py -- the three mandatory ablations of section 4.8.

1. Data-scaling curves: nested 10 / 25 / 50 / 100 % subsets of the *training* split,
   three models, seed 0, macro-F1 as a function of the training-set fraction.
   (The 100 % point is the ordinary seed-0 run, so it is not retrained.)
2. Positional-encoding ablation: ViT with pos_embed zeroed and frozen, retrained
   identically.  Besides the macro-F1 delta it asks whether the rollout map decays
   into noise when the token order is no longer identifiable -- measured as the
   normalised entropy and total variation of the 7x7 target grid over *all* 2005
   test images.
3. Input-masking probes: two CNNs trained on corrupted inputs (centre zeroed /
   frame zeroed).  If the border-only net still beats the majority baseline the
   pipeline is exploiting background leakage, which changes how every heat map of
   Part E has to be read.

Writes figures/fig_data_scaling.png, figures/fig_pos_embed.png,
figures/fig_mask_probe.png and results/ablations.{json,md}.

    python ablations.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

import data as D
import explain as E
from infer import COLORS, load_ckpt

BASE = Path(__file__).resolve().parent
RUNS, FIG, RESULTS = BASE / "runs", BASE / "figures", BASE / "results"
MAJORITY = {"acc": 0.669, "macro_f1": 0.115, "bacc": 0.143}
FRACTIONS = (0.10, 0.25, 0.50, 1.00)
MODELS = ("mlp", "cnn", "vit")


def read_metrics(tag: str) -> dict | None:
    p = RUNS / tag / "metrics.json"
    if not p.is_file():
        return None
    with open(p) as f:
        return json.load(f)


def read_curve(tag: str) -> tuple[np.ndarray, np.ndarray] | None:
    p = RUNS / tag / "log.csv"
    if not p.is_file():
        return None
    rows = [r.strip().split(",") for r in p.read_text().splitlines()[1:] if r.strip()]
    ep = np.array([int(r[0]) for r in rows])
    f1 = np.array([float(r[3]) for r in rows])
    return ep, f1


def _tag_for(model: str, frac: float) -> str:
    if frac >= 0.999:
        return f"{model}_s0"
    return f"curve_{model}_f{int(round(frac * 100))}"


# --------------------------------------------------------------------------- 4.8.1


def data_scaling() -> dict:
    pts = {}
    for model in MODELS:
        row = []
        for frac in FRACTIONS:
            m = read_metrics(_tag_for(model, frac))
            row.append(None if m is None else m["macro_f1"])
        pts[model] = row
    out = {"fractions": list(FRACTIONS), "macro_f1": pts,
           "params": {m: (read_metrics(_tag_for(m, 1.0)) or {}).get("params") for m in MODELS}}
    # where do the curves cross?
    crosses = []
    for a, b in (("mlp", "cnn"), ("mlp", "vit"), ("cnn", "vit")):
        gap = [None if (x is None or y is None) else y - x for x, y in zip(pts[a], pts[b])]
        out[f"gap_{b}_minus_{a}"] = gap
        for i in range(1, len(gap)):
            if gap[i - 1] is not None and gap[i] is not None and gap[i - 1] * gap[i] < 0:
                crosses.append({"pair": f"{a} vs {b}", "between": [FRACTIONS[i - 1],
                                                                   FRACTIONS[i]],
                                "gap_before": gap[i - 1], "gap_after": gap[i]})
    out["crossings"] = crosses
    if all(v is not None for m in pts for v in pts[m]):
        _plot_data_scaling(pts)
    return out


def _plot_data_scaling(pts: dict) -> None:
    plt = E.setup_mpl()
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    for model in MODELS:
        y = pts[model]
        ax.plot([f * 100 for f in FRACTIONS], y, marker="o", ms=4.5,
                color=COLORS[model], label=model.upper())
    ax.axhline(MAJORITY["macro_f1"], color="0.5", ls=":", lw=1,
               label="majority class (0.115)")
    ax.set_xscale("log")
    ax.set_xticks([10, 25, 50, 100])
    ax.set_xticklabels(["10 %", "25 %", "50 %", "100 %"])
    ax.set_xlabel("training-set fraction (nested subsets)")
    ax.set_ylabel("test macro-F1")
    ax.set_title("Data-scaling curves, seed 0")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "fig_data_scaling.png", bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- 4.8.2


def _grid_stats(grid: np.ndarray) -> dict:
    """Shape statistics of one 7x7 attribution map.

    The map is first put on the scale the figures actually show (per-image min-max
    to [0, 1]), because the raw rollout values all sit near 1/50 -- the rollout row
    sums to one over 50 tokens -- so their own entropy is near 1 for every image and
    says nothing about how focal the picture looks.
    """
    g = np.asarray(grid, dtype=np.float64)
    disp = (g - g.min()) / (g.max() - g.min() + 1e-12)
    p = disp / (disp.sum() + 1e-12)
    ent = -(p * np.log(p + 1e-12)).sum() / np.log(p.size)      # in [0, 1]
    top5 = float(np.sort(disp.ravel())[-5:].sum() / (disp.sum() + 1e-12))
    tv = (np.abs(np.diff(disp, axis=0)).sum() + np.abs(np.diff(disp, axis=1)).sum())
    tv = tv / ((disp.shape[0] - 1) * disp.shape[1] + disp.shape[0] * (disp.shape[1] - 1))
    return {"entropy": float(ent), "tv": float(tv), "top5": top5}


def rollout_grids(tag: str, arrays: dict, device, limit: int | None = None) -> dict:
    model, ckpt = load_ckpt(RUNS / tag / "best.pt", device)
    x = torch.from_numpy(arrays["test_x"][:limit]).permute(0, 3, 1, 2).float() / 255.0
    x = (x - torch.tensor(D.MEAN).view(1, 3, 1, 1)) / torch.tensor(D.STD).view(1, 3, 1, 1)
    grids = []
    for i in range(0, len(x), 128):
        grids.extend(E.upsample_normalised(E.rollout_map(model, x[i:i + 128]))[1])
    return {"grids": np.asarray(grids), "model": model, "ckpt": ckpt}


def pos_embed(arrays: dict, device) -> dict:
    base = read_metrics("vit_s0")
    abl = read_metrics("vit_nopos_s0")
    out = {"base": None if base is None else {k: base[k] for k in
                                              ("macro_f1", "acc", "bacc", "auc_ovr", "ece",
                                               "params")},
           "ablated": None if abl is None else {k: abl[k] for k in
                                                ("macro_f1", "acc", "bacc", "auc_ovr", "ece",
                                                 "params")}}
    if base and abl:
        out["delta_macro_f1"] = abl["macro_f1"] - base["macro_f1"]
        out["delta_acc"] = abl["acc"] - base["acc"]
    stats = {}
    base_tag, abl_tag = "vit_s0", "vit_nopos_s0"
    if (RUNS / abl_tag / "best.pt").is_file():
        gb = rollout_grids(base_tag, arrays, device)["grids"]
        ga = rollout_grids(abl_tag, arrays, device)["grids"]
        for name, g in (("with_pos_embed", gb), ("zeroed_pos_embed", ga)):
            s = [_grid_stats(x) for x in g]
            stats[name] = {"entropy_mean": float(np.mean([x["entropy"] for x in s])),
                           "entropy_sd": float(np.std([x["entropy"] for x in s])),
                           "tv_mean": float(np.mean([x["tv"] for x in s])),
                           "tv_sd": float(np.std([x["tv"] for x in s])),
                           "top5_mean": float(np.mean([x["top5"] for x in s])),
                           "top5_sd": float(np.std([x["top5"] for x in s]))}
        stats["entropy_ratio_zeroed_over_base"] = (stats["zeroed_pos_embed"]["entropy_mean"]
                                                   / stats["with_pos_embed"]["entropy_mean"])
        stats["tv_ratio_zeroed_over_base"] = (stats["zeroed_pos_embed"]["tv_mean"]
                                              / stats["with_pos_embed"]["tv_mean"])
        stats["top5_ratio_zeroed_over_base"] = (stats["zeroed_pos_embed"]["top5_mean"]
                                                / stats["with_pos_embed"]["top5_mean"])
        stats["n"] = int(len(gb))
        out["rollout_structure"] = stats
        _plot_pos_embed(arrays, device, gb, ga)
    return out


def _plot_pos_embed(arrays: dict, device, gb: np.ndarray, ga: np.ndarray) -> None:
    ids = _selected_indices()[:6] or list(range(6))
    plt = E.setup_mpl()
    n = len(ids)
    fig, axes = plt.subplots(n, 3, figsize=(5.4, 1.45 * n + 0.6))
    axes = np.atleast_2d(axes)
    for i, idx in enumerate(ids):
        axes[i, 0].imshow(E._denorm(arrays["test_x"][idx]), interpolation="nearest")
        axes[i, 1].imshow(gb[idx], cmap="jet", vmin=0, vmax=1, interpolation="nearest")
        axes[i, 2].imshow(ga[idx], cmap="jet", vmin=0, vmax=1, interpolation="nearest")
        axes[i, 0].set_ylabel(f"true {D.CLASSES[arrays['test_y'][idx]]}", fontsize=7)
        for j in range(3):
            axes[i, j].set_xticks([]); axes[i, j].set_yticks([])
    axes[0, 0].set_title("input", fontsize=8)
    axes[0, 1].set_title("rollout, pos-embed", fontsize=8)
    axes[0, 2].set_title("rollout, pos-embed = 0", fontsize=8)
    fig.suptitle("Same six test images, ViT with and without positional information",
                 fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "fig_pos_embed.png", bbox_inches="tight")
    plt.close(fig)


def _selected_indices() -> list[int]:
    p = RESULTS / "explain_cases.json"
    if not p.is_file():
        return []
    with open(p) as f:
        rep = json.load(f)
    seen, out = set(), []
    for c in rep.get("cases", []):
        if c["model"] == "vit" and c["test_index"] not in seen:
            seen.add(c["test_index"])
            out.append(c["test_index"])
    return out


# --------------------------------------------------------------------------- 4.8.3


def mask_probe() -> dict:
    tags = {"control": "cnn_s0", "border_only": "cnn_border_s0", "centre_only": "cnn_center_s0"}
    out = {"majority_baseline": MAJORITY, "arms": {}}
    for arm, tag in tags.items():
        m = read_metrics(tag)
        if m is None:
            continue
        out["arms"][arm] = {k: m[k] for k in ("macro_f1", "acc", "bacc", "auc_ovr",
                                              "per_class_recall")}
    if len(out["arms"]) == 3:
        c = out["arms"]["control"]["macro_f1"]
        out["delta_border"] = out["arms"]["border_only"]["macro_f1"] - c
        out["delta_centre"] = out["arms"]["centre_only"]["macro_f1"] - c
        out["border_beats_majority"] = bool(out["arms"]["border_only"]["acc"]
                                            > MAJORITY["acc"])
        _plot_mask_probe(out)
    return out


def _plot_mask_probe(out: dict) -> None:
    plt = E.setup_mpl()
    arms = ["control", "border_only", "centre_only"]
    labels = ["complete\ninput", "frame only\n(centre = 0)", "centre only\n(frame = 0)"]
    vals = [out["arms"][a]["macro_f1"] for a in arms]
    accs = [out["arms"][a]["acc"] for a in arms]
    x = np.arange(len(arms))
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    ax.bar(x - 0.19, vals, 0.36, label="macro-F1", color="#4c72b0")
    ax.bar(x + 0.19, accs, 0.36, label="accuracy", color="#dd8452")
    ax.axhline(MAJORITY["macro_f1"], color="#4c72b0", ls=":", lw=1)
    ax.axhline(MAJORITY["acc"], color="#dd8452", ls=":", lw=1)
    ax.text(len(arms) - 1.05, MAJORITY["acc"] + 0.012, "majority-class level",
            fontsize=7, ha="center")
    for xi, v, a in zip(x, vals, accs):
        ax.text(xi - 0.19, v + 0.01, f"{v:.3f}", ha="center", fontsize=7)
        ax.text(xi + 0.19, a + 0.01, f"{a:.3f}", ha="center", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylim(0, 0.9)
    ax.set_ylabel("test set, CNN seed 0")
    ax.set_title("Input-masking probe: what survives when half the image is destroyed?")
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper center",
              bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    fig.savefig(FIG / "fig_mask_probe.png", bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- main


def main(arrays: dict | None = None, device=None) -> dict:
    device = device or torch.device("cpu")
    arrays = arrays or D.load_arrays(D.find_data())
    FIG.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = {"data_scaling": data_scaling(),
           "pos_embed": pos_embed(arrays, device),
           "mask_probe": mask_probe()}
    with open(RESULTS / "ablations.json", "w") as f:
        json.dump(out, f, indent=1)
    _write_md(out)
    _print_summary(out)
    return out


def _write_md(out: dict) -> None:
    ds = out["data_scaling"]
    lines = ["## 4.8.1 Data-scaling curves (macro-F1, seed 0, nested subsets)", "",
             "| model | 10 % | 25 % | 50 % | 100 % |", "|---|---|---|---|---|"]
    for m in MODELS:
        row = ds["macro_f1"][m]
        lines.append(f"| {m.upper()} | " + " | ".join(
            "--" if v is None else f"{v:.3f}" for v in row) + " |")
    if ds.get("crossings"):
        for c in ds["crossings"]:
            lines.append(f"\n- {c['pair']} crosses between {c['between'][0]:.0%} and "
                         f"{c['between'][1]:.0%} of the data "
                         f"(gap {c['gap_before']:+.3f} -> {c['gap_after']:+.3f}).")
    else:
        lines.append("\n- no crossing between 10 % and 100 % in this run.")
    pe = out["pos_embed"]
    lines += ["", "## 4.8.2 Positional-encoding ablation (ViT, seed 0)", ""]
    if pe.get("base") and pe.get("ablated"):
        lines += ["| | macro-F1 | accuracy | balanced acc | AUC | ECE |",
                  "|---|---|---|---|---|---|",
                  f"| with pos-embed | {pe['base']['macro_f1']:.3f} | {pe['base']['acc']:.3f} | "
                  f"{pe['base']['bacc']:.3f} | {pe['base']['auc_ovr']:.3f} | "
                  f"{pe['base']['ece']:.3f} |",
                  f"| pos-embed = 0 | {pe['ablated']['macro_f1']:.3f} | "
                  f"{pe['ablated']['acc']:.3f} | {pe['ablated']['bacc']:.3f} | "
                  f"{pe['ablated']['auc_ovr']:.3f} | {pe['ablated']['ece']:.3f} |",
                  f"| delta | {pe['delta_macro_f1']:+.3f} | {pe['delta_acc']:+.3f} | | | |"]
    st = pe.get("rollout_structure")
    if st:
        lines += ["", f"Rollout grid statistics over n={st['n']} test images "
                  "(normalised entropy in [0,1], higher = flatter; TV = mean absolute "
                  "difference between neighbouring cells / range):", "",
                  "| map | entropy | TV |", "|---|---|---|",
                  f"| with pos-embed | {st['with_pos_embed']['entropy_mean']:.3f} ± "
                  f"{st['with_pos_embed']['entropy_sd']:.3f} | "
                  f"{st['with_pos_embed']['tv_mean']:.3f} ± "
                  f"{st['with_pos_embed']['tv_sd']:.3f} |",
                  f"| zeroed pos-embed | {st['zeroed_pos_embed']['entropy_mean']:.3f} ± "
                  f"{st['zeroed_pos_embed']['entropy_sd']:.3f} | "
                  f"{st['zeroed_pos_embed']['tv_mean']:.3f} ± "
                  f"{st['zeroed_pos_embed']['tv_sd']:.3f} |",
                  f"| ratio | {st['entropy_ratio_zeroed_over_base']:.2f}x | "
                  f"{st['tv_ratio_zeroed_over_base']:.2f}x |"]
    mp = out["mask_probe"]
    lines += ["", "## 4.8.3 Input-masking probe (CNN, seed 0)", "",
              "| arm | macro-F1 | accuracy | balanced acc | AUC | mel recall |",
              "|---|---|---|---|---|---|"]
    for arm, v in mp["arms"].items():
        lines.append(f"| {arm} | {v['macro_f1']:.3f} | {v['acc']:.3f} | {v['bacc']:.3f} | "
                     f"{v['auc_ovr']:.3f} | {v['per_class_recall'][4]:.3f} |")
    lines.append(f"| majority class | {MAJORITY['macro_f1']:.3f} | {MAJORITY['acc']:.3f} | "
                 f"{MAJORITY['bacc']:.3f} | 0.500 | -- |")
    (RESULTS / "ablations.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _print_summary(out: dict) -> None:
    print("4.8.1 macro-F1 by training fraction")
    for m in MODELS:
        print(f"  {m:4s} " + "  ".join("--" if v is None else f"{v:.3f}"
                                       for v in out["data_scaling"]["macro_f1"][m]))
    pe = out["pos_embed"]
    if pe.get("base") and pe.get("ablated"):
        print(f"4.8.2 pos-embed delta macro-F1 {pe['delta_macro_f1']:+.3f}")
    if pe.get("rollout_structure"):
        st = pe["rollout_structure"]
        print(f"      entropy {st['with_pos_embed']['entropy_mean']:.3f} -> "
              f"{st['zeroed_pos_embed']['entropy_mean']:.3f}, TV "
              f"{st['with_pos_embed']['tv_mean']:.3f} -> "
              f"{st['zeroed_pos_embed']['tv_mean']:.3f}")
    for arm, v in out["mask_probe"]["arms"].items():
        print(f"4.8.3 {arm:12s} macro-F1 {v['macro_f1']:.3f}  acc {v['acc']:.3f}")


if __name__ == "__main__":
    torch.set_num_threads(8)
    main()

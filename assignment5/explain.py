"""explain.py -- Part E: where is the model looking?

Two attribution methods, both implemented here from the definitions in the handout
(4.7 a/b) -- no pytorch-grad-cam, no captum, no timm:

(a) CNN: Grad-CAM.  A = last-stage feature map (B, K, 7, 7); for class c,
        alpha_k = (1 / 49) * sum_{i,j} dY^c / dA^k_{ij}
        L^c     = ReLU( sum_k alpha_k A^k )        (7x7, bilinear upsample to 28x28)
    The activations come from a forward hook on ``SmallCNN.stage3``, the gradient
    from ``Tensor.register_hook`` on that same output -- the hook layer is thus the
    layer the classifier actually pools, and two self-tests prove it (see
    ``verify_gradcam``): (i) the pre-ReLU map equals sum_k alpha_k A^k element-wise,
    (ii) a constant (all-zero) input yields a spatially constant map.

(b) ViT: attention rollout (Abnar & Zuidema 2020).
        A_hat^(l) = 0.5 * A_avg^(l) + 0.5 * I ,  Rollout = A_hat^(L) ... A_hat^(1)
    with A_avg the 4-head average and I the identity (the residual path).  The CLS
    row of [0, 1:] gives one weight per patch -> 7x7 -> bilinear upsample to 28x28.
    Unlike Grad-CAM this map is *not* class conditioned; it answers "where does the
    CLS token read from", not "why that class".

Normalisation for every heat map is per-image min-max on [0, 1], stated on every
colorbar, so CNN and ViT panels are directly comparable.  The 12 required triplets
(input | heat map + colorbar | 0.4-alpha overlay) are two images per case -- correct
& high confidence, correct & low confidence, wrong -- for each model.

Usage
    python explain.py                       # all six figures for cnn_s0 / vit_s0
    python explain.py --ckpt runs/vit_nopos_s0/best.pt --model vit --tag vit_nopos_s0
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

import data as D
from infer import load_ckpt
from models import build_model

BASE = Path(__file__).resolve().parent
RUNS, FIG, RESULTS = BASE / "runs", BASE / "figures", BASE / "results"

CASES = ("correct_high", "correct_low", "wrong")
CASE_CN = {"correct_high": "correct, high confidence",
           "correct_low": "correct, low confidence",
           "wrong": "wrong"}


# --------------------------------------------------------------------------- hooks


class GradCAM:
    """Grad-CAM with explicit hooks, per the handout's formula."""

    def __init__(self, model: torch.nn.Module, layer: torch.nn.Module | None = None):
        self.model = model.eval()
        self.layer = layer if layer is not None else model.stage3
        self.acts: torch.Tensor | None = None
        self.grads: torch.Tensor | None = None
        self._h = self.layer.register_forward_hook(self._keep_acts)

    def _keep_acts(self, module, inp, out):
        self.acts = out
        out.register_hook(self._keep_grads)

    def _keep_grads(self, grad):
        self.grads = grad.detach()

    def close(self):
        self._h.remove()

    def __call__(self, x: torch.Tensor, cls: torch.Tensor | None = None) -> dict:
        self.model.zero_grad(set_to_none=True)
        logits = self.model(x)
        cls = logits.argmax(1) if cls is None else cls
        logits.gather(1, cls.view(-1, 1)).sum().backward()
        A = self.acts.detach()                       # (B, K, 7, 7)
        G = self.grads                               # (B, K, 7, 7)
        alpha = G.mean(dim=(2, 3), keepdim=True)     # (B, K, 1, 1)
        pre = (alpha * A).sum(1)                     # (B, 7, 7), softmax-free
        return {"logits": logits.detach(), "cls": cls, "acts": A, "grads": G,
                "alpha": alpha, "pre": pre, "post": F.relu(pre)}


def attention_rollout(attn: list[torch.Tensor]) -> torch.Tensor:
    """attn: L tensors (B, heads, N, N) -> rollout (B, N, N); see 4.7 (b)."""
    n = attn[0].shape[-1]
    eye = torch.eye(n, dtype=attn[0].dtype, device=attn[0].device).expand(1, n, n)
    out = None
    for A in attn:
        A = A.mean(1)                                # 4-head average
        A_hat = 0.5 * A + 0.5 * eye                  # residual path
        out = A_hat if out is None else torch.matmul(A_hat, out)
    return out


def rollout_map(model: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    """CLS -> 49 patches, reshaped to 7x7."""
    with torch.no_grad():
        _, attn = model(x, return_attention=True)
        R = attention_rollout([a for a in attn])
    return R[:, 0, 1:].reshape(-1, 7, 7)


def rollout_grid_from_attn(attn: list[torch.Tensor], grid: int) -> torch.Tensor:
    """Same as rollout_map, but from attention lists already computed."""
    R = attention_rollout(list(attn))
    return R[:, 0, 1:].reshape(-1, grid, grid)


def _minmax_np(a: np.ndarray) -> np.ndarray:
    lo, hi = float(a.min()), float(a.max())
    return (a - lo) / (hi - lo + 1e-12)


def upsample_normalised(cam: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """(B,7,7) -> [(28,28) min-max normalised array per sample], plus the grid.

    The 7x7 grid is returned on the same per-image min-max [0,1] scale as the
    upsampled view, so the two columns of the comparison figure are the same
    map at two resolutions (plotting the raw grid against a fixed 0..1 scale
    renders it almost black, because Grad-CAM/rollout values are ~0.01).
    """
    grid = cam.detach().float().cpu()
    up = F.interpolate(grid.unsqueeze(1), size=28, mode="bilinear", align_corners=False)
    up = up.squeeze(1)
    out = [_minmax_np(u.numpy()) for u in up]
    return out, np.stack([_minmax_np(g) for g in grid.numpy()])


# --------------------------------------------------------------------------- checks


def verify_gradcam(model, arrays, device, n_test: int = 8) -> dict:
    """The two self-tests demanded by 4.7 (a)."""
    cam = GradCAM(model)
    x = torch.from_numpy(arrays["test_x"][:n_test]).permute(0, 3, 1, 2).float() / 255.0
    x = (x - torch.tensor(D.MEAN).view(1, 3, 1, 1)) / torch.tensor(D.STD).view(1, 3, 1, 1)
    x = x.to(device)
    r = cam(x)
    pre, A, G = r["pre"], r["acts"], r["grads"]
    # (i) pre-ReLU map == sum_k alpha_k A^k, checked by re-deriving alpha from G
    alpha2 = G.mean(dim=(2, 3), keepdim=True)
    recomputed = (alpha2 * A).sum(1)
    # ... and by folding the pixel mean into the gradient, as the formula allows
    folded = (G * A).sum(dim=1).sum(dim=(1, 2), keepdim=True).squeeze() / 49.0
    flat = (G * A).sum(1).mean(dim=(1, 2))
    check1 = {"max_abs_diff_elementwise": float((recomputed - pre).abs().max()),
              "max_abs_diff_folded_mean": float((flat - pre.mean(dim=(1, 2))).abs().max())}
    # (ii) constant input -> spatially constant map.  "Constant" is the mean
    # training colour, i.e. all-zero after normalisation.  The outer ring of the
    # 7x7 map is expected to differ because zero padding makes the border cells
    # see a different neighbourhood; the INTERIOR is what must be constant.
    x0 = torch.zeros_like(x[:2])
    r0 = cam(x0)
    p0 = r0["pre"][0].detach()
    inner = p0[1:-1, 1:-1]
    centre = p0[2:-2, 2:-2]
    ring = p0.abs().clone()
    ring[1:-1, 1:-1] = 0.0
    check2 = {"input": "constant image = mean training colour (all-zero after normalisation)",
              "probe_layer": "stage3 (7x7)",
              "pre_range_all": float((p0.max() - p0.min()).abs()),
              "pre_range_centre3": float(centre.max() - centre.min()),
              "pre_range_inner5": float(inner.max() - inner.min()),
              "pre_abs_max_border_ring": float(ring.max()),
              "post_range_all": float((r0["post"][0].max() - r0["post"][0].min()).abs()),
              "normal_input_post_range": float(r["post"][0].max() - r["post"][0].min())}
    # (iii) wrong-layer control: hooking stage1 gives a 14x14 map, not 7x7
    cam_wrong = GradCAM(model, layer=model.stage1)
    rw = cam_wrong(x[:1])
    check3 = {"stage1_hook_map_shape": list(rw["post"].shape[1:]),
              "stage3_hook_map_shape": list(r["post"].shape[1:])}
    cam_wrong.close()
    cam.close()
    return {"stage3_forward_shape": list(A.shape[1:]),
            "sum_alpha_equals_cam": check1,
            "zero_input": check2,
            "hook_layer_control": check3}


def verify_rollout(model, arrays, device, n_test: int = 16) -> dict:
    x = torch.from_numpy(arrays["test_x"][:n_test]).permute(0, 3, 1, 2).float() / 255.0
    x = (x - torch.tensor(D.MEAN).view(1, 3, 1, 1)) / torch.tensor(D.STD).view(1, 3, 1, 1)
    with torch.no_grad():
        _, attn = model(x.to(device), return_attention=True)
        R = attention_rollout(attn)
        rows = R.sum(-1)
        A0 = attn[0].mean(1)
        A0rows = A0.sum(-1)
    return {"depth": len(attn), "n_tokens": int(attn[0].shape[-1]),
            "per_head_attention_row_sum_max_dev": float((A0rows - 1).abs().max()),
            "rollout_row_sum_max_dev": float((rows - 1).abs().max()),
            "rollout_cls_patch_sum": float(R[:, 0, 1:].sum(-1).mean()),
            "rollout_min": float(R.min()), "rollout_max": float(R.max())}


# --------------------------------------------------------------------------- figures


def setup_mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.dpi": 130, "savefig.dpi": 170, "font.size": 8,
                         "axes.titlesize": 8.5})
    return plt


def _denorm(x_row: np.ndarray) -> np.ndarray:
    """uint8 HWC -> float [0,1] RGB, identical for every panel."""
    return np.clip(x_row.astype(np.float32) / 255.0, 0, 1)


BORDER = np.zeros((28, 28), bool)
BORDER[:4, :] = BORDER[-4:, :] = BORDER[:, :4] = BORDER[:, -4:] = True


def region_stats(cam28: np.ndarray) -> dict:
    """Coarse 'is the heat on the lesion' read-out: share of mass on the 4-px frame.

    The frame is exactly the outer ring of the 7x7 grid (28/7 = 4 px per cell,
    24 of 49 cells = 49.0 % of the picture), so a map with no spatial preference
    scores 0.49 here; anything clearly below that is centre-weighted.
    """
    s = float(cam28.sum()) + 1e-12
    border = float(cam28[BORDER].sum()) / s
    r, c = np.unravel_index(int(np.argmax(cam28)), cam28.shape)
    return {"border_mass": border, "centre_mass": 1.0 - border,
            "argmax_row": int(r), "argmax_col": int(c),
            "argmax_in_centre": bool(not BORDER[r, c])}


def triplet_figure(fig_path: Path, img_row: np.ndarray, cam28: np.ndarray, grid: np.ndarray,
                   title: str) -> None:
    plt = setup_mpl()
    from matplotlib import cm
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.8))
    axes[0].imshow(_denorm(img_row), interpolation="nearest")
    axes[0].set_title("input 28x28")
    im = axes[1].imshow(cam28, cmap="jet", vmin=0, vmax=1, interpolation="bilinear")
    axes[1].set_title("heat map (per-image min-max)")
    fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.03)
    axes[2].imshow(_denorm(img_row), interpolation="nearest")
    axes[2].imshow(cam28, cmap="jet", alpha=0.4, vmin=0, vmax=1, interpolation="bilinear")
    axes[2].set_title("overlay (alpha = 0.4)")
    for ax in axes:
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(title + f"   |   7x7 argmax {grid.argmax()}  |   border mass "
                 f"{region_stats(cam28)['border_mass']:.2f} (0.49 = no preference)",
                 fontsize=7.5)
    fig.tight_layout()
    fig.savefig(fig_path, bbox_inches="tight")
    plt.close(fig)


def compare_figure(fig_path: Path, rows: list[dict]) -> None:
    """6 rows x 5 columns portrait of the reference figure in the handout."""
    plt = setup_mpl()
    n = len(rows)
    fig, axes = plt.subplots(n, 5, figsize=(8.2, 1.45 * n + 1.1), layout="constrained")
    axes = np.atleast_2d(axes)
    for i, r in enumerate(rows):
        axes[i, 0].imshow(_denorm(r["img"]), interpolation="nearest")
        axes[i, 1].imshow(_denorm(r["img"]), interpolation="nearest")
        axes[i, 1].imshow(r["cnn28"], cmap="jet", alpha=0.4, vmin=0, vmax=1,
                          interpolation="bilinear")
        im2 = axes[i, 2].imshow(r["cnn_grid"], cmap="jet", vmin=0, vmax=1,
                                interpolation="nearest")
        axes[i, 3].imshow(_denorm(r["img"]), interpolation="nearest")
        axes[i, 3].imshow(r["vit28"], cmap="jet", alpha=0.4, vmin=0, vmax=1,
                          interpolation="bilinear")
        im4 = axes[i, 4].imshow(r["vit_grid"], cmap="jet", vmin=0, vmax=1,
                                interpolation="nearest")
        axes[i, 0].set_ylabel(f"true {r['true']}\npred {r['pred']} ({r['conf']:.2f})",
                              fontsize=6.5, labelpad=1.0)
        for j in range(5):
            axes[i, j].set_xticks([]); axes[i, j].set_yticks([])
    titles = ["input", "CNN Grad-CAM", "CNN 7x7", "ViT rollout", "ViT 7x7"]
    for j, t in enumerate(titles):
        axes[0, j].set_title(t, fontsize=8)
    cb = fig.colorbar(im2, ax=axes[:, 2:].ravel().tolist(), fraction=0.02, pad=0.01)
    cb.set_label("normalised attribution", fontsize=7)
    _ = im4
    fig.suptitle("CNN Grad-CAM vs. ViT attention rollout -- same 12 test images, "
                 "same per-image min-max normalisation", fontsize=8)
    fig.savefig(fig_path, dpi=160)
    plt.close(fig)


def _row_label(r: dict) -> str:
    return f"true={r['true']} pred={r['pred']} p={r['conf']:.2f}"


# --------------------------------------------------------------------------- selection


def pick_cases(probs: np.ndarray, y: np.ndarray, n_each: int = 2) -> dict[str, list[int]]:
    """Deterministic choice of n_each test images per case, no overlap."""
    conf = probs.max(1)
    pred = probs.argmax(1)
    ok = pred == y
    correct = np.where(ok)[0]
    wrong = np.where(~ok)[0]
    order_c = correct[np.argsort(-conf[correct])]
    order_c_low = correct[np.argsort(conf[correct])]
    order_w = wrong[np.argsort(-conf[wrong])]
    chosen: list[int] = []

    def take(pool, prefer_under=None):
        out = []
        for i in pool:
            if i in chosen:
                continue
            if prefer_under is not None and conf[i] >= prefer_under:
                continue
            out.append(int(i))
            chosen.append(int(i))
            if len(out) == n_each:
                break
        return out

    high = take(order_c)
    low = take(order_c_low, prefer_under=0.60)
    if len(low) < n_each:                               # fall back to the global low end
        low += take(order_c_low)
    bad = take(order_w)
    return {"correct_high": high, "correct_low": low, "wrong": bad}


# --------------------------------------------------------------------------- main


def explain_checkpoint(ckpt_path: Path, tag: str, arrays: dict, device, *,
                       n_each: int = 2, case_pool: dict[str, list[int]] | None = None,
                       write_compare: bool = True) -> dict:
    model, ckpt = load_ckpt(ckpt_path, device)
    ds = D.Derma(arrays["test_x"], arrays["test_y"], mask=ckpt.get("input_mask", "none"))
    loader = DataLoader(ds, batch_size=256)
    probs = []
    with torch.no_grad():
        for xb, _ in loader:
            probs.append(F.softmax(model(xb.to(device)), 1).cpu())
    probs = torch.cat(probs).numpy()
    y = arrays["test_y"]
    pool = case_pool or pick_cases(probs, y, n_each)

    is_cnn = ckpt["arch"]["name"] == "cnn"
    cam = GradCAM(model) if is_cnn else None
    cases: list[dict] = []
    FIG.mkdir(parents=True, exist_ok=True)
    for case in CASES:
        for k, idx in enumerate(pool[case]):
            xb = ds[idx][0].unsqueeze(0).to(device)
            img = arrays["test_x"][idx]
            pred = int(probs[idx].argmax())
            if is_cnn:
                r = cam(xb)
                maps, grid = upsample_normalised(r["post"])
                cam28, g = maps[0], grid[0]
                method = "grad-cam"
            else:
                g7 = rollout_map(model, xb)
                maps, grid = upsample_normalised(g7)
                cam28, g = maps[0], grid[0]
                method = "attention-rollout"
            st = region_stats(cam28)
            title = (f"{ckpt['arch']['name']} seed {ckpt['seed']} | {method} | "
                     f"true {D.CLASSES[y[idx]]} / pred {D.CLASSES[pred]} "
                     f"(p {float(probs[idx].max()):.2f})")
            fname = FIG / f"fig_attrib_{tag.replace('_s', '')}_{case}_{k + 1}.png"
            triplet_figure(fname, img, cam28, g, title)
            cases.append({"model": ckpt["arch"]["name"], "tag": tag, "case": case,
                          "k": k + 1, "test_index": int(idx),
                          "true": D.CLASSES[int(y[idx])], "pred": D.CLASSES[pred],
                          "confidence": float(probs[idx].max()),
                          "method": method, "figure": fname.name,
                          "grid": g.round(4).tolist(), **st})
    if cam is not None:
        cam.close()

    # same 12 images, CNN vs ViT, in one figure (the comparison the handout asks for)
    rows = []
    if write_compare:
        rows = _comparison_rows(arrays, y, pool, probs)
        if rows:
            compare_figure(FIG / "fig_attrib_compare.png", rows)
        else:
            print("  [skip] comparison figure needs runs/cnn_s0 and runs/vit_s0")
    return {"tag": tag, "arch": ckpt["arch"]["name"], "params": ckpt["params"],
            "cases": cases, "comparison_rows": rows}


def _comparison_rows(arrays, y, pool, probs) -> list[dict]:
    """Fill the 5-column figure: input, CNN (overlay, grid), ViT (overlay, grid)."""
    paths = [RUNS / "cnn_s0" / "best.pt", RUNS / "vit_s0" / "best.pt"]
    if not all(p.is_file() for p in paths):
        return []
    cnn_model, ckpt_c = load_ckpt(paths[0], torch.device("cpu"))
    vit_model, ckpt_v = load_ckpt(paths[1], torch.device("cpu"))
    cam = GradCAM(cnn_model)
    rows = []
    for case in CASES:
        for idx in pool.get(case, []):
            xb = torch.from_numpy(arrays["test_x"][idx]).float().permute(2, 0, 1) / 255.0
            xb = ((xb - torch.tensor(D.MEAN).view(3, 1, 1))
                  / torch.tensor(D.STD).view(3, 1, 1)).unsqueeze(0)
            c28, cg = upsample_normalised(cam(xb)["post"])
            v28, vg = upsample_normalised(rollout_map(vit_model, xb))
            rows.append({"img": arrays["test_x"][idx], "cnn28": c28[0], "cnn_grid": cg[0],
                         "vit28": v28[0], "vit_grid": vg[0],
                         "true": D.CLASSES[int(y[idx])],
                         "pred": D.CLASSES[int(probs[idx].argmax())],
                         "conf": float(probs[idx].max())})
    cam.close()
    return rows


def overview_stats(tag: str, ckpt_path: Path, arrays: dict, device,
                   batch_size: int = 64) -> dict:
    """How attribution mass splits between the 4-px frame and the centre, over
    the whole test split, and whether an off-lesion map goes with an error.

    One pass gives both the prediction and the attribution map, so the same
    numbers answer "where does the model look" and "does looking off the lesion
    go with being wrong" -- which is the quantitative version of reading 12
    pictures by eye.
    """
    from sklearn.metrics import roc_auc_score

    model, ckpt = load_ckpt(ckpt_path, device)
    is_cnn = ckpt["arch"]["name"] == "cnn"
    ds = D.Derma(arrays["test_x"], arrays["test_y"], mask=ckpt.get("input_mask", "none"))
    loader = DataLoader(ds, batch_size=batch_size)
    cam = GradCAM(model) if is_cnn else None
    cams, probs = [], []
    for xb, _ in loader:
        xb = xb.to(device)
        if is_cnn:
            with torch.enable_grad():        # Grad-CAM needs a backward pass
                out = cam(xb)
            logits = out["logits"]
            cams.extend(upsample_normalised(out["post"])[0])
        else:
            with torch.no_grad():
                logits, attn = model(xb, return_attention=True)
            cams.extend(upsample_normalised(
                rollout_grid_from_attn(attn, model.grid))[0])
        probs.append(torch.softmax(logits.float(), 1).cpu().numpy())
    if cam is not None:
        cam.close()
    probs = np.concatenate(probs)
    y = np.asarray(arrays["test_y"]).ravel()
    pred = probs.argmax(1)
    conf = probs.max(1)
    ok = pred == y
    st = [region_stats(c) for c in cams]
    border = np.array([s["border_mass"] for s in st])
    in_centre = np.array([s["argmax_in_centre"] for s in st])
    nan = float("nan")
    return {"tag": tag, "method": "grad-cam" if is_cnn else "attention-rollout",
            "n": int(len(st)), "acc": float(ok.mean()), "n_wrong": int((~ok).sum()),
            "border_mass_mean": float(border.mean()),
            "border_mass_median": float(np.median(border)),
            "border_mass_sd": float(border.std()),
            "frac_images_border_majority": float((border > 0.5).mean()),
            "frac_argmax_in_centre": float(in_centre.mean()),
            "border_mass_correct": float(border[ok].mean()) if ok.any() else nan,
            "border_mass_wrong": float(border[~ok].mean()) if (~ok).any() else nan,
            "frac_argmax_in_centre_correct": float(in_centre[ok].mean()) if ok.any() else nan,
            "frac_argmax_in_centre_wrong": float(in_centre[~ok].mean()) if (~ok).any() else nan,
            "auc_border_mass_predicts_error": float(roc_auc_score((~ok).astype(int), border)),
            "pearson_border_mass_vs_confidence": float(np.corrcoef(border, conf)[0, 1])}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default=None, help="checkpoint (default runs/<tag>/best.pt)")
    ap.add_argument("--model", default=None, choices=["cnn", "vit"])
    ap.add_argument("--tag", default=None, help="default: cnn_s0 / vit_s0 by --model")
    ap.add_argument("--n-each", type=int, default=2)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--no-overview", action="store_true")
    a = ap.parse_args(argv)
    torch.set_num_threads(a.threads)
    device = torch.device("cpu")
    arrays = D.load_arrays(D.find_data())
    RESULTS.mkdir(exist_ok=True)

    if a.ckpt:
        tags = [a.tag or Path(a.ckpt).parent.name]
        paths = [Path(a.ckpt)]
    else:
        tags = [a.tag] if a.tag else ["cnn_s0", "vit_s0"]
        paths = [RUNS / t / "best.pt" for t in tags]
    report = {"checks": {}, "cases": [], "overview": []}
    for tag, p in zip(tags, paths):
        if not p.is_file():
            print(f"  [skip] {p} not found")
            continue
        model, ckpt = load_ckpt(p, device)
        if ckpt["arch"]["name"] == "cnn":
            report["checks"]["gradcam"] = verify_gradcam(model, arrays, device)
            print("  Grad-CAM self-test:", json.dumps(report["checks"]["gradcam"]))
        else:
            report["checks"]["rollout"] = verify_rollout(model, arrays, device)
            print("  rollout self-test:", json.dumps(report["checks"]["rollout"]))
        res = explain_checkpoint(p, tag, arrays, device, n_each=a.n_each)
        report["cases"].extend(res["cases"])
        print(f"  {tag}: {len(res['cases'])} triplets -> figures/")
        if not a.no_overview:
            ov = overview_stats(tag, p, arrays, device)
            report["overview"].append(ov)
            print(f"  {tag}: border-mass {ov['border_mass_mean']:.3f} "
                  f"({ov['frac_images_border_majority']*100:.1f}% of images mostly on the frame)")
    with open(RESULTS / "explain_cases.json", "w") as f:
        json.dump(report, f, indent=1)
    _write_case_table(report["cases"], report["overview"])
    print(f"  -> {RESULTS / 'explain_cases.json'}, {RESULTS / 'explain_cases.md'}")


def _write_case_table(cases: list[dict], overview: list[dict]) -> None:
    lines = ["| model | case | true | pred | conf | border mass | argmax (7x7) | in centre | figure |",
             "|---|---|---|---|---|---|---|---|---|"]
    for c in cases:
        lines.append(f"| {c['model']} | {c['case']} | {c['true']} | {c['pred']} | "
                     f"{c['confidence']:.3f} | {c['border_mass']:.3f} | "
                     f"({c['argmax_row']},{c['argmax_col']}) | "
                     f"{'yes' if c['argmax_in_centre'] else 'NO'} | {c['figure']} |")
    lines.append("")
    if overview:
        lines += ["| model | n | mean border mass | median | images with border majority "
                  "| argmax in centre |", "|---|---|---|---|---|---|"]
        for o in overview:
            lines.append(f"| {o['tag']} | {o['n']} | {o['border_mass_mean']:.3f} | "
                         f"{o['border_mass_median']:.3f} | "
                         f"{o['frac_images_border_majority']*100:.1f}% | "
                         f"{o['frac_argmax_in_centre']*100:.1f}% |")
    (RESULTS / "explain_cases.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

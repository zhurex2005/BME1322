#!/usr/bin/env python3
"""BME1322 Assignment 5 -- data loading and preprocessing.

One place for: the official split, the training-set normalisation constants,
the augmentation pipeline and DataLoader construction.  Everything else in the
package imports from here so that the Python / NumPy / PyTorch RNG streams are
consumed in exactly one order (the order documented in handout 2.3).
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

# --------------------------------------------------------------------------- constants

CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
CLASS_CN = ["光化性角化病", "基底细胞癌", "良性角化病", "皮肤纤维瘤",
            "黑色素瘤", "黑色素细胞痣", "血管性病变"]
N_CLASSES = len(CLASSES)

# Per-channel statistics of the 7007 *training* images, on the 0-1 scale
# (assignment5-data/README.md section 3).  Never recompute these on train+val+test.
MEAN = (0.7631, 0.5381, 0.5614)
STD = (0.1366, 0.1543, 0.1692)

# Official split sizes, used as a sanity check that the right file was read.
SPLIT_SIZES = {"train": 7007, "val": 1003, "test": 2005}

_DATA_CANDIDATES = [
    Path("assignment5-data/dermamnist_28.npz"),
    Path("../assignment5-data/dermamnist_28.npz"),
    Path("BME1322-Assignment-5-2026F/assignment5-data/dermamnist_28.npz"),
    Path("../BME1322-Assignment-5-2026F/assignment5-data/dermamnist_28.npz"),
    Path("dermamnist_28.npz"),
]


def find_data(explicit: str | None = None) -> Path:
    """Locate dermamnist_28.npz without requiring the caller to know the layout.

    Resolution order: --data argument, $DERMA_DATA, then the usual paths relative
    to the current directory and to the directory that contains this file.
    """
    if explicit:
        p = Path(explicit)
        if not p.is_file():
            raise FileNotFoundError(f"--data {explicit!r} does not exist")
        return p
    env = os.environ.get("DERMA_DATA")
    if env:
        p = Path(env)
        if p.is_file():
            return p
    roots = [Path.cwd(), Path(__file__).resolve().parent, Path(__file__).resolve().parent.parent]
    for root in roots:
        for cand in _DATA_CANDIDATES:
            p = (root / cand).resolve()
            if p.is_file():
                return p
    raise FileNotFoundError(
        "dermamnist_28.npz not found. Put assignment5-data/ at the repository root, "
        "pass --data PATH, or set DERMA_DATA.")


# --------------------------------------------------------------------------- dataset


class MaskRegion:
    """Zero a fixed image region *after* augmentation, in raw [0,1] pixel space.

    ``border`` keeps the outer 4-pixel ring and blacks out the central 20x20;
    ``center`` keeps the central 20x20 and blacks out the ring (handout 4.8.3).
    Applied last in the pipeline, so the corrupted geometry is identical in every
    batch and in train/val/test alike; it consumes no randomness, which keeps the
    augmentation stream identical to the un-masked control run.
    """

    def __init__(self, mode: str, size: int = 20, img: int = 28):
        self.mode, self.size, self.img = mode, size, img
        o = (img - size) // 2
        m = torch.zeros(1, img, img)
        if mode == "border":
            m.fill_(1.0)
            m[:, o:o + size, o:o + size] = 0.0
        elif mode == "center":
            m[:, o:o + size, o:o + size] = 1.0
        else:
            m.fill_(1.0)
        self.mask = m

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.mask


class Derma(Dataset):
    """uint8 HWC images + int labels; ToTensor + per-channel normalisation.

    ``train=True`` enables the augmentation sequence of handout 2.3.  The order of
    the transforms (and therefore the number of random draws per sample) is fixed:
    RandomResizedCrop -> horizontal flip -> vertical flip -> ColorJitter.
    """

    def __init__(self, images: np.ndarray, labels: np.ndarray, train: bool = False,
                 mask: str = "none"):
        self.images = images
        self.labels = labels
        mask_tf = MaskRegion(mask) if mask not in (None, "none") else None
        if train:
            tfs = [
                transforms.RandomResizedCrop(28, scale=(0.7, 1.0), antialias=True),
                transforms.RandomHorizontalFlip(),
                transforms.RandomVerticalFlip(),
                transforms.ColorJitter(0.1, 0.1, 0.1, 0.02),
                transforms.ToTensor(),
            ]
            if mask_tf is not None:
                tfs.append(mask_tf)
            tfs.append(transforms.Normalize(MEAN, STD))
            self.tf = transforms.Compose(tfs)
        else:
            tfs = [transforms.ToTensor()]
            if mask_tf is not None:
                tfs.append(mask_tf)
            tfs.append(transforms.Normalize(MEAN, STD))
            self.tf = transforms.Compose(tfs)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, i: int):
        return self.tf(Image.fromarray(self.images[i])), int(self.labels[i])


def load_arrays(path: str | Path) -> dict[str, np.ndarray]:
    """Read the six arrays and flatten the (N,1) label matrices."""
    d = np.load(path)
    out: dict[str, np.ndarray] = {}
    for split in ("train", "val", "test"):
        out[f"{split}_x"] = d[f"{split}_images"].astype(np.uint8)
        out[f"{split}_y"] = d[f"{split}_labels"].ravel().astype(np.int64)
    for split, n in SPLIT_SIZES.items():
        got = len(out[f"{split}_y"])
        if got != n:
            raise ValueError(f"{split} split has {got} samples, expected {n} -- wrong npz?")
    return out


def make_loaders(arrays: dict[str, np.ndarray], batch_size: int = 128,
                 eval_batch: int = 256, num_workers: int = 4, seed: int | None = None,
                 train_subset: np.ndarray | None = None, train_aug: bool = True,
                 mask: str = "none", pin_memory: bool = True,
                 persistent_workers: bool = True, prefetch: int = 4):
    """The three loaders, built in the order train -> val -> test.

    ``train_subset`` is an array of *training-set indices*: it lets the data-scaling
    ablation reuse this function (the official split itself is never changed).
    ``seed`` is only passed to the train loader's shuffle generator; the reference
    protocol leaves it as the global RNG, which is what we do by default.
    ``mask`` applies the input corruption of 4.8.3 to every split.
    """
    tr_x, tr_y = arrays["train_x"], arrays["train_y"]
    if train_subset is not None:
        tr_x, tr_y = tr_x[train_subset], tr_y[train_subset]
    gen = None
    if seed is not None:
        gen = torch.Generator()
        gen.manual_seed(seed)
    # Windows note: every worker process re-imports torch, so the per-epoch
    # respawn of persistent_workers=False costs seconds per epoch.  Keep the
    # workers alive in local mode. This changes the worker RNG lifecycle, so
    # strict reference runs use make_reference_loaders() instead.
    extra = {}
    if num_workers > 0:
        extra = {"persistent_workers": persistent_workers, "prefetch_factor": prefetch}
    train_loader = DataLoader(
        Derma(tr_x, tr_y, train=train_aug, mask=mask), batch_size=batch_size, shuffle=True,
        num_workers=num_workers, drop_last=True, pin_memory=pin_memory, generator=gen, **extra)
    val_loader = DataLoader(
        Derma(arrays["val_x"], arrays["val_y"], mask=mask), batch_size=eval_batch,
        num_workers=num_workers, pin_memory=pin_memory, **extra)
    test_loader = DataLoader(
        Derma(arrays["test_x"], arrays["test_y"], mask=mask), batch_size=eval_batch,
        num_workers=num_workers, pin_memory=pin_memory, **extra)
    return train_loader, val_loader, test_loader


def make_reference_loaders(arrays: dict[str, np.ndarray]):
    """The course baseline's exact DataLoader settings for a full-split run.

    Keep this separate from the faster local loader: the reference starts new
    workers for each iterator, uses the default prefetch of two batches, and
    pins only the training loader.  No custom Generator is supplied, just as
    in baselines.py, so seeding is handled by the same global RNG stream.
    """
    train_loader = DataLoader(
        Derma(arrays["train_x"], arrays["train_y"], train=True),
        batch_size=128, shuffle=True, num_workers=4, drop_last=True,
        pin_memory=True, persistent_workers=False, prefetch_factor=2)
    val_loader = DataLoader(
        Derma(arrays["val_x"], arrays["val_y"]),
        batch_size=256, num_workers=4, persistent_workers=False,
        prefetch_factor=2)
    test_loader = DataLoader(
        Derma(arrays["test_x"], arrays["test_y"]),
        batch_size=256, num_workers=4, persistent_workers=False,
        prefetch_factor=2)
    return train_loader, val_loader, test_loader


def nested_subset(n: int, fraction: float, seed: int = 0) -> np.ndarray:
    """A *nested* random subset of the training indices.

    Draw one permutation and take its first ``fraction*n`` entries, so 10 % is a
    subset of 25 %, which is a subset of 50 %, which is a subset of 100 %.
    The draw uses NumPy's global RNG on purpose: the caller seeds it, which keeps
    the subset reproducible and independent of the model RNG stream.
    """
    perm = np.random.permutation(n)
    k = max(1, int(round(fraction * n)))
    return np.sort(perm[:k])


def denormalise(x: torch.Tensor) -> torch.Tensor:
    """(3,H,W) normalised tensor -> (H,W,3) float image in [0,1] for plotting."""
    mean = torch.tensor(MEAN).view(3, 1, 1)
    std = torch.tensor(STD).view(3, 1, 1)
    return (x * std + mean).clamp(0, 1).permute(1, 2, 0)


def class_counts(labels: np.ndarray) -> list[int]:
    return np.bincount(labels, minlength=N_CLASSES).tolist()

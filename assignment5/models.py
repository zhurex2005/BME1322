#!/usr/bin/env python3
"""BME1322 Assignment 5 -- the three models.

All three are trained from scratch, share the parametrisation of handout 4.2-4.4
and live in the 0.54M-0.67M parameter band:

    SmallMLP  0.671M  flatten -> 2x [Linear+BN+ReLU] -> Linear   (no spatial prior)
    SmallCNN  0.647M  3 conv stages, 7x7x192 last map -> GAP      (local prior)
    SmallViT  0.544M  4x4 patches, 4 layers/4 heads, d=128 -> CLS (global attention)

CNN and ViT both expose a 7x7 spatial grid, which is what makes the two
attribution maps of Part E directly comparable cell by cell.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from data import N_CLASSES

# --------------------------------------------------------------------------- MLP


class SmallMLP(nn.Module):
    """No spatial prior: Flatten(2352) -> 256 -> 256 -> 7."""

    grid = None  # no 7x7 feature grid: Grad-CAM is undefined here (handout 4.2 note 1)

    def __init__(self, num_classes: int = N_CLASSES, hidden: int = 256):
        super().__init__()
        self.hidden = hidden
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(3 * 28 * 28, hidden), nn.BatchNorm1d(hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden), nn.BatchNorm1d(hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x):
        return self.net(x)


# --------------------------------------------------------------------------- CNN


def _conv_bn(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


class SmallCNN(nn.Module):
    """Three stages, total stride 4: 28 -> 14 -> 7, last map 7x7x192.

    Stem + stage1 keep the width at 48, stage2 widens 48->96 and pools, stage3
    widens 96->192 and does *not* pool, so the last feature map is 7x7 -- the same
    grid as the ViT token layout.  The classifier head is global average pooling
    followed by one linear layer (no flatten-then-linear).
    """

    grid = 7

    def __init__(self, num_classes: int = N_CLASSES, widths: tuple[int, int, int] = (48, 96, 192)):
        super().__init__()
        w1, w2, w3 = widths
        self.widths = widths
        self.stem = _conv_bn(3, w1)
        self.stage1 = nn.Sequential(_conv_bn(w1, w1), nn.MaxPool2d(2))
        self.stage2 = nn.Sequential(_conv_bn(w1, w2), _conv_bn(w2, w2), nn.MaxPool2d(2))
        self.stage3 = nn.Sequential(_conv_bn(w2, w3), _conv_bn(w3, w3))
        self.head = nn.Linear(w3, num_classes)

    def forward_features(self, x):
        """The last stage's activation map, (B, 192, 7, 7).  Grad-CAM hooks here."""
        return self.stage3(self.stage2(self.stage1(self.stem(x))))

    def forward(self, x):
        return self.head(F.adaptive_avg_pool2d(self.forward_features(x), 1).flatten(1))


# --------------------------------------------------------------------------- ViT


class Block(nn.Module):
    """Pre-norm transformer block; returns the per-head attention matrix when asked."""

    def __init__(self, dim: int, heads: int, mlp_ratio: float = 2.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))

    def forward(self, x, need_weights: bool = False):
        h = self.norm1(x)
        a, w = self.attn(h, h, h, need_weights=need_weights, average_attn_weights=False)
        x = x + a
        x = x + self.mlp(self.norm2(x))
        return x, w


class SmallViT(nn.Module):
    """patch 4 -> 7x7 = 49 tokens (+1 CLS); 4 layers, 4 heads, d=128, MLP ratio 2."""

    grid = 7

    def __init__(self, num_classes: int = N_CLASSES, img_size: int = 28, patch: int = 4,
                 dim: int = 128, depth: int = 4, heads: int = 4, mlp_ratio: float = 2.0):
        super().__init__()
        self.grid = img_size // patch
        self.patch = patch
        self.dim = dim
        self.depth = depth
        self.heads = heads
        self.patch_embed = nn.Conv2d(3, dim, kernel_size=patch, stride=patch)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.grid ** 2 + 1, dim))
        self.blocks = nn.ModuleList([Block(dim, heads, mlp_ratio) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def tokens(self, x):
        t = self.patch_embed(x).flatten(2).transpose(1, 2)
        return torch.cat([self.cls_token.expand(x.size(0), -1, -1), t], dim=1) + self.pos_embed

    def forward(self, x, return_attention: bool = False):
        t = self.tokens(x)
        attns = []
        for blk in self.blocks:
            t, w = blk(t, need_weights=return_attention)
            if return_attention:
                attns.append(w)                      # each (B, heads, 50, 50)
        logits = self.head(self.norm(t)[:, 0])
        return (logits, attns) if return_attention else logits

    def freeze_pos_embed(self):
        """Zero the positional embedding and stop it from receiving gradients (4.8.2)."""
        with torch.no_grad():
            self.pos_embed.zero_()
        self.pos_embed.requires_grad_(False)


# --------------------------------------------------------------------------- registry

ARCH = {"mlp": SmallMLP, "cnn": SmallCNN, "vit": SmallViT}


def build_model(name: str, **kw) -> nn.Module:
    """Instantiate a model; keyword arguments are forwarded to the constructor."""
    if name not in ARCH:
        raise ValueError(f"unknown model {name!r}; choose from {sorted(ARCH)}")
    return ARCH[name](**kw)


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def describe(name: str) -> str:
    m = build_model(name)
    return f"{name}: {n_params(m)/1e6:.3f}M parameters"


if __name__ == "__main__":
    for _name in ARCH:
        print(describe(_name))

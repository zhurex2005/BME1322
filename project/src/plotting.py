"""Headless plots for both the CLI and evaluation."""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

COLORS = ['#64748b', '#0f766e', '#d97706', '#8b5cf6']


def _save(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def quality_plot(df, findings, out: Path) -> Path:
    cols = Counter(f.column for f in findings)
    kinds = Counter(f.kind for f in findings)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), constrained_layout=True)
    items = sorted(cols.items(), key=lambda p: (-p[1], p[0]))[:10]
    if items:
        labels, counts = zip(*reversed(items))
        axes[0].barh(labels, counts, color=COLORS[1]); axes[0].set_xlabel('Flagged cells / fields')
    else:
        axes[0].text(.5, .5, 'No flagged cells', ha='center', va='center', transform=axes[0].transAxes)
        axes[0].set_xticks([]); axes[0].set_yticks([])
    axes[0].set_title('Findings by field')
    labels = ['missing', 'anomaly', 'unit', 'missing_column']
    bars = axes[1].bar(['Missing', 'Anomaly', 'Unit', 'No column'], [kinds[k] for k in labels], color=COLORS)
    axes[1].bar_label(bars, padding=3)
    axes[1].set_ylim(0, max(1, max(kinds.values(), default=0)) * 1.25)
    axes[1].set_ylabel('Findings'); axes[1].set_title(f'Quality scan | {len(df)} rows')
    for ax in axes:
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', alpha=.15)
    path = out / 'quality.png'; _save(fig, path); return path


def data_plot(df, schema: str, out: Path) -> Path | None:
    if schema == 'log' and 'epoch' in df and {'val_acc', 'val_macro_f1'}.issubset(df):
        fig, ax = plt.subplots(figsize=(8.5, 4))
        epoch = pd.to_numeric(df['epoch'], errors='coerce')
        for col, c in zip(['val_acc', 'val_macro_f1'], COLORS[1:]):
            ax.plot(epoch, pd.to_numeric(df[col], errors='coerce'), marker='.', label=col, color=c)
        ax.set(xlabel='Epoch', ylabel='Score', title='Training log: validation metrics'); ax.legend()
    elif schema == 'heart' and {'age', 'chol'}.issubset(df):
        fig, axes = plt.subplots(1, 2, figsize=(8.5, 4), constrained_layout=True)
        for ax, col, c in zip(axes, ['age', 'chol'], COLORS[1:]):
            vals = pd.to_numeric(df[col], errors='coerce').replace([np.inf, -np.inf], np.nan).dropna()
            ax.hist(vals, bins=12, color=c, edgecolor='white'); ax.set(xlabel=col, ylabel='Count', title=f'{col} distribution')
        path = out / 'data_overview.png'; _save(fig, path); return path
    else:
        return None
    ax.grid(alpha=.2); ax.spines[['top', 'right']].set_visible(False)
    path = out / 'data_overview.png'; _save(fig, path); return path


def evaluation_plot(rows: list[dict], out: Path) -> Path:
    metrics = ['precision', 'recall', 'f1', 'false_positive_rate']
    labels = ['Precision', 'Recall', 'F1', 'Clean-file FPR']
    x = np.arange(len(labels)); fig, ax = plt.subplots(figsize=(9, 4.4))
    for i, row in enumerate(rows):
        bars = ax.bar(x + (i-.5)*.33, [row[k] for k in metrics], .33, label=row['method'], color=COLORS[i])
        ax.bar_label(bars, fmt='%.2f', padding=3, fontsize=9)
    ax.hlines(.8, 1.66, 2.34, colors='#0f766e', linestyles='dashed', linewidth=1.3, label='F1 goal 0.80')
    ax.hlines(.1, 2.66, 3.34, colors='#b45309', linestyles='dashed', linewidth=1.3, label='FPR limit 0.10')
    ax.set_xticks(x, labels); ax.set_ylim(0, 1.16); ax.set_ylabel('Score'); ax.set_title('Held-out synthetic corruption benchmark (20 files)', loc='left', weight='bold')
    ax.spines[['top', 'right']].set_visible(False); ax.grid(axis='y', alpha=.2); ax.legend(loc='upper center', ncol=4, frameon=False, fontsize=9)
    path = out / 'result_comparison.png'; _save(fig, path); return path


def type_plot(rows: list[dict], out: Path) -> Path:
    kinds = ['missing', 'anomaly', 'unit']; x = np.arange(len(kinds)); fig, ax = plt.subplots(figsize=(7.5, 4.2))
    methods = list(dict.fromkeys(r['method'] for r in rows))
    for i, method in enumerate(methods):
        lookup = {r['kind']: r for r in rows if r['method']==method}
        bars = ax.bar(x+(i-.5)*.33, [lookup[k]['recall'] for k in kinds], .33, color=COLORS[i], label=method)
        ax.bar_label(bars, fmt='%.2f', padding=3)
    ax.set_xticks(x, ['Missing', 'Anomaly', 'Unit']); ax.set_ylim(0, 1.16); ax.set_ylabel('Recall'); ax.set_title('Detection recall by injected fault type', loc='left', weight='bold')
    ax.spines[['top','right']].set_visible(False); ax.grid(axis='y', alpha=.2); ax.legend(frameon=False)
    path = out / 'recall_by_type.png'; _save(fig, path); return path

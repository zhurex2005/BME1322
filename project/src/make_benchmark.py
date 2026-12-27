"""Build a deterministic, injection-labeled Heart Disease benchmark in .work/."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from checks import HEART_CATEGORIES, HEART_CONTINUOUS, fit_reference, read_csv

PROJECT = Path(__file__).resolve().parents[1]
SEED = 1322


def default_heart() -> Path:
    # Prefer an explicit path; these are conveniences for the student's local directory layout.
    for base in (PROJECT, PROJECT.parent, PROJECT.parent.parent):
        for sub in ('assignment4-data', 'assignment4', 'Assignment4', 'Assignment 4', ''):
            p = base / sub / 'heart_cleveland.csv'
            if p.is_file():
                return p
    raise FileNotFoundError('找不到 heart_cleveland.csv，请用 --heart 指定路径。')


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def make_benchmark(heart: Path, out: Path, seed: int = SEED) -> dict:
    raw = read_csv(heart)
    clean = raw.dropna().reset_index(drop=True)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(clean))
    split = int(len(clean) * 0.6)
    calibration = clean.iloc[perm[:split]].reset_index(drop=True)
    holdout = clean.iloc[perm[split:]].reset_index(drop=True)
    if len(holdout) < 30:
        raise ValueError('至少需要 30 条独立留出记录')
    files = out / 'files'
    files.mkdir(parents=True, exist_ok=True)
    reference = fit_reference(calibration)
    write_json(out / 'reference.json', reference)
    manifest = []
    for fi in range(20):
        filename = f'{"dirty" if fi >= 10 else "clean"}_{fi%10:02d}.csv'
        frame = holdout.iloc[rng.choice(len(holdout), size=30, replace=False)].copy().reset_index(drop=True)
        truth = []
        if fi >= 10:
            occupied = set()

            def choose(columns):
                while True:
                    row = int(rng.integers(len(frame)))
                    col = str(rng.choice(list(columns)))
                    if (row, col) not in occupied:
                        occupied.add((row, col))
                        return row, col

            def inject(row, col, kind, value, subtype):
                frame.at[row, col] = value
                truth.append({'row': row + 1, 'column': col, 'kind': kind, 'subtype': subtype})

            for _ in range(4):
                row, col = choose(frame.columns)
                inject(row, col, 'missing', pd.NA, 'missing_cell')
            row, col = choose(HEART_CATEGORIES)
            inject(row, col, 'anomaly', '99', 'invalid_category')
            row, col = choose(HEART_CONTINUOUS)
            # Gross transcription error, with direction selected by RNG, not detector thresholds.
            value = float(frame.at[row, col])
            injection = value + 1000 if rng.random() < 0.5 else -1000 - abs(value)
            inject(row, col, 'anomaly', str(round(injection, 2)), 'gross_numeric_error')
            # A plausible but wrong measurement is intentionally hard: ground truth knows the source,
            # whereas a quality checker only sees the modified CSV.
            row, col = choose(('age', 'trestbps', 'chol', 'thalach'))
            value = float(frame.at[row, col])
            inject(row, col, 'anomaly', str(round(value * 1.10, 1)), 'subtle_value_shift')
            for _ in range(3):
                row, col = choose(('trestbps', 'chol'))
                # Independent documented unit conversions, not a stored list of injected positions.
                factor = 7.50062 if col == 'trestbps' else 38.67
                inject(row, col, 'unit', str(round(float(frame.at[row, col]) / factor, 4)), 'unit_conversion')
        frame.to_csv(files / filename, index=False, encoding='utf-8')
        manifest.append({'file': filename, 'clean': fi < 10, 'findings': truth})
    meta = {'seed': seed, 'source_rows': len(raw), 'source_missing_cells': int(raw.isna().sum().sum()),
            'complete_rows': len(clean), 'calibration_rows': len(calibration), 'holdout_rows': len(holdout),
            'rows_per_file': 30, 'files': manifest}
    write_json(out / 'ground_truth.json', meta)
    return meta


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--heart', type=Path, default=None)
    parser.add_argument('--out', type=Path, default=PROJECT / '.work' / 'benchmark')
    parser.add_argument('--seed', type=int, default=SEED)
    args = parser.parse_args()
    meta = make_benchmark(args.heart or default_heart(), args.out, args.seed)
    print(f"Generated {len(meta['files'])} files; {sum(len(f['findings']) for f in meta['files'])} labeled faults; seed={meta['seed']}")

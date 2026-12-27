"""Schema-aware, non-clinical CSV quality checks. Coordinates are 1-based data rows."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


HEART_COLUMNS = ('age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg',
                 'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal', 'num')
LOG_COLUMNS = ('epoch', 'train_loss', 'val_acc', 'val_macro_f1', 'lr', 'seconds')
HEART_CATEGORIES = {'sex': {0, 1}, 'cp': {1, 2, 3, 4}, 'fbs': {0, 1},
                    'restecg': {0, 1, 2}, 'exang': {0, 1}, 'slope': {1, 2, 3},
                    'ca': {0, 1, 2, 3}, 'thal': {3, 6, 7}, 'num': {0, 1, 2, 3, 4}}
HEART_CONTINUOUS = ('age', 'trestbps', 'chol', 'thalach', 'oldpeak')
UNIT_RULES = {'trestbps': (7.50062, 'kPa → mmHg'), 'chol': (38.67, 'mmol/L → mg/dL')}
KINDS = ('missing', 'anomaly', 'unit', 'missing_column')
IQR_MULTIPLIER = 5.0  # Conservative flagging, not medical reference limits.


@dataclass(frozen=True)
class Finding:
    row: int
    column: str
    kind: str
    value: str | None
    reason: str

    @property
    def key(self) -> tuple[int, str, str]:
        return self.row, self.column, self.kind

    @property
    def id(self) -> str:
        return f'{self.row}:{self.column}:{self.kind}'

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), 'id': self.id}


def read_csv(path: Path) -> pd.DataFrame:
    # Read as text first so an invalid numeric string does not become a missing cell.
    df = pd.read_csv(path, dtype='string', na_values=['?', 'NULL', 'null', 'N/A', 'NA', 'nan'])
    df.columns = df.columns.str.strip()
    for col in df:
        df[col] = df[col].str.strip().replace('', pd.NA)
    return df


def schema_of(df: pd.DataFrame, hint: str = 'auto') -> str:
    if hint != 'auto':
        return hint
    cols = set(df.columns)
    heart = len(cols.intersection(HEART_COLUMNS)) / len(HEART_COLUMNS)
    log = len(cols.intersection(LOG_COLUMNS)) / len(LOG_COLUMNS)
    if heart >= 0.5 and heart >= log:
        return 'heart'
    if log >= 0.5:
        return 'log'
    return 'generic'


def fit_reference(df: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Fit on calibration rows only; never on the benchmark evaluation files."""
    ref = {}
    for col in HEART_CONTINUOUS:
        vals = pd.to_numeric(df[col], errors='coerce').dropna().to_numpy(dtype=float)
        q1, median, q3 = np.quantile(vals, [0.25, 0.5, 0.75])
        iqr = float(q3 - q1)
        ref[col] = {'q1': float(q1), 'median': float(median), 'q3': float(q3),
                    'iqr': iqr, 'lower': float(q1 - IQR_MULTIPLIER * iqr),
                    'upper': float(q3 + IQR_MULTIPLIER * iqr)}
    return ref


def schema_summary(df: pd.DataFrame, schema: str) -> dict[str, Any]:
    expected = HEART_COLUMNS if schema == 'heart' else LOG_COLUMNS if schema == 'log' else ()
    return {'schema': schema, 'rows': len(df), 'columns': list(df.columns),
            'missing_columns': [c for c in expected if c not in df],
            'missing_counts': {c: int(df[c].isna().sum()) for c in df}}


def baseline(df: pd.DataFrame) -> list[Finding]:
    """Single-step missing-only baseline (no schema, statistics or repair)."""
    return [Finding(int(i) + 1, c, 'missing', None, '空值或缺失标记')
            for c in df for i in np.flatnonzero(df[c].isna().to_numpy())]


def _numeric_check(row: int, col: str, raw: str, schema: str,
                   ref: dict[str, Any], previous: float | None) -> Finding | None:
    try:
        v = float(raw)
    except (TypeError, ValueError):
        return Finding(row, col, 'anomaly', raw, '数值字段包含非数值字符串')
    if not np.isfinite(v):
        return Finding(row, col, 'anomaly', raw, '非有限数值')
    if schema == 'heart':
        if col in HEART_CATEGORIES and v not in HEART_CATEGORIES[col]:
            return Finding(row, col, 'anomaly', raw, '不在该字段的数据编码集合内')
        if col in HEART_CONTINUOUS:
            stat = ref.get(col)
            # Unit ambiguity: a low value mapping back into a central distribution is a candidate only.
            if stat and col in UNIT_RULES and 0 < v < 0.35 * stat['median']:
                factor, label = UNIT_RULES[col]
                converted = v * factor
                if stat['q1'] - 1.5 * stat['iqr'] <= converted <= stat['q3'] + 1.5 * stat['iqr']:
                    return Finding(row, col, 'unit', raw, f'疑似单位混用：{label} 后为 {converted:.2f}，落入校准分布附近；需人工确认')
            if (col != 'oldpeak' and v <= 0) or (col == 'oldpeak' and v < 0):
                return Finding(row, col, 'anomaly', raw, '违反本数据集的非负/正数约束')
            if stat and stat['iqr'] > 0 and not stat['lower'] <= v <= stat['upper']:
                return Finding(row, col, 'anomaly', raw, '超出独立校准集 Q1−5×IQR 至 Q3+5×IQR 的保守统计区间')
    elif schema == 'log':
        if col in ('val_acc', 'val_macro_f1') and not 0 <= v <= 1:
            if 1 < v <= 100:
                return Finding(row, col, 'unit', raw, '比例字段疑似误用百分数（0–100 vs 0–1）；需人工确认')
            return Finding(row, col, 'anomaly', raw, '比例字段超出 [0, 1]')
        if col == 'epoch' and (v < 1 or not v.is_integer() or (previous is not None and v <= previous)):
            return Finding(row, col, 'anomaly', raw, 'epoch 应为正整数且逐行递增')
        if col in ('train_loss', 'lr', 'seconds') and v < 0:
            return Finding(row, col, 'anomaly', raw, '训练日志字段不能为负数')
        if col == 'seconds' and previous is not None and v < previous:
            return Finding(row, col, 'anomaly', raw, '累计运行时间出现下降')
    return None


def detect(df: pd.DataFrame, schema: str, ref: dict[str, Any] | None = None) -> list[Finding]:
    ref = ref or {}
    findings = baseline(df)
    expected = HEART_COLUMNS if schema == 'heart' else LOG_COLUMNS if schema == 'log' else ()
    for col in expected:
        if col not in df:
            findings.append(Finding(0, col, 'missing_column', None, '缺少预期字段'))
            continue
        previous = None
        for i, value in enumerate(df[col], 1):
            if pd.isna(value):
                continue
            raw = str(value)
            issue = _numeric_check(i, col, raw, schema, ref, previous)
            if issue:
                findings.append(issue)
            try:
                candidate = float(raw)
                if np.isfinite(candidate):
                    previous = candidate
            except ValueError:
                pass
    return sorted(findings, key=lambda f: (f.row, f.column, f.kind))

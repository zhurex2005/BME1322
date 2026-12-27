"""Check actual course files without claiming unlabeled findings are true errors."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from agent import run_agent
from evaluate import write_csv
from make_benchmark import PROJECT, default_heart


def default_logs() -> Path | None:
    for base in (PROJECT,PROJECT.parent,PROJECT.parent.parent):
        for sub in ('assignment5','Assignment5','Assignment 5','BME1322-Assignment-5-2026F'):
            path = base/sub/'runs'
            if list(path.glob('*/log.csv')):
                return path
    return None


def run_cases(heart: Path, logs: Path | None, reference: dict, out: Path, results: Path):
    sources=[('heart',heart)]
    if logs:
        sources.extend((p.parent.name,p) for p in sorted(logs.glob('*/log.csv')))
    rows=[]
    for label,path in sources:
        state=run_agent(path, reference, out/label, charts=True)
        counts=Counter(f.kind for f in state['findings'])
        rows.append({'case':label, 'schema':state['schema']['schema'],'rows':state['schema']['rows'],
                     'columns':len(state['schema']['columns']),'missing':counts['missing'],
                     'anomaly':counts['anomaly'],'unit':counts['unit'],'missing_column':counts['missing_column'],
                     'audit_attempts':state['attempts'],'audit_passed':state['audit_passed']})
        print(f"{label:20} {state['schema']['rows']:4} rows | {sum(counts.values())} flagged | audit {state['attempts']} pass(es)")
    write_csv(results/'real_cases.csv',rows)
    return rows


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--heart',type=Path,default=None); p.add_argument('--logs',type=Path,default=None)
    p.add_argument('--reference',type=Path,default=PROJECT/'.work'/'benchmark'/'reference.json')
    p.add_argument('--out',type=Path,default=PROJECT/'.work'/'real_cases'); p.add_argument('--results',type=Path,default=PROJECT/'results')
    a=p.parse_args(); reference=json.loads(a.reference.read_text(encoding='utf-8'))
    run_cases(a.heart or default_heart(),a.logs or default_logs(),reference,a.out,a.results)

"""Run both methods on the same held-out benchmark; export metrics and figures."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import shutil
import time

from agent import run_agent
from checks import baseline, read_csv
from make_benchmark import PROJECT, SEED, default_heart, make_benchmark, write_json
from plotting import evaluation_plot, type_plot


def write_csv(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def measures(tp: int, fp: int, fn: int) -> dict:
    p = tp/(tp+fp) if tp+fp else 0.0
    r = tp/(tp+fn) if tp+fn else 0.0
    return {'tp': tp, 'fp': fp, 'fn': fn, 'precision': p, 'recall': r,
            'f1': 2*p*r/(p+r) if p+r else 0.0}


def metric_keys(pred, true):
    return measures(len(pred & true), len(pred - true), len(true - pred))


def run_evaluation(heart: Path, seed: int, work: Path, results: Path):
    start = time.perf_counter()
    meta = make_benchmark(heart, work, seed)
    ref = json.loads((work/'reference.json').read_text(encoding='utf-8'))
    methods = ('baseline', 'agent')
    all_pred = {m: set() for m in methods}; all_true = set()
    per_file, cases, audits = [], [], []
    clean_count = sum(f['clean'] for f in meta['files'])
    clean_false = {m: 0 for m in methods}
    for record in meta['files']:
        name = record['file']; path = work/'files'/name
        truth = {(f['row'], f['column'], f['kind']):f for f in record['findings']}
        true_keys = set(truth)
        all_true.update((name, *key) for key in true_keys)
        df = read_csv(path)
        state = run_agent(path, ref, charts=False)
        audits.append({'file': name, 'attempts':state['attempts'], 'passed':state['audit_passed']})
        for method, found in [('baseline',baseline(df)),('agent',state['findings'])]:
            predicted = {f.key:f for f in found}
            pred_keys = set(predicted)
            all_pred[method].update((name,*key) for key in pred_keys)
            wrong_clean = record['clean'] and bool(pred_keys)
            clean_false[method] += int(wrong_clean)
            per_file.append({'file':name,'method':method,'clean':record['clean'],**metric_keys(pred_keys,true_keys),
                             'clean_file_flagged':int(wrong_clean)})
            for key in sorted(true_keys-pred_keys):
                cases.append({'file': name, 'method': method, 'error':'FN', 'row':key[0],
                              'column':key[1], 'kind':key[2], 'detail':truth[key]['subtype']})
            for key in sorted(pred_keys-true_keys):
                cases.append({'file': name, 'method': method, 'error':'FP', 'row':key[0],
                              'column':key[1], 'kind':key[2], 'detail':predicted[key].reason})
    summary, types = [], []
    for method in methods:
        summary.append({'method':method, **metric_keys(all_pred[method],all_true),
                        'false_positive_rate':clean_false[method]/clean_count,
                        'n_clean_files':clean_count,'n_clean_flagged':clean_false[method],
                        'n_files':len(meta['files']),'n_faults':len(all_true),'seed':seed})
        for kind in ('missing','anomaly','unit'):
            true = {k for k in all_true if k[-1]==kind}; pred = {k for k in all_pred[method] if k[-1]==kind}
            types.append({'method':method,'kind':kind,**metric_keys(pred,true)})
    results.mkdir(parents=True, exist_ok=True)
    write_csv(results/'results.csv', summary); write_csv(results/'per_type.csv', types)
    write_csv(results/'per_file.csv',per_file); write_csv(results/'evaluation_cases.csv',cases)
    write_csv(results/'audit_runs.csv',audits)
    figs = results/'figures'
    evaluation_plot(summary, figs); type_plot(types, figs)
    report_figs = results.parent/'figures'; report_figs.mkdir(parents=True,exist_ok=True)
    for name in ('result_comparison.png','recall_by_type.png','architecture.svg'):
        if (figs/name).is_file(): shutil.copy2(figs/name, report_figs/name)
    agent = summary[1]
    info = {'seed':seed,'source_rows':meta['source_rows'],'source_missing_cells':meta['source_missing_cells'],
            'complete_rows':meta['complete_rows'],'calibration_rows':meta['calibration_rows'],
            'holdout_rows':meta['holdout_rows'],'rows_per_file':meta['rows_per_file'],
            'n_files':len(meta['files']),'n_faults':len(all_true),'n_clean_files':clean_count,
            'criterion':{'f1_min':0.80,'clean_file_fpr_max':0.10},
            'success':agent['f1']>=0.8 and agent['false_positive_rate']<=0.1,
            'audit_retries':sum(a['attempts']>1 for a in audits),
            'runtime_seconds':round(time.perf_counter()-start,3), 'methods':summary}
    write_json(results/'summary.json',info)
    for row in summary:
        print(f"{row['method']:8} TP={row['tp']:3} FP={row['fp']:3} FN={row['fn']:3} | precision={row['precision']:.4f} recall={row['recall']:.4f} F1={row['f1']:.4f} clean-file FPR={row['false_positive_rate']:.4f}")
    print(f"Success criterion: {'PASS' if info['success'] else 'NOT MET'}; audits retried: {info['audit_retries']}; total {info['runtime_seconds']:.2f}s")
    return info


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--heart',type=Path,default=None); p.add_argument('--seed',type=int,default=SEED)
    p.add_argument('--work',type=Path,default=PROJECT/'.work'/'benchmark')
    p.add_argument('--results',type=Path,default=PROJECT/'results')
    a=p.parse_args(); run_evaluation(a.heart or default_heart(),a.seed,a.work,a.results)

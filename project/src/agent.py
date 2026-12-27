"""Stateful multi-step CSV quality agent: inspect, check, plot, report, audit/revise."""
from __future__ import annotations

import argparse
from collections import Counter
from html import escape
import json
from pathlib import Path
from typing import Any

import pandas as pd

from checks import HEART_COLUMNS, LOG_COLUMNS, Finding, detect, read_csv, schema_of, schema_summary
from make_benchmark import PROJECT, write_json
from plotting import data_plot, quality_plot


def make_report(source: str, schema: dict, findings: list[Finding], limit: int | None) -> str:
    counts = Counter(f.kind for f in findings)
    headings = {'missing': '缺失值', 'anomaly': '异常值', 'unit': '疑似单位错误', 'missing_column': '缺失字段'}
    lines = [f'# CSV 数据质检报告：{source}', '', f"- 模式：{schema['schema']}",
             f"- 数据规模：{schema['rows']} 行 × {len(schema['columns'])} 列",
             f'- 检出问题：{len(findings)} 项；所有值仅用于质检，不作临床判断。', '',
             '| 类型 | 数量 |', '|---|---:|']
    lines += [f'| {v} | {counts[k]} |' for k, v in headings.items()]
    lines += ['', '## 可核查证据（数据行从 1 开始，0 表示字段级问题）', '',
              '| 证据 ID | 数据行 | 字段 | 类型 | 观测值 | 原因 |', '|---|---:|---|---|---|---|']
    shown = Counter()
    for f in findings:
        if limit is not None and shown[f.kind] >= limit:
            continue
        shown[f.kind] += 1
        val = '∅' if f.value is None else f.value.replace('|', '\\|').replace('\n', ' ')
        lines.append(f'| `{f.id}` | {f.row} | {f.column} | {headings[f.kind]} | {val} | {f.reason} |')
    lines += ['', '## 建议', '', '- 缺失：回查原始实验记录；不要擅自补值。',
              '- 异常和疑似单位错误：以原始记录与字段字典人工确认；保持输入文件不变。',
              '- 统计规则可能遗漏通过数值约束的错误，也可能将真实极端值标记为可疑。', '']
    if limit is not None and sum(shown.values()) < len(findings):
        lines += ['> 当前为紧凑预览，证据行尚未完整列出。', '']
    return '\n'.join(lines)


def audit(df: pd.DataFrame, summary: dict, findings: list[Finding], report: str) -> list[str]:
    """Independently check evidence coordinates, missing completeness, and report coverage."""
    errors = []
    keys = {f.key for f in findings}
    if len(keys) != len(findings):
        errors.append('检测列表含重复证据 ID')
    expected_missing = {(int(i)+1, col, 'missing') for col in df for i, flag in enumerate(df[col].isna()) if flag}
    actual_missing = {f.key for f in findings if f.kind == 'missing'}
    if expected_missing != actual_missing:
        errors.append('缺失值证据与源表重新计算结果不一致')
    # Regression fix: verify required-column completeness independently, not merely
    # the validity of missing_column findings already present in the detector output.
    expected_columns = HEART_COLUMNS if summary['schema'] == 'heart' else LOG_COLUMNS if summary['schema'] == 'log' else ()
    expected_column_issues = {(0, col, 'missing_column') for col in expected_columns if col not in df.columns}
    actual_column_issues = {f.key for f in findings if f.kind == 'missing_column'}
    if expected_column_issues != actual_column_issues or set(summary['missing_columns']) != {k[1] for k in expected_column_issues}:
        errors.append('必需字段缺失证据与源表字段集合不一致')
    for f in findings:
        if f.kind == 'missing_column':
            if f.row != 0 or f.column in df:
                errors.append(f'字段级证据错误：{f.id}')
        elif not 1 <= f.row <= len(df) or f.column not in df:
            errors.append(f'越界证据：{f.id}')
        else:
            observed = df.iloc[f.row-1][f.column]
            if (f.value is None and not pd.isna(observed)) or (f.value is not None and (pd.isna(observed) or str(observed) != f.value)):
                errors.append(f'原始观测值不一致：{f.id}')
    if summary['rows'] != len(df) or summary['columns'] != list(df.columns):
        errors.append('报告数据规模不一致')
    omitted = [f.id for f in findings if f'`{f.id}`' not in report]
    if omitted:
        errors.append(f'紧凑报告缺少 {len(omitted)} 条行列证据：' + ', '.join(omitted[:5]))
    if f'检出问题：{len(findings)} 项' not in report:
        errors.append('报告总数不一致')
    return errors


def html_report(source: str, summary: dict, findings: list[Finding], history: list, plots: list[str]) -> str:
    counts = Counter(f.kind for f in findings)
    names = {'missing':'缺失值','anomaly':'异常值','unit':'疑似单位错误','missing_column':'缺失字段'}
    rows = ''.join(f'<tr><td>{f.row}</td><td>{escape(f.column)}</td><td>{names[f.kind]}</td><td>{escape(f.value or "—")}</td><td>{escape(f.reason)}</td></tr>' for f in findings)
    cards = ''.join(f'<article><small>{v}</small><strong>{counts[k]}</strong></article>' for k,v in names.items())
    images = ''.join(f'<img src="{escape(p)}" alt="数据质检可视化">' for p in plots)
    logs = ''.join(f'<li>{escape(h["message"])}</li>' for h in history)
    return f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>实验数据质检助手</title>
<style>*{{box-sizing:border-box}}body{{margin:0;background:#f1f5f9;color:#122235;font:15px/1.65 system-ui,"Microsoft YaHei",sans-serif}}main{{max-width:1120px;margin:auto;padding:36px 24px 64px}}header{{display:flex;justify-content:space-between;align-items:center;gap:16px;margin-bottom:20px}}h1{{font-size:30px;margin:0}}h2{{font-size:20px;margin:0 0 14px}}p{{margin:6px 0;color:#526375}}.status{{color:#0f766e;background:#d1fae5;padding:8px 14px;border-radius:8px;font-weight:700;white-space:nowrap}}.metrics{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}}article,section{{background:white;border:1px solid #d7e0e7;border-radius:12px;padding:18px}}article strong{{display:block;font-size:31px;color:#0f766e}}small{{color:#526375}}section{{margin-top:16px}}.plots{{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:12px}}img{{max-width:100%}}.table{{overflow:auto}}table{{border-collapse:collapse;width:100%;text-align:left;min-width:720px}}th,td{{padding:10px 12px;border-bottom:1px solid #e2e8f0;vertical-align:top}}th{{background:#eaf2f6}}td:nth-child(2),td:nth-child(3){{white-space:nowrap}}ul{{margin:0;padding-left:20px}}@media(max-width:660px){{.metrics{{grid-template-columns:repeat(2,1fr)}}header{{display:block}}}}</style>
<main><header><div><h1>实验数据质检助手</h1><p>{escape(source)} · {summary['rows']} 行 × {len(summary['columns'])} 列 · {summary['schema']} 模式</p></div><div class="status">自检通过</div></header>
<div class="metrics">{cards}</div><section><h2>数据可视化</h2><div class="plots">{images or '<p>本次未生成图表。</p>'}</div></section>
<section><h2>完整检测证据</h2><p>数据行从 1 开始，0 表示缺失字段。疑似错误需要人工复核，不自动修改数据。</p><div class="table"><table><thead><tr><th>行</th><th>字段</th><th>类型</th><th>观测值</th><th>判定依据</th></tr></thead><tbody>{rows or '<tr><td colspan="5">未检出问题</td></tr>'}</tbody></table></div></section>
<section><h2>运行与反馈日志</h2><ul>{logs}</ul></section><section><h2>局限与建议</h2><p>规则与统计检测不能证明一个值错误，也不能可靠发现分布内的细微录入错误；单位判断仅为提示。请核查原始记录，不用于临床决策。</p></section></main></html>'''


def run_agent(path: Path, reference: dict[str, Any] | None = None, out: Path | None = None,
              schema_hint: str = 'auto', charts: bool = True, verbose: bool = False,
              step: bool = False) -> dict[str, Any]:
    history = []
    if out:
        out.mkdir(parents=True, exist_ok=True)

    def log(message: str, **extra):
        history.append({'message': message, **extra})
        if verbose:
            print(message, flush=True)
        if out:
            write_json(out / 'trace.json', history)

    def pause():
        if step:
            input('按 Enter 继续下一步…')

    df = read_csv(path); schema = schema_of(df, schema_hint)
    summary = schema_summary(df, schema)
    if out:
        write_json(out / 'step1_schema.json', summary)
    log(f'[1/5] 读取完成：{len(df)} 行 × {len(df.columns)} 列；识别模式 {schema}'); pause()
    if schema == 'heart' and not reference:
        log('提示：未提供独立校准参考，跳过 Heart 数据的分布/单位推断，仅执行字段编码与正数约束。')
    findings = detect(df, schema, reference)
    if out:
        write_json(out / 'step2_findings.json', [f.to_dict() for f in findings])
    counts = dict(Counter(f.kind for f in findings))
    log(f'[2/5] 质检完成：{len(findings)} 项，分类 {counts}', counts=counts); pause()
    plots = []
    if charts and out:
        plots.append(quality_plot(df, findings, out).name)
        other = data_plot(df, schema, out)
        if other:
            plots.append(other.name)
    log(f'[3/5] 图表阶段：{", ".join(plots) if plots else "本次按配置跳过绘图"}'); pause()
    # First draft is a quick preview; final deliverable must include the entire audit trail.
    draft = make_report(path.name, summary, findings, limit=3)
    if out:
        (out/'draft.md').write_text(draft, encoding='utf-8')
    log('[4/5] 生成紧凑报告初稿，每类最多显示 3 条证据'); pause()
    errors = audit(df, summary, findings, draft)
    log(f'[5/5] 第 1 次自检：{"未通过" if errors else "通过"}', errors=errors)
    attempts = 1
    if errors:
        for e in errors:
            log('  ' + e)
        log('反馈修正：根据已保存的检测状态重建完整报告，再次核对坐标与观测值。')
        draft = make_report(path.name, summary, findings, limit=None)
        errors = audit(df, summary, findings, draft); attempts += 1
        log(f'第 2 次自检：{"未通过" if errors else "通过"}', errors=errors)
    if errors:
        raise RuntimeError('最终自检未通过：' + '; '.join(errors))
    state = {'schema': summary, 'findings': findings, 'attempts': attempts,
             'audit_passed': True, 'trace': history, 'report': draft}
    if out:
        (out/'report.md').write_text(draft, encoding='utf-8')
        write_json(out/'selfcheck.json', {'passed': True, 'attempts': attempts, 'checks': history})
        (out/'report.html').write_text(html_report(path.name, summary, findings, history, plots), encoding='utf-8')
    log(f'完成：最终报告自检通过（{attempts} 次）。' + (f' 输出目录：{out}' if out else ''))
    return state


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, type=Path)
    parser.add_argument('--out', type=Path, default=PROJECT / '.work' / 'demo')
    parser.add_argument('--reference', type=Path, default=PROJECT / '.work' / 'benchmark' / 'reference.json')
    parser.add_argument('--schema', choices=['auto','heart','log','generic'], default='auto')
    parser.add_argument('--no-plots', action='store_true')
    parser.add_argument('--step', action='store_true', help='演示模式：每一阶段等待 Enter，随后执行真实的下一阶段')
    args = parser.parse_args()
    reference = json.loads(args.reference.read_text(encoding='utf-8')) if args.reference.is_file() else None
    if args.input.is_dir():
        sources = sorted(args.input.glob('*.csv'))
        if not sources:
            parser.error('输入目录无 CSV 文件')
        for source in sources:
            run_agent(source, reference, args.out/source.stem, args.schema, not args.no_plots, True, args.step)
    else:
        run_agent(args.input, reference, args.out, args.schema, not args.no_plots, True, args.step)

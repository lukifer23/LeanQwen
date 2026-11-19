"""Deterministic summary of a completed frozen-cohort run (CPU only).

Reads durable records, verifies the run is complete, and reports per-mode and
per-cohort accuracy, termination, tokens, latency and device telemetry. It never
generates, never rescoring and never merges backends.
"""

import argparse
import json
import statistics
from collections import Counter
from pathlib import Path

from qwenlean.evaluation.summary import summarize
from qwenlean.utils.io import digest, read_jsonl

COHORTS = ('gsm8k_within_source_dev', 'procedural_retention_domain_shift')


def load_run(run):
    run = Path(run)
    report_path = run/'report.json'
    progress = json.loads((run/'progress.json').read_text())
    if progress.get('status') != 'complete' or progress.get('supervision_exited_cleanly') is not True:
        raise ValueError(f'Run is not complete under clean supervision: {progress.get("status")}')
    if not report_path.exists():
        raise ValueError('Published cohort report is absent')
    completion = json.loads(report_path.read_text())
    rows = read_jsonl(run/'records.jsonl')
    if completion.get('status') != 'complete':
        raise ValueError(f'Run is not complete: {completion.get("status")}')
    modes = sorted({r['phase4_mode'] for r in rows})
    if modes != ['nonthinking', 'thinking']:
        raise ValueError(f'Unexpected mode set: {modes}')
    if len(rows) != 112 or len({(r['phase4_mode'], r['task_id']) for r in rows}) != 112:
        raise ValueError('Expected 112 unique mode/task records')
    return run, rows


def slice_summary(rows):
    total = len(rows)
    if not total:
        return None
    terminations = Counter(r['termination_reason'] for r in rows)
    return {
        'n': total,
        'accuracy': sum(r['correct'] for r in rows)/total,
        'correct_natural_eos': sum(r['correct'] and r['termination_reason'] == 'eos'
                                   for r in rows),
        'eos_rate': terminations['eos']/total,
        'cap_rate': terminations['max_output_tokens']/total,
        'unclosed_thinking': sum(r['parse_status'] == 'unclosed_thinking' for r in rows),
        'parse_status': dict(Counter(r['parse_status'] for r in rows)),
        'termination': dict(terminations),
        'total_tokens_median': statistics.median(r['total_output_tokens'] for r in rows),
        'total_tokens_mean': statistics.fmean(r['total_output_tokens'] for r in rows),
        'reasoning_tokens_median': statistics.median(r['reasoning_tokens'] for r in rows),
        'latency_s_median': statistics.median(r['latency_s'] for r in rows),
        'output_tokens_per_second_mean': statistics.fmean(
            r['total_output_tokens']/r['latency_s'] for r in rows),
        'rss_peak_observed_bytes': max(r['rss_peak_observed_bytes'] for r in rows),
        'device_peak_bytes': max(
            (r['device_peak_bytes'] for r in rows if r.get('device_peak_bytes') is not None),
            default=None),
    }


def report(run):
    run, rows = load_run(run)
    result = {
        'run': str(run),
        'records': len(rows),
        'record_digest': digest(rows),
        'model': json.loads((run/'model.json').read_text()),
        'contract': json.loads((run/'contract.json').read_text()),
        'resource_contract': json.loads((run/'resource-contract.json').read_text()),
        'completion': json.loads((run/'report.json').read_text()),
        'modes': {},
        'slices': {},
    }
    for mode in ('thinking', 'nonthinking'):
        subset = [r for r in rows if r['phase4_mode'] == mode]
        result['modes'][mode] = summarize(subset)
        for cohort in COHORTS:
            result['slices'][f'{mode}:{cohort}'] = slice_summary(
                [r for r in subset if r.get('evaluation_cohort') == cohort])
    result['harder_source_slice'] = {
        mode: slice_summary([r for r in rows if r['phase4_mode'] == mode
                             and r.get('evaluation_cohort') == 'gsm8k_within_source_dev'
                             and r.get('structural_complexity', 0) >= 4])
        for mode in ('thinking', 'nonthinking')}
    result['counts'] = {mode: dict(Counter(r['termination_reason'] for r in rows
                                          if r['phase4_mode'] == mode))
                        for mode in ('thinking', 'nonthinking')}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        raise SystemExit(f'Refuse existing report: {output}')
    result = report(args.run)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + '\n')
    print(json.dumps({mode: {'accuracy': stats['accuracy'], 'max_output_rate':
                             stats['max_output_rate'], 'n': stats['n']}
                      for mode, stats in result['modes'].items()}, indent=2))


if __name__ == '__main__':
    main()

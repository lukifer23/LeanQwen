"""Strict paired stock-versus-adapter comparison over raw durable records.

Pairing requires the same task, mode, seed, frozen config, execution overlay,
prompt and ground truth. Only valid completions participate; infrastructure
failures are counted separately and never silently dropped. Token comparisons
use jointly correct pairs and treat capped lengths as censored.
"""

from collections import Counter
from pathlib import Path

import numpy as np

from qwenlean.evaluation.summary import bootstrap_mean_ci, exact_mcnemar_p
from qwenlean.utils.io import read_jsonl

VALID_TERMINATIONS = {'eos', 'max_output_tokens'}
DEFAULT_TOKEN_REDUCTION = 0.10


def _contract(record):
    generation = record['generation_parameters']
    frozen = generation.get('frozen_config_hash', record['config_hash'])
    overlay = generation.get('execution_overlay_hash')
    model = record['model_identifier']
    return (record['task_id'], record['phase4_mode'], record['seed'], record['prompt'],
            record['expected'], record['scoring_version'], frozen, overlay,
            model['model'], model['revision'])


def _index(rows):
    lookup = {}
    for record in rows:
        key = _contract(record)
        if key in lookup:
            raise ValueError('Duplicate contract identity in one arm')
        lookup[key] = record
    return lookup


def _valid(record):
    return record['termination_reason'] in VALID_TERMINATIONS


def _tokens(record):
    return int(record['total_output_tokens'])


def pair(stock, adapter):
    """Return matched pairs and explicit unmatched/infrastructure failures."""
    stock_index, adapter_index = _index(stock), _index(adapter)
    if set(stock_index) != set(adapter_index):
        missing = sorted(set(stock_index) - set(adapter_index))[:3]
        extra = sorted(set(adapter_index) - set(stock_index))[:3]
        raise ValueError(f'Paired arms differ: missing={missing} extra={extra}')
    pairs, failures = [], []
    for key in sorted(stock_index):
        left, right = stock_index[key], adapter_index[key]
        for arm, record in (('stock', left), ('adapter', right)):
            if not _valid(record):
                failures.append({'arm': arm, 'task_id': record['task_id'],
                                 'mode': record['phase4_mode'],
                                 'termination_reason': record['termination_reason'],
                                 'generation_error': record.get('generation_error')})
        if _valid(left) and _valid(right):
            pairs.append((left, right))
    return pairs, failures


def _accuracy(records):
    return sum(r['correct'] for r in records)/len(records) if records else None


def _token_block(pairs, threshold):
    jointly = [(left, right) for left, right in pairs if left['correct'] and right['correct']]
    if not jointly:
        return {'jointly_correct_pairs': 0, 'censored_pairs': 0,
                'conclusion': 'inconclusive:no_jointly_correct_pairs'}
    stock_tokens = np.array([_tokens(left) for left, _ in jointly], dtype=float)
    adapter_tokens = np.array([_tokens(right) for _, right in jointly], dtype=float)
    differences = adapter_tokens - stock_tokens
    delta_ci = bootstrap_mean_ci(differences)
    stock_mean, adapter_mean = stock_tokens.mean(), adapter_tokens.mean()
    reduction = 1 - adapter_mean/stock_mean if stock_mean else None
    reduction_ci = [1 - (stock_mean + bound)/stock_mean for bound in reversed(delta_ci)] \
        if stock_mean else None
    censored = sum(left['termination_reason'] == 'max_output_tokens'
                   or right['termination_reason'] == 'max_output_tokens'
                   for left, right in jointly)
    gain = (reduction is not None and reduction >= threshold
            and delta_ci[1] < 0)
    conclusion = 'efficient' if gain else (
        'inconclusive:interval' if delta_ci[1] >= 0 else 'below_threshold')
    return {
        'jointly_correct_pairs': len(jointly),
        'censored_pairs': censored,
        'stock_mean_total_tokens': float(stock_mean),
        'adapter_mean_total_tokens': float(adapter_mean),
        'mean_total_token_delta': float(differences.mean()),
        'delta_ci95_task_clustered': delta_ci,
        'relative_reduction': reduction,
        'relative_reduction_ci95': reduction_ci,
        'threshold': threshold,
        'conclusion': conclusion,
    }


def paired_mode_report(stock, adapter, mode, harder_task_ids=(), threshold=DEFAULT_TOKEN_REDUCTION):
    stock_mode = [r for r in stock if r['phase4_mode'] == mode]
    adapter_mode = [r for r in adapter if r['phase4_mode'] == mode]
    pairs, failures = pair(stock_mode, adapter_mode)
    if not pairs and not failures:
        raise ValueError(f'No records for mode {mode}')
    stock_rows = [left for left, _ in pairs]
    adapter_rows = [right for _, right in pairs]
    gained = sum(1 for left, right in pairs if not left['correct'] and right['correct'])
    lost = sum(1 for left, right in pairs if left['correct'] and not right['correct'])
    harder = set(harder_task_ids)
    hard_pairs = [(left, right) for left, right in pairs if left['task_id'] in harder]
    stock_eos_correct = sum(left['correct'] and left['termination_reason'] == 'eos'
                            for left, _ in pairs)
    adapter_eos_correct = sum(right['correct'] and right['termination_reason'] == 'eos'
                              for _, right in pairs)
    result = {
        'mode': mode,
        'pairs': len(pairs),
        'stock': {
            'accuracy': _accuracy(stock_rows),
            'correct_natural_eos': stock_eos_correct,
            'cap_rate': sum(left['termination_reason'] == 'max_output_tokens'
                            for left, _ in pairs)/len(pairs),
            'termination': dict(Counter(left['termination_reason'] for left, _ in pairs)),
        },
        'adapter': {
            'accuracy': _accuracy(adapter_rows),
            'correct_natural_eos': adapter_eos_correct,
            'cap_rate': sum(right['termination_reason'] == 'max_output_tokens'
                            for _, right in pairs)/len(pairs),
            'termination': dict(Counter(right['termination_reason'] for _, right in pairs)),
        },
        'gained': gained,
        'lost': lost,
        'mcnemar_exact_two_sided_p': exact_mcnemar_p(gained, lost) if pairs else None,
        'harder_slice': {
            'task_ids': sorted(harder),
            'pairs': len(hard_pairs),
            'stock_accuracy': _accuracy([left for left, _ in hard_pairs]),
            'adapter_accuracy': _accuracy([right for _, right in hard_pairs]),
            'stock_correct': sum(left['correct'] for left, _ in hard_pairs),
            'adapter_correct': sum(right['correct'] for _, right in hard_pairs),
        },
        'tokens': _token_block(pairs, threshold),
        'format': {
            'stock_parse_status': dict(Counter(left['parse_status'] for left, _ in pairs)),
            'adapter_parse_status': dict(Counter(right['parse_status'] for _, right in pairs)),
        },
        'latency_s_median': {
            'stock': float(np.median([left['latency_s'] for left, _ in pairs]))
            if pairs else None,
            'adapter': float(np.median([right['latency_s'] for _, right in pairs]))
            if pairs else None,
        },
        'infrastructure_failures': failures,
    }
    checks = {
        'no_accuracy_loss': (result['adapter']['accuracy'] or 0) >= (result['stock']['accuracy'] or 0),
        'no_harder_slice_loss': (result['harder_slice']['pairs'] == 0
                                 or result['harder_slice']['adapter_correct']
                                 >= result['harder_slice']['stock_correct']),
        'no_correct_eos_loss': adapter_eos_correct >= stock_eos_correct,
        'efficiency_gain': result['tokens']['conclusion'] == 'efficient',
        'no_infrastructure_failure': not failures,
    }
    result['checks'] = checks
    result['decision'] = ('advance' if all(checks.values()) else
                          'inconclusive' if not failures else 'invalid_arm')
    return result


def paired_report(stock, adapter, harder_task_ids=(), threshold=DEFAULT_TOKEN_REDUCTION):
    modes = {}
    for mode in ('thinking', 'nonthinking'):
        modes[mode] = paired_mode_report(stock, adapter, mode, harder_task_ids, threshold)
    return {'modes': modes,
            'decision': 'advance' if all(m['decision'] == 'advance' for m in modes.values())
            else 'inconclusive',
            'threshold': threshold}


def load_records(path, require_complete=True):
    """Read the aggregated cohort records; refuse a partially published cohort."""
    path = Path(path)
    progress = path/'progress.json'
    if require_complete:
        if not progress.exists():
            raise ValueError('Cohort progress record required')
        status = read_jsonl_progress(progress)
        if status != 'complete':
            raise ValueError(f'Cohort is not complete: {status}')
    for name in ('records.jsonl', 'samples.jsonl'):
        if (path/name).exists():
            return read_jsonl(path/name)
    raise ValueError(f'No durable records in {path}')


def read_jsonl_progress(path):
    import json

    return json.loads(Path(path).read_text()).get('status')

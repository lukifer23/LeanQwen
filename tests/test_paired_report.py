"""Paired comparison must be exact, conservative and explicit about failures."""

import pytest

from qwenlean.evaluation.paired import pair, paired_mode_report


def record(task, tokens=1000, correct=True, termination='eos', arm='stock'):
    return {
        'task_id': task, 'phase4_mode': 'thinking', 'seed': 7, 'prompt': 'problem',
        'expected': '42', 'scoring_version': 'terminal_numeric_policies_v6',
        'config_hash': 'config', 'correct': correct, 'termination_reason': termination,
        'total_output_tokens': tokens, 'latency_s': 1.0, 'parse_status': 'complete',
        'generation_parameters': {'frozen_config_hash': 'frozen', 'execution_overlay_hash': 'overlay'},
        'model_identifier': {'model': 'Qwen/Qwen3.5-0.8B', 'revision': 'pin',
                             'backend': 'torch-cuda', 'adapter_path': arm},
    }


def arm(tokens, correct=True, termination='eos'):
    return [record(f't{i}', tokens, correct, termination) for i in range(6)]


def test_jointly_correct_token_reduction_advances():
    result = paired_mode_report(arm(1000), arm(800), 'thinking')
    assert result['pairs'] == 6
    assert result['tokens']['jointly_correct_pairs'] == 6
    assert result['tokens']['relative_reduction'] == pytest.approx(0.2)
    assert result['tokens']['conclusion'] == 'efficient'
    assert result['decision'] == 'advance'


def test_lost_correctness_blocks_advance():
    adapter = arm(800)
    adapter[0] = record('t0', 800, correct=False)
    result = paired_mode_report(arm(1000), adapter, 'thinking')
    assert result['lost'] == 1 and result['gained'] == 0
    assert result['checks']['no_accuracy_loss'] is False
    assert result['decision'] == 'inconclusive'


def test_harder_slice_loss_blocks_advance():
    adapter = arm(800)
    adapter[2] = record('t2', 800, correct=False)
    result = paired_mode_report(arm(1000), adapter, 'thinking', harder_task_ids=['t2'])
    assert result['harder_slice']['stock_correct'] == 1
    assert result['harder_slice']['adapter_correct'] == 0
    assert result['checks']['no_harder_slice_loss'] is False


def test_infrastructure_failure_is_excluded_and_reported():
    adapter = arm(800)
    adapter[0] = record('t0', 0, correct=False, termination='stream_error')
    pairs, failures = pair(arm(1000), adapter)
    assert len(pairs) == 5
    assert failures[0]['termination_reason'] == 'stream_error'
    result = paired_mode_report(arm(1000), adapter, 'thinking')
    assert result['checks']['no_infrastructure_failure'] is False
    assert result['decision'] == 'invalid_arm'


def test_mismatched_task_sets_are_refused():
    adapter = arm(800)[:-1]
    with pytest.raises(ValueError, match='Paired arms differ'):
        pair(arm(1000), adapter)


def test_capped_pairs_are_counted_as_censored():
    stock = arm(2048, termination='max_output_tokens')
    adapter = arm(1536, termination='max_output_tokens')
    result = paired_mode_report(stock, adapter, 'thinking')
    assert result['tokens']['censored_pairs'] == 6


def test_no_jointly_correct_pairs_is_inconclusive():
    stock = arm(1000, correct=False)
    adapter = arm(800, correct=False)
    result = paired_mode_report(stock, adapter, 'thinking')
    assert result['tokens']['conclusion'] == 'inconclusive:no_jointly_correct_pairs'
    assert result['decision'] == 'inconclusive'


def test_load_records_refuses_an_incomplete_cohort(tmp_path):
    import json

    from qwenlean.evaluation.paired import load_records
    from qwenlean.utils.io import write_jsonl

    run = tmp_path / 'run'
    run.mkdir()
    write_jsonl(run / 'records.jsonl', arm(1000))
    (run / 'progress.json').write_text(json.dumps({'status': 'incomplete'}))
    with pytest.raises(ValueError, match='not complete'):
        load_records(run)
    (run / 'progress.json').write_text(json.dumps({'status': 'complete'}))
    assert len(load_records(run)) == 6

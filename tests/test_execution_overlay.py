"""Execution overlays may change device settings and nothing scientific."""

import json
from pathlib import Path

import pytest
import yaml

from qwenlean.utils.io import digest, write_json
from scripts.phase4_dev import (
    effective_config,
    load_overlay,
    run,
    validate_resource_profile,
)


def protocol_configs():
    frozen = {'name': 'phase4-matched-thinking', 'backend': 'mlx', 'model': 'Qwen/Qwen3.5-0.8B',
              'revision': 'pin', 'seed': 20261012, 'max_output_tokens': 2048,
              'context_profile': 'mac-128k', 'enable_thinking': True,
              'sampling': {'temperature': 1.0, 'top_p': 0.95, 'top_k': 20, 'min_p': 0.0,
                           'presence_penalty': 1.5, 'repetition_penalty': 1.0},
              'loop_guard': {'enabled': False}, 'metrics': {}, 'prompt_policy': 'P2',
              'replicates': 1, 'min_available_ram_bytes': 4*1024**3}
    return {'thinking': frozen, 'nonthinking': {**frozen, 'enable_thinking': False,
                                                'name': 'phase4-matched-nonthinking'}}


def test_real_cuda_overlay_is_accepted():
    overlay = load_overlay('configs/evaluation/stock-dev-cuda-overlay.yaml')
    assert overlay['backend'] == 'torch-cuda'
    configs = protocol_configs()
    merged = effective_config(configs['thinking'], overlay, None)
    assert merged['backend'] == 'torch-cuda'
    assert merged['max_output_tokens'] == configs['thinking']['max_output_tokens']
    assert merged['sampling'] == configs['thinking']['sampling']
    assert merged['seed'] == configs['thinking']['seed']
    assert merged['frozen_config_hash'] == digest(configs['thinking'])
    assert merged['execution_overlay_hash'] == digest(overlay)


def test_overlay_cannot_touch_protected_fields(tmp_path):
    path = tmp_path / 'overlay.yaml'
    path.write_text(yaml.safe_dump({'sampling': {'temperature': 0.5}}))
    with pytest.raises(ValueError, match='frozen contract'):
        load_overlay(path)
    path.write_text(yaml.safe_dump({'learning_rate': 1}))
    with pytest.raises(ValueError, match='may not set'):
        load_overlay(path)


def test_overlay_cannot_change_the_context_ceiling():
    overlay = {'backend': 'torch-cuda', 'context_profile': 'native-262k'}
    with pytest.raises(ValueError, match='context ceiling'):
        effective_config(protocol_configs()['thinking'], overlay, None)
    same = effective_config(protocol_configs()['thinking'],
                            {'backend': 'torch-cuda', 'context_profile': 'runtime-128k'}, None)
    assert same['context_profile'] == 'runtime-128k'


def test_cuda_profile_floors_cannot_be_weakened():
    profile = yaml.safe_load(Path('configs/evaluation/stock-dev-cuda-supervised.yaml').read_text())
    protocol = {'configs': protocol_configs()}
    assert validate_resource_profile(profile, protocol) is profile
    for key, value in (('admission_free_vram_bytes', 4*1024**3),
                       ('min_free_vram_bytes', 1024**3),
                       ('max_training_wall_s', 100000),
                       ('max_process_rss_bytes', 32*1024**3),
                       ('training_admission_ram_bytes', 1024**3)):
        with pytest.raises(ValueError, match='weakens|must state'):
            validate_resource_profile({**profile, key: value}, protocol)


def test_historical_mlx_profile_still_validates():
    profile = yaml.safe_load(Path('configs/evaluation/stock-dev-inference-supervised.yaml').read_text())
    assert validate_resource_profile(profile, {'configs': protocol_configs()}) is profile


def test_run_takes_the_lease_before_writing_any_contract(tmp_path):
    from qwenlean.utils.process_lock import model_process_lock

    output = tmp_path / 'runs'
    with model_process_lock():
        with pytest.raises(RuntimeError, match='process lock'):
            run(tmp_path / 'cohort', output, overlay_path='configs/evaluation/stock-dev-cuda-overlay.yaml')
    assert not output.exists()


def test_inspect_does_not_require_a_lease_but_never_writes(tmp_path):
    from scripts.phase4_dev import inspect_cohort

    cohort = tmp_path / 'cohort'
    cohort.mkdir()
    tasks = [{'task_id': 't', 'split': 'dev', 'prompt': 'p', 'expected': '1', 'sample_id': 's',
              'family': 'unit', 'provenance': {}}]
    configs = protocol_configs()
    protocol = {'task_hash': digest(tasks), 'configs': configs,
                'configs_hash': digest(configs), 'task_count': 1, 'test_used': False}
    write_json(cohort / 'protocol.json', protocol)
    (cohort / 'tasks.jsonl').write_text(json.dumps(tasks[0]) + '\n')
    result, _, pending = inspect_cohort(cohort, tmp_path / 'output')
    assert result['completed_jobs'] == 0 and len(pending) == 2
    assert not (tmp_path / 'output').exists()

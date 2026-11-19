"""A CUDA/PEFT adapter must never pass MLX approval or partial evidence."""

import json

import pytest

from qwenlean.training.torch_checkpoint import require_approved_torch_adapter

CONFIG = {'model': 'Qwen/Qwen3.5-0.8B', 'revision': 'pin'}


def write(path, name, value):
    (path / name).write_text(json.dumps(value))


def test_missing_completion_is_refused(tmp_path):
    with pytest.raises(ValueError, match='Complete CUDA adapter'):
        require_approved_torch_adapter(tmp_path, CONFIG)


def test_quarantined_adapter_is_refused_before_anything_else(tmp_path):
    (tmp_path / 'quarantine.json').write_text('{}')
    with pytest.raises(ValueError, match='Quarantined'):
        require_approved_torch_adapter(tmp_path, CONFIG)


def test_incomplete_training_is_refused(tmp_path):
    write(tmp_path, 'completion.json', {'status': 'failed'})
    write(tmp_path, 'smoke_report.json', {})
    (tmp_path / 'adapter').mkdir()
    write(tmp_path, 'adapter/identity.json', {})
    write(tmp_path, 'quality_manifest.json', {})
    with pytest.raises(ValueError, match='complete technical acceptance'):
        require_approved_torch_adapter(tmp_path, CONFIG)


def test_mlx_certificate_cannot_authorize_a_peft_adapter(tmp_path):
    write(tmp_path, 'completion.json', {'status': 'complete', 'optimizer_steps': 4})
    write(tmp_path, 'smoke_report.json', {
        'status': 'optimizer_save_reload_generate_ok', 'optimizer_steps': 4,
        'all_frozen_base_unchanged': True, 'reload_logits_exact': True})
    (tmp_path / 'adapter').mkdir()
    write(tmp_path, 'adapter/identity.json', {})
    write(tmp_path, 'quality_manifest.json', {})
    with pytest.raises(ValueError, match='complete technical acceptance'):
        require_approved_torch_adapter(tmp_path, CONFIG)

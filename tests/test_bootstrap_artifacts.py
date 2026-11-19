"""Fresh-clone bootstrap: task-only stimuli, staged publication, explicit identity."""

import hashlib

import pytest

from qwenlean.artifacts import ABSENT, CORRUPT, PRESENT, Artifact, observed, status
from qwenlean.utils.io import digest, write_json, write_jsonl
from scripts import bootstrap_artifacts
from scripts.build_solver_corpus import build_tasks
from scripts.phase4_dev import freeze


def test_task_only_corpus_never_writes_solver_targets(tmp_path):
    output = tmp_path / 'tasks'
    manifest = build_tasks(output, per_family=8)
    assert manifest['training_targets_emitted'] is False
    assert not (output / 'train.jsonl').exists()
    assert not (output / 'solver-records.jsonl').exists()
    assert (output / 'dev-id.jsonl').exists() and (output / 'dev-ood.jsonl').exists()
    assert set(manifest['dev_hashes']) == {'id', 'ood'}


def test_freeze_requires_task_only_binding(tmp_path):
    corpus = tmp_path / 'corpus'
    corpus.mkdir()
    write_jsonl(corpus / 'dev-id.jsonl', [])
    write_jsonl(corpus / 'dev-ood.jsonl', [])
    write_json(corpus / 'manifest.json',
               {'dev_hashes': {'id': 'a', 'ood': 'b'}, 'training_targets_emitted': False})
    binding = tmp_path / 'binding.json'
    write_json(binding, {'dev_hashes': {'id': 'a', 'ood': 'b'},
                         'generator_recipe': {'namespace': 'train', 'per_family': 64},
                         'source_hashes': {}})
    with pytest.raises(ValueError, match='historical solver manifest'):
        freeze(corpus, tmp_path / 'cohort', binding)
    assert not (tmp_path / 'cohort').exists()


def test_artifact_status_distinguishes_absent_corrupt_and_present(tmp_path):
    path = tmp_path / 'input.txt'
    artifact = Artifact('unit', str(path), 'file', {'sha256': 'aa'})
    assert status(artifact)['state'] == ABSENT
    path.write_text('content')
    assert status(artifact)['state'] == CORRUPT
    artifact = Artifact('unit', str(path), 'file',
                        {'sha256': hashlib.sha256(b'content').hexdigest()})
    assert status(artifact)['state'] == PRESENT


def test_publish_refuses_to_overwrite_existing_evidence(tmp_path):
    staged = tmp_path / 'staged'
    staged.mkdir()
    target = tmp_path / 'published'
    target.mkdir()
    with pytest.raises(SystemExit, match='Refuse to overwrite'):
        bootstrap_artifacts.publish(staged, target)


def test_tokenizer_artifact_identity_is_metadata_only(tmp_path):
    # The metadata allowlist must never require the weight shard.
    from qwenlean.artifacts import MODEL_FILES, WEIGHT_FILES

    assert 'model.safetensors-00001-of-00001.safetensors' in WEIGHT_FILES
    assert 'model.safetensors-00001-of-00001.safetensors' not in MODEL_FILES
    assert 'chat_template.jinja' in MODEL_FILES and 'tokenizer.json' in MODEL_FILES


def test_json_digest_matches_canonical_hash(tmp_path):
    path = tmp_path / 'manifest.json'
    value = {'b': 2, 'a': [1, 2]}
    write_json(path, value)
    assert bootstrap_artifacts.json_digest(path) == digest(value)
    assert observed(Artifact('unit', str(path), 'json'), None)['digest'] == digest(value)

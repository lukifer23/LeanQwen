"""Device-free inventory of the pinned inputs and reproducible artifacts.

Every expected value here was measured on the historical Mac checkout and is
recorded in tracked reports. This module never downloads, evaluates or loads a
model; callers decide whether to fetch, build or only inspect.
"""

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

from qwenlean.utils.io import digest, read_jsonl

MODEL = 'Qwen/Qwen3.5-0.8B'
REVISION = '2fc06364715b967f1860aea9cf38778875588b17'
GSM8K_REVISION = '3101c7d5072418e28b9008a6636bde82a006892c'
GSM8K_TRAIN_URL = f'https://raw.githubusercontent.com/openai/grade-school-math/{GSM8K_REVISION}/grade_school_math/data/train.jsonl'
GSM8K_TEST_URL = f'https://raw.githubusercontent.com/openai/grade-school-math/{GSM8K_REVISION}/grade_school_math/data/test.jsonl'
GSM8K_LICENSE_URL = f'https://raw.githubusercontent.com/openai/grade-school-math/{GSM8K_REVISION}/LICENSE'

# filename -> (sha256, bytes); the audited snapshot has no generation_config.json.
MODEL_FILES = {
    'chat_template.jinja': ('273d8e0e683b885071fb17e08d71e5f2a5ddfb5309756181681de4f5a1822d80', 7755),
    'config.json': ('b90b86f35c8e6925ef74ee04d0e758f0a845c83a42089ad82bbaa948de9b4204', 2907),
    'merges.txt': ('a9d356d7bdf1ef4949e3e748e95b8e10ad9d4e2e838eddc38a0a7b6b94d1db8d', 3353259),
    'model.safetensors.index.json': ('d8a08838a613b025eb7952ed9db11696213e57e76a375661ef5c12f9dd5dcf4e', 50900),
    'preprocessor_config.json': ('27225450ac9c6529872ee1924fcb0962ff5634834f817040f444118116f4e516', 390),
    'tokenizer.json': ('5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42', 12807982),
    'tokenizer_config.json': ('49e2b6e395f959f077f1e992b338919c0d4a9732fc6e613995e06557f843500c', 16709),
    'video_preprocessor_config.json': ('7768af27c1fafa9cc9011c1dc20067e03f8915e03b63504550e11d5066986d13', 385),
    'vocab.json': ('ce99b4cb2983d118806ce0a8b777a35b093e2000a503ebde25853284c9dfa003', 6722759),
}
WEIGHT_FILES = {
    'model.safetensors-00001-of-00001.safetensors': (
        '04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696', 1746942600),
}

# Historical measured identities. Changing any of these is a new experiment.
CANDIDATE_DATASET_HASH = '09757395f15a8784ca17c882d82d86b8b26530ed4b1163cd34102cdc6bf9cc3a'
CANDIDATE_MANIFEST_HASH = '23aad4c092874ac349bcf083bcc663f97cebefb04da821e396ab77b7ad957783'
SOLVER_MANIFEST_HASH = '3b50b72aaacb7c0bbf95f43a5a16c3785ff8606596706a3e294839c54e13eb6a'
RETENTION_PROTOCOL_HASH = '238b6cb729b8f12551a365324d0dcc79c2eb0bdc466e24fc316816d6677201c3'
RETENTION_TASK_HASH = '0f9e7a5c5bba1d9fabc7108386db69bd233577c6f38618ffcfee2d0e38c626fb'
FROZEN_TASK_HASH = '871ac0862005ed764c094282d6829c7e00f6aa8d83aaa0a149792fb306c11e10'
FROZEN_PROTOCOL_HASH = '5bc818fe5e780e6e5715b6380991639bcc9ec540a53ae1c8e45c7d8124343efd'
APPROVED_TRAIN_HASH = 'fab6da950a7bbd7ad5ee81911ea7d2129359a93bcdd2ae71bf8680b65972d1b1'
SMOKE_DATASET_HASH = '50a47dac6b91d78bb5d5fe3569a159e74794bc8e382d08c71fd4f0bd3e038a8c'
SMOKE_MANIFEST_HASH = '40c8b4340bc1c23e93d00493792c8d026eb4202c35d60c745cc2d1dfbad295fa'
GSM8K_QA_SHA256 = '4ea90b1486ef0cb823e899b36b9c396a9f893b8ad8bf83bdec65a8555d1274cf'
GSM8K_QA_V2_SHA256 = '3a5b3ca33cf8813e73609e7503a23f5edc0628b5aa9398b8fd0024787ec5a7b3'

ABSENT, CORRUPT, PRESENT = 'absent', 'corrupt', 'present'


@dataclass(frozen=True)
class Artifact:
    key: str
    path: str
    kind: str  # file | jsonl | json | directory
    expected: dict = field(default_factory=dict)
    required_for: tuple = ()
    note: str = ''

    def resolved(self, root=None):
        return (Path(root) / self.path) if root else Path(self.path)


ARTIFACTS = (
    Artifact('gsm8k-train', 'data/raw/external-audit-20261012/gsm8k-train.jsonl', 'file',
             {'sha256': '17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465'},
             ('stock', 'training'), 'OpenAI GSM8K TRAIN at the pinned revision'),
    Artifact('gsm8k-test', 'data/raw/external-audit-20261012/gsm8k-test.jsonl', 'file',
             {'sha256': '3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14'},
             ('stock', 'training'), 'TEST questions only; answers never used'),
    Artifact('gsm8k-license', 'data/raw/external-audit-20261012/gsm8k-LICENSE', 'file',
             {'sha256': '86bbb73e855821d7c401912fd4bf82e34313e6e3b6fd6f909f2b6cc9e209a53b'},
             ('training',)),
    Artifact('gsm8k-human-qa', 'data/raw/external-permissions-20261012/gsm8k-human-qa-paper.html',
             'file', {'sha256': GSM8K_QA_SHA256}, ('training',),
             'Archived publisher QA v1; still refused until the exact file is restored'),
    Artifact('gsm8k-human-qa-v2',
             'data/raw/external-permissions-20261012/gsm8k-human-qa-paper-v2.html',
             'file', {'sha256': GSM8K_QA_V2_SHA256}, ('training',),
             'Separately captured v2 publisher QA evidence, approved 2026-11-19'),
    Artifact('candidate-corpus', 'data/generated/external-human-pilot-v1', 'directory',
             {'dataset_hash': CANDIDATE_DATASET_HASH, 'manifest_hash': CANDIDATE_MANIFEST_HASH},
             ('stock', 'training')),
    Artifact('procedural-tasks', 'data/generated/procedural-task-corpus', 'directory',
             {'dev_id_hash': '7eb49b81f2230a21332a3061b4af0ca33ae0ca352bb3280f08c2c64b6a238806',
              'dev_ood_hash': '925a369fce6409420ed6e7fb4cb633507efafb70d3ca1f4e2780666bb80ccc37',
              'training_targets_emitted': False}, ('stock',),
             'Evaluation stimuli only; bound to the historical solver manifest'),
    Artifact('retention-cohort', 'data/generated/procedural-v11-retention', 'directory',
             {'protocol_hash': RETENTION_PROTOCOL_HASH, 'task_hash': RETENTION_TASK_HASH},
             ('stock',)),
    Artifact('frozen-dev', 'data/generated/external-human-v1-frozen-dev', 'directory',
             {'task_hash': FROZEN_TASK_HASH, 'protocol_hash': FROZEN_PROTOCOL_HASH},
             ('stock',)),
    Artifact('approved-train', 'data/processed/external-human-pilot-v1-approved', 'directory',
             {'dataset_hash': APPROVED_TRAIN_HASH}, ('training',)),
    Artifact('smoke8', 'data/processed/external-human-smoke8-v1', 'directory',
             {'dataset_hash': SMOKE_DATASET_HASH, 'manifest_hash': SMOKE_MANIFEST_HASH},
             ('training',)),
    Artifact('approved-train-v2', 'data/processed/external-human-pilot-v1-approved-v2',
             'directory', {'evidence_version': 'v2', 'source_sha256': GSM8K_QA_V2_SHA256,
                           'record_count': 768}, ('training',),
             'v2-approved pool; new hashes, historical v1 pool untouched'),
    Artifact('smoke8-v2', 'data/processed/external-human-smoke8-v1-v2', 'directory',
             {'evidence_version': 'v2', 'source_sha256': GSM8K_QA_V2_SHA256,
              'record_count': 8}, ('training',),
             'v2-approved eight-example smoke subset'),
)


def sha256_file(path, chunk=1024**2):
    hasher = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(chunk), b''):
            hasher.update(block)
    return hasher.hexdigest()


def sha256_json(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def json_digest(path):
    return digest(json.loads(Path(path).read_text()))


def jsonl_digest(path):
    return digest(read_jsonl(path))


def observed(artifact, root=None):
    """Return concrete measurements for an artifact, or None when absent."""
    path = artifact.resolved(root)
    if not path.exists():
        return None
    if artifact.kind == 'file':
        return {'sha256': sha256_file(path), 'bytes': path.stat().st_size}
    if artifact.kind == 'json':
        return {'digest': json_digest(path)}
    if artifact.kind == 'jsonl':
        return {'digest': jsonl_digest(path)}
    result = {}
    if artifact.key == 'candidate-corpus':
        result = {'dataset_hash': jsonl_digest(path / 'candidates.jsonl'),
                  'manifest_hash': json_digest(path / 'manifest.json')}
    elif artifact.key == 'procedural-tasks':
        manifest = json.loads((path / 'manifest.json').read_text())
        hashes = manifest.get('dev_hashes', {})
        result = {'manifest_hash': digest(manifest), 'dev_id_hash': hashes.get('id'),
                  'dev_ood_hash': hashes.get('ood'),
                  'training_targets_emitted': manifest.get('training_targets_emitted')}
    elif artifact.key in {'retention-cohort', 'frozen-dev'}:
        result = {'protocol_hash': json_digest(path / 'protocol.json'),
                  'task_hash': jsonl_digest(path / 'tasks.jsonl')}
    elif artifact.key in {'approved-train', 'smoke8'}:
        result = {'dataset_hash': jsonl_digest(path / 'train.jsonl'),
                  'manifest_hash': json_digest(path / 'manifest.json')}
    elif artifact.key in {'approved-train-v2', 'smoke8-v2'}:
        manifest = json.loads((path / 'manifest.json').read_text())
        evidence = manifest.get('publisher_qa_evidence', {})
        result = {'dataset_hash': jsonl_digest(path / 'train.jsonl'),
                  'manifest_hash': digest(manifest),
                  'evidence_version': evidence.get('version'),
                  'source_sha256': evidence.get('sha256'),
                  'record_count': manifest.get('record_count')}
    return result


def status(artifact, root=None):
    measured = observed(artifact, root)
    if measured is None:
        return {'key': artifact.key, 'path': artifact.path, 'state': ABSENT,
                'stage': 'absent', 'expected': artifact.expected, 'observed': None,
                'note': artifact.note}
    mismatched = [k for k, v in artifact.expected.items() if measured.get(k) != v]
    state = CORRUPT if mismatched else PRESENT
    if state == CORRUPT:
        stage = 'corrupt'
    elif artifact.key in {'approved-train', 'smoke8', 'approved-train-v2', 'smoke8-v2'}:
        stage = 'approved'
    elif artifact.key == 'candidate-corpus':
        stage = 'candidate_only'
    else:
        stage = 'ready'
    return {'key': artifact.key, 'path': artifact.path, 'state': state,
            'stage': stage, 'expected': artifact.expected, 'observed': measured,
            'mismatched': mismatched, 'note': artifact.note}


def inventory(root=None):
    return {artifact.key: status(artifact, root) for artifact in ARTIFACTS}


def readiness(root=None):
    """Stock cohort readiness and training readiness fail independently."""
    current = inventory(root)
    metadata = tokenizer_status()
    stock_keys = ('candidate-corpus', 'procedural-tasks', 'retention-cohort', 'frozen-dev')
    source_keys = ('gsm8k-train', 'gsm8k-test', 'gsm8k-license', 'candidate-corpus')
    v1_ready = all(current[k]['state'] == PRESENT
                   for k in ('gsm8k-human-qa', 'approved-train', 'smoke8'))
    v2_ready = all(current[k]['state'] == PRESENT
                   for k in ('gsm8k-human-qa-v2', 'approved-train-v2', 'smoke8-v2'))
    evidence = ('v1' if v1_ready else 'v2' if v2_ready else None)
    return {
        'stock_dev_cohort_ready': all(current[k]['state'] == PRESENT for k in stock_keys),
        'stock_inference_ready': (all(current[k]['state'] == PRESENT for k in stock_keys)
                                  and metadata['state'] == PRESENT
                                  and metadata['weights_present']),
        'training_ready': (all(current[k]['state'] == PRESENT for k in source_keys)
                           and metadata['state'] == PRESENT
                           and evidence is not None),
        'training_evidence': evidence,
        'tokenizer': metadata,
        'artifacts': current,
    }


def tokenizer_status():
    """Metadata/tokenizer allowlist only; weights are optional here by design."""
    from huggingface_hub import snapshot_download

    try:
        directory = Path(snapshot_download(MODEL, revision=REVISION, local_files_only=True,
                                           allow_patterns=list(MODEL_FILES)))
    except Exception as exc:  # offline/missing cache is an expected state, not a crash
        return {'state': ABSENT, 'directory': None, 'reason': f'{type(exc).__name__}: {exc}',
                'weights_present': False, 'files': {}}
    files, bad = {}, []
    for name, expected in MODEL_FILES.items():
        path = directory / name
        actual = ({'sha256': sha256_file(path), 'bytes': path.stat().st_size}
                  if path.exists() else None)
        files[name] = actual
        if actual != {'sha256': expected[0], 'bytes': expected[1]}:
            bad.append(name)
    weights = all((directory / name).exists() for name in WEIGHT_FILES)
    return {'state': CORRUPT if bad else PRESENT, 'directory': str(directory),
            'mismatched': bad, 'weights_present': weights, 'files': files}

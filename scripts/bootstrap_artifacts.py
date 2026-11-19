"""One rerunnable CPU bootstrap for a fresh clone.

    uv run --frozen python scripts/bootstrap_artifacts.py check
    uv run --frozen python scripts/bootstrap_artifacts.py fetch
    uv run --frozen python scripts/bootstrap_artifacts.py build
    uv run --frozen python scripts/bootstrap_artifacts.py approve \\
        --published-human-qa data/raw/external-permissions-20261012/gsm8k-human-qa-paper.html

Stock DEV readiness and training readiness are reported independently. Nothing
here loads model weights. Derived outputs are staged, verified against the
tracked hashes, then published once; prior evidence is never overwritten.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from qwenlean.artifacts import (
    APPROVED_TRAIN_HASH,
    ARTIFACTS,
    GSM8K_LICENSE_URL,
    GSM8K_TEST_URL,
    GSM8K_TRAIN_URL,
    MODEL,
    REVISION,
    SMOKE_DATASET_HASH,
    SMOKE_MANIFEST_HASH,
    inventory,
    json_digest,
    jsonl_digest,
    readiness,
)
from qwenlean.utils.io import digest, read_jsonl, write_json

ROOT = Path(__file__).resolve().parents[1]
STAGING_PREFIX = '.bootstrap-staging-'
TRACKED_DEV_PROTOCOL = Path('reports/external-human-dev-protocol.json')
TRACKED_RETENTION_PROTOCOL = Path('reports/phase4-v1.1-dev-protocol.json')
TRACKED_SOLVER_MANIFEST = Path('reports/phase4_solver_corpus_v1_1.json')
APPROVAL_CONFIG = Path('configs/training/external-human-smoke.yaml')


def new_staging(root):
    staging = root / 'data/generated' / f'{STAGING_PREFIX}{uuid4().hex}'
    staging.mkdir(parents=True)
    return staging


def publish(staging_dir, target):
    target = Path(target)
    if target.exists():
        raise SystemExit(f'Refuse to overwrite existing artifact: {target}')
    target.parent.mkdir(parents=True, exist_ok=True)
    os.replace(staging_dir, target)
    return target


def run(root, args):
    command = [sys.executable, *args]
    print('RUN', ' '.join(str(a) for a in command), flush=True)
    subprocess.run(command, cwd=root, check=True)


def download(url, target):
    target = Path(target)
    if target.exists():
        raise SystemExit(f'Refuse to overwrite existing input: {target}')
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + '.part-' + uuid4().hex)
    with urllib.request.urlopen(url, timeout=120) as response, temporary.open('wb') as handle:
        shutil.copyfileobj(response, handle)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, target)
    return target


def fetch(root, inputs):
    fetched = []
    if 'gsm8k' in inputs:
        for url, relative in (
            (GSM8K_TRAIN_URL, 'data/raw/external-audit-20261012/gsm8k-train.jsonl'),
            (GSM8K_TEST_URL, 'data/raw/external-audit-20261012/gsm8k-test.jsonl'),
            (GSM8K_LICENSE_URL, 'data/raw/external-audit-20261012/gsm8k-LICENSE'),
        ):
            path = root / relative
            if path.exists():
                continue
            download(url, path)
            fetched.append(relative)
    if 'tokenizer' in inputs:
        from huggingface_hub import snapshot_download

        from qwenlean.artifacts import MODEL_FILES

        snapshot_download(MODEL, revision=REVISION, allow_patterns=list(MODEL_FILES))
        fetched.append('huggingface metadata/tokenizer allowlist')
    return fetched


def ensure_candidate(root, staging):
    target = root / 'data/generated/external-human-pilot-v1'
    expected = {a.key: a for a in ARTIFACTS}['candidate-corpus'].expected
    if (target / 'manifest.json').exists():
        measured = {'dataset_hash': jsonl_digest(target / 'candidates.jsonl'),
                    'manifest_hash': json_digest(target / 'manifest.json')}
        if measured != expected:
            raise SystemExit(f'Existing candidate corpus is corrupt: {measured}')
        print('REUSE', target)
        return target
    staged = staging / 'external-human-pilot-v1'
    run(root, ['scripts/import_external_reasoning.py',
               '--archive', 'data/raw/external-audit-20261012',
               '--output', str(staged), '--count', '768', '--dev-count', '64'])
    measured = {'dataset_hash': jsonl_digest(staged / 'candidates.jsonl'),
                'manifest_hash': json_digest(staged / 'manifest.json')}
    if measured != expected:
        raise SystemExit(f'Candidate corpus identity mismatch: {measured}')
    return publish(staged, target)


def freeze_dev(root, staging, corpus):
    retention = root / 'data/generated/procedural-v11-retention'
    if not (retention / 'protocol.json').exists():
        raise SystemExit('Procedural task corpus/retention cohort missing; run the procedural stage first')
    published = json.loads((root / TRACKED_DEV_PROTOCOL).read_text())
    if published['retention_protocol_hash'] != json_digest(retention / 'protocol.json'):
        raise SystemExit('Retention protocol differs from the published protocol')
    target = root / 'data/generated/external-human-v1-frozen-dev'
    if (target / 'protocol.json').exists():
        verify_frozen(target, published)
        print('REUSE', target)
        return target, None
    output = staging / 'external-human-v1-frozen-dev'
    report_path = staging / 'external-human-dev-protocol.json'
    run(root, ['scripts/freeze_external_dev.py',
               '--corpus', str(corpus),
               '--retention', str(retention), '--output', str(output),
               '--report', str(report_path)])
    verify_frozen(output, published)
    return publish(output, target), report_path


def verify_frozen(cohort, published):
    protocol = json.loads((cohort / 'protocol.json').read_text())
    comparison = {k: v for k, v in published.items() if k not in ('cohort_path', 'task_ids')}
    if protocol != comparison:
        differing = sorted(k for k in set(protocol) | set(comparison)
                           if protocol.get(k) != comparison.get(k))
        raise SystemExit(f'Frozen DEV protocol differs from the published cohort: {differing}')
    if jsonl_digest(cohort / 'tasks.jsonl') != published['task_hash']:
        raise SystemExit('Frozen DEV task hash differs')
    tasks = read_jsonl(cohort / 'tasks.jsonl')
    if [t['task_id'] for t in tasks] != published['task_ids']:
        raise SystemExit('Frozen DEV ordered task IDs differ')
    if len(tasks) != published['task_count']:
        raise SystemExit('Frozen DEV task count differs')
    return True


def build(root):
    staging = new_staging(root)
    candidate = ensure_candidate(root, staging)
    frozen, dev_report = freeze_dev(root, staging, candidate)
    if dev_report is not None:
        tracked = json.loads((root / TRACKED_DEV_PROTOCOL).read_text())
        regenerated = json.loads(dev_report.read_text())
        # Only the staging path may differ; every cohort identity field must agree.
        if ({k: v for k, v in regenerated.items() if k != 'cohort_path'}
                != {k: v for k, v in tracked.items() if k != 'cohort_path'}):
            raise SystemExit('Regenerated DEV protocol report differs from the tracked report')
        destination = root / 'data/generated' / 'external-human-dev-protocol.json'
        if destination.exists():
            raise SystemExit(f'Refuse to overwrite existing report copy: {destination}')
        os.replace(dev_report, destination)
        print('PUBLISHED', frozen, 'and', destination)
    try:
        staging.rmdir()
    except OSError:
        print('STAGING RETAINED', staging)
    return {'candidate': str(candidate), 'frozen_dev': str(frozen)}


def approve(root, qa_path, qa_version='v1', tracked_report=None):
    from qwenlean.training.qa_evidence import evidence as qa_evidence

    selected = qa_evidence(qa_version)
    qa_relative = qa_path or selected.path
    qa = root / qa_relative
    if not qa.exists():
        raise SystemExit(f'Publisher QA evidence {selected.version} is required but absent: {qa}')
    corpus = root / 'data/generated/external-human-pilot-v1'
    if not (corpus / 'manifest.json').exists():
        raise SystemExit('Candidate corpus missing; run build first')
    suffix = '' if qa_version == 'v1' else '-v2'
    staging = new_staging(root)
    pilot = staging / f'external-human-pilot-v1-approved{suffix}'
    smoke = staging / f'external-human-smoke8-v1{suffix}'
    run(root, ['scripts/approve_external_dataset.py', '--corpus', str(corpus),
               '--published-human-qa', str(qa_relative), '--output', str(pilot),
               '--config', str(APPROVAL_CONFIG), '--qa-evidence-version', qa_version])
    if qa_version == 'v1' and jsonl_digest(pilot / 'train.jsonl') != APPROVED_TRAIN_HASH:
        raise SystemExit('Approved TRAIN dataset differs from the tracked v1 hash')
    run(root, ['scripts/approve_external_dataset.py', '--corpus', str(corpus),
               '--published-human-qa', str(qa_relative), '--output', str(smoke),
               '--config', str(APPROVAL_CONFIG), '--limit', '8',
               '--qa-evidence-version', qa_version])
    if qa_version == 'v1':
        measured = {'dataset_hash': jsonl_digest(smoke / 'train.jsonl'),
                    'manifest_hash': json_digest(smoke / 'manifest.json')}
        if measured != {'dataset_hash': SMOKE_DATASET_HASH, 'manifest_hash': SMOKE_MANIFEST_HASH}:
            raise SystemExit(f'Smoke subset identity mismatch: {measured}')
    summary = {'evidence_version': qa_version, 'evidence': selected.as_record(),
               'config': str(APPROVAL_CONFIG),
               'candidate_archive_hash': json_digest(corpus / 'manifest.json')}
    for name, staged, expected in (('train', pilot, 768), ('smoke8', smoke, 8)):
        manifest = json.loads((staged / 'manifest.json').read_text())
        record = {'dataset_hash': jsonl_digest(staged / 'train.jsonl'),
                  'manifest_hash': digest(manifest),
                  'record_count': manifest.get('record_count'),
                  'publisher_qa_evidence': manifest.get('publisher_qa_evidence')}
        if (record['record_count'] != expected
                or record['publisher_qa_evidence'] != selected.as_record()):
            raise SystemExit(f'{name} approval evidence mismatch: {record}')
        summary[name] = record
    published = []
    for key, staged in (('train', pilot), ('smoke8', smoke)):
        final = root / 'data/processed' / staged.name
        final_reviews = final.parent / (final.name + '-publisher-qa.jsonl')
        # The approval script writes reviews beside its staging output; bind the
        # manifest to the eventual published path before anything is released.
        manifest = json.loads((staged / 'manifest.json').read_text())
        manifest['reviews_path'] = str(final_reviews.relative_to(root))
        write_json(staged / 'manifest.json', manifest)
        summary[key]['manifest_hash'] = digest(manifest)
        summary[key]['reviews_path'] = manifest['reviews_path']
        published.append(str(publish(staged, final)))
    # The generated review files are part of the approval evidence.
    for key, staged in (('train', pilot), ('smoke8', smoke)):
        review = staging / (staged.name + '-publisher-qa.jsonl')
        if review.exists():
            destination = root / 'data/processed' / review.name
            if destination.exists():
                raise SystemExit(f'Refuse to overwrite existing review archive: {destination}')
            os.replace(review, destination)
    summary['published'] = published
    if tracked_report:
        destination = root / tracked_report
        if destination.exists():
            raise SystemExit(f'Refuse to overwrite existing report: {destination}')
        write_json(destination, summary)
        summary['report'] = str(destination)
    return summary


def environment():
    return {'utc': datetime.now(timezone.utc).isoformat(),
            'platform': sys.platform, 'python': sys.version.split()[0],
            'git_head': subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT,
                                       capture_output=True, text=True).stdout.strip(),
            'git_dirty': bool(subprocess.run(['git', 'status', '--short'], cwd=ROOT,
                                             capture_output=True, text=True).stdout.strip()),
            'command': sys.argv[1:]}


def state():
    return inventory(ROOT)


def report(root, path, extra=None):
    payload = {'bootstrap_version': 'fresh-clone-cpu-v1', 'environment': environment(),
               'readiness': readiness(ROOT), 'artifacts': state(), **(extra or {})}
    path = Path(path)
    if path.exists():
        raise SystemExit(f'Refuse to overwrite existing manifest: {path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as handle:
        json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
        handle.write('\n')
    return payload


def summarize(extra=None):
    state_now = readiness(ROOT)
    payload = {'readiness': {k: v for k, v in state_now.items() if k != 'artifacts'},
               'artifacts': {k: {'stage': v['stage'], 'mismatched': v.get('mismatched')}
                             for k, v in state_now['artifacts'].items()},
               **(extra or {})}
    print(json.dumps(payload, indent=2, sort_keys=True))
    return state_now


def exit_code(state_now, command):
    corrupt = any(v['state'] == 'corrupt' for v in state_now['artifacts'].values())
    if corrupt:
        return 3
    if command == 'check' and not state_now['stock_dev_cohort_ready']:
        return 2
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', help='Write a new JSON manifest to this path')
    subs = parser.add_subparsers(dest='command', required=True)
    subs.add_parser('check')
    fetch_parser = subs.add_parser('fetch')
    fetch_parser.add_argument('--inputs', default='gsm8k,tokenizer')
    fetch_parser.add_argument('--weights', action='store_true',
                              help='Also fetch the audited weight shard (authorized model work only)')
    subs.add_parser('build')
    approve_parser = subs.add_parser('approve')
    approve_parser.add_argument('--published-human-qa',
                                help='Publisher QA evidence file; defaults to the selected version path')
    approve_parser.add_argument('--qa-evidence-version', choices=['v1', 'v2'], default='v1')
    approve_parser.add_argument('--tracked-report',
                                help='New tracked summary path for the approved pools')
    subs.add_parser('manifest')
    args = parser.parse_args()

    extra = None
    if args.command == 'check':
        state_now = summarize()
    elif args.command == 'fetch':
        inputs = {item.strip() for item in args.inputs.split(',') if item.strip()}
        if not inputs <= {'gsm8k', 'tokenizer'}:
            raise SystemExit(f'Unknown input selection: {sorted(inputs)}')
        fetched = fetch(ROOT, inputs)
        if args.weights:
            from huggingface_hub import snapshot_download

            from qwenlean.artifacts import WEIGHT_FILES

            snapshot_download(MODEL, revision=REVISION, allow_patterns=list(WEIGHT_FILES))
            fetched.append('audited weight shard')
        state_now = summarize({'fetched': fetched})
    elif args.command == 'build':
        extra = build(ROOT)
        state_now = summarize({'built': extra})
    elif args.command == 'approve':
        extra = approve(ROOT, args.published_human_qa, args.qa_evidence_version,
                        args.tracked_report)
        state_now = summarize({'approved': extra})
    else:
        state_now = summarize()

    manifest_path = Path(args.manifest) if args.manifest else (
        ROOT / 'data/generated/bootstrap' / f'manifest-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}.json')
    if not manifest_path.is_absolute():
        manifest_path = ROOT / manifest_path
    report(ROOT, manifest_path, extra)
    print('MANIFEST', manifest_path)
    return exit_code(state_now, args.command)


if __name__ == '__main__':
    sys.exit(main())

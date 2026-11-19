"""Frozen matched stock/adapter DEV cohort. One bounded workload under the lease."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from uuid import uuid4

import yaml

from qwenlean.datasets.prompts import render_task
from qwenlean.evaluation.single_job import evaluate_single, inspect_single
from qwenlean.evaluation.summary import summarize
from qwenlean.training.watchdog import set_phase
from qwenlean.utils.io import digest, read_jsonl, write_json, write_jsonl

GIB = 1024**3
INFERENCE_PROFILE = 'configs/evaluation/stock-dev-inference-supervised.yaml'
# Measured stock 2048-token inference RSS peak was 2.140 GB; require 2 GiB of
# admission headroom above the running reserve whatever profile is supplied.
INFERENCE_HEADROOM_BYTES = 2*GIB


def validate_resource_profile(profile, protocol):
    """Hard floors for any baseline supervision profile; a file cannot weaken them."""
    reserve = max(c.get('min_available_ram_bytes', 0) for c in protocol['configs'].values())
    if profile.get('workload') == 'inference_only_cuda' or 'min_free_vram_bytes' in profile:
        required = ('min_available_ram_bytes', 'training_admission_ram_bytes',
                    'max_start_swap_used_bytes', 'max_swap_used_growth_bytes',
                    'max_swap_out_delta_bytes', 'max_process_rss_bytes',
                    'max_training_wall_s', 'admission_free_vram_bytes',
                    'min_free_vram_bytes', 'device_index')
        if any(type(profile.get(k)) is not int or profile[k] < 0 for k in required):
            raise ValueError('CUDA resource profile must state every explicit integer limit')
        if (profile['min_available_ram_bytes'] < max(reserve, 4*GIB)
                or profile['training_admission_ram_bytes'] < max(8*GIB, profile['min_available_ram_bytes'])
                or profile['admission_free_vram_bytes'] < 8*GIB
                or profile['min_free_vram_bytes'] < 4*GIB
                or profile['max_start_swap_used_bytes'] > 2*GIB
                or profile['max_swap_used_growth_bytes'] > 128*1024**2
                or profile['max_swap_out_delta_bytes'] > 512*1024**2
                or profile['max_process_rss_bytes'] > 8*GIB
                or profile['max_training_wall_s'] > 900):
            raise ValueError('CUDA resource profile weakens a supervised safety limit')
        return profile
    required = ('min_available_ram_bytes', 'training_admission_ram_bytes', 'max_start_swap_used_bytes',
                'max_swap_used_growth_bytes', 'max_swap_out_delta_bytes', 'max_process_rss_bytes',
                'mlx_cache_limit_bytes', 'mlx_memory_limit_bytes', 'max_training_wall_s')
    if any(type(profile.get(k)) is not int or profile[k] <= 0 for k in required):
        raise ValueError('Baseline resource profile must state every positive integer limit')
    if (profile['min_available_ram_bytes'] < max(reserve, 4*GIB)
            or profile['training_admission_ram_bytes'] < profile['min_available_ram_bytes']+INFERENCE_HEADROOM_BYTES
            or profile['max_start_swap_used_bytes'] > 2*GIB
            or profile['max_swap_used_growth_bytes'] > 128*1024**2
            or profile['max_swap_out_delta_bytes'] > 512*1024**2
            or profile['max_process_rss_bytes'] > 3*GIB
            or profile['mlx_memory_limit_bytes'] > 3*GIB
            or profile['max_training_wall_s'] > 120):
        raise ValueError('Baseline resource profile weakens a supervised safety limit')
    return profile


def freeze(corpus, destination, corpus_binding=None):
    destination = Path(destination)
    if destination.exists():
        raise ValueError('Refuse to change frozen cohort')
    tasks = []
    for name in ('dev-id', 'dev-ood'):
        rows = read_jsonl(Path(corpus)/f'{name}.jsonl')
        for i in range(0, len(rows), 4):
            tasks.extend([render_task(rows[i], 'P2'), render_task(rows[i+3], 'P2')])
    base = yaml.safe_load(Path('configs/baseline.yaml').read_text())
    base.update(seed=20261012, max_output_tokens=2048, context_profile='mac-128k',
                prefill_step_size=512, prompt_policy='P2', replicates=1,
                min_available_ram_bytes=4*1024**3, loop_guard={'enabled': False})
    configs = {}
    for thinking in (True, False):
        name = 'thinking' if thinking else 'nonthinking'
        config = {**base, 'name': 'phase4-matched-'+name, 'enable_thinking': thinking}
        if not thinking:
            config['sampling'] = yaml.safe_load(Path('configs/nonthinking.yaml').read_text())['sampling']
        configs[name] = config
    if corpus_binding:
        # Task-only corpora cannot reproduce the historical target manifest hash.
        # Bind explicitly to the tracked historical manifest after checking that
        # the regenerated recipe identity agrees with it.
        from qwenlean.artifacts import SOLVER_MANIFEST_HASH

        binding = json.loads(Path(corpus_binding).read_text())
        regenerated = json.loads((Path(corpus)/'manifest.json').read_text())
        if digest(binding) != SOLVER_MANIFEST_HASH:
            raise ValueError('Corpus binding is not the tracked historical solver manifest')
        if (binding.get('dev_hashes') != regenerated.get('dev_hashes')
                or binding.get('generator_recipe') != regenerated.get('generator_recipe')
                or binding.get('source_hashes') != regenerated.get('source_hashes')
                or regenerated.get('training_targets_emitted') is not False):
            raise ValueError('Regenerated task recipe does not match the historical corpus')
        corpus_manifest_hash = digest(binding)
    else:
        corpus_manifest_hash = digest(json.loads((Path(corpus)/'manifest.json').read_text()))
    destination.mkdir(parents=True)
    write_jsonl(destination/'tasks.jsonl', tasks)
    write_json(destination/'protocol.json', {'status': 'frozen_before_training', 'task_hash': digest(tasks),
        'task_count': len(tasks), 'configs': configs, 'configs_hash': digest(configs),
        'corpus_manifest_hash': corpus_manifest_hash,
        'one_seed_limitation': 'Task-cluster paired comparisons; one replicate cannot estimate sampler variance.',
        'test_used': False, 'selection_rule': 'First and last structural complexity within each family/holdout; no model outcomes used'})


OVERLAY_ALLOWED = frozenset({
    'backend', 'device', 'device_index', 'dtype', 'precision', 'attn_implementation',
    'context_profile', 'prefill_strategy', 'telemetry', 'use_kernels'})
# Anything that could change the scientific contract is refused in an overlay.
OVERLAY_PROTECTED = frozenset({
    'model', 'revision', 'seed', 'max_output_tokens', 'sampling', 'prompt_policy',
    'replicates', 'enable_thinking', 'metrics', 'loop_guard', 'max_sequence_length'})
MAX_BATCH_JOBS = 4


def load_overlay(path):
    if not path:
        return None
    overlay = yaml.safe_load(Path(path).read_text())
    if not isinstance(overlay, dict) or not overlay:
        raise ValueError('Execution overlay must be a nonempty mapping')
    if set(overlay) & OVERLAY_PROTECTED:
        raise ValueError('Execution overlay attempted to change the frozen contract')
    unknown = set(overlay) - OVERLAY_ALLOWED
    if unknown:
        raise ValueError(f'Execution overlay may not set: {sorted(unknown)}')
    return overlay


def effective_config(frozen, overlay, adapter):
    from qwenlean.inference.context import DEFAULT_PROFILE, PROFILES

    config = dict(frozen)
    if overlay:
        frozen_limit = PROFILES[frozen.get('context_profile', DEFAULT_PROFILE)]
        for key, value in overlay.items():
            if key == 'context_profile' and PROFILES[value] != frozen_limit:
                raise ValueError('Execution overlay changed the operational context ceiling')
            config[key] = value
        config['frozen_config_hash'] = digest(frozen)
        config['execution_overlay_hash'] = digest(overlay)
    if adapter:
        config['adapter_path'] = adapter
    return config


def inspect_cohort(cohort, output, adapter=None, overlay=None):
    cohort, output = Path(cohort), Path(output)
    protocol = json.loads((cohort/'protocol.json').read_text())
    tasks = read_jsonl(cohort/'tasks.jsonl')
    if protocol['task_hash'] != digest(tasks) or protocol['configs_hash'] != digest(protocol['configs']):
        raise ValueError('Frozen protocol mismatch')
    contract = {'protocol_hash': digest(protocol), 'adapter': adapter}
    if overlay is not None:
        contract['execution_overlay_hash'] = digest(overlay)
        contract['frozen_configs_hash'] = protocol['configs_hash']
    if (output/'contract.json').exists() and json.loads((output/'contract.json').read_text()) != contract:
        raise ValueError('Evaluation contract changed')
    model_info = json.loads((output/'model.json').read_text()) if (output/'model.json').exists() else None
    records, failures, pending = [], [], []
    for mode, frozen in protocol['configs'].items():
        config = effective_config(frozen, overlay, adapter)
        for i, task in enumerate(tasks):
            item = inspect_single(task, config, output/mode/f'{i:03d}', model_info)
            failures += [{'mode': mode, 'task_id': task['task_id'], **f} for f in item['failed_attempts']]
            if item['record']:
                row = {**item['record'], 'phase4_mode': mode}
                records.append(row)
                model_info = row['model_identifier'] if model_info is None else model_info
            else:
                pending.append({'mode': mode, 'index': i, 'task': task, 'config': config, 'prior_status': item['status']})
    result = {'status': 'complete' if not pending else 'incomplete', 'contract': contract,
              'completed_jobs': len(records), 'planned_jobs': len(tasks)*len(protocol['configs']),
              'infrastructure_failed_attempts': failures, 'accuracy': None}
    if overlay is not None:
        result['execution'] = {'overlay_hash': digest(overlay),
                               'backend': overlay.get('backend'),
                               'device': overlay.get('device'),
                               'frozen_configs_hash': protocol['configs_hash']}
    events = []
    for path in sorted((output/'supervision').glob('*/*.json')):
        if path.name == 'resource-admission.json':
            event = json.loads(path.read_text())
            if event['status'] != 'admitted':
                events.append({'path': str(path), 'kind': 'resource_admission_refused', 'record': event})
        elif path.name in ('watchdog-stop.json', 'watchdog-supervisor-stop.json', 'watchdog-final-stop.json'):
            events.append({'path': str(path), 'kind': 'resource_stopped_invocation',
                           'record': json.loads(path.read_text())})
    result['resource_events'] = events
    if not pending:
        result['modes'] = {m: summarize([r for r in records if r['phase4_mode'] == m]) for m in protocol['configs']}
    return result, records, pending


def make_backend(config, resource_config):
    """Import the device framework only after admission has passed."""
    if config.get('backend') == 'torch-cuda':
        from qwenlean.inference.torch_backend import TorchCUDABackend

        return TorchCUDABackend(config), (lambda: None)
    if config.get('backend') == 'mlx':
        import mlx.core as mx

        from qwenlean.inference.mlx_backend import MLXBackend

        old_cache = mx.set_cache_limit(resource_config['mlx_cache_limit_bytes'])
        old_memory = mx.set_memory_limit(resource_config['mlx_memory_limit_bytes'])
        backend = MLXBackend(config)

        def release():
            mx.clear_cache()
            mx.set_cache_limit(old_cache)
            mx.set_memory_limit(old_memory)

        return backend, release
    raise ValueError(f"Unsupported backend: {config.get('backend')}")


def run(cohort, output, adapter=None, batch_jobs=2, retry_failed=False,
        resource_profile=INFERENCE_PROFILE, overlay_path=None, qualify_tasks=None):
    from qwenlean.training.watchdog import durable_json, training_watchdog
    from qwenlean.utils.process_lock import model_process_lock

    overlay = load_overlay(overlay_path)
    if qualify_tasks is not None and (type(qualify_tasks) is not int or not 1 <= qualify_tasks <= 2):
        raise ValueError('Qualification covers one or two frozen tasks in both modes')
    limit = 2 * (qualify_tasks or 0) or MAX_BATCH_JOBS
    if type(batch_jobs) is not int or not 1 <= batch_jobs <= limit:
        raise ValueError(f'Bounded baseline invocation permits 1..{limit} new jobs')
    cohort, output = Path(cohort), Path(output)
    # The lease is held for inspection, contract/progress publication and the
    # supervised workload; no record may claim ownership while it is unleased.
    with model_process_lock():
        result, rows, pending = inspect_cohort(cohort, output, adapter, overlay)
        output.mkdir(parents=True, exist_ok=True)
        if not (output/'contract.json').exists():
            write_json(output/'contract.json', result['contract'])
        if qualify_tasks is not None:
            # Qualification is a subset of the frozen plan; on resume the
            # already-completed jobs are simply no longer pending.
            if qualify_tasks * 2 > result['planned_jobs']:
                raise ValueError('Qualification exceeds the frozen cohort')
            pending = sorted((job for job in pending if job['index'] < qualify_tasks),
                             key=lambda job: (job['index'], job['mode']))
            if not (output/'qualification.json').exists():
                write_json(output/'qualification.json', {
                    'tasks': qualify_tasks, 'jobs': qualify_tasks*2,
                    'task_ids': sorted({job['task']['task_id'] for job in pending}),
                    'modes': sorted({job['mode'] for job in pending}),
                    'frozen_protocol_hash': result['contract']['protocol_hash']})
        write_json(output/'progress.json', {**result, 'supervised': False,
                                            'qualification': qualify_tasks is not None})
        if not pending:
            return result
        if any(j['prior_status'] == 'failed' for j in pending[:batch_jobs]) and not retry_failed:
            raise ValueError('Failed job preserved; --retry-failed explicitly permits a new unique attempt')
        protocol = json.loads((cohort/'protocol.json').read_text())
        resource_config = validate_resource_profile(yaml.safe_load(Path(resource_profile).read_text()), protocol)
        safety_hash = digest(resource_config)
        safety_path = output/'resource-contract.json'
        if safety_path.exists() and json.loads(safety_path.read_text())['config_hash'] != safety_hash:
            raise ValueError('Baseline operational resource policy changed')
        if not safety_path.exists():
            write_json(safety_path, {'config_hash': safety_hash, 'config': resource_config,
                                    'profile_path': str(resource_profile),
                                    'execution_overlay_hash': digest(overlay) if overlay else None,
                                    'frozen_protocol_unchanged': True,
                                    'batch_jobs_max': MAX_BATCH_JOBS})
        invocation = output/'supervision'/uuid4().hex
        invocation.mkdir(parents=True)
        with training_watchdog(resource_config, invocation):
            session = json.loads((invocation/'watchdog-ready.json').read_text())['session_id']
            initial = pending[0]['config']
            set_phase(invocation, 'model_loading', backend=initial.get('backend'))
            backend, release = make_backend(initial, resource_config)
            try:
                with backend:
                    saved = output/'model.json'
                    if saved.exists() and json.loads(saved.read_text()) != backend.model_info:
                        raise ValueError('Loaded stock/adapter model differs from bound baseline model')
                    if not saved.exists():
                        write_json(saved, backend.model_info)
                    for job in pending[:batch_jobs]:
                        set_phase(invocation, 'inference', task_id=job['task']['task_id'],
                                  mode=job['mode'], watchdog_session=session)
                        evaluate_single(backend, job['task'], job['config'],
                                        output/job['mode']/f"{job['index']:03d}",
                                        retry_failed=retry_failed)
                        current, records, _ = inspect_cohort(cohort, output, adapter, overlay)
                        write_jsonl(output/'records.jsonl', records)
                        status = ('complete_pending_supervision_exit'
                                  if current['status'] == 'complete' else current['status'])
                        write_json(output/'progress.json', {
                            **current, 'status': status, 'supervised': True,
                            'watchdog_session': session})
            finally:
                release()
        result, rows, _ = inspect_cohort(cohort, output, adapter, overlay)
        write_jsonl(output/'records.jsonl', rows)
        # A complete-looking progress record is only published after clean exit.
        write_json(output/'progress.json', {**result, 'supervised': False,
                                            'supervision_exited_cleanly': True})
        if result['status'] == 'complete':
            durable_json(output/'report.json', result)
        return result


def serial(cohort, output, adapter=None, batch_jobs=1, resource_profile=INFERENCE_PROFILE,
           max_invocations=112, overlay_path=None):
    """Serial bounded invocations, each a new process with its own fresh admission.

    This parent never imports a device framework or holds the lease. The first
    refusal, resource stop or failed job ends the sequence: nothing is retried.
    """
    if type(max_invocations) is not int or not 1 <= max_invocations <= 112:
        raise ValueError('Serial baseline permits 1..112 invocations')
    overlay = load_overlay(overlay_path)
    command = [sys.executable, str(Path(__file__).resolve()), '--cohort', str(cohort), '--output', str(output),
               '--batch-jobs', str(batch_jobs), '--resource-profile', str(resource_profile)]
    if adapter:
        command += ['--adapter', str(adapter)]
    if overlay_path:
        command += ['--overlay', str(overlay_path)]
    for started in range(max_invocations):
        if inspect_cohort(cohort, output, adapter, overlay)[0]['status'] == 'complete':
            return {'status': 'complete', 'invocations': started}
        code = subprocess.call(command, stdout=subprocess.DEVNULL)
        if code != 0:
            return {'status': 'stopped_without_retry', 'invocations': started+1, 'exit_code': code}
    final = inspect_cohort(cohort, output, adapter, overlay)[0]['status']
    return {'status': final, 'invocations': max_invocations}


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--corpus')
    p.add_argument('--cohort', required=True)
    p.add_argument('--output')
    p.add_argument('--adapter')
    p.add_argument('--overlay', help='Hashed execution overlay (device/backend settings only)')
    p.add_argument('--freeze', action='store_true')
    p.add_argument('--corpus-binding',
                   help='Tracked historical solver manifest for a task-only corpus')
    p.add_argument('--inspect', action='store_true', help='CPU-only saved-job inventory; no model loading')
    p.add_argument('--retry-failed', action='store_true')
    p.add_argument('--batch-jobs', type=int, default=2)
    p.add_argument('--resource-profile', default=INFERENCE_PROFILE,
                   help='Supervision limits; validated against hard floors and bound to the output')
    p.add_argument('--serial-invocations', type=int,
                   help='Run up to N fresh single-batch processes; stop at the first refusal or failure')
    p.add_argument('--qualify', type=int, metavar='TASKS',
                   help='Bounded qualification over the first TASKS frozen tasks in both modes (max 2)')
    a = p.parse_args()
    if a.serial_invocations:
        if a.retry_failed or a.freeze or a.inspect or a.qualify:
            raise SystemExit('--serial-invocations never retries, freezes, inspects or qualifies')
        outcome = serial(a.cohort, a.output, a.adapter, a.batch_jobs, a.resource_profile,
                         a.serial_invocations, a.overlay)
        print(json.dumps(outcome, indent=2))
        raise SystemExit(0 if outcome['status'] == 'complete' else 2)
    if a.freeze:
        freeze(a.corpus, a.cohort, a.corpus_binding)
    elif a.inspect:
        print(json.dumps(inspect_cohort(a.cohort, a.output, a.adapter, load_overlay(a.overlay))[0], indent=2))
    else:
        print(json.dumps(run(a.cohort, a.output, a.adapter, a.batch_jobs, a.retry_failed,
                             a.resource_profile, a.overlay, a.qualify), indent=2))

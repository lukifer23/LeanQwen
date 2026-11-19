"""CUDA qualification: environment, exact weights, text loader, cache behavior.

This is the first real CUDA invocation and loads the pinned 1.75 GB checkpoint.
It refuses to run while the repository lease is held by another model workload
and writes new evidence only to a non-existent path.
"""

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from qwenlean.artifacts import MODEL, REVISION, tokenizer_status
from qwenlean.evaluation import telemetry
from qwenlean.inference.context import PROFILES
from qwenlean.inference.tokens import THINKING_PREFILL
from qwenlean.inference.torch_backend import TorchCUDABackend
from qwenlean.utils.io import digest
from qwenlean.utils.process_lock import model_process_lock

CACHE_CHECK_ATOL = 2e-3


def preflight_config():
    return {
        'name': 'cuda-qualification', 'backend': 'torch-cuda', 'device': 'cuda:0',
        'model': MODEL, 'revision': REVISION, 'seed': 20261012,
        'context_profile': 'runtime-128k', 'enable_thinking': True,
        'max_output_tokens': 8, 'prompt_policy': 'P2',
        'min_available_ram_bytes': 4*1024**3,
        'sampling': {'temperature': 0.0, 'top_p': 1.0, 'top_k': 0, 'min_p': 0.0,
                     'presence_penalty': 0.0, 'repetition_penalty': 1.0},
        'loop_guard': {'enabled': False},
    }


def environment_checks():
    environment = telemetry.cuda_environment()
    if not environment['available']:
        raise SystemExit(
            'CUDA unavailable. In WSL run `nvidia-smi` (or /usr/lib/wsl/lib/nvidia-smi), '
            'confirm the Windows NVIDIA driver exposes the GPU, then `uv sync --frozen --extra cuda`. '
            f"torch={environment.get('torch')} torch_cuda={environment.get('torch_cuda')}")
    if not environment['bf16_supported']:
        raise SystemExit(f"Device {environment['name']} lacks native bfloat16")
    snapshot = telemetry.device_snapshot(environment['index'])
    return {'torch_environment': environment, 'device_snapshot': snapshot}


def artifact_checks():
    status = tokenizer_status()
    if status['state'] != 'present':
        raise SystemExit(f"Pinned metadata/tokenizer missing or corrupt: {status}")
    if not status['weights_present']:
        raise SystemExit('Audited weight shard is not cached; run bootstrap fetch --weights')
    return {name: {'sha256': data['sha256'], 'bytes': data['bytes']}
            for name, data in status['files'].items()} | {
        'directory': status['directory']}


def _apply_precision(model):
    import torch

    for name, parameter in model.named_parameters():
        if name.endswith('A_log') or name.endswith('dt_bias'):
            parameter.data = parameter.data.float()
        else:
            parameter.data = parameter.data.to(torch.bfloat16)


def model_checks(backend, config):
    text_config = backend.original_text_config
    layer_types = text_config['layer_types']
    if (len(layer_types) != 24 or text_config['num_hidden_layers'] != 24
            or layer_types[22] != 'linear_attention' or layer_types[23] != 'full_attention'):
        raise SystemExit(f'Unexpected layer topology: {layer_types}')
    if text_config['max_position_embeddings'] != 262144:
        raise SystemExit('Original context metadata changed')
    if backend.eos_ids != {248044, 248046}:
        raise SystemExit(f'Audited EOS set changed: {sorted(backend.eos_ids)}')
    if text_config.get('rope_parameters') is None:
        raise SystemExit('Original RoPE metadata missing')
    report = backend.loading_report
    if report['missing_tensors'] or report['unexpected_tensors']:
        raise SystemExit('Loader did not account for every text tensor')
    if 'torch.float32' not in report['parameter_dtypes'] or \
            not any(dtype in ('torch.bfloat16',) for dtype in report['parameter_dtypes']):
        raise SystemExit(f'Unexpected parameter dtypes: {report["parameter_dtypes"]}')

    import torch

    model = backend.model
    ids = torch.tensor([[10, 11, 12, 13, 14, 15, 16, 17]], dtype=torch.long,
                       device=backend.device)
    with torch.inference_mode():
        first = model(input_ids=ids, use_cache=False).logits.float()
        second = model(input_ids=ids, use_cache=False).logits.float()
    repeat_exact = bool(torch.equal(first, second))
    if not repeat_exact:
        raise SystemExit('Repeated deterministic forward differs on the same input')
    del first, second

    # Cached versus uncached hybrid-cache equivalence in float32.
    model.float()
    try:
        prefix, last = ids[:, :-1], ids[:, -1:]
        with torch.inference_mode():
            full = model(input_ids=ids, use_cache=False).logits[:, -1, :].float()
            prefill = model(input_ids=prefix, use_cache=True)
            step = model(input_ids=last, past_key_values=prefill.past_key_values,
                         use_cache=True)
            cached = step.logits[:, -1, :].float()
        difference = (full - cached).abs().max().item()
        top1_equal = bool(torch.equal(full.argmax(-1), cached.argmax(-1)))
        cache_ok = difference <= CACHE_CHECK_ATOL and top1_equal
        del full, cached, prefill, step
    finally:
        _apply_precision(model)
    if not cache_ok:
        raise SystemExit(f'Cached/uncached logits differ: max_abs={difference} top1_equal={top1_equal}')

    rendered_thinking = backend.tokenizer.apply_chat_template(
        [{'role': 'user', 'content': 'Compute 17 * 23.'}], tokenize=False,
        add_generation_prompt=True, enable_thinking=True)
    rendered_nonthinking = backend.tokenizer.apply_chat_template(
        [{'role': 'user', 'content': 'Compute 17 * 23.'}], tokenize=False,
        add_generation_prompt=True, enable_thinking=False)
    if not rendered_thinking.endswith(THINKING_PREFILL):
        raise SystemExit('Pinned thinking prefill missing from the CUDA path')
    if rendered_nonthinking.endswith(THINKING_PREFILL):
        raise SystemExit('Non-thinking template contains the thinking prefill')
    templates = {
        'thinking': {'prompt_tokens': len(backend.tokenizer.encode(
            rendered_thinking, add_special_tokens=False)), 'ends_with_thinking_prefill': True},
        'nonthinking': {'prompt_tokens': len(backend.tokenizer.encode(
            rendered_nonthinking, add_special_tokens=False)), 'ends_with_thinking_prefill': False},
    }
    prompt_ids = backend.tokenizer.encode(rendered_thinking, add_special_tokens=False)
    greedy = backend.generate_tokens(prompt_ids, config['seed'], config)
    return {
        'layer_types': layer_types,
        'context_window_tokens': text_config['max_position_embeddings'],
        'rope_parameters': text_config['rope_parameters'],
        'loading': report,
        'repeat_forward_exact': repeat_exact,
        'cache_check': {'max_abs_diff': difference, 'top1_equal': top1_equal,
                        'atol': CACHE_CHECK_ATOL, 'dtype': 'float32',
                        'cache_impl': 'DynamicCache (hybrid recurrent + KV)'},
        'templates': templates,
        'greedy_probe': {'token_ids': greedy['token_ids'],
                         'termination_reason': greedy['termination_reason'],
                         'prompt_tokens': greedy['prompt_tokens'],
                         'device_peak_bytes': greedy['device_peak_bytes']},
    }


def run(output, check_only):
    output = Path(output)
    if output.exists():
        raise SystemExit(f'Refuse existing CUDA preflight evidence: {output}')
    result = {
        'status': 'check_only' if check_only else 'pending',
        'observed_utc': datetime.now(timezone.utc).isoformat(),
        'git_head': subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True,
                                   text=True).stdout.strip(),
        'model': MODEL, 'revision': REVISION,
        'profiles': {name: PROFILES[name] for name in ('runtime-128k', 'runtime-100k', 'native-262k')},
    }
    result['environment'] = environment_checks()
    result['artifacts'] = artifact_checks()
    if check_only:
        return result
    config = preflight_config()
    result['config'] = config
    with model_process_lock(), TorchCUDABackend(config) as backend:
        result['model_info'] = backend.model_info
        result['checks'] = model_checks(backend, config)
    result['status'] = 'qualified'
    result['config_hash'] = digest(config)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', help='New evidence JSON; required unless --check-only')
    parser.add_argument('--check-only', action='store_true',
                        help='Environment and artifact checks without loading weights')
    args = parser.parse_args()
    if not args.output and not args.check_only:
        parser.error('--output is required for the qualification run')
    result = run(args.output or 'unused', args.check_only)
    if args.output:
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('x') as handle:
            json.dump(result, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write('\n')
        print('PREFLIGHT', path)
    print(json.dumps({'status': result['status'],
                      'environment': result.get('environment'),
                      'artifacts': 'verified'}, indent=2, sort_keys=True))
    return 0 if result['status'] in {'check_only', 'qualified'} else 2


if __name__ == '__main__':
    sys.exit(main())

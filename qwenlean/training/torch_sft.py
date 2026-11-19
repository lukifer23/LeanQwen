"""Supervised CUDA masked LoRA SFT: four real updates, save, reload, verify."""

import gc
import json
import os
import random
import time
from pathlib import Path

import psutil
import torch
from peft import LoraConfig, PeftModel, get_peft_model

from qwenlean.datasets.prompts import render_task
from qwenlean.evaluation import telemetry
from qwenlean.inference.parsing import parse_tokens
from qwenlean.inference.torch_backend import TorchCUDABackend
from qwenlean.scoring.exact import score
from qwenlean.training.quality import (
    load_approved_training_inputs,
    validate_parent_sources,
    validate_training_pool,
)
from qwenlean.training.torch_checkpoint import (
    adapter_fingerprint,
    adapter_state,
    audited_adapter_tensors,
    frozen_base_fingerprint,
    state_fingerprint,
)
from qwenlean.training.torch_loss import response_loss, supervision_labels
from qwenlean.training.watchdog import require_active_watchdog, set_phase, training_watchdog
from qwenlean.utils.environment import environment_manifest
from qwenlean.utils.io import digest, read_jsonl, write_json, write_jsonl
from qwenlean.utils.process_lock import model_process_lock

TARGET_SUFFIXES = ('linear_attn.in_proj_qkv', 'self_attn.q_proj', 'self_attn.v_proj')
TARGET_LAYERS = (22, 23)
LOSS_CONTRACT = 'response-only-full-vocab-fp32-ce-v1'


def lora_config(config):
    parameters = config['lora_parameters']
    rank, scale = parameters['rank'], parameters['scale']
    alpha = rank * scale
    if alpha != int(alpha) or alpha <= 0:
        raise ValueError('Effective LoRA multiplier must produce a positive integer alpha')
    return LoraConfig(
        r=rank, lora_alpha=int(alpha), lora_dropout=parameters['dropout'], bias='none',
        target_modules=list(parameters['keys']), layers_to_transform=list(TARGET_LAYERS),
        layers_pattern='layers', task_type='CAUSAL_LM'), int(alpha)


def attach(model, config):
    peft_config, alpha = lora_config(config)
    adapted = get_peft_model(model, peft_config)
    adapted.train()
    # bf16 optimizer updates at lr 1e-4 would round to zero; adapters train in
    # fp32 while the frozen base stays bf16. PEFT casts adapter inputs/outputs.
    for name, parameter in adapted.named_parameters():
        if parameter.requires_grad:
            parameter.data = parameter.data.float()
    trainable = {name: parameter for name, parameter in adapted.named_parameters()
                 if parameter.requires_grad}
    expected = set()
    for identifier, parameter in adapted.named_parameters():
        for layer in TARGET_LAYERS:
            for suffix in TARGET_SUFFIXES:
                if f'.layers.{layer}.{suffix}.lora_' in identifier:
                    expected.add(identifier)
    if set(trainable) != expected or len(trainable) != 6:
        raise RuntimeError(f'Adapter targeting mismatch: {sorted(set(trainable) ^ expected)}')
    module_names = sorted({identifier.split('.lora_')[0] for identifier in trainable})
    if module_names != sorted([
            'base_model.model.model.layers.22.linear_attn.in_proj_qkv',
            'base_model.model.model.layers.23.self_attn.q_proj',
            'base_model.model.model.layers.23.self_attn.v_proj']):
        raise RuntimeError(f'Unexpected adapter modules: {module_names}')
    if any(parameter.requires_grad for name, parameter in adapted.named_parameters()
           if name not in trainable):
        raise RuntimeError('Base model parameters are not fully frozen')
    return adapted, {
        'adapter_format': 'peft-lora',
        'target_modules': list(config['lora_parameters']['keys']),
        'layers_to_transform': list(TARGET_LAYERS),
        'layers_pattern': 'layers',
        'trainable_parameters': sum(int(p.numel()) for p in trainable.values()),
        'trainable_names': sorted(trainable),
        'rank': config['lora_parameters']['rank'],
        'lora_alpha': alpha,
        'effective_multiplier': alpha / config['lora_parameters']['rank'],
        'dropout': config['lora_parameters']['dropout'],
        'bias': 'none',
        'adapter_dtype': 'torch.float32',
        'base_dtype': 'torch.bfloat16',
    }


def train(config, dataset, quality_manifest, output):
    rows, quality = load_approved_training_inputs(config, dataset, quality_manifest)
    output = Path(output)
    if output.exists():
        raise ValueError('Refuse existing adapter output; optimizer resume is not implemented')
    with model_process_lock():
        output.mkdir(parents=True, exist_ok=False)
        write_json(output/'config.json', config)
        write_json(output/'quality_manifest.json', quality)
        write_json(output/'environment.json', environment_manifest())
        write_json(output/'completion.json', {'status': 'initializing'})
        try:
            with training_watchdog(config, output):
                report = _train(config, rows, output)
            write_json(output/'smoke_report.json', report)
            write_json(output/'completion.json', {
                'status': 'complete', 'optimizer_steps': config['steps']})
            return report
        except BaseException as exc:
            write_json(output/'completion.json', {
                'status': 'failed', 'error_type': type(exc).__name__, 'error': str(exc)})
            raise


def _verified_rows(rows, cfg, tokenizer, eos_ids):
    for row in rows:
        formatted = tokenizer.apply_chat_template(
            [{'role': 'user', 'content': row['prompt']}], tokenize=False,
            add_generation_prompt=True, enable_thinking=True)
        if tokenizer.encode(formatted, add_special_tokens=False) != row['prompt_token_ids']:
            raise ValueError('Saved prompt IDs differ from the official thinking template')
        if row['target_token_ids'][-1] not in eos_ids:
            raise ValueError('Training target lacks a preserved Qwen EOS token')
        if any(token in eos_ids for token in row['target_token_ids'][:-1]):
            raise ValueError('EOS appears before the end of a supervised target')
        parsed = parse_tokens(row['target_token_ids'], tokenizer, True)
        if (parsed.parse_status != 'complete'
                or not score(parsed.final, row['expected'], cfg['prompt_policy'])['correct']):
            raise ValueError('Supervised target must close reasoning and preserve the answer')
        if len(row['prompt_token_ids']) + len(row['target_token_ids']) > cfg['max_sequence_length']:
            raise ValueError('Example exceeds the training sequence bound')


def _train(cfg, rows, output):
    quality = json.loads((output/'quality_manifest.json').read_text())
    validate_training_pool(rows, quality, cfg)
    validate_parent_sources(rows, quality, cfg)
    require_active_watchdog(output)
    if type(cfg.get('batch_size')) is not int or cfg['batch_size'] != 1:
        raise ValueError('CUDA smoke trains exactly one unpadded sequence at a time')
    if cfg.get('gradient_accumulation') != 1:
        raise ValueError('CUDA smoke requires gradient accumulation one')
    torch.manual_seed(cfg['seed'])
    torch.cuda.manual_seed_all(cfg['seed'])
    rng = random.Random(cfg['seed'])
    set_phase(output, 'model_loading', backend='torch-cuda')
    backend = TorchCUDABackend(cfg)
    try:
        tokenizer = backend.tokenizer
        _verified_rows(rows, cfg, tokenizer, backend.eos_ids)
        base_before = frozen_base_fingerprint(backend.model)
        write_json(output/'frozen-base-before.json', {'fingerprint': base_before})
        model, targeting = attach(backend.model, cfg)
        before_hash = adapter_fingerprint(model)
        write_json(output/'initial-adapter.json', {'adapter_fingerprint': before_hash, **targeting})
        initial = {name: parameter.detach().clone()
                   for name, parameter in model.named_parameters() if parameter.requires_grad}
        optimizer = torch.optim.AdamW(
            [parameter for parameter in model.parameters() if parameter.requires_grad],
            lr=cfg['learning_rate'], weight_decay=cfg.get('weight_decay', 0.01))
        telemetry.reset_peaks()
        process = psutil.Process()
        logs, order, training_start = [], list(range(len(rows))), time.perf_counter()
        rng.shuffle(order)
        for step in range(1, cfg['steps']+1):
            row = rows[order[(step-1) % len(order)]]
            tokens, labels = supervision_labels(row['prompt_token_ids'], row['target_token_ids'])
            input_ids = torch.tensor([tokens], dtype=torch.long, device=backend.device)
            set_phase(output, 'gradient', step=step, task_id=row['task_id'],
                      sequence_length=len(tokens), supervised_tokens=len(row['target_token_ids']))
            started = time.perf_counter()
            logits = model(input_ids=input_ids, use_cache=False).logits
            loss = response_loss(logits, tokens, labels)
            loss.backward()
            gradients = [parameter.grad for parameter in model.parameters()
                         if parameter.requires_grad]
            if not bool(torch.isfinite(loss)) or any(
                    gradient is None or not bool(torch.isfinite(gradient).all())
                    for gradient in gradients):
                raise RuntimeError('Non-finite training loss or gradients')
            if not any(gradient is not None and bool(torch.any(gradient != 0))
                       for gradient in gradients):
                raise RuntimeError('All adapter gradients are zero')
            gradient_fingerprint = state_fingerprint({
                f'gradient.{index}': gradient for index, gradient in enumerate(gradients)})
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
            set_phase(output, 'gradient_completed', step=step, task_id=row['task_id'])
            memory = telemetry.torch_memory()
            log = {
                'step': step, 'optimizer_steps': step, 'task_id': row['task_id'],
                'loss': float(loss.item()), 'finite_gradients': True,
                'gradient_fingerprint': gradient_fingerprint,
                'supervised_tokens': len(row['target_token_ids']),
                'sequence_length': len(tokens),
                'step_s': elapsed,
                'supervised_tokens_per_second': len(row['target_token_ids'])/elapsed,
                'adapter_fingerprint': adapter_fingerprint(model),
                **memory,
                'rss_bytes': process.memory_info().rss,
                'system_available_ram_bytes': psutil.virtual_memory().available,
            }
            log['adapter_changed_from_initial'] = log['adapter_fingerprint'] != before_hash
            logs.append(log)
            with (output/'loss.jsonl').open('a') as handle:
                handle.write(json.dumps(log, allow_nan=False) + '\n')
                handle.flush()
                os.fsync(handle.fileno())
            print(f"CUDA SFT step {step}/{cfg['steps']} loss={log['loss']:.5f} "
                  f"{elapsed:.2f}s peak={memory['peak_reserved_bytes']/1e9:.2f}GB", flush=True)
            if step % cfg['checkpoint_every'] == 0 or step == cfg['steps']:
                from safetensors.torch import save_file

                save_file(dict(adapter_state(model)), str(output/f'step-{step:06d}.safetensors'))
            del gradients, logits, loss, input_ids
            gc.collect()
            torch.cuda.empty_cache()
        training_s = time.perf_counter() - training_start
        leaves = {name: parameter for name, parameter in model.named_parameters()
                  if parameter.requires_grad}
        changed = [name for name, parameter in leaves.items()
                   if not torch.equal(parameter.detach(), initial[name])]
        after_hash = adapter_fingerprint(model)
        if not changed or after_hash == before_hash:
            raise RuntimeError('Optimizer did not change adapter weights')
        base_after = frozen_base_fingerprint(model)
        if base_after != base_before:
            raise RuntimeError('Frozen base weights changed during training')
        write_json(output/'frozen-base-after.json', {'fingerprint': base_after})
        model.save_pretrained(output/'adapter')
        (output/'adapter'/'identity.json').write_text(json.dumps({
            'base_model': cfg['model'], 'revision': cfg['revision'],
            'adapter_format': 'peft-lora', **targeting}, indent=2, sort_keys=True) + '\n')
        audited = audited_adapter_tensors(output)
        model.eval()
        equivalence_ids = torch.tensor([rows[0]['prompt_token_ids'][:32]],
                                       dtype=torch.long, device=backend.device)
        with torch.no_grad():
            before_logits = model(input_ids=equivalence_ids, use_cache=False).logits[:, -1, :].float()
        pre_reload = {'fingerprint': state_fingerprint({'logits': before_logits}),
                      'top1': int(before_logits.argmax(-1).item())}
        del before_logits
        set_phase(output, 'original_model_release')
        del model, optimizer, leaves, initial
        backend.close()
        backend = None
        gc.collect()
        torch.cuda.empty_cache()
        set_phase(output, 'fresh_model_reload')
        reloaded = TorchCUDABackend(cfg)
        try:
            peft = PeftModel.from_pretrained(reloaded.model, output/'adapter')
            peft.eval()
            reloaded.model = peft
            reloaded.model_info.update(
                adapter_format='peft-lora',
                adapter_file_sha256=audited['file_sha256'],
                weights_identifier=reloaded.model_info['weights_identifier'] + ':adapter:' + audited['file_sha256'])
            reloaded_hash = adapter_fingerprint(peft)
            base_reloaded = frozen_base_fingerprint(peft)
            if reloaded_hash != after_hash or base_reloaded != base_before:
                raise RuntimeError('Reloaded adapter or frozen base fingerprint differs')
            with torch.no_grad():
                after_logits = peft(input_ids=equivalence_ids, use_cache=False).logits[:, -1, :].float()
            exact = (state_fingerprint({'logits': after_logits}) == pre_reload['fingerprint']
                     and int(after_logits.argmax(-1).item()) == pre_reload['top1'])
            if not exact:
                raise RuntimeError('Reloaded adapter logits differ on the fixed prefix')
            smoke_rows = []
            tasks = read_jsonl('data/splits/procedural-v2/dev.jsonl')
            for family in ('arithmetic', 'state_machine'):
                source = next(task for task in tasks
                              if task['family'] == family and task['difficulty'] == 'trivial')
                task = render_task(source, cfg['prompt_policy'])
                generation = {**cfg, 'enable_thinking': True, 'max_output_tokens': 512,
                              'loop_guard': {'enabled': False}}
                set_phase(output, 'fresh_inference', family=family)
                result = reloaded.generate(task['prompt'], cfg['seed'], generation)
                if result['termination_reason'] not in {'eos', 'max_output_tokens'}:
                    raise RuntimeError('Reload inference failed; cannot publish a smoke pass')
                parsed = parse_tokens(result['token_ids'], reloaded.tokenizer, True)
                smoke_rows.append({**task, **result, **{
                    key: value for key, value in vars(parsed).items() if key != 'reasoning_ids'},
                    **score(parsed.final, task['expected'], cfg['prompt_policy']),
                    'pipeline_sanity_only': True, 'adapter_fingerprint': after_hash})
                write_jsonl(output/'dev-smoke.jsonl', smoke_rows)
            report = {
                'status': 'optimizer_save_reload_generate_ok', 'backend': 'torch-cuda',
                'adapter_format': 'peft-lora', 'optimizer_steps': cfg['steps'],
                'config': cfg, **targeting, 'examples': len(rows),
                'dataset_hash': digest(rows),
                'sequence_lengths': [len(row['prompt_token_ids']) + len(row['target_token_ids'])
                                     for row in rows],
                'prompt_masked': True, 'loss_history': logs, 'training_s': training_s,
                'loss_contract': LOSS_CONTRACT,
                'device_peak_reserved_bytes': max(log['peak_reserved_bytes'] for log in logs),
                'device_peak_allocated_bytes': max(log['peak_allocated_bytes'] for log in logs),
                'rss_peak_observed_bytes': max(log['rss_bytes'] for log in logs),
                'adapter_fingerprint_before': before_hash,
                'adapter_fingerprint_saved': audited['tensor_fingerprint'],
                'adapter_fingerprint_reloaded': reloaded_hash,
                'adapter_file_sha256': audited['file_sha256'],
                'adapter_dtypes': audited['dtypes'],
                'changed_parameter_names': changed,
                'reload_verified': True, 'reload_logits_exact': exact,
                'reload_logits_fingerprint': pre_reload['fingerprint'],
                'reload_logits_top1': pre_reload['top1'],
                'all_frozen_base_unchanged': True,
                'frozen_base_before': base_before, 'frozen_base_after': base_after,
                'frozen_base_reloaded': base_reloaded,
                'source_distribution': {k: sum(1 for row in rows
                                               if row['provenance']['response_origin'] == k)
                                        for k in {row['provenance']['response_origin']
                                                  for row in rows}},
                'base_model_context': reloaded.model_info['context_window_tokens'],
                'output': str(output), 'test_evaluated': False,
                'dev_smoke_correct': sum(row['correct'] for row in smoke_rows),
                'dev_smoke_count': len(smoke_rows),
                'improvement_claim': False,
            }
        finally:
            reloaded.close()
            gc.collect()
            torch.cuda.empty_cache()
        set_phase(output, 'model_released')
        return report
    finally:
        if backend is not None:
            backend.close()

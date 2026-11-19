"""Narrow Transformers/PyTorch CUDA text backend for the frozen evaluation contract.

The pinned checkpoint is a multimodal `Qwen3_5ForConditionalGeneration` snapshot.
Text inference uses `Qwen3_5ForCausalLM` built from `config.text_config`; the
checkpoint's text tensors are remapped explicitly and the vision tower and MTP
head are excluded by allowlist. No quantization, no third-party kernels and no
TRL: the pure-torch fallbacks inside Transformers are used (`use_kernels=False`).
"""

import gc
import hashlib
import json
import time
from pathlib import Path

import psutil
import torch
from huggingface_hub import snapshot_download
from safetensors.torch import load_file
from transformers import AutoConfig, AutoTokenizer, Qwen3_5ForCausalLM

from qwenlean.evaluation import telemetry
from qwenlean.inference.context import context_contract, request_context
from qwenlean.inference.streaming import consume_stream, validate_eos_ids
from qwenlean.inference.tokens import THINKING_PREFILL
from qwenlean.inference.torch_sampling import SAMPLER_VERSION, sample_token
from qwenlean.utils.io import digest

TEXT_PREFIX = 'model.language_model.'
SKIP_PREFIXES = {'model.visual.': 'vision_tower', 'mtp.': 'mtp_head'}
FLOAT32_KEEP = ('A_log', 'dt_bias')
BACKEND_VERSION = 'torch-cuda-text-v1'


class StreamedToken:
    __slots__ = ('token', 'finish_reason')

    def __init__(self, token, finish_reason=None):
        self.token = token
        self.finish_reason = finish_reason


class TorchCUDABackend:
    def __init__(self, config):
        self.config = config
        self.device_name = config.get('device', 'cuda:0')
        if not torch.cuda.is_available():
            raise RuntimeError(
                'CUDA is unavailable: install the cuda extra with a wheel matching the driver '
                '(uv sync --frozen --extra cuda) and check nvidia-smi in WSL')
        self.device = torch.device(self.device_name)
        environment = telemetry.cuda_environment()
        if not environment['available']:
            raise RuntimeError('Torch reports CUDA unavailable on this host')
        if not environment['bf16_supported']:
            raise RuntimeError('Device does not support native bfloat16; refusing the pinned precision')
        self.environment = environment
        path = snapshot_download(
            config['model'], revision=config['revision'],
            allow_patterns=['*.json', '*.jinja', '*.safetensors', 'tokenizer*', '*.txt'])
        self.path = Path(path)
        model_config = AutoConfig.from_pretrained(self.path, local_files_only=True)
        text_config = model_config.text_config
        self.original_text_config = text_config.to_dict()
        self.context_contract = context_contract(config, self.original_text_config)
        self.tokenizer = AutoTokenizer.from_pretrained(self.path, local_files_only=True)
        eos = self.original_text_config.get('eos_token_id')
        model_eos = eos if isinstance(eos, list) else ([] if eos is None else [eos])
        if model_eos:
            validate_eos_ids(model_eos, len(self.tokenizer))
        # HF tokenizers expose `add_eos_token` as a flag, not the mlx_lm wrapper
        # method; derive the audited stop set from the pinned special tokens.
        stop_ids = set(model_eos)
        for token in ('<|im_end|>', '<|endoftext|>'):
            token_id = self.tokenizer.convert_tokens_to_ids(token)
            if type(token_id) is int and token_id >= 0:
                stop_ids.add(token_id)
        self.eos_ids = validate_eos_ids(stop_ids, len(self.tokenizer))
        self.context_window = self.original_text_config.get('max_position_embeddings')
        self.model, self.loading_report = self._load_text_model(text_config)
        self.model_info = {
            'model': config['model'],
            'revision': config['revision'],
            'backend': 'torch-cuda',
            'device': self.device_name,
            'device_name': environment['name'],
            'capability': environment['capability'],
            'eos_token_ids': sorted(self.eos_ids),
            'precision': 'upstream_unquantized_bfloat16_text_weights',
            'template_sha256': hashlib.sha256(self.tokenizer.chat_template.encode()).hexdigest(),
            'config_hash': digest(json.loads((self.path / 'config.json').read_text())),
            'context_window_tokens': self.context_window,
            'context_config_hash': digest({
                'max_position_embeddings': self.context_window,
                'rope_parameters': self.original_text_config.get('rope_parameters'),
            }),
            'weights_identifier': f"{config['model']}@{config['revision']}:original-bf16:text-only",
            'eos_metadata_warnings': ['model_config_eos_missing'] if eos is None else [],
            'torch': environment['torch'], 'torch_cuda': environment['torch_cuda'],
            'attn_implementation': 'sdpa',
            'use_kernels': False,
            'sampler': SAMPLER_VERSION,
            'backend_version': BACKEND_VERSION,
            'prefill_strategy': 'single_forward_full_prompt',
            'weight_loading': self.loading_report,
        }
        if config.get('adapter_path'):
            from peft import PeftModel

            from qwenlean.training.torch_checkpoint import require_approved_torch_adapter

            adapter_root = Path(config['adapter_path'])
            audited = require_approved_torch_adapter(adapter_root, config)
            self.model = PeftModel.from_pretrained(self.model, adapter_root/'adapter')
            self.model.eval()
            self.model_info.update(
                adapter_format='peft-lora',
                adapter_path=str(adapter_root),
                adapter_file_sha256=audited['file_sha256'],
                adapter_tensor_fingerprint=audited['tensor_fingerprint'],
                weights_identifier=(self.model_info['weights_identifier']
                                    + ':adapter:' + audited['file_sha256']),
            )

    # ---- loading -------------------------------------------------------
    def _load_text_model(self, text_config):
        index = json.loads((self.path / 'model.safetensors.index.json').read_text())
        weight_map = index['weight_map']
        state = {}
        for shard in sorted(set(weight_map.values())):
            state.update(load_file(self.path / shard, device='cpu'))
        mapped, skipped, unexpected = {}, {'vision_tower': [], 'mtp_head': []}, []
        for key, value in state.items():
            if key.startswith(TEXT_PREFIX):
                mapped['model.' + key[len(TEXT_PREFIX):]] = value
            elif any(key.startswith(prefix) for prefix in SKIP_PREFIXES):
                group = next(group for prefix, group in SKIP_PREFIXES.items() if key.startswith(prefix))
                skipped[group].append(key)
            else:
                unexpected.append(key)
        if unexpected:
            raise ValueError(f'Unclassified checkpoint tensors: {sorted(unexpected)[:5]}')
        expected_text = {key for key in weight_map if key.startswith(TEXT_PREFIX)}
        if len(mapped) != len(expected_text):
            raise ValueError('Text weight remap dropped or duplicated tensors')
        if 'model.embed_tokens.weight' not in mapped:
            raise ValueError('Checkpoint is missing the tied text embedding')
        mapped['lm_head.weight'] = mapped['model.embed_tokens.weight']
        model = Qwen3_5ForCausalLM(text_config)
        model.load_state_dict(mapped, strict=True)
        model.tie_weights()
        # Preserve the recurrent decay parameters in float32; everything else is
        # the pinned bfloat16 text precision.
        keep_float32, cast = [], []
        for name, parameter in model.named_parameters():
            if any(name.endswith(suffix) or suffix in name for suffix in FLOAT32_KEEP):
                keep_float32.append(name)
                parameter.data = parameter.data.float()
            else:
                cast.append(name)
                parameter.data = parameter.data.to(torch.bfloat16)
        model.eval()
        model.to(self.device)
        if any(name.endswith('lora_a') for name, _ in model.named_parameters()):
            raise ValueError('Unexpected adapter tensors on a stock load')
        dtypes = sorted({str(parameter.dtype) for parameter in model.parameters()})
        return model, {
            'format': 'safetensors-text-remap-v1',
            'text_tensors': len(mapped) - 1,
            'skipped': {group: len(keys) for group, keys in skipped.items()},
            'skipped_allowlist': sorted({prefix for prefix in SKIP_PREFIXES}),
            'skipped_justification': (
                'Text inference only: the vision tower and the unused MTP head are excluded by '
                'explicit prefix allowlist; every remaining text tensor is loaded strictly.'),
            'unexpected_tensors': unexpected,
            'missing_tensors': [],
            'tied_lm_head_from_embedding': True,
            'cast_to_bfloat16': len(cast),
            'kept_float32': sorted(keep_float32),
            'parameter_dtypes': dtypes,
            'device': str(self.device),
        }

    # ---- lifecycle -----------------------------------------------------
    def close(self):
        # Cleanup must never mask the recorded stop reason: a second interrupt
        # can arrive while the device is being released.
        try:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
        except BaseException:
            pass
        self.model = None
        self.tokenizer = None
        gc.collect()
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except BaseException:
            pass

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    # ---- generation ----------------------------------------------------
    def generate(self, prompt, seed, config=None):
        config = config or self.config
        thinking = config.get('enable_thinking', True)
        formatted = self.tokenizer.apply_chat_template(
            [{'role': 'user', 'content': prompt}],
            tokenize=False, add_generation_prompt=True, enable_thinking=thinking)
        if thinking and not formatted.endswith(THINKING_PREFILL):
            raise ValueError('Pinned thinking prefill missing from the CUDA prompt')
        if not thinking and formatted.endswith(THINKING_PREFILL):
            raise ValueError('Non-thinking prompt contains the thinking prefill')
        prompt_ids = self.tokenizer.encode(formatted, add_special_tokens=False)
        return self.generate_tokens(prompt_ids, seed, config, formatted_prompt=formatted)

    def generate_tokens(self, prompt_ids, seed, config=None, *, formatted_prompt=None,
                        thinking=None):
        config = config or self.config
        if config['max_output_tokens'] <= 0:
            raise ValueError('max_output_tokens must be positive')
        thinking = config.get('enable_thinking', True) if thinking is None else thinking
        contract = context_contract(config, self.original_text_config)
        request_context(contract, len(prompt_ids), config['max_output_tokens'])
        generator = torch.Generator(device=self.device)
        generator.manual_seed(seed)
        telemetry.reset_peaks()
        process = psutil.Process()
        start = time.perf_counter()
        rss_peak = process.memory_info().rss
        available_start = psutil.virtual_memory().available
        swap_start = psutil.swap_memory()._asdict()
        device_start = telemetry.device_snapshot(self.device.index or 0)
        memory_samples, first_token_s = [], None
        prefill_s = None

        def observe_memory(phase, count):
            nonlocal rss_peak
            rss = process.memory_info().rss
            available = psutil.virtual_memory().available
            rss_peak = max(rss_peak, rss)
            memory_samples.append({
                'phase': phase, 'tokens': count, 'elapsed_s': time.perf_counter() - start,
                **telemetry.torch_memory(),
                'device': telemetry.device_snapshot(self.device.index or 0),
                'rss_bytes': rss, 'system_available_ram_bytes': available,
            })
            if available < config.get('min_available_ram_bytes', 0):
                raise RuntimeError('Declared available-memory floor reached; preserve failure')

        def responses():
            nonlocal first_token_s, prefill_s
            prompt_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
            with torch.inference_mode():
                output = self.model(input_ids=prompt_tensor, use_cache=True, logits_to_keep=1)
            prefill_s = time.perf_counter() - start
            cache = output.past_key_values
            self._last_cache = cache
            observe_memory('prefill', len(prompt_ids))
            logits = output.logits[0, -1]
            del output
            produced = []
            for step in range(config['max_output_tokens']):
                token = sample_token(logits, config['sampling'], produced, generator)
                produced.append(token)
                if first_token_s is None:
                    first_token_s = time.perf_counter() - start
                reaches_cap = step + 1 >= config['max_output_tokens']
                if token in self.eos_ids:
                    yield StreamedToken(token, 'stop')
                    return
                yield StreamedToken(token, 'length' if reaches_cap else None)
                if step + 1 >= config['max_output_tokens']:
                    return
                with torch.inference_mode():
                    output = self.model(
                        input_ids=torch.tensor([[token]], dtype=torch.long, device=self.device),
                        past_key_values=cache, use_cache=True, logits_to_keep=1)
                logits = output.logits[0, -1]
                cache = output.past_key_values
                self._last_cache = cache
                del output
            self._last_cache = cache

        self._last_cache = None
        iterator = responses()
        result = consume_stream(
            iterator,
            eos_ids=self.eos_ids,
            max_tokens=config['max_output_tokens'],
            thinking=thinking,
            closing=self.tokenizer.convert_tokens_to_ids('</think>'),
            opening=self.tokenizer.convert_tokens_to_ids('<think>'),
            guard=config.get('loop_guard', {}),
            on_token=lambda count: (
                observe_memory('decode', count) if count == 1 or count % 64 == 0 else None),
        )
        result.pop('last_response')
        ids = result['token_ids']
        try:
            torch.cuda.synchronize()
            raw = self.tokenizer.decode(
                [token for token in ids if token not in self.eos_ids], skip_special_tokens=False)
        except Exception as exc:
            raw = ''
            result['generation_error'] = {
                'type': type(exc).__name__, 'message': str(exc), 'stage': 'synchronize_decode'}
            result['termination_reason'] = 'synchronize_decode_error'
        elapsed = time.perf_counter() - start
        memory = telemetry.torch_memory()
        decode_s = elapsed - (first_token_s or elapsed)
        cache = self._last_cache
        cache_summary = self._cache_summary(cache)
        return {
            **result,
            'generation_parameters': config,
            'config_hash': digest(config),
            'seed': seed,
            'raw_output': raw,
            'prompt_tokens': len(prompt_ids),
            'prompt_token_ids': list(prompt_ids),
            'formatted_prompt': formatted_prompt,
            'context': request_context(contract, len(prompt_ids), config['max_output_tokens'],
                                       len(ids)),
            'cache': cache_summary,
            'prefill_strategy': 'single_forward_full_prompt',
            'memory_samples': memory_samples,
            'latency_s': elapsed,
            'first_token_latency_s': first_token_s,
            'prefill_duration_s': prefill_s,
            'output_tokens_per_second': len(ids) / elapsed if elapsed > 0 else None,
            'backend_decode_tokens_per_second': (len(ids) - 1) / decode_s if decode_s > 0 else None,
            'backend_prefill_duration_s': prefill_s,
            'backend_decode_duration_s': decode_s,
            'timing_method': 'host_perf_counter_cuda_synchronized',
            'stop_token_id': ids[-1] if ids and result['termination_reason'] == 'eos' else None,
            'device_peak_bytes': memory['peak_reserved_bytes'],
            'device_peak_allocated_bytes': memory['peak_allocated_bytes'],
            'device_peak_method': 'torch.cuda.max_memory_reserved',
            'device_start': device_start,
            'device_end': telemetry.device_snapshot(self.device.index or 0),
            'rss_peak_observed_bytes': max(rss_peak, process.memory_info().rss),
            'system_available_ram_bytes': psutil.virtual_memory().available,
            'system_available_ram_start_bytes': available_start,
            'swap_start': swap_start,
            'swap_end': psutil.swap_memory()._asdict(),
            'model_identifier': self.model_info,
        }

    @staticmethod
    def _cache_summary(cache):
        if cache is None:
            return {'cache_impl': None, 'eviction': False, 'attention_kv_bytes': None,
                    'linear_state_bytes': None}
        attention = linear = 0
        layers = getattr(cache, 'layers', [])
        for layer in layers:
            for key in ('keys', 'values'):
                tensor = getattr(layer, key, None)
                if torch.is_tensor(tensor):
                    attention += tensor.numel() * tensor.element_size()
            for key in ('conv_states', 'recurrent_states'):
                for tensor in getattr(layer, key, None) or []:
                    if torch.is_tensor(tensor):
                        linear += tensor.numel() * tensor.element_size()
        return {'cache_impl': type(cache).__name__, 'eviction': False,
                'attention_kv_bytes': attention, 'linear_state_bytes': linear,
                'cache_layers': len(layers)}

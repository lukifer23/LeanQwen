"""CUDA/PEFT adapter identity, save/reload audit and inference approval.

Distinct from the MLX float32 safetensors contract: PEFT checkpoints are accepted
only through their own metadata, never through the MLX approval path.
"""

import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

ADAPTER_FILE = 'adapter/adapter_model.safetensors'
IDENTITY_FILE = 'adapter/identity.json'
REPORT_FILE = 'smoke_report.json'


def raw_bytes(tensor):
    tensor = tensor.detach().to('cpu').contiguous()
    if tensor.dtype == torch.bfloat16:
        return tensor.view(torch.uint8).numpy().tobytes()
    return tensor.numpy().tobytes()


def state_fingerprint(state_dict, include=None):
    hasher = hashlib.sha256()
    names = sorted(state_dict)
    for name in names:
        if include is not None and not include(name):
            continue
        tensor = state_dict[name]
        hasher.update(json.dumps([name, list(tensor.shape), str(tensor.dtype)],
                                 separators=(',', ':')).encode() + b'\0')
        hasher.update(raw_bytes(tensor))
    return hasher.hexdigest()


def adapter_state(model):
    from peft import get_peft_model_state_dict

    return get_peft_model_state_dict(model)


def adapter_fingerprint(model):
    return state_fingerprint(adapter_state(model))


def frozen_base_fingerprint(model):
    """Value fingerprint of frozen base parameters, independent of PEFT prefixing."""
    parameters = {}
    for name, parameter in model.named_parameters():
        if 'lora_' in name:
            continue
        name = name.removeprefix('base_model.model.').removeprefix('base_model.')
        name = name.replace('.base_layer.', '.')
        parameters[name] = parameter
    return state_fingerprint(parameters)


def adapter_file_sha256(path, name=ADAPTER_FILE):
    return hashlib.sha256((Path(path)/name).read_bytes()).hexdigest()


def audited_adapter_tensors(path, name=ADAPTER_FILE):
    tensors = load_file(Path(path)/name, device='cpu')
    if not tensors:
        raise ValueError('Empty adapter file')
    for key, tensor in tensors.items():
        if 'lora_' not in key:
            raise ValueError(f'Unexpected non-adapter tensor: {key}')
        if not torch.isfinite(tensor).all():
            raise ValueError(f'Non-finite adapter tensor: {key}')
    return {'tensor_count': len(tensors),
            'parameter_count': sum(int(t.numel()) for t in tensors.values()),
            'dtypes': sorted({str(t.dtype) for t in tensors.values()}),
            'tensor_fingerprint': state_fingerprint(tensors),
            'file_sha256': adapter_file_sha256(path, name)}


def require_approved_torch_adapter(path, config):
    """Reject quarantined, partial, mismatched or unapproved PEFT adapters."""
    path = Path(path)
    if (path/'quarantine.json').exists():
        raise ValueError('Quarantined checkpoint cannot be loaded as a LeanQwen adapter')
    try:
        completion = json.loads((path/'completion.json').read_text())
        report = json.loads((path/REPORT_FILE).read_text())
        identity = json.loads((path/IDENTITY_FILE).read_text())
        quality = json.loads((path/'quality_manifest.json').read_text())
    except (FileNotFoundError, json.JSONDecodeError) as exc:
        raise ValueError('Complete CUDA adapter completion/identity/report evidence required') from exc
    if (completion.get('status') != 'complete'
            or type(completion.get('optimizer_steps')) is not int
            or completion['optimizer_steps'] < 1
            or completion.get('optimizer_steps') != report.get('optimizer_steps')
            or report.get('status') != 'optimizer_save_reload_generate_ok'
            or report.get('backend') != 'torch-cuda'
            or report.get('adapter_format') != 'peft-lora'
            or report.get('all_frozen_base_unchanged') is not True
            or report.get('reload_verified') is not True):
        raise ValueError('CUDA adapter did not pass complete technical acceptance')
    from qwenlean.training.external_contract import authorize_training_manifest

    authorize_training_manifest(quality, config)
    if (identity.get('base_model') != config['model']
            or identity.get('revision') != config['revision']
            or identity.get('adapter_format') != 'peft-lora'
            or quality.get('dataset_hash') != report.get('dataset_hash')
            or quality.get('model_revision') != config['revision']):
        raise ValueError('CUDA adapter base/source identity differs')
    if not (report.get('frozen_base_before')
            and report['frozen_base_before'] == report.get('frozen_base_after')
            and report['frozen_base_before'] == report.get('frozen_base_reloaded')):
        raise ValueError('CUDA frozen-base integrity certificate differs')
    audited = audited_adapter_tensors(path)
    if (audited['tensor_fingerprint'] != report.get('adapter_fingerprint_saved')
            or audited['tensor_fingerprint'] != report.get('adapter_fingerprint_reloaded')
            or audited['file_sha256'] != report.get('adapter_file_sha256')):
        raise ValueError('Saved CUDA adapter differs from the approved tensors')
    return audited

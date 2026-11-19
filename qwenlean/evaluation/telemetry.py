"""Measured device/host telemetry with explicit unavailability.

No field is ever filled with a fabricated zero. WSL exposes the GPU through
the Windows driver; some NVML fields are unavailable there and stay null.
"""

import shutil
import subprocess
from pathlib import Path

NVIDIA_SMI_CANDIDATES = ('/usr/lib/wsl/lib/nvidia-smi',)


def nvidia_smi():
    for candidate in NVIDIA_SMI_CANDIDATES:
        if Path(candidate).is_file():
            return candidate
    return shutil.which('nvidia-smi')


def device_snapshot(index=0):
    binary = nvidia_smi()
    if not binary:
        return {'available': False, 'reason': 'nvidia-smi not found'}
    try:
        output = subprocess.run(
            [binary, '--query-gpu=name,memory.total,memory.used,memory.free,driver_version',
             '--format=csv,noheader,nounits', f'--id={index}'],
            capture_output=True, text=True, timeout=10, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError) as exc:
        return {'available': False, 'reason': f'{type(exc).__name__}: {exc}'}
    name, total, used, free, driver = [part.strip() for part in output.split(',')]
    return {'available': True, 'source': 'nvidia-smi', 'index': index, 'name': name,
            'driver_version': driver, 'total_bytes': int(total) * 1024**2,
            'used_bytes': int(used) * 1024**2, 'free_bytes': int(free) * 1024**2}


def cuda_environment():
    import torch

    if not torch.cuda.is_available():
        return {'available': False, 'torch': torch.__version__,
                'torch_cuda': torch.version.cuda}
    index = torch.cuda.current_device()
    properties = torch.cuda.get_device_properties(index)
    return {'available': True, 'torch': torch.__version__, 'torch_cuda': torch.version.cuda,
            'device_count': torch.cuda.device_count(), 'index': index,
            'name': properties.name, 'capability': [properties.major, properties.minor],
            'total_bytes': properties.total_memory,
            'bf16_supported': torch.cuda.is_bf16_supported()}


def reset_peaks():
    import torch

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def torch_memory():
    import torch

    if not torch.cuda.is_available():
        return {'allocated_bytes': None, 'reserved_bytes': None,
                'peak_allocated_bytes': None, 'peak_reserved_bytes': None}
    return {'allocated_bytes': torch.cuda.memory_allocated(),
            'reserved_bytes': torch.cuda.memory_reserved(),
            'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
            'peak_reserved_bytes': torch.cuda.max_memory_reserved()}

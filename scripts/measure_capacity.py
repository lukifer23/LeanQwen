"""Measure one forward/backward at the longest approved examples.

No optimizer step and no adapter output: this calibrates the improvement budget
only. Requires the same source gate, process lease and live owned watchdog as
training.
"""

import argparse
import json
import time
from pathlib import Path

import torch
import yaml

from qwenlean.evaluation import telemetry
from qwenlean.inference.torch_backend import TorchCUDABackend
from qwenlean.training.quality import load_approved_training_inputs
from qwenlean.training.torch_loss import response_loss, supervision_labels
from qwenlean.training.torch_sft import attach
from qwenlean.training.watchdog import require_active_watchdog, set_phase, training_watchdog
from qwenlean.utils.io import digest, write_json
from qwenlean.utils.process_lock import model_process_lock


def measure(config, dataset, quality_manifest, output, limit):
    rows, quality = load_approved_training_inputs(config, dataset, quality_manifest)
    rows = sorted(rows, key=lambda row: len(row['prompt_token_ids'])
                  + len(row['target_token_ids']), reverse=True)[:limit]
    output = Path(output)
    if output.exists():
        raise ValueError('Refuse existing capacity evidence')
    with model_process_lock():
        output.mkdir(parents=True, exist_ok=False)
        write_json(output/'config.json', config)
        with training_watchdog(config, output):
            require_active_watchdog(output)
            set_phase(output, 'model_loading', purpose='capacity_measurement')
            backend = TorchCUDABackend(config)
            try:
                model, targeting = attach(backend.model, config)
                measurements = []
                for row in rows:
                    tokens, labels = supervision_labels(
                        row['prompt_token_ids'], row['target_token_ids'])
                    sequence_length = len(tokens)
                    input_ids = torch.tensor([tokens], dtype=torch.long, device=backend.device)
                    telemetry.reset_peaks()
                    set_phase(output, 'gradient', purpose='capacity_measurement',
                              sequence_length=sequence_length)
                    started = time.perf_counter()
                    logits = model(input_ids=input_ids, use_cache=False).logits
                    loss = response_loss(logits, tokens, labels)
                    loss.backward()
                    torch.cuda.synchronize()
                    elapsed = time.perf_counter() - started
                    memory = telemetry.torch_memory()
                    measurements.append({
                        'task_id': row['task_id'], 'sequence_length': sequence_length,
                        'supervised_tokens': len(row['target_token_ids']),
                        'loss': float(loss.item()), 'step_s': elapsed,
                        'peak_reserved_bytes': memory['peak_reserved_bytes'],
                        'peak_allocated_bytes': memory['peak_allocated_bytes'],
                        'finite_loss': bool(torch.isfinite(loss)),
                    })
                    model.zero_grad(set_to_none=True)
                    del logits, loss, input_ids
                    torch.cuda.empty_cache()
                slowest = max(measurements, key=lambda item: item['sequence_length'])
                result = {
                    'status': 'measured', 'backend': 'torch-cuda',
                    'config_hash': digest(config),
                    'pool_dataset_hash': quality['dataset_hash'],
                    'measured_task_ids': [item['task_id'] for item in measurements],
                    'quality_evidence': quality.get('publisher_qa_evidence'),
                    'targeting': targeting, 'measurements': measurements,
                    'max_sequence_length': slowest['sequence_length'],
                    'max_step_s': slowest['step_s'],
                    'max_peak_reserved_bytes': max(
                        item['peak_reserved_bytes'] for item in measurements),
                    'projection': {
                        'updates': 128,
                        'lower_bound_step_s': slowest['step_s'],
                        'updates_only_s': 128*slowest['step_s'],
                        'excludes': ['model loading', 'integrity fingerprints', 'checkpoints',
                                     'periodic DEV evaluation', 'final DEV cohort'],
                    },
                    'optimizer_steps': 0, 'adapter_saved': False,
                    'note': 'One forward/backward per length; no optimizer step, no target update.',
                }
            finally:
                backend.close()
        set_phase(output, 'model_released')
        write_json(output/'capacity.json', result)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--quality-manifest', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--limit', type=int, default=3)
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text())
    result = measure(config, args.dataset, args.quality_manifest, args.output, args.limit)
    print(json.dumps({key: result[key] for key in
                      ('max_sequence_length', 'max_step_s', 'max_peak_reserved_bytes',
                       'projection')}, indent=2))


if __name__ == '__main__':
    main()

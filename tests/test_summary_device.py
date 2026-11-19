"""Device telemetry is explicit and never fabricated for either backend."""

from qwenlean.evaluation.summary import summarize
from qwenlean.metrics.repetition import repetition_metrics


def record(**overrides):
    base = {
        'correct': False, 'reasoning_tokens': 10, 'final_tokens': 2, 'total_output_tokens': 12,
        'family': 'unit', 'termination_reason': 'eos', 'parse_status': 'complete',
        'latency_s': 1.0, 'rss_peak_observed_bytes': 1000, 'token_ids': [1, 2, 3],
        'generation_parameters': {'metrics': {}},
        'repetition': repetition_metrics('', []),
        'answer_distance': {'tokens_after_candidate': None},
        'model_identifier': {'backend': 'torch-cuda', 'device_name': 'NVIDIA RTX 2000 Ada Generation'},
    }
    base.update(overrides)
    return base


def test_cuda_summary_reports_device_telemetry_and_no_fake_mlx_peak():
    s = summarize([record(device_peak_bytes=5_000, device_peak_method='torch.cuda.max_memory_reserved')])
    assert s['device_peak_bytes'] == 5_000
    assert s['device_peak_method'] == ['torch.cuda.max_memory_reserved']
    assert s['mlx_peak_bytes'] is None
    assert s['backends'] == ['torch-cuda']


def test_historical_mlx_summary_keeps_its_peak():
    s = summarize([record(model_identifier={'backend': 'mlx'}, mlx_peak_bytes=1234)])
    assert s['mlx_peak_bytes'] == 1234
    assert s['device_peak_bytes'] is None


def test_unmeasured_peaks_stay_null():
    s = summarize([record()])
    assert s['device_peak_bytes'] is None
    assert s['mlx_peak_bytes'] is None
    assert s['device_names'] == ['NVIDIA RTX 2000 Ada Generation']

"""Sampler transform order matches the frozen MLX semantics (CPU tensors only)."""

import pytest

torch = pytest.importorskip('torch')

from qwenlean.inference.torch_sampling import (  # noqa: E402
    apply_top_k,
    apply_top_p,
    generated_penalties,
    sample_token,
)


def test_greedy_ignores_truncation_and_temperature():
    logits = torch.tensor([0.1, 3.0, 2.9, -1.0])
    assert sample_token(logits, {'temperature': 0.0, 'top_k': 1, 'top_p': 0.1}, [], None) == 1


def test_penalties_apply_to_generated_tokens_only():
    logits = torch.tensor([1.0, 1.0, 1.0])
    assert torch.equal(generated_penalties(logits, [], {'presence_penalty': 1.0}), logits)
    penalized = generated_penalties(logits, [0], {'presence_penalty': 1.0})
    assert penalized[0] < penalized[1]


def test_repetition_penalty_divides_positive_and_multiplies_negative_logits():
    logits = torch.tensor([2.0, -2.0, 0.5])
    penalized = generated_penalties(logits, [0, 1], {'repetition_penalty': 2.0})
    assert penalized[0] == pytest.approx(1.0)
    assert penalized[1] == pytest.approx(-4.0)
    assert penalized[2] == pytest.approx(0.5)


def test_top_k_keeps_exactly_k_candidates():
    values = torch.tensor([[1.0, 5.0, 3.0, 2.0]])
    kept = apply_top_k(values, 2)
    assert torch.isfinite(kept).sum().item() == 2
    assert kept[0, 1].item() == 5.0 and kept[0, 2].item() == 3.0


def test_top_p_keeps_the_first_token_even_for_tiny_p():
    values = torch.tensor([[4.0, 1.0, 0.0]])
    kept = apply_top_p(values, 1e-6)
    assert torch.isfinite(kept).sum().item() == 1
    assert kept[0, 0].item() == 4.0


def test_seeded_sampling_is_reproducible_on_cpu():
    logits = torch.tensor([0.5, 0.6, 0.7, 0.8])
    config = {'temperature': 1.0, 'top_p': 1.0, 'top_k': 0, 'min_p': 0.0,
              'presence_penalty': 0.0, 'repetition_penalty': 1.0}
    first = [sample_token(logits, config, [], torch.Generator().manual_seed(7)) for _ in range(5)]
    second = [sample_token(logits, config, [], torch.Generator().manual_seed(7)) for _ in range(5)]
    assert first == second

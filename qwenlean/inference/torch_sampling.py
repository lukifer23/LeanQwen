"""Explicit torch sampler with the same transform order as the MLX backend.

MLX applies: generated-only presence/repetition penalties, then temperature,
top-k, log-softmax, top-p, min-p, categorical. Greedy (temperature 0) returns
the argmax after penalties, before any truncation. Matched seed and settings do
not imply identical trajectories across frameworks; record the implementation.
"""

import torch

SAMPLER_VERSION = 'torch-generated-only-penalties-temp-topk-topp-minp-v1'


def generated_penalties(logits, generated_ids, sampling):
    if not generated_ids:
        return logits
    present = torch.zeros(logits.shape[-1], dtype=torch.bool, device=logits.device)
    present[torch.tensor(sorted(set(generated_ids)), device=logits.device)] = True
    presence = sampling.get('presence_penalty', 0)
    if presence:
        logits = logits - presence * present.to(logits.dtype)
    repetition = sampling.get('repetition_penalty', 1)
    if repetition != 1:
        penalized = torch.where(logits < 0, logits * repetition, logits / repetition)
        logits = torch.where(present, penalized, logits)
    return logits


def apply_top_k(values, top_k):
    if not top_k or top_k >= values.shape[-1]:
        return values
    threshold = torch.topk(values, top_k, dim=-1).values[..., -1, None]
    return torch.where(values < threshold, float('-inf'), values)


def apply_top_p(values, top_p):
    if not 0 < top_p < 1:
        return values
    ordered, indices = torch.sort(values, dim=-1, descending=True)
    cumulative = ordered.softmax(dim=-1).cumsum(dim=-1)
    remove = cumulative - ordered.softmax(dim=-1) >= top_p
    remove[..., 0] = False
    ordered = torch.where(remove, float('-inf'), ordered)
    result = torch.full_like(values, float('-inf'))
    result.scatter_(-1, indices, ordered)
    return result


def apply_min_p(values, min_p):
    if not min_p:
        return values
    probs = values.softmax(dim=-1)
    threshold = min_p * probs.max(dim=-1, keepdim=True).values
    return torch.where(probs < threshold, float('-inf'), values)


def sample_token(logits, sampling, generated_ids, generator):
    """Return one token id from a 1-D logits tensor."""
    values = generated_penalties(logits.float(), generated_ids, sampling)
    temperature = sampling['temperature']
    if temperature == 0:
        return int(torch.argmax(values).item())
    values = values / temperature
    values = apply_top_k(values, sampling.get('top_k', 0))
    values = values.log_softmax(dim=-1)
    values = apply_top_p(values, sampling.get('top_p', 1))
    values = apply_min_p(values, sampling.get('min_p', 0))
    probabilities = values.exp()
    return int(torch.multinomial(probabilities, 1, generator=generator).item())

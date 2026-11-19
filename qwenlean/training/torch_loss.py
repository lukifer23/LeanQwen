"""Response-only masked loss boundary, framework-explicit and full-vocabulary.

Logit at position ``P-1`` predicts the first response token; the last logit
predicts the response EOS. Prompt positions are excluded from the denominator.
"""

import torch
import torch.nn.functional as F


def supervision_labels(prompt_ids, target_ids, ignore_index=-100):
    if not prompt_ids or not target_ids:
        raise ValueError('Both prompt and target must be nonempty')
    tokens = list(prompt_ids) + list(target_ids)
    labels = [ignore_index] * len(prompt_ids) + list(target_ids)
    if len(labels) != len(tokens):
        raise ValueError('Label/token length mismatch')
    return tokens, labels


def response_loss(logits, tokens, labels, ignore_index=-100):
    """Mean cross-entropy over response tokens, including the terminal EOS."""
    if logits.shape[0] != 1 or logits.shape[1] != len(tokens):
        raise ValueError('Loss expects one unpadded sequence matching the token length')
    shift_logits = logits[:, :-1, :].float()
    shift_labels = torch.tensor([labels[1:]], dtype=torch.long, device=logits.device)
    supervised = int((shift_labels != ignore_index).sum())
    expected = sum(1 for token in labels if token != ignore_index)
    if supervised != expected:
        raise ValueError('Shifted supervision count differs from the response length')
    return F.cross_entropy(shift_logits.reshape(-1, shift_logits.shape[-1]),
                           shift_labels.reshape(-1), ignore_index=ignore_index)

"""CUDA smoke contract: exact PEFT targets and response-only supervision."""

import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('peft')

from torch import nn  # noqa: E402

from qwenlean.training.torch_loss import response_loss, supervision_labels  # noqa: E402


class Layer(nn.Module):
    def __init__(self, index):
        super().__init__()
        # Mirror the hybrid architecture: layer 22 is linear attention only and
        # layer 23 is full attention only; other layers keep both for the fixture.
        if index == 22:
            self.linear_attn = nn.Module()
            self.linear_attn.in_proj_qkv = nn.Linear(8, 8, bias=False)
            return
        self.self_attn = nn.Module()
        self.self_attn.q_proj = nn.Linear(8, 8, bias=False)
        self.self_attn.v_proj = nn.Linear(8, 8, bias=False)
        if index != 23:
            self.linear_attn = nn.Module()
            self.linear_attn.in_proj_qkv = nn.Linear(8, 8, bias=False)

    def forward(self, x):
        return x


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        model = nn.Module()
        model.layers = nn.ModuleList([Layer(index) for index in range(24)])
        self.model = model

    def forward(self, x):
        return x

    def prepare_inputs_for_generation(self, *args, **kwargs):
        return {}


def test_peft_targets_only_layer_22_linear_and_layer_23_qv():
    from peft import LoraConfig, get_peft_model

    config = LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, bias='none',
                        target_modules=['self_attn.q_proj', 'self_attn.v_proj',
                                        'linear_attn.in_proj_qkv'],
                        layers_to_transform=[22, 23], layers_pattern='layers',
                        task_type='CAUSAL_LM')
    model = get_peft_model(Tiny(), config)
    trainable = sorted(name for name, parameter in model.named_parameters()
                       if parameter.requires_grad)
    assert len(trainable) == 6
    assert all('layers.22.linear_attn.in_proj_qkv' in name
               or 'layers.23.self_attn.q_proj' in name
               or 'layers.23.self_attn.v_proj' in name for name in trainable)
    assert not any('layers.23.linear_attn' in name or 'layers.22.self_attn' in name
                   for name in trainable)
    assert all(not parameter.requires_grad for name, parameter in model.named_parameters()
               if name not in trainable)


def test_labels_supervise_the_response_and_preserve_eos():
    tokens, labels = supervision_labels([10, 11, 12], [20, 21, 22])
    assert tokens == [10, 11, 12, 20, 21, 22]
    assert labels == [-100, -100, -100, 20, 21, 22]
    supervised = [token for token in labels if token != -100]
    assert supervised == [20, 21, 22]


def test_loss_is_mean_over_response_tokens_not_prompt_positions():
    tokens = [1, 2, 3, 4]
    labels = [-100, -100, 3, 4]
    logits = torch.zeros(1, 4, 6)
    # Make the response positions confidently correct and the prompt positions wrong.
    logits[0, 1, 3] = 10.0
    logits[0, 2, 4] = 10.0
    logits[0, 0, 0] = 10.0
    loss = response_loss(logits, tokens, labels)
    manual = torch.nn.functional.cross_entropy(
        logits[:, :-1, :].reshape(-1, 6), torch.tensor([[labels[1:]]]).reshape(-1),
        ignore_index=-100)
    assert torch.allclose(loss, manual)
    assert loss < 0.01


def test_loss_requires_the_declared_sequence_length():
    with pytest.raises(ValueError, match='unpadded sequence'):
        response_loss(torch.zeros(1, 3, 5), [1, 2], [-100, 3])

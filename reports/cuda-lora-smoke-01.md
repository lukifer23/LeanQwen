# CUDA four-update LoRA smoke — technical result

Run: `adapters/cuda-smoke-v2-05` (ignored), summary in
`reports/cuda-lora-smoke-01.json`. Backend: Transformers/PyTorch CUDA on the
RTX 2000 Ada, `torch 2.14.1+cu130`, bf16 frozen base, fp32 LoRA adapters.

This is a **technical eligibility** result: it shows the CUDA training path runs,
changes exactly the intended tensors, keeps the base frozen and reloads exactly.
It is not a quality or improvement measurement.

## Setup

- Data: eight approved GSM8K human-reference examples
  (`data/processed/external-human-smoke8-v1-v2`, v2 publisher-QA evidence,
  SHA-256 `3a5b3ca3…`), dataset hash `0e2c67b2…`
- Four AdamW updates, batch 1, accumulation 1, no padding/packing, no cache,
  no truncation, seed `20261012`
- Rank 4, alpha 8, effective multiplier 2.0, dropout 0, weight decay 0.01,
  learning rate 1e-4
- Targets: `layers.22.linear_attn.in_proj_qkv`, `layers.23.self_attn.q_proj`,
  `layers.23.self_attn.v_proj` only; 55,296 trainable parameters, fp32
- Supervision: response tokens including the terminal EOS; prompt masked;
  full-vocabulary fp32 cross-entropy (`response-only-full-vocab-fp32-ce-v1`)

## Measured

| Step | Loss | Sequence | Supervised tokens | Step time | Adapter changed |
|---|---:|---:|---:|---:|---|
| 1 | 1.0732 | 281 | 171 | 0.52 s | yes |
| 2 | 1.2008 | 146 | 82 | 0.08 s | yes |
| 3 | 1.3053 | 172 | 112 | 0.07 s | yes |
| 4 | 0.9019 | 333 | 228 | 0.10 s | yes |

- Total training loop: 1.34 s; peak reserved device memory: **2.86 GB**
- All gradients finite and non-zero; checkpoints saved after steps 2 and 4
- Frozen-base fingerprint identical before training, after training and after a
  fresh reload
- Saved adapter: 6 fp32 tensors, SHA-256 `0ea0bf55…`; reloaded tensor fingerprint
  equals the saved fingerprint; fixed-prefix logits are exactly equal after reload
- Fresh post-reload inference on two procedural tasks completed (0 correct;
  pipeline sanity only)

## Attempts preserved

Four earlier attempts failed on integrity bookkeeping, not on training:

1. The frozen-base fingerprint included a dynamically updated RoPE buffer.
2. PEFT renamed base parameters with a `base_model.` prefix.
3. The wrapper adds a second `model.` segment to that prefix.
4. Wrapped target modules rename their base weight to `.base_layer`.

Each attempt is preserved under `adapters/cuda-smoke-v2-attempt…`; none is
approved or used. The final check compares base parameter values under a
canonical name mapping.

## Limits

- Four updates on eight examples cannot move benchmark behaviour.
- The two post-reload generations are a pipeline check, not a DEV evaluation.
- The 128-update improvement pilot remains proposal-only and needs separate
  authorization; no adapter has been compared against the stock baseline here.

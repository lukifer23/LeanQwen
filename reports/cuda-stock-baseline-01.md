# CUDA stock baseline — frozen 56-task cohort

Measured on the WSL2 workstation, 2026-11-19. This is the stock pinned
`Qwen/Qwen3.5-0.8B` checkpoint at revision `2fc0636471…`, text-only inference via
`Qwen3_5ForCausalLM` built from the multimodal snapshot. No adapter, no
improvement claim, no cross-backend equivalence claim.

- Run: `runs/cuda-stock-dev-v1` (ignored raw records), published report
  `reports/cuda-stock-baseline-01.json`
- Protocol: 56 frozen tasks × 2 templates = **112 jobs**, one matched seed per
  task/mode, protocol digest `5bc818fe…`, cap 2,048 total output tokens
- Execution overlay: `8fd4ff38…` (backend/device only; task, prompt, sampler,
  seed and cap unchanged)
- Device: NVIDIA RTX 2000 Ada, 16,380 MiB, driver 596.71, torch 2.14.1+cu130,
  bf16, SDPA, reference PyTorch hybrid kernels (`use_kernels=false`)
- Supervision: 28 serial invocations, each a fresh admission + owned watchdog;
  **112/112 complete, 0 failed attempts, 0 watchdog stops**

## Overall

| Mode | Correct | Accuracy | Correct + natural EOS | EOS | Cap | Median total tokens | Median latency | Tokens/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| thinking | 3/56 | 5.4% | 3 | 3 | 53 (94.6%) | 2048 | 51.9 s | 37.9 |
| non-thinking | 13/56 | 23.2% | 13 | 30 | 26 (46.4%) | 472 | 11.1 s | 33.3 |
| **all** | **16/112** | **14.3%** | 16 | 33 | 79 | — | — | — |

Every correct answer ended with a natural EOS; no correct answer was a capped or
unclosed trajectory. 53/56 thinking trajectories stayed unclosed at the cap.

## By cohort

| Slice | n | Correct | Accuracy | EOS rate | Cap rate | Median tokens | Median latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| thinking: GSM8K source DEV | 24 | 1 | 4.2% | 4.2% | 95.8% | 2048 | 51.7 s |
| thinking: procedural retention | 32 | 2 | 6.2% | 6.2% | 93.8% | 2048 | 52.1 s |
| non-thinking: GSM8K source DEV | 24 | 7 | 29.2% | 75.0% | 25.0% | 278 | 7.0 s |
| non-thinking: procedural retention | 32 | 6 | 18.8% | 37.5% | 62.5% | 2048 | 47.7 s |
| harder source slice (complexity ≥ 4), thinking | 9 | 0 | 0.0% | — | — | — | — |
| harder source slice (complexity ≥ 4), non-thinking | 9 | 1 | 11.1% | — | — | — | — |

## Resources and timing

- Peak device memory reserved: **1.69 GB** (`torch.cuda.max_memory_reserved`)
- Peak process RSS: **2.68 GB**
- Summed per-job latency: **1.26 h**; 28 model loads included in wall time
- No OOM, no admission refusal, no telemetry gap; all jobs admitted under the
  `stock-dev-cuda-supervised` profile (8 GiB RAM floor, 8 GiB free VRAM at load,
  4 GiB free VRAM while running, 600 s per four-job invocation)

## Limits

- One seed per task/mode; task-clustered statistics, no sampler-variance estimate.
- Capped trajectories censor the token distribution; 79/112 lengths are censored.
- These 112 jobs are the stock arm only. Adapter comparison requires the same
  CUDA backend and the strict paired command; no stock-versus-adapter result and
  no improvement claims are made here.
- The earlier Mac numbers used different tasks/scorer and are not comparable to
  this run. No cross-backend equivalence is implied.

## Reproduction

```bash
uv run --frozen --extra cuda python scripts/phase4_dev.py \
  --cohort data/generated/external-human-v1-frozen-dev \
  --output runs/cuda-stock-dev-<new> \
  --resource-profile configs/evaluation/stock-dev-cuda-supervised.yaml \
  --overlay configs/evaluation/stock-dev-cuda-overlay.yaml \
  --batch-jobs 4 --serial-invocations 28
uv run --frozen python scripts/summarize_baseline.py \
  --run runs/cuda-stock-dev-<new> --output reports/<new>.json
```

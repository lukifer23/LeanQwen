# CUDA improvement pilot — frozen proposal (not executed)

Status: **proposal only**. The stock baseline is complete and the four-update
smoke passed; this document freezes what would be run and asks for the bounded
execution allowance. No pilot has been started.

## Inputs already measured

- Stock arm: `runs/cuda-stock-dev-v1`, 112/112 jobs, 16/112 correct, published
  summary `reports/cuda-stock-baseline-01.json`
- Technical smoke: `adapters/cuda-smoke-v2-05`, 4 updates, exact reload,
  `reports/cuda-lora-smoke-01.json`
- Capacity (`reports/cuda-capacity-01.json`, one forward/backward per example):
  - 499 tokens: 1.60 s cold (includes lazy kernel warmup), 3.44 GB peak
  - 481 tokens: 0.41 s warm, 3.40 GB
  - 464 tokens: 0.37 s warm, 3.34 GB
  - 128-update lower bound: **≤ 204 s** using the cold step; ~50 s using warm steps

## Frozen experiment

| Field | Value |
|---|---|
| Training examples | 128 distinct rows from the 768 approved v2 pool (one sixth of the pool) |
| Updates | 128, batch 1, accumulation 1, no packing, no truncation |
| Sequence bound | 512 complete tokens (pool max 499) |
| Adapter | rank 4, alpha 8 (multiplier 2), dropout 0, same three target modules |
| Optimizer | AdamW, lr 1e-4, weight decay 0.01, seed 20261012 |
| Checkpoints | 32, 64, 96, 128 |
| Primary checkpoint | **128**, chosen before seeing any adapter outcome |
| Periodic DEV | 16 stratified tasks frozen before training (8 source across complexity bins, 8 retention), both modes |
| Safety stop | ≥ 2 fewer completions than the fixed stock subset on the periodic DEV at any checkpoint |
| Final evaluation | all 56 frozen tasks × 2 modes (112 jobs), same CUDA overlay, separate output root |
| Comparison | `compare-paired` against `runs/cuda-stock-dev-v1` |

Periodic checks are a safety instrument only; they are not used to pick a winner.

## Predeclared decision rule

A DEV candidate advances only if all hold:

1. No observed correctness loss in either full mode.
2. No correctness loss in the predeclared harder source slice (complexity ≥ 4,
   9 tasks).
3. No loss of correct natural-EOS completions.
4. Mean total tokens on jointly correct thinking pairs is at least **10% lower**,
   with the task-clustered delta interval entirely below zero.
5. No infrastructure failure in either arm.

Sparse or non-distinguishable jointly-correct sets are reported as inconclusive,
not as a gain. Capped lengths remain censored.

## Budget and stop conditions

- Training: ≤ 204 s conservative (cold-step bound), plus four checkpoint saves.
- Periodic evaluation: 4 × 32 jobs, roughly 70–80 min including model loads.
- Final evaluation: 112 jobs, roughly 80 min.
- Total wall allowance requested: **4 hours**, serial workloads only.
- Stop immediately on any watchdog violation, OOM, missing mandatory telemetry,
  periodic safety stop, or failed job. No automatic retry.
- One model workload at a time; the DEV subset and hard slice are frozen before
  the first update.

## Out of scope

- The 128-update run is not authorized by this document.
- No TEST evaluation, no context-retention campaign, no fused-adapter release,
  and no change to prompts, sampler, seed or cap.

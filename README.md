# QwenLean

**Cut the waste. Keep the reasoning.**

Research on whether `Qwen/Qwen3.5-0.8B` can retain or improve correctness while
reducing redundant reasoning and poor termination. Correctness dominates brevity:
a hard problem should still receive useful computation. No improved model is
claimed. The remote repository is [LeanQwen](https://github.com/lukifer23/LeanQwen);
all development stays on `main`.

## Current status

**2026-11-19 — workstation path.** The experiment now runs on WSL2 Ubuntu 24.04 on
an NVIDIA RTX 2000 Ada workstation (16,380 MiB, driver 596.71, torch 2.14.1+cu130,
Python 3.12). A fresh-clone bootstrap reconstructs the pinned GSM8K inputs, the
768-row candidate corpus, the 32-task procedural retention cohort and the exact
56-task DEV protocol, and reports stock readiness separately from training
readiness. The supervised CUDA stock path is implemented and qualified: text-only
remap of the multimodal snapshot (320 text tensors, vision/MTP excluded by
allowlist), 24 hybrid layers, native bf16, and cached-versus-uncached logits
agreeing to 8.9e-06 in float32. The complete 112-job frozen cohort measured
**16/112 correct** (thinking 3/56, non-thinking 13/56); every correct answer ended
with a natural EOS and 53/56 thinking trajectories hit the 2,048-token cap, with
no failed attempts or watchdog stops. See the
[CUDA stock baseline](reports/cuda-stock-baseline-01.md) and the
[Windows-to-WSL runbook](docs/guide.md). Training data is approved on the
versioned v2 publisher-QA evidence ([migration note](reports/publisher-qa-evidence-migration-v2.md)),
and the four-update CUDA LoRA smoke passed: 55,296 trainable parameters in exactly
three target modules, frozen base identical before/after/reload, exact reload
logits, 1.34 s of updates and 2.86 GB peak ([smoke report](reports/cuda-lora-smoke-01.md)).
No quality or improvement claim follows from the smoke.

The [current state and completion plan](docs/project-roadmap.md) maps the entire
pipeline, measured results, remaining gates and acceptance criteria. A reproducible
[CPU readiness audit](reports/project-readiness-20261018.json) now checks the local
source pools, published DEV protocol, saved jobs and adapter approval without
starting admission or a model workload.

Phase 4 now uses independently sourced external reasoning. The first pilot contains
**768 distinct original human-written GSM8K TRAIN solutions**, with 64 reserved
DEV questions. The source is pinned and MIT licensed; original reasoning is
preserved. Exact annotated arithmetic, final-label linkage, completion, template
and contamination checks pass. Approval uses published human QA plus screening;
prose semantics are not formally verified and no fresh individual review is claimed.
See the [source comparison](reports/external-source-comparison.md),
[corpus audit](reports/external-human-pilot.json) and
[training-data strategy](docs/training-data-strategy.md).

Qwen is exclusively the student/evaluation target. Qwen-family, LFM and weak local
models cannot author, rewrite or judge targets. Historical natural and solver
corpora remain preserved and excluded from current SFT. Direct Python/MLX is the
model engine; no LM Studio. A separate source-aware gate validates licensing
before training data/tensor loading and reproduces exact source/template/token IDs.
Phase 4C audited the historical failures without loading a model. The ordinary
chunked-loss retry completed one finite update; the unsafe frozen-prefix run
completed **three updates**, with an intact step-two checkpoint, before its fourth
step was interrupted. Its original zero-step report was incorrect and remains
preserved beside the [corrected derived audit](reports/phase4c-historical-training-audit.json).
That partial checkpoint is quarantined, never an approved or improved adapter;
frozen-prefix materialization remains disabled.

The 2026-10-18 fresh Phase 4D admission refused model work:
**5.790 GiB available RAM** versus the 8 GiB requirement. **0.943 GiB occupied
swap** passes the 2 GiB ceiling. No model loaded, optimizer step or baseline
generation ran; no automatic retry followed. A quiet session is still needed;
no threshold was relaxed and no application was stopped. Both approved pools
revalidated, and prior report/split files remain unchanged. See the
[current audit and raw admission](reports/project-readiness-20261018.json);
[earlier admission measurements](reports/phase4d-resource-followup-02.json)
remain preserved in their original reports.

**2026-11-12:** the pinned weights and environment had been removed from this Mac
and were restored; all 10 model files match their recorded hashes and the
[fresh CPU audit](reports/project-readiness-20261112.json) verifies both pools
and the frozen cohort again. The stock baseline now has its own inference-only
supervision profile (6.5 GiB admission, unchanged 4 GiB reserve and other limits);
the training smoke still requires 8 GiB. Available RAM read 4.848 GiB, so no
admission was spent and no model ran.

The [56-task DEV protocol](reports/external-human-dev-protocol.json) remains fixed,
with **0/112** thinking/non-thinking jobs complete. CPU safety review tightened
pending-checkpoint reload validation and offline adapter approval. The baseline
controller preserves failures, uses bounded monitored batches and withholds
aggregate accuracy until the cohort is complete.

**No successful four-step smoke, approved adapter or improvement result exists.**
See [Phase 4D qualification and conditional SFT proposal](reports/phase4d-review.md)
and [original Phase 4D measurements and conditional proposal](reports/phase4d-progress.json).
The [Phase 4C report](reports/phase4c-review.md) and its resource snapshot remain
historical evidence. The proposed 128-update improvement run is not authorized.

Historical Phase 3: PonderScope finished naturally before LeanQwen model work.
Stock context probes scored 3/5 at 2K and 4/5 at 8K/32K envelopes, with all
positional retrieval questions correct. At 32K, 512-token prefill chunks reduced
measured MLX peak from 5.016 to 2.960 GB at unchanged accuracy. Live short-request
128K-to-262K profile switching preserved all loaded tensors and model arguments.
See [measured context results](reports/phase3-context-stock.md),
[current progress](reports/phase3-progress.md) and
[context management / restoration](docs/context-management.md).
The seven-case tail completed: two correct natural completions, five censored,
all 13 prefix checks exact. Early exit recovered 3/34 probes; 31 exhausted the
128-token final budget. Semantic calibration and offline guard replay completed.
See [reasoning diagnosis](reports/phase3-reasoning-diagnosis.md). No trained
adapter or reasoning improvement is claimed. The 16×4 natural TRAIN pilot completed:
4/64 correct EOS responses, all from `2 + (-3)`; 60/64 capped and unclosed.
One distinct eligible task is insufficient for meaningful SFT. See the
[generation review](reports/phase3-natural-pilot-review.md) and
[data options and safeguards](docs/training-data-strategy.md).
That completed negative result is preserved. Its optimizer count was zero.
Phase 4 later logged one ordinary-path update and three unsafe-path updates in
separately initialized failed runs; those do not form a completed smoke.

Phase 2 completed the **144-trajectory prompt-policy milestone**
(12 DEV tasks × 3 matched seeds × 4 policies).
P2’s integer-only final-line instruction produced **7/36 correct** versus **3/36**
for legacy `FINAL:` and **0/36** for boxed-answer wording. P2 reduced observed
mean total output by **6.5%**, but median/p95 reasoning remained capped at **2048**;
29/36 P2 trajectories still hit the cap. These small DEV results do not establish
a capability-preserving Pareto improvement. See the [prompt study](reports/prompt_policy_ablation.md)
and [historical checkpoint / next steps](reports/phase2_checkpoint.md).
The audited harness now supports explicit stream failures, safe resume, independent
task/prompt identities, four output policies and task-clustered multi-seed analysis.
Procedural-v2 has eight families, four structural difficulty bins and 64 tasks per
split with zero detected cross-split structural-signature collisions. See its
[measured generator audit](reports/procedural_v2_quality.md) for limitations.

Tail diagnostics, counterfactual early-exit probes, local semantic measurement
and offline guard replay have run. Natural TRAIN generation/automatic selection
completed; no quality-approved training pool was created.
The guarded `train-sft` interface has executed partial optimizer updates;
complete smoke, full post-training integrity and adapter reload validation remain
unfinished. No substantial SFT, preference
training, compression pipeline, adaptive budget controller or CUDA backend has run.
The [guide](docs/guide.md) distinguishes implemented interfaces from validated results.

Original unquantized bf16 text inference works on an M3 Pro with 18 GiB unified
memory using MLX-LM. The native 262144-token context and RoPE remain unchanged;
inputs are never silently truncated. Runtime profiles select a combined input/output
ceiling: `mac-128k` (131072, default), `mac-100k` (102400, fallback) or `native-262k`
(262144). Checkpoint/RoPE/tokenizer file hashes are unchanged across profile selection.
Output caps and bounded training examples are separate budgets. Long-context
behavior is measured through 32512 actual input tokens with a 256-token output
reservation. 100K/128K/262K inference remains unverified; measured memory savings
come from smaller prefill chunks, not the operating ceiling.

## Historical first-pass evidence

These completed DEV results used a **2048 total-output-token cap** and historical
`FINAL:` prompts/scorer v5. Thinking lengths are right-censored, not natural
completion lengths. The prompt wording itself can provoke format deliberation;
The completed Phase 2 prompt pilot measures its contribution alongside seed
variance and ordinary mistakes; higher-cap diagnosis is now reported separately.

| Variant | Task-correct / 60 | Median / P95 thinking tokens | Cap failures |
|---|---:|---:|---:|
| A: official thinking | 0 | 2048 / 2048 | 60 |
| B: repetition penalty 1.05 | 4 | 2048 / 2048 | 56 |
| A0: official non-thinking control | 24 | 0 / 0 | 17 |

A generated 60.4 output tokens/s including prefill; MLX allocator peak was 1.684 GB
and sampled RSS peak 2.140 GB, overlapping memory measures. B reduced mean total
output only 2.0%, with unchanged median/p95 thinking length. A0 changes both mode
and its official sampler; zero explicit thinking tokens does not mean no calculations.
No material efficiency improvement has been established. Zero detected exact cycles
does not exclude repeated reconsideration.

The [first-pass report](reports/first-pass.md), [baseline](reports/baseline.md),
[sampling ablation](reports/sampling_ablation.md), [default-mode control](reports/nonthinking_control.md)
and [trace review](reports/trace_review.md) remain unchanged and discoverable.
These are small DEV measurements, not general capability or untouched TEST results.

## Reproduce

Apple Silicon macOS, Python 3.12 and [uv](https://docs.astral.sh/uv/). No Docker.

```bash
uv sync --frozen
uv run --frozen pytest -q
uv run --frozen ruff check qwenlean scripts tests
uv run --frozen python scripts/validate_environment.py
uv run --frozen qwenlean eval --config configs/baseline.yaml
uv run --frozen python scripts/prompt_policy_ablation.py
```

Run model commands sequentially. A repository-wide OS lease rejects duplicate
workloads; do not remove its lock file while a process is active. Configurations,
model pins, environments, dataset hashes, seeds, full outputs, emitted IDs and
metrics are saved per run. Weights/caches/raw run directories stay out of Git.
Environment validation refuses existing output; use `--output` for a new manifest.

During the current safety-restricted stage, model execution uses the supervised
smoke and bounded DEV driver in the [active plan](docs/project-roadmap.md).
Historical bare inference/diagnostic examples describe interfaces, not permission
to bypass fresh admission and independent monitoring.

```bash
uv run --frozen qwenlean analyze runs/<run>
uv run --frozen qwenlean eval --config <same-config> --dataset <same-dataset> --resume runs/<incomplete-run>
uv run --frozen qwenlean compare-prompts runs/<study> runs/<study> --left-policy P3 --right-policy P2 --output reports/<new-comparison>.json
```

Read the [operating guide](docs/guide.md) for exact diagnostic, candidate and guarded
training commands. Historical reports are protected: reanalysis and report builders
require new derived destinations.

## Methodology

| Stage | Evidence / gate |
|---|---|
| DEV prompt study | 12 tasks × 3 matched seeds × 4 policies; official thinking, guard off |
| Targeted tail | Seven predeclared cases, staged 2K/4K/8K; at most two at 16K |
| Early exit | Explicit forced-close probes on saved own-prefix tokens; separate from natural stopping |
| Measurement calibration | Source-linked DEV judgments, local embeddings and exact guard replay |
| Historical natural best-of-N | Completed negative result; offline reproduction only, excluded from SFT |
| Optimizer smoke | Approved TRAIN targets, actual LoRA steps, save/reload/inference verification |
| External reference data | Pinned licensed human solutions, published QA, exact screening and source-preserving targets |
| Real SFT | One bounded pilot only after external quality, complete matched baseline, optimizer and capacity gates |

TEST stays sealed from model evaluation and training selection. Import contamination
checks hash official GSM8K TEST questions only; no TEST solutions are tokenized or
used as targets. TRAIN/DEV are distinct and source proportions are explicit.
Procedural code/stimuli and this repository are Apache-2.0; imported GSM8K human
solutions retain their separate MIT notice. No paid API generation or proprietary
closed-model targets are used. DEV reviewer annotations stay outside training.

## Layout and documentation

```text
configs/           # stock samplers and explicit diagnostic configurations
qwenlean/
  datasets/        # versioned tasks, prompt policies, provenance
  evaluation/      # durable runs, comparisons, task-clustered statistics, censoring
  inference/       # MLX backend, token partitioning, defensive streaming
  metrics/         # literal/lexical/semantic proxies, conclusions, guard replay
  generation/      # historical natural selection, reproduction only
  training/        # quality contracts and isolated MLX LoRA optimizer
  scoring/         # frozen v5 and prompt-policy v6 terminal scoring
  utils/           # hashes, environment manifests, single-model lease
scripts/, tests/, .github/workflows/
data/splits/       # historical v1 and structurally held-out v2 pools
reports/, docs/    # measured evidence, contracts, guides and research log
runs/              # ignored full local run artifacts
```

See [Phase 2 methodology](docs/phase2-methodology.md), [architecture](docs/architecture.md),
[metrics](docs/metrics.md), [research log](docs/research-log.md) and
[tracked file manifest](docs/repository-files.txt).

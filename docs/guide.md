# Running QwenLean

Current work uses licensed external human reasoning, starting with 768 original
GSM8K TRAIN solutions. Qwen is the student/evaluation target only. No Qwen/LFM
teacher or rewrite/judge pipeline and no LM Studio commands. The completed natural
pilot and later solver corpus are preserved as historical evidence, excluded from
current SFT. See [source comparison](../reports/external-source-comparison.md),
[data strategy](training-data-strategy.md) and [corpus audit](../reports/external-human-pilot.json).
Phase 4C reconciled one ordinary chunked-loss update and three unsafe-prefix
updates. The partial unsafe checkpoint is quarantined and rejected before model
loading. No successful four-step smoke or approved adapter exists. Fresh admission
failed both starting RAM and occupied-swap gates, so no Phase 4C GPU job ran.
See [corrected evidence and operating decision](../reports/phase4c-review.md).

This guide describes implemented commands. It does not assume an adapter,
optimized decoder, successful training dataset, or benchmark improvement exists.
Use the status and reports in the README for measured findings.

The [active completion plan](project-roadmap.md) reconciles the entire pipeline
and remaining gates. During the current safety-restricted stage, use the supervised
smoke and bounded DEV driver below for model execution. Historical bare model
commands in this guide describe interfaces and cannot bypass admission/monitoring.

## Windows workstation: WSL2 Ubuntu (active path)

Native Windows is not a validated target. Use WSL2 Ubuntu for git, uv, Python,
tests and model jobs. Keep Zed on Windows and open the distro checkout
(`projects: open wsl`, pick the distro, then `~/src/LeanQwen`); confirm the
integrated terminal is inside that distro and repository.

```powershell
wsl --install -d Ubuntu      # only when no Ubuntu distro exists
wsl -l -v                    # expect VERSION 2
```

Inside the distro (Linux filesystem, never `/mnt/c` for the checkout or cache):

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
git clone https://github.com/lukifer23/LeanQwen.git ~/src/LeanQwen
cd ~/src/LeanQwen
uv python install 3.12
uv sync --frozen
uv run --frozen ruff check qwenlean scripts tests
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uv run --frozen pytest -q -m 'not local_tokenizer and not mlx'
uv run --frozen python scripts/check_tokenizer_setup.py --fetch
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uv run --frozen pytest -q -m local_tokenizer
```

The Windows NVIDIA driver provides the WSL GPU; do not install a Linux display
driver. `nvidia-smi` may live at `/usr/lib/wsl/lib/nvidia-smi`. The CUDA extra is
an explicit, TRL-free stack:

```bash
uv sync --frozen --extra cuda
uv run --frozen --extra cuda python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_bf16_supported())"
```

## Restore or rebuild the pinned artifacts

```bash
uv run --frozen python scripts/bootstrap_artifacts.py check
uv run --frozen python scripts/bootstrap_artifacts.py fetch   # pinned GSM8K + metadata/tokenizer
uv run --frozen python scripts/bootstrap_artifacts.py build   # candidate corpus + 56-task DEV
uv run --frozen python scripts/bootstrap_artifacts.py check   # stock cohort must read ready
```

`check` reports stock DEV readiness and training readiness independently. Training
requires publisher-QA evidence. The original v1 artifact
(`gsm8k-human-qa-paper.html`, SHA-256 `4ea90b14…`) is absent on the workstation and
remains refused; the live page hashes differently and no hash was replaced. The
approved v2 basis is a separately captured, pinned copy at
`data/raw/external-permissions-20261012/gsm8k-human-qa-paper-v2.html`
(SHA-256 `3a5b3ca3…`); see the
[evidence migration](../reports/publisher-qa-evidence-migration-v2.md). Approve
with the version selected explicitly:

```bash
uv run --frozen python scripts/bootstrap_artifacts.py approve \
  --qa-evidence-version v2 \
  --tracked-report reports/external-human-pilot-v2.json
```

The approval still requires the file itself, re-runs source permission and exact
source/template/EOS binding, and publishes new v2 pool paths and hashes while the
v1 manifest and report stay untouched. If the exact v1 archive is ever restored,
`--qa-evidence-version v1` reproduces the historical approval.

The bootstrap stages every output, verifies the tracked identities and refuses to
overwrite existing evidence. It regenerates the 768-row candidate corpus, the
32-task procedural retention cohort, the 56-task frozen DEV protocol, and (with
approval) the 768-row TRAIN pool plus the eight-row smoke subset. Weights are
fetched separately (`fetch --weights`) and only for authorized model work.

## CUDA stock baseline

```bash
uv run --frozen --extra cuda python scripts/preflight_cuda.py --check-only
uv run --frozen --extra cuda python scripts/preflight_cuda.py --output reports/cuda-preflight-<new>.json

# bounded qualification: first two frozen tasks in both templates (four jobs)
uv run --frozen --extra cuda python scripts/phase4_dev.py \
  --cohort data/generated/external-human-v1-frozen-dev \
  --output runs/cuda-qualification-<new> \
  --resource-profile configs/evaluation/stock-dev-cuda-supervised.yaml \
  --overlay configs/evaluation/stock-dev-cuda-overlay.yaml \
  --qualify 2 --batch-jobs 4

# full frozen cohort: 112 jobs, serial supervised batches, stop at first failure
uv run --frozen --extra cuda python scripts/phase4_dev.py \
  --cohort data/generated/external-human-v1-frozen-dev \
  --output runs/cuda-stock-dev-<new> \
  --resource-profile configs/evaluation/stock-dev-cuda-supervised.yaml \
  --overlay configs/evaluation/stock-dev-cuda-overlay.yaml \
  --batch-jobs 4 --serial-invocations 28
```

`--inspect` prints a saved-job inventory without loading a model. An interrupted
or failed attempt is preserved; resuming it requires an explicit
`--retry-failed`, which allocates a new unique attempt instead of regenerating a
durable sample. The final report is published only after the watchdog exits
cleanly, and the frozen protocol, prompts, sampler, seed and cap are unchanged by
the device overlay.

## CUDA four-update LoRA smoke

Training requires the approved v2 pools; the entry point re-runs source,
template/EOS and record binding before loading tensors. It refuses an existing
output, performs its own resource admission and requires the live owned watchdog.

```bash
uv run --frozen --extra cuda qwenlean train-sft \
  --config configs/training/external-human-smoke-cuda.yaml \
  --dataset data/processed/external-human-smoke8-v1-v2/train.jsonl \
  --quality-manifest data/processed/external-human-smoke8-v1-v2/manifest.json \
  --output adapters/cuda-smoke-<new>
```

An adapter loads only through the CUDA approval gate: completion, smoke report,
identity, the frozen-base certificate, exact reload logits and the saved
file/tensor hashes must all agree. MLX approval cannot authorize a PEFT
checkpoint and vice versa. To evaluate against the frozen DEV cohort, pass
`--adapter adapters/<approved>` to `scripts/phase4_dev.py` with the same CUDA
overlay and a separate output root, then use `compare-paired`.

## Apple Silicon MLX (historical path)

Use Apple Silicon macOS, Python 3.12 and uv. The default project dependencies
include MLX on that platform.

```bash
uv sync --frozen
uv run --frozen pytest -q
uv run --frozen ruff check qwenlean scripts tests
uv run --frozen python scripts/validate_environment.py
uv run --frozen python scripts/smoke_inference.py
```

The optional `compat` dependencies install PyTorch, PEFT and TRL for compatibility
inspection; they are not an implemented training pipeline. Check probe artifacts
for exact support boundaries. `smoke_inference.py` is a diagnostic with no presence
penalty; it is intentionally not the official baseline sampler.

## Build and evaluate

The tracked small split pools are reproducible. Rebuilding overwrites these files
with the same generator seeds; do not change generator versions in the middle of
an experiment. Keep a run's dataset hash and IDs when comparing variants.

```bash
uv run --frozen qwenlean build-dataset
uv run --frozen qwenlean eval --config configs/baseline.yaml
uv run --frozen qwenlean eval --config configs/nonthinking.yaml
```

Both commands above use DEV by default. No TEST evaluation is needed for this
milestone. The CLI can evaluate a supplied JSONL via `--dataset`; reserving TEST
is an experimental policy, while the training provenance gate rejects non-TRAIN
records. A model process lock rejects concurrent model commands. Run them in
sequence; completed commands release the lock. Do not delete the lock file while
a workload is active.

Each `eval` prints its new directory. A run is complete only when its
`completion.json` says `complete`; an interrupted JSONL is partial evidence and
must not be reported as a complete benchmark. Weights remain in the user's
Hugging Face cache, separate from the repository.

## Inspect and compare

Substitute actual directories for the shell placeholders below:

```bash
uv run --frozen qwenlean analyze runs/<A-run>
uv run --frozen python scripts/sampling_ablation.py --baseline-run runs/<A-run>
uv run --frozen python scripts/create_reports.py --baseline-run runs/<A-run> --nonthinking-run runs/<A0-run> --output-dir reports/<new-derived-report-directory>
```

The sampler script uses twelve DEV examples (two per family) for a three-candidate
single-variable sweep. It can decline to promote any candidate. If it selects
one, it runs the full DEV suite and measures repeatability of pilot token IDs.
`reports/sampling_measurements.json` records the decision. A pilot cannot be
paired against a full 60-example run: compare exactly matching sample sets.
`--pilot-runs <cooler-run> <presence-zero-run> <repetition-run>` can reuse completed
pilots or resume an ordered partial pilot with an identical configuration and
dataset hash. A resumed run appends only pending generations. This recovery option
belongs to the sweep script; general `eval --resume` is now implemented for runs carrying the new scoring contract. Historical completed/aborted runs are protected.

```bash
uv run --frozen qwenlean compare runs/<A-run> runs/<B-run>
uv run --frozen qwenlean generate --config configs/baseline.yaml --prompt 'Compute 17 * 23.' --output runs/one-generation.json
```

`analyze` aggregates saved metrics and does not generate text or change scoring.
Metric reanalysis must write a new derived directory:

```bash
uv run --frozen python scripts/recompute_metrics.py runs/<source> --output runs/<new-derived-analysis> --scoring-version terminal_numeric_policies_v6
```

It preserves original configurations, raw output and historical measurements.
Derived metrics carry their source run, source scoring versions and new version.
Do not replace first-pass v5 reports with a new scoring contract.

Read `docs/metrics.md` before interpreting any efficiency statistic. In particular,
a 2048-total-output-token cap bounds observed percentiles; zero detected exact
cycles does not exclude semantic reconsideration; and candidate correct-number
appearances do not prove the model had reached a reliable solution.

## Not implemented

The Phase 2 candidate and SFT interfaces described below are implemented but have
not yet completed real model validation. Trajectory compression, preference
optimization and adaptive budgets remain unimplemented. CUDA stock inference is
implemented for the WSL2 workstation; CUDA training is not yet implemented. No
trained checkpoint or training improvement is currently claimed. The optional exact-cycle guard
exists but remains experimental; enabling `loop_guard.enabled` changes termination
and needs real false-positive inspection before use as a default.


## Phase 2 task/policy and multi-seed evaluation

```bash
uv run --frozen qwenlean eval --config configs/baseline.yaml --limit 12 --prompt-policy P0 --replicates 3
uv run --frozen qwenlean eval --config configs/baseline.yaml --limit 12 --prompt-policy P0 --replicates 3 --resume runs/<incomplete-run>
uv run --frozen python scripts/prompt_policy_ablation.py
# Same single study after interruption:
uv run --frozen python scripts/prompt_policy_ablation.py --resume runs/<incomplete-study>
uv run --frozen qwenlean compare-prompts runs/<study> runs/<study> --left-policy P3 --right-policy P0 --output reports/<new-comparison>.json
```

The ordinary CLI limit selects the first tasks; the study script selects the
historical balanced two-per-family twelve-task subset. Policies are interleaved
within task/replicate to reduce block-order timing confounding. Three seeds per
policy are twelve task clusters, not 36 independent problems. P0 format adherence
is null because it imposes no format. New runs save explicit stream errors and
halt on invalid termination; they never relabel an exception EOS or cap completion.

Resume requires all supplied arguments to recreate the exact saved config/dataset.
Completed runs are protected. Optional torch/PEFT/TRL packages are not needed for
ordinary MLX evaluation. Environment validation writes a separate current artifact,
requires no compatibility extra and refuses existing paths. `analyze` prints by
default; use `--output` for a new summary without changing historical artifacts.

Read [Phase 2 methodology](phase2-methodology.md) for stream/resume/scoring contracts
and context-window preservation. The 262144-token architectural window is retained;
the default runtime combined input/output ceiling is 131072. Select `mac-100k` or
`native-262k` explicitly when needed. Output budgets and bounded smoke-training
sequence lengths do not change architecture or RoPE. See [context commands](context-management.md).

## Automated checks

GitHub Actions runs Ruff and device-free tests on Linux without downloading model
weights. MLX-only unit tests and the offline pinned-tokenizer checks are marked
`mlx` and `local_tokenizer`; run the complete suite on the Mac with its cached
checkpoint. The Linux command is:

```bash
uv sync --frozen
uv run --frozen pytest -q -m 'not local_tokenizer and not mlx'
```

The optional `semantic` dependency group prepares local embedding analysis; it
is not needed for ordinary Qwen evaluation. Install optional dependencies only
between model workloads so a running experiment keeps its recorded environment.


## Procedural-v2 and diagnostic controllers

```bash
uv run --frozen qwenlean build-dataset --version v2 --per-bin 2 --output data/splits/<new-v2-directory>
uv run --frozen python scripts/termination_tail.py
uv run --frozen python scripts/early_exit_probe.py
```

The v2 builder refuses nonempty destinations. The tracked first v2 pool contains
64 tasks per split, eight families and four structural difficulty bins. Numeric
ASTs, logic ASTs, state operation patterns, sequence operations, ordering sizes,
algebra forms and word-problem templates define structural signatures. Cross-split
signature and exact semantic-task collisions are rejected; this does not prove
conceptual independence. `trivial` is relative to the family, not model accuracy.
TEST has no generated model responses.

The tail controller requires the completed prompt study. It follows the committed
seven-case protocol, skips larger caps after EOS and verifies exact emitted-ID
prefixes. A prefix divergence stops escalation and writes its evidence. The
counterfactual controller forces closure on six saved DEV reasoning prefixes and
uses a separately labeled greedy 128-token final budget. It does not modify the
source traces or demonstrate that ordinary Qwen would stop at those positions.
Controllers retain individual generations and validate saved contracts on restart.

## External ingestion and optimizer interfaces

The first source is original human GSM8K TRAIN at the revision specified in
`qwenlean/datasets/external_reasoning.py`. Archive exact original TRAIN, TEST and
MIT license files under names `gsm8k-train.jsonl`, `gsm8k-test.jsonl` and
`gsm8k-LICENSE`. The importer validates registered hashes; TEST questions are
used for contamination metadata only. Every output destination must be new.

```bash
uv run --frozen python scripts/audit_external_sources.py --gsm-archive data/raw/<pinned-source> --output data/raw/<new-bounded-audit>
uv run --frozen python scripts/import_external_reasoning.py --archive data/raw/<pinned-source> --output data/generated/<new-external-pilot> --count 768 --dev-count 64
uv run --frozen python scripts/approve_external_dataset.py --corpus data/generated/<new-external-pilot> --published-human-qa data/raw/<pinned-human-qa-publication>.html --output data/processed/<new-approved-pool> --config configs/training/external-human-smoke-supervised.yaml
```

The QA publication is the exact archived `2110.14168v2` HTML registered in
`external_contract.py`. Published human QA is an explicit bounded reference-data
approval basis, not formal verification of unannotated prose or fresh individual
inspection. Arithmetic/completion/repetition flags fail this route. An alternative
`--reviews <jsonl>` accepts actual individual human or permitted independent
frontier judgments. The importer's review bundle starts with every checkbox unset;
no coding-agent prose or rewritten response may enter targets.

```bash
uv run --frozen --no-sync qwenlean train-sft --config configs/training/external-human-smoke-supervised.yaml --dataset data/processed/<actual-approved-pool>/train.jsonl --quality-manifest data/processed/<actual-approved-pool>/manifest.json --output adapters/<new-external-smoke>
```

Freeze DEV before model training; this CPU operation does not generate responses:

```bash
uv run --frozen python scripts/freeze_external_dev.py --corpus data/generated/<external-pilot> --retention data/generated/<existing-procedural-cohort> --output data/generated/<new-frozen-dev> --report reports/<new-protocol>.json
uv run --frozen python scripts/phase4_dev.py --cohort data/generated/<frozen-dev> --output runs/<new-stock-baseline>
```

The frozen external-human-v1 cohort has 24 source DEV questions (eight per
operation-count bin) plus the existing 32 procedural retention tasks. Both modes
use the same task identities and respective fixed samplers; no TEST evaluation.
Run stock and adapter separately with the identical cohort; `--adapter` selects
a saved unfused adapter. A baseline stop stays partial evidence, never accuracy.

Only run after source/quality and resource gates pass, one workload under the lease.
This is four real optimizer steps for technical validation, not an improvement
experiment. The maximum training sequence is 1024; actual human pilot sequences
are all under 512, complete and never truncated. Completion of this smoke will
not establish longer-sequence capacity. One optimizer update is measured in a
failed retry; the full technical smoke remains incomplete.

SFT checks permission before reading tokenized records or loading tensors, then
reproduces exact source text, official thinking prefill, first supervised token,
closing think, final answer and EOS. Prompt tokens are loss masked. Batch size one,
AdamW, accumulation and explicit mixed-attention LoRA modules are implemented.
All frozen live base tensors are fingerprinted before/after and after fresh reload,
including unadapted layers, embeddings and norms. Adapter logits must match after
save/reload and fresh inference must succeed. Existing destinations are refused;
optimizer resume is not implemented. Native context/RoPE/tokenizer remain unchanged.

No improvement pilot starts until the matched stock baseline is complete and
hardware feasibility is measured. Do not use training loss or earlier EOS as a
substitute for paired correctness/efficiency and capability-retention evaluation.
The earlier procedural DEV cohort is a retention/domain-shift check relative to
GSM8K; its historical solver ID/OOD labels do not describe the new teacher corpus.

## Historical natural/solver reproduction only

The 16×4 Qwen pilot is complete. No new teacher generation/resume is permitted.
Offline reanalysis requires an explicit completed archive and new destination:

```bash
uv run --frozen python scripts/train_candidates.py --publish-run runs/<completed-natural-pilot> --output data/generated/<new-historical-analysis>
```

Natural and solver approval/build scripts require `--historical-reproduction`
and emit reproduction-only manifests. Current SFT rejects them; original validators
retain their exact-parent/proof checks. Do not relabel historical targets external.
The [solver contract](phase4-verified-reasoning.md) records the superseded experiment.

Tail-controller recovery uses separate durable job directories for each task/cap.
A saved generation is reused even if report publication was interrupted; contract
changes, duplicate attempts and explicit generation failures are refused. Resume
never appends to a completed single-generation archive.

Once the completed prompt report exists, export measured figures with
`uv run --frozen python scripts/plot_phase2.py`. It reads completed report artifacts;
the optional tail figure distinguishes known survivors from earlier-censored
unknowns. Prompt lengths are observed capped lengths, not natural completion
lengths. Boundary task-bootstrap intervals can be degenerate on this small pilot.

## Publish compact data evidence

```bash
uv run --frozen python scripts/summarize_external_sources.py --archive data/raw/<bounded-audit> --output reports/<new-derived-source-measurements>.json
uv run --frozen python scripts/report_external_pilot.py --candidates data/generated/<pilot> --approved data/processed/<approved-pool> --smoke data/processed/<approved-smoke> --config configs/training/external-human-smoke-supervised.yaml --output reports/<new-corpus-audit>.json
```

The corpus report reproduces both approval/source contracts and tokenization;
its zero-step status is scoped to the corpus milestone. Future optimizer results
must be recorded in a separate measured report.

## Hardware admission after the pressure event

Use the supervised training profile and its independent CPU watchdog; do not run
`external-human-smoke-bounded-prefix.yaml`, which is retained as a rejected
historical configuration. Current validation rejects its unsafe option before
model loading. CPU equivalence does not authorize a GPU experiment. Model jobs
remain stopped after the pressure event until fresh resource admission passes.
Inference/context controllers do not yet carry the new independent monitor and
must not be used to bypass this stop. The corpus and license audit remain valid.
See [saved safety results](../reports/local-training-resource-safety.md).

Check current training admission without any model/tensor loading:

```bash
uv run --frozen python scripts/check_training_resources.py --config configs/training/external-human-smoke-supervised.yaml --output runs/<new-cpu-admission-check>
```

Exit2 means admission refused; its exact RAM/swap snapshot remains saved. Exit0
means only CPU resource admission/readiness passed, not GPU feasibility or a
successful optimizer experiment. The supervised SFT command repeats admission and
requires a live owned watchdog before loading weights. Native MLX memory settings
are guidelines; independent running-pressure checks must remain enabled.

## Phase 4C supervised baseline and retry

The cohort is immutable:24 source questions plus32 procedural retention tasks,
56 tasks × thinking/non-thinking =112 jobs. Keep its task/prompt/seed/scorer/model
contracts. The driver uses a supervised resource policy and a fresh watchdog
session for each bounded invocation; no backend import/loading before admission.

Since 2026-11-12 the baseline defaults to the inference-only profile
`configs/evaluation/stock-dev-inference-supervised.yaml`: 6.5 GiB starting
available RAM (unchanged 4 GiB running reserve + the measured 2.140 GB stock
2048-token RSS peak + 0.5 GiB margin). Swap, RSS, MLX and wall limits equal the
training smoke's. `validate_resource_profile` hard-codes those floors, so a
profile file cannot weaken them, and the chosen profile hash is bound to the
output directory. The training smoke keeps its own 8 GiB admission. The frozen
protocol's own 4 GiB generation floor is unchanged.

Inspect saved jobs on the CPU:

```bash
uv run --frozen --no-sync python scripts/phase4_dev.py --cohort data/generated/external-human-v1-frozen-dev --output runs/phase4c-stock-dev --inspect
```

After healthy admission, a stock-only batch can execute at most two new jobs:

```bash
uv run --frozen --no-sync python scripts/phase4_dev.py --cohort data/generated/external-human-v1-frozen-dev --output runs/phase4c-stock-dev --batch-jobs 2 --retry-failed
```

Serial completion without retries, one job per fresh supervised process:

```bash
uv run --frozen --no-sync python scripts/phase4_dev.py --cohort data/generated/external-human-v1-frozen-dev --output runs/phase4c-stock-dev --batch-jobs 1 --serial-invocations 112
```

Each child performs its own admission. The first refusal, resource stop or failed
job ends the sequence with exit 2; it never passes `--retry-failed`.

`--retry-failed` permits a new timestamp/UUID attempt for an existing failed job;
it never overwrites/resumes failed files or regenerates an accepted durable EOS/cap
row. Config/model/scoring changes or duplicate successful records fail closed.
A new failure ends that invocation; there is no automatic retry loop. Infrastructure
failures stay outside correctness denominators. Mode/overall aggregates appear
only when all112 jobs are accepted; until then CPU inventory reports pending jobs
and raw failure/resource events with accuracy null. Do not reuse historical32-task
measurements as the completed external-human56-task baseline.

Watchdog sessions use random identity tokens, exact PID/create-time checks, fresh
heartbeats and durable stop records before signaling only the owned trainer. A
separate liveness thread detects monitor death during blocking work. The total
120-second smoke deadline covers loading, training, integrity, save/reload and
short inference; the15-second gradient deadline applies only to the gradient phase.
CPU fixtures verify monitor-death and normal timeout interruption/cleanup. Metal
session behavior remains unvalidated, and sampled checks cannot guarantee protection
from arbitrarily fast spikes. Native MLX memory limits are guidelines, not hard caps.

Reproduce the historical checkpoint/accounting audit without a model:

```bash
uv run --frozen --no-sync python scripts/audit_phase4c_training.py --output reports/<new-derived-historical-audit>.json
```

Leave the original zero-step report and checkpoint bytes intact. No inference from
quarantined weights; only a complete source/integrity/reload-approved adapter can
be attached. The source corpus and license audit are unchanged. Phase4C does not
authorize a128-update improvement run; future SFT configuration selection requires
the completed technical gates and full stock baseline.

## Phase 4D quiet-session qualification

The saved Phase 4D admission failed: 6.909 GiB available RAM (8 GiB required)
and 2.483 GiB occupied swap (2 GiB maximum). No model job followed. The measured
shortfall was 1.091 GiB RAM and 0.483 GiB excess swap; values fluctuate and clearing
one does not prove the other passed. Close unused browser tabs/windows and inactive
app sessions yourself if appropriate. Persistent occupied swap may require a
user-controlled restart followed by a quiet session. Do not kill other projects,
clear their caches, reboot automatically or loosen guards.

Admission 02 was subsequently refused on the explicit user-requested follow-up:
6.168 GiB available RAM and 2.483 GiB occupied swap. Its measured RAM shortfall
is 1.832 GiB; swap still exceeds the ceiling by 0.483 GiB. See the
[fresh follow-up snapshot](../reports/phase4d-resource-followup-02.json). No model
loaded or automatic retry followed.

Admission 03 on 2026-10-18 refused for RAM only: 5.790 GiB available against 8 GiB
required; 0.943 GiB occupied swap passes the 2 GiB ceiling. No model work or retry
followed. The [current CPU audit](../reports/project-readiness-20261018.json)
revalidates both source pools and still finds 0/112 frozen stock DEV jobs.

The next fresh CPU check, after a user-controlled resource change, is:

```bash
uv run --frozen --no-sync python scripts/check_training_resources.py --config configs/training/external-human-smoke-supervised.yaml --output runs/phase4d-resource-admission-04
```

Only if admission passes, no competing model is active and conditions remain
healthy, execute one smoke in a new directory:

```bash
uv run --frozen --no-sync qwenlean train-sft --config configs/training/external-human-smoke-supervised.yaml --dataset data/processed/external-human-smoke8-v1/train.jsonl --quality-manifest data/processed/external-human-smoke8-v1/manifest.json --output adapters/phase4d-supervised-smoke-01
```

Refusal/failure ends the attempt; no automatic retry. Complete stock DEV through
the existing monitored driver only with healthy admission. Inspect failed attempts
before requesting an explicit retry. Normal adapter loading and CPU metadata
verification require complete technical approval. The trainer's pending-save reload
is limited to the current live supervised attempt. Forensic byte auditing of an
unsafe file does not approve inference from it.

The [Phase 4D report](../reports/phase4d-review.md) and
[proposal manifest](../reports/phase4d-progress.json) record a conditional first SFT
configuration. It is not executable approval: stock baseline, full smoke,
499-token complete-example capacity and a measured longer-run deadline are still
required. The unchanged 120-second smoke deadline cannot authorize 128 updates.

CPU-only readiness inventory, using an existing admission record and a new output:

```bash
uv run --frozen --no-sync python scripts/audit_project_readiness.py --admission runs/phase4d-resource-admission-03/resource-admission.json --output runs/project-readiness-next.json
```

This command never retries admission or launches a model. Missing/invalid archives
produce explicit evidence errors. A saved admission cannot authorize a new process.

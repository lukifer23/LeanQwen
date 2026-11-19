# QwenLean working rules

- Keep every update on `main`. Do not create branches or worktrees. Do not force-push.
- Remote: https://github.com/lukifer23/LeanQwen.git. Make logical commits and push completed milestones.
- Keep exactly one model workload active. Use `model_process_lock` for inference,
  probes, data generation and future training. Check process ownership before
  terminating anything; do not kill unrelated applications.
- Never invent measurements. Retain raw outputs and failed-run explanations.
- TEST is reserved; use DEV for sampler selection and TRAIN for candidate generation.
- No proprietary closed-model outputs in training data without verified permission.
- Do not use LM Studio, including status commands. Never use Qwen-family, LFM, weak/small local models or LeanQwen as a teacher, target rewriter/compressor, subjective reasoning judge or dataset-cleaning model. Qwen is the student/evaluation target through direct Python/MLX. Historical Qwen targets are reproduction-only and excluded from current SFT.
- No Docker. No long training until baseline/decoding diagnosis and dataset quality gates.
- The critical teacher/data-source addendum supersedes the earlier solver-primary Phase 4 plan: prioritize licensed external human/strong-model worked reasoning, starting with original GSM8K TRAIN and audited OpenR1. Deterministic solvers verify data; their authored targets are excluded unless a future separate ablation is explicitly authorized. Preserve all previous corpora/reports/raw evidence. No new natural-Qwen teacher collection or automatic fallback targets.
- Verify dataset license AND upstream output permissions, immutable revision, provenance and benchmark contamination. No GPT/Codex, Claude or Gemini authored solutions without verified authorization. Coding-agent prose/solutions never become targets. Subjective quality uses individual human or provider-authorized independent strong review. For the bounded original GSM8K human-reference pilot (at most 1,000 examples), published worker-agreement QA plus exact screening is an explicitly scoped approval basis: do not claim fresh individual review or formal prose verification. Unknown/unverified claims stay separate.
- No paid API calls without explicit user approval of provider and spend. Source permission and complete-record quality approval must pass before any SFT tensor loading. Freeze matched DEV, validate exact template/EOS, then four-step MLX smoke, integrity/reload, measured capacity and one bounded SFT pilot only after all gates pass. Current solver/natural approvals cannot authorize training under the new policy.
- Hardware pressure correction: frozen-prefix materialization is disabled after unsafe GPU evidence. CPU equivalence is not GPU memory validation. Training must pass admission before model loading and run with the independent CPU watchdog during native evaluation. The supervised smoke requires 8 GiB starting available RAM, at most 2 GiB existing swap occupancy, preserves 4 GiB running reserve and checks occupied-swap growth as well as swap-out counters. MLX memory-limit settings are guidelines, not hard caps. Do not bypass these guards or automatically rerun the unsafe profile. After the pressure event, keep model jobs stopped until fresh resource admission and an appropriate monitored profile pass; do not launch inference/context probes through an unmonitored controller.
- Phase4C authorizes CPU failure reconciliation, safe watchdog/controller fixes, one supervised four-step smoke only after healthy admission, and the immutable56-task stock baseline in monitored bounded batches. A128-update improvement run is NOT authorized. No automatic GPU retry after failure. Unsafe-prefix history is corrected by a new derived audit: three completed updates, a valid but quarantined step-two checkpoint, interrupted fourth step; never reactivate that path or infer from that checkpoint. Preserve original reports/raw bytes. Watchdog identities/status must be fresh and bound, stops durable before signaling, and monitor failure must fail closed; sampled checks are not a guarantee against instant spikes.
- Verify changes with `uv run --frozen pytest -q` and Ruff as appropriate.
- User-delegated 2026-11-12: the stock/adapter DEV cohort is inference-only and uses `configs/evaluation/stock-dev-inference-supervised.yaml` (6.5 GiB admission; 4 GiB reserve, swap/RSS/wall limits unchanged, floors enforced by `validate_resource_profile`). This does not relax the 8 GiB training-smoke admission or authorize optimizer work. `--serial-invocations` stops at the first refusal/failure and never retries. Qwen3.5-0.8B is the locked model.

- Preserve the native 262144-token model/position/RoPE configuration. Reversible runtime profiles are mac-128k (131072, default), mac-100k (102400, explicitly authorized fallback), and native-262k (262144). Refuse excess combined input/output budgets; never truncate. Output and training sequence budgets are separate.
- Preserve historical v1/v5 artifacts; new prompt experiments use independent IDs/scoring contracts and task-clustered replicate statistics.

- Phase 4D continues the same source and hardware contracts: make one fresh CPU admission, then at most one qualified four-step smoke and serial monitored stock DEV batches. Admission refusal or a resource failure stops model work with no automatic retry. Full improvement SFT remains proposal-only. Internal pending-checkpoint reload requires the live owned watchdog, exact attempt/config/source and saved tensor hash; ordinary loading and offline adapter verification require complete approval. Preserve every prior attempt.

- Workstation CUDA authorization (user-delegated 2026-11-19): WSL2 Ubuntu 24.04 on the
  RTX 2000 Ada workstation, driver 596.71, torch 2.14.1+cu130, Python 3.12. This
  authorizes the CUDA stock inference qualification and monitored baseline only; it
  does not authorize optimizer work. Device profile
  `configs/evaluation/stock-dev-cuda-supervised.yaml`: at least 8 GiB host RAM
  available, 8 GiB free VRAM at admission, 4 GiB free VRAM while running, at most
  2 GiB occupied swap at start, 128 MiB occupied-swap growth, 512 MiB swap-out
  growth, 6 GiB process RSS, and 600 s per invocation of at most four jobs. Missing
  mandatory telemetry, OOM, monitor failure, a refused admission or a timeout stops
  the sequence with no automatic retry and no unrelated process termination. The
  frozen Mac floors and MLX path are unchanged. The four-update CUDA LoRA smoke
  requires the approved v2 training evidence and the bounded smoke authorization.

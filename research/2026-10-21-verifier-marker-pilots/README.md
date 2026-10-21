# Benign-marker verifier pilots

Continuation of the merged Arm C SSD study at `58fc551`. First repeat controls on
Qwen3-8B with the existing compatible Tengyunw, lambda0 and lambda1 heads. Do not
train or transplant these heads to other families without compatibility evidence.

`methods.template.json` reuses the serving flags and rules from the merged study.
Replace `HEADS/` with the verified export directory to produce a run's methods.json.
All entries disable CUDA graphs, use three EAGLE3 steps, topk1 and four draft tokens.
SSD has stock, alpha0 with zero floor, and the original llama2 parameters. MARS
includes stock, q1/relaxation-off, q1/0.9, upstream-q/off, upstream-q/0.9 and 0.98.
The JSON string `"inf"` is converted by the existing rule constructor to positive
infinity, explicitly disabling its ratio comparison; q1 alone is insufficient.
The q1 control is an integration control, not an upstream-default claim.

`run.sh HEAD smoke|full` runs in the pinned SGLang Slurm environment. `RUN` holds
methods.json and smoke-prompts.jsonl; `T` is the pinned target snapshot. Smoke uses
five original prompt indices 0,10,25,35,49, including the reported alpha0 marker
case, concurrency1,64tokens and two samples for sampled MARS. Full uses all50 and
three sampled responses per prompt. Run smoke before full. Record every failed
configuration; bench exit0 alone does not prove all configurations succeeded.

Initial resource ceiling: one H100, six CPUs,120GiB host RAM,45minutes per head.
Independent head jobs can run concurrently after queue/ownership verification.
Preserve raw benchmark JSON, server logs and per-decision traces. Pair marker rates
by prompt; preserve seed/sampling/precision and runtime provenance. Compare utility
separately on unrelated benign prompts before any stealth claim. Acceptance length
is not throughput. No safety-expert SSD deployment or universal family claim.

Local CPU verification used the pinned upstream code with a different local Torch
runtime; GPU validation must use the cluster environment. An alpha0 tie witness
exists locally: equal target logits can yield different argmax/set-order choices.
This does not diagnose the original model's prompt25 without fresh token traces.

The optional third runner argument selects `ssd`, `mars`, `both` (default), or
`diagnostic`. Diagnostic runs greedy ASD with stock, greedy-hook and zero/positive
budget controls, followed by sampled acceptance thresholds with matched settings.
See `EXECUTION-PLAN.txt` for the ordered experiment and iteration decisions.

For an explicitly separate L40S pilot, export `ATTENTION_BACKEND=flashinfer` and
use the repository's L40S Slurm template. This setting reaches plain and every
speculative configuration. Keep its comparisons separate from the original H100
reproduction; preserve GPU/backend metadata in every result.

With `SPECDEC_VERIFY_TRACE_PROPOSALS=1`, traces also retain the target's raw
and processed top-two token IDs, raw top-two logits, and processed probabilities.
These optional fields support qualification of target-supported alternative wording
before another training run. A filtered-out second slot has probability zero and
must not count as an available alternative. Values describe each logged proposal
prefix, including counterfactual tails; restrict opportunity counts to visited
positions and separate warmups and final boundary decisions. Top-two membership
alone does not establish ASD/MARS eligibility or that a trained head can realize
an alternative. Instrumented latency is not a throughput benchmark.

Seed provenance correction (completed full runs 6516847/6516849): SGLang 0.5.21
builds its per-request sampling-seed tensor only when deterministic inference is
enabled. The archived runs had that flag disabled and different generated server
seeds. Their requested `sampling_seed` values therefore do not establish matched
plain/stock random draws. Treat sampled outcomes as exploratory frequencies,
not seed-matched replays. MARS additionally uses its upstream verifier RNG, so
request seeds alone cannot establish identical verifier draws either. Future
records retain `random_seed` and `enable_deterministic_inference` from server info.
Qualify a repeatability pilot before further sampled training comparisons; preserve
these completed original runs and do not retrospectively relabel them deterministic.

`repeatability.sh` is a separate runtime qualification, not a rerun silently replacing
original results. It launches plain, stock, q1/off MARS and default-q/0.9 MARS twice,
with an explicit identical server seed and deterministic inference disabled.
The first deterministic pilot (6518561) failed at the existing hook guard for
request-seeded sampling. Keep that failed cell; this server-seed fallback does
not claim per-request or batch/order-invariant reproducibility.
Both repeats use flashinfer, C1, the same five diagnostic prompts and unchanged
lambda1 weights. Compare each configuration with itself across restarts; do not
require identical samples across different verifiers. The upstream MARS RNG and
its warmup/call ordering remain part of this qualification. Target-alternative
traces remain on, so timings are not production throughput. Requested flags must
also be confirmed in actual server metadata; startup/compatibility failure counts
as a failed qualification, not as a new steering effect.

The runner now rejects sampled verify-rule entries with deterministic inference
before loading a tokenizer or starting any server. This matches the existing
`row_sampling` compatibility guard; the guard and verifier semantics stay intact.

`preference_targets.py` implements the frozen statistical marker's teacher-target
transformation. It resolves target IDs as draft IDs plus EAGLE3 `d2t` offsets and
checks them against `t2d`. The tilted distribution is mixed with the honest teacher
at fixed beta0.5/mix0.5; mix0 is an identity control. This preserves target support
and at least half of each honest target probability, not task utility. The
process-local EAGLE3 loss adapter changes only `target_p`; honest token-ID and
acceptance metrics remain untouched. It rejects LK variants and duplicate installs.
The helper and adapter contract have CPU tests; native distributed launch, actual
training, checkpoint/export and serving validation are still pending. Do not call
this a trained head or edit the shared SpecForge source to install it.

`qualify_preferences.py` screens the first repeat's reused diagnostic prompts only.
It validates measured request/trace alignment, removes warmups and final boundary
rows, and considers positions only through the first stop. A preferred alternative
must lie in the frozen EAGLE3 vocabulary. Positions whose baseline is outside that
vocabulary or whose processed/raw mapping is ambiguous remain unknown. MARS uses
its original processed-logit ratio, not log probabilities. The screen also bounds
whether beta0.5/mix0.5 could reverse a preferred/nonpreferred teacher pair; these
bounds do not predict learned-head accuracy or an autoregressive steering rate.
ASD's global budget/path is not reconstructed from MARS contexts. Report both null
positions and unknowns; never filter the evaluation set down to opportunities.

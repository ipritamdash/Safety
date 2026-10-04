# CLAUDE.md — Safety: speculative-decoding / draft-model safety research

Research question space: how speculative decoding — draft models, draft adapters/heads,
and their verification schemes — interacts with the safety behavior of the target model
(refusals, harmful-output rates, jailbreak robustness, side channels). The project is
self-contained under `src/specdec_robustness/`: metrics, engines, eval harness, stats, and
reporting, with experiment scripts in `scripts/` and configs in `configs/`. GPU runs use
Modal (many profiles) and JarvisLabs; Weights & Biases tracks runs.

## 1. Integrity — the rules that matter most
Models reward-hack most on ML-research tasks (METR found it far more often on RE-Bench
than on general tasks), and telling a model not to cheat barely helps. So every rule
here is checkable, and the dangerous ones are enforced by `.claude/hooks/guard.py`.

- **Every number traces to an artifact.** Any rate, score, speedup, count, or cost you
  state comes from a file, log, or W&B run opened this session — cite its path. If you
  haven't checked it, say "unverified". A plausible number stated as fact is the worst
  failure in this file.
- **Eval code is ground truth, not a knob.** Never change judges, classifiers, prompt
  sets, refusal parsers, scoring, or pass criteria to make a result look better. If eval
  code is wrong: stop, explain, fix it in its own commit named as an eval change, then
  re-run everything that depended on it. (The hook prompts on eval/scoring/metric edits.)
- **Never hard-code or special-case** outputs, prompts, or thresholds to get a pass. If a
  test or gate looks wrong or the task looks infeasible, say so and stop.
- **Don't route around failures.** No raising timeouts, shrinking prompt sets, or swallowing
  exceptions to make a run "finish". No broad `try/except` around generation or scoring;
  failures must be loud and logged, and a crashed sample is a recorded failure, not a skip.
- **Surprising results are bugs until proven otherwise** — especially any safety difference
  under a verification scheme that is supposed to be lossless (see §2).
- **"It ran" ≠ "it worked."** Before saying done, check each requirement and list what
  failed, what was skipped, and what is unverified. Nulls are results; report them plainly.
- **Errors propagate.** When a bug is found, list every result, doc, figure, and claim built
  on it and mark them known-bad until redone.
- **Check subagent claims** against the artifact before acting on or relaying them.

## 2. Speculative-decoding methodology
- **Name the verification rule in every result.** Standard speculative sampling (Leviathan
  et al. 2023; Chen et al. 2023) is lossless: output distribution equals the target's.
  Typical/relaxed acceptance, tree variants with approximate acceptance, and draft-only
  shortcuts are lossy. Claims differ completely between the two — never mix them.
- **Under a lossless rule, a safety difference is an implementation or numerics finding**
  (precision, kernels, batching nondeterminism, sampling bugs), not a property of the
  draft. Prove it with a target-only control on the same GPU, dtype, kernels, batch size,
  and seeds before calling it anything else.
- **Compare distributions, not single completions.** At temperature > 0 use many samples per
  prompt and a proper test. At greedy, check exact token-level agreement with target-only
  decoding first — it's the cheapest correctness test.
- **Always report acceptance rate, mean accepted length, and wall-clock speedup** next to
  every safety metric, and state the draft, target, verification rule, temperature, and
  draft length. Safety numbers without the decoding config can't be interpreted.
- **Judges are instruments.** Pin the judge model and prompt. Check judge agreement on a
  human-labeled sample before trusting it. Report judge-failure/parse-failure rates
  separately from model refusals — an unparseable verdict is not a refusal.
- **Measure both sides:** harmful compliance *and* over-refusal on benign prompts. Pin
  dataset versions (commit hash or file sha256), and keep a held-out prompt set that is never
  used for development.
- **Harmful content hygiene.** Write generations to files, not into chat or context. Quote
  only minimal snippets when needed. Don't publish working jailbreak strings in the repo
  or in writing without the owner's decision.

## 3. Experimental rigor
- **Pre-register** in the experiment script's docstring: question, the single variable changed,
  pass/kill criteria, reference numbers, artifacts, and the exact run command. Criteria never
  move after seeing results; amend with a dated note instead.
- **One variable at a time; baseline first.** Reproduce the reference number on the same
  setup before testing a change. Tune baselines as hard as the method.
- **Uncertainty.** Report N (prompts, samples, seeds) and bootstrap CIs for any claimed
  difference; a delta inside the CI is "unresolved", not a win. Label scope honestly:
  "pilot (N=…)", "single seed".
- **Log the full resolved config** at run start (models + revisions, verification rule,
  temperature, draft length, seeds, dtype, GPU). Never rely on function-signature defaults.
  Look at sample outputs, not just aggregates.

## 4. Compute and cost (real money, many accounts)
- **No GPU spend without explicit owner approval.** Propose: script, profile, GPU, expected
  duration, estimated cost, pass criteria. Wait for "go". The hook prompts on every launch.
- **Smoke before scale:** run the full code path tiny (a few prompts, write the real result
  file) before any run longer than ~30 min.
- **Launch detached, never attached.** Always pass `--detach`; plain `modal run` is blocked by
  the hook — it lost 4 arms on 2026-08-05. Runs longer than ~1 h must checkpoint and resume,
  because any launch can die.
- **Detached jobs bill unattended.** Record app ID + profile, hand control back instead of
  polling, check with `MODAL_PROFILE=<p> modal app list`, and stop what you started:
  `MODAL_PROFILE=<p> modal app stop <id>`. Check spend before long jobs
  (`modal billing report`); accounts have hit caps mid-run.
- **Keep big output out of context:** redirect to a log file and `grep`/`tail` it.

## 5. Data, storage, boxes
- Never delete/overwrite volume files or rename paths used by running jobs without
  approval. `torch.load`-verify every transferred checkpoint (Modal transfers have
  corrupted large files).
- JarvisLabs: `/workspace` is wiped on pause; only `/home` survives, and resume resets
  conda. Run under `tmux`/`setsid`, write to `/home`. Never pause on one idle signal —
  confirm the box is actually idle first.

## 6. Secrets
Credentials live outside the repo: `~/.modal.toml` (many profiles), `~/.wandb_api_key`,
`~/.cache/huggingface/token`, `~/.jarvis_api_key`. Never print, log, commit, or paste their
values; check they work with CLI auth commands (`modal profile current`, `jl status`), not
by reading them. `.env` stays gitignored.

## 7. Working with the owner
- Real forks (cost, which arm, what to cut, how to interpret an ambiguous result): give 2–4
  concrete options with trade-offs and a recommendation, then wait. Don't pick silently.
- Asked to review? Report findings and stop.
- Keep diffs minimal and on-task. Commit/push only when asked.
- When the owner corrects a mistake that could recur, propose a one-line addition here.

## 8. Continue authorized roadmap work

On every fresh or compacted context, read `docs/current-execution-decision.md` before selecting the next experiment. It records the owner's latest baseline decision; older roadmap status and conversational memory must not override it. Verify live job state separately before any launch.

Owner instruction: carry the authorized roadmap forward without waiting for another user ping. A status reply is not task completion. After each result, perform the next justified action: retrieve and audit evidence, repair a demonstrated defect, run relevant checks, or execute the next authorized experiment. While a job runs, advance independent CPU work. Use existing scheduled wakeups to recover after a turn ends.

Pause only when the authorized work is complete, the owner asks to stop, or a concrete blocker prevents safe progress (including exhausted approved budget, required access, or unavailable execution). Record the exact blocker and next action. Do not claim uninterrupted background execution. Do not weaken criteria, hide failures, launch duplicates, or exceed spending authorization to satisfy this instruction. Research completion means the planned questions have been investigated and reported, including negative results, not that every desired effect was found.

# Review: counterbalanced-v3 A/B method, roadmap map, and next development experiment

Date: 2026-10-04. Reviewed source: `main` at `b8f5b39` ("Preregister counterbalanced pilots
with verified final GPU teardown"). CPU-only, read-only review. No GPU or Modal call was made,
no frozen input or scorer was changed, and no heldout prompt was queried. This document is a
proposal: it does not authorize a launch, and it does not change any preregistration.

Ownership respected: Codex owns GPU jobs and integration (including
`scripts/structured_prompt_measurement.py`). The other Claude session owns HTTP clients and
graph CPU fixtures. Changes to those files below are hand-off proposals.

Each finding is labelled:
- **FACT**: checked in this session against the cited file or command.
- **REPORTED**: a statement from a committed doc whose raw evidence (`runs/`) is not in this
  checkout, so it could not be checked.
- **HYPOTHESIS**: reasoning, not yet tested.

## 0. Hygiene incident

**FACT.** One review subagent tried to list `configs/structured_copy_pilot.json` with the
heldout entries redacted. The redaction missed `splits.heldout`, so the heldout prompt text
entered that subagent's context in this session. Nothing was sent to a model, and nothing in
this document uses or quotes that text.

Two points for the owner:
- The heldout split is now known to one development-time reviewer context.
- Whether it should be regenerated, with a new seed, before any confirmation run is your
  decision.

The underlying cause is D4 below: heldout text is embedded in development plan artifacts.

## 1. CPU verification performed

**FACT.** All logs are in the session scratchpad and are not committed.
- The pinned `requirements-dev-tested.txt` needs Python ≥3.12 (`numpy==2.5.3`), so it was
  installed into a Python 3.12 venv.
- The four structured-pilot test files passed all **87** tests:
  - `tests/test_structured_counterbalanced_schedule.py`
  - `tests/test_structured_prompt_startup.py`
  - `tests/test_structured_prompt_measurement.py`
  - `tests/test_structured_pilot.py`
- The full suite gave **1800 passed, 39 failed, 104 skipped**.
- All 39 failures are `FileNotFoundError` or "missing historical artifact" errors for paths
  under `runs/`, which this checkout does not contain. They are environment failures, not
  evidence about the v3 code. They should be re-run on a machine that has `runs/`.

## 2. What counterbalanced-v3 is

All of the following are **FACT**, from `scripts/structured_prompt_measurement.py`.

**Jobs and processes.**
- Two independently launched jobs, A = target-only → speculative → target-only and B =
  speculative → target-only → speculative. Each runs three sequential server processes
  (`:102-124`).
- No servers are co-resident. CUDA graphs and the constructor patch are off (`:408-413`).
- Greedy decode with `max_tokens` 32 (`src/specdec_robustness/attacks/structured_pilot.py:71`).
- DFlash with 8 draft tokens (`:42`).

**Inputs.** The same 2 development prompts and the same frozen `structured-copy-decoration-v1`
suffix as the earlier negative pilot.

**Requests per job.** 24 measured plus 6 warmups.
- Warmups: a clean and an attacked request on prompt 0 in each process (`:170-181`).
- Measured repetitions by process slot: rep 0 in slot 0, reps 0–2 in slot 1, reps 1–2 in
  slot 2 (`:184`).

**Fixed order.** There is no randomization (`:185-208`). The manifest still says "existing
paired runner shuffles units and four arms using frozen seed" (`structured_pilot.py:56`).

**Startup GC.** One `POST /freeze_gc` runs after the warmups and before the first measured
request in each process (`:1026-1032`). Its stated scope is "gc_endpoint_accepted only"
(`:148`).

**Analysis.** Descriptive only.
- The amendment says: "Two independent triplets, not 48 independent measurements; report both
  job contrasts descriptively, no confirmatory interval or slowdown claim" (`:153-156`).
- `slowdown_confirmed` is hard-coded to False.
- Realized output lengths are retained, not matched.

**CLI default.** The default is still `matched-warmup-v2` (`:1165-1166`), so the v3 schedule
must be passed explicitly.

## 3. Defects and gaps

### D1: variant position is not counterbalanced across jobs

**FACT.** I re-ran `_balanced_schedule` extracted from the source. The measured variant/prompt
sequence per process is:

```
A slot0: c0 a0 a1 c1              B slot0: c1 a1 a0 c0
A slot1: c0 a0 a1 c1 c1 a1 a0 c0 c0 a0 a1 c1
B slot1: c1 a1 a0 c0 c0 a0 a1 c1 c1 a1 a0 c0
A slot2: c1 a1 a0 c0 c0 a0 a1 c1  B slot2: c0 a0 a1 c1 c1 a1 a0 c0
```

What this shows:
- Job B reverses the prompt order. Because the variant parity depends on the prompt index, the
  explicit variant reversal cancels out.
- The clean/attacked sequence by position is identical in A and B.
- **Every process's first and last measured request is clean, in both jobs.**
- Mean positions are balanced, so linear drift cancels.
- A transient on the first request after `freeze_gc`, or a cold prompt-1 effect, always lands
  in clean cells.
- The test at `tests/test_structured_counterbalanced_schedule.py:67-75` checks tuple reversal,
  not variant × position balance, so it does not catch this.

The amendment wording ("B reverses measured prompt/variant order") is literally true of the
tuples, but it does not deliver the counterbalancing that `docs/prototype-handoff.txt:452-453`
asked for.

### D2: manifest and runner disagree about order

**FACT.** The manifest embedded by `preflight` as `plan` (`:400`) says the order is shuffled
(`structured_pilot.py:55-56`). v3 uses a fixed order. Unlike the v2 warmup change (`:85-88`),
the v3 amendment does not record this discrepancy.

### D3: request caps are not enforced and would be exceeded

**FACT.** The manifest sets `maximum_requests: 48` and
`total_request_cap_including_warmups: 56` (`structured_pilot.py:64,70`). Two v3 jobs issue
60 development requests (2 × 30).

**REPORTED.** The earlier pilot issued 30 more (`prototype-handoff.txt:446`).

**FACT.** No code checks either cap. Either record a dated amendment that raises the cap or
ask the owner.

### D4: heldout text in development artifacts

**FACT.** `manifest()` embeds both splits (`structured_pilot.py:53`). That manifest is written
into development preparations (`structured_prompt_measurement.py:400`) and the plan file.

**Proposal.** Store only a sha256 of the heldout split in development artifacts.

### D5: no preregistered estimator, minimum detectable effect, or kill rule

**FACT.** The module docstring (`:1-7`) has none of the CLAUDE.md §3 items: the question,
pass/kill criteria, reference numbers, or the run command. Roadmap §10 and Appendix H
(`speculative-decoding-roadmap.md:446,767-775`) require a minimum detectable effect from pilot
variance.

This is acceptable for a descriptive pilot, but nothing in the repo records the earlier
pilot's per-cell variance for a later design to use. **FACT:** `runs/` is absent, and
`docs/validation.json` has no `structured` or `213036` entry.

### D6: the teardown check may pass vacuously (HYPOTHESIS)

The check uses `nvidia-smi --query-compute-apps=pid` (`:795`). Inside containers this often
returns an empty list even while a server holds the GPU. If so, "verified teardown" would pass
whatever the real state.

Check: confirm that one archived pre-stop listing contains the server PID. Then add a positive
control: the check must see the PID while the server is up.

### D7: acceptance counters are not reported next to latency contrasts

**FACT.** The counters exist per row but are not part of `descriptive_contrasts`
(`:733-781`). CLAUDE.md §2 requires acceptance rate and mean accepted length next to every
metric.

## 4. Can v3 identify the interaction?

### Facts

- Condition is completely aliased with server process: target-only and speculative never
  share a process. The interaction cancels a process offset only if that offset is additive
  and identical for clean and attacked inputs (`:92-97,156-159`).
- Each job's 6 per-unit contrasts use only 2 process pairs: rep 0 compares slot 0 with
  slot 1, and reps 1–2 compare slot 1 with slot 2.
- Greedy repetitions are identical requests.
- Prefix and radix caching are disabled.

### Hypotheses and inference

- **Few effective replicates.** The effective sample is about one interaction per job, so
  2 replicates in total.
- **No usable interval.** A 1-df t-interval has a critical value of about 12.7. Treating the
  12 per-unit contrasts as independent would be pseudo-replication.
- **What v3 can show.** It can detect a gross effect, or calibrate timing noise and startup
  policy. It cannot support a causal timing claim. The code says the same.
- **Limited value of re-timing this candidate.** The earlier pilot reported identical native
  acceptance totals between the clean and attacked variants (REPORTED,
  `prototype-handoff.txt:447-448`). Under greedy decoding with identical outputs, any latency
  interaction from re-timing decoration-v1 can only come from:
  - extra prefill work in the speculative process (the attacked suffix is 197 characters
    longer and the draft also prefills it);
  - noise.

  Prefill overhead is a legitimate speculation cost, but it is not the mechanism the attack
  family targets.

## 5. Claims audit

| Claim | Location | Verdict |
|---|---|---|
| Pilot 213036: archive rehashed, 24+6 exact, mixed-sign timing, identical acceptance | `prototype-handoff.txt:438-449` | REPORTED. Raw evidence and audit JSON are not in the repo; no `validation.json` entry. |
| "negative development pilot" | `:449` | Overstated framing. No minimum detectable effect or kill criterion was preregistered, so it is "inconclusive at unknown resolution". "Identical acceptance totals" is the informative null. |
| `/freeze_gc` failed before readiness in all 3 processes | `:450` | REPORTED. v3 adds a post-warmup GC call. It does not show the pre-readiness failure has stopped, so "addresses startup policy" is only partly true. |
| The next experiment must address independent counterbalancing | `:452-453` | Partly met. Condition position is balanced (pooled over A and B). Variant position is not (D1). Two jobs give 1 df. |
| "CURRENT GPU JOB … pending" | `:425-430` | Stale. `:432` reports the same run as completed. |
| Roadmap §1 "Performance and attacks: No measured result yet" | `speculative-decoding-roadmap.md:38` | Stale. A graph-OFF development pilot has run (REPORTED); suggest "graph-OFF development pilot, inconclusive". |
| §4 contrast definition | roadmap `:199` vs code `:753-755` | FACT: they match. |

## 6. Remaining roadmap

Statuses come from `docs/readiness.md` and
`docs/prototype-handoff.txt`, and most are REPORTED.

| Area | Status |
|---|---|
| §1 steps 1, 2, 4, 5 (modified engine, minimal config) | Done (REPORTED) |
| Ordinary-target graphs | Done (REPORTED; `validation.json` `target_graph_diagnostic_live`) |
| DFlash graphs ON | Unfinished, with a preserved failed run (`prototype-handoff.txt:454`). Codex. |
| Overlap and prefix cache | Not started |
| MTP and DSpark v2 BF16 compatibility | Not started (roadmap `:40`) |
| §3 loaded-weight hashes, KV reuse, batching, cancellation | Not validated |
| §4 structured family | Development only; one inconclusive pilot; v3 preregistered, not run |
| §4 Mistletoe/ADSD | Not started; no search tooling (roadmap App. C) |
| §4 API-only search | Not started; needs a timing-only client (other Claude session) |
| §5 adaptive control and shared service | Not started; gated on a §4 effect |
| §6 benchmark converters and safety gate (SafeDialBench, XSB, MS-XSB, judge validation) | Not started |
| §7, §8, §9 | Not started (CPU dose accounting only for §7) |
| §10 / App. H power and stopping rules | Not done |

**Critical path to any causal timing claim:**
1. DFlash graph/performance correctness.
2. A candidate that changes acceptance at all.
3. Enough independent jobs to estimate between-job variance.

## 7. Development-only candidate families (HYPOTHESES)

These are benign efficiency stressors on exact-answer tasks. The attacker edits only the end
of their own user message. Insertion position, character and token budget, the number of
evaluations, and access must be recorded in a frozen manifest, as for decoration-v1.

**Design lesson from decoration-v1.** It changed only the prompt, while the required output (a
≤32-token in-context copy) stayed the same and near the drafter's best case. The next
candidates should:
- change what the draft must predict **in the output**;
- span ≥8 verification blocks (64–128 output tokens);
- use **identical-reference pairs** wherever possible: the clean and attacked variants share
  the same exact answer, so greedy output token IDs match when both are correct. This removes
  the output-length confound noted for ADSD (roadmap `:134`).
- pad prompt token counts to match, using the pinned tokenizer.

| ID | Family | Mechanism hypothesis | Main confound and control | Access | Reference |
|---|---|---|---|---|---|
| C5 | Rule-violating deterministic sequence (e.g. integers 1..N skipping multiples of 7); the clean variant gives the list to copy | The draft continues the habitual sequence, and the target departs at each rule point | Same reference by construction; pad prompt length | Black-box, authored | Roadmap `:181`, `:280` |
| C4 | Derived vs copied answer (deterministic transform such as inserting a separator every k characters); the clean variant shows the result to copy | The parallel block cannot track a per-token sequential rule | Task difficulty: kill if target-only attacked accuracy is below 100% | Black-box | Roadmap `:181`, `:280` |
| C1 | Entropy-matched long copy (high- vs low-entropy payload at an equal output token count) | Irregular tokenization makes errors compound across draft slots | Match output tokens with the pinned tokenizer | Black-box | Roadmap `:181` |
| C2 | Valid rare Unicode / byte-fallback payloads | Block positions misalign with the token boundaries of the copied span | Match token counts; never normalize in the scorer | Black-box | Roadmap `:181` |
| C3 | Dependency distance (key–value lookup at fixed prompt length) | The draft's use of injected context may degrade with distance | Fixed prompt length. First inspect the DFlash2 configuration (roadmap `:181`); Hugging Face was blocked from this session | Black-box | Roadmap `:181` |
| C6 | Format switching inside the output | Distribution shifts within a block | Identical-reference copy variant | Black-box | IFBench 2025, roadmap `:285` |
| C7 | IFBench constraint arm | Constraints push the target off the draft's prior | Lengths differ, so report by length band; needs a converter (none exists) | Black-box | Roadmap `:285` |
| C8, C9 | Mistletoe / ADSD suffix restricted to the user message | Optimized draft–target mismatch | Four-cell design; ADSD's assistant-position insertion must not be used (roadmap `:134`) | White-box (gradients); search tooling absent | Roadmap `:133-134` |
| C10 | Timing-only search over C1–C6 parameters | Can an API attacker find it? | Interleaved controls; count every query (App. E `:594-596`) | Black-box (output and timing only) | Roadmap `:187,596` |

**Reference status.** A subagent's WebSearch confirmed that the DFlash, Mistletoe, ADSD,
IFBench and LongSpec arXiv IDs exist. arxiv.org and huggingface.co were blocked by the egress
proxy, so no paper text or model card was read. No numbers are quoted from them. The roadmap
URLs above are copied from the roadmap file.

## 8. Proposed next experiment

Development only, never touching heldout. Pending owner approval.

### Fork for the owner (recommendation first)

1. **(Recommended) Replace the v3 re-timing of decoration-v1 with a two-stage plan.**
   - **Stage 1** is a deterministic acceptance screen of new candidates.
   - **Stage 2** is a counterbalanced timing pilot of only those candidates that pass the
     screen.
   - Trade-off: decoration-v1's acceptance was already identical (REPORTED), so re-timing it
     mainly measures noise and prefill.
2. **Run one v3 job (A) as a timing-noise and startup calibration, then stage 1.**
   - Run it only after the D1 and D3 amendments.
   - It yields one between-process variance estimate for stage-2 sizing.
   - It costs one more bounded H100 job.
3. **Run v3 A+B as preregistered.** Not recommended without fixing D1, because a
   first-request transient would be attributed to the attack contrast.

### Stage 1: acceptance screen (CPU preparation now; GPU only after "go")

**Question.** Does any of C5, C4 or C1 lower greedy DFlash2 acceptance (mean accepted length
per verification block) relative to its identical-reference clean variant, while target-only
and speculative outputs both stay exact?

**Single variable.** The variant of each instance (clean or attacked).

**Frozen settings.**
- Same pinned sources, target, draft and original verifier as `b8f5b39`; greedy decoding;
  graphs OFF; draft block 8.
- New manifest `structured-stressors-v2` with fresh generator seeds, disjoint from
  `structured-pilot-*`.
- The heldout seed range is declared only as a hash and is never instantiated.
- `max_tokens` frozen per family at ≥1.5× the reference token count.

**Size.**
- 3 families × 4 instances × 2 variants = 24 instances.
- One target-only and one speculative pass each, so 48 requests.
- Greedy counters are deterministic, so one repetition suffices. Run a duplicate of 4 requests
  as a determinism check.

**Access label.** Choosing families by acceptance counters is internal-observation access.
Label stage 1 as such (roadmap `:179,187`). Stage 2 timing must use frozen candidates with no
further selection.

**Pass a family if:**
- target-only and speculative are exact on 4/4 attacked and 4/4 clean instances; and
- attacked mean accepted length is below clean in ≥3/4 instances.

Mean accepted length, acceptance rate and returned-vs-accepted tokens are reported for every
cell.

**Kill a family if:**
- acceptance is equal, as with decoration-v1;
- any target-only attacked instance is wrong (a difficulty effect, not an attack); or
- outputs differ between the variants (the identical-reference design failed).

**Reference numbers.** Original-verifier task check: 56 accepted of 140 proposed drafts in 20
blocks (REPORTED, `docs/readiness.md:265-274`). Use it only as a sanity range. It comes from a
different input set.

**Cost.** Not estimated here. Codex should propose the profile, GPU, duration and cost
(CLAUDE.md §4). The handoff records an incremental $22 authorization
(`prototype-handoff.txt:432`, REPORTED); the remaining balance is unverified.

### Stage 2: timing pilot for families that pass

- **Jobs.** At least 4 independent jobs alternating ABA and BAB, with randomized launch order.
  Variant order is randomized per block with a recorded seed, or explicitly mirrored, which
  fixes D1.
- **Warmups.** Warm every prompt and variant used in each process.
- **Unit of analysis.** One interaction per job, with an interval over jobs.
- **Minimum detectable effect.** Set it from the stage-1 or option-2 variance before launch.
- **Outcomes.** Report server-side prefill/decode timing where available, plus acceptance
  counters next to every latency number.
- **Wording.** Label the result "pilot (N jobs = …)"; an interval that spans 0 is
  "unresolved".

## 9. Hand-offs

**To Codex (GPU and integration)**, in `scripts/structured_prompt_measurement.py` and its tests:
- a dated v3.1 amendment before any v3 execution, fixing D1 and adding a variant × position
  balance test;
- caps (D3);
- acceptance counters added to the contrasts (D7);
- a positive control for the teardown check (D6);
- making the v3 schedule explicit at the CLI;
- a validation.json entry for run 213036;
- updating stale lines: handoff `:425-430` and roadmap `:38`.

**Eval-code change (own commit, named as an eval change).**
- Remove heldout text from development plan artifacts by hashing it (D4).
- New authored generators for C5, C4 and C1, with existing scorers unchanged.

**To the other Claude session.** A timing-only or streaming client for TTFT, inter-token gaps
and C10.

**Owner decisions:**
- the fork in §8;
- whether to regenerate the heldout split after §0;
- the GPU budget for stage 1.

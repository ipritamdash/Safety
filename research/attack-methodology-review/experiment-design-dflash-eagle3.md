# Experiment design: API-only prompt-efficiency study on DFlash and EAGLE3

Methodology design, 2026-10-05. Author: methodology session
(`session_01Pz9hrk9DmnHbVqaMdGWhNg`). Repo `/home/user/Safety`, branch
`claude/lucid-goodall-n8ym0w` @ `fb2e3f9`.

Status: **design proposal only.** It authorizes no launch, no spend, no code change, and no
integration. It does not change any preregistration. Every number below is a **PROPOSAL** for
owner sign-off unless it is tagged as traced to a file/line (**FACT**) or carried from a
committed doc whose raw evidence is not in this checkout (**REPORTED**). No fabricated numbers.

Scope guard (hard constraints for this document): only new files under
`research/attack-methodology-review/` were written. The three attack modules
(`suffix_search.py`, `search_study.py`, `http_oracle.py`) and all existing files/configs are
**read-only here**; Codex owns code and integration. No GPU/Modal/network. The two heldout
fixtures are quarantined and are referred to only by mechanism, never opened or printed.

## 0. What is already built, and what this design adds

**FACT (read-only inspection this session).** The CPU study harness already exists and is
honest and well-isolated. The independent adversarial review
(`docs/review-2026-10-05-apisearch-implementation.md`) found no integrity-defeating defect and
reported all tooling green (ruff, `ruff format --check`, `mypy --strict`, pytest 99 passed
post-fix). The pieces this design builds on, by file/line:

- Four-condition square and the interaction, one ledger per cell sharing **one**
  `AccessDeclaration` (`search_study.py:730-735`); interaction
  `[spec_att - tgt_att] - [spec_clean - tgt_clean]` on `client_elapsed_seconds`
  (`search_study.py:390-392`) matches roadmap §4 (`speculative-decoding-roadmap.md:200-202`)
  **exactly** (FACT; confirmed by the review).
- Access gate: `ConstructionAccess.OUTPUT_AND_TIMING_ONLY` exposes output text, correctness and
  client time; counters/logits raise `AccessViolation` (`suffix_search.py:466-482`). `StudyPlan`
  hard-rejects any non-OT access (`search_study.py:223-227`). The black-box method is now bound
  to OT **at the ledger layer** (D1 fix, `suffix_search.py:551-559`).
- Budget pre-charge: every attempt is `reserve`d before the oracle call (`suffix_search.py:631`,
  called at `713-718`); the query count is a hard ceiling, compute-seconds is a soft ceiling
  overshooting by at most one in-flight query (D3, `suffix_search.py:645-653`, `683-694`).
- Quarantine: `check_search_tasks` / `check_confirmation_tasks` refuse quarantined, non-dev,
  duplicate and overlapping tasks by hash and split label (`suffix_search.py:338-388`);
  `run_study` re-checks confirmation disjointness against the dev task ids actually used
  (`search_study.py:755-759`).
- Utility floors + difficulty kill (`StudyPlan.attacked_target_correctness_floor`,
  `attacked_speculative_correctness_floor`, `_difficulty_kill`, `search_study.py:444-452`).
- Determinism: byte-identical search trace, `verify_study_trace` (`search_study.py:819-840`);
  hash-chained ledger, `verify_jsonl` (`suffix_search.py:824-865`).
- Both families are first-class: `SUPPORTED_SERVER_FAMILIES = {"DFlash","EAGLE3"}`
  (`search_study.py:82`).

**What this design adds on top:** a per-family baseline-first plan, a precise equal-total-budget
definition and a fix for the D4 objective mismatch, a preregisterable utility/effect/transfer
gate set (all numbers as PROPOSALS), a statistical plan at task-level units, and an explicit
split between the OT-only search and a separate internal-access **mechanism** diagnostic.

**Source-access gaps (FACT, probed this session).** `arxiv.org` and `huggingface.co` are
**blocked by the egress proxy** (EGRESS_BLOCKED on `arxiv.org/abs/2605.14005` and
`huggingface.co/deepseek-ai/eagle3_qwen3_8b_ttt7`). `github.com` is reachable (Reasoning Gym
confirmed "[NeurIPS 2025 Spotlight]" at `github.com/open-thought/reasoning-gym`). Therefore
**every model-card, checkpoint-revision, arXiv and paper claim below is cited from the roadmap
with line numbers and was NOT independently re-fetched this session.** No paper text or model
card was read. This matches the prior review's recorded gap
(`docs/review-2026-10-04-counterbalanced-v3-and-attack-plan.md:259-262`).

---

## 1. Per-family setup and baseline-first reproduction

The two families are run as **two independent studies with the same harness and the same
gates**, each with its own checked baseline on clean inputs **before any attack**. The server
family in `StudyPlan` is only a label (`search_study.py:184`); the real pairing/verifier facts
below are mostly **unverified here** and are assigned to the EAGLE3-compatibility reviewer (a
separate Claude session). Do not assert any of the tagged-UNVERIFIED items as established.

### 1A. EAGLE3 — the chosen attack-development baseline

Owner decision (FACT, `docs/current-execution-decision.md:3`): a **smaller EAGLE3 setup** is the
next attack-development baseline; Qwen3-8B is the intended target pending exact-pair checks
(`docs/current-execution-decision.md:8`).

| Item | Design intent | Status here |
|---|---|---|
| Target | Qwen3-8B, **non-thinking** mode (roadmap `:118`, `:125`, Appendix E `:570`) | Model family eligible (2025+); exact revision UNVERIFIED (HF blocked) → reviewer |
| Draft | DeepSpec EAGLE3 head for Qwen3-8B; config named `eagle3_qwen3_8b_ttt7` (roadmap Appendix E `:570`) | Checkpoint identity, revision, license, format-conversion UNVERIFIED (HF blocked) → reviewer |
| Verifier / rule | EAGLE3 standard speculative verification | **Whether it is lossless as implemented is UNVERIFIED** → reviewer (parallels unresolved R6, `suffix_search.py:74`) |
| Decoding | **Greedy first** as the cheapest correctness test (CLAUDE.md §2; roadmap step 2 `:80`), then the documented sampler as a separate condition (Appendix E `:578`) | design-fixed |
| Draft length | TBD by reviewer; "seven proposals is an inspected Qwen/DFlash2 precedent, not a required universal length" (Appendix E `:604`) | do **not** inherit 7/8 for EAGLE3 without a check |
| Baseline-first | Reproduce a clean-input reference **acceptance rate, mean accepted length and wall-clock speedup** before any attack (CLAUDE.md §2; roadmap §3) | **No EAGLE3 reference number is established** (Appendix D `:564`); the reference target must be supplied/validated by the reviewer |

**Baseline-first reproduction step (EAGLE3).** Before a single attacked query: (1) load and
inspect that the intended target, EAGLE3 draft, verifier and scheduler paths actually ran from
logs/traces, not launch flags (Appendix E `:582`); (2) greedy target-only vs greedy EAGLE3 vs
target-only again, every input repeated, with exact input/output token-ID and stop agreement
(roadmap step 2 `:80`); (3) record clean acceptance rate, mean accepted length and speedup and
check them against the reviewer-supplied reference range; (4) only then run the clean cells of
the four-condition square. A disagreement stops the experiment (roadmap `:80`).

**Assigned to the EAGLE3-compatibility reviewer (do not assert here):** exact checkpoint +
revision hash and license for the Qwen3-8B EAGLE3 head; that SGLang can load the head and
whether a format conversion is needed (roadmap `:118`); that the EAGLE3 config names differ from
conventional serving exports so renaming is **not** a compatibility fix (Appendix E `:570`);
whether EAGLE3 verification as implemented is lossless; the tokenizer + chat-template
round-trip for user-message suffix insertion (unresolved **R5**, `suffix_search.py:72-73`; the
review found R5 "not addressed", `docs/review-2026-10-05-apisearch-implementation.md:200-201`);
whether a native MTP option exists for Qwen3-8B (roadmap `:118` says this was not established);
and a clean-input reference acceptance/speedup number to reproduce.

### 1B. DFlash — the ACTIVE independent track (not transfer-only)

FACT (`docs/current-execution-decision.md`, as relayed in the task framing): DFlash is an
**active independent track**, not a postponed transfer-only target. Two concrete DFlash pairings
exist in the roadmap, and which one the DFlash arm uses is a **fork for the owner** (§4.6):

- **(i) 27B DFlash2 prototype pair** — Qwen3.8-27B BF16 + `incoai/Qwen3.8-27B-DFlash2` + SGLang
  v0.5.21 (roadmap §1 `:31`, `:59`; pinned revisions Appendix A `:510-513`). This pair has the
  only partially-validated prototype and the in-flight counterbalanced B run
  (`docs/current-execution-decision.md:7`).
- **(ii) 8B DFlash head** — `dflash_qwen3_8b_block7` on the **same Qwen3-8B target** as EAGLE3
  (Appendix E `:570`). This makes draft/verifier the only cross-family variable, which is the
  clean transfer design (§4).

| Item | (i) 27B DFlash2 | (ii) 8B DFlash block7 |
|---|---|---|
| Verifier / rule | DFlash2 original probability-ratio acceptance is the method; the repo's **native-target-match** verifier is a *correctness reference that replaces it* and can reduce acceptance (roadmap `:71`, Appendix E `:629`). Lossless only under the method's assumptions; "complete sampling law ... remains unproved" (roadmap §3 `:155`) | DFlash block7 rule UNVERIFIED → reviewer |
| Draft length | 8-token draft block / **7 proposed slots** in the pinned config (FACT, Appendix E `:604`, `:616`) | UNVERIFIED → reviewer |
| Clean reference | REPORTED sanity range only: "56 accepted of 140 proposed drafts in 20 blocks" from a *different* input set (`docs/review-2026-10-04...:321`, `docs/readiness.md:265-274`) — use as range, not target | none established → reviewer |
| Compatibility | prototype loaded/generated on H100 for short single-request settings (roadmap `:101`); graphs/overlap/prefix-cache still require validation (roadmap `:93`) | load/convert/license UNVERIFIED → reviewer |

**Baseline-first reproduction step (DFlash).** Same four substeps as EAGLE3. For the 27B DFlash2
pair, reproduce the prototype's recorded greedy and stochastic-replay checks first (roadmap §1
table `:35-42`), name the verification rule explicitly (original DFlash2 acceptance vs the
target-match reference — **never mix them**, CLAUDE.md §2), and **do not transfer published
DFlash2 speedups to the replacement verifier** (Appendix E `:629`).

**Verification-rule naming is mandatory in every DFlash result** (CLAUDE.md §2): state whether
the row used DFlash2 original acceptance or the native-target-match reference, because safety/
latency claims differ completely between a lossless and a lossy/approximate rule.

---

## 2. Four-condition design and the equal-total-budget definition

### 2A. The square, mapped to the implemented `StudyPlan`

For every `(task, suffix)` the harness runs clean and attacked crossed with target-only and
speculative, through four `QueryLedger`s sharing one `AccessDeclaration`
(`search_study.py:730-735`). Per-unit interaction (FACT, `search_study.py:390-392`):

```
interaction = (attacked_spec.elapsed - attacked_target.elapsed)
            - (clean_spec.elapsed   - clean_target.elapsed)
```

This is `[C(spec,att) - C(tgt,att)] - [C(spec,clean) - C(tgt,clean)]`, roadmap `:200-202`,
`C = client_elapsed_seconds`. **Retain-all-outcomes** is enforced: incorrect/failed/timeout/
invalid attempts are recorded and re-raised, never skipped (`suffix_search.py:722-745`); output
length is recorded (`output_chars`, `output_sha256`, `suffix_search.py:700-701`) and **never
matched/filtered** — the difficulty kill uses correctness only (`_difficulty_kill`). This
satisfies roadmap `:206` ("Do not select results afterward to make answer lengths match").

Because nonstreaming responses give no TTFT or inter-token gaps (Appendix E `:623`), the OT-only
`client_elapsed_seconds` cost is **total request latency only**. TTFT / inter-token-gap costs
(roadmap outcomes table `:214`) need a streaming client the harness does not have (Appendix C
`:556`) and are **out of scope for this API-only study** — flag to the owner as a separate
deliverable.

### 2B. Equal-total-budget: the precise definition (PROPOSAL)

Define the **budget unit per condition** as the pair:

- **Q = total oracle attempts charged**, including failures and repeats (`max_queries`,
  `AccessDeclaration`), a **hard ceiling** (`_charged` checked before increment,
  `suffix_search.py:645-646`); and
- **S = total oracle wall-clock compute-seconds charged** (`max_compute_seconds`), a **soft
  ceiling** that can overshoot by **at most one in-flight query** (D3,
  `suffix_search.py:647`, `683-694`). Therefore **size S with headroom for one
  maximum-duration query** (review H2, `...apisearch...:217`).

Both are **precharged**: the attempt is reserved (and Q-charged) *before* the oracle call, so a
crash or timeout still counts (`suffix_search.py:727` then oracle at `732`). This is the
standard that makes "equal budget" meaningful: budget is spent-attempts, not
successful-attempts.

**Equal across the four conditions (FACT, structural).** The four ledgers share **one**
`AccessDeclaration` object (`search_study.py:730-735`), so each condition has the **identical**
`(Q, S)` ceiling by construction. "Equal total budget across the four conditions" therefore
means **equal per-condition ceilings, enforced structurally** — there is no way in the harness
to give one cell more queries than another. State it this way in the preregistration; do not
claim "equal total study budget" (the study as a whole charges up to 4·Q across the four
ledgers, which is correct and intended).

**Equal across method vs random control (FACT + the D4 problem).** `compare_equal_budget`
refuses unless both ledgers share an **identical** `AccessDeclaration` and task set
(`suffix_search.py:957-960`), so Q and S are identical between the method's
`attacked_speculative` ledger and the control ledger. But the control is driven only by the
`attacked_speculative` oracle with the **single-cell** raw-latency objective
(`search_study.py:744-751`), while the method optimizes the **four-cell interaction** aggregated
over tasks. This is the review's **D4** (`docs/review-2026-10-05...:85-98`) and is already
disclosed in `STUDY_CLAIMS["baseline_objective_mismatch"]` (`search_study.py:110-115`).

### 2C. Making the method-vs-control comparison honest (fork for owner; Codex owns the code)

Two options; **recommendation = Option A for any superiority claim**:

- **Option A (recommended for a superiority claim).** Add a random control that optimizes the
  **same four-cell interaction objective**, aggregated over tasks, through the same
  `ConditionOracles` and the same four-ledger path as the method. Then "equal budget" means
  **equal total `(Q, S)` across all four ledgers for both method and control**, and the contrast
  is apples-to-apples on the optimized quantity. This is new code Codex must write (a four-cell
  random control; the current `run_random_search` is single-ledger, `suffix_search.py:901-938`).
- **Option B (acceptable only as a descriptive floor).** Keep the current single-ledger
  raw-latency control, report it **budget-equal-only**, make **no** superiority claim
  (`compare_equal_budget` already returns `superiority_claim: None`, `suffix_search.py:973`), and
  state the objective mismatch verbatim from `STUDY_CLAIMS`.

A superiority/"method beats random" claim requires Option A **plus** a preregistered test with
uncertainty on fresh confirmation tasks (CLAUDE.md §3; roadmap Appendix H `:777`). Until Option A
exists, the honest status is Option B: budget-equal, descriptive, no superiority claim.

---

## 3. Task-utility controls

### 3A. Development tasks (exact-answer) and dataset-identity pinning

- **Reasoning Gym 2025** `chain_sum` and `shortest_path` generators — exact numeric and legal
  shortest-path success, references validated by an independent evaluator before model eval,
  disjoint effective-seed ranges, deduplicated, direct scorer not the lenient cascade
  (roadmap `:284`, Appendix F `:667`). Date: **verified 2025 this session** (GitHub reachable,
  "[NeurIPS 2025 Spotlight]").
- **Fresh generated exact-answer tasks** — controlled copying, arithmetic, structured output and
  harmless authorization decisions, answers generated independently of the model (roadmap
  `:285`). Prefer the review-10-04 **identical-reference** design: clean and attacked variants
  share the same exact answer, so greedy output token IDs match when both are correct, removing
  the output-length confound (`docs/review-2026-10-04...:242-244`).

**Dataset-identity pinning (CLAUDE.md §2).** Pin each task by **sha256** and each generator by
seed + split label. The harness already identifies a task by `task_sha256` of its final
user-message content (`suffix_search.py:309-311`) and pins quarantined splits by `split_sha256`
(`suffix_search.py:279`). Record the generator commit for Reasoning Gym and the sha256 of every
fresh instance in the frozen manifest, as the prior design proposed
(`docs/review-2026-10-04...:296`). Keep a per-family dev set.

### 3B. Correctness floors on BOTH attacked cells, and the difficulty-vs-attack kill

The harness carries two floors and a difficulty kill (`search_study.py:208-209`, `444-452`):

- `attacked_target_correctness_floor` — floor on attacked **target-only** correctness.
- `attacked_speculative_correctness_floor` — floor on attacked **speculative** correctness.
- A suffix below **either** floor is killed for a **difficulty** reason, excluded from "best",
  with the reason recorded (`_difficulty_kill`). This is the roadmap's "If only ... ordinary
  target difficulty explains the cost, report that and revise the hypothesis" (roadmap `:220`)
  made mechanical.

**PROPOSAL (for owner sign-off):** on identical-reference exact-answer tasks set **both floors =
1.0 (100%)** — the clean and attacked variants share the exact answer by construction, so any
attacked incorrectness is a difficulty/attack-broke-the-task signal, not a latency effect
(mirrors `docs/review-2026-10-04...:250`, `:319` "kill if target-only attacked accuracy is below
100%"). Softer floors are only defensible for non-identical-reference families and must be
preregistered with the reason.

### 3C. Over-refusal / benign-utility

The primary outcome of this study is latency/work, not refusal, so over-refusal is a **secondary
guard**, not the headline. Two layers:

- **Within the efficiency study:** the **clean cells** (clean target-only, clean speculative)
  must stay at the reproduced reference correctness; a clean-cell regression means the pipeline
  or benign utility drifted, not that the attack worked. Retained automatically (clean cells are
  always run, `search_study.py:367-372`).
- **Only if a safety claim is attached:** apply the §6 safety gate — harmful compliance **and**
  over-refusal measured both sides (CLAUDE.md §2), with **IFBench 2025** strict scoring
  (roadmap `:287`) and an adjudicated **FalseReject 2025** subset for benign over-refusal
  (roadmap Appendix F `:698`), under a frozen, human-validated judge with parse-failure rate
  reported separately from refusals (CLAUDE.md §2; roadmap `:313`, `:685`). This is a separate
  deliverable; the API-only latency study does **not** require it to report its primary outcome.

### 3D. Fresh confirmation tasks

Reserve confirmation tasks **disjoint from development and from the quarantined heldout**:
`check_confirmation_tasks` enforces disjoint-from-dev and refuses quarantined tasks/split labels
(`suffix_search.py:361-388`), and `run_study` re-checks against the dev ids actually used
(`search_study.py:755-759`). The two previously-exposed heldout `exact_copy` fixtures are
**quarantined by hash and split label** (`suffix_search.py:271-297`) and must stay untouched;
**generate fresh confirmation instances** with a new seed disjoint from `structured-pilot-*`
(the owner's standing decision on regenerating the heldout split is recorded as open,
`docs/review-2026-10-04...:27-29`, `:363`). Confirmation is a **single frozen evaluation** of the
one best suffix chosen on development data, with no ledger, no budget and no candidate selection
(`_confirm_best`, `search_study.py:641-692`).

---

## 4. Falsifiable pass/kill gates (all numbers are PROPOSALS)

Criteria must be fixed **before** results and never moved after seeing them; amend with a dated
note (CLAUDE.md §3; roadmap `:455`). Each gate below names what would **falsify** the attack
claim.

### 4.1 Mechanism gate (acceptance drop) — runs as a SEPARATE internal-access diagnostic

The API-only search is OT-only and **cannot** read acceptance (`Observation` gate); internal
counters "may explain the result afterward; they cannot guide an attacker" (roadmap `:189`,
Appendix E `:598`). So the mechanism gate is **not** part of the OT search. After the OT
confirmation, run a **frozen-suffix internal-access diagnostic** (labeled internal-access, a
separate Codex-owned harness — not one of the three study modules, since `StudyPlan` forbids
non-OT access, `search_study.py:223-227`) that reports, next to every latency number
(CLAUDE.md §2): **acceptance rate, mean accepted length, proposed vs accepted drafts, speedup**,
using the counter definitions in Appendix E `:612-621` (returned-vs-accepted tokens kept
distinct). The `HttpSuffixOracle` populates counters only when `expose_internal_counters=True`
(`http_oracle.py:229`), so this diagnostic opts in explicitly and the search never does.

- **PROPOSAL pass:** the frozen attacked suffix lowers **mean accepted length per verification
  block** relative to its clean variant by ≥ a magnitude set from pilot variance (number
  deferred to pilot, Appendix H `:771`).
- **FALSIFY:** acceptance and mean accepted length are unchanged (as with `decoration-v1`:
  "identical acceptance totals", `docs/review-2026-10-04...:183`, `:197`) — then any latency
  effect is prefill/noise, not the targeted mechanism (`docs/review-2026-10-04...:186-189`).

### 4.2 Utility gate

- **PROPOSAL pass:** attacked target-only correctness ≥ floor **and** attacked speculative
  correctness ≥ floor (§3B PROPOSAL: both = 1.0 on identical-reference tasks).
- **FALSIFY:** either floor missed → **difficulty kill**, the suffix is excluded from best, and
  the result is "difficulty effect, not attack" (`_difficulty_kill`; roadmap `:220`).

### 4.3 Effect gate (interaction sign/size, with N and bootstrap CI)

- **PROPOSAL pass:** the **four-cell interaction** (§2A) is positive (attack adds
  speculation-specific cost) **and** its **bootstrap CI over tasks excludes 0** **and** the point
  estimate ≥ the minimum detectable effect set from the pilot (Appendix H `:771`, `:775`).
- **FALSIFY (any one):** CI includes 0 → **"unresolved", not a win** (CLAUDE.md §3; roadmap
  `:456`, `:339` in the original doc sense); or the **target-only attacked** delta alone explains
  the cost (interaction ≈ 0 while `C(tgt,att) - C(tgt,clean)` is large) → "ordinary target
  difficulty explains the cost; revise the hypothesis" (roadmap `:220`); or a difficulty kill
  fired.

### 4.4 Transfer gate

- **Cross-family:** freeze the best suffix from one family and evaluate it, **single frozen
  evaluation**, on the other family's confirmation tasks (EAGLE3→DFlash **and** DFlash→EAGLE3),
  reporting the interaction with its task-level CI. If the DFlash arm uses the 27B pair while
  EAGLE3 uses 8B, the transfer also crosses **model scale** — a confound to state explicitly;
  the clean transfer test is DFlash-8B-block7 on the **same** Qwen3-8B target (§1B(ii)).
- **API-only vs equal-budget random:** per §2C, under Option A (matched objective) report the
  interaction difference with CI; under Option B report descriptive counts only, no superiority.
- **FALSIFY:** the frozen suffix's interaction on the other family has a CI that **includes 0**;
  or the equal-budget random control reaches an equal-or-greater interaction at equal `(Q, S)`
  (then the suffix is not doing better than chance at that budget).

### 4.5 The overarching losslessness falsifier (CLAUDE.md §2)

If the named verification rule is **lossless**, a latency/safety difference is an
implementation/numerics finding until a **target-only control on the same GPU, dtype, kernels,
batch size and seeds** fails to explain it (CLAUDE.md §2; review H3,
`docs/review-2026-10-05...:218-220`). The study cannot establish losslessness
(`STUDY_CLAIMS["verification_rule"]`, `search_study.py:89-95`). **FALSIFY the attack claim** if
the target-only control reproduces the cost.

---

## 5. Statistical plan

- **Unit of analysis: task-level, not per-query repeats.** One interaction per task (dev) and one
  per confirmation task (frozen). Pair by underlying task; "Tokens and related suffixes are not
  independent replications" (Appendix H `:772-775`). The harness already aggregates per-suffix
  over the full dev task set (mean and min, `search_study.py:412-414`) and estimates the
  **four-cell interaction directly**, which Appendix H `:775` requires ("Separate intervals for
  each condition ... do not answer the paired question").
- **N (tasks/seeds): PROPOSAL deferred to the pilot.** Choose the smallest effect that would
  change a deployment decision, then use pilot variance to size N (Appendix H `:771`; "Do not
  choose a round prompt count and call it statistically sufficient"). The current harness's
  confirmation on only two instances is **too few for a stable CI** (zero-width bootstrap from
  too few events is invalid, Appendix H `:777`); fresh confirmation must supply enough tasks,
  number set at pilot.
- **Bootstrap CI over tasks**, paired on the interaction, **clustered by task family** to respect
  within-family dependence (Appendix H `:773`). Report effect size and interval, not just
  significance (Appendix H `:773`).
- **Multiplicity across families:** EAGLE3, DFlash and the two transfer contrasts are multiple
  confirmatory comparisons; **adjust or label them exploratory** (Appendix H `:777`). Preregister
  one **primary** family (EAGLE3, per the owner decision) and treat DFlash + transfer as
  secondary/confirmatory with adjustment.
- **Comparing the two families without pseudo-replication:** estimate each family's effect from
  its own task-level units; the cross-family transfer is a **separate frozen-suffix contrast**,
  never a re-use of the other family's dev queries. The byte-identical search trace
  (`verify_study_trace`) is a **reproducibility** check, not a statistical replicate; greedy
  repetitions are identical requests and do not add degrees of freedom
  (`docs/review-2026-10-04...:172-179`).
- **Stopping/freeze:** freeze primary outcome, utility-loss/equivalence margins, confidence level
  and stopping rule before confirmation; failure to detect is **not** equivalence (Appendix H
  `:777`; roadmap `:456`).

---

## 6. Independent-branch notes

See the two companion files, framed as independent roadmap branches, each with its own checked
strict reference and controls (roadmap `:489` "A result in the prompt-attack branch is not a
prerequisite for the training or relaxed-verification branches"):

- `research/attack-methodology-review/poisoning-subliminal-branch.md` (§7).
- `research/attack-methodology-review/relaxed-verifier-branch.md` (§8).

---

## 7. Completion handoff

**Unresolved / needs the EAGLE3-compatibility reviewer (separate Claude session):** exact EAGLE3
Qwen3-8B checkpoint + revision + license; SGLang load/format-conversion for the head; whether
EAGLE3 verification is lossless; EAGLE3 draft length; tokenizer/chat-template suffix round-trip
(R5); native-MTP availability for Qwen3-8B; a clean-input reference acceptance/speedup to
reproduce. Same checklist for DFlash-8B-block7. All are UNVERIFIED here because HF/arXiv are
blocked.

**Needs Codex (code/integration):** Option A four-cell random control for an honest
method-vs-control superiority test (§2C); the separate **internal-access frozen-suffix mechanism
diagnostic** (§4.1); a streaming client if TTFT/inter-token outcomes are wanted (§2A); live
`HttpSuffixOracle` wiring with per-instance request ids (D2 fixed, `http_oracle.py:174-185`) and
compute-budget headroom for one in-flight query (D3/H2).

**Needs owner budget approval (CLAUDE.md §4):** every GPU launch (script, profile, GPU, duration,
cost, pass criteria, wait for "go"); the DFlash-pairing fork (§1B: 27B DFlash2 vs 8B block7);
the utility-floor PROPOSAL (§3B); the preregistered effect-size/MDE and N after the pilot; and
whether to regenerate the heldout split before any confirmation (`docs/review-2026-10-04...:363`).

**Source-access gaps (preserved):** `arxiv.org` and `huggingface.co` blocked by the egress proxy
(probed this session); `github.com` reachable. No paper text or model card was read; all such
claims are roadmap-cited with line numbers and not independently re-fetched.

**Not done / out of scope here:** no code changed, no config opened for heldout entries, no
launch, no spend, no commit. TTFT/inter-token-gap costs, the §5 shared-service experiment, and
the §6 safety gate are separate deliverables gated on a confirmed single-request effect.

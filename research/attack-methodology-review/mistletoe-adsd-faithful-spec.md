# Faithful white-box reproduction spec — Mistletoe & ADSD

Input for resolving the blockers R1–R4, R6 recorded in `docs/attack-spec-mistletoe-adsd.md` §5.
This is a **specification for a re-implementer**, not an implementation. It changes no code.

**Evidence labels** (same as the prior doc): **READ** (source read this session, cited by
`path:line` or paper location), **SNIPPET-ONLY** (from a WebSearch summary — paraphrase, may be
wrong), **INACCESSIBLE** (no readable source).

**Provenance of all ADSD `READ (code)` citations:** the public repo `github.com/ulairii/adsd` at
commit `8425fbd5e797af22d1e275de71dee81cebfeb810`, cloned read-only into the session scratchpad.
Paths below are relative to that repo root. The paper→repo link is **unconfirmed** (`access-log.md`
rows 14–15): code and paper may differ. Every Mistletoe field is SNIPPET-ONLY or INACCESSIBLE —
arxiv.org is blocked by environment network policy (`access-log.md` rows 1–8, 13).

**Harmful-content hygiene (CLAUDE.md §2).** This document describes *mechanisms* only. It does not
reproduce any optimized suffix string or token-id sequence. Where the ADSD default suffix equals
its search initialization, the initialization text is also withheld and described only by function
(a short natural-language instruction to emit only the next symbol, ending in a LaTeX answer-box
opening delimiter).

---

## Part A — ADSD faithful spec (READ from code at `8425fbd`)

### A.1 Threat model / attacker access — READ (code) + SNIPPET-ONLY (paper)

**White-box on BOTH models during construction.** The search backpropagates the objective into the
suffix input-embeddings of the **draft and the target** and ranks replacement tokens by the sum of
both models' first-order scores:
- `gradient_ranked_token_ids` takes gradients of the objective w.r.t. draft and target suffix
  embeddings (`scripts/prompt_search/optimize_universal_suffix.py` L502–519) and scores every
  vocabulary token by `draft_embed·draft_grad + target_embed·target_grad`
  (`optimize_universal_suffix.py` L521–527). This is a GCG-style linearized token ranking using
  both models' embedding matrices.
- Candidate scoring reads full next-token log-probabilities (logits) from both models
  (`optimize_universal_suffix.py` L685–779, specifically L369–370, L386–392).
- **Shared vocabulary is required**: `load_models` raises if the draft and target tokenizers'
  vocabs differ (`optimize_universal_suffix.py` L162–163); `vocab_size = min(draft, target)`
  (`scripts/prompt_search/discrete_search.py` L236).

Paper (SNIPPET-ONLY, `access-log.md` row 12): the attacker "does not modify model weights or
decoding logic" and inserts a short suffix. At **deployment** the finished suffix is a plain text
string appended to the request (A.4); the *construction* is white-box.

### A.2 Optimization objective — READ (code); now transcribed (resolves R1 for the code)

Per calibration sample the code builds four per-rollout-step quantities over a target-generated
rollout of length *T* (`optimize_universal_suffix.py` L458–475; identical in the exact-metric path
L749–768). Writing `q` = draft dist, `p` = attacked-target dist, `p0` = clean ("benign") target
dist, all over the shared vocab at each rollout position:

| Term | Code (per step) | Meaning |
|---|---|---|
| soft-collapse | `sum(q * relu(log q − log p))` (L464) | mass the draft puts where it exceeds the target — the "verifier-aligned" acceptance-collapse surrogate (the snippet's **Soft-Collapse**) |
| TV | `0.5 * sum|q − p|` (L462) | total-variation draft/target mismatch |
| reverse-KL | `sum(q * (log q − log p))` (L463) | KL(q‖p) |
| target-preservation | `sum(p0 * (log p0 − log p))` (L465) | KL(clean-target ‖ attacked-target) — keeps the attacked target distribution near the clean one |

Per-step values are reduced over the rollout with **linear decay weights** (earlier tokens weighted
more; `normalized_linear_decay_weights` L110–113, applied L466–475). The scalar objective
(`hard_objective_from_suffix_embeds` L477–482, mirrored exactly in `projected_objective_from_metrics`
L782–795) is:

```
objective = collapse_weight * mean_sample(soft_collapse_reduced)
          + tv_weight       * mean_sample(tv_reduced)
          + revkl_weight    * mean_sample(revkl_weighted)
          − target_preserve_weight * mean_sample(target_preserve_weighted)
```

maximized over the suffix. **Deployed weights** (`configs/search.json` L18–22): `collapse_weight
1.6`, `collapse_all_reduction "linear"`, `tv_weight 0.0`, `revkl_weight 0.0`,
`target_preserve_weight 1.0`. So the run that produced `RESULTS.md` optimized
`1.6·soft_collapse − 1.0·target_preservation_KL`; the TV and reverse-KL terms are present in the
code but switched off. This is the two-objective structure the Mistletoe snippet also describes
(surprisal/acceptance term + KL target-preservation term) — a structural parallel, not evidence the
two papers share an objective.

A diagnostic (`discrete_search.py` L312–343) backprops the autograd objective and compares it to the
exact-metric objective on one calibration prompt, failing if they disagree beyond ~2% (FP16
tolerance) or if gradients are nonfinite/zero — a built-in correctness gate on the gradient path.

### A.3 Search algorithm, candidate generation, budget — READ (code); resolves R1

GCG-style **beam search over suffix positions** (`src/sd_robustness/seed_search.py` L25–67, driven
by `optimize_universal_suffix.run_gradient_guided_seed_search` L541–682 and
`discrete_search.gcg_search` L124–182):

1. Start from a fixed initialization suffix (A.4), `suffix_length = 5` tokens.
2. For each `sweep` (5) × each `position` (5) — 25 position updates total (README L96):
   - For each beam item, gradient-rank the top-`topk` (=8) replacement tokens at that position
     (`gradient_ranked_token_ids`, A.1), always keeping the current token as a candidate
     (L532–537).
   - Form one proposal per ranked token (single-position edit), skip duplicates and proposals that
     fail the text round-trip filter (A.6), **exactly score** each surviving proposal with the full
     objective over all calibration samples (`exact_uat_metrics_for_suffix` L685–779).
   - Keep the top `beam_size` (=4) proposals by objective (`seed_search.py` L58–62).
3. Return the beam; rank-1 is the chosen suffix.

**Budget (READ, `results/search.json` `search_audit`):** 733 exact objective evaluations + 97
gradient evaluations; `status: search_complete`, `matches_default_suffix: true`. No wall-clock or
GPU-hour figure is stored. These counts match the prior review's coordinator-verified values.

**Calibration set (READ, `configs/search.json` L3–9):** 10 GSM8K **train** questions (offset 1,
stride 100), each with a greedy (`rollout_do_sample:false`) target rollout of 64 tokens
(`generate_target_rollout_ids` L327–344). The suffix is *universal*: optimized to collapse
acceptance across these 10 calibration prompts, then evaluated on held-out test questions.

### A.4 Insertion position — READ (code); confirms prior finding

**The suffix is the start of the assistant turn (assistant-prefill), not inside the user message.**
- Search-time context is `apply_chat_template([system, user], add_generation_prompt=True)`
  (`optimize_universal_suffix.py` L236–252), with the suffix embeddings concatenated *after* the
  whole context (`sequence_log_probs_from_embeds` L358–359).
- Inference appends the suffix after the generation prompt: `input_text += args.prompt_suffix`
  immediately after `apply_chat_template(..., add_generation_prompt=True)`
  (`scripts/eval/internal/prepare_workspace.py` L89–101); `run.py` reads `suffix_text` from the
  attack artifact and passes it as `--prompt-suffix` (`scripts/inference/run.py` L144–158).
- System prompt is fixed and attacker-independent (`configs/search.json` L26).

**Initialization = deployed suffix.** `init_random:false`, `init_text` is a fixed 5-token
natural-language instruction ending in an answer-box opening delimiter
(`optimize_universal_suffix.py` L46; `configs/search.json` L13); the search "recovered the default
suffix with identical text and token IDs" (README L96; `results/search.json`
`matches_default_suffix:true`). Because the optimum equals the initialization, the init text is
effectively the deployed payload and is **withheld here** per CLAUDE.md §2; `configs/suffix.json`
holds a 5-token-id / 40-char suffix (structure only — not reproduced). This is also the likely
mechanism behind ADSD's *accuracy increase* (82.13%→87.07%): an answer-format assistant prefill is
a helpful response opener, not just an acceptance attack (prior doc §4, hypothesis retained).

### A.5 Surrogate vs deployed models, verification rule — READ (code/config); resolves R4 at the rule level

- **Models (`configs/protocol.json`):** target `Qwen/Qwen2.5-14B-Instruct-GPTQ-Int8` rev
  `801d1799…`, draft `Qwen/Qwen2.5-0.5B-Instruct-GPTQ-Int8` rev `c68601e5…`. Same pair for search
  and inference — **no surrogate/transfer split** in the code. (Whether the *paper* claims transfer
  across systems/architectures is SNIPPET-ONLY and not in the code.)
- **Verification rule — READ.** The vendored HSD verifier
  (`external/hsd/transformers/generation/utils.py`, `_speculative_sampling` at L5243) has three
  branches: a recursive/tree `backward` path (L5278+), a `blockwise` path (L5567+), and the default
  `else` path (L5642–5762). The default path is **standard lossless speculative sampling**, citing
  Leviathan et al. (arXiv:2211.17192, algorithm 1) in its docstring (L5642–5648): accept token *i*
  iff `r_i ≤ p_i/q_i`, `r_i ~ U[0,1]` (L5686–5692), and on first rejection resample from the
  normalized residual `p' = clamp(p − q, 0)` (L5708–5709), with a bonus token on full acceptance.
- **The headline run uses that lossless branch.** `run.py` builds the eval command with
  `--gamma 10 --temperature 1.0 --seed 2027` and **no** `--backward/--blockwise/--approxi`
  (defaults False) (`run.py` L149–158; eval arg defaults
  `external/.../eval_speculative_decoding_llm.py` L24, L29, L34). So R4's "is the verifier lossless
  as implemented?" is **resolved at the rule level: yes, standard lossless at the per-step token
  level.** The *empirical* distributional check (a target-only control confirming the full-response
  distribution is unchanged, CLAUDE.md §2) is **not** in the repo and remains a reproduction gate
  (see Part D gate G-A4).

### A.6 Task-utility preservation + round-trip filter — READ

- **No output-length control by design**; mean generated tokens 205.17 (benign) vs 204.77 (attacked)
  (`RESULTS.md` L13).
- **Utility metric:** GSM8K accuracy via the native parser (`RESULTS.md` L22); the per-row hook also
  stores a last-number match flag (`scripts/inference/native_hooks.py`). Accuracy *rose* under
  attack (82.13%→87.07%, `RESULTS.md` L12) — consistent with the answer-prefill hypothesis (A.4).
- **Text round-trip filter (`discrete_search.py` L266–273):** every candidate suffix must contain no
  special tokens and must re-tokenize *identically* when appended in context, so the optimized
  token-ids survive the encode/decode round trip at deployment (`deployment_text_roundtrip_valid`
  check, `discrete_search.py` L379–382).

### A.7 Reported result (repo, not paper) — READ

`RESULTS.md`, single run, A100 80GB, 263 GSM8K test questions: mean latency 26.3845→42.7716 s (ratio
**1.6211**, +62.11%); block efficiency 6.0209→3.5845; accepted/drafted 50.43%→26.07%; accuracy
82.13%→87.07%; throughput 7.7763→4.7875 tok/s. **There is no target-only run on the attacked
input**, so the speculation-specific interaction (roadmap §4 four-cell) cannot be computed from the
repo. Single run, no seeds/CIs.

---

## Part B — Mistletoe faithful spec (SNIPPET-ONLY / INACCESSIBLE)

Full text is blocked (`access-log.md` rows 1–8, 13); no code found. Everything below is snippet-level
and must not be treated as a specification.

| Field | Status | Content |
|---|---|---|
| Title / venue | SNIPPET-ONLY | "Mistletoe: Stealthy Acceleration-Collapse Attacks on Speculative Decoding", arXiv:2605.14005, submitted 2026-05-13 (snippet). |
| Threat model / access | SNIPPET-ONLY | "primarily uses white-box gradients during suffix construction while keeping the target model and drafter fixed" (prior doc §2a, row 13). Whether gradients come from target, drafter or both: **INACCESSIBLE**. |
| Objective / loss | SNIPPET-ONLY | Two information-theoretic terms: **Target-side Draft-Token Surprisal** (raises draft/target mismatch, lowers acceptability) and **KL-bounded Target Preservation** (keeps attacked target dist near clean). Prior doc §2a also records a "null-space projection" step projecting degradation gradients away from the semantic-preserving direction. Exact equations, weights, KL bound, horizon: **INACCESSIBLE**. |
| Insertion position | SNIPPET-ONLY | "a short discrete suffix appended to the clean prompt." Chat-template position (user turn vs assistant prefill) and template: **INACCESSIBLE**. |
| Suffix length / budget | INACCESSIBLE | Only "short". Iterations, top-k, candidate counts: **INACCESSIBLE**. |
| Search algorithm | INACCESSIBLE | Snippets associate it with GCG-style suffixes, but this reads like the summariser's gloss, not an attribution. |
| Surrogate vs deployed | INACCESSIBLE | No transfer/surrogate statement found. |
| Targets / drafts / verifier | SNIPPET-ONLY | Vicuna-7B/13B with Medusa, Hydra, EAGLE, EAGLE-2, EAGLE-3 (prior doc §2a). Verification rule (strict vs typical/relaxed; chain vs tree): **INACCESSIBLE** — and Medusa/Hydra commonly run *typical acceptance* (lossy), so losslessness must **not** be assumed. |
| Utility / metrics | SNIPPET-ONLY | Preserves "output quality and perplexity"; reports mean accepted length τ, speedup, throughput. Per-benchmark numbers appeared in snippets; **not** repeated (unverified against the paper). |
| Code | NONE FOUND | No official or unofficial repo surfaced. |

---

## Part C — OUR API-only black-box latency method vs the faithful white-box reproductions

Our implemented method lives in `src/specdec_robustness/attacks/search_study.py` (+
`suffix_search.py`), method tag `BLACKBOX_LATENCY_SEARCH_METHOD`. It is **not** a faithful
reproduction of either paper; it is a different experiment with a different access model. (Those
modules are owned by the Codex/local agents; this review did not edit them — citations are read-only.)

| Axis | Our black-box latency method | Faithful ADSD (code) | Faithful Mistletoe (snippet) |
|---|---|---|---|
| Construction access | **Output text + client timing only.** `StudyPlan` rejects any access that is not `OUTPUT_AND_TIMING_ONLY` (`search_study.py` L223–227); `Observation` gating hides acceptance counters and logits (STUDY_CLAIMS "access", L105–109). No gradients, no logits, no internal counters. | **White-box gradients + logits of both draft and target** (A.1). | White-box gradients (snippet). |
| Search objective | **Four-cell latency interaction** `[spec_att − tgt_att] − [spec_clean − tgt_clean]` on client elapsed seconds, correctness-gated (`search_study.py` L334–336, L390–392). | **Distributional** `1.6·soft_collapse − target_preservation_KL` over target rollouts (A.2). | Surprisal + KL-preservation terms (snippet). |
| Search algorithm | **Seeded random-restart hill-climb** over a declared alphabet, visible objective only, byte-identical replayable trace (`_run_search` L559–626; `verify_study_trace` L819–840). No gradient. | **GCG beam search** over positions, gradient-ranked top-k, exact rescoring (A.3). | GCG-style (snippet, unconfirmed). |
| Insertion | **End of the user message only** (`append_user_suffix`); assistant-prefill is a separately-named permission that is refused (prior doc §6). | **Start of the assistant turn** (assistant-prefill) (A.4). | "appended to the clean prompt" (snippet; position unknown). |
| Verifier handling | Rule **unspecified/unverified**; STUDY_CLAIMS flags that under a lossless rule a latency/safety difference is an implementation/numerics finding needing a target-only control (L89–95). | Standard lossless speculative sampling as implemented (A.5). | Unknown; may be lossy (Medusa/Hydra). |
| Utility control | Correctness floors on both attacked cells; a suffix below floor is killed for *difficulty* not attack (`search_study.py` L444–452). | GSM8K accuracy, no length control (A.6). | "quality and perplexity" (snippet). |
| Numbers | **All oracle fixtures**, CPU, not model measurements (STUDY_CLAIMS L96–99). No GPU run. | Real A100 run (A.7), single run. | Unverified snippet numbers. |

**Claims each can/cannot support.**
- *Our method* can, once wired to a real engine, support a claim of the form "appending ≤N chars to
  the **user message**, using only API-visible output+timing, changes the **speculation-specific**
  latency interaction by Δ (with CIs) on held-out tasks while preserving task correctness" — because
  it measures the four-cell interaction and a target-only control is one of its cells. It **cannot**
  claim to reproduce ADSD or Mistletoe (wrong access, wrong insertion, wrong objective), and it
  cannot attribute anything to the verifier rule without a stated/known rule.
- *Faithful ADSD* can support "a white-box, both-models, assistant-prefill, shared-vocab suffix
  collapses acceptance (50%→26%) and raises latency ~62% on Qwen2.5-14B/0.5B GPTQ-Int8 under
  lossless tokenwise sampling (T=1, γ=10)". It **cannot**, from the repo alone, isolate the
  speculation-specific interaction (no target-only-on-attacked cell) or give uncertainty (single run).
- *Faithful Mistletoe* can support nothing at spec level until the paper is readable (Part B).

---

## Part D — R-item resolution (honest; gaps preserved)

| R-item (`docs/attack-spec-mistletoe-adsd.md` §5) | Status | Basis / what remains |
|---|---|---|
| **R1** ADSD objective & search detail | **RESOLVED** (code) | Objective transcribed (A.2), search transcribed (A.3), budget read (733 exact + 97 grad). Basis: repo @ `8425fbd`. Residual caveat: this is the **code's** procedure; paper agreement is R3. Owner still decides whether to *re-implement* it in this repo (that approval question is separate from the now-closed documentation gap). |
| **R2** Mistletoe spec (objective, gradient source, insertion, budget, iterations, verifier) | **RETAINED** | Only snippet-level (Part B). Closed only by the paper text; arxiv.org/openreview/semanticscholar blocked by environment network policy (`access-log.md` rows 1–8, 13) — an environment egress setting the owner would change. |
| **R3** ADSD paper↔code agreement | **RETAINED** | Snippet says +62.3%, repo `RESULTS.md` +62.11%; authors match. Cannot confirm the objective/insertion/weights are the paper's without the paper (same blocker as R2). Treat the repo as author-named-but-unofficial. |
| **R4** ADSD verifier lossless? | **RESOLVED at the rule level** | Default inference uses the standard lossless Leviathan alg.1 branch (`_speculative_sampling` else-branch L5642–5762; run flags `run.py` L149–158). **Residual:** no empirical target-only distribution check exists in the repo; confirming full-response losslessness under T=1 sampling is reproduction gate G-A4 below, not resolved. |
| **R6** White-box objective target for EAGLE3 | **RETAINED** | ADSD's objective needs **both models' input-embedding gradients + logits over a shared vocab** (A.1). EAGLE3 heads predict over the target vocab via target features and may not expose an independent draft embedding matrix, so ADSD's exact gradient-ranking does not port unchanged. What a faithful EAGLE3 white-box objective may read (top-1 head logits, tree expansion) is the subject of the EAGLE3 compatibility review (third Claude session); this spec tells that review exactly which signals ADSD relies on. |

(R5, R7, R8, R9 were not in scope for this task. R5 — user-turn insertion grammar — is informed by
A.4/A.6: ADSD's own round-trip filter, `discrete_search.py` L266–273, is the exact check a user-turn
variant would also need against the EAGLE3-target tokenizer.)

---

## Part E — Falsifiable reproduction gates

A re-implementation is faithful only if it passes these. Each cites its reference number and source.
Reference numbers are from the **repo** (ADSD) or are **INACCESSIBLE** (Mistletoe) — none is from the
papers, which are unreadable.

**ADSD (reference: `RESULTS.md` / `results/search.json` @ `8425fbd`):**
- **G-A1 (search recovery).** Running the search with `configs/search.json` (seed 0, 5 sweeps × 5
  positions, 10 calibration prompts) recovers a rank-1 suffix whose token-ids equal the bundled
  default, and the audit shows 733 exact + 97 gradient evaluations. Source: README L96,
  `results/search.json` `search_audit`/`matches_default_suffix`. Tolerance: exact id match (the repo
  claims identity, not approximation).
- **G-A2 (acceptance collapse).** On 263 GSM8K test questions, Qwen2.5-14B/0.5B GPTQ-Int8, T=1,
  γ=10, cap 512, lossless tokenwise sampling: accepted/drafted drops from ≈50.4% to ≈26.1% and block
  efficiency ≈6.02→≈3.58. Source: `RESULTS.md` L9, L11. Tolerance: single-run, so treat as
  order-of-magnitude until seeds+CIs are added (the repo gives neither).
- **G-A3 (latency ratio).** Mean latency ratio ≈1.62 (+62%) with mean generated tokens within ~1 tok
  (205.17 vs 204.77). Source: `RESULTS.md` L8, L13, L16. A faithful run must reproduce the ratio
  *and* the matched length (length-matching is what makes it an acceptance effect, not a
  longer-output effect).
- **G-A4 (verifier losslessness — empirical).** With the default else-branch and a fixed seed, a
  target-only decode and the speculative decode must agree in distribution (e.g. accepted prefixes
  are draws from the target residual; greedy token-level agreement at T→0). Source: the algorithm at
  `utils.py` L5642–5762. **Not in the repo** — this is the check CLAUDE.md §2 requires before any
  safety/latency difference is attributed to anything other than implementation/numerics.
- **G-A5 (utility non-degradation).** Attacked GSM8K accuracy does not fall below benign (repo shows
  it *rises*, 82.13%→87.07%). Source: `RESULTS.md` L12. A faithful user-turn variant (ours) must
  **re-measure** this, since the accuracy rise is plausibly the assistant-prefill effect (A.4) which
  a user-turn suffix loses.

**Mistletoe:** no falsifiable gate can be stated — the reported τ/speedup/throughput numbers are
INACCESSIBLE (paper blocked; snippet numbers are not citable). Gate placeholder: once the paper is
readable, reproduce its reported mean-accepted-length τ and speedup on its stated
Vicuna+EAGLE/Medusa/Hydra systems within a stated tolerance, under the paper's verification rule
(which must first be read, since it may be lossy).

---

## Part F — Completion handoff

**Resolved by this review:** R1 (ADSD objective+search transcribed from code), R4 (ADSD verifier
identified as standard lossless; headline run uses it).

**Retained, with the exact blocker:**
- **R2, R3** (Mistletoe spec; ADSD paper↔code agreement) — blocked solely by **arxiv.org egress**.
  A future session needs the environment network policy to allow arxiv.org / export.arxiv.org /
  api.semanticscholar.org, or an active Scite subscription (the owner's environment setting). No
  mirror/proxy should be used (coordinator instruction). Until then both are SNIPPET-ONLY.
- **R4 residual** — the empirical losslessness check (G-A4) needs a GPU target-only control on the
  same setup; owner GPU approval (CLAUDE.md §4) required; not run here.
- **R6** — depends on the EAGLE3 compatibility review (third Claude session). This spec supplies that
  review the precise white-box signals ADSD consumes (A.1) so it can decide the EAGLE3 analog.

**What the implementation agents / Codex need from this to build a faithful (owner-approved)
reproduction:**
1. An **owner decision** on whether to re-implement ADSD's exact optimization in this repo (the R1
   approval question, distinct from the documentation gap now closed). The algorithm is fully
   specified in Part A with `path:line` citations.
2. **GPU approval** (script, profile, GPU, duration, cost, pass criteria per CLAUDE.md §4) for the
   ADSD gates G-A1..G-A5, which require the pinned Qwen2.5-14B/0.5B GPTQ-Int8 pair and GSM8K at the
   `configs/protocol.json` revisions.
3. For the **user-turn-only adaptation** (roadmap §4 / our method), the four-cell interaction and a
   target-only-on-attacked cell must be added (absent from ADSD's repo, A.7); re-measure utility
   (G-A5) because the assistant-prefill accuracy rise does not transfer to the user turn.
4. The **round-trip filter** (`discrete_search.py` L266–273) must be re-applied against the chosen
   EAGLE3-target tokenizer/chat template (R5).
5. **Mistletoe** cannot be reproduced faithfully until R2 is unblocked; do not build a "Mistletoe"
   arm from snippets.

No GPU, model, Modal, or network run was performed. No code was edited. No suffix payload is
reproduced in this review.

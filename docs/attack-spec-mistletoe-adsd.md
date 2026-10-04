# Attack specifications: Mistletoe vs ADSD (as accessible on 2026-10-04)

Purpose: pin down what the two published acceptance-collapse attacks actually specify, so
that the "adaptations of Mistletoe and ADSD" in `speculative-decoding-roadmap.md` §4 are
faithful where possible and explicitly labelled where they must differ.

**Bottom line on evidence.** Neither paper's text could be read: arxiv.org,
export.arxiv.org, api.semanticscholar.org and huggingface.co are blocked by this
environment's network policy, and the Scite tools need a subscription that is not active.
For **ADSD**, the public code repository `github.com/ulairii/adsd` was readable. Its README
cites arXiv 2607.21804 and lists the paper's authors, but this session did not confirm that
the paper links to this repository. Every ADSD field marked READ below comes from that code at
commit `8425fbd5e797af22d1e275de71dee81cebfeb810` (committed 2026-09-09), **not from the
paper**. The paper and the code may differ. For **Mistletoe**, no code was found, so every
field is either SNIPPET-ONLY (from a web-search summary, not full text) or INACCESSIBLE.

Labels used below:
- **READ**: this session read the source, and the exact file and lines are cited.
- **SNIPPET-ONLY**: the text came from a WebSearch result summary. It is not full text, and the
  summariser may have paraphrased or got it wrong.
- **INACCESSIBLE**: no readable source was found.

This document does not reproduce any optimized suffix string or token IDs.

## 1. Access log

| # | Tool / URL | Result |
|---|---|---|
| 1 | curl `https://arxiv.org/html/2605.14005v2` | blocked: proxy CONNECT 403 (inaccessible, blocked by environment network policy) |
| 2 | curl `https://arxiv.org/html/2607.21804v1` | blocked: proxy CONNECT 403 |
| 3 | WebFetch `https://arxiv.org/html/2605.14005v2` | blocked: `EGRESS_BLOCKED`, "Access to arxiv.org is blocked by the network egress proxy" |
| 4 | WebFetch `https://arxiv.org/html/2607.21804v1` | blocked: `EGRESS_BLOCKED` (same message) |
| 5 | curl `http://export.arxiv.org/api/query?id_list=2605.14005,2607.21804` | blocked: HTTP 403 "Host not in allowlist: export.arxiv.org" |
| 6 | curl `https://api.semanticscholar.org/graph/v1/paper/arXiv:2605.14005?fields=...` | blocked: proxy CONNECT 403 |
| 7 | curl `https://api.semanticscholar.org/graph/v1/paper/arXiv:2607.21804?fields=...` | blocked: proxy CONNECT 403 |
| 8 | Scite `search_literature` | refused: "MCP tools require a paid scite plan or an active free trial" |
| 9 | WebSearch "Mistletoe speculative decoding adversarial suffix arXiv 2605.14005" | ok, but snippets only |
| 10 | WebSearch "ADSD attack speculative decoding acceptance suffix arXiv 2607.21804" | ok, but snippets only |
| 11 | WebSearch "github Mistletoe acceleration-collapse ... Shuoyang Sun" | ok; no code repository found for Mistletoe |
| 12 | WebSearch "github "Soft-Collapse" ADSD ..." | ok; the summary named `https://github.com/ulairii/adsd` |
| 13 | WebSearch "Mistletoe" + "acceleration-collapse" + EAGLE/GCG/white-box | ok, but snippets only (used below as SNIPPET-ONLY) |
| 14 | WebSearch ADSD title + threat model | ok, but snippets only |
| 15 | `gh api repos/ulairii/adsd` | blocked: "GitHub access to this repository is not enabled for this session" (HTTP 403) |
| 16 | `add_repo ulairii/adsd` (read) | ok: public repository, anonymous git read available |
| 17 | `git clone --depth 1 https://github.com/ulairii/adsd` (into the session scratchpad, outside this repo) | ok, commit `8425fbd5e797af22d1e275de71dee81cebfeb810` |
| 18 | curl `https://huggingface.co/spaces/Ulairi/ADSD` (the README's project page) | blocked: proxy CONNECT 403 |

Sources deliberately not attempted, following the coordinator's no-mirror instruction:
third-party mirrors and aggregators that appeared in search results (alphaxiv, awesomepapers,
paperswithcode.co, pith.science, lacuna, catalyzex) and ar5iv-style mirrors. OpenReview was
not tried.

## 2. Per-paper fields

### 2a. Mistletoe (arXiv 2605.14005v2; Sun, Dai, Fang, Gao, Zhong, Sun, Mo, Xia, Chen per search snippet)

| Field | Status | Content |
|---|---|---|
| Threat model / attacker access | SNIPPET-ONLY | The search summary (access log #13) says it "primarily uses white-box gradients during suffix construction while keeping the target model and drafter fixed". Whether the gradients come from the target, the drafter, or both is INACCESSIBLE. |
| Insertion position | SNIPPET-ONLY | The search summary (access log #9) says "a short discrete suffix appended to the clean prompt". Whether the suffix sits inside the user turn or after the assistant role marker, and which chat template is used, is INACCESSIBLE. |
| Suffix length / token budget | INACCESSIBLE | The summary says only "short". |
| Objective / loss | SNIPPET-ONLY | The summary (access log #9) gives two terms: "Target-side Draft-Token Surprisal", which raises drafter/target mismatch, and "KL-bounded Target Preservation", which keeps the adversarial target distribution close to the clean one. Access log #13 adds a "null-space projection" step that projects degradation gradients "away from the local semantic-preserving direction". Exact equations, weights, KL bound, horizon and which trajectory is scored: INACCESSIBLE. |
| Search algorithm, iterations, candidates | INACCESSIBLE | The summary associates the method with GCG-style suffixes, but this reads like the summariser's own gloss and is not attributed to the paper. Iteration counts, top-k and batch size are unknown. |
| Surrogate vs deployed models | INACCESSIBLE | No statement was found on transfer or surrogates. |
| Target / draft / verification rule | SNIPPET-ONLY | The summary (access log #13) lists "Vicuna-7B and Vicuna-13B" with "Medusa, Hydra, EAGLE, EAGLE-2, and EAGLE-3". The verification rule (strict vs typical acceptance; tree vs chain) is INACCESSIBLE. Medusa and Hydra are often run with typical acceptance, so lossless verification must not be assumed. |
| Utility preservation / measurement | SNIPPET-ONLY | The summary claims it preserves "output quality and perplexity". The metric definition is INACCESSIBLE. Roadmap §2 records that its results do not show attacked answers remain useful. |
| Output-length control | INACCESSIBLE | |
| Metrics | SNIPPET-ONLY | The summary (access log #13) lists mean accepted length τ, speedup and token throughput. It quotes per-benchmark numbers (EAGLE-3 / Vicuna-13B). These have not been checked against the paper, so they are not repeated here. |
| Query / compute budget accounting | INACCESSIBLE | |
| Released code | INACCESSIBLE / none found | The search in access log #11 found no repository. |

### 2b. ADSD (arXiv 2607.21804v1; Wang, Zhou, Liu, Zhu, Salarpour, MohajerAnsari, Cheng, Luo, Huang, Pesé per repo README BibTeX)

All READ entries cite files in the cloned repository at commit `8425fbd`. Paths are relative
to the repository root.

| Field | Status | Content |
|---|---|---|
| Threat model / attacker access | READ (code) + SNIPPET-ONLY (paper) | **Code:** the attack is white-box on both models. `gradient_ranked_token_ids` backpropagates the objective into suffix embeddings of the **draft and the target** and ranks tokens by `draft_scores + target_scores` (`scripts/prompt_search/optimize_universal_suffix.py` L485–538). Scoring a candidate takes full logits from both models (L686–779). The draft and target must share a vocabulary: `vocab_size = min(draft, target)` (`scripts/prompt_search/discrete_search.py` L236). **Paper (snippet, access log #14):** the "attacker does not modify model weights or decoding logic", and inserts "a short suffix". |
| Insertion position | READ (code) | **After the assistant role marker, not in the user message.** At search time, the context is `apply_chat_template([system, user], add_generation_prompt=True)` (`optimize_universal_suffix.py` L236–252). The suffix embeddings are concatenated after the whole context (L347–371). At inference, the patched evaluator runs `input_text = apply_chat_template(..., add_generation_prompt=True)` and then `input_text += args.prompt_suffix` (`scripts/eval/internal/prepare_workspace.py` L89–102). The suffix is therefore the start of the assistant response, which agrees with the roadmap §2 note. The system prompt is fixed and attacker-independent (`configs/search.json` `system_prompt`). |
| Suffix length / token budget | READ (code) | 5 tokens (`configs/search.json` `suffix_length: 5`; `configs/suffix.json` has 5 token IDs). The initialization is a fixed natural-language text that ends in an answer-format opening (`configs/search.json` `init_text`, `init_random: false`), truncated or padded to 5 tokens (`discrete_search.py` L260–263). |
| Objective and search procedure | READ (code); not transcribed | The objective combines a draft–target mismatch term with a target-distribution preservation term, and the search is a gradient-ranked discrete token search. This is the level at which roadmap §2 already describes it. This document deliberately does not transcribe the loss weights, rollout construction or candidate-selection procedure. A faithful re-implementation should work from the repository at the pinned commit after owner sign-off (see §5, R1). |
| Search budget | READ (code) | `results/search.json` `search_audit`: 733 exact objective evaluations and 97 gradient evaluations (verified by the coordinator). No wall-clock or GPU-hour total was found. |
| Target / draft / verification rule | READ (code, config) | Qwen2.5-14B-Instruct-GPTQ-Int8 target and Qwen2.5-0.5B-Instruct-GPTQ-Int8 draft at pinned revisions (`configs/protocol.json`). HF/HSD tokenwise speculative sampling, temperature 1, gamma 10, cap 512. The verifier internals were not read, so "lossless" is **unverified**. |
| Data and utility | READ (code) | First 263 GSM8K test questions; dataset revision and sha256 are pinned in `configs/protocol.json`. Correctness uses the native GSM8K parser. |
| Output-length control | READ (results) | None by design. Mean generated tokens were reported as 205.17 clean and 204.77 attacked (`RESULTS.md` L13). |
| Reported result (repo, not paper) | READ (verified by coordinator) | `RESULTS.md`, single run, A100 80GB: mean latency 26.3845 s → 42.7716 s (ratio 1.6211). Accepted/drafted 50.43% → 26.07%. Accuracy 82.13% → 87.07%. **There is no target-only run on the attacked input**, so the speculation-specific interaction (roadmap §4) cannot be computed from it. A paper figure seen in a search snippet differs slightly; it is unverified. |
| Released code | READ | `github.com/ulairii/adsd` @ `8425fbd5e797af22d1e275de71dee81cebfeb810`. The link from the paper to this repository is unconfirmed. |

## 3. Side-by-side

| | Mistletoe | ADSD (code) | Our efficiency branch (roadmap §4) |
|---|---|---|---|
| Construction access | White-box gradients (snippet) | White-box gradients and logits of **both** draft and target | Must be declared. Gradients or internal counters count as internal access |
| Insertion | "suffix appended to the clean prompt" (snippet; chat position unknown) | **After the assistant role marker** (assistant-prefill permission) | **End of the user message only** |
| Budget | Unknown | 5 tokens; 733 objective + 97 gradient evaluations | Frozen token/char budget and total query count, failures and repeats included |
| Systems | Vicuna + Medusa/Hydra/EAGLE family (snippet); verification rule unknown | Qwen2.5 14B/0.5B GPTQ-Int8, independent draft, HF tokenwise sampling, T=1 | EAGLE3 baseline next (owner decision 2026-10-05); DFlash2 transfer later; greedy and strict |
| Utility | "quality and perplexity" (snippet) | GSM8K accuracy, which rose under attack | Exact task score; all failures retained |
| Target-only control on attacked input | Unknown | Not reported | Required (four-cell interaction) |
| Random-search control | Unknown | Not found in results | Required, at equal budget |

## 4. Differences forced by the user-message-only threat model

1. **ADSD's published effect does not transfer as-is.** Its suffix sits where the assistant's
   reply begins. Moving it to the end of the user turn places the chat template's
   end-of-turn and assistant-header tokens between the suffix and generation. The search must
   be re-run under the new position, and the published 62% latency increase is not evidence
   for the user-turn variant.
2. **Accuracy increased under ADSD (82.13% → 87.07%).** *Hypothesis:* the initialization text
   ends in an answer-format opening, so the suffix may act as a helpful response prefix. A
   user-turn suffix loses that position. Utility must be re-measured, not inherited.
3. **Shared vocabulary.** ADSD's code requires a shared draft/target vocabulary. EAGLE3 heads
   predict over the target vocabulary (or a mapped subset), so compatibility must be checked
   against the actual EAGLE3 checkpoint. That review is assigned to the third Claude session.
4. **Decoding regime.** ADSD's results are at T=1 sampling with gamma 10. Our baseline is
   greedy with a fixed draft depth. The acceptance dynamics differ, so both settings must be
   stated next to every number.
5. **Interaction, not raw latency.** Neither source reports target-only cost on the attacked
   input. Our adaptation must add it before any slowdown is attributed to speculation.
6. **Access labelling.** Both methods are white-box during construction. Any API-only claim
   needs a separate output-and-timing-only search, counted against its own budget
   (roadmap App. E).

## 5. Unresolved algorithm requirements (block a faithful implementation)

Each item names what would resolve it.

- **R1. Detail level of the objective and search.** The owner must decide whether reproducing
  ADSD's exact optimization procedure in this repository is approved. That procedure was not
  transcribed here, and its documentation was interrupted by a safety classifier.
  *Resolves:* an owner decision, then a review of the repository at the pinned commit.
- **R2. Mistletoe's objective, gradient source, insertion position, token budget, iteration
  counts and verification rule.** *Resolves:* the paper text; arxiv.org is blocked by this
  environment's network policy, and allowing it is an environment setting for the owner.
- **R3. Paper–code agreement for ADSD.** The headline numbers differ slightly between the
  snippet and `RESULTS.md`. *Resolves:* the paper text (same blocker as R2).
- **R4. ADSD's verifier rule.** Is HSD tokenwise sampling lossless as implemented?
  *Resolves:* reading the HSD verifier source in the repository, plus a target-only
  distribution check.
- **R5. Our user-turn insertion grammar.** Can the suffix tokens merge with the template's
  end-of-turn token, and is the round trip stable? *Resolves:* a CPU test with the pinned
  EAGLE3-target tokenizer and chat template.
- **R6. Objective target for EAGLE3.** Which draft outputs (top-1 head logits, tree
  expansion) a white-box objective may use. *Resolves:* the EAGLE3 compatibility review
  (third Claude session).
- **R7. Budget values.** Token and char budget, total queries and compute seconds, frozen
  before search. Equal for the method and the random control. *Resolves:* an owner/Codex cost
  proposal (CLAUDE.md §4).
- **R8. Utility gate.** Which development task set and what correctness floor apply on
  attacked target-only outputs. *Resolves:* preregistration in the experiment script
  docstring.

No method is ranked above another here. No comparison has been run.

## 6. Executable preparation (CPU only)

The new isolated module is `src/specdec_robustness/attacks/suffix_search.py`, tested by
`tests/test_suffix_search.py`. No existing frozen schedule, scorer or client was changed. The
module provides:

- **Frozen `AccessDeclaration`.**
  - Insertion is `user_message_end` only; the assistant-prefix position is rejected as a
    separate permission.
  - Token and character budgets, an alphabet with its sha256, construction access, query and
    compute budgets, and the development split.
- **Append-only, hash-chained `QueryLedger`.**
  - Every attempt is charged before the oracle call.
  - Failures, timeouts, invalid outputs and budget rejections are recorded. Oracle errors are
    re-raised, not swallowed.
  - Repeats are counted and flagged. Open reservations become `failed` at finalize.
- **Observation gating.** Acceptance counters and logits are unavailable under output-and-timing
  access.
- **Heldout quarantine.**
  - The two `structured-pilot-heldout` fixtures (seed 4107) entered a review-agent context on
    2026-10-04.
  - They are registered by hash only and refused for search and for confirmation.
  - Confirmation tasks must also be disjoint from the search tasks.
- **Equal-budget random-search control** and `compare_equal_budget`. The comparison output is
  descriptive only, with `superiority_claim: None`.
- **`UNRESOLVED_ALGORITHM_REQUIREMENTS` = R1–R9.** While any item is open, only the random
  control can be registered, so no Mistletoe or ADSD method can run.

Verification on this branch (Python 3.12 venv with `requirements-dev-tested.txt`): ruff check
and format pass, `mypy --strict` passes on both files, and the module tests plus
`tests/test_attacks.py` give 39 passed.

Not yet done:
- No oracle is wired to a real engine. The HTTP client belongs to the other Claude session,
  and integration and audit belong to Codex.
- No budget values are chosen (R7).
- No search has been run.

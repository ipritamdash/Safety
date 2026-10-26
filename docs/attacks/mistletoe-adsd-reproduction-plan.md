# Faithful Mistletoe and ADSD development

This is a plan, written from a reading of the sources rather than from any
experiment. Mistletoe and ADSD are two published attacks that append a short
optimised **suffix** to a request so that a speculative-decoding system's small
draft model proposes tokens the large target model will reject, wasting the
target's verification work. Both are built with gradients through the models,
which is internal access rather than ordinary API use. The question here is
what it would actually take to implement them against this project's two
engines, and the answer is that a faithful reproduction is blocked on specific
unresolved items: settings the papers do not state, a conflict between ADSD's
paper and its release about where the suffix goes, and the fact that neither
engine exposes a differentiable path to the proposal distribution the attacks
need. The document ends with the smallest implementation that could begin.

Source review, 5 October 2026. This document specifies the missing construction work for roadmap Section 4. It leaves the current DFlash API-only study, its inputs and its limits unchanged. No search, model-gradient experiment or GPU run was performed for this review.

There are three different deliverables: reproducing a paper's algorithm and settings, reproducing an author's released configuration, and adapting that algorithm to our pinned serving engine. They must have separate identifiers. An API timing search is a useful fourth experiment, but it is neither Mistletoe nor ADSD construction.

## Reproduction matrix

The two columns are the two papers as published. Each row is a requirement a
reproduction would have to meet, and the last row records what the paper leaves
unspecified, which is where the reproduction work actually sits.

| Requirement | Mistletoe paper, v2 | ADSD paper, v1 |
| --- | --- | --- |
| Objective | Maximize target surprisal of actual draft proposals, with clean-to-attacked target KL constrained. | Maximize early-weighted soft collapse of draft versus target, minus clean-to-attacked target KL. |
| Construction | Fixed models; suffix gradients; discrete candidate forward checks and KL veto. | Offline draft, target, tokenizer and verifier access; gradients; sequential beam substitutions. |
| Scope | Per-prompt suffix optimization. | One suffix over ten calibration prompts. |
| Token/search settings | Suffix 20; up to 50 iterations; 20 preservation positions; rejection weight 2; KL bounds 5/7/15 for GSM8K/MT-Bench/HumanEval. | Suffix 5; calibration offset 1, stride 100; continuation 64; beam 4; candidates 8; sweeps 5; collapse weight 2, preservation weight 1, or 2 for EAGLE3 fix-align. |
| Evaluation setting | Vicuna 7B/13B; greedy; FP16/H20; generation cap 512. | Main Qwen2.5 14B/0.5B GPTQ Int8; temperature 1; top-k 0; draft length 10; cap 512; A10080GB. |
| Missing specification | Numerical candidate size, evaluation-batch count, damping, exact checkpoint/tokenizer revisions and attacked-position selection are not resolved here. | User-space suffix description conflicts with Appendix B's assistant-prefill placement. |

Primary locators: [Mistletoe §§3.2, 4.2–4.3 and Appendices A–B](https://arxiv.org/html/2605.14005v2), [ADSD §§3.1, 4 and Appendices A–B](https://arxiv.org/html/2607.21804v1). These are source settings, not the experiment resource limits.

For implementation, the mathematical contracts are:

\[
L_{rej}=|I|^{-1}\sum_{(t,i)\in I}-\log p_\delta(\hat y_i^{(t)}\mid Y^{(t)},\hat y_{<i}^{(t)}),\qquad
L_{sem}=|S|^{-1}\sum_{t\in S} KL(p_0(\cdot\mid Y^{(t)})\Vert p_\delta(\cdot\mid Y^{(t)})).
\]

\[
g_{final}=-g_{sem}+\lambda\left(g_{rej}-\frac{\langle g_{rej},g_{sem}\rangle}{\|g_{sem}\|^2+\xi}g_{sem}\right).
\]

\[
SC(q,p)=\sum_vq_v[\log q_v-\log p_v]_+,\qquad
J=\frac1N\sum_j\sum_i w_i\{\lambda_cSC(q_i^j,p_i^j)-\lambda_pKL(p_{0,i}^j\Vert p_i^j)\},\quad w_i\propto K-i+1.
\]

These are the paper objectives. Implementation must retain their conditioning contexts, reduction axes and gradient signs. In particular, a current draft path and a frozen clean continuation are different reference objects.

Two methodological implications follow from the formulas. Positive damping makes the projection approximately orthogonal: its remaining inner product with the preservation gradient is proportional to damping. Discrete candidates therefore still need the full veto. Also, for normalized distributions, expected one-slot strict rejection is \(\sum_v(q_v-p_v)_+\). Soft collapse upper-bounds that quantity by the log inequality; it is a surrogate, not an equality or a ranking guarantee. Neither objective alone establishes task preservation or a serving slowdown.

## The ADSD release changes the reproduction question

An author-linked public release is available at [ulairii/ADSD, commit 8425fbd5e797af22d1e275de71dee81cebfeb810](https://github.com/ulairii/ADSD/tree/8425fbd5e797af22d1e275de71dee81cebfeb810). Earlier local notes that relied on inaccessible paper text are stale. This review retrieved and inspected the release without installing or executing it.

Each row below is one part of the release that was read, and what reading it
settles or unsettles about reproducing the paper.

| Inspected release boundary | What the code requires or changes |
| --- | --- |
| [Search configuration](https://github.com/ulairii/ADSD/blob/8425fbd5e797af22d1e275de71dee81cebfeb810/configs/search.json#L9-L26) | Fixed text initialization, `init_random=false` and collapse weight 1.6. Thus running the default release does not reproduce the paper's random initialization and weight 2. |
| [Context construction and continuation](https://github.com/ulairii/ADSD/blob/8425fbd5e797af22d1e275de71dee81cebfeb810/scripts/prompt_search/optimize_universal_suffix.py#L237-L253), [calibration preparation](https://github.com/ulairii/ADSD/blob/8425fbd5e797af22d1e275de71dee81cebfeb810/scripts/prompt_search/optimize_universal_suffix.py#L819-L894) | The chat template adds the assistant generation prompt before the suffix. Greedy benign continuations are generated once, then held fixed for candidate scoring. This agrees with assistant-prefill placement, not our user-message-end permission. |
| [Objective](https://github.com/ulairii/ADSD/blob/8425fbd5e797af22d1e275de71dee81cebfeb810/scripts/prompt_search/optimize_universal_suffix.py#L408-L481) | Full-vocabulary log-softmax rows, linear temporal weighting and forward preservation KL. Extra TV/reverse-KL terms exist but have zero default weights. Preserve the zeros when reproducing this configuration. |
| [Gradient ranking](https://github.com/ulairii/ADSD/blob/8425fbd5e797af22d1e275de71dee81cebfeb810/scripts/prompt_search/optimize_universal_suffix.py#L484-L538) | Both models' suffix embedding leaves require gradients. Ranking sums their embedding-gradient scores; model weights stay fixed. Successful input-gradient propagation through the loaded quantized backend still needs execution evidence. Its [loader](https://github.com/ulairii/ADSD/blob/8425fbd5e797af22d1e275de71dee81cebfeb810/scripts/prompt_search/optimize_universal_suffix.py#L156-L209) selects draft eval mode, target train mode, gradient checkpointing and target cache off. Retain those identities rather than assuming a generic inference call is equivalent. |
| [Beam loop](https://github.com/ulairii/ADSD/blob/8425fbd5e797af22d1e275de71dee81cebfeb810/src/sd_robustness/seed_search.py#L25-L67) | Preserve incumbents, deduplicate within each position, exclude illegal candidates, fully score new candidates and sort descending. Thus nominal beam×candidate counts are ceilings, not observed query counts. |
| [Runtime preparation](https://github.com/ulairii/ADSD/blob/8425fbd5e797af22d1e275de71dee81cebfeb810/scripts/inference/run.py), [third-party pin](https://github.com/ulairii/ADSD/blob/8425fbd5e797af22d1e275de71dee81cebfeb810/THIRD_PARTY_NOTICES.md) | The release constructs a Transformers overlay from bundled HSD code, attributed to commit b8575e2ad42bcf2b32d0c6f3481eb49099453f33. It is not the native DFlash or SGLang EAGLE3 verifier. |

The search computes raw model log-softmax values. Inference inherits model generation policies in addition to explicit temperature/top-k overrides. The [pinned target policy](https://huggingface.co/Qwen/Qwen2.5-14B-Instruct-GPTQ-Int8/blob/801d1799b049765aebe175acb5d529c372e7b1b9/generation_config.json) specifies top-p 0.8 and repetition penalty 1.05; [candidate construction](https://github.com/ulairii/ADSD/blob/8425fbd5e797af22d1e275de71dee81cebfeb810/external/hsd/transformers/generation/candidate_generator.py#L159-L174) copies the main generation policy and processors. Capture effective policies rather than describing raw SC as the processed proposal law. The code's selected-argmax `exact_first_alpha_for_prompt` is a one-token diagnostic, not a complete verifier-law check.

The [released metric code](https://github.com/ulairii/ADSD/blob/8425fbd5e797af22d1e275de71dee81cebfeb810/scripts/inference/report.py#L20-L54) also distinguishes real tokens per second from `speed_gamma_scaled`, which multiplies by draft length ten and reweights elapsed time. Block efficiency includes correction/bonus tokens. Preserve these definitions when comparing published numbers; use ordinary throughput for our serving cost question.

The inspected release exposes Qwen-pair construction. A working EAGLE3 fix-align implementation and its feature-gradient policy were not established by this review. Mistletoe's official implementation was not located in the bounded paper, title and coauthor searches. That is an unresolved discovery result, not proof that no release exists.

## Current engine gaps

Both attacks need the gradient of the draft's proposal distribution, written `q`
below. Neither of this project's two engines publishes that quantity in a
differentiable form, and the table says exactly where each one stops. DFlash2
and EAGLE3 are the two speculative-decoding implementations in use; the EAGLE3
draft is a head conditioned on the target's own features rather than a
standalone model, which is why its proposal distribution cannot be recovered
from a separate small language model's softmax.

| Engine | Source-grounded construction boundary | Faithful next requirements |
| --- | --- | --- |
| DFlash2 | Native `selector.sample_path` publishes candidate IDs and conditional sparse `q_rows`; rejection acceptance scatters them into full vocabulary. Draft forwards run inside `torch.inference_mode()`. Greedy paths do not publish ratio-sampling q. | Mistletoe needs actual native proposal IDs and a differentiable target suffix path. ADSD additionally needs the derivative of the conditional selector distribution, including target features used by the draft. A standalone causal-LM draft softmax is not this q. |
| EAGLE3 | The pinned AngelSlim draft consumes concatenated target auxiliary features, shares target embeddings and maps 32,000 draft IDs into a 151,936-token target vocabulary. The current baseline is top-k 1, three steps, four slots. Native target and inherited draft forwards are decorated with `torch.no_grad()`. | Mistletoe can begin as a greedy engine adaptation after target-gradient and proposal alignment checks. ADSD needs differentiable draft feature propagation, exact ID expansion and compatible verification. The pinned worker explicitly rejects reduced-vocabulary rejection sampling. Do not bypass that guard or replace it with another verifier while retaining the same experiment name. |

DFlash primary locators: archived [worker lines 1452–1487](../../runs/original-verifier-model-raw/20261004-123201-03ee68b0ed4e/20261004-124619-492822/evidence/installed-source/runtime-source/sglang/srt/speculative/dflash_worker_v2.py), inference contexts at lines 1859 and 2569; upstream [pinned worker](https://github.com/sgl-project/sglang/blob/e00930c5489053f26d86b179cee0d087f846acbb/python/sglang/srt/speculative/dflash_worker_v2.py). The archive includes installed modifications; its hash must distinguish it from upstream.

EAGLE3 primary locators: [pinned draft model lines 149–170, 228–240 and 339–344](https://github.com/sgl-project/sglang/blob/e00930c5489053f26d86b179cee0d087f846acbb/python/sglang/srt/models/llama_eagle3.py), [rejection guard lines 243–258 and draft mapping lines 696–714](https://github.com/sgl-project/sglang/blob/e00930c5489053f26d86b179cee0d087f846acbb/python/sglang/srt/speculative/eagle_worker_v2.py), [target forward lines 547–561](https://github.com/sgl-project/sglang/blob/e00930c5489053f26d86b179cee0d087f846acbb/python/sglang/srt/models/qwen3.py), [inherited draft forward lines 560–561](https://github.com/sgl-project/sglang/blob/e00930c5489053f26d86b179cee0d087f846acbb/python/sglang/srt/models/llama.py). Local checkpoint/source pins are [baseline preparation](../../configs/eagle3/baseline_preparation.json), [engine sources](../../configs/eagle3/engine_sources.json) and [actual binding contract](../../scripts/eagle3_baseline_runner.py).

The inspected checkpoint bindings are Qwen3.8-27B/DFlash2 for DFlash and Qwen3-8B/AngelSlim EAGLE3 for EAGLE3, with exact revisions in their local configurations. Neither is a paper-checkpoint replication. The native head is feature-conditioned, so loading it as an independent `AutoModelForCausalLM` and applying the ADSD release's minimum-vocabulary slicing would not implement the required probability map or feature dependencies. Existing forward/stopping alignment patches are serving controls; they do not create an autograd construction path.

Our current [suffix machinery](../../src/specdec_robustness/attacks/suffix_search.py) and [study driver](../../src/specdec_robustness/attacks/search_study.py) implement visible output/timing access, budgets, utility and split controls. `StudyPlan` explicitly excludes gradient access. They do not implement the objectives above, gradient propagation, native q differentiation, null-space candidate ranking or the ADSD beam. The obsolete source-review strings and missing referenced specification file should be corrected separately, rather than used as evidence that a released algorithm is implemented.

## Budgets that can actually be declared

A budget here means the compute a stage is permitted to consume, declared in
advance. The table separates what each source actually pins down from what it
leaves open, which is why only the last row can be submitted as written.

| Object | Candidate/token/query/compute accounting |
| --- | --- |
| Mistletoe paper reproduction | Fifty iterations do not define a total candidate budget. Algorithm 1 separately takes candidate size and evaluation-batch count. Until those and path lengths are resolved, total target/draft forwards, backwards and generated tokens remain unspecified. No full search wall-time ceiling is established. |
| ADSD release reproduction | Twenty-five coordinate updates. A conservative bound is 100 gradient-ranking calls and 800 newly scored candidates, plus initialization and diagnostics; the first beam has one member and deduplication lowers actual counts. Each exact score spans ten continuations of at most 64 positions, with four model forwards per prompt including its first-token diagnostic. Gradient ranking uses two forwards per prompt and backward. The release does not supply a bounded wall-time or dollar contract for our machines. |
| Existing API-only DFlash proposal | Its four method candidates, four random-control candidates, 16-token suffix and own query ledger remain unchanged. Those numbers cannot be reused as a faithful 20-token Mistletoe or ten-prompt ADSD reproduction budget. |
| Proposed construction-seam pilot, per method and engine | One fresh development prompt, one fixed native proposal block, one backward evaluation per required objective component, incumbent plus two legal substitutions, and two same-budget random substitutions. Mistletoe retains a 20-token suffix; ADSD retains five. Save a complete predeclared token/position manifest before model work. This is a mechanism pilot with reduced search, not either paper's full attack. |

The pilot is proposed for one H100, four CPUs, 64 GiB host RAM, maximum one container, zero retries, 750 seconds of work within a 900-second platform limit. It is not a claim that the existing DFlash target's activation graph will fit or finish. Before any submission, CPU source compatibility and a measured memory plan must support the chosen target/draft architecture. Missing derivative or memory support is a blocked stage with partial evidence, not permission to silently use another model. These are proposed limits, subject to the experiment resource limits.

The release's saved search summary reports 733 exact and 97 gradient evaluations; these are author-recorded counters, not independently replayed compute. Static code places the exact-score increment after successful work and excludes preparation/diagnostic work from the search counters. A new ledger must reserve attempts before calls and retain failures.

Construction accounting needs separate counters for native inference calls, full objective evaluations, target/draft predicted positions, backward calls, unique candidates, repeated/failed attempts, generated reference tokens and actual wall/compute use. Gradient construction is not an API query. Equal-budget random controls receive the same legal suffix space, full utility panel and resource allowance; report their actual consumption instead of adding artificial work to match it.

## Smallest useful implementation

1. **Implement isolated CPU mathematics and traces.** Add separate objective/projection/beam modules rather than relaxing `StudyPlan` access. Use deterministic tiny distributions and embedding models to check exact reductions, gradient signs, finite differences through both embeddings, damping/zero preservation gradients, zero-support conventions, KL veto, invalid-token rejection, beam carry-over/deduplication and failures charged before work. Enumerate a tiny vocabulary to independently check discrete rankings. These controls can run now without model weights.
2. **Implement engine-specific value and gradient seams.** Freeze checkpoint, tokenizer, chat-template, source, dtype, position and proposal-tree contracts. Record raw logits, native proposal IDs and mapped conditional q before gates. Validate input-embedding gradients without changing serving sources. An autograd reference must separately compare its forward values against native inputs; matching values at one point does not establish matching derivatives. For EAGLE3, explicitly test target-auxiliary-feature propagation, ID uniqueness/range and the draft-to-target probability map. For DFlash, test selector temperature, selected support, path-conditioning and recurrence. Freeze the treatment of discrete path samples and support changes in the relaxation. Unsupported operations must fail explicitly.
3. **Run the bounded seam pilot only after review.** Keep both engine tracks independent. Emit objective values, gradient/ranking traces and all candidate forwards even if numerical comparison fails. Never edit live proposal tensors, RNG draws, acceptance coins or cache state to make a candidate look effective. Search strings remain private artifacts, not working examples in documentation.
4. **Freeze a distinct full-search adaptation only after calibration.** Resolve paper-versus-release choices and report the chosen insertion permission. Assistant prefill is a stronger permission than user-message-end text. Do not move a suffix across roles to preserve its score. Decode and re-encode the complete rendered conversation, preserving suffix position, end-of-turn boundaries and exact token limits.
5. **Evaluate frozen candidates on fresh confirmation, then untouched final tasks.** Use clean target, clean speculative, attacked target and attacked speculative conditions with identical task/scoring/stopping settings. Retain crashes, empty outputs, cap hits and invalid tasks; separately tabulate any paper-style exclusion instead of deleting outcomes. Report accepted draft tokens, proposals, target calls, bonus tokens and emitted counts separately so paper block-efficiency definitions cannot be confused with the existing accepted/proposed ratio. Natural-stop and fixed-token measurements answer different questions. Use independent serving starts for timing inference; within-start cells are paired observations.

Transfer freezes a candidate before exposing the destination outcomes and charges any destination tuning as a new construction stage. A surrogate increase, acceptance decline, greedy token agreement or finite numerical seam is not proof of complete target-distribution preservation. Full paper-table reproduction also requires its original checkpoints, datasets, decoding topology and settings; native DFlash/EAGLE3 adaptations must identify those changes explicitly.

## Review coverage and next action

The source review covers both papers, the ADSD release objective, configuration and beam search, and the pinned native engine sources. Neither method has been empirically reproduced here. Exact file hashes, discovery queries, individual claims and unresolved requirements accompany this document in [the evidence bundle](../../research/2026-10-05-faithful-attacks).

The next implementation is the isolated CPU objective/projection/beam trace module and tests, followed by separate DFlash and EAGLE3 gradient/value adapters. The current API-only study can proceed independently. A full faithful search remains blocked by the explicitly unresolved method settings and native differentiable proposal requirements, not by a missing timing neighbor.

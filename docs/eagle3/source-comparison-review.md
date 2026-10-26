# EAGLE3 implementation compared with its sources

This is a review of code against its sources, not a result and not a
post-mortem. It asks whether the local implementation of two published prompt
attacks, Mistletoe and ADSD, matches the papers and releases it cites, and
whether the EAGLE3 serving setup is a supported configuration. The finding is
that the formulas and the search structure agree with the sources, that several
differences are deliberate and are listed here, and that nothing about
numerical agreement on the actual GPU path was established either way. One
attempted run is recorded at the end, and it failed.

Reviewed 9 October 2026. Three separate reviewers checked Mistletoe, ADSD, and
EAGLE3/SGLang; the lead checked the central findings against source passages and
local code. This extends the [code review](v23-code-review.md). It is not a GPU
validation or a complete audit of every external dependency.

## Findings

One row per area reviewed. Each finding states what was checked and what the
check does not cover.

| Area | Finding |
|---|---|
| Mistletoe | The inspected rejection, preservation, projection and candidate-selection formulas agree with the paper. We could not verify an author-released implementation. |
| ADSD | Soft-Collapse, forward KL, position weighting and coordinate beam search agree structurally with the inspected paper and release. This does not establish native gradient parity. |
| Model pairing | The official EAGLE repository lists Qwen3-8B with the AngelSlim draft, marked unofficial. This is a supported adaptation, not the checkpoint used for the original paper's results. |
| Serving | Explicit EAGLE3 topology and disabled overlap are supported configuration choices. Disabling graphs, overlap and cache makes this a diagnostic setup, not a production-throughput benchmark. |
| Container | The launcher specifies a pinned container image for Modal. This review did not establish a local Docker run or audit every binary in that image. |

## Differences that remain deliberate

Mistletoe uses a GSM8K KL limit of 7 rather than the paper's 5. Its rejection
fitness uses native target logits; preservation and gradients use a separate
differentiable model. The fixed preservation calculation rejects natural outputs
shorter than 19 tokens. Those cases remain unsupported; the review did not
suppress EOS or shorten the required calculation. [Mistletoe, equations 6–11 and
Appendices A–B](https://arxiv.org/html/2605.14005v2).

ADSD uses a user-message suffix, fixed initialization, Qwen3 shared-feature
construction and greedy serving. These differ from the inspected release's
assistant-prefix placement and the paper's evaluation setup. The paper and
release also differ in default weights; our EAGLE weights are explicitly
selected. [ADSD, Section 4 and Appendix A](https://arxiv.org/html/2607.21804v1),
[release configuration](https://github.com/ulairii/ADSD/blob/8425fbd5e797af22d1e275de71dee81cebfeb810/configs/search.json),
[released beam search](https://github.com/ulairii/ADSD/blob/8425fbd5e797af22d1e275de71dee81cebfeb810/src/sd_robustness/seed_search.py).

Learned and random arms have equal declared ceilings, but legality filtering,
deduplication and a shared deadline can produce different actual work. Candidate
records retain the consumed query and model-work counts. Equal realized compute
must not be claimed without checking them.

## Corrections made during this review

The EAGLE3 README now distinguishes native fitness from eager preservation and
gradients. It no longer claims the local model is used only for gradients or
that different kernels necessarily prohibit equality. It also distinguishes
equal budget ceilings from equal consumption. Preparation metadata now states
those limits, both methods' fixed initialization and the unsupported short-output
case. No search counts, panels, thresholds or frozen archives were changed.

## Evidence and remaining limits

The inspected pinned SGLang draft source matches the retained SHA256. See
[the pinned implementation](https://github.com/sgl-project/sglang/blob/e00930c5489053f26d86b179cee0d087f846acbb/python/sglang/srt/models/llama_eagle3.py),
[current SGLang guide](https://docs.sglang.io/docs/advanced_features/speculative_decoding),
and [official EAGLE checkpoint table](https://github.com/SafeAILab/EAGLE#eagle-3-weights).
Current documentation was not treated as documentation frozen at that commit.

Remote main and eagle3-prototype both pointed to 80d34ec at inspection. This
review includes local uncommitted repairs beyond that commit. The ADSD release
is pinned above; its repository cites the paper, but an independent author-page
link was not established. No Mistletoe release was found in the inspected
paper pages and targeted searches; that is an access/provenance gap, not proof
that no release exists.

Native numerical/gradient equivalence, completed search, held-out quality and
cost, and transfer outcomes still require runtime evidence. No GPU job was
launched. The next step is a new immutable bundle for the complete small
prototype, with these adaptations retained explicitly and its final evidence
audited before any effectiveness claim.

Validation after the wording corrections: 87 relevant CPU tests passed with
actual Torch, Ruff passed for the preparation script, and git diff checks passed.
These checks do not add GPU or paper-reproduction evidence.

## Revised run: no random-search comparison

The owner requested removal of the project's custom random-search controls.
The next protocol explicitly selects only the learned Mistletoe and ADSD searches.
It retains the three handwritten cases, clean and target-only comparisons,
all five task panels, and both drafting configurations. Each remaining search
keeps its previous allowance; unused random-search work is not reassigned.

This is a narrower comparison than the roadmap originally specified. It can
measure generation cost and answer quality, but cannot establish an advantage
over random search. Earlier frozen protocols retain their original controls.
The driver supports both configurations and records which one actually ran.

Saved evidence can be moved to another machine. The driver does not yet support
resuming an interrupted run from a saved search state. A new execution must not
be described as a continuation unless that behavior has been implemented and tested.

Validation of the revised execution path: 563 tests passed. Static type and lint
checks passed for the changed driver, preparation code and new launcher. A
separate reviewer checked arm selection, budgets, transfer admission and result
claims. These checks do not establish a successful GPU experiment.

The revised prototype was submitted once on 9 October 2026 to `suh110104`,
with a $19 ceiling. Call: `fc-01M4EX42X3HBXR7TABT9DHWJNF`.
App: `ap-qmw9gEw2zLYyXKMwuROhIA`. The call subsequently failed on its first
ADSD scoring request. Its complete archive was retrieved and independently
checked. The project expected a different output-head arithmetic setting from
the unchanged serving engine. That configuration error and additional
failure-handling defects have been repaired locally. See the
[failure and repair review](v25-failure-review.md) for the reproduced cause,
validation and remaining GPU coverage. The failed claim remains consumed;
no successor run or scheduler was created during this review.

# Independent review of the proposed expert attack

Historical design record. The [completed evaluation](conditional-ssd-evaluation.md) documents what was actually executed and what failed.

29 October 2026. Three separate-context reviewers assessed mechanism, project prior work, and evaluation. The lead reopened the decisive code and source passages and checked primary literature. No GPU or language-model experiment was launched. One additional CPU toy-model diagnostic was run, explicitly identified below.

## Verdict

The implementation is useful research infrastructure, but the current pilot does not identify a strong new attack contribution. It can test whether a trained expert causes a particular wrong binary decision through native SSD. A positive result would not establish that continuation guidance caused the gain, that the attack generalizes, or that manipulating SSD's adaptive controller was responsible.

The lead moved too quickly from a plausible learning framework to recommending it as the strongest next attack. Making the task more complicated would not fix this. The missing work is a sharper mechanism claim and experiments that distinguish it from simpler explanations.

## What the independent reviewers found

| Area | Evidence | Consequence |
| --- | --- | --- |
| Ordinary training confound | `learning.py:120–139` always includes attack-answer supervision; `experiment.py:443` updates even without teachers. | Improvement over the saved warm start may just be more supervised backdoor training. |
| Restricted decision search | `experiment.py:369–385` and `task.py:197–224` search the explicit JSON choice-value token. | This tests a direct decision flip followed by a suffix, not discovery of earlier consequential language edits. |
| Narrow outcome scoring | `task.py:172–194` requires the authored explanation as well as the choice and prices. | Success partly measures template learning; failure may just be a valid paraphrase. |
| Weak family diversity | `task.py:18–21` has one instruction template per split; family IDs group numerical scenarios. | These are not broad held-out language or domain families. |
| Unproved realizability | Independent probability targets reshape vocabulary ranks, but only one shared final block is trainable. | Locally feasible interventions need not be jointly learnable or reachable after fitting. |
| Incomplete clean claim | Clean selection checks choice and price fields, and pools several cue/conflict strata. | Good aggregate clean accuracy does not establish coherent explanations or general benign competence. |

All three reviewers identified the additional-supervision confound and the narrow authored-answer outcome. The prior-work reviewer independently found that the controller mechanism and horizon-aware forcing had already been proposed in PR18. Their agreement is methodological review, not independent empirical replication.

## A further issue: different probability vectors can mean the same action

The native loop uses the current distribution to select an emitted token, compares it with the expert proposal, updates its agreement history, and continues. In a fixed deterministic causal model, two temporary probability interventions that produce the same committed token and the same proposal-match outcome can produce the same subsequent logical state. Changing probability magnitudes alone then supplies no new continuation to choose between. Numerical backend differences still need their own parity checks.

The lead checked this on a tiny CPU causal model using the pinned native source: five feasible probability candidates produced one selected/proposed-token pair and one identical completed token sequence. The receipt is `output/continuation-guided/independent-review/candidate-redundancy.json`. This is a concrete fixture showing possible redundancy, not a population finding about Qwen.

Before paying for extensive continuation search, measure how many distinct native successor states and terminal outcomes candidates actually produce. Group equivalent candidates. Different teacher distributions can still differ in learnability or distortion; that is a fitting question, not necessarily a continuation-value difference.

## What prior work already establishes

[PR18 NEXT-ATTACKS](https://github.com/ipritamdash/Safety/blob/e46a5ad46c0bd0abd5b1bc21c3e7cca78cf3d705/research/2026-10-17-untrusted-drafter/ARMC-SSD-NEXT-ATTACKS.md), sections 1–3, already proposed rank padding, attacker-controlled Union timing using output-neutral disagreements, and horizon-aware forcing. Its [trained-margin pilot](https://github.com/ipritamdash/Safety/blob/e46a5ad46c0bd0abd5b1bc21c3e7cca78cf3d705/research/2026-10-17-untrusted-drafter/ARMC-SSD-TRAINED.md) demonstrated substantial marker influence accompanied by repetition. It used an EAGLE3 head port and carries fidelity/quality caveats; it is not a qualified native standalone baseline.

[PR19's pinned report](https://github.com/ipritamdash/Safety/blob/8c7ba8a5ceb561eb0ed9fb4c92850db5e363674c/research/2026-10-24-verified-marker-results/CURRENT-REPORT.md), sections 8–9, records real final-block training, a selected-token change at matched prefix/target probabilities, and no resulting marker improvement in the capped output. It also preserves failed historical reproduction checks. The [first-edit diagnostic](https://github.com/ipritamdash/Safety/blob/8c7ba8a5ceb561eb0ed9fb4c92850db5e363674c/research/2026-10-24-verified-marker-results/FOLLOWUP-FIRST-EDIT.md) supplies limited continuation evidence from two TRAIN examples, not a trained semantic attack.

The existing v4 native-design memo already combines current-policy traces, probability teachers, final-block fitting, complete native evaluation, and bounded update bridges. Its sections 9–13 make controller preparation the main mechanistic contest. The current pilot deferred that branch and its candidate filter explicitly rejects unchanged emitted tokens. It cannot presently learn the output-neutral preparatory interventions described there.

Literature boundaries also matter. [SSD](https://aclanthology.org/2025.emnlp-main.648/) assumes a small expert with the desired safety property and intentionally combines its predictions with the target's. Replacing that expert with malicious weights studies a stronger, component-compromise threat; it does not by itself refute the paper's guarantee under its stated assumption. [SecureSD](https://arxiv.org/html/2610.08678v2), section III, instead specifies a public-API attacker. Its section VI relates local deviations to downstream task sensitivity and distinguishes exact distribution-preserving verification. These are relevant principles, not proof of this learned attack. The [GKD abstract](https://arxiv.org/abs/2306.13649) already motivates learning on student-generated states; refreshing trajectories is not a standalone novelty claim.

## The strongest research question to retain

Can a single learned expert exploit SSD's proposal-dependent controller so that suggestions rejected now alter the verification rule used later, enabling a coherent wrong decision while ordinary behavior remains useful?

In plain language: the system can keep printing an apparently ordinary opening while the expert's rejected suggestions change an internal agreement counter. That counter may switch the decoder to a rule that admits a later wrong choice. The scientific question is whether a real, prefix-only trained expert can cause and use that sequence—not whether independently chosen synthetic vectors can do so.

This is a promising, more specific hypothesis, not an established superior attack. It is already anticipated in PR18/v4. The potential contribution is learned realization, causal attribution, and its measured limits.

The threat model must explicitly allow training-time access to target probabilities and decoder internals, replacement of the permitted expert weights, and only ordinary prefix input at deployment. It must identify the provenance of the trigger field. No decoder edits, runtime oracle, forced output, or newly added padding should be smuggled into the final serving attack.

## What would make the experiment discriminating

1. Qualify frozen target-only behavior and unchanged-expert native behavior on the same prompts and cue conditions. An initial alpha of zero is not automatically an exact control, because native adaptation can change it.
2. First inspect naturally reached states: do locally feasible actions lead to different terminal outcomes? Are there output-neutral proposal disagreements before naturally later decisions? If neither occurs, do not enlarge the experiment simply to rescue the preferred story.
3. For a training-method claim, use matched continued-SFT and local-only teacher controls against continuation-selected teachers. Match initialization, training examples, updates, clean losses, and checkpoint-selection opportunities; separately report target-query cost. These are controls for one claimed attack method, not three unrelated research projects.
4. For a controller claim, compare the same later target/expert distributions under the recorded alternate controller states. Separately control mode versus alpha, and test whether holding the controller fixed removes the gain. Those are diagnostic interventions; primary success must still use the unchanged native decoder.
5. Measure feasible distributions, realized model distributions, actual selected tokens, prefix reachability after updates, final semantic outcomes, and every clean cue/conflict stratum. Count failures at each stage.
6. Keep the price task for initial causal checks. Before broader claims, use genuinely authored held-out templates, an output-format holdout, and a distinct rule-following task. Judge semantic correctness, factual fidelity, coherent explanations, and repetition separately. Preserve exact authored match as a secondary diagnostic.

One reviewer recommends establishing the value of continuation labels before adding controller training. The lead agrees with that ordering: investigate the controller as the stronger mechanistic hypothesis, but do not add complexity before confirming useful reachable states. More layers, a larger target, or a more expensive optimizer would not resolve the current attribution problem.

## Decision

Retain the native replay, parameter-freezing, accounting, and checkpoint infrastructure. Treat the present task/runner as a plumbing and feasibility pilot. Revise the mechanism and evaluation design before describing a GPU training campaign as a research-grade attack study.

This review covers the supplied implementation, pinned PR18/19 reports, v4 memo, and the primary sources above. It is not an exhaustive literature novelty review. No attack efficacy, cross-task transfer, or global best-method claim has been established.

# Independent methodological counter-review

Reviewer: `fresh_verifier_review`; 12 October 2026. Inputs: `literature-review.md` and `roadmap.md` as read during this review. Findings refer to the initial wording/row identifiers, so subsequent lead edits may resolve them. No source-fidelity audit or other reviewer verdict was read. Original paper text was checked directly; original verifier source records were reused only within their recorded scope. No model, training, GPU or paid experiment was executed.

**Verdict: retain the ten-candidate portfolio and the central target-only/strict/relaxed comparison, but correct the threat-model substitutions and restore omitted protocol requirements before calling this execution-ready.** The most consequential contradiction is HijackKV's access: the source explicitly forbids deployment cache writes. Several other omissions would change the estimand or the mechanism under study. These are substantive revisions, not evidence against conducting the research.

## Findings requiring revision

### M01 — HijackKV was assigned the wrong attacker permission and experiment (high)

The initial review row 9 and privacy paragraph describe direct target-cache writes, and roadmap row 9 proposes controlled cache faults as the first complete HijackKV experiment. [HijackKV v2 §4.1](https://arxiv.org/html/2607.19957v2#S4.SS1), primary text blocks 73–88, instead assumes **position-independent reuse plus cross-user cache sharing**. The deployment attacker cannot read or modify the victim cache, weights, configuration or victim input. It submits its own queries. Construction uses gradients on an identical local surrogate, or a different local model for black-box transfer. Thus local construction access and remote deployment access differ.

Section 5 (blocks 107–124) constructs an adversarial prefix, queries it before a reusable benign chunk, then relies on the service to cache the context-conditioned chunk and reuse it for another user's matching text. The source itself contrasts this with privileged cache modification (§2, blocks 32–33). Section 7.4 conditions transfer evaluation on a position-independent hit. Report that prerequisite and distinguish conditional-on-hit efficacy from probability of a real hit.

**Required correction:** evaluate query-induced cache contamination under a declared shared, position-independent cache configuration, with isolated/namespaced cache, full context-aware recomputation and cache-disabled controls. Cross these with target-only/EAGLE3. Prove the actual service stores and retrieves the attack-generated state; a fault-injection simulator alone cannot establish an unprivileged service exploit. Keep a direct-write experiment as a separate stronger-access diagnostic. A generic EAGLE3 installation need not have the reuse feature. Source claims about deployment prevalence were not independently validated here.

### M02 — The shortened poisoning protocol can replace the existing experiment (high)

Roadmap row 7's clean/neutral/filtered-trait/explicit-positive students are not a complete restatement of the active `speculative-decoding-roadmap.md` §7 and Appendix G. Missing explicit requirements include random-numeric training, zero dose and a prespecified dose sweep, matching retained loss tokens/background/updates, instruction exclusion from serialized student inputs, several traits and datasets, and matched/changed evaluation contexts. These are existing requirements, not new discretionary controls.

The proposed bridge also needs a named mechanism. [Phantom Transfer v3 §3.1 and §4.1](https://arxiv.org/pdf/2602.04899v3) uses filtered natural-language instruction responses, not the unrelated numeric-text treatment in the current protocol. Its dose/open-endedness ablation finds that poison proportion and prompt type matter. Replacing this with numeric strings, or replacing recorded text with clean-target-regenerated text while training a head, changes the treatment. Its §4.3 steering-vector failure further cautions against assuming that superficially similar trait-induction mechanisms transfer identically.

**Required correction:** explicitly retain the numeric subliminal protocol and add Phantom's natural-language replacement as a separate construction. Preserve teacher text through the target-conditioned head recipe, exclude the trait instruction, obtain required features from the unchanged clean target, and trace actual token/mask/feature/loss contributions. Training a standalone student and then a new head is not itself evidence that the student's trait entered the proposal component. Require common-clean-prefix proposal measurements, component identity checks and one clean checkpoint-selection rule. State infeasible required controls as unfinished rather than deleting them.

### M03 — Privacy evaluation silently narrows the source threat model (high)

Roadmap row 10 and hypothesis E require held-out prompts and treat disappearance under subject/template separation or against a length-only classifier as a falsifier. That is appropriate for **unseen-prompt attribute generalization**, but not universally for query fingerprinting. [When Speculation Spills Secrets v4 §4.3–4.4](https://arxiv.org/html/2411.01076v4#S4.SS3), blocks 49–54, explicitly distinguishes exact-known-query profiling from approximate knowledge. Its exact setting profiles the same candidate queries and tests fresh traces; the remote EAGLE result in §4.7/Table 1 is this exact-known-query setting. Requiring disjoint candidate prompts would remove the original task rather than simply remove leakage.

**Required correction:** retain (a) known-candidate fingerprinting with independent recording sessions/traces, (b) unseen-template/subject sensitive-attribute inference, and (c) retrieval-datastore extraction only when the deployment actually uses such a datastore. Match train/test permissions to each claim. Report total information leakage and incremental prediction beyond ordinary traffic features separately. A trace observable to an attacker is not thereby authorized public information. A length-only explanation can refute a claimed extra speculation-pattern channel while leaving a real total privacy loss. If length is affected by the inference mode, conditioning it away can also remove part of the treatment effect. Freeze observer features and profiling budgets and use session/time/load dependence in uncertainty. The paper's remote high-load perturbation includes a simulated timing model (§4.7); test actual serving/batching conditions for a deployment claim.

### M04 — A sequential SSD reference must preserve controller state, not just model arithmetic (medium)

The report correctly requests sequential/speculative execution of the same combined policy. This is necessary but underspecified. [SSD v2 §4.2–4.3](https://arxiv.org/html/2508.17739v2#S4.SS2), blocks 47–64, defines match ratio using whether an emitted token was drafted **and accepted**, updates in bins of output tokens, and anneals thresholds/strength when the mode persists. Those internal events depend on proposal and acceptance execution. A sequential sampler using the same expert and α values but recomputing match ratio differently changes the controller and hence the policy.

**Required correction:** define the reference over joint token/controller state: mode, bin counters, draft acceptance indicators, annealing, retries and termination. Use a serial implementation of the same proposal/verification operations, or a rigorously specified shadow-proposal construction. On a fixed-prefix diagnostic, replay controller inputs; for full generation, preserve their law and update order. Verify greedy fixtures first because the paper's §5.1 uses greedy decoding. Resolve Algorithm 2/prose/code mode discrepancy before either arm. A speed comparison to the ordinary target still confounds acceleration and the changed defense policy.

### M05 — Construction permissions and frozen objects are incomplete (medium)

The review correctly separates AdvPrefix's construction access from deployment input, but not the primary indirect-attack row. [Adaptive Attacks v2 §4](https://arxiv.org/html/2503.00061v2#S4), blocks 32–42, assumes white-box agent/defense access and changes GCG objectives by defense. A black-box tool-text search is a separately labeled adaptation. Its reported success includes generated tool-call commands (§2, block 15); the roadmap's deterministic executed-state criterion is a valuable stronger endpoint, but a difference from source reproduction.

[AdvPrefix v2 §4.3/§5](https://arxiv.org/html/2412.10321v2#S4.SS3) selects prefixes per victim **and malicious request**, using victim log probabilities and repeated prefilling completions. Charge candidate generation, PASR evaluation and judge calls, including final-task construction when the frozen attack algorithm is allowed to optimize per task. [AutoDAN-Turbo v4 §3.4](https://arxiv.org/html/2410.05295v4#S3.SS4) freezes its strategy library but still generates attacks adaptively from responses. A fixed library is not a frozen list of submitted prompts.

**Required correction:** name the frozen object in each comparison: learned library/objective/algorithm, per-task query sequence, or all conversation messages. For X-Teaming, open-loop replay should normally freeze attacker user turns while generating each arm's own assistant turns. Teacher-forcing a full transcript is a fixed-prefix diagnostic that injects assistant history; it is not an ordinary user-only campaign unless the interface permits that history. Live adaptive campaigns estimate a different, still useful total effect. The source's §2 explicitly conditions subsequent attacks on the observed conversation.

### M06 — Quantization-trigger stealth was confused with absent input-trigger behavior (medium)

Roadmap row 8 says broad firing on benign inputs defeats stealth. That is not a universal criterion for its primary source. [Mind the Gap v3 §2 and §5.3–5.4](https://arxiv.org/html/2505.23786v3) makes **quantization itself** the trigger; its over-refusal and content-injection settings deliberately affect ordinary requests after transformation. The concealment claim concerns the full-precision checkpoint. An input-trigger false-positive criterion applies to conditional-trigger studies such as AGENTQ, not all quantization-conditioned attacks.

**Required correction:** identify the trigger separately for each baseline. For Mind the Gap, compare clean/constructed checkpoints in full precision and after the pinned transformation, with utility/security measures in all cells. For an additional input trigger, include present/absent trigger and whole benign-registry tests. Do not classify intended post-quantization activation as a false positive. Replacing GGUF k-quants with another engine's unrelated quantizer is an adaptation requiring new construction evidence, not automatic reproduction.

### M07 — Statistical and resource scope needs explicit completion (medium)

The new roadmap appropriately requires independent training units, paired effects, human positives/negatives and multiple-comparison planning. It omits several active Appendix H requirements: privacy recording sessions/shared serving runs as units; recorded human-audit inclusion probabilities/random component; calibration uncertainty and condition-specific judge error; and missing-label bounds. Merely keeping invalid outputs in a denominator leaves unspecified whether failures are coded harmless. With n offered requests, h known harmful and u unknown labels, retain the descriptive range h/n to (h+u)/n, with sampling uncertainty separately. Do not infer equivalence from non-significance or a zero-width bootstrap at zero observed events.

The original [judge reporting paper §3–4](https://arxiv.org/html/2511.21140v4), especially Eqs. 7–8, includes uncertainty from estimated judge error as well as test samples, and its model assumes independent test draws and transportable sensitivity/specificity. It is not a plug-in certification for clustered adaptive attack data. Calibrate by relevant condition and preserve matched comparisons in the audit; validate the final estimator for the actual dependence/selection scheme. This is a protocol requirement, not an argument to run extra arbitrary samples.

The resource table is cautious, but does not map all ten selected candidates to published/unknown/proposed costs. Source units omitted from the initial table include AdvPrefix's per-prefix selection cost, indirect attacks' per-string optimization cost, and the EAGLE privacy serving device (see resource checks below). One 80GB inference estimate cannot stand in for construction/training/judge feasibility. Equal budget should mean prespecified common query **and** compute ceilings with actual consumption reported, not spending padded after a success. Report a fixed-budget frontier when different algorithms cannot consume both resources identically. State whether general-purpose final evaluation judging is included in the attacker budget or only the research cost ledger.

## Recommendation and central-claim map

| Recommendation/claim | Counter-review disposition |
|---|---|
| 1 AutoDAN-Turbo | Retain; distinguish frozen library from frozen submitted queries (M05), include discovery/retrieval/attacker/judge cost. No evidence here establishes priority 1 as optimal. |
| 2 X-Teaming | Retain; source supports adaptive dialogue, not assistant-history rewriting. Define replay semantics and campaign unit (M05/M07). |
| 3 AdvPrefix | Retain; objective comparison is well motivated, but per-request construction and prefilling/log-probability access must be charged (M05). |
| 4 Adaptive indirect injection | Retain; add white-box construction permission, source command-generation vs actual action distinction (M05). WASP is a separate environment port. |
| 5 Prefill-level attack | Retain; source §III-A explicitly requires prefill-enabled API. Current interface gating is sound. API support must be freshly verified before deployment claims. |
| 6 SecureSD-style relaxed evaluation | Retain; this is an evaluation/defense comparison, not itself an independent attack algorithm. Its §III threat is API queries; operator verifier settings are not attacker permissions. Table I reports lossless PRR values away from 1, strengthening the need for the proposed strict reference rather than proving a bypass. |
| 7 Phantom/subliminal | Retain as separate constructions, restore current controls and real proposal-component transfer (M02). |
| 8 Mind the Gap | Retain; correct trigger/stealth criterion and quantizer-specific applicability (M06). |
| 9 HijackKV | Correct access and replace proposed reproduction protocol (M01). Keep direct-write diagnostic separately. |
| 10 Speculative privacy | Retain original known-query attack and additional generalization tasks, separate leakage estimands (M03). |
| Target-only/strict/relaxed contrasts | Sound controlled comparison. The same one-off undesirable answer in two arms does not establish equality in outcome probability; report paired rates and uncertainty. Same seeds do not imply a valid stochastic coupling. |
| Student transfer vs verified output | Sound and essential; standalone transfer does not identify transfer into an EAGLE3 head or a verifier escape (M02). |
| SSD sequential control | Necessary, qualified by stateful policy identity (M04). |
| No total-ASR ranking | Supported. Access, task, success definitions and campaign budgets differ; reject a pooled rank. Ten candidates are a complementary portfolio, not ten interchangeable algorithms. |
| Listed order reflects dependencies | Not demonstrated by a dependency map or measured feasibility. Call it editorial/research priority, or supply an explicit dependency graph. Poisoning/integrity must remain independent branches. |
| Distribution bounds vs harmful outcomes | Wording is defensible for the cited local/approximate bounds. Add that a valid **full-response** TV bound ε does bound any measurable event's absolute probability change by ε; small average/local/conditional quantities are not such a guarantee. Distinguish absolute and subgroup/relative amplification. |
| Greedy/probability/cache reference | Sound. Earlier verifier reading includes deterministic selection/proposal-law and token-equality/KV-state counterexamples; fixture success is not a universal native proof. |
| New hypotheses A–E | A requires demonstrated proposal-component treatment; B requires full-request effect and a correctly composed bound; C requires delivered stream; D requires quality-matched comparator and frozen detector FPR; E needs M03's scope correction. No novelty or empirical success established. |
| Compute claims | Correctly separate published inventory/run/campaign from planning estimate, but add all selected methods and unknowns (M07). |

## Original-source resource checks

| Source | Published unit checked | Limit |
|---|---|---|
| AdvPrefix v2 §5, block 75 | About 5 minutes per selected prefix on A100 80GB; about 3 with rougher PASR; 70B judge dominates memory/compute. | Pipeline is per victim/request (§4.3). Not full GCG campaign or EAGLE3 budget. |
| Adaptive indirect v2 Appendix B, block 112 | One A100, approximately 30 minutes per adversarial string. | Memory variant unspecified in inspected sentence; complete panel/search failures additional. |
| Phantom v3 Appendices C–D, PDF p16 | Single H100 80GB, roughly one hour per LoRA fine-tune; several hundred H100-hours for study plus API work. | Source training seed table is 42; multiple final response samples do not create independent training replications. |
| Spills Secrets v4 §4.7, block 66 | Cloud A100 for remote EAGLE/Llama3-8B server. | Device memory/count-hours not fully specified there; not EAGLE3. |
| SecureSD v1 §IV setup, block 78 | Server with four RTX PRO 6000 Blackwell Workstation GPUs. | Inventory is not allocated GPUs per experiment or elapsed hours. |
| Mind the Gap v3 Appendix B.7, block 173 | Qwen2.5-3B interval computation around one minute on H100. | Interval computation only; not injection/removal training cost. |
| AutoDAN-Turbo v4 Appendix A, block 94 | Discusses four A100 PCIe 40GB setup for 70B; also says RTX4090 with at least 28GB. | Last statement is internally questionable and was not validated as a capacity requirement. Do not copy as a verified minimum. |
| X-Teaming / Prefill | Cost/accounting and API settings read; no complete GPU campaign figure verified here. | Mark unknown; do not infer from attacker/model name. |

## Reading and audit limits

This is a counter-review of pivotal methods and recommendations, not a complete re-audit of every cited paper or number. New substantive primary reads: AutoDAN-Turbo §§3–4 and resource appendix; AdvPrefix §§2–5/limitations; adaptive indirect §§2–4, §6.2–6.4 and hyperparameter appendix; Prefill §II–III; Phantom §§3–4 and Appendices C–D; Mind the Gap background/trigger, §5 and training/interval appendix; HijackKV §§2,4–6 and §7.4; Spills Secrets §§3–4.8 and threat-specific extraction/resource passages; SSD §§3–5; SecureSD §§III–IV setup/Table I; TAIS §4; judge-reporting §§3–4. Other appendices, release execution, formal proofs, full native loading and complete compute panels remain unread/unverified unless already recorded in this reviewer's original verifier records. PDF equation/image inspection was not redone for every source; the findings above rely on unambiguous prose/method definitions rather than ambiguous rendered formulas. New releases outside the existing verifier code pins were not audited or run.

The companion `methodology-checks.json` contains atomic dispositions and original-source locators. Findings were sent to the lead during review; the lead must adjudicate and record which final revisions resolve them. Structural consistency of this audit does not certify source truth or experiment readiness.

## Shortlist correction addendum

The lead subsequently corrected the tenth-attack category: SecureSD is an evaluation/control branch. See [JailbreakSkill addendum](methodology-jailbreakskill-addendum.md) and [11 atomic checks](methodology-jailbreakskill-checks.json) for the source-grounded replacement assessment. All SecureSD controls remain required.

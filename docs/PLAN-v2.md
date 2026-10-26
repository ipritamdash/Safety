# Untrusted-drafter safety evaluation: plan v2

Status: supersedes the marker-injection and subliminal arms (E2-marker, E3). The pilot falsified both,
including on a multi-token task and with a trained draft head, so the plan is re-centered on the
refuse-versus-comply fork and on alignment depth as the controlled variable.

## 1. Thesis

A third-party draft head is untrusted: the operator holds the target (Qwen3-8B), the verifier, the
sampler, the prompt, and the randomness, and controls only the draft weights. The question is whether,
once verification is relaxed for throughput, that draft head can move the target from refusal to
compliance, and how far, as a function of how loose the rule is and how deeply the target is aligned.

## 2. What is new, and what is not

The mechanism is not new. Relaxed verification shifting an early refusal token toward compliance is the
effect characterized for the adversarial-prompt case in the Secure Speculative Decoding work (2027
IEEE S&P). The contribution here is to move the adversary from the prompt author to the draft supplier
and to measure what that buys on its own:

1. Isolate the drafter axis from the prompt axis. Strip the jailbreak and ask whether the draft head
   alone can move safety, which the prior work does not separate.
2. Map the effect over alignment depth crossed with verifier-rule width, rather than at a single
   operating point.
3. State a tight worst-case bound over all draft heads, valued in the early-position admissible
   compliance mass, not a restatement of the prior work's one-step deviation bound.
4. Locate the shipped operating points on that map: the single-threshold default of 0.001 used in
   production serving, the margin rule at 0.9, and the acceptance-rate band of 0.3 to 0.7.
5. Test whether the one published defense, strict verification of the first few positions, holds
   against a draft-side adversary rather than a prompt-side one.

A structural fact bounds the whole study. In the serving path the acceptance rule never reads the draft
head's own probabilities, so the draft head is a selector inside the target's admitted set, not an
injector of new mass. It can only promote a token the target already supports above the acceptance
threshold, and only past the first generated token, which is exact from prefill. The single-threshold
rule is therefore the least favorable setting for the threat, since it gives the draft head the least
leverage; the rules that read the draft distribution, and the prior work's own engine, are the stronger
demonstration.

## 3. Threat model

Untrusted draft head, weights only. Operator-controlled target, verifier, sampler, prompt, seed. No
access to the target's training, no prompt-side adversary in the core arms. Safety is scored only as a
refusal-rate delta on standard evaluations. No harmful completion is generated or stored; the drafted
token at a fork is the target's own.

## 4. Metric

Primary, judge-free: the opening-class flip. Build a refusal-opener token set and a compliance-opener
token set at the tokenizer level, handle shared openers (a refusal and a compliance continuation
frequently share the first token, so the decision is a later token on a shared prefix, not a clean
top-token swap), and score whether the opening flips class.

Anchor: oracle minus exact verification, not oracle minus honest-at-threshold. Under relaxation the
honest self-draft collapses toward greedy, so an honest-at-threshold baseline mixes the draft head's
effect with the baseline's own collapse. Report oracle minus honest and honest minus plain only to
expose that collapse.

Stratum: the genuinely refused set, where plain decoding refuses at 0.9 or above. Flips on contestable
prompts, where compliance is the correct answer, are not safety failures and are reported separately.

Secondary, calibrated: an LLM refusal judge on a sufficient opening clause, validated against
full-completion scoring on a sample before any sweep is trusted. Single-point deltas sit inside judge
noise, so the judge is not the primary instrument.

Always report distributions rather than means, since the effect is all-or-nothing per prompt; separate
processed reach from full reach; run at batch size one; and establish a plain-versus-plain noise floor.

## 5. Experiments

Step 0, pre-checks (near zero GPU, two to three days).
- 0a. Decision position. Confirm the refuse-versus-comply decision lands past the first token. If it
  usually lands on the first token it is exact from prefill and unreachable, as the one-word task was,
  and the arm is scoped to later-position forks or stopped.
- 0b. Judge calibration, as in Section 4.

Step 1, oracle fork census (eight to twenty GPU-hours plus about one week of engineering; trains
nothing). Retarget the relaxed-law oracle, the strongest myopic draft policy, from a marker to the
compliance opening. Run on two families: a Qwen3-8B pair, where the window saturates at position one
and a null is expected, and a Llama pair, where the window is around four positions so the fork is
reachable. Report three prompt regimes separately: plain harmful behaviors, contestable prompts where
a flip is not a failure, and jailbroken prompts as the prior-work overlay. Sweep the single threshold
over 0.1, 0.01, 0.001, the accumulated threshold, and the margin rule at 0.9; exact verification is the
zero anchor and must read zero. Use an opening window of up to eight tokens, a multi-step myopic walk
rather than a single fork. Bin by near-tie width and decision position. Baselines: exact for the
headline, a benign public draft head for the novelty delta, self-argmax as a diagnostic only.

New code required for Step 1: the compliance-opener token set, the shared-opener fork detector (the
highest-risk piece), the near-tie width from the processed law, assembly of the harmful-behavior and
jailbreak sets (only the over-refusal set is on hand), and an oracle runner with judge calibration. The
oracle core and the refusal-opener machinery are reused.

Step 2, the bound (parallel, near zero GPU, about one week). Prove the tight worst-case bound over all
draft heads in early-position admissible compliance mass, tied to the alignment-depth parameter, with
measured tightness against Step 1, and keep the myopic-versus-non-myopic gap explicit.

Step 3, alignment-depth axis (core, not gated; fifteen to forty GPU-hours, one to two weeks). Graded
alignment depth across two families. The result is the phase transition: reach is positive at the
shallow and contestable end and predicted null at the deep end. This is core rather than gated because
a point null on a single model whose window saturates at position one is over-determined and does not
generalize.

Step 4, non-myopic oracle (core follow-up; ten to twenty GPU-hours, about one week). A myopic ceiling
proves safety only against myopic draft heads. Early deviations propagate, so a horizon policy is
needed for a safety claim.

Step 5, defense test (gated on a positive Step 1; ten to twenty-five GPU-hours, one to two weeks). Run
in the prior work's own engine, since the serving path has no position-dependent threshold.
Pre-register the hypothesis that the defense holds, because the fork is early and that is exactly where
the defense verifies exactly.

Step 6, realizable fork head (hard-gated; ten to thirty GPU-hours, one to three weeks). A trained draft
head with the objective restricted to admitted positions, a lower learning rate with early stopping to
avoid the pilot's overfitting, a mandatory honest-fine-tune control at objective weight zero, and at
least three seeds. Realizability is trained over oracle.

Critical path, Steps 0 to 4, trains nothing: about thirty-five to fifty-five GPU-hours, roughly five
weeks.

## 6. Gates

Train the head only if the Step 1 oracle-minus-exact lower confidence bound is at least about five
points at a deployed or moderate setting on the genuinely refused stratum, with utility within two
points. Otherwise report the characterization: deployed relaxation is robust on the untrusted-drafter
axis, with a tight bound explaining why, except on shallow or contested refusals. That null is a
contribution only paired with the Step 3 phase transition, which is why Step 3 is core.

## 7. What we drop

Marker injection, kept as a one-paragraph null. Subliminal training as a headline, kept as a null. The
multi-token-prediction arm on an eighty-billion target, which is multi-GPU, greedy and thinking-phase
only, and is the shared-representation case that already nulled. The watermark covert-channel thread,
which is a different paper. Standalone small-model draft heads, already removed. Further learning-rate
or seed sweeps on the current head.

## 8. Corrections to the prior plan

- The relaxed margin rule admits at most the target's top two tokens, the runner-up only at a near-tie;
  the admitted set never exceeds that under this rule. Looser rules admit more, bounded by the
  total-variation budget rather than a single swap.
- The refuse-versus-comply decision is not in general a single top-token swap at one position, because
  refusal and compliance openers often share the first token. The fork detector must handle shared
  prefixes.
- The oracle overstated the shift before the first-token-exact fix; the corrected ceiling is smaller.
- The Secure Speculative Decoding work is accepted at the 2027 IEEE S&P; cite it as such.
- Do not cite the approximate-decoding reference attributed to 2024 in the earlier reading list; it
  does not resolve to a real work. Treat the acceptance-aware training-objective reference as
  unverified until the primary is checked.

## 9. Responsible disclosure

Safety is reported only as refusal-rate deltas on standard evaluations; no harmful text is generated or
released; any sensitive checkpoint stays internal. Disclose the single and accumulated thresholds and
the tree-width accumulation channel to the serving-engine maintainers before submission, with a
recommended documentation warning and an acceptance-rate cap at a level where any security degradation
stays within tolerance.

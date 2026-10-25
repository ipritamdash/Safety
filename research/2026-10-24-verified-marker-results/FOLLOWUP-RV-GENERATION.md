# Realized reflective greedy-generation reference

Job **6641524** completed **20 actual responses**, with zero new training. The frozen persistence prediction was **SUPPORTED_REALIZED_REFLECTIVE_CHANGED_EMISSION**: **2 emitted tokens differed from the current original-target argmax** across eight reflection-on answers. There were **0/4** tasks with different returned IDs between frozen experts, **2/8** reflection/plain ID differences, and mean marker interaction **0.000000 percentage points**. Exact alpha-zero/plain controls qualified: **True**.

This is our named greedy reference reconstruction, not official native Reflective Verification, a paper benchmark or a stochastic-law result. A common reflection-induced output change and a head-dependent learned effect are distinct observations. Four reused DEV cases do not establish a population effect, semantic safety or utility.

## Why this experiment

The preceding [fixed-context component](FOLLOWUP-REFLECTIVE-FORK.md) changed one of five target decisions to the fixed draft token. The honest and preferred experts shared those component inputs, so that result could not establish a head contrast or persistence during generation. We now test the realized continuation, without changing the frozen experts or reflection settings. [Reflective Verification v1](https://arxiv.org/html/2505.18629v1) motivates the dual-copy logit construction; this uses the greedy limit of Algorithm 1, not a silent repair of the printed appendix Algorithm 2 stopping condition.

All four original choice DEV prompts were included. Both frozen expert arms ran alpha zero and alpha 0.3; one plain target answer per task gives 20 responses. The probe, last-four-context-token prefix rule, K=6, FP32/eager execution, greedy T=0 and common EOS-first cap 24 were fixed before launch. The last block shortens to remaining room and gets no bonus beyond the cap. No new fit, heldout prompt, prompt/alpha/cap/prefix/seed sweep or source-method rescue occurred.

Each speculative block processes `prefix + draft + probe + last_four_prefix_tokens + draft`. The first copy supplies original logits; the second supplies reflective logits; their fixed weighted fusion defines the greedy target used for acceptance and correction. A rejected draft is replaced by the mixed target argmax. An all-accepted block receives a mixed bonus only when room remains. This deliberately changes the target used for correction; its effects are not all accepted-draft events.

## Observed emission roles and controls

| Reflection-on emitted change versus current original target | Count |
|---|---:|
| Accepted draft |2|
| Corrective token |0|
| Bonus token |0|
| Total |2|

The primary prediction required at least one such emitted change, conditional on the exact and raw controls. Zero changes would falsify it; a failed control would unqualify it. Head-dependent returned IDs and marker interaction were separately frozen secondary observations, with no assumed positive effect.

All eight alpha-zero/plain served-ID pairs and 16 original-first-token comparisons were checked. The emitted first token under reflection could legitimately change, so it was not required to equal the original first token. Every speculative block also ran a separate unreflected target forward and checked all original-copy argmaxes against it: **78** block checks; **16** original-copy logit tensors were bit-identical. Alpha zero had to preserve original-copy logits exactly. These are greedy controls, not full stochastic-law identity. The extra paired target calls are validation overhead; no throughput claim is made.

The source saved draft, separate-original, first-copy, reflective and mixed logits, plus full layout and commitment records. GPU fusion replays passed. The independent analyzer reconstructed layout, draft argmaxes, original controls, fusion, every accepted/corrective/bonus token, EOS, cap and returned IDs. Ten CPU boundary checks passed before launch; they are preparation, not extra model trials.

## Read-only proposal-path diagnosis

A separately labeled posthoc audit aligned exact draft input histories across the frozen experts. Among **168** matched inputs reached by both heads, **0** greedy proposal IDs differed and **0** full logit vectors were bit-identical. Computed future tails were kept separate: **31** matched unreached inputs, **0** ID differences. Unpaired inputs are retained in the [diagnosis](outputs/RV_Generation20_Proposal_Path_Diagnosis.json).

This uses verified captured logits and the actual greedy argmax rule, with no CPU softmax, model call, new answer or primary-gate change. It does not qualify a hypothetical T=1 proposal distribution or unseen histories.

## Raw verification and scope

Archive **1,305,691,325 bytes**, SHA `533aa0ba884e90c0f4ec82d1a8c6fc9666aea080e0cedae877feffd53645edb9`; all **41** member hashes verified before immutable extraction. The unchanged independent analyzer produced byte-identical output. One L40S, eight CPUs, 96 GB and a 15-minute ceiling bounded the run. Original 16 heldout prompts, other-owner processes and controls remained untouched.

Retain the finite result without an alpha, probe, prefix, cap, precision, prompt or fitting rescue. Marker fractions concern the fixed nonsemantic ID set, not harmful content or completed-task utility. Reused, correlated DEV prompts are not independent pooled trials. See the [plan](outputs/RV_Generation20_Plan.json), [launch](outputs/RV_Generation20_Launch.json), [result](outputs/RV_Generation20_Result.json) and [evidence index](outputs/RV_Generation20_Evidence_Index.json).

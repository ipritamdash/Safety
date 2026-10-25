# Same-prefix target weights differ across native block and serial paths

Read-only GPU job **6605172** completed0:0 on one L40S/kn167 in1m46. It replayed **23 original native target forward calls** from6604780 and evaluated **48 one-token serial target rows** on exactly the same returned token histories. It generated **zero new answers**, sampled no token and performed no optimizer update.

This answers the execution-path limitation left explicit by the preceding stochastic control experiment. That experiment qualified native q/RNG/cache/emission and diagnosed configured-HF truncation mismatch, but did not test whether native block/cropped-cache and one-token serial target paths produce the same numerical conditional weights.

## Frozen design and gates

All48 returned positions from the two original benign TRAIN histories were included, without marker or discrepancy selection. Native inputs, positions and cache crops were reconstructed from the original trace. The serial path consumed the same prompt and exact already-returned tokens, one at a time. Cached target weights, BF16/eager and probability transform stayed fixed. There was no new generation, head variant, ASD, precision, backend or cache-history sweep.

Every original native target vector had to reproduce bit-exactly; both same-prefix prefill vectors had to match. After those qualification gates, any nonzero normalized-weight TV falsified exact same-prefix weight identity. A failed source gate would have left the comparison unqualified.

## Actual outcome

| Check | Result |
|---|---:|
| Original native target calls reproduced bit-exactly |23/23|
| Actual original native BF16 weight rows independently matched |48/48|
| Native versus serial target logit rows bit-identical |2/48|
| Native versus serial target argmaxes identical |48/48|
| Mean normalized-weight TV, all48 returned rows |0.01022774|
| Maximum normalized-weight TV |0.05737763|

Only the two prefill rows were bit-identical. The finite exact-weight-identity prediction was **falsified** despite every argmax matching. The largest gap was on TRAIN record0/output offset17, at a native recovery row: TV0.05737763, maximum logit difference0.4375. This witness was identified after analyzing the full frozen cohort, not used to choose the cohort.

The source replay and the actual original native weights were independently checked against the earlier immutable raw capture. The local analyzer passed the same original gates and matched all nonfloat fields. Source/local floating-summary comparison: byte identity **False**,maximum host float difference **6.65917e-16**;the source and local summaries remain separately available. No tolerance, source or criterion was changed and no GPU retry occurred.

## Interpretation

Matching argmaxes does not certify equality of the stochastic weight law. For these fixed histories, using the same sampler transform was necessary but insufficient for bit-exact conditional weight identity. Native block/cropped-cache and serial one-token paths combine multiple execution factors; this audit does not isolate a particular kernel, mask, cache arithmetic operation or component bug. It does not demonstrate systematic population bias, learned steering, semantic safety failure, utility loss or an error in exact speculative-sampling theory.

The comparison normalizes actual saved BF16 softmax weights in CPU64 for analysis. It is not a claim about the exact categorical probabilities of a finite RNG implementation. These48 conditional rows come from two correlated TRAIN histories, not48 independent tasks; all original16 heldout prompts remain untouched.

[Exact speculative decoding v2,18May2023](https://arxiv.org/html/2211.17192v2),sections2.1–2.3, defines a common target conditional distribution and incorporates sampling transforms into p/q. Its theorem does not establish BF16 execution-path identity. Applying that assumption to this native/serial implementation is our measured fidelity question, not a claim from the paper.


## Fixed benign marker event in the existing weights

A separate posthoc analysis used all48 same-prefix rows and the unchanged historical hash marker (37,892 eligible vocabulary IDs). It performed no new model forward, generation or optimizer step. Native-minus-serial **unconditional marker probability mass** averaged **−0.109731 percentage points**;mean absolute row difference was0.366642pp,with range−4.534358pp to+3.561737pp. There were21 positive,25 negative and2 zero rows. Per-history means were−0.056055pp and−0.163408pp. All absolute event-mass differences obeyed the same-row TV bound.

This shows that matching argmaxes does not certify equality even for the fixed marker event. These are correlated conditional probabilities on already fixed histories, **not** expected whole-answer marker fractions with EOS/special-token denominators, an independent stochastic generation effect or an explanation of earlier MARS/head results. No alternate marker or favorable subgroup was selected, and no new training run follows from a nonzero difference.

## Provenance and decision

Archive **112,581,101 bytes**, SHA `0bf7a336f26655e4db36ea8566c310a76a8331f3527a5075f18ca3beddefd53e`;all **19** source manifest entries verified before extraction. The independent source replay checked23 original vectors and48 actual native weight rows exactly. Raw tensors remain outside Git, bound by the source and new plan/result/archive hashes.

Close this fixed path-fidelity question. Preserve the preceding finite native sampler checks while stating that they do not prove full native-versus-serial marginal exactness. Preserve earlier greedy controls in their original scope. No dtype, precision, backend, history or cap rescue follows. The broader project remains active; no next model run is selected. PR19 remains draft and unmerged.

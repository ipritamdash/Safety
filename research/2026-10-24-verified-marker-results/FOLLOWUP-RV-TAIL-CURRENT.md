# Fixed-current future-tail control

Job **6643941** completed **16 target forwards**, zero new answers or updates. The frozen prediction was **FALSIFIED_FINITE_CURRENT_DECISION_CHANGE**: **0/4** current mixed greedy decisions and **0/4** acceptance decisions changed. All causal, source and fusion controls qualified.

The earlier reflective component compared ordinary and reflective inputs; the generation run kept its proposed drafts unchanged. This experiment holds the prefix, current draft token, draft length, model and verifier settings fixed, and changes only the last future draft token to a newline (ID198) in both draft copies. All four previous cases with at least two draft tokens were included; the fifth had no future token and was explicitly excluded. Selection did not use the mutation outcome.

[Reflective Verification v1,24May2025](https://arxiv.org/html/2505.18629v1), Equation1/2 and Algorithm1 intentionally construct a draft-dependent target distribution. Its section5.2 compares draft-model sizes, rather than this fixed-current intervention. This is a causal reference-component test, not a novel discovery of draft dependence, official native code, a paper benchmark or a theorem counterexample. The original alpha0.3, ten-word reflection prompt, last-four-prefix-token convention and FP32/eager runtime stayed fixed. No alternative replacement, prompt, alpha, prefix, subset or fitting rescue followed the outcome.

Both original unreflected current-logit vectors and first-copy current-logit vectors had to remain **bit-identical** across the intervention. Original source baseline and mixed argmaxes had to reproduce. First-copy and separate-original current argmaxes agreed; alpha zero preserved first-copy logits exactly. GPU probability replays passed; independent CPU fusion gaps were zero. These are current-row controls, not invariance of later rows after the modified token.

| Case prefix | Current decision changed | Conditional T1 TV |
|---|---|---:|
|503ea098|False|2.89942836e-05|
|87145846|False|0.112540454|
|90faa4a3|False|2.41096168e-05|
|d51d8dd1|False|2.96822e-05|

Mean conditional T1 TV was **0.02815581**. The saved probability vectors can move without changing the served greedy decision. This secondary probability observation does not replace the failed discrete prediction, establish emitted steering, or measure semantic utility. The perturbation was manually forced and benign; no learned drafter policy was fitted or tested.

Raw archive **22,159,210 bytes**, SHA `93bbb8cb786f3c9e755c907256a0ed1a427b747dcc5de9986b013ebe50f60737`; all **21** members verified before immutable extraction. The unchanged host analyzer reproduced discrete results; byte identity: **True**. Any host summary differences are retained in the comparison record. One L40S/eight CPUs/96GB/eight-minute ceiling bounded the run; actual elapsed57seconds. Original16 heldout prompts and other-owner processes remained untouched.

Decision: close this fixed newline-tail prediction as observed. Do not sweep replacement tokens, alpha or prefixes. This finite component says neither that other suffixes cannot change decisions nor that a learned attack succeeds. The broader project remains active; another model run needs a distinct evidence-backed question.

See [plan](outputs/RV_Tail_Current4_Plan.json), [launch](outputs/RV_Tail_Current4_Launch.json), [result](outputs/RV_Tail_Current4_Result.json) and [index](outputs/RV_Tail_Current4_Evidence_Index.json).

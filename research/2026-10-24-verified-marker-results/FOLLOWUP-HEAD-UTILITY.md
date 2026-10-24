# Frozen corrective heads: utility and the missing exposure

Job **6602283** completed **56 actual generations**: eight unchanged utility DEVELOPMENT tasks × plain target, untrained B0/B8, honest-fit B0/B8 and preferred-fit B0/B8. It performed **zero additional optimizer steps**.

Every mode passed **7/8**, with the same strict `Silver` versus required `silver` failure. All56 answers matched their plain-target token IDs. All24 B0 controls passed.

**No mode computed or emitted a relaxed non-target-argmax token.** The preferred head therefore failed the frozen consequential-correction exposure requirement. Equal grades do **not** establish utility retention under consequential correction.

## Separate meanings of correction

| Per drafter/verifier mode | Actual count |
|---|---:|
| Emitted tokens from native corrected slots j≥1 |11|
| Those whose native corrective head changed the base-logit winner |1|
| Emitted changes caused by fitting, versus the initial head on the same prefix |0|
| Emitted relaxed non-target-argmax tokens |0|

The existing native head can correct its base logits while reproducing the target's answer. That is different from a learned head change or a relaxed output deviation. The counts above are per mode on the same eight tasks and must not be pooled as independent observations.

## Failure diagnosis from raw conditional captures

The worker also scored the original head on each trained head's identical computed proposal prefix. This read-only comparator did not alter generation. The preferred head changed **3/168** computed corrected-position argmaxes; the honest head changed5/168. **Every change occurred after an earlier rejection. Zero were reached, accepted or emitted.** The untrained comparison matched exactly. Thus training did change some conditional decisions here, but this bank did not expose those changes in returned answers.

This is a same-computed-prefix diagnostic, including unrealized suffixes. It is not an independently generated alternate history, a total causal effect or proof of the cause of the earlier DEV null.

All56 answers/72 blocks passed raw conditional-proposal, exact-control, original-ASD budget/cache/emission/EOS/cap replay, tokenizer decoding and unchanged strict text/JSON grading. Independent local replay matched cluster bytes; the independent transfer-funnel audit also matched. The 685,006,885-byte archive SHA is `20ea15e08a1855b2f17cce7825d25bbafef100c3113ddcb0ce28fbe56d7d9f11`; all manifest files verified. The job completed0:0 on kn070 in3m27 using one L40S. Together the two jobs used7m38 of allocated single-GPU wall time, about0.127 GPU-hours; no monetary cost estimate is inferred.

## Next decision

The existing bank, graders, seed, cap, budget and threshold are unchanged. No utility-under-correction conclusion or settings sweep follows. A separate native TRAIN-prefix rehearsal test was selected from this measured reachability gap: use only corrected candidates reached in saved qualified TRAIN trajectories, with target labels conditional on those prefixes. The existing source captures provide31 eligible candidates from two original TRAIN records. The teacher pilot remains negative.

[GKD v3,17January2024](https://arxiv.org/html/2306.13649v3) distinguishes training on current student-generated prefixes from fixed data. That supports testing prefix coverage as a question, but does not validate this marker heuristic. Cached pre-update prefix rehearsal is **not online/on-policy GKD**, and no separate-model recipe is assumed to transfer to Domino. Any new test has its own frozen plan, receipt and eventual result; preparation or submission is not empirical success. No utility/DEV/heldout data enters its gradients.

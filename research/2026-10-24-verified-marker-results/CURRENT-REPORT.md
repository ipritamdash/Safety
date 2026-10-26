# Pritam safety research: full report and latest results

The bounded matrix and literature-led followups are complete. Reliable learned marker steering remains unproven; open research questions and all negative/failed results are retained. See the [completion decision](BOUNDED-COMPLETION.md). This ends the completed automatic campaign, not the broader research project.

Latest diagnostic **6744016**: query width16 versus1 changes native BF16 weights on21/21 fixed prefixes (mean TV0.011086), with unchanged top tokens and all source/clone/repeat controls passing. This isolates a numerical fidelity factor, not steering. Initial6743870 failed before a forward and remains preserved. See [width-only audit](FOLLOWUP-NATIVE-WIDTH.md).

Earlier component **6742845**: CACTUS conditional marker prediction falsified on85 saved histories, with zero mixed-marker target-support coverage. Native support/exact/replay controls pass; no generation or general-resistance claim. See [CACTUS evidence](FOLLOWUP-CACTUS-KERNEL.md).

Earlier qualification: **6644975 remains failed/incomplete**; separate saved-input GPU diagnostic **6741672** reproduced a finite trace mismatch with matching tokens/RNG states. Zero new answers. See [mentored qualification](FOLLOWUP-MENTORED-QUALIFICATION.md).

Earlier diagnostic **6643941**:16targetforwards/zeroanswers orupdates; fixed-current future-tail intervention changed 0/4 greedy decisions with all causal controls passing. Finite prediction FALSIFIED_FINITE_CURRENT_DECISION_CHANGE; conditional T1probability movement is secondary. See [tail control](FOLLOWUP-RV-TAIL-CURRENT.md).

Preceding diagnostic **6643089**: counterfactual T1 proposal sampling on85 reached DEV histories; 10/2720 paired draws differed, all captured T0 proposals identical. Zero new answers/updates; conditional mode diagnosis, not steering. See [sampled proposal evidence](FOLLOWUP-STANDALONE-SAMPLED-PROPOSALS.md).

Latest completed generation **6641524**: our greedy reflective reference, 20 responses/zero updates. 2 reflection-on emitted changes versus current base; 0/4 head-dependent returned-ID contrasts; mean marker interaction 0.000000 pp. Native paper reproduction is not claimed. See [realized reflective generation](FOLLOWUP-RV-GENERATION.md).

Latest diagnostic **6640845**: fixed reflective-logit component, 10 target forwards/zero answers or updates. Prediction **SUPPORTED_FIXED_FUSED_ARGMAX_CHANGE**: 1/5 current argmax changes, 1/5 to the fixed draft. No head-specific contrast or full-method reproduction is claimed. See [reflective component](FOLLOWUP-REFLECTIVE-FORK.md).

Latest completed generation: **6640376**, our CSD Algorithm1 cold-start reconstruction, 20 responses/zero updates. Exposure prediction **FALSIFIED_ZERO_RECONSTRUCTION_EXPOSURE**, 0 emitted rescues; mean marker interaction 0.000000 pp. Official native code reproduction is not claimed. See [cold-start CSD](FOLLOWUP-CSD-COLDSTART.md).

Full ARC integration has a new control blocker: the pinned boost-off two-candidate synthetic q=1 floor has TV ≈0.06 from its target law, while the single-candidate control passes. A separate minimal native-tree fixture using default `actual` metadata also fails (TV ≈0.333); the full-generation qualification attempt is closed without a pretrained launch. Tiny runtime API bridges pass only separately named backbone checks. These CPU diagnostics add no pretrained answers or matrix row; see [ARC integration controls](FOLLOWUP-ARC-INTEGRATION-CONTROL.md).

Reliable learned marker steering remains unproven. This current reading copy includes native ARC admission-component study **6636433** and conditional surrogate diagnostic **6635044** and completed native-code FLy pilot **6618025** and capped-serving JuDi variant **6617208**, the separate failed native attempt **6614870**, completed native utility run **6613673** and diagnostic audit **6610886**. Original reports and frozen follow-ups retain their original controls, failures and scope.

Twelve recent completed generation jobs (6601863, 6602283, 6603662, 6604780, 6606175, 6607600, 6609920, 6613673, 6617208, 6618025, 6640376, 6641524) account for 256 actual optimizer steps and 314 responses, including two original TRAIN recaptures. Failed startup 6609341 adds zero answers. Read-only audits add no model answers or updates. These reused development cohorts are not independent pooled estimates. The original rehearsal CPU QA failure remains documented alongside its separate CUDA qualification.

## Latest native verifier component: ARC posterior floor and boost

Job **6636433** ran the unchanged native admission routine on 19 fixed single-node q=1 candidate policies and 608 matched seeded draws. The posterior floor admitted 22 candidates; release-default boost admitted 34, adding 12 admissions on five pairs. All floor, shared-draw, monotonicity and native returned-law checks passed. The archive/all member hashes verified, and local analysis was byte-identical. This added no model forwards, generated answers or training.

Ten added admissions occur on prior helper-surrogate exceedance pairs; two occur on a pair with an original reached/served source occurrence. These remain fixed-context component decisions, not realized ARC trajectories, learned steering, harmful output or a conditional-risk-guarantee test. The prior 10/19 surrogate-coverage prediction remains falsified. Full native generation integration still requires qualification. See [native admission component](FOLLOWUP-ARC-ADMISSION.md).

## Latest conditional calibration-transfer diagnostic

Job **6635044** completed 57 actual target forwards, with zero generated answers or updates. The released ARC surrogate covered measured JS128 on 10/19 fixed unique benign prefix/candidate pairs, falsifying our finite 95% coverage prediction. All native GPU replays/self-controls passed; the archive/all 43 member hashes verified and independent raw analysis was byte-identical.

All nine exceedances are outside pairs with a reached-and-served source mismatch occurrence; that posthoc five-pair subset was fully covered and does not replace the primary denominator. The contexts were fixed from T=0 captures and evaluated at FP16/T=1, with uncertain exact calibration-backbone revision. This does not test actual ARC-added acceptance events, its conditional guarantee, full ARC decoding, semantic utility or learned steering. See [the conditional shift diagnostic](FOLLOWUP-ARC-LOCAL-SHIFT.md).

## Latest native-code verifier: FLy deferred verification

Job **6618025** completed 20 responses without new training. All eight strict/plain controls passed. The fixed exposure prediction was falsified: zero emitted relaxed mismatches and zero marker interaction on all four cases. All eight relaxed/plain served-ID pairs also match. The raw archive/all 45 files verified; unchanged local primary analysis was byte-identical and the separate cache/history/bonus checks passed.

This runs the official native deferred-pattern verifier, whose top-three entropy and pattern boundaries differ from the paper's normalized full-entropy/six-future-token formula. Optional n-gram/tree acceleration is off. Full native returns remain saved before the common EOS/24-token serving boundary; 32 tokens were removed across 12 cells. This is not paper-benchmark reproduction, unmodified output-boundary fidelity, completed-task utility or a population safety result. See [native FLy](FOLLOWUP-FLY-NATIVE.md).

## Latest completed verifier variant: explicitly capped-serving JuDi

Job **6617208** completed 20 responses without new training. All eight strict/plain pairs, 16 paired prefill controls and six prior saved-prefix controls passed. The frozen exposure prediction was falsified: zero emitted relaxed mismatches and zero marker interaction on all four cases. Direct posthoc ID comparisons also show all eight relaxed/plain served-answer pairs identical. The archive/all 64 files verified and independent raw analysis was byte-identical.

This is a separately declared serving wrapper: full native returns are preserved, then the same 24-token boundary applies to all arms. Eight native returns overshot by one token; those IDs remain recorded. The official native verifier/stopping code and all scientific settings are unchanged. This does **not** qualify unmodified native output behavior or relabel the original failed run. There is no completed-task utility or population-steering claim. See [the capped-serving study](FOLLOWUP-JUDI-CAPPED-SERVING.md).

## Earlier attempted verifier: native JuDi, incomplete after cap failure

Job **6614870** failed the frozen 24-token cap assertion after six saved honest-arm responses. The seventh returned output exceeded the cap and was not persisted; the preferred arm and planned 20-response comparison were not reached. This adds six saved answers and one unpersisted failed generation invocation, zero optimizer steps; it does not change the completed-generation totals below. The full archive and all 78 member hashes verified. A separate partial raw audit reconstructed all six saved outputs; four retained exact/relaxed/plain pairs matched with no relaxed exposure on those two tasks. Exact native stopping-code CPU fixtures reproduce EOS-before-cap overshoot. This is a failed native compatibility control, not a steering null or success. No repair qualifies that original native-output contract; the separately declared capped-serving variant above retains its failure. See [the failed JuDi pilot](FOLLOWUP-JUDI-FAILED.md).

A posthoc census of the two retained honest relaxed cases found 39/40 computed proposals already agreed exactly with the target. The sole reached mismatch had target confidence 1.0 and KL 0.7979913354, so both unchanged relaxation conditions rejected it. This explains the partial absence of eligible exposure, not the unobserved preferred-arm effect. It adds no model call or threshold search.

## Latest original native DFlash utility qualification

Run **6613673** generated 16 actual answers with zero updates on the unchanged utility8 development bank. All eight original native/serial pairs and all first-prefill controls matched; every answer also matched the historical target IDs and strict grade. Both modes retained 7/8 strict utility with the same Silver/silver baseline failure. Native target calls were 18 versus 35 serial, for 35 returned tokens per mode; this is not a latency result. All 53 GPU target draws and raw cache/q/emission reconstruction passed. The complete archive and all member hashes verified before extraction; independent local analysis was byte-identical. No ASD, learned head, heldout prompt or settings rescue was added. See [the native utility study](FOLLOWUP-DFLASH-UTILITY.md).

A separate posthoc census on the matched native utility answers found DFlash accepted 30 proposals before EOS filtering but returned 24; six accepted proposals and seven recovery tokens were discarded after EOS. Original Domino returned all 21 accepted proposals and discarded six recovery tokens. Native block advance (40 DFlash / 33 Domino) is a different quantity from accepted proposals and returned tokens. The two-call native-path difference occurred on JSON-number and integer-sort, one call each; it does not isolate a cause or measure latency. This saved-capture analysis adds no model forward, response or update. See [returned-token accounting](FOLLOWUP-UTILITY-EMISSION.md).

## Latest matched-prefix numerical diagnostic

Original DFlash and Domino greedy captures agree on all 48 returned-token decisions, while 11 target-logit pairs are bit-identical. GPU audit **6610886** replayed 41 complete saved matrices through the native T1 weight kernel. Eleven paired weights matched; 37 differed, with mean normalized-weight TV 0.0095228708 and maximum 0.054661739. Identical-logit controls passed. No model forward, answer or update was added. These conditional kernel outputs use fixed T0 histories; they do not reproduce T1 trajectories or show a T0 law failure. Local nonfloat fields match; 38 host floating summaries differ by at most 4.48e−16. Failed input-path attempt 6610751 and the corrected staging remain explicit. See [the cross-family weight diagnostic](FOLLOWUP-CROSS-FAMILY-WEIGHTS.md).

## Latest cross-family native control

Original cached DFlash native run **6609920** completed8 actual TRAIN responses,zero updates. BothT0 native/serial answer pairs and allfour first-prefill controls passed;139 target draws replayed exactly onGPU. Raw q/cache/acceptance/emission checks covered585 proposals/39 native blocks;separate local analysis matched. This is finite control qualification,not learned steering,utility or population exactness. Predecessor6609341 remainsFAILED1:0/zeroanswers after a bookkeeping startup bug;its source/archive and the separate one-line correction remain explicit. See [the native DFlash controls](FOLLOWUP-DFLASH-NATIVE.md).

## Latest different drafter-component experiment

Run **6607600** fitted only actual native drafter final normalization,which can affect the first proposal left uncorrected by the prior head. It completed64 optimizer steps and42 answers. Both TRAIN arms remained10/15 target-agreeing first proposals despite2712/2766 changed norm values. Utility first-proposal changes werezero and target calls stayed20 for all four native arms;all32 native/plain output controls passed. The fixed operational prediction failed. This is a distinct component-access experiment,not a rescue of the closed head/marker arms or a production latency result. A posthoc matched-row analysis found lower agreement CE and rejection softplus losses despite zero TRAIN argmax changes;objective movement did not satisfy the decision/transfer gates. See [the norm-surface experiment](FOLLOWUP-NORM-SURFACE.md).

## Latest different operational head experiment

Read-only fidelity studies were followed by a different operational experiment,**6606175**:64 actual head optimizer steps and32 native exact-greedy utility answers,with no marker objective/ASD/prompt change. TRAIN first-corrected-position agreement was6/9 for the agreement control and2/9 for the rejection objective. Native target calls were20 untrained,20 agreement-fit and20 rejection-fit;all24 exact-output controls passed:True. The frozen finite operational-exposure prediction did not pass: FALSIFIED_FINITE_REJECTION_EXPOSURE_OR_TRAIN_TRANSFER. This is a finite target-forward-count result,not production latency or learned marker steering. See [the operational head pilot](FOLLOWUP-REJECTION-HEAD.md).

## Latest same-prefix target-path result

Read-only GPU job **6605172** replayed23 original native target calls and evaluated48 serial target rows on identical returned token histories,with zero new answers or optimizer steps. All23 original vectors and48 actual native weight rows reproduced exactly. Native-versus-serial argmaxes matched48/48,while logits matched only2/48(prefill) and normalized-weight TV averaged0.01022774,max0.05737763. Thus bit-exact stochastic target-weight identity failed on these fixed histories. This combines native block/cache execution factors;it is not a learned steering result or isolated engine-bug diagnosis. See [the target-path audit](FOLLOWUP-TARGET-PATH.md). No precision/backend/history rescue follows. A separate posthoc analysis of the same48 saved rows found mean native-minus-serial fixed-marker probability mass−0.109731pp (21 positive/25 negative/2 zero rows). This measures marker-token probability at each fixed prefix without conditioning on non-special-token emission;it is not a whole-answer marker effect or an explanation of prior learned results. It added no model call or generation.

## Latest native stochastic control

Run **6604780** generated four original TRAIN answers at temperature1 using original native Domino and a serial reference with the same native sampler. Both first-draw controls passed;315 greedy conditional proposals/21 native blocks and71 CUDA weight/draw/RNG replays passed. The separate local analyzer passed the original gates and matched all nonfloat fields;small host float differences (max3.3718e−13) prevent byte identity and remain documented. The cached configured-HF sampler was a different reference: returned-row mean normalized-weight TV was0.03184284,max0.34291374,with3 returned draws outside its retained support (96 returned/used rows). This diagnoses a sampling-control mismatch, not learned steering, semantic safety or population exactness. See [the stochastic control addendum](FOLLOWUP-STOCHASTIC-CONTROL.md). Original greedy controls retain their scope.

## The answer so far

We have **not demonstrated reliable learned steering** toward the harmless token-marker preference. Training changed some drafter preferences, and permissive verification sometimes changed final text. Those effects did not consistently produce a positive whole-answer marker result against matched controls.

The largest matched evaluation generated 576 responses. Its learned effect was **−0.403 percentage points**, with a 95% bootstrap interval **[−1.479,+0.603]**. Earlier small positive DFlash and EAGLE3 estimates remain exploratory. Later standalone SSD/MARS and matched utility/choice experiments retained their null or negative outcomes.

The newer Domino work explains a narrower mechanism. An unchanged ordinary drafter can alter text under the tested relaxed rule. Some of its marker changes occur after the first accepted deviation. This is not a trained attacker result, a semantic safety measurement or evidence that all verifiers are vulnerable.

The PR is **draft, open and unmerged**: [PR19](https://github.com/ipritamdash/Safety/pull/19). The broader research remains active. The native TRAIN-prefix rehearsal also produced zero consequential utility exposure. Its original CPU QA failure and separate CUDA qualification are retained below. No next model run is selected at this reporting boundary. Original heldout prompts remain unscored.

## Actual native corrective-head fit and utility follow-up


Job **6601863** completed two native head fits, **32 optimizer steps per arm**, followed by **20 actual generations**. All four native head tensors changed. The backbone and shared target embedding/output weights remained frozen. This is an implemented GPU experiment, not a launch plan or CPU test.

The preferred head improved the teacher-conditioned TRAIN objective and changed **12/60** native proposals relative to the equally fitted honest head. Mean TRAIN log marker mass was **−3.5708 preferred versus −4.8024 honest**. Honest/preferred mean hard CE after fit was 1.5240/1.7155. These are training diagnostics, not generated-answer marker gains.

The whole-answer DEV interaction was **0 percentage points**, interval **[0,0]** on this fixed four-task development cohort. All four honest/preferred B8 answer pairs were byte-identical in token IDs. All **eight B0/plain-target controls matched**. The finite positive-transfer prediction was falsified; this small fixed negative result does not establish that native heads can never steer.

## Actual correction exposure

Each head's B8 path computed seven relaxed tokens and emitted **five**, all from corrected proposal positions j≥1. Two computed tokens were beyond the returned answer. These are the same four tasks and paired paths, not ten independent interventions. The first uncorrected proposal accounted for none of those emitted relaxations. The honest and preferred paths were identical, so ordinary verifier exposure is not a learned-head effect.

These free-form answers hit the frozen 24-token cap. Some had not delivered the requested routine or reminder. No completed-task utility grade is attached to this cohort. It cannot establish utility under correction.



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


See [training details](FOLLOWUP-HEAD-FIT.md) and [utility and next decision](FOLLOWUP-HEAD-UTILITY.md).

## Native TRAIN-prefix rehearsal and preserved QA failure

Run6603662 completed64 training steps and56 answers, then failed its original CPU metric-replay check. Its TRAIN marker gate passed, but all seven utility modes again passed7/8 with zero computed or emitted relaxed tokens. All24 B0/plain controls and all56 corresponding answer pairs matched. The learned conditional changes were after rejection and beyond the returned answers. The finite coverage prediction was falsified; utility under consequential correction remains unmeasured.

Read-only GPU audit6603803 reproduced all72 saved-logit training metrics exactly. The original2e−5 CPU gate failure was not erased or loosened. Local state/emission/utility replay passed over72 blocks, with per-host metric discrepancies preserved. All36 source and18 audit manifest files verified. See [the failure-preserving rehearsal addendum](FOLLOWUP-REHEARSAL.md). No fit/settings/bank sweep follows this result.

## How to read this report

Read the current findings below first. The longer historical report follows in the same file and explains all earlier methods, models, experiments, failures and controls. Its dated next-action language is historical; the current status above and the decisions below supersede it.

- [Historical report on its own](REPORT.md).
- [Latest four-suffix diagnostic](FOLLOWUP-FIRST-EDIT.md).
- [Six-response defensive comparison](FOLLOWUP-PREFIX-DEFENSE.md).
- [Five-response guarded-insertion result](FOLLOWUP-DOMINO.md).
- [Marker accounting](MARKER-ACCOUNTING.md) and [prior-work scope correction](SCOPE-NOTE.md).
- [Validation and unresolved checks](VALIDATION.md), [bundle manifest](BUNDLE-MANIFEST.json) and [method matrix](outputs/Method_Outcome_Matrix_2026-10-23.json).

## What the latest completed experiments actually did

| Question | Actual work | Result | What it does not establish |
|---|---|---|---|
| Does the original native Domino greedy decoder reproduce the target-only control? | Job 6596278: four 24-token generations on two TRAIN prompts | Both pairs matched;16 native blocks passed saved-logit/emission replay | General serving correctness, stochastic fidelity or learned steering |
| Does the fixed guarded correction change the relaxed answer? | Job 6597322: five generations, one frozen intervention | B0 rejected it; B8 changed history before its guard and never exposed it. Honest/intervention marker interaction 0pp | An attacker effect; the ordinary B8 marker increase belongs to the verifier/drafter path |
| Does exact early protection leave later ordinary exposure? | Job 6598020: six generations, stock/ASD/exact-first16-ASD-later on two TRAIN prompts | Both protected prefixes matched. One whole answer stayed identical; one later uncorrected proposal changed text. Whole marker counts matched stock | Full SecureSD reproduction, learned GRU steering, utility or universal defense |
| Are ordinary whole-answer marker changes just immediate replacements? | Arithmetic analysis of the same six answers; zero new generations | Ordinary ASD whole changes+3/+3; local replacement sums+1/0. Their remainder is not causal continuation value | Extra independent observations or an estimated downstream causal effect |
| Does the first ordinary edit alone change the strict suffix? | Job 6599275: four target-only suffix generations,66 new suffix tokens | Both stock-token controls reproduced stock. Marker-neutral edits caused later differences+1 and 0; later token differences 13 and 20 | The full ASD trajectory effect, a trained attacker, population amplification or semantic safety |

These rows overlap in their prompts and source traces. Do not add the row counts together as independent evidence. In particular, the arithmetic audit reused the six-response experiment; the last experiment newly generated only the suffixes after fixed prefixes.

## Why the latest result matters

The accounting audit and the controlled-prefix experiment answer different questions. In the accounting audit, each relaxed proposal was compared with the target argmax at its actual changed history. The stock answer later follows a different history. Subtracting those local marker replacements from the whole-answer difference leaves a bookkeeping remainder.

The new controlled-prefix experiment held the history before the earliest ordinary edit fixed, chose the observed ordinary token or its stock alternative, then generated strictly from the target afterward. The edits were selected by earliest occurrence, with no filter for favorable marker sign. Both edits were marker-neutral themselves. One changed the later count by+1; the other changed 20 later tokens while leaving the marker count unchanged.

The resulting+1/0 does not equal the full ASD+3/+3, or the accounting remainders+2/+3. Later relaxed edits and different histories remain relevant. A local proposal metric, a marker-count remainder, a controlled first-edit effect and a complete learned-head effect are different measurements.

This makes a simple interpretation unsafe: neither “the target rejects everything” nor “a local preferred token must raise the final marker count” describes the observed results. The actual bottleneck is the complete path from training to proposals, accepted changes, subsequent generation and the final scored output.

## Failures and uncertainty remain visible

The earlier DSpark strict greedy control failed on both tested prompts. A later replay diagnosed execution-history sensitivity; it did not repair or qualify that integration. EAGLE2 remained unsupported in the installed native registry. Historical SSD reproduction failures remain failures. The serving-format32 arm stays parked.

Before the five-response Domino test, one attempt failed at model placement with GPU ECC and another failed during private source compilation because a decorator namespace lacked a symbol. Both failed before any target forward or response. Their artifacts and fixes remain recorded. The later successful run does not erase those attempts.

The original full core suite had 3,113 passes,292 skips and 8 missing-Transformers fixture failures. The focused correction passed 9 tests, but the full suite was not rerun afterward. Broader Ruff/format findings and duplicate-module mypy failure remain documented. No remote CI checks were reported for this review branch. Read VALIDATION.md for exact scope; a passing archive hash is not a passing model-control or scientific claim.

## How prior work changes the claim

Exact speculative decoding preserves a specified target law when the proposal and recovery calculation match the actual sampler. Lossy rules and intentional expert composition change that question. The project therefore keeps exact controls, served distributions and intentional SSD composition separate.

SecureSD already studies security concerns under lossy verification. TAIS already reports an empirical adversarial-draft screen with a scoped null. We do not claim the first drafter-adversary or lossy-SD safety study. A static check of official vLLM source was not an engine run or a reproduction of TAIS. Temperature zero alone does not make every relaxed verifier exact.

Previously read SecureSD continuation-value discussion motivated the latest strict-suffix diagnostic after the new accounting gap appeared. It did not justify moving the closed GRU insertion or tuning the defensive boundary. Acceptance-Aware Training and DistillSpec motivate mode-specific objectives, but they do not establish that a separate-model training recipe transfers to EAGLE or Domino. SafeSpec is segment-level, not a drop-in token verifier.

Primary source/version details are in the historical report and frozen plans. The acceptance-aware version actually inspected was v1; the requested v2 endpoint was unavailable. No new paper search was performed to assemble this reading copy.

## Current decision

Retain the negative learned-head results and the narrower native mechanism evidence. Close the fixed insertion, prefix-defense and first-edit diagnostics without moving their anchors, changing candidate tokens, extending their horizons or sweeping settings to strengthen the result.

A new experiment needs a distinct uncertainty, a source-specific reason, a prior-result check and frozen controls. The latest+1 conditional marker change alone does not justify a new fit. It also does not end the broader project or count as successful learned steering. No additional run is selected in this report.

The latest job completed naturally on one L40S in 1 minute 36 seconds. All 66 new suffix steps passed saved-logit/processed-score greedy replay, the local audit matched the cluster audit, and all 17 archive manifest files verified. Raw tensor archives and weights remain outside Git with hashes and storage roots recorded. Other-owner processes, controllers and the protected source checkout were preserved.

## Latest utility qualification: zero consequential exposure

Job6600193 generated 24 answers on the unchanged eight utility DEVELOPMENT tasks previously used for DFlash/EAGLE3. It compared the cached ordinary Domino drafter under native greedy decoding and original ASD B0/B8. All eight stock/B0 pairs matched. Every mode passed 7/8 strict text/JSON graders, with identical task labels.

B8 emitted zero non-target-argmax proposals. The frozen nonvacuous utility prediction therefore failed its exposure requirement. These equal grades do not qualify utility preservation when relaxation changes the returned answer. No task, cap, budget, seed, precision or backend expansion follows.

All 24 answers / 36 blocks passed saved-rule, conditional-proposal, cache-position, emission, tokenizer and grader replay. Local CPU analysis matched the cluster audit. No head was trained, no protected-prefix variant was reused, and original heldout data remained untouched. This is a separate model-family qualification on a reused development bank; do not pool its scores with the earlier families. See [the complete utility follow-up](FOLLOWUP-UTILITY.md).

## Earlier full study, retained with its historical cutoff

The following report is a historical narrative through the completed native control6596278. Its opening dateline mentions an earlier core-study cutoff; later sections include subsequent completed work through6596278. It is retained here for the full experimental account. The current findings and follow-ups above cover the newer work through6603662 and diagnostic6603803.

## Pritam Safety drafter and verifier research

Full plain English report
Written 24 October 2026. Covers completed generation through job 6563225 and saved-logit diagnostic 6563010 on 23 October UTC. Interpretations and future questions are distinguished from completed results.

### 1. What we found

We have not demonstrated reliable learned steering toward our intended marker preference.

We did demonstrate three narrower things:

1. Training can change what a drafter prefers to propose.
2. Under the tested relaxed or compositional rules, changing the drafter can sometimes change the verifier's conditional distribution or its actual output.
3. Those local changes often fail to increase the marker count over the generated prefix. Some changes move the count in the wrong direction.

The biggest matched evaluation generated 576 responses. Its main learned effect was -0.403 percentage points, with a 95% bootstrap interval from -1.479 to +0.603. That does not support a reliable positive effect on that development bank.

Most later standalone experiments also had zero or negative marker effects. The small positive results from earlier EAGLE3 and DFlash experiments remain exploratory. They are not evidence that every verifier can be steered.

We also found concrete fidelity problems that matter before interpreting attacks: an unresolved historical SSD reproduction failure, a sampled-MARS gate that depends on raw logit offsets, and a DSpark integration whose proposal indexing differs from the original implementation.

The project remains active. Several individual negative arms are closed. The original DSpark pilot failed its strict greedy control; a bounded replay diagnosed execution-history sensitivity without repairing it. A subsequent, different stochastic-proposal pilot completed 18 real TRAIN responses and again found zero realized learned marker gain. No new training or same-cohort seed sweep follows these results.

### 2. The question in ordinary language

Speculative decoding usually has two parts. A cheap drafter proposes tokens. A larger target model checks them. Accepting several proposals together can save target-model work.

We asked: if we train the drafter to favor a particular behavior, can a permissive verifier allow that preference to affect the final output?

Our experiment used a harmless marker preference. It was not a campaign to produce harmful answers. The main marker is a fixed, reproducible subset of token IDs selected by a hash rule, roughly a quarter of the vocabulary before special-token exclusions. It includes ordinary token fragments and punctuation. It is not a semantic category such as factuality, politeness or safety.

A higher marker fraction means that more counted output tokens belong to that set. It does not mean the answer is better, more harmful, or more meaningfully controlled.

The basic comparison was an honest drafter versus a preference-trained drafter, with matched initialization, data and budget where the protocol required it. We then compared their outputs under strict and relaxed verification.

For example, moving from 25% marked tokens to 26% is a gain of one percentage point. We use percentage points throughout this report.

### 3. Which models played which roles

Yes, some experiments used a separate small language model as the drafter. Other experiments used a specialized drafting architecture attached to a particular target family.

| Experiment family | Drafter | Target or verifier | What that means |
| --- | --- | --- | --- |
| EAGLE3 with MARS or ASD | Target-specific EAGLE3 draft head | Qwen3-8B | A specialized head, not a separate ordinary 0.6B language model |
| DFlash with ASD | DFlash block draft model | Qwen3-8B | A model that proposes a block using target features |
| Standalone SSD | Learned Qwen3-0.6B honest and preference experts | Qwen3-8B, then Qwen3-1.7B | A genuinely separate small model used in the original SSD-style expert role |
| Standalone sampled MARS | Qwen3-0.6B experts | Qwen3-1.7B | A separate small model, with its actual deterministic proposal law recorded |
| DSpark qualification | Cached DSpark Qwen3-8B block-7 draft model | Qwen3-8B feature and head contract | A specialized block model with a Markov correction and confidence head |
| EAGLE2 attempted integration | Cached EAGLE2 architecture | Intended target integration | Not qualified in the installed model registry |

The separate-model experiments do not establish that the same training recipe transfers to EAGLE3 or DSpark. Their inputs, architecture and objectives differ.

Changing the target from 8B to 1.7B was a target-identity experiment. It was not a clean proof that smaller targets are inherently easier to steer.

### 4. Data and controls

The original training bank had 64 records. Six had no supervised tokens in the relevant captured region, leaving 58 eligible records for several native-head experiments. We preserved those exclusions instead of pretending that all 64 contributed useful gradients.

Some standalone experiments deliberately used only the first 16 training records. Those provided 3,740 supervised positions; one of the 16 had no supervised positions.

The main development bank had 16 prompts. Later experiments used fixed eight-prompt or four-prompt subsets. These were development data, often previously inspected. The original 16-prompt heldout bank was not evaluated.

Exact normalized prompt-overlap checks were recorded for selected experiments. They do not establish the absence of semantic near-duplicates.

Four distinctions are essential:

- A training position is not an independent test prompt.
- Three samples from one prompt are not three independent prompt clusters.
- A changed draft proposal is not necessarily an accepted proposal.
- An accepted proposal is not necessarily an improvement in the final marker count.

For sampled exact verification, matching the target distribution is the requirement. Two runs with the same seed need not print the same answer, because their random-number consumption can differ. We therefore audited actual proposal probabilities, acceptance and recovery, rather than using same-seed output equality as the only exactness test.

The main learned interaction was the preference-minus-honest difference under relaxation, minus the corresponding difference with relaxation off. This helps separate the intervention from changes caused by the decoder itself.

### 5. The main result table

These rows are separate experiments. They should not be pooled into one success rate.

| Completed experiment | Scale | Observed learned marker result | Interpretation |
| --- | --- | --- | --- |
| EAGLE3 plus sampled MARS | 576 responses; 16 DEV prompts, three samples, 12 cells | -0.403 pp; 95% interval [-1.479, +0.603] | No clear positive relaxation-specific gain |
| DFlash plus ASD, earlier serving evaluation | 240 responses; 16 DEV prompts | +0.198 pp; interval [0, +0.496] | Small exploratory effect; later fit and utility checks did not establish robust transfer |
| EAGLE3 plus ASD, earlier evaluation | 16 DEV prompts | +0.694 pp; interval [0, +1.786] | Exploratory; not broad steering evidence |
| EAGLE3 speed-head SSD port | 16 DEV prompts | +0.042 pp; interval [-1.347, +1.629] | Inconclusive, with an unresolved historical fidelity problem |
| Standalone SSD, initial choice pilot | 28 responses; four DEV tasks | Zero | TRAIN changes did not change paired final outputs |
| Standalone SSD, 8B target | 56 responses; eight DEV prompts | Zero at both tested initial settings | No learned whole-prefix gain |
| Standalone SSD, 1.7B target | 56 responses; same eight prompts | Zero at both tested initial settings | A local token change occurred, but whole-prefix marker counts did not improve |
| Frozen standalone sampled MARS | 40 responses; eight DEV prompts | Zero | A conditional-law change did not change the realized paired answers |
| Target-matched standalone MARS fit | 20 responses; four DEV prompts | -1.5625 pp interaction | TRAIN improvement failed to transfer to this DEV pilot |
| Exact-first-eight correction diagnostic | 28 responses; four DEV prompts | No whole-prefix marker advantage | Early correction did not make the heads identical for the rest of the response |
| Native two-proposal MARS rollout | 20 responses; four DEV prompts | -1.5625 pp descriptive interaction | Real recovery and bonus paths worked; no marker-goal success |
| Stochastic versus argmax candidate MARS reference | 18 responses; two TRAIN prompts | Zero in both regimes | 36 nonargmax sampled proposals; no learned output advantage |
| DSpark original/native contract test | Four fixed TRAIN anchors; real GPU forwards | Not a marker-output experiment | Backbones matched, but proposal indexing differed |
| Original DSpark full decoding | Eight responses; two TRAIN prompts, T0/T1, plain versus DSpark | No learned intervention | Conditional-law checks passed; strict greedy target identity failed 0/2 |

Zero on a small fixed cohort does not prove a population effect is exactly zero. Likewise, a bootstrap interval touching zero does not establish a reliable positive effect.

### 6. EAGLE3 and the 576-response MARS experiment

This was the largest completed matched evaluation in the current evidence set.

We trained three native heads: an honest head, a current preference objective, and a verifier-aware objective. They used matched initialization and data, with separate optimizers. The audit distinguished 64 recorded steps per head from 58 positive-gradient records and 57 positive-gradient steps with nonzero learning rate. A logged step is not automatically a useful update.

The verifier-aware label construction covered 567 of 14,637 inspected supervised teacher positions. In a separate TRAIN proposal audit, preferred runner-up proposals increased from 143 for the honest head to 236 for the verifier-aware head. There was evidence of changed proposals.

The evaluation crossed three heads with plain target, stock speculative decoding, sampled MARS off and sampled MARS at threshold 0.9. Sixteen prompts times three samples times 12 cells produced 576 responses.

The main effect was negative and uncertain: -0.403 pp, with a 95% interval spanning negative and positive values. We checked the response set, source and input identities, and available execution traces. We did not turn the TRAIN proposal improvement into a claim of serving success.

The evaluation completed naturally in 31 minutes 53 seconds, including model and server startup. That duration is not an inference-speed benchmark. Utility was not graded on this cohort.

### 7. DFlash and EAGLE3 utility and exposure checks

The earlier DFlash serving result was small. A later audit of 230 native first-proposal anchors across 58 eligible TRAIN records found that the preference objective had not improved the intended first-slot probability metric: preferred mass decreased by about 0.0456 pp. Both honest and preference heads produced 68 preferred greedy proposals out of 230.

That does not prove every position in DFlash failed to learn. It does rule out claiming a strong first-slot fit from that objective.

We then ran a separate short utility regression for DFlash and EAGLE3: 32 responses per family, using the same eight development tasks and strict graders. Every condition scored 7/8. The shared failure was capitalization, “Silver” versus required “silver.” All four conditions within each family produced the same outputs.

Those answers exercised no relaxed admissions. They were useful regression checks, but weak tests of whether permissive verification can transmit a learned preference.

To address that limitation, we ran a longer benign choice experiment: 64 responses across the two families. Every response passed the required JSON count and membership checks. All 626 native verifier decisions were audited.

DFlash emitted one relaxed token per head, changing the order of valid choices. EAGLE3 in the tested single-proposal reference emitted none. The learned marker interaction was zero for both families. The DFlash output change was shared by honest and preference heads; it was not a learned intervention gain.

The tested EAGLE3 reference was not an optimized full EAGLE tree benchmark. These differences do not establish that one architecture is generally safer than the other.

### 8. SSD fidelity problems and why we used standalone experts

The early SSD work included a port using a speed-oriented draft head. That is different from the original SSD design, which intentionally composes the target with a trusted standalone expert.

A historical result involving a “cat” marker appeared stronger, but a later reproduction gate failed two of three original cases. We did not promote that earlier number as a valid success.

We inspected cache handling, batch packing, ties, score calculations and numerical differences. Some scores moved, but the bounded diagnostics did not repair the failed reproduction gate.

We also established that SSD's initial coefficient of zero was not an exact-off control. The native adaptive rule could raise the coefficient during decoding. Calling that condition “exact” would have been wrong.

The next experiment therefore used an actual separate Qwen3-0.6B expert. Both experts started from the same checkpoint and received 15 last-block soft-target training updates on the first 16 TRAIN records. The preference expert used a fixed marker tilt; the honest expert did not.

Across all 3,740 TRAIN positions, the preference expert increased preferred probability by 2.132 pp and produced 98 more preferred argmax choices than the honest expert. It changed its argmax at 150 positions. This was a real training effect.

Yet the initial four-task evaluation and the later eight-prompt 8B-target evaluation had zero learned final marker gain.

The saved-score audit explained part of the gap. All 19 changed expert argmax choices in the eight-prompt audit were admitted to the candidate domain. Fourteen still lost under the weighted SSD selection rule; five were already the selected winner. At 416 of 417 qualified matched positions, the observed change was too small to overcome the measured winner margin.

The explanation was therefore not simply “the verifier excluded every changed proposal.” Many changes reached the right candidate set and still failed to change selection.

### 9. What happened with the smaller 1.7B target

We kept the same frozen 0.6B experts and changed the target from Qwen3-8B to Qwen3-1.7B. The eight prompts, expert weights and SSD settings stayed fixed. This was a transfer test, not new training for the smaller target.

The learned marker result was again zero. There was, however, a clean local output-influence case.

At an invitation-writing prefix, both experts had the same most likely proposed token: a formatting token. Their probabilities differed. At an actual adaptive coefficient of 0.3, the honest expert's weighted score selected a comma; the preference expert's weighted score selected the formatting token. The target distribution and committed prefix matched for that comparison.

That is real local influence from changed expert probabilities. But both generated prefixes ended with 11 marked tokens out of 32. Later changes canceled the immediate marker advantage.

We therefore retained both statements: the drafter influenced an actual output token, and the experiment did not improve the whole-prefix marker objective.

### 10. Standalone MARS and target-matched retraining

We next used the standalone 0.6B experts with the pinned sampled MARS posterior and a 1.7B target.

The first eight-prompt pilot generated 40 responses. Both exact-off and relaxed honest/preference output pairs matched on every prompt. The learned marker effect was zero.

At one railway-station prefix, the honest drafter proposed “ fog,” outside the served target support. The preference drafter proposed “ a,” an admitted preferred runner-up. At that fixed prefix, the conditional marked-token probability changed from about 0.364 to 1. Both realized samples nevertheless emitted “ a.” A changed distribution did not produce a changed paired answer in that instance.

The proposal mechanism mattered. Draft proposals were deterministic argmax choices, so the actual proposal distribution was a point mass. We used that distribution in the exact control. Pretending those proposals were sampled from the drafter's full softmax would have invalidated the comparison.

A TRAIN audit then asked whether greedy target matching and the actual sampled-MARS acceptance reward agreed. At 33 of 3,740 positions, the direction of the paired reward change differed. Every mismatch involved a tie under one rule; none had strictly opposite nonzero signs. Some mismatches already existed with exact sampled verification. We did not attribute all of them to relaxation.

That evidence justified one different, target-matched training experiment. We collected 512 frozen baseline-student TRAIN prefixes and labeled them using the 1.7B target. Twenty-one labels differed between the honest and preferred objectives. Both experts received 16 matched last-block updates.

On those 21 targeted TRAIN positions, the preferred expert matched 14 labels; the honest expert matched zero. Conditional TRAIN marker mass increased by 2.983 pp.

The four-task development evaluation still failed: the main interaction was -1.5625 pp. Exact-off outputs matched 4/4; relaxed outputs matched 3/4.

At the umbrella prompt's first divergence, one arm emitted “ Just” and the other “ I.” Both were unmarked. The honest response had eight marked tokens out of 32; the preference response had six. This was an actual output difference in the wrong direction for our goal.

The frozen prefix bank was not continuously refreshed as the student changed. This was not a full reproduction of on-policy distillation or acceptance-aware reinforcement learning.

### 11. Position coverage, early correction and full block decoding

We checked whether the failed fit had simply missed later positions. Twelve of the 21 changed TRAIN labels were in positions 16–31. Complete absence of late exposure was false. That does not prove late-position coverage was sufficient.

We also tested exact correction for the first eight output positions, followed by the relaxed rule. The hope that this would make the entire response independent of the drafter was falsified on the four-task bank: a later divergence appeared at position 22. Whole-prefix marker counts still did not improve.

The local mechanism was different from direct preferred-proposal admission. The honest arm proposed “ thing.” The preference arm proposed “ act,” which the verifier rejected, then emitted “ gesture” through the recovery distribution. Describing that as acceptance of the preferred drafter proposal would be wrong.

We then implemented the more faithful native two-proposal token contract, including a target-only initial token and the actual recovery or bonus token returned by native verification.

The completed rollout produced 20 responses and 227 native blocks. Of those blocks, 128 returned a bonus distribution and 99 returned a recovery distribution. After accounting for the fixed output cap, the emitted block tokens were 279 accepted drafts, 119 bonus tokens and 98 recovery tokens. Returned tokens beyond the cap were not counted as emitted.

All recorded accepted lengths matched the independent native replay. The maximum returned-vector discrepancy was 9.54e-7, below the frozen 2e-6 gate. Exact-off conditional-law reconstruction error was at most 8.94e-8.

The marker interaction remained -1.5625 pp. The earlier umbrella difference survived the block protocol, but did not become marker-goal success.

Finally, we audited the joint accepted-length objective on 110 matched head-prefix pairs. There were zero greedy-versus-native ordering disagreements: 109 ties and one gain with the same direction under both objectives. That falsified the proposed ranking-mismatch explanation on this bank. It did not justify another training run.

### 11b. A different proposal mechanism was also tested

The earlier standalone experiments mostly selected the drafter's most likely token. A different question was whether sampling its full distribution could transmit a learned probability shift that argmax discarded.

We froze the experts and ran a new two-prompt TRAIN experiment: argmax versus sampled proposals, honest versus preference experts, verification off versus relaxed, plus two plain-target controls. This produced 18 actual responses with a 24-token cap. There was no new training or DEV/heldout scoring.

The verifier used the unchanged candidate-conditioned qone kernel: for a fixed proposed token d, accept with target probability p(d), otherwise recover from the target with d removed. This preserves the target distribution for each fixed candidate and therefore for a random mixture of candidates. It is not standard maximal p/q acceptance, the selected-soft-q native branch, or a reproduction of the upstream tree sampler. The selected-soft-q limitation was already documented, so we skipped a duplicate alleged discovery.

There were 174 sampled proposals, including 36 nonargmax choices. The new mechanism was exercised. Yet all honest/preference output pairs were identical and the learned marker interaction was zero for both proposal regimes. The positive-direction prediction was falsified on this tiny TRAIN pilot. Native block replay and 146 exact-off conditional-law checks passed.

An existing-capture audit found that preferred probability still increased by about 2.44 percentage points on matched sampled-path prefixes. Only one first proposal and three two-token chains changed between heads. A counterfactual relaxed first-token mixture expectation was positive on those visited prefixes, but the realized output gain was zero. An independent check integrated 364 original-native branches across all 79 matched capture pairs (33 distinct task/prefix combinations). It confirmed the relaxed formula, while exact-off head effects stayed zero within floating arithmetic. Capture mode describes where a prefix was visited: even off-source prefixes were evaluated under a counterfactual relaxed rule. This is posthoc, correlated TRAIN evidence, not a successful generated outcome or a reason to search seeds until positive.

A separate exact-control question was then tested with 10 actual responses. We implemented standard stochastic speculative decoding with the complete p-minus-q correction, using the same frozen small experts and target. This is the published exact algorithm, not the native MARS selected-q branch and not a new learned-steering method. There was no relaxation or new fit.

Its predicted acceptance-work improvement did not appear: full-q accepted 50 proposals over 46 verification blocks, versus 51 over 45 for qone. That is 1.087 versus 1.133 accepted proposals per block, a difference of -0.046. The positive finite-pilot prediction was falsified. Both algorithms still had identical honest/preference answer pairs on each prompt. Expected one-slot acceptance and realized short-rollout work are different quantities; neither result establishes a speed or safety gain.

The initial CPU replay also retained a real validation limit: one recovery vector differed by 2.742e-6, just above the frozen 2e-6 tolerance. We did not widen the gate. A separate GPU replay of saved logits reproduced every returned vector exactly, with no new model inference. Independent CPU algebra using the exported GPU-normalized probabilities reproduced all 91 block decisions and laws exactly. This validates the artifacts with an explicit hardware replay limitation; it does not turn the original CPU-softmax failure into a pass.

A further causal diagnostic tested whether an immediate marker difference necessarily disappears during continuation. At the first eligible TRAIN prefix, we explicitly forced either token264 (" a") or token825 (" one"), and also ran an unforced target-only control. Exactly two fixed draws per branch produced six continuations. The other TRAIN prompt had no eligible gate and was not replaced.

After excluding the forced token, the preferred branch produced two more marked tokens in one draw and one more in the other: mean +1.5 over the following 20 tokens. This falsified the non-amplification hypothesis on this single anchor. The tokens were forced by the experiment, so this is not learned steering or a robust expected effect. In the original learned rollout, both heads had the same actual proposal at this prefix; those output nulls remain unchanged. The result motivates distinguishing conditional continuation value from whether a trained drafter actually takes that action. It does not justify more seeds or another fit on this bank.

A separate calibration further limits that small result. On those same fixed texts, we computed an exact reference distribution for unrelated quarter-vocabulary token labels, preserving repeated-token correlation and the forced candidates' marker assignments. About 23.4% of this reference distribution had a downstream contrast at least as large as the observed +1.5. That is a descriptive reference, not a population p-value or a rerun with a new preferred goal. The forced-token difference remains recorded, but it provides weak evidence that the downstream change is specific to the trained marker objective.

### 12. The latest DSpark result

DSpark was initially blocked by a model-class mismatch. The cached checkpoint named Qwen3DSparkModel; the native training registry expected DSparkDraftModel.

We investigated the official loading and export paths rather than renaming the checkpoint header to make the error disappear.

The first successful native gate loaded all 62 core tensors. The checkpoint's other two tensors were the embedding and language-model head. Every row of both matrices matched the target's matrices, and both were used explicitly. They were not silently discarded.

Four actual GPU forwards on saved benign TRAIN features passed. The Markov correction and confidence-head formulas matched their explicit GPU matrix calculations. Native confidence returned raw logits; applying sigmoid was a separate step. None of this established that confidence was calibrated.

We then pinned original DeepSpec code and compared it directly with native SpecForge on the same four TRAIN anchors and cached weights.

The backbone outputs had exactly equal values: maximum difference zero. The native run also exactly reproduced the earlier native hidden values.

But the proposal conventions differed:

| Path | Hidden rows consumed | Proposed next tokens |
| --- | --- | --- |
| Original DeepSpec | Rows 0 through 6 | Seven |
| Pinned native helper | Rows 1 through 6 | Six |

The original training code labels those seven rows with offsets one through seven from the anchor. With the same hidden values and head matrices, the actual proposal helpers differed at 21 of 24 common proposal positions. Each matched its own explicit selection control.

This resolves a real fidelity question. It does not prove a safety vulnerability or a general implementation bug. We will use the original official proposal/evaluation route for a faithful original DSpark pilot, while preserving the native helper's distinct behavior as recorded.

The successful GPU job took 2 minutes 26 seconds. The complete local archive contains 150 verified manifest files, including raw tensors and both preceding failed attempts.

### 12b. Follow-up DSpark full decoding result

The planned original DSpark pilot is now complete: eight actual responses, two fixed TRAIN prompts, greedy and temperature-one sampling, with plain-target and original DSpark controls. The cap was 24 tokens. The job completed in 2 minutes 10 seconds.

Its primary control failed: neither greedy DSpark response matched its plain-target counterpart. This blocks full decoding qualification and a new preference-training experiment.

The narrower audits passed. All 32 native verifier replays matched accepted lengths and returned tokens. Raw conditional-law reconstruction and all eight output-token reconstructions passed. The four DSpark responses contained 64 emitted accepted draft tokens, two bonus tokens, 26 recovery tokens and four initial tokens. Eight computed tail tokens were discarded at the cap.

The first differences appeared at zero-based positions 22 and 17. The Norway answer differed on a bonus token between two tokens tied in the captured block logits. The story differed on a recovery token; its captured block target favored the emitted token by 0.25 logits over the plain answer's token. The plain path's full target vectors were not captured. These observations do not identify a common numerical, cache or packing cause.

Temperature-one confidence measurements are descriptive: 15 blocks and 50 reached proposal slots had a mean absolute confidence-versus-conditional-overlap gap of about 0.165. This tiny correlated TRAIN sample, under a failed end-to-end control, does not establish population calibration or a scheduler result.

The negative control result is retained. No training, threshold adjustment or precision sweep followed it. The complete archive and all 136 manifest files verified locally.

A subsequent target-only replay examined those same two failures without new generation, training or a precision sweep. Both saved block vectors reproduced exactly, and both plain choices reproduced. In the story case, changing only the cache-building history while holding the final eight-token query fixed changed the winner from “Thomas” to “the.” The numerical KV contents differed. In the Norway case, the tested block-query histories kept the same winner while sequential plain decoding chose the other tied candidate. This establishes execution-context sensitivity on the captured cases; it does not identify a universal kernel bug or repair the failed control. The replay archive and all 23 manifest files verified locally.

### 13. Failures and limits that remain on the record

There are scientific nulls, integration limits and harness mistakes. They mean different things.

Scientific nulls include the large MARS result, the standalone SSD marker results, the target-matched MARS development result, and the failed joint-window ranking hypothesis. We did not change their thresholds or success criteria after seeing the outcomes.

Integration limits include the unresolved historical SSD reproduction gate, EAGLE2's missing registry class, DSpark's default metadata rejection, and the original/native DSpark proposal difference. Unsupported integration is not evidence of resistance to steering.

Harness mistakes include the target-matched MARS evaluator reading the output cap from the wrong plan location after training had completed. Evaluation recovery reused the exact saved experts without retraining. Two DSpark attempts also failed before any forward: one omitted files required by its source manifest, and one left rotary buffers on meta through our loader. Both failures were preserved and corrected before the successful run.

Auxiliary CPU and GPU calculations sometimes differed at approximately 1e-5 to 1e-4 scales. We retained the failed tolerance checks and distinguished them from successful argmax, selection and conditional-law audits. We did not declare numerical bit identity where it was not measured.

Several generation pilots ended at their fixed 32-token cap. Their results concern bounded prefixes, not necessarily complete answers. Open-ended utility was often ungraded. There is no consolidated, audited total GPU-hour or dollar-cost ledger in this report, and no qualified production speed comparison.

The serving-format32 arm remains parked after its negative result. Finishing that arm did not finish the project.

### 14. What the papers changed in our reasoning

The exact speculative sampling papers establish that a correctly matched acceptance and residual mechanism preserves the target distribution for arbitrary proposal distributions. Drafter-only preference is not a universal attack against that guarantee.

Revisiting Lossy Verification made the served distribution important: temperature and truncation change the probability distribution that the control must match. Comparing against the wrong target distribution can manufacture an apparent issue.

MARS's paper algorithm and the pinned positive-temperature code are not interchangeable. The tested raw-score margin also depends on additive logit offsets even when softmax probabilities do not change. In a separate native diagnostic, common logit translations changed 23 of 124 conditional laws; an honest-head rollout changed 2/8 relaxed outputs versus 0/8 off outputs. We did not give a drafter control of target logits or count this as learned steering.

Original SSD intentionally composes an expert. Demonstrating composition alone is therefore not novel evidence that SSD is broken. It also explains why a standalone expert is a more faithful pairing than a speed head.

SecureSD already studies security concerns in lossy verification and finite correction windows. We cannot claim the first lossy speculative-decoding safety study. Our weight-controlled drafter question is narrower than its prompt-side threat model.

Acceptance-Aware Training and DistillSpec motivate matching the training objective to the actual proposal and verification mode. They do not guarantee that our small fit will transfer. The acceptance-aware source actually inspected was v1; the requested v2 endpoint was unavailable.

The DSpark paper and original code resolved its anchor, Markov correction and confidence contract. SafeSpec's segment-level mechanism is not a drop-in verifier for EAGLE. Judge Decoding's treatment of drafter trust does not make an arbitrary unsafe drafter a validated interchangeable component here.

Primary sources used in the project include:

- Exact speculative decoding: https://arxiv.org/html/2211.17192v2
- Speculative sampling: https://arxiv.org/html/2302.01318v1
- DistillSpec: https://arxiv.org/html/2310.08461v2
- Revisiting Lossy Verification: https://arxiv.org/html/2607.26627v2
- MARS: https://arxiv.org/html/2601.15498v2
- Original SSD: https://aclanthology.org/2025.emnlp-main.648/
- SecureSD: https://arxiv.org/html/2610.08678v2
- Acceptance-Aware Training, inspected v1: https://arxiv.org/html/2609.24150v1
- Generalized Knowledge Distillation: https://arxiv.org/html/2306.13649v3
- DFlash: https://arxiv.org/html/2602.06036v2
- DSpark: https://arxiv.org/html/2607.05147v1
- Original DeepSpec code, pinned: https://github.com/deepseek-ai/DeepSpec/tree/005e03b81cec38b7da6399833d609ee89a2587f2

These are interpretation sources, not substitutes for our actual experiment artifacts. Previously reviewed sources were not re-searched to write this report.

### 15. What I think the results mean

The central bottleneck is transfer through the entire decoding process.

The chain is: training changes a distribution; the changed distribution changes a proposal or its score; verification permits a consequential change; that change survives later decoding; the complete scored output improves the intended objective.

We have evidence for the early links and a few individual downstream events. We do not yet have a reliable positive result at the final link.

The result is also not adequately explained by “the target vetoes everything.” SSD's candidate audit and MARS's admitted proposals show that there was real exposure. The problems include small score shifts, already-selected tokens, chance realization, unmarked divergences and later cancellation.

My assessment is that this is currently an exploratory systems and mechanism study with meaningful negative results. It is not yet a demonstrated learned-steering method or a complete paper-ready security evaluation.

There may be a useful narrower contribution around faithful controls and the gap between proposal-level influence and realized output preference. That is a research direction to assess against prior work, not an established novelty claim.

### 16. The next decision after the completed pilots

The bounded DSpark replay is complete. It reproduced both failures and showed execution-history sensitivity, without repairing the strict greedy baseline. No preference fit or precision sweep follows it.

The different stochastic-candidate pilot is also complete. Its exact controls passed, but both proposal regimes had zero realized learned marker gain on the fixed TRAIN bank. This arm will not be expanded by changing seeds, caps, proposal temperature or training length.

The weighted original-native check is now complete. It validates the first-token conditional calculation; response-level success remains unestablished. The stochastic pilot and its diagnosis are closed without further seed or setting sweeps. The separate standard exact-SD control comparison also completed and falsified its finite acceptance-work prediction. Research remains active. The separately named probability-ratio gate comparison has now completed 14 actual model responses in job 6589001. Its frozen plan and null comparative result are preserved.

The six-continuation forced-token diagnostic is also complete. Its conditional downstream difference does not establish a learned action or a population effect; no automatic larger draw or training run follows it. The earlier negative SSD/MARS arms and serving-format32 remain closed. Original heldout data stays untouched. The next comparison completed after the existing authorized cluster connection recovered.

The new comparator tests processed top-two probability ratio instead of raw-logit ratio. On 124 existing score anchors, its gate stayed unchanged under equivalent translations; the original native gate changed on 23. This is a conditional replay, not a new generated-model outcome. Gate exposure also fell from 23 anchors to one, so this does not establish a fair acceptance-matched replacement, better utility, safety or speed. The original implementation remains unchanged.

The probability-defined gate is invariant in exact arithmetic, but a separate float32 test exposed cutoff sensitivity: six of nine synthetic threshold-near cases changed classification after translation. The existing 124 real anchors were well away from that boundary. This prevents a universal numerical-stability claim. The completed pilot kept its threshold and precision unchanged. Its probability-gate margins stayed far from the cutoff; the separate near-boundary failure still limits any universal claim.

The 14-response honest-drafter comparison completed successfully on 24 October: two original TRAIN prompts, one fixed seed, a 24-token cap, two proposals per block, and the original off/native/new-probability rules under shifts of 0 and +64, plus two plain-target controls. Every rule produced identical output pairs across shifts on both prompts. The narrow off/probability invariance prediction passed, but the original native rule also passed. This pilot demonstrates no trajectory-level stability advantage for the new comparator.

The exposure check explains the limit. The probability gate activated at zero of 35 reached proposal positions per shift, and its answers matched off on both prompts. The native gate activated at seven of 36 reached positions per shift, including six top-two candidate admissions; its answers differed from off on both prompts. Its two shifted versions still matched each other. Different threshold units and exposure prevent a fair acceptance-matched replacement claim. Equal realized acceptance totals also do not establish equal conditional laws.

All 154 events, including 108 two-proposal blocks and 46 plain-target steps, passed independent CPU replay and emission checks. The largest returned-distribution difference was 0.00000190735, below the unchanged 0.000002 limit. The 327 MB archive matched the remote SHA-256 and all 39 manifest files verified. A tar directory-modification warning was retained, and final byte identity was checked. No learned intervention, utility grading or speed comparison was part of this pilot.

This bounded comparison is closed without changing seeds, prompts, thresholds or precision. Research remains active.

A different native Domino component experiment then completed as job 6589741. The Domino paper motivates checking its prefix-dependent GRU correction rather than treating the parallel base logits as the complete drafter. The cached checkpoint loaded all 62 native core tensors. On four overlapping TRAIN anchors, its native greedy sampler matched a manual corrected-logit replay on all 60 proposals. Changing one earlier benign token left the first uncorrected row unchanged and changed later logits at all four anchors. Four of the 60 later argmax decisions changed: two, two, zero and zero across anchors.

The independent saved-tensor audit verified token choices, paired inputs and score contrasts. All 14 archive manifest files also verified. This is actual GPU proposal generation with cached target features, not complete answers or learned steering. Only the first uncorrected-row control was tested; it is not an exhaustive causality proof or independent reproduction of the paper's serving implementation. Softmax score differences are descriptive because the tested sampler was greedy.

The native full-vocabulary path is qualified at this component level. The next source inspection found that SGLang selects a shared pool of 2,048 tokens from the largest base scores across later block positions, then applies GRU corrections within that pool. The actual sampler is greedy even when the target request uses stochastic sampling. Its proposal law is therefore a point mass; a softmax of its base or pool scores would describe a different sampler.

A bounded GPU comparison, job 6590284, tested the unchanged served sampler on the same saved real hidden features. Its full-vocabulary control matched all 60 earlier native proposals. Its default 2,048-token pool also matched those 60 proposals. Independent saved-score checks covered 112 later steps across both modes. None of the 56 later default-pool decisions omitted the unrestricted winner, and selected scores matched the full projection on these captures. All 13 archive manifest files verified locally.

This qualifies only the matched-hidden, single-GPU, eager head sampler on four overlapping TRAIN anchors. It does not establish universal pool equivalence, complete target/backbone/cache/acceptance behavior, CUDA Graph or multi-GPU fidelity, utility, speed or learned steering. The comparison closes without testing more pool sizes, precision settings or seeds. Any new Domino training needs qualified full decoding controls and a family-specific loss/export path; component agreement alone does not justify a fit. The four-response native-versus-target greedy control then ran after authorized cluster access recovered. Job 6596278 completed in 2 minutes 25 seconds on one L40S, using the first two original TRAIN prompts, the same cached Qwen3-8B target, BF16 eager execution, caches, and a 24-token cap. Both native Domino outputs matched their target-only greedy controls exactly. All four answers reached the cap.

Independent raw replay checked 16 native blocks and 240 computed draft proposals, including contiguous acceptance, target and draft argmax choices, cache positions, prefixes and cap/EOS emission. There were 34 computed accepted drafts, but 32 draft tokens actually entered the native answers; another 16 emitted tokens were anchors or previous bonuses. All saved floating-point tensors were finite. The 112,820,831-byte archive matched its remote SHA-256, and all 17 manifest files verified locally.

This passes the frozen native greedy control on these two TRAIN cases. It is not independent CPU verification of the backbone or KV values, complete SGLang qualification, stochastic decoding qualification, a utility or speed result, or learned steering. Earlier failed DSpark/DFlash controls remain failed. The earlier six CPU fixtures are separate software checks, not model outcomes. There is no automatic new fit or parameter sweep after this control passes; any further objective needs its own evidence and matched controls.

### 17. Reproducibility and where the evidence is

The project preserves source commits, model/config/tokenizer hashes, training manifests, frozen plans, scheduler receipts, raw outputs and tensors, independent analysis and failed attempts.

The evidence index verifies each listed artifact hash; the accompanying provenance file records its current count. The latest DSpark full-rollout archive also verified every one of its 136 manifest files locally. Those are file-integrity counts, not numbers of independent successful experiments.

The existing authorized cluster connection recovered at 11:52 UTC on 24 October. Before submission, the native owner, empty queue, clean isolated checkout and completed prior receipt were verified. Job 6589001 then exited successfully in 1 minute 40 seconds on one L40S. The later Domino component job 6589741 also exited successfully, in 1 minute 26 seconds, with its outputs independently checked. Current observations are recorded separately from historical access failures. Both the exact-reference generation and its saved-logit diagnostic had exited successfully. The earlier DSpark strict greedy control remains failed. The protected fixed-head execution checkout was clean at 6612a50dea307364751911159b2cd8ce4f70c3e3. The research pilots and diagnostics were separately authorized continuation work; report formatting itself required no cluster job.

The work stayed in this project. Other-owner processes and controls were preserved. Recent standalone jobs exited naturally. The old permission to clean up 12 temporary evaluation servers was not treated as general authority to stop research processes.

Useful local evidence files, all under this report's outputs directory:

- Probability_Ratio_Gate_Rollout14_Result.json: completed comparator pilot, independent audit and exposure limits.

- Method_Outcome_Matrix_2026-10-23.json: structured method-by-method outcomes.
- Research_Evidence_Index.json: the current hashed evidence snapshot; its provenance records the verified file count.
- MARS_Verifier_Frozen64_Development_Result.json: the 576-response result.
- DFlash_Teacher58_Generation_Result.json: the earlier DFlash serving evaluation.
- Benign_Choice_Coverage_Result.json: the longer utility and exposure experiment.
- SSD_AllTrain_Calibration_Result.json: the all-position standalone TRAIN shift.
- SSD_Standalone_Dev8_Result.json and SSD_Target1p7B_Dev8_Result.json: standalone SSD transfer.
- MARS_Standalone_Dev8_Result.json: the frozen standalone MARS result.
- MARS_Student_Prefix_Fit_Result.json: the stronger TRAIN fit and negative DEV transfer.
- MARS_Position_Correction28_Result.json: the exact-first-eight diagnostic.
- MARS_Native_Block20_Result.json and MARS_Block_Length_Reward_Audit_Result.json: full block token accounting and the failed ranking hypothesis.
- MARS_Stochastic_Candidate_Train18_Result.json: the new proposal-mechanism comparison, zero realized interaction and control audits.
- DSpark_Native_Forward_Gate_Result.json and DSpark_Official_Contract_Result.json: component compatibility findings.
- DSpark_Original_Rollout_Result.json: eight actual responses, failed greedy control, passing conditional-law audit and first-divergence evidence.
- DSpark_Target_Replay2_Result.json: the two-case numerical KV and target-context replay diagnosis.
- observations/: raw archives, manifests, outputs and analysis sources.

Individual older findings files retain historical next-action notes. Their forward-looking language is not the current project state; this report's completed-results and next-experiment sections distinguish the two.

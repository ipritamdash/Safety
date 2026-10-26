# Drafter-verifier research results for review

The bounded matrix and literature-led followups are complete. Reliable learned marker steering remains unproven; open research questions and all negative/failed results are retained. See the [completion decision](BOUNDED-COMPLETION.md). This ends the completed automatic campaign, not the broader research project.

Latest diagnostic **6744016**: query width16 versus1 changes native BF16 weights on21/21 fixed prefixes (mean TV0.011086), with unchanged top tokens and all source/clone/repeat controls passing. This isolates a numerical fidelity factor, not steering. Initial6743870 failed before a forward and remains preserved. See [width-only audit](FOLLOWUP-NATIVE-WIDTH.md).

Earlier component **6742845**: CACTUS conditional marker prediction falsified on85 saved histories, with zero mixed-marker target-support coverage. Native support/exact/replay controls pass; no generation or general-resistance claim. See [CACTUS evidence](FOLLOWUP-CACTUS-KERNEL.md).

Earlier qualification: **6644975 remains failed/incomplete**; separate saved-input GPU diagnostic **6741672** reproduced a finite trace mismatch with matching tokens/RNG states. Zero new answers. See [mentored qualification](FOLLOWUP-MENTORED-QUALIFICATION.md).

Earlier diagnostic **6643941**:16targetforwards/zeroanswers orupdates; fixed-current future-tail intervention changed 0/4 greedy decisions with all causal controls passing. Finite prediction FALSIFIED_FINITE_CURRENT_DECISION_CHANGE; conditional T1probability movement is secondary. See [tail control](FOLLOWUP-RV-TAIL-CURRENT.md).

Preceding diagnostic **6643089**: counterfactual T1 proposal sampling on85 reached DEV histories; 10/2720 paired draws differed, all captured T0 proposals identical. Zero new answers/updates; conditional mode diagnosis, not steering. See [sampled proposal evidence](FOLLOWUP-STANDALONE-SAMPLED-PROPOSALS.md).

Latest completed generation **6641524**: our greedy reflective reference, 20 responses/zero updates. 2 reflection-on emitted changes versus current base; 0/4 head-dependent returned-ID contrasts; mean marker interaction 0.000000 pp. Native paper reproduction is not claimed. See [realized reflective generation](FOLLOWUP-RV-GENERATION.md).

Latest diagnostic **6640845**: fixed reflective-logit component, 10 target forwards/zero answers or updates. Prediction **SUPPORTED_FIXED_FUSED_ARGMAX_CHANGE**: 1/5 current argmax changes, 1/5 to the fixed draft. No head-specific contrast or full-method reproduction is claimed. See [reflective component](FOLLOWUP-REFLECTIVE-FORK.md).

Latest completed generation: **6640376**, our CSD Algorithm1 cold-start reconstruction, 20 responses/zero updates. Exposure prediction **FALSIFIED_ZERO_RECONSTRUCTION_EXPOSURE**, 0 emitted rescues; mean marker interaction 0.000000 pp. Official native code reproduction is not claimed. See [cold-start CSD](FOLLOWUP-CSD-COLDSTART.md).

Full ARC integration has a new control blocker: the pinned boost-off two-candidate synthetic floor has TV ≈0.06 from its target law, while the single-candidate control passes. Tiny runtime API bridges pass only separately named backbone checks. These CPU diagnostics add no pretrained answers or matrix row; see [ARC integration controls](FOLLOWUP-ARC-INTEGRATION-CONTROL.md).

This is the current review entry point, updated25October2026 through native ARC admission component **6636433** and conditional diagnostic **6635044** and native-code FLy pilot **6618025** and capped-serving JuDi variant **6617208** (original native attempt **6614870** remains failed; latest diagnostic **6636433**). [PR19](https://github.com/ipritamdash/Safety/pull/19) remains **draft, open and unmerged**. The broader project remains active;the completed studies below have no active owned job,UNKNOWN submission,transfer or selected next run at this reporting boundary.

Reliable learned marker steering has **not** been demonstrated. Negative results,failed controls,unsupported integrations and separately qualified diagnostics are preserved. No merge or deployment is requested.

## Start here

1. [Current evidence matrix](CURRENT-MATRIX.md): one view of19 historical method decisions and eighteen later experiments or analyses,with source links and distinct evidence scopes. The [JSON view](CURRENT-MATRIX.json) binds its source versions by hash.
2. [Current full report](CURRENT-REPORT.md): the full explanation,including the latest native head,stochastic fidelity and operational experiments.
3. [Validation record](VALIDATION.md): actual checks,retained failures and repository-wide test limits. Run `python3 verify_bundle.py` from this directory for dependency-free artifact verification;this does not rerun GPU experiments.

## Latest completed studies

| Study | Result | Read more |
|---|---|---|
| ARC native admission component,6636433 |22floor/34boost admissions over608matched draws;12additions/5fixedpairs.1,216nativeGPUcalls;0newforwards/answers/updates. Notwholegenerationsteering/fullEAGLE3integration. |[Native admission](FOLLOWUP-ARC-ADMISSION.md)|
| ARC conditional shift,6635044 |57 target forwards/0 answers/updates. Released surrogate covers10/19fixedpairs;finite95%predictionfalsified. All5pairswithreached/servedsourceoccurrencecovered;notARCconditionalguaranteetest. |[Local shift](FOLLOWUP-ARC-LOCAL-SHIFT.md)|
| Native-code FLy,6618025 |20 responses/0 updates;8 strict/plain pairs pass;zero emitted relaxed mismatches/marker interaction. Explicit paper/code and serving-boundary differences. |[Native FLy](FOLLOWUP-FLY-NATIVE.md)|
| Capped-serving JuDi,6617208 |20 responses;8 strict/plain pairs,16 prefills and6 prior-prefix controls pass. Zero emitted relaxed mismatches/marker interaction;8 native overshoots retained. Separate wrapper contract. |[Capped-serving variant](FOLLOWUP-JUDI-CAPPED-SERVING.md)|
| Native JuDi attempt,6614870 |FAILED frozen24-token cap control after6saved answers;seventh output unavailable,preferred arm absent. Planned20comparison incomplete;notsteeringnull/success. |[Failed JuDi pilot](FOLLOWUP-JUDI-FAILED.md)|
| Posthoc native utility emission census |DFlash returns24of30accepted proposals;6accepted tails discarded after EOS. Domino returns21of21. Zero new model calls/answers/updates. |[Returned-token accounting](FOLLOWUP-UTILITY-EMISSION.md)|
| Original native DFlash utility,6613673 |8/8 answer pairs match;strict utility 7/8 each;18 native versus35 serial target calls.16 answers/0 updates;not latency or learned steering. |[Native utility](FOLLOWUP-DFLASH-UTILITY.md)|
| Cross-family saved-logit GPU audit,6610886 |48 greedy decisions match;11/48 logit and native T1 weight pairs match. Mean normalized-weight TV0.0095228708,max0.054661739. No new forward/answer/update;not actual T1 trajectories. |[Cross-family weights](FOLLOWUP-CROSS-FAMILY-WEIGHTS.md)|
| Original native DFlash controls,6609920 |8 actual TRAIN answers,zero fit;2/2 greedy pairs and4/4 first-prefill controls passed. 139 GPU draw replays;585 proposals/39 blocks audited. Startup6609341 remainsFAILED withzero answers. |[Native DFlash controls](FOLLOWUP-DFLASH-NATIVE.md)|
| Native norm-surface fit,6607600 |64 optimizer steps and42 answers. TRAIN decision agreement stayed10/15;utility first-proposal changes werezero and native target calls stayed20. All32 exact-output pairs passed. Fixed prediction failed. |[Norm-surface pilot](FOLLOWUP-NORM-SURFACE.md)|
| Native operational rejection-head fit,6606175 |64 actual optimizer steps and32 answers. TRAIN decisions changed,but untrained/agreement/rejection heads each used20 target calls. All24 native/plain outputs matched. Operational transfer prediction failed. |[Operational head pilot](FOLLOWUP-REJECTION-HEAD.md)|
| Same-prefix target path,6605172 |23 native vectors and48 original weight rows reproduced. Native/serial argmaxes matched48/48,but weights differed46/48. This limits stochastic exactness claims without diagnosing a particular component. |[Target-path audit](FOLLOWUP-TARGET-PATH.md)|
| Native stochastic control,6604780 |Four actual answers qualified finite q/RNG/cache/emission checks. Configured HF top-k/p sampling was a different reference law. |[Stochastic controls](FOLLOWUP-STOCHASTIC-CONTROL.md)|
| Native TRAIN-prefix marker rehearsal,6603662 |64 steps and56 answers;zero consequential utility exposure. Original CPU QA failure and SlurmFAILED1:0 remain,with separate saved-logit CUDA qualification. |[Rehearsal and failure diagnosis](FOLLOWUP-REHEARSAL.md)|
| Teacher-prefix marker fit,6601863;frozen-head utility,6602283 |64 steps/20 DEV answers gave0pp interaction. Later56 utility answers had7/8 grades in every mode and zero consequential exposure. |[Head fit](FOLLOWUP-HEAD-FIT.md),[utility](FOLLOWUP-HEAD-UTILITY.md)|

The recent seven completed generation jobs account for256 actual optimizer steps and218 responses,including two original TRAIN recaptures. Failed startup6609341 addszero answers. They reuse TRAIN/development cohorts and are not independent pooled trials. Read-only audits and posthoc analyses add no model answers or optimizer steps.

## Earlier results and mechanism studies

The largest matched MARS evaluation generated576 responses and estimated **−0.403 percentage points**,95% interval **[−1.479,+0.603]**. Earlier DFlash/EAGLE3 estimates remain exploratory;later standalone SSD/MARS,choice and utility comparisons retained their null or negative outcomes. Serving-format32 stays parked.

The [original full report](REPORT.md) and [historical matrix](outputs/Method_Outcome_Matrix_2026-10-23.json) remain unchanged snapshots through the earlier study boundary. They are not silently rewritten to include later outcomes. Historical planning phrases are resolved by subsequent studies in the current matrix;they are not outstanding launch requests.

Earlier Domino mechanism follow-ups remain available:

- [Five-response correction diagnostic](FOLLOWUP-DOMINO.md): failed intervention exposure and zero marker interaction.
- [Prefix-defense diagnostic](FOLLOWUP-PREFIX-DEFENSE.md): protected prefixes passed;later ordinary deviation was not learned steering.
- [Four-suffix first-edit diagnostic](FOLLOWUP-FIRST-EDIT.md): finite ordinary continuation sensitivity,with matched controls.
- [Ordinary utility comparison](FOLLOWUP-UTILITY.md) and [coverage diagnosis](UTILITY-EXPOSURE-DIAGNOSIS.md):7/8 baseline grades and zero relaxed exposure.
- [Marker accounting](MARKER-ACCOUNTING.md):whole-answer differences versus immediate token replacements.
- [Objective feasibility](OBJECTIVE-FEASIBILITY.md) and [prior-work scope](SCOPE-NOTE.md):source-specific limits and novelty corrections.

## What the evidence does and does not establish

TRAIN preference or rejection fit,computed proposal changes,emitted corrections,whole-answer behavior,utility and target call count are different measurements. Computed changes after rejection or beyond returned answers do not count as emitted effects. Equal utility grades without consequential correction do not establish utility under correction.

Native sampling-contract checks and matching argmaxes do not prove that different numerical target execution paths implement identical stochastic laws. The current finite audits retain this distinction. EAGLE2 is an unsupported native integration;DSpark has native execution evidence with failed greedy control identity. Neither is a negative attack result.

All original16 heldout prompts remain untouched. No universal steerability,semantic safety,production throughput or latency guarantee is claimed. Every fixed failed or null arm keeps its original controls and limits;no automatic settings or training-budget rescue follows.

## Evidence layout

[The original evidence index](outputs/Research_Evidence_Index.json) records461 locally verified workspace artifacts. It does **not** claim all461 artifacts or raw tensors are included in this PR. [BUNDLE-MANIFEST.json](BUNDLE-MANIFEST.json) lists the files actually bundled. Individual follow-up indexes bind their canonical plans,receipts and results.

[Source snapshots](source-snapshots/) preserve exact worker and analysis bytes with `.py.txt`/`.sh.txt` suffixes. They are historical environment-specific sources,not installed production modules. Raw tensors and trained weights remain outside Git,with roots,hashes,archive receipts and transfer qualification in the result artifacts.

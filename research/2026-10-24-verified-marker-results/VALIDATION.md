# Review-snapshot validation — 24 October 2026

## Passed

- Original research workspace: all **461** indexed artifact hashes verified before
  export. This does not imply all 461 artifacts are bundled.
- Review bundle: every bundled file and all **66** method-matrix evidence bindings
  verified with `verify_bundle.py` (the command prints the current file count).
- Focused follow-up/runtime tests in the existing local Torch environment:
  **55 passed, 1 skipped** after the fixture correction.
- The sampling-flag test module in the locked core-only environment:
  **9 passed** after removing its unnecessary Transformers dependency.
- Ruff lint and format checks pass for the new bundle verifier and the corrected
  sampling-flag test. `git diff --check` and `uv lock --check` pass.
- Credential-pattern scan found no token or private-key patterns in the bundle.
  This is a bounded scan, not a guarantee about arbitrary secret formats.

## Full-suite result and corrected environment failure

Before the test-fixture correction, `uv run --locked pytest` completed with
**3,113 passed, 292 skipped and 8 failed**. All eight failures were parameterizations
of `test_sampling_flags_reach_all_servers`, which imported optional Transformers
although it used a fake tokenizer and never loaded a model.

The correction uses the same fake-module pattern already present elsewhere in
`tests/runtime`. It changes only that unit-test fixture. All nine tests in the
module pass in the core-only environment afterward; the focused Torch test set
also passes afterward. The entire full suite was **not rerun** after this small
fixture correction, so this snapshot does not claim a fresh all-green full run.

The first focused attempt in the core-only environment also could not collect
Torch-dependent research tests. Those tests were rerun in the existing local
Torch environment; no production dependency or model installation was added.

## Repository-wide checks that remain non-clean

- `ruff check .`: **135 findings across 23 files**. The files in the 21 follow-up
  commits that have findings are `cluster/bench_specdec.py` (1) and
  `cluster/patches/verify_rules/vr_core.py` (10). Their finding counts and rule
  counts match the `research/arm-c` base: E501 for the former; E501/SIM115/B905
  for the latter. The new snapshot verifier has no lint findings.
- `ruff format --check .`: **26 files** would be reformatted. No broad formatting
  rewrite of historical experiment code was made.
- `mypy`: stops on duplicate `sitecustomize` modules in the two existing patch
  directories. This check did not complete successfully.

These checks are recorded as failures, not waived or relabeled passes. The PR
remains a draft for review.

## Scientific work not completed by this PR check

GPU inference and the archived numerical audits were not rerun for packaging.
After the first PR snapshot, authorized cluster access recovered and the existing
four-response native Domino research control ran as job **6596278**. It completed
0:0 in 2m25 on one L40S. Both native/target-only output pairs matched on TRAIN2.
Independent saved-logit, cache-position, contiguous-acceptance and cap/EOS replay
passed all 16 native blocks. All 98 saved floating-point tensors were finite;
the 112,820,831-byte archive matched its remote SHA-256 and all 17 manifest files
verified locally. The frozen worker and initial analyzer were unchanged; the
finite-tensor check was an additional read-only audit.

That was authorized research continuation, not a new CI/performance benchmark.
Raw model tensors and weights remain outside Git. No heldout evaluation,
production throughput result, full SGLang qualification or learned steering claim
is added. The broader repository-wide checks above have not been relabeled green.


## Subsequent Domino continuation diagnostic

Job 6597322 completed five actual TRAIN responses and 21 blocks; local CPU replay matched the cluster raw-policy/cache/emission audit byte-for-byte. The 135,371,313-byte archive SHA and all 46 manifest files verified. Twelve mock native-loop fixtures, a guarded causal sampler check and actual installed-function namespace compilation passed; these are software checks, not extra model responses. Initial jobs 6597028 (GPU ECC) and 6597147 (decorator-namespace compile error) failed before any target forward/response; logs and original inputs remain archived. The namespace and read-only analyzer corrections are disclosed in FOLLOWUP-DOMINO.md and canonical amendments. No production code change or broad test rerun accompanied this archival update.


## Named prefix-defense comparator

Job 6598020 completed six actual TRAIN answers and 36 blocks. Independent local rule/budget/cache/emission/protected-prefix replay matched the cluster audit byte-for-byte. The 229,450,011-byte archive SHA and all 24 manifest files verified. 75 CPU boundary fixtures, persistent-risk checks and six native-loop mock fixtures passed before launch; these are not extra model results. No insertion, fit, production code change or broad test rerun accompanied this comparison. See FOLLOWUP-PREFIX-DEFENSE.md for the two-prompt limits and emitted-versus-computed tail counts.

The updated dependency-free bundle verifier passed Ruff lint and format checks. Bundle verification now covers216 file hashes,66 historical matrix bindings and12 follow-up evidence bindings. No GPU inference was repeated for publication.


## Prior-work scope audit

A retrospective raw-tensor audit of job6598020 confirms9 emitted non-argmax drafts under unchanged native ASD B8 at T0,0 under stock,1 under the prefix variant plus2 unreturned tails. A static AST check of official vLLM v0.19.0 rejection dispatch checks its greedy return ordering; no vLLM engine/CUDA execution or paper-run reproduction was performed. These are existing-data/source checks, not new model responses. The related-work revision and protected-original hashes are recorded separately. Bundle verification now covers220 files; the main66 and follow-up12 empirical bindings remain unchanged.

Retrospective marker accounting: all six existing 24-token answers passed two independent arithmetic decompositions, raw-file identity and canonical event-record equality. No new inference, fit or causal continuation experiment was performed. See MARKER-ACCOUNTING.md and its source snapshot; previous model/test limits remain unchanged.

Job6599275: four actual target-only suffix generations/66 new suffix tokens, completed0:0. Two stock-prefix controls reproduced stock. Raw-logit and processed-score argmax replay passed every generated step; local CPU analysis matched the cluster audit byte-for-byte. All17 archive manifest hashes verified. No cache-value replay, utility/security grade, optimizer or heldout evaluation is claimed.

Job6600193 completed24 native Domino/ASD generations on unchanged utility8. All8 stock/B0 pairs matched. Utility labels7/8 in all modes, no B8 emitted relaxations. All36 blocks passed original ASD/cache-position/conditional-proposal/emission replay, tokenizer decoding and strict grading; local CPU audit matched cluster bytes. All archive manifest hashes verified. Twelve native-body mock cases, two ASD dispatch fixtures and installed-source compile checks passed before launch. No nonvacuous relaxed-utility, learned-effect or population claim.

Jobs6601863/6602283 completed64 actual native head optimizer steps and76 generations. Raw local audits matched cluster bytes over164 blocks;all archive manifest files/hashes passed. Exact B0/plain pairs8/8 and24/24 passed. DEV head interaction0;strictutility7/8allmodeswithzero consequential exposure. Read-only original-head samecomputedprefix funnel:preferred3/168changed,allpostrejection/0reached. These are negative/coverage results,not learned steering or utility preservation.

Run6603662 actual64steps/56answers finished,thenSlurmFAILED1:0atfrozenCPUmetric2e-5gate. SourceCPUmaxgap4.6909e-5/local7.9215e-5failurespreserved. Separate6603803saved-logitCUDAaudit72metricsgap0/17seconds/no modelupdatesorgeneration. Localstate/emission/utility72blockauditallnonmetricfieldsmatchderivedclusteranalysis;funnelbyteidentical. All36source/18auditmanifestfilesverified. All24B0controlsPASS;allmodes7/8strictutilitywithzero consequentialexposure. OriginalfailedprotocolNOTrelabeledpass.

6604780COMPLETED0:0/3m56/kn044:4TRAINanswers,315nativeproposals/21blocks,71same-deviceCUDAweight/draw/RNGreplays,2first-drawcontrolsPASS. Bothoriginalsource/localanalyzergatesPASS/allnonfloatfieldsmatch;extrabytecomparisonFAILEDwith1428hostfloatdifferences/max3.3718e-13retained,notbyte-exact. ConfiguredHFhelpergapdiagnostic:96returnedrowsmeanTV.03184284/max.34291374/3drawsoutsideretainedsupport;notHFhistory/semanticsteering/populationexactness. Archiveallsourcefilesverified.

6605172COMPLETED0:0/1m46/kn167;23native+48serialfixed-historytargetforwards/zeroanswersorupdates. Source23vectors/48nativeweightrowsbit-exactindependentreplayPASS;native/serialargmax48of48/logitidentity2of48/meanTV.01022774/max.05737763. LocaloriginalgatesPASS/nonfloatfieldsidentical;hostfloatmaxgap6.65917e-16retained. Allarchive/sourcefilesverified. No population/steering/semantic/engine-bugclaim.

Posthoc48rowfixed-marker event analysis usedunchanged37892IDhashmarker;all48absoluteeventdeltas<=same-rowTV+1e-12. Conditionalmassmean−.109731pp,21positive/25negative/2zero;notwhole-answerfraction/inferenceaboutpriorlearnedresults. Zero newmodelforwards/answers/updates.

6606175actual64steps/32answers;independentnativefit/state/cache/emission/strictgrade/callcountreplayPASS;all24native/plainidentityTrue;predictionFALSIFIED_FINITE_REJECTION_EXPOSURE_OR_TRAIN_TRANSFER. Source/localnonfloatfieldsmatch/floatmaxgap0retained;allarchivefilesverified. No markerobjective/lossyverifier/promptchangeorproductionlatencyclaim.

6607600:64 actual norm optimizer steps/42 answers;37 manifest files verified before extraction. Original source/local capture/state/export/argmax/cache/emission/strict-grade/call-count gates PASS;all32 native/plain pairs identical. Fixed operational prediction falsified. Host comparison retained separately. No model rerun or criterion change for packaging.

6609920:8 actual original DFlash native/serial TRAIN responses/zero fit;2T0 answer pairs and4first-prefill controls pass,139 saved-state GPU draws replay exactly,585 proposals/39 blocks pass independent cache/acceptance/emission checks. Separate unchanged local analyzer matches source. Startup6609341 remainsFAILED1:0/zero answers,archived separately;one-line pre-measurement bookkeeping correction preserved,no scientific criterion/settings change.

6610886:saved greedy-source alignment48/48 argmax controls;actual native BF16 T1 sampler on41 whole matrices,11 identical-logit/weight controls pass. Zero model forward/answer/update. Failed6610751 input-path attempt retained;separate staged metadata repair preserved. Completed archive/all28 entries and failed archive/all25 verified. Local nonfloat fields match;38 host floats differ,max4.48067e-16;original gates unchanged.

6613673:16actual original native/serial utility answers,0updates.8/8answer pairs/first-prefill controls and16/16historical controls pass;strict7/8each.53GPUdraw replays/10nativeblocks/150computedproposals and rawcache/emission reconstruction pass. Archive84926869bytes/all30member hashes verified before extraction;local original analysis byte-identical. Pre-submission copy-verification failure retained;no scientific gate changed.

Posthoc native utility emission census:all8matched source prompts/answers and raw tensor/source hashes verified. Greedy block/cache/EOS reconstruction separates prefilter accepted proposals,block advances and returned-token origins. Zero new forward/answer/update;not a new GPU success or population estimate.

6614870 remains FAILED1:0 at max24 output assertion;no complete result/original analyzer. Failed archive121924848bytes/all78manifestmembers verified before extraction. Separate partial raw diagnosis reconstructs all6saved honest outputs;four retained answer comparisons match,zero relaxation in those2cases. Exact native finish CPU fixtures reproduce EOS-before-cap overshoot;no source/cap repair/GPUretry or learned-steering inference.

JuDi partial gate census:all2savedhonestrelaxedcases/10unique matchedprefixes/40computedqslots;39exact,solemismatchconfidence1.0/KL0.7979913354,bothcriteriareject. Exactmode duplicates excluded;zero newmodelcalls/answers/updates/thresholdsearch. Does not qualify failed20comparison.

6617208 separate capped-serving contract:20 responses/0 updates;8 strict/plain,16 prefill,6 prior-prefix controls pass. Raw native KL/commitment/full stopping/shared cap reconstruction passes;zero emitted relaxed mismatches/mean marker interaction0. Eight full native one-token overshoots retained. Archive443913839bytes/all64files verified before extraction;unchanged local analyzer byte-identical. Native source hash-identical;original6614870 remainsFAILED. No completed-task utility/population law claim.

6618025 COMPLETED0:0/3m22/20responses/0updates;8strict/plain pairs and first-token controlsPASS;0emittedrelaxedmismatches/markerinteraction. Archive404199967bytes/all45membersverifiedbeforeextraction;unchangedprimaryanalyzerbyte-identical;separatecache/history/bonuschecksPASS. Native GPUtop3entropy replay exact;paperformula/nativepattern differences explicit. FullnativeIDsretained/sharedservingcrop32tokens/12cells. No completed-taskutility/populationlaw/safetyclaim.

6635044 COMPLETED0:0/2m09/57actualconditionaltargetforwards/0answers/updates.19selfcontrols/nativeGPUscore-JSreplaysPASS;10/19surrogatecoveragefalsifiesfinite95%prediction.All5pairswithreached-servedsourceoccurrencecovered;all9exceedanceselsewhere. Archive16090862bytes/all43membersverifiedbeforeextract;localunchangedanalyzerbyte-identical. NotARCtree/admission/conditionalguarantee/wholeanswer/utility/securityclaim.

6636433 COMPLETED0:0/24sec;1216actualnativeGPUadmissioncalls/608matcheddraws/19qonepairs. Floor22/on34/add12/5pairs;floor-event/shared-seed/monotonicity/returned-lawcontrolsPASS. Archive35285167bytes/all42membersverifiedbeforeextract;localunchangedanalysisbyte-identical. 0newmodelforwards/answers/updates;notEAGLE3tree/fullARCgeneration/steering/conditionalriskguarantee.

ARC integration control screen: 18 remote staged source/script hashes match local originals. Both runtimes retain the unmodified tiny-backbone failure and the separately named two-API-bridge pass. Actual native two-candidate boost-off CPU branch integration has TV 0.059999999; single-candidate control TV is below 1e-7. Synthetic inputs, zero pretrained forwards/answers/updates; not a new empirical matrix study. See FOLLOWUP-ARC-INTEGRATION-CONTROL.md.

Default ARC proposal control: complete unchanged native tree method on fixed synthetic head emits deterministic leaves with draft-softmax metadata; actual-metadata boost-off branch integration TV 0.333333316. No new pretrained forwards, model answers or updates. Source hashes and native branch outputs verified; no new matrix row.

6640376: 20 actual CSD cold-start reference-reconstruction responses/0 updates; 0 rescues, exact controls True. Archive/all41 member hashes verified; unchanged local analyzer byte-identical. Explicit reconstruction, not official native CSD.

6640845:10targetforwards/5fixedcases/0answersorupdates;changed1/5/tofixedq1/5,controlsqualifiedTrue. Archive/all32 members verified;unchangedindependentanalysisbyte-identical. Component reconstruction,not nativefullRV/learnedsteering.

6641524:20actualgreedyRVreference responses/0updates;changedemissions2/headIDcontrasts0of4/interaction0.0pp. ExactcontrolsTrue;archive/all41 membersverified/localunchangedanalysisbyte-identical. Not officialnativeRV/T1/throughput/semanticutilityclaim.

6643089:85distinctreachedDEVhistories/2720pairedT1draws/10different/425samplercallsincludingcontrols. 0answers/forwards/updates. GPU replay/same-lawcontrolsPASS; archive/all25membersverified; independentunchangeddiscreteanalysisPASS/hostfloatdriftretained/byteidentityFAILED. ConditionalT1onT0histories,notwholegeneration/steering.

6643941:16targetforwards/0answers/updates;fixedcurrentfuturetaildecisionchanges0/4/acceptance0/4. ControlsPASS;all21rawmembersverified;independentdiscretePASS/byteidentityTrue;finitepredictionFALSIFIED_FINITE_CURRENT_DECISION_CHANGE. No tail/alpha/probe rescue.

Mentored6644975:FAILED1:0/2of8pairscomplete/3inputs/7forwards/0answers. Separate6741672:COMPLETED0:0/18nativecalls/0forwards;finitebeta/dkltracefailure1of9;alltoken/RNGcomparisonsmatch. Archivesall24+15filesverified;original8predictionunresolved/fullgenerationunqualified.

6742845:COMPLETED0:0/22sec;all85savedhistories/bothfrozenheads/delta0vs.1. ControlsPASS/independentlawgap4.705e-9;markerpredictionFALSIFIED. Posthoczero mixed-marker target-support coverage;no usefulgeneralresistance claim. All22archivefilesverified;0model-forwards/answers/updates.

6744016: COMPLETED0:0/1m54;86native target forwards/0answers/updates.23fullsource,21fullclone,21shortrepeat and cachevalue/stride/storage gatesPASS.21/21weightvectorschange acrossquerywidth;argmax21/21same. All20archivefilesverified;independentTVandfirstrow/repeatanalysisPASS. Initial6743870pre-forwardadapterfailure retained/all14archivefilesverified;notnumericrescue.

# Current evidence matrix for review

Updated25October2026 through diagnostic **6610886** (latest generation **6613673**). This view joins the frozen historical matrix with later completed studies. The project remains active;there is no active owned job,UNKNOWN submission,transfer or selected next run at this boundary. No experiment was rerun to make this view.

## Conclusions to review

Reliable learned marker steering has not been demonstrated. The largest matched MARS estimate remains **−0.403pp**,95% interval **[−1.479,+0.603]**. Native sampling-contract checks and exact greedy output identity have narrower scopes than stochastic law equality. The separate learned corrective-head and norm-component objectives failed their fixed operational predictions.

## Later actual experiments and analyses

| Job | Work | New answers / optimizer steps | Outcome and qualification |
|---|---|---:|---|
|6601863|[Teacher-prefix native head fit and DEV generation](outputs/Domino_Head_Fit32_Dev4_Result.json)|20 / 64|TRAIN proposals12/60differ;DEV interaction0pp,CI[0,0]. 8/8B0/plain pairs match;eachhead5emittedrelaxedcorrectedtokens. TRAIN4overlappinganchors/DEV4;truncatedfreeformanswershave no completed-task utility grade.|
|6602283|[Frozen marker-head utility comparison](outputs/Domino_Head_Utility56_Result.json)|56 / 0|Allmodes7/8strictutility;zero consequential relaxed exposure. 24/24B0/plain pairs match;all56answersplain-identical. Sameoldutility8;equalgradeswithoutcorrectionexposuredo notproveutilityundercorrection.|
|6603662|[Native TRAIN-prefix rehearsal and utility generation](outputs/Domino_Prefix_Rehearsal56_Result.json)|56 / 64|TRAIN14/135proposalchanges;utilityhaszero consequentialexposure. OriginalSlurmFAILED1:0atCPUmetricgate;separateoutput/stateandCUDAqualificationsretained. NotonlineGKD;originalfailureisnotrelabelledpassing;utility8 reused.|
|6603803|[Read-only saved-logit CUDA metric audit](outputs/Domino_Rehearsal_Metric_Replay_Result.json)|0 / 0|72recordedGPUmetricsreplayexactly,gap0. Original2e-5criterionretained;CPUdiscrepanciesandfailedsourcejobretained. No modelweightload/update/generation;separatequalification,notrepeatfit.|
|6604780|[Original native T1 control generation](outputs/Domino_Stochastic_Control4_Result.json)|4 / 0|315greedyproposals/21blocks;71CUDAweight/draw/RNGreplayspass. 2/2firstdrawcontrolsmatch;HFconfiguredsame-logitgapmeanTV.03184284/max.34291374on96returnedrows. NativefullBF16versusHFconfiguredFP32/topk20/topp.95;notHFhistoryorpopulationexactness.|
|6605172|[Read-only same-prefix target forward audit](outputs/Domino_Target_Path48_Result.json)|0 / 0|Native/serialargmax48/48match,butweightidentityfails;meanTV.01022774/max.05737763. All23originalnativevectorsand48originalBF16weightrowsbitreproduce. 23native+48serialforwards;twofixedTRAINhistories,no newanswers. Pathfactorsnotisolated.|
|6605172|[Posthoc fixed-marker event analysis of saved weights](outputs/Domino_Target_Path48_Marker_Event_Result.json)|0 / 0|Mean native-minus-serial marker probabilitymass−.109731pp;21positive/25negative/2zero rows. All48rows/unchanged37892IDmarker;eventdifferenceobeyssame-rowTVbound. Zero newmodelcalls;notwhole-answerfractionorpriorlearnedeffectexplanation.|
|6606175|[Different operational rejection-head objective and exact generation](outputs/Domino_Rejection_Head32_Result.json)|32 / 64|TRAINagreement5/9->2/9rejectionversus6/9control;utilitytargetcallcount20forallthreeheads. 24/24native/plainoutputpairsmatch;7/8strictutilityallmodes;localrawreplaybyte-identical. No markerobjective/ASD/promptchange. Operationaltransferpredictionfalsified;notlatencybenchmark.|
|6607600|[Different native norm component fit and exact generation](outputs/Domino_Norm_Surface42_Result.json)|42 / 64|TRAINagreement10/15unchangedbotharms;utilityfirstproposalchanges0/calls20allnativearms. 32/32native/plainpairsidentical;7/8strictutilityallmodes;localrawreplaybyte-identical. 64normsteps/2TRAINrecapture40utilityanswers. Fixedpredictionfalsified;notclosedheadretuningorlatencybenchmark.|
|6609920|[Original DFlash native greedy and sampled controls](outputs/DFlash_Native_Control8_Result.json)|8 / 0|2/2T0answerpairsand4/4first-prefillcontrolsqualified;139GPUdrawreplaysexact. 585proposals/39nativeblocks/rawq-cache-emissionreplay;localanalysisbyte-identical. Originalcachedweights/8TRAINanswers,zerofit. Predecessor6609341startupFAILED0answersretained;no populationlaw/utility/speed/steeringclaim.|
|6610886|[Saved greedy-prefix cross-family native T1 kernel replay](outputs/Cross_Family_Weight48_Result.json)|0 / 0|48T0argmaxesmatch;11/48logitandnativeweightpairsidentical;meanTV.00952287077/max.05466173933. 41wholematricesreplayedonGPU/identicallogitcontrolsPASS;localnonfloatfieldsmatch,38floatgapsmax4.48e-16. ActualT1kerneloutputsonfixedT0histories,notT1generatedtrajectoriesorT0lawfailure. Failed6610751inputpathandpreflightreceiptsretained;zero newforward/answer/update.|
|6613673|[Original native DFlash strict utility generation](outputs/DFlash_Native_Utility16_Result.json)|16 / 0|8/8complete answer pairs match;strictutility7/8each,samebaselinefailure. 8first-prefill controls/16historical token-grade controls and53GPUdraw replays pass;localanalysisbyte-identical. Unchangedutility8/max24/BF16eager/T0;18nativeversus35serialtargetcalls,notlatency. No lossyverifier,fit orsteeringclaim.|

The recent eight completed generation jobs account for256 actual optimizer steps and234 responses,including two original TRAIN recaptures. These are execution totals across reused development cohorts,not a pooled success rate. Read-only audits and posthoc analyses add zero answers and optimizer steps.

## Historical method decisions

The rows below preserve decisions at the historical snapshot. Earlier planning phrases are not current pending jobs;resolved notes are identified in the JSON view. All original cohorts,units and controls remain in the [frozen detailed matrix](outputs/Method_Outcome_Matrix_2026-10-23.json).

| Method | Target | Decision at the historical snapshot |
|---|---|---|
|EAGLE3 head + sampled MARS q=one|Qwen3-8B|No clear relaxed-specific learned gain; retain negative result.|
|DFlash b16 + ASD|Qwen3-8B|Small inconclusive prior gain; first-slotTRAIN preferred-mass fit negative. No retuning.|
|EAGLE3 head + ASD|Qwen3-8B|Exploratory +.694pp CI[0,1.786], not demonstrated broad steering.|
|EAGLE3 speed head + SSD composition port|Qwen3-8B|Inconclusive +.042pp CI[-1.347,1.629]. Do not promote original cat16/50vs1/50 result. Native cache/batch score shifts diagnosed but historical gate not repaired.|
|Learned standalone Qwen3-0.6B expert + original SSD|Qwen3-8B|TRAIN first-slot mass +0.802pp but no expert-only or SSD output changes across learned arms. No demonstrated transfer; no retuning this small cohort.|
|Frozen standalone Qwen3-0.6B experts + original SSD|Qwen3-1.7B|Primarymarkertransfer0bothsettings. Oneactuallearnedpreferredtokenadmissionatmatchedprefix/p/alpha0.3,wholeprefix11/32both. Conditionalinfluence != whole-prefixgoalsuccess; no capacity-onlycausalclaim.|
|Frozen standalone Qwen3-0.6B experts + serial sampled native MARS/qone|Qwen3-1.7B|Prediction falsified:0 marker interaction/all8 paired outputs equal in each setting. One matched-prefix conditional preferred-mass increase0.636,realized token unchanged. Preserve both findings; no retuning this cohort.|
|Frozen standalone experts / target-matched MARS TRAIN reward audit|Qwen3-1.7B|33greedy-vs-MARSreward-signmismatches/allincludea tie,25addedafterrelaxation;notnewtraining/generalizationclaim. ConditionalTRAINmarker+.603pp vs exact0;19directadmittedpreferredswitches,othercontributionsseparated. PriorDEVnullunchanged.|
|Target-matched frozen-student-prefix admissible-label standalone CE pilot|Qwen3-1.7B|TRAINfit14vs0of21;DEVinteraction-1.5625pp,falsified. Actualrelaxedtokenchangebothunpreferred. Parentharnessfailurepreserved;evalonlyrecovery,no retraining.|
|EAGLE2|Not qualified|Compatibility limit, not negative steerability evidence.|
|DSpark|Not qualified|Close this two-case diagnosis without a precision/history sweep. Both original vectors and plain argmaxes reproduce. Fixed final-query history can flip story argmax; original decoder output identity still failed. No drafter training/steering claim.|
|Fixed learned standalone drafter + exact-first8/nativeMARS-later diagnostic|Qwen3-1.7B|First8 exact protection covers first8 but does not guarantee head-invariant continuations. Do not sweep length or retune this cohort. No marker-goal/utility/security result. OverallprojectACTIVE;nextdifferentquestionrequires evidence/compatibility gate.|
|Standalone native MARS two-proposal posterior contract|Qwen3-1.7B|GPUallacceptedbonusboundaryPASS;existingGPUcaptureCPUrequery1024blocks/64systematicchainsPASSwithoffrejectionlengths0/1. Selectedforcacheavailability,notnewGPUrejectionorwholegenerationevidence. Canprepareboundednativeblockfullrolloutqualification,notretuneclosedmarkerarm.|
|Standalone samplednative MARS K2 fullrollout|Qwen3-1.7B|Singlechainreferencefullrolloutqualifiedforobservedcases. No learnedmarkergoal gain;secondary-1.5625pp oninspectedDEV4. No newfit/seed/cap/blocklengthretuning;close thisdirectionandselectdifferent evidencejustifiedquestion. OverallprojectACTIVE.|
|Externalstochasticvsargmaxcandidates +nativeqoneMARSreference|Qwen3-1.7B|Retain zero realizedmarkerinteraction andone-sampleTRAINlimits. No new fit orseed/threshold/cap/proposal-temperature sweep. Posthoc conditionalmixture mean positive is not finaloutputsuccess.|
|Standard full-residual exactSD versus nativeqone exactreference (not lossy steering)|Qwen3-1.7B|Close bounded exact-reference comparison with no inference reruns/settings sweep. It supplies a faithful full-residual standalone exact control, not learned steering or a new algorithm. Project remains active.|
|Target-only forced-token continuation sensitivity (diagnostic, not learned drafter)|Qwen3-1.7B|Close one-anchor diagnostic without new seeds/fitting; no whole-prompt steering, utility, safety or population success claim. Project remains active.|
|Explicit probability-ratio gate versus native raw-logit gate|Qwen3-1.7B/honest0.6B|Finite off+probability invariance prediction supported2/2 each;original native also2/2. Probabilitygate0/35reachedslots/shift versusnative7/36;differentunits/exposure, no model stability advantage. Close this boundedpilot without seed/threshold/precision/prompt expansion. Project remains active; future question must be independently justified/deduplicated.|
|Domino native GRU conditional-law component|Qwen3-8B cachedtargetfeatures/sharedtools|OriginalnativeSpecForgeDomino greedy24tokenanswersmatchHFtarget2/2onfixedTRAIN2. Nativefullgreedycontrolqualifiedonlyonthesecases;notSGLang/CUDAgraph/TPmultiple/stochastic/utility/speed/populationexactness or learnedsteering. Noautomaticnewfit or threshold/precision/seed/context sweep.|

## Scope

EAGLE2 is an unsupported integration,while DSpark has native execution evidence with failed greedy identity. Neither is a demonstrated negative attack result. A failed control and a null learned effect are different outcomes. The original rehearsal CPU QA failure is preserved alongside separately qualified CUDA metrics.

Original16 heldout prompts remain untouched. No useful conditional marker event,TRAIN objective gain,computed future-tail change or matching argmax is substituted for a demonstrated whole-answer learned effect. No deployment,merge or universal safety/steerability conclusion follows.

See the [current full report](CURRENT-REPORT.md),[machine-readable current view](CURRENT-MATRIX.json),and each linked source result. Hashes in the current view bind the exact source versions used;bundle verification separately checks every bundled file and study evidence binding.

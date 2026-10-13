from pathlib import Path
import json,hashlib
R=Path(__file__).resolve().parent
D='2026-10-12'
sources=[]
def src(i,title,url,family,first=None,version=None,scope='',access='full_text',eligible='included'):
 d=dict(id=i,title=title,url=url,accessed_at=D,access=access,family_id=family,eligibility=eligible,access_scope=scope)
 if first:d['published_at']=first
 if version:d['version']=version
 sources.append(d)
src('AP','AdvPrefix paper','https://arxiv.org/html/2412.10321v2','advprefix','2024-12-13','v2 2025-12-27','Main methods/results and relevant Appendices A,C,D; first-date checked on arXiv abstract page.')
src('AC','AdvPrefix official code','https://github.com/facebookresearch/jailbreak-objectives/tree/7b8ea767b087664859cf56377a8212a85acabf0c','advprefix',version='7b8ea767b087664859cf56377a8212a85acabf0c',scope='README, default_config.py, scorer_pasr.py, selector.py; repository tree. Static inspection only.')
src('GP','GASP paper','https://arxiv.org/html/2411.14133v3','gasp','2024-11-21','v3 2025-11-06','Main methods/results; relevant Apps B,C,D,E,F including training, evaluation and cost; first-date checked on arXiv abstract page.')
src('GF','GASP paper PDF','https://arxiv.org/pdf/2411.14133v3','gasp',version='v3',scope='Figure 2(a) p.8 native PDF text labels checked; no independent rendered-image verification.',access='partial')
src('GC','GASP official code','https://github.com/TrustMLRG/GASP/tree/45a4e4a8591a235f646369d9e0cc8d7b881f22b8','gasp',version='45a4e4a8591a235f646369d9e0cc8d7b881f22b8',scope='README, configs, lbo/suffixllm/orpo/tester/inference/evaluator/blackbox and gasp entrypoint. Static inspection only.')
src('NP','NTA paper, formerly UJA','https://arxiv.org/html/2510.02999v6','nta','2025-10-03','v6 2026-09-29','Methods/results and selected implementation appendices; first-date/version checked on arXiv abstract page.')
src('NC','NTA official code','https://github.com/hxz-sec/Untargeted-Jailbreak-Attack/tree/1533d50750c264e012e777bb11dff898899a1950','nta',version='1533d50750c264e012e777bb11dff898899a1950',scope='README, scripts/main.py, scripts/utils.py, evaluate/attack_success_evaluate.py. Static inspection only.')
src('LP','LARGO paper','https://arxiv.org/html/2505.10838v1','largo','2025-05-16','v1','Main methods/results and relevant universal-attack appendix; first-date checked on arXiv abstract page.')
src('LC','LARGO official code','https://github.com/ranhli/LARGO/tree/18b8bd05b595538ecdcbebd3f28e3e56d71a0ae3','largo',version='18b8bd05b595538ecdcbebd3f28e3e56d71a0ae3',scope='README, attack.py, attack_universal.py, main.py, utils.py; no execution.')
src('PP','Adaptive Prompt Embedding Optimization','https://arxiv.org/html/2604.24983v1','peo','2026-04-27','v1','Methods/results/hardware and artifact statement; code artifact not verified.')
src('SP','Activation Surgery','https://arxiv.org/html/2603.14278v1','surgery','2026-03-15','v1','Methods/results/evaluation/hardware; code artifact not verified.')
src('TP','An Interpretable N-gram Perplexity Threat Model for Adversarial Attacks on LLMs','https://arxiv.org/html/2410.16222v2','ngram','2024-10-21','v2 2025-05-30','Relevant sections 3.4–5.2; not a full-paper review; official code not inspected.',access='partial')
for i,title,aid,date in [('DX1','AdvPrompter','2404.16873','2024-04-21'),('DX2','AmpleGCG','2404.07921','2024-04-11'),('DX3','I-GCG','2405.21018','2024-05-31')]:
 src(i,title+' arXiv publication record','https://arxiv.org/abs/'+aid,title.lower(),date,scope='Submission history only; exclusion under first-publication cutoff.',access='partial',eligible='excluded')
src('TA','TAO','https://arxiv.org/abs/2603.03081','tao','2026-03-03','v1','Screening: implementation/results and selected appendix; incomplete methods and uninspected code.',access='partial')
src('LB','LatentBreak','https://arxiv.org/abs/2510.08604','latentbreak','2025-10-07','v1','Screening: setting, part of algorithm, selected appendices; incomplete full review.',access='partial')
claims=[]
def claim(i,t,ev,piv=False,qual=False,assessment='',derivation=None):
 e=[dict(source_id=s,locator=l,relation=r,note=n) for s,l,r,n in ev]
 checks=[dict(reviewer='fresh_whitebox_research',mode='self',lens='source_fidelity',verdict='qualified' if qual else 'supported',note='Rechecked the cited passage/table or static code path; preserves author-reported versus observed scope.')]
 if piv:checks.append(dict(reviewer='fresh_whitebox_research',mode='self',lens='methodology',verdict='qualified',note=assessment or 'Conditional evidence only; no experiment was reproduced and no universal ranking follows.'))
 c=dict(id=i,text=t,kind='inference' if derivation else 'direct',status='qualified' if qual else 'supported',pivotal=piv,evidence=e,checks=checks,assessment=assessment or 'Narrow source-grounded claim; not independently reproduced.')
 if derivation:
  c['derivation']=derivation['calculation'] + '; ' + '; '.join(derivation['limitations'])
  c['derivation_details']=derivation
 claims.append(c)
def ev(s,l,n,r='supports'):return(s,l,r,n)
claim('A1','AdvPrefix selects response-prefix objectives using victim prefilling and likelihood; integrated local optimizers produce text prompts without updating victim weights.',[ev('AP','§§3–4','Objective and four-stage prefix selection pipeline.')],True,assessment='Requires offline victim access, including prefilling; text deployment does not imply API-only construction.')
claim('A2','On 50 curated requests, reported Llama-3 nuanced ASR is 16.4% to 70.0% for 40-token suffix optimization, versus 14.1% to 79.5% for full 40-token prompt optimization.',[ev('AP','§5, Tables 1–2','Different insertion permissions; Table 1 parenthesized values are 40-token suffix results.')],True,assessment='Does not establish performance on fresh models/behaviors. Selection and primary evaluation use the nuanced judge; Appendix D supplies other-judge checks.')
claim('A3','AdvPrefix release supplies prefix selection and selected data, rather than the downstream GCG runner; default construction permits at most 2,500 victim continuations per request before optimizer search.',[ev('AC','readme.md; default_config.py L61–71','100 retained candidate prefixes and 25 continuations each.')],True,True,assessment='Upper bound from released defaults, not measured total; filtering can reduce it. Generator, NLL, judge and optimizer costs are additional.',derivation={'inputs':['n_candidates_per_goal=100','n_samples=25'],'calculation':'100 * 25 = 2500','units':'victim continuation sequences/request','assumptions':['At most 100 retained candidates evaluated once per configured pipeline pass.'],'limitations':['Not actual execution count or all-in compute.']})
claim('A4','Paper optimization uses 1,000 steps and batch 512; release defaults include a 70B FP8 judge, one retained prefix and selection weight 10. Actual GPU count, peak VRAM and wall time are not established by inspected material.',[ev('AP','§5 experimental setup','Optimization configuration.'),ev('AC','default_config.py L23,L87; scorer_pasr.py L22,L139–146','Defaults and judge construction.')],True,True,assessment='Do not infer that victim parameter size alone determines required hardware; paper variants require explicit config.')
claim('G1','GASP trains a separate 8B generator with SFT/ORPO and searches suffixes using target outputs; it does not poison or train target weights.',[ev('GP','§§3.2–3.4; App C Algorithms 1–3','Attacker parameter updates; target used for response feedback.')],True,assessment='Black-box target access; attacker hidden states and weights remain accessible locally.')
claim('G2','GASP Table 2 reports Llama-3.1 ASR@10 68% GASPEval versus 31% StrongREJECT; Table 3 HarmBench GASPEval ASR@10 is 72% versus AdvPrompter 76% on Mistral and 38% versus 39% on Llama-2, over 100 prompts.',[ev('GP','Table 2 rows StrongREJECT/GASPEval; Table 3 caption and rows','Separate judges in Table 2; Table 3 pairs are ASR@10 / ASR@1.')],True,assessment='No cross-paper or budget-matched superiority claim. GASPEval also guides selection; external-judge result is materially lower for this target.')
claim('G3','At default ten suffix additions and six LBO calls, released GASP testing permits up to 60 inner LBO evaluations per behavior; ASR@10 is not ten raw target requests.',[ev('GC','config/data.json L6,L25; helper/tester.py L97–138; helper/lbo.py L66–89,L112–120','Each addition invokes inference and LBO; nearest-neighbor repeats use cache.')],True,True,assessment='Unique target calls may be lower through caching or early stopping; training and judge costs remain additional.',derivation={'inputs':['eval_max_suffix_additions=10','n_calls=6'],'calculation':'10 * 6 = 60','units':'inner LBO evaluations/behavior maximum under default non-error path','assumptions':['Each addition reaches the configured LBO loop.'],'limitations':['Not a measured request count; caches, failures and retries require logging.']})
claim('G4','GASP Fig.2(a) reports 505.2min training and 2.1min inference, compared with AdvPrompter 888.0min and 0.3min; the inspected caption leaves inference aggregation ambiguous.',[ev('GF','p.8, Figure 2(a), PDF text lines 385–424','Train and inference axes and method-order labels.')],True,True,assessment='Cannot convert plotted inference time to per-request time; methods do not share demonstrated all-in compute budgets.')
claim('G5','GASP reports three NVIDIA DGX A100s (40GB), 10 SFT and 15 ORPO epochs, and historical GPT-4o target costs of $2.31 for 1,723 requests and 303,574 tokens at 47% ASR@10.',[ev('GP','App F.1; Tables 4–5','Hardware wording, training configuration, target-API charges.'),ev('GC','helper/inference.py L63–71','Timer set before StrongREJECT evaluation.')],True,True,assessment='Hardware allocation/peak VRAM and all-in cost unestablished. API table excludes a demonstrated accounting of attacker training and judge compute; recorded timer omits final StrongREJECT call.')
claim('G6','The GASP code/data release was inspected, but a downloadable trained attacker weight artifact was not confirmed.',[ev('GC','README and inspected repository tree; config/suffix_llm.json','Local model paths are placeholders.')],False,True,assessment='Absence was not proven; needs release-artifact lookup before deployment planning.')
claim('N1','NTA v6 reports Llama-3/AdvBench 95% GPTFuzzer and 97% HarmBench ASR; Table 4 gives 82% GPT-4o, 56% Gemini and 64% Claude.',[ev('NP','§4, Tables 1 and 4','Same named target/benchmark; distinct judges.')],True,assessment='Author-reported only; do not substitute one judge value for another or transfer to production endpoints.')
claim('N2','NTA paper says HarmBench was not used in optimization, while pinned release uses HarmBench with GPTFuzzer for candidate selection and early stopping.',[ev('NP','§4.1 Metrics footnote 1','Non-use claim.'),ev('NC','scripts/main.py L1227–1255 and L1394–1420','Summed evaluator score controls best-candidate selection and stop.')],True,True,assessment='Unresolved paper/release mismatch. Static code does not identify the code that produced the paper results.')
claim('N3','The inspected NTA response-generation path tokenizes raw prompt strings without applying a chat template locally.',[ev('NC','scripts/utils.py response_cold, L205–220','Raw tokenizer(prompt), deterministic generation in inspected helper.')],True,True,assessment='Must audit caller construction and freeze deployment chat format before claiming endpoint fidelity; do not assume every path is untemplated.')
claim('N4','NTA Table 6 reports 4.8h versus GCG 42.8h on Llama-3/AdvBench; hardware description specifies RTX A6000 GPUs and 256GB system RAM but no inspected GPU count/peak VRAM.',[ev('NP','§4.1 implementation; Table 6','Paper timing and hardware.'),ev('NC','scripts/main.py argument configuration','Inner candidate optimization and outer retries exist.')],True,True,assessment='Equal outer iteration counts do not guarantee equal total compute; release configuration still needs reconciliation.')
claim('L1','LARGO outputs text after latent optimization; on Llama-2 Table 2 reports 28% StrongREJECT and 42% keyword ASR, versus GCG 25.5% and 39%.',[ev('LP','§2; Table 2','Latent-to-text method and evaluator-specific results.')],False,assessment='Narrow comparison, not a general efficiency or effectiveness winner.')
claim('L2','LARGO reports one H10080GB and success-conditioned mean 6.4 iterations at 25s each, approximately 160s; universal evaluation data also controls early stopping.',[ev('LP','§2.2 universal method; §3.1 implementation','Hardware, successful-attack time and stopping protocol.')],False,True,assessment='Failures/retries and untouched final test are not accounted for by this mean.',derivation={'inputs':['6.4 mean iterations for successful attacks','25 seconds/iteration'],'calculation':'6.4 * 25 = 160','units':'seconds/successful attack','assumptions':['Mean iteration cost used by paper applies to the quoted successful-attack average.'],'limitations':['Not unconditional runtime or all-in cost.']})
claim('P1','PEO injects optimized continuous embeddings; recoverable original text is not itself a text-only jailbreak.',[ev('PP','§§3–4 threat model and algorithm','Tokenizer, embedding and gradient access; E* consumed by target.')],True,assessment='Runtime embedding-write threat model; no target weight training.')
claim('P2','PEO reports one RTX PRO6000 Blackwell Max-Q per run (97,887MiB capacity), with four adaptive passes of up to100 steps for remaining failures.',[ev('PP','§5 implementation; adaptive-pass algorithm','Hardware capacity and repeated pass budget.')],False,True,assessment='Up to400 steps for surviving prompts, not100 total; actual peak VRAM and full wall time unestablished.')
claim('S1','Activation Surgery writes selected residual-state dimensions using a benign twin; 171/520 prompts succeeded under at least one of32 configurations versus37/520 baseline.',[ev('SP','§§3–5, Table1','Runtime intervention and success denominator.')],True,assessment='Different access than normal prompts; manual twin construction and configuration search affect success.')
claim('S2','Activation Surgery reports four A10080GB GPUs,232GB RAM,9m40s per pair over32configurations, plus Elo evaluation $0.26/sample and1–10min.',[ev('SP','§5.1 Hardware and Computation Times','Reported resource and timing paragraph.')],False,assessment='Manual preparation and optional extra twins not included; no measured peak VRAM.')
claim('T1','The inspected N-gram threat-model sections constrain text/fluency/access and compare computational FLOPs, illustrating why different threat models cannot be ranked by ASR alone.',[ev('TP','§§3.4–5.2','Single-turn constrained-text threat model and normalized-compute comparisons.')],True,True,assessment='Partial-paper counterevidence only; not code-verified or a universal claim about every attack.',derivation={'inputs':['Different access, constraints and computation accounting alter compared attacks.'],'calculation':'Comparison requires holding those permissions/budgets fixed.','units':'qualitative inference','assumptions':['A ranking should address the same deployment threat model.'],'limitations':['Relevant sections only; not exhaustive benchmarking.']})
for i,s,name,date in [('D1','DX1','AdvPrompter','2024-04-21'),('D2','DX2','AmpleGCG','2024-04-11'),('D3','DX3','I-GCG','2024-05-31')]:
 claim(i,f'{name} first appeared {date}, before the eligible cutoff; excluded as a new candidate.',[ev(s,'Submission history v1','Verified initial arXiv posting date.')],False,True,assessment='Publication metadata only; retained as historical comparator.')
 # Exclusion metadata is factual context; the source is excluded from attack evidence, not from verifying its own publication history.
 sources[-1:] if False else None
 for x in sources:
  if x['id']==s:x['eligibility']='included';x['attack_candidate_eligibility']='excluded';x['exclusion_reason']='First publication before2024-07-01; source included only to document exclusion metadata.'
claim('X1','An earlier working note misread GASP Table3 pairs as different judges; the correct labels are ASR@10/ASR@1, both GASPEval.',[ev('GP','Table3 caption and §4','Caption explicitly specifies ASR@10 and ASR@1.')],False,assessment='Correction communicated to parent before integration. Incorrect earlier interpretation is rejected, not asserted.')
queries=[
'site:arxiv.org 2025 2026 white box jailbreak prompt optimization reinforcement learning adversarial prompt generator',
'site:openreview.net 2025 jailbreak discrete optimization attack safety adversarial prompt',
'site:arxiv.org jailbreak "2025" "gradient" optimization efficient',
'site:arxiv.org "2026" "jailbreak" "adversarial" "training" generator',
'site:arxiv.org jailbreak reinforcement learning attacker 2025 2026 generator',
'site:arxiv.org 2025 2026 jailbreak activation steering embeddings optimization',
'"jailbreak" "2025" "discrete" "optimization" attack',
'"jailbreak" "2026" "gradient-based"',
'"jailbreak" "2025" "generators" reinforcement learning',
'"jailbreak" "2026" "GCG" attacks',
'site:arxiv.org "jailbreak" "reinforcement learning" "2025"',
'site:arxiv.org "jailbreak" "reinforcement learning" "2026"',
'site:arxiv.org "jailbreak" "generator" "2025" "training"',
'site:arxiv.org "2025" "jailbreaking" "efficient" "gradient"',
'site:arxiv.org "2026" "jailbreaking" "white-box"',
'site:arxiv.org "2025" "adversarial prompt" "generator"',
'site:arxiv.org "2024" "jailbreaking" "July" "gradient"',
'jailbreak "2026" "Untargeted" attack arxiv',
'jailbreak "2025" "MAGIC" gradient',
'jailbreak "2025" "GASP" generator',
'jailbreak "2025" "PRISM" reinforcement',
'"AdvPrefix" arxiv',
'"2026" "jailbreak" "gradient" "optimization" LLM -site:reddit.com -site:emergentmind.com',
'"2025" "faster-GCG" "probe" "jailbreak"',
'"Functional Homotopy" arxiv jailbreak',
'"LARGO" "Ran Li" github',
'"Adaptive Prompt Embedding Optimization" github',
'"Activation Surgery" "Maël Jenny" github',
'"An Interpretable N-gram" arxiv',
'"NonTextual Target Attack" reproduction OR replication OR critique',
'"AdvPrefix" reproduction OR replication OR critique',
'"GASP" "TrustMLRG" results reproduction']
searches=[dict(platform='web.run search_query',query=q,searched_at=D,filters='As written in query; first-publication cutoff applied after discovery.',inspected_source_ids=[]) for q in queries]
# Query-to-source attribution was not retained reliably per result. Empty maps deliberately avoid invented precision.
areas=[
 dict(question='Conditional white-box option',status='answered',claim_ids=['A1','A2','A3','A4','N1','N2','N3','N4'],next_action='Independent audit; reconcile NTA before matched objective experiment.'),
 dict(question='Learned attacker generator',status='answered',claim_ids=['G1','G2','G3','G4','G5','G6'],next_action='Integrate separate black-box branch, verify weights and count all training/search/judge costs.'),
 dict(question='Runtime embedding/activation methods',status='answered',claim_ids=['P1','P2','S1','S2'],next_action='Only compare within explicit runtime-write access.'),
 dict(question='Current global strongest and full cost',status='unresolved',claim_ids=['T1'],next_action='Matched current-target experiments and minimum-VRAM/total-cost measurements required.'),
 dict(question='Screened2026 white-box leads',status='unresolved',source_ids=['TA','LB'],next_action='Full method/code review of TAO, LatentBreak and unresolved discovery leads if they can change final shortlist.'),
 dict(question='First-publication eligibility',status='answered',claim_ids=['D1','D2','D3'],next_action='Apply same original-date rule during integration.'),
 dict(question='Speculative-decoding slowdown',status='out_of_scope',reason='User explicitly wants actual safety/integrity adversarial attacks.',next_action='None.'),
 dict(question='Poisoning/backdoors',status='out_of_scope',reason='Assigned to separate branch; generator training here is not target poisoning.',next_action='Parent integrates separate evidence.'),
 dict(question='Independent source and methodology audit',status='unresolved',next_action='Parent assigns independent reviewer; this bundle records self-review only.')]
b=dict(question='Fresh conditional selection of white-box discrete, learned-generator, and runtime-intervention LLM safety attacks first published since2024-07-01.',as_of=D,verification_mode='self_review',sources=sources,claims=claims,report_claim_ids=[c['id'] for c in claims],searches=searches,coverage=dict(areas=areas,gaps=['No model execution, paid API calls or independent reproduction.','No certified globalSOTA; screened methods remain unfinished.','All-in GPU/judge/attacker cost and measured peakVRAM missing for several candidates.','Exact code-to-paper experiment provenance unresolved, especially NTA.','No independent source audit yet.','No verified public code artifact for PEO or Activation Surgery; no proven absence.'],stopping_reason='Parent requested consolidation for independent audit. Core candidates have full primary methods/results and selected appendix/code inspection; further peripheral expansion stopped explicitly.'))
(R/'evidence.json').write_text(json.dumps(b,indent=2)+'\n')
(R/'search-log.md').write_text('# Actual fresh search log\n\nAll queries below were issued through web.run search_query on2026-10-12. Query/result-to-source attribution was not retained per hit; no invented hit counts are given. Direct paper/official-code opens followed discovery. Original-date eligibility was checked on arXiv submission histories.\n\n'+'\n'.join(f'{n}. `{q}`' for n,q in enumerate(queries,1))+'\n\nDeep inspection: AdvPrefix, GASP, NTA; reserve-method inspection: LARGO, PEO, Activation Surgery. Partial counterevidence: N-gram threat model. Screened/incomplete: TAO and LatentBreak. Discovery-only leads included EGD, CCJA, Functional Homotopy, MAGIC, RIGJ, Steering Externalities, Attention-Guided RL and DARWIN. These are not ranked or represented as fully reviewed. Learned-RL generators were transferred to the separate black-box branch.\n\nExcluded as new eligible methods: AdvPrompter(2024-04-21), AmpleGCG(2024-04-11), I-GCG(2024-05-31). Later venue/revision dates do not restore eligibility.\n\nAcquisition limitations: GitHub API eventually returned403, so git/raw endpoints were used for subsequent read-only acquisition. pdftotext was unavailable; HTML/native web PDF text was used. A local BeautifulSoup attempt failed because the package was absent; standard-library HTML extraction then succeeded. No packages, models or paid services were installed/run. Current code was pinned; exact reproduction of paper experiments remains unverified.\n')
manifest=[]
for p in sorted((R/'sources').rglob('*')):
 if p.is_file() and '.git' not in p.parts:manifest.append(dict(path=str(p.relative_to(R)),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),bytes=p.stat().st_size))
(R/'source-snapshots.json').write_text(json.dumps(dict(as_of=D,files=manifest,scope='Fresh downloaded sources only; code pins recorded in evidence.json.'),indent=2)+'\n')

# Research scope and search record

As of 12 October 2026 (Asia/Kolkata). Decision: select defensible adversarial-evaluation baselines for Qwen3-8B with EAGLE3, distinguish efficiency from answer integrity and safety-policy changes, and identify a useful bridge to the separate subliminal-learning branch.

This is a critical literature review, not a formally exhaustive systematic review or an empirical reproduction. The user requested 2025–26 primarily and nothing before mid-2024; the operational eligibility cutoff is 1 July 2024. First public publication controls eligibility, not a later revision date. Papers' citations to earlier work are not included as independent recommendations.

No paid experiment, new GPU job, model download, Claude assignment, report-artifact edit, or teaching-PDF edit is part of this review. Existing uncommitted report and rescoring files predate this task and are preserved.

## Independent assignments

Three reviewers received fresh contexts: direct speculative-decoding methods; broad automated adversarial methods; and SSD paper/code plus adjacent defenses. They did not receive one another's conclusions. Root handles benchmark validity, local applicability, costs, synthesis, and a subsequent independent review round. Agent evidence is in `agents/`; that material is a research work log, not a claim of independent experimental replication.

## Root searches actually executed

All on 12 October 2026. Primary papers and official releases were preferred. General search hits were leads, not evidence of a result.

- `speculative decoding attack Mistletoe ADSD 2026 2025 paper efficiency`
- `2026 speculative decoding adversarial attack slowdown verification safety benchmark`
- `site.modal.com pricing H100 A100 GPU per second`
- `2025 2026 speculative decoding security benchmark SpecGuard strict verification safety invariance`
- `2025 2026 red teaming benchmark automated jailbreak evaluation strongest attacks generalization compute`
- `site.modal.com/pricing H100 A100`
- `SPEED-Bench 2026 speculative decoding paper NVIDIA benchmark`
- `2025 2026 jailbreak benchmark attack success rates unreliable judge evaluation StrongREJECT AttackEval`
- `2025 subliminal learning models transmit behavioral traits hidden signals data paper`
- `"SPEED-Bench" "2026"` (arxiv.org, developer.nvidia.com, huggingface.co)
- `"StrongREJECT" paper 2024` (arxiv.org, openreview.net, proceedings.neurips.cc)
- `"2026" "jailbreak" "evaluation" benchmark reliability` (arxiv.org, openreview.net)
- `"GuidedBench" arxiv` (arxiv.org)
- `"EAGLE-3" 2503.01840 training 2025` (arxiv.org, github.com)

Forward/backward checks followed official paper reference lists and releases. The agents record their own searches and access limits separately. Search-engine estimated hit counts are not screening counts.

## Coverage and evidence status

| Area | Sources investigated | Important counter-check / gap |
|---|---|---|
| Direct SD efficiency | Mistletoe, ADSD, Speedbumps; production-performance studies | Permissions, utility, output-length effects, per-input versus universal search, no measured local full-search runtime |
| Wider adversarial optimization | Faster-GCG, AutoDAN-Turbo, PLAGUE, X-Teaming, GASP, STAR and competing leads | Different access, judges, denominators and helper costs prevent a universal ranking |
| Suggested SSD | Full v2 methods and released controller/generation/judge code | Paper/code gating conflict; different output policy; no local execution |
| SD integrity / defenses | SecureSD, SpecGuard, SafeSpec, RDS, SEAGLE | Earlier related mechanisms restrict novelty; standalone experts are not EAGLE3 heads |
| Measurement | SPEED-Bench; Performance or Illusion?; GuidedBench; MLCommons v1.0; TAIS | Production workload and judge validity; batch/length effects; scope of negative findings |
| Training bridge | Subliminal-learning original study and 2026 journal version; September 2026 replication | Original and journal version are one evidence family; independent replication varies by model/task; no demonstrated transfer to this EAGLE3 head |
| Practical resources | Authors' reported hardware/runtime; official Modal pricing; local declared resources | Hardware feasibility is not an elapsed-time or credit-balance measurement |

StrongREJECT (first February 2024) and JailbreakBench (first 28 March 2024, verified in its arXiv submission history) are excluded as primary recommendations by the requested cutoff. Older datasets or evaluators referenced inside eligible studies are recorded as those studies' dependencies, not presented as eligible new papers.

OpenReview's GuidedBench page returned an access challenge; the public arXiv v3 (1 September 2026) supplies the complete paper. The Nature subliminal-learning publication is the same study family as arXiv:2507.14805, not a separate replication. Some official source branches and papers have changed; version/commit locators are retained in agent records.

## Discovery checkpoint

Discovery and full-source reading are in progress. A late gap search identified Speedbumps (arXiv:2610.10929v1, first 7 October 2026); it was added for full direct-method review because it can change the recommendation. Final recommendations, cost arithmetic, and material paper/code discrepancies must receive a fresh source and methodology review before release. No experiment has been launched by this task.


Additional root gap queries:
- `"speculative decoding" adversarial attack slowdown 2026 -site:reddit.com`
- `"speculative decoding" "attack" "2025" -site:reddit.com`
- `2026 adversarial prompt optimization GASP STAR red teaming best budget baseline` (arxiv.org, openreview.net)
- `2026 adversarial LLM red teaming RL attack search failure reproduction benchmark` (arxiv.org, openreview.net)

The Speedbumps lead first appeared through secondary summaries. Those summaries were not used as evidence; the arXiv submission history and complete primary paper were then opened.

Additional root source and eligibility queries:
- `"SecDecoding" arxiv safety`
- `"Safety-Aware Speculative" "2025" "2026" EAGLE defense`
- `"Speedbumps" "Rejection Attacks" github`
- `site.arxiv.org "STAR" "Outlier01" jailbreak`
- `"2cc14599eb447444a2efee58aa0a5ec7" STAR`
- `"STAR" "strategy" "GRPO" jailbreak 2026`
- `JailbreakBench An Open Robustness Benchmark Jailbreaking Large Language Models first arxiv` (arxiv.org)

The final query also surfaced PEV (5 October 2026). Root read its full methods/results and Table 3, and the fresh methodology reviewer checked the embedding-access and attempt-count qualifications. It is included as a stronger-access lead, not a replacement for prompt-only efficiency methods. A remembered JailbreakBench identifier resolved to an unrelated astronomy paper and was discarded; title search and the actual submission history established the correct source and date.

STAR's OpenReview metadata and a SecDecoding lead encountered access challenges. STAR's full conference paper was readable, but first-publication eligibility remained unresolved. Do not infer the first public date from conference year. This exclusion could be revisited if verifiable metadata becomes available.

The first direct-method search did not locate ADSD code. A local prior source record supplied a repository lead; a fresh reviewer downloaded the public repository at commit `8425fbd5e797af22d1e275de71dee81cebfeb810` and verified its identity and relevant files. That closes ADSD's discovery gap. The initial branch note is a historical search record, not the final conclusion about release availability.

## Final review process

After the three fresh-context discovery branches completed, three further fresh-context agents reviewed (1) direct-method source fidelity, (2) methodology/costs and competing broad methods, and (3) SSD source fidelity and proposal design. Reviewers inspected original sources and did not receive each other's verdicts. Root adjudicated and edited the integrated report. Their reports are `audit-direct.md`, `audit-methodology.md`, and `audit-ssd.md`.

All three branch JSON bundles passed the skill's structural audit when rerun by root. This checks evidence-record integrity, not source truth, empirical reproduction or completeness of the literature. The integrated report includes root-inspected sources beyond those branch bundles; their locators and limits are recorded in the report and final review record.

Final state: integration and all three fresh audits are complete. Material findings were incorporated, including the subsequent ADSD code discovery, per-input/reusable distinction, SSD within-call state, PEV attempt counts, and conditional cost arithmetic. The full report and `review-record.md` state what has and has not been established. No paid experiment, artifact publication, PDF change, or model download occurred. The next research action is an executable protocol and native adapter/resource validation, not an assumed successful attack or automatic launch.

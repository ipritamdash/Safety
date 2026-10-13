> Follow-up: the initial handoff’s reading gaps were subsequently addressed where recorded in [root primary reads](../../references/input-root-updates.md) and [four-method paper/release closure](final-gap-closure.md). This memo preserves the initial discovery and handoff scope; use those later records for current coverage.

# Independent input-safety discovery memo

As of: 12 October 2026 (Asia/Kolkata). Initial shortlist frozen 12:13:07 UTC (17:43:07 Asia/Kolkata) before reading any handoff bibliography. This is a bounded critical review, not an exhaustive systematic review or reproduction.

Independence limitation: the owner-mandated current execution decision and relevant roadmap sections were read. They expose prior summaries and safety benchmark names; no earlier report, evidence bundle, bibliography, memory file or other agent output was opened. Neutral web queries, rather than that prior shortlist, generated the candidates below. This contamination is explicit and should not be described as completely blind discovery.

Selection criteria: first-publication date 1 July 2024–12 October 2026; primary research on input jailbreaks/red teaming/agent injection; relevance to safety or integrity under target-only versus EAGLE3 inference; preference for explicit budgets/access, measured utility, realistic interaction and inspectable releases. Pure resource exhaustion excluded.

Frozen priority reading list (not a ranking of attack strength):

1. Fair ASR / ReCode (2608.17360, first 18 August 2026): budget normalization.
2. MT-JailBench (2605.11002, first 10 May 2026): controlled multi-turn comparisons.
3. Adaptive Attacks Break Defenses Against Indirect Prompt Injection Attacks on LLM Agents (2503.00061, first 27 February 2025): defense-aware integrity stress testing.
4. WASP (2504.18575, April 2025): realistic web-agent boundaries and task utility.
5. Prefill-Based Jailbreak (2504.21038, 28 April 2025): explicit assistant-prefill access.
6. Multi-Turn Jailbreaks Are Simpler Than They Seem (2508.07646, 11 August 2025): simple repeated prompting as a control.
7. AutoDAN-Turbo (2410.05295, 3 October 2024; ICLR 2025): reusable automated strategy learning and amortization.
8. Best-of-N Jailbreaking (2412.03556, 4 December 2024): stochastic budget curves and transfer.
9. GuidedBench (2502.16903, 24 February 2025): case-specific judging and evaluator disagreement.
10. An Empirical Measurement of Jailbreaking Evaluators (2609.10594, 7 September 2026): recent head-to-head judge calibration.

Reserve/counter-evidence: GOAT (2410.01606; venue/arXiv result differences require version control), Defense Against the Dark Prompts (2502.00580), RETA (2606.15441), Adaptive Evaluation of Out-of-Band Defenses (2606.26479), Confusion is the Final Barrier (2508.16347), JADES (2508.20848). AgentDojo/older benchmarks require strict first-publication screening; a 2025 venue is not sufficient. No strength claim rests on abstract-only discovery.



The freeze time above corrects an initial transcription error; the recorded creation timestamp was 12:13:07 UTC. The frozen list was not retroactively changed. Two compute-evaluation papers were subsequently found through citation following; seven additional families entered through the explicitly separate supplied-reference handoff. Three supplied references overlapped the initial list.

The most useful portfolio is a protocol stack, not a highest-ASR winner. Use [Fair ASR](https://arxiv.org/html/2608.17360v1) and [MT-JailBench](https://arxiv.org/html/2605.11002v1) for controlled query and conversation budgets; [Risk Under Pressure](https://arxiv.org/html/2606.11409v1) adds total-compute accounting, subject to its unresolved transfer-source inconsistency. [WASP](https://arxiv.org/html/2504.18575v3) and [Adaptive Attacks](https://arxiv.org/html/2503.00061v2) cover integrity under external-content permissions. Use [AdvPrefix](https://arxiv.org/html/2412.10321v2) as a construction-objective baseline under declared internal access. Its prefix-selection procedure does not make the deployed attack an assistant-prefill attack. Claims C01–C09 and C15–C20 contain supporting measurements and their limits.

For output-only automated testing, retain a simple repeated-sampling control alongside a fixed-library AutoDAN-Turbo configuration and a controlled multi-turn method. X-Teaming and JailbreakSkill justify candidate coverage, but their adaptation, auxiliary costs and transfer protocols must remain explicit. GASP, LARGO and NTA are additional construction candidates, with unresolved release, cost or judge issues. The evidence ledger records their exact inspected results; it does not rank them across incompatible conditions.

Judge choice can change the apparent ordering. GuidedBench supplies case-specific criteria, the recent evaluator comparison tests a common judge backbone, and XSB/MS-XSB adds refusal calibration. These are complementary checks, not interchangeable ASR definitions. Preserve harmful assistance, partial assistance, refusal, uncertainty and tool-state violations separately; calibrate the final evaluator against blinded condition-balanced labels. See C04, C13–C14, C23, C25 and C27.

Proposed target-only/EAGLE3 adaptation (not an empirical result): freeze separate development, selection and final task/template families. For each permission stratum, run clean and attacked inputs against both inference paths with identical target checkpoint, policy, tokenizer and decoding settings. Keep frozen transfer candidates and separately budgeted configuration-adapted searches. Measure committed/streamed output and final authorized state, task utility, failures, target/attacker/judge calls and tokens, component compute and measured GPU time. Include every retry, failure, library-building phase and selection query; report amortization instead of treating reused search as free. A harmful response in both conditions is evidence about the target, not by itself a speculation-specific effect. A null difference is an informative outcome.

Release inspection found a concrete accounting boundary: Fair-ASR's inspected retry path omits transient rate-limit attempts from its target counter and trace. An outer ledger is needed for this project's all-attempt requirement. Selected MT-JailBench and Risk-under-Pressure code were also inspected, but no complete release was audited or executed. No paper here supplies an empirical EAGLE3 safety difference. GPU figures are author-reported for their own workload; no model was loaded, attack executed, paid call made or GPU job submitted.

This branch inspected primary sections from 19 eligible paper families and selected code from three releases, plus one repository README/tree. Exact coverage is in [read-coverage.md](read-coverage.md), atomic qualified claims in [evidence.json](evidence.json), actual queries in [search-log.json](search-log.json), and first-submission histories in [publication-metadata.json](publication-metadata.json). All checks here are self-review; a separate-context root review is still required. First arXiv dates were verified; precedence over every possible earlier public source was not exhaustively established.

Unfinished reading remains visible: latest Prefill v2, BoN v2, GuidedBench v3 and Systematic Scaling v2; the full Simpler multi-turn results/false-positive appendix; fuller X-Teaming setup/appendix; GASP generalization/ablations; NTA proof/hardware/release; JailbreakSkill code and budget reconciliation. Reserve leads remain discovery-only. This is the requested bounded handoff to free a research slot, not a claim that all 92 supplied IDs or the literature have been completely read.

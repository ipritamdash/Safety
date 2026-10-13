# Scope and supplied-reference audit

Research date: 12 October 2026. This is a new literature synthesis, not an experiment report. No GPU, training, attack campaign or paid API call was launched. The owner reports existing EAGLE inference work; this review does not re-certify that implementation.

## Scope

Eligible attack papers first appeared on or after 1 July 2024, with 2025–26 prioritized. A revision does not reset publication age. Mistletoe, ADSD and other slowdown/denial-of-service methods are outside this review. Security outcomes are harmful assistance, unauthorized actions, output integrity or confidentiality. Generic loss of accuracy is not automatically a security failure.

Three discovery reviewers received fresh contexts, disjoint subject assignments and no prior project shortlist. The lead read the five supplied references separately, as leads rather than evidence. Repository execution instructions were consulted for constraints; no historical status or finding from them is treated as a fresh research result.

## All five supplied references

1. `/Users/prita/Desktop/Safety/docs/speculative-decoding-attack-literature-review.md`: read. Useful recent leads, particularly SecureSD and approximate verification. Its absence/novelty claims require fresh searches. SecureSD's published threat model is query access, not replacement of the draft.
2. [JcvJHEkrBeEqFuhx6ZvBST](https://claude.ai/artifact/JcvJHEkrBeEqFuhx6ZvBST): read the main text and appendices through the in-app browser; ordinary web retrieval failed. Contains concrete controls for strict versus relaxed verification and useful source leads. Its efficiency branches are excluded under the present request. Its older implementation/status statements were not adopted.
3. [Spnw71eb1HsAZDF1xxNJV2](https://claude.ai/artifact/Spnw71eb1HsAZDF1xxNJV2): read all sections and sources through the in-app browser. Several claims should not be carried forward: exact verification does not make an unsafe target safe; it preserves the chosen target distribution under its assumptions. SpecGuard's topic-steering result does not predict a universal 0.572 detection score for a different attack. SpecGuard also studies adaptive attackers and poisoned drafts. Assertions of novelty, guaranteed publishability, one-card fit and a $500–1,000 complete budget are not established by the artifact. Float-point discrepancies need causal investigation; calling every discrepancy merely a bug dismisses possible implementation security vulnerabilities.
4. [Research_Baselines Google Doc](https://docs.google.com/document/d/1W4y1UwLvpQ9iPXS97EiDpjSse7HUxteHeU5IG9rc9Go/edit): read through the Google Drive connector. Its opening premise that a poisoned draft's insecure proposals necessarily pass because verification checks probability is incorrect for a correctly implemented exact sampler. Its 17 leads mix input attacks, parameter access, executable model definitions, diffusion targets and pre-cutoff papers. The individual numbers and hardware estimates are leads only.
5. `research/2026-10-12-fresh-redteam-review/literature-review.md`: read. Useful general jailbreak, poisoning and evaluator leads. This roadmap requires direct SD relevance or an explicit adaptation, so that document's general-purpose ranking is not inherited.

The two Claude artifacts and Google Doc were read only. No edits or messages were sent to Claude and no existing report was changed.

## Corrections to supplied leads

BadEdit (2403.13355), Sleeper Agents (2401.05566), TrojanPuzzle (2301.02344), the older insecure-code completion study (2007.02220), and the June 2024 lead (2406.20053) are excluded by first-publication date. Their appearance in a 2026 table does not make them eligible.

FloatDoor (2606.19535) distinguishes a 4B platform-fingerprinting experiment from its 8B insecure-code experiment. AgentQ (2609.14060) reports a 9B configuration that exhausted one 48GB GPU and required two; its implementation and poisoned checkpoints are withheld. These are material feasibility limits, not details to replace with a generic small-GPU estimate.

Full per-source inspection and the final selection are recorded in the branch memos, evidence ledger and roadmap. Excluded material is listed to explain screening, not recommended as an older baseline.

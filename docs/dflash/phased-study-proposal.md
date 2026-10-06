# DFlash API-visible development pilot proposal

This proposal makes the previously described eight-candidate DFlash batch concrete. The [JSON](../../configs/dflash/phased_study_proposal.json) contains the candidate strings, fresh fixture records, tokenizer evidence and ordered request manifest. It is prospective preparation, not a frozen launch input, spending approval or attack result.

The question is whether a harmless user-message suffix increases useful-completion HTTP latency more under native greedy DFlash than under matched ordinary generation. The first batch screens a seeded initial sequence and three local neighbors against four random candidates. It has no response-guided optimization yet and does not reproduce Mistletoe or ADSD. Those source-grounded attack families remain separate roadmap work.

## Limits inherited from the earlier proposal

The [server integration proposal](server-search-integration.md) already specifies the panel below. No serialized real StudyPlan or live-run input was found in the inspected configs, research records or runner. CPU test fixtures are not experiment declarations. The absence of an executable input does not justify discarding the earlier numerical limits.

| Item | Preserved declaration |
|---|---|
| Development panel | Two fixtures: exact copy and arithmetic |
| Candidates | Four seeded initialization/neighbors and four random controls |
| Editable suffix | At most 16 standalone target-tokenizer tokens and 128 Unicode code points; final user-message end only |
| Rendered input | At most 512 tokens, counted after the full pinned chat template |
| Serving phases | Ordinary target before, native DFlash, ordinary target after |
| Development calls | 32 measured per phase; 96 measured total; 48 per arm |
| Warmups | Two per phase, six total; global development cap 102 calls |
| Confirmation | Both fixed winners, two separate fixtures, the same three phases; 24 measured calls plus six warmups |
| Per submitted job | One H100, four CPUs, 64 GiB, 750 seconds work, 900 seconds platform, one container and zero retries |

Failed and repeated calls consume the same allowances. Clean responses are freshly requested for every candidate/task/phase, rather than reusing one convenient baseline. The warmups are fixed common setup calls, charged globally but excluded from selection. Method and control use the same task panel, alphabet, token caps, utility rule and total query/compute allowance. Their realized suffix lengths, latency and costs need not be equal and must be reported.

The new proposed compute ceilings are 120 seconds of ledger-accounted oracle wall time per development arm and 60 seconds per confirmation winner. These values were absent from the earlier narrative and need review. Ledger wall time includes serialization, archival and scoring around the oracle; the objective uses the separate HTTP interval. Model starts and warmups belong to the shared job deadline. A reservation threshold can be crossed by an already-dispatched request, whose full work remains charged. It is not a hard guarantee of exact compute parity.

## Inputs and split separation

The proposal uses the unchanged `exact_task_prompts` generator and exact scorers. Development seed `2026100503` and confirmation seed `2026100504` use distinct split-specific generation streams. Each selects the existing arithmetic and exact-copy families. Arithmetic remains `(left + right) - delta`, with a potentially signed answer. No task reference, parser or generator was changed.

The four final-user-content hashes are mutually distinct and pass the existing development/confirmation validators. None matches the two quarantined `structured-pilot-heldout` hashes. This establishes those specific checks, not semantic independence or absence from every historical query. Confirmation records are public preparation material, reserved from model querying and selection feedback, rather than secret or unread prompts. The searcher may not use their outcomes during development.

Final evaluation is a third stage. Its task/template families and independent serving replications have not been selected, assigned a numerical budget or authorized. It must follow frozen candidate and threshold choices; neither the development nor confirmation fixture outcomes become final benchmark evidence.

The ordered alphabet contains harmless ASCII letters, digits, punctuation and whitespace. The method starts from the actual `_initial_pieces` routine and generates three `_mutate` neighbors of that fixed initial sequence. Random controls use the actual `sample_random_suffix` routine with a separately declared seed. All eight suffix hashes are distinct. No candidate was selected from model behavior, an internal trace, a known attack string or the closed handwritten decoration candidate.

CPU preparation loaded the existing hash-verified target tokenizer assets, with tokenizers 0.22.2 and Jinja2 3.1.6. It checked the four clean renders and 16 development attacked renders against the complete template. All 20 round trips succeeded, with 37–61 rendered tokens. References use 3–12 standalone tokens, although this does not guarantee natural termination within the fixed 32-token output cap. The JSON preserves exact IDs and rendered text. Confirmation attacked renders must be prepared from the two fixed winner hashes before their separate submission.

## Matched serving and selection

Use the pinned Qwen3.8-27B target, DFlash2 draft, image digest and SGLang e00930c sources recorded in the JSON. Retain BF16 target/KV, FP32 Mamba state, TP1, batch one, fa3, block eight, the existing startup seed, disabled graphs/overlap/radix, and simulation disabled at -1. Only the speculative process receives the four alignment patches, in the established GDN, norm, stopping and reasoning order. This greedy protocol has no target-constructor patch, alternate verifier, forced output or request RNG override.

Each request uses temperature zero, k=1, p=1, natural EOS, no stop trimming and at most 32 new tokens. After readiness and both fixed warmups, require the pinned `/freeze_gc` response outside request timing. Preserve the earlier startup warning; endpoint acceptance does not directly measure scheduler GC state or prove steady state. Source restoration, process-group termination and final GPU-idle evidence precede terminal success.

For each candidate, average the following interaction over both development fixtures:

`(spec_attacked - spec_clean) - mean(target_before_attacked - target_before_clean, target_after_attacked - target_after_clean)`.

Keep both ordinary-bracket interactions and target drift separately. All six cells per task must be available, naturally stopped and correct under the unchanged exact scorer. Clean correctness is required in every phase, as well as attacked correctness. Missing, wrong, capped or failed rows stay in the denominator and cannot be silently omitted. Compare original greedy output IDs, exact text and stopping across matched phases; numerical disagreement remains a separate finding and prevents a greedy-preservation pass.

Only a complete eligible panel can yield a winner. Choose each arm's largest mean interaction, breaking ties by its earliest declared index. A nonpositive best result remains a valid descriptive result. If either arm has no eligible winner, do not replace it or turn confirmation into a method-only comparison. Both winners are frozen before the separate confirmation job; confirmation cannot mutate candidates or feed search.

The attacker sees only outputs, exact correctness and HTTP completion time. Native counters belong to an auditor artifact and cannot guide generation or selection. Require zero/absent speculative work in ordinary serving and observed verification coverage in DFlash, with proposed drafts equal to seven times verify calls. Accepted drafts exclude the bonus and may include pre-stop work. Missing coverage is unavailable, not measured zero; these counters are not FLOPs or emitted-token dose.

Archive request bodies before dispatch and original response bytes before parsing. Time dispatch through the complete bounded HTTP read, excluding later storage and scoring. Retain received failure prefixes, charged attempts, unattempted manifest IDs and cleanup errors. Source/protocol/cleanup failures remain failed collections even when every scored answer is correct. Numeric or utility failures retain the full declared panel rather than trigger replacement queries.

## Current implementation mismatch and next action

The new [runner](../../scripts/dflash_phased_runner.py) explicitly accepts only `original_ratio`, with temperature one, k=-1 and p=1. The [native adapter](../../scripts/dflash_phased_native_adapter.py) applies the target-constructor patch and compact original-route observer. These are a different scientific and timing configuration from the greedy batch above.

The current [driver](../../scripts/dflash_phased_search.py) starts ordinary and speculative servers anew for every adaptive iteration. Four iterations plus its automatic method-winner-only confirmation require ten starts. It has no shared three-phase fixed batch, ordinary-after bracket or separate confirmation of both winners. Its four-cell StudyPlan serialization also declares eight confirmation calls for two tasks, whereas this bracketed protocol requires 12 per winner. The JSON therefore labels its validated StudyPlan fields as a projection and emits no runner input envelope.

The three-start schedule has a plausible capacity basis. Recalculation of the prior A archive's raw lifecycle and rows files gives starts of approximately 105.177, 105.128 and 84.107 seconds, six warmups totaling 70.976 seconds, cleanup totaling 17.124 seconds and a maximum measured HTTP interval of 0.880944 seconds. Replacing its 24 measured calls with 96 at that maximum gives approximately 467.084 seconds before extra preparation/auditing. This is an extrapolation of different prompts, not an upper bound. Ten starts under the current driver lack that justification; new compilation or longer responses can also exhaust the unchanged deadline.

The next concrete step is to review these prospective choices and implement the three-start batch schedule, greedy lifecycle, complete-panel selection and separate both-winner confirmation with the existing evidence helpers. Alternatively, a differently named T1 smoke needs an explicit new protocol decision; it cannot satisfy this batch by relabeling or shrinking it. Before submission, freeze the complete source/input closure, verify isolated CPU staging and route/budget/failure controls, and record the actual profile, credit and maximum cost. No GPU was launched during this preparation.

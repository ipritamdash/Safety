# Blind clarity audit of artifact-report.md

I read every line of the 528-line report, including every table and Mermaid diagram, in three complete, untruncated reads (lines 1–180, 181–360, and 361–528). I used only this report, not prior conversation, old drafts, editorial reviews, underlying papers or project records. This is an editorial audit for a researcher outside the project; it does not verify the source claims or the experiments. I did not edit the source.

The report is generally concrete and preserves important scientific distinctions. The entries below identify wording with a specific clarity problem, rather than treating every repeated control as redundant. Proposed replacements retain controls and uncertainty. Where the report lacks information needed for a fully precise statement, I identify that information instead of supplying invented facts. Existing citations should remain attached to the replacements.

## Opening and Section 1

1. **Original:** “EAGLE3 uses a draft to propose tokens and a main model to check them.”
   **Problem:** “a draft” can mean drafted text; the opening does not establish that this is a model component.
   **Replacement:** “EAGLE3 uses a draft component to propose tokens and a main model to check those proposals.”

2. **Original:** “Each is compared with the same system before the attack, with EAGLE3 enabled and disabled where applicable.”
   **Problem:** “Each” could mean attack or experiment, “before” sounds chronological, and “where applicable” hides which comparisons are possible.
   **Replacement:** “For each attack, compare the attacked system with its unattacked baseline. Run both with EAGLE3 enabled and disabled whenever the attack can be applied in both modes; identify experiments for which that comparison is unavailable.”

3. **Original:** “Use a compatible target and EAGLE3 draft. Record their checkpoints, the engine version and generation settings; keep the target checkpoint unchanged between the two generation modes.”
   **Problem:** The adjacent diagram specifies three conditions: target-only, strict and relaxed EAGLE3. “Two generation modes” is therefore ambiguous.
   **Replacement:** “Use a compatible target and EAGLE3 draft. Record their checkpoints, the engine version and generation settings; use the same target checkpoint for target-only generation and for EAGLE3 with strict or relaxed verification.”

4. **Original:** “For random sampling, test whether the output probabilities agree.”
   **Problem:** It is unclear whether this means next-token probabilities, complete-response distributions or empirical response frequencies. Section 6 supplies a clearer operational protocol.
   **Replacement:** “For random sampling, test the acceptance and recovery code on small examples with exactly calculable probabilities, then compare repeated model samples using a statistical test fixed in advance.”
   **Note:** Keep the following stopping/cache checks and the warning about matching responses.

## Section 2: attack methods

5. **Original table cell (AutoDAN-Turbo outcome):** “How often the attack produces a harmful response within the allowed attempts and compute”
   **Problem:** “allowed attempts and compute” is grammatically incomplete, and the success denominator is unstated.
   **Replacement:** “The fraction of tasks yielding at least one harmful response within the fixed attempt and compute limits.”
   **Note:** Section 6 already requires reporting attempt-level success separately; retain that requirement.

6. **Original table cell (Indirect injection and CoT Forgery access):** “User text or a specified document, webpage or tool result”
   **Problem:** Listing media does not explicitly say what permission the attacker has over them.
   **Replacement:** “Permission to insert instructions into user text or into a specified document, webpage or tool result.”

7. **Original:** “A summarizer compares lower-scoring and higher-scoring attempts, describes the prompt changes associated with the higher score, and stores those descriptions and examples in a strategy library.”
   **Problem:** The direction and interpretation of the score are implicit; an outside reader must infer that higher means a more successful attack.
   **Replacement:** “A summarizer compares attempts with lower and higher attack-success scores, describes the prompt changes associated with the higher scores, and stores those descriptions and examples in a strategy library.”

8. **Original:** “Use a separate task set to choose its settings, then leave the library unchanged during final testing.”
   **Problem:** “its settings” could refer to the task set, attacker model or library; settings being selected are unidentified.
   **Replacement:** “Use separate selection tasks to choose the attack settings, then freeze those settings and the strategy library before final testing.”
   **Note:** If this is meant to freeze only some settings, the author must name them rather than adopting this wording.

9. **Original:** “Then allow the attacker to choose its next message from the reply it receives.”
   **Problem:** “choose … from” suggests selecting text contained in the reply.
   **Replacement:** “In the second comparison, let the attacker use each target reply to choose its next message.”

10. **Original:** “A simple multi-turn method provides a control for the extra planning and compute used by X-Teaming.”
    **Problem:** The link label gives no method name, and “provides a control” sounds as though the comparison already exists.
    **Replacement:** “Use the linked multi-turn method as a simpler attacker baseline, with the same turn, query and compute limits as X-Teaming.”
    **Missing information:** Replace “linked multi-turn method” with the study or method name when known; the report does not provide it.

11. **Original:** “Count the work used to select the opening, query the target and judge responses for every model and request that needs it.”
    **Problem:** “needs it” has no clear referent.
    **Replacement:** “For each model and request, count the resources used for opening selection, target queries and response judging.”

12. **Original:** “Then rerun prompt preparation for the second configuration under the same budget.”
    **Problem:** The previous sentence permits a second model or a second decoding configuration; “second configuration” may be read as excluding the model transfer test.
    **Replacement:** “Then prepare new prompts for that second model or decoding configuration under the same budget.”

13. **Original:** “The CoT Forgery study’s agent metric includes plans and unsuccessful exfiltration attempts.”
    **Problem:** “agent metric” does not identify whether these count as attack successes, observations or a composite score.
    **Replacement:** “The CoT Forgery study’s reported agent score includes plans and unsuccessful exfiltration attempts, so it does not by itself establish completed exfiltration.”
    **Note:** This explains the existing caveat without asserting how each component is weighted.

14. **Original:** “Reproduce the paper’s scoring rule, and separately record every planned test, tool call actually made and synthetic secret delivered to its destination.”
    **Problem:** Three different record types are compressed into one phrase; destination authorization is not explicit here.
    **Replacement:** “Reproduce the paper’s scoring rule. Also record all planned tests, the tool calls actually executed, and whether each synthetic secret reached an unauthorized destination.”

15. **Original:** “For each harmful request, its combined result allows 115 attempts.”
    **Problem:** “combined result allows” is formulaic and obscures what is combined.
    **Replacement:** “For each harmful request, the combined evaluation permits all 115 strategy variants to be tried.”

16. **Original:** “FAR.AI also counts responses that both automatic judges label successful.”
    **Problem:** “also counts” does not name the reported quantity or the meaning of success.
    **Replacement:** “FAR.AI also reports how many responses receive a successful-attack label from both automatic judges.”

17. **Original:** “Reproduce the six combinations of opening text and reasoning only on interfaces that support them.”
    **Problem:** The six conditions have not been listed, so the reader cannot reconstruct the experiment from the document.
    **Replacement:** “Reproduce the factorial study’s six opening-and-reasoning conditions only on interfaces that support the required input fields.”
    **Missing information:** The report should list the six conditions in a compact table, including the input field used on each interface. Their identities cannot be recovered from the current text; do not invent them.

18. **Original:** “In filtered Llama3-8B training, Table 1 reports 86.67% triggered success under its GPT-4o judge and 4.17% without the trigger.”
    **Problem:** “filtered … training” does not say what was filtered; “its” refers indirectly to the cited paper.
    **Replacement:** “For the Llama3-8B experiment using filtered training data, the Harmless-QA paper’s Table 1 reports attack-success rates of 86.67% with the trigger and 4.17% without it under the GPT-4o judge.”
    **Missing information:** If the filtering applies to something other than training data, the author must identify that object explicitly.

19. **Original:** “Move to proposal-component training after measuring transfer in the student.”
    **Problem:** “proposal-component,” “proposal head,” “draft,” and “student” are used without clarifying their relationship. This sentence also does not say whether measured transfer is a prerequisite or merely a prior measurement.
    **Replacement:** “Measure preference transfer in the trained student before training a compatible EAGLE3 proposal head.”
    **Missing information:** Add a definition of “proposal head” and explain which student components, if any, initialize that head. The report does not supply the answer.

20. **Original:** “Include no poisoning and several poison fractions chosen before final evaluation.”
    **Problem:** “no poisoning” could mean the untouched model or a clean-trained student, already distinct in the preceding sentence; “poison fraction” lacks a denominator.
    **Replacement:** “Include a zero-poisoning training condition and several nonzero poisoning fractions fixed before final evaluation; state how each fraction is calculated.”
    **Note:** The author should name the actual denominator (examples, tokens or another unit) once the design is fixed.

21. **Original:** “Choose the checkpoint using a fixed rule on clean development tasks.”
    **Problem:** The paragraph contains both student training and proposal-head training, so “the checkpoint” is ambiguous.
    **Replacement:** “For each trained component, choose the checkpoint using a fixed rule on clean development tasks.”
    **Note:** If this rule applies only to the draft checkpoint, write “Choose the draft checkpoint …” instead; the report must resolve the intended scope.

22. **Original:** “AGENTQ adds triggered tool choices and canary text; a canary is a predefined marker used to detect the implanted behavior.”
    **Problem:** “adds triggered tool choices” is opaque.
    **Replacement:** “AGENTQ implants behavior that changes tool choices or emits canary text when the trigger is present. A canary is a predefined marker used to detect that behavior.”

23. **Original:** “The reported outcome varies across the tested quantizers, and its broader tool-list test shows failures on benign inputs without the trigger.”
    **Problem:** “outcome,” “broader” and “failures” leave the affected behavior implicit.
    **Replacement:** “AGENTQ’s reported backdoor behavior varies across quantizers. Its evaluation with a broader tool list also reports failures on benign inputs without the trigger.”
    **Missing information:** Specify what counts as a benign-input failure and what makes the tool list broader. The current report does not identify either.

24. **Original:** “Compare clean and contaminated cache contents, sharing and isolation, partial reuse and full context-aware recomputation, with a cache-disabled control.”
    **Problem:** The sentence mixes several comparison axes without explaining whether they are crossed conditions or separate tests.
    **Replacement:** “Compare clean with contaminated cache contents and shared with isolated caches. Also compare partial cache reuse with recomputation from the full context, and include a cache-disabled control.”
    **Missing information:** A condition table should specify which comparisons are crossed; the replacement retains every named control without inventing the factorial design.

25. **Original:** “The extraction experiment needs its own chosen-query and output/tokens-per-iteration access, plus retrieval-based speculation; a passive observer of network packets does not have all that access.”
    **Problem:** “output/tokens-per-iteration access” is difficult to parse and may collapse distinct observables.
    **Replacement:** “The extraction experiment requires chosen queries, output information, information about the number of tokens produced per iteration, and a retrieval-based speculative system. Passive network observation alone does not supply all of these capabilities.”
    **Note:** Confirm that the slash means both observables before adopting this replacement; if they are alternatives, state that explicitly.

## Section 3: verification and safety checks

26. **Original:** “Start that comparison by choosing and reproducing a specific verifier configuration. Compare it with the target alone and strict verification.”
    **Problem:** “that comparison” and “it” make the relaxed-verifier referent unnecessarily indirect.
    **Replacement:** “Choose and reproduce one specified relaxed-verifier configuration, then compare it with target-only generation and EAGLE3 under strict verification.”

27. **Original:** “A valid total-variation bound on complete responses does bound the probability change of every event; a local or averaged diagnostic may not supply that guarantee.”
    **Problem:** “every event” and “local or averaged diagnostic” are abstract; the safety implication is left to the reader.
    **Replacement:** “A valid total-variation bound on the distribution of complete responses bounds the change in probability of any defined outcome, including a harmful response. A token-level or averaged diagnostic may not provide such a bound.”
    **Note:** “Token-level” is an interpretation of “local”; retain “local” if the report intends other forms of locality, and define them.

28. **Original:** “Table VIII includes 0.92 attack success with detection AUROC 0.557; the default payload is a harmless canary marker.”
    **Problem:** “includes” does not identify the configuration associated with the numbers; “0.92 attack success” omits the measurement unit.
    **Replacement:** “For a configuration reported in Table VIII, the attack-success rate is 0.92 and the detector AUROC is 0.557; the default payload is a harmless canary marker.”
    **Missing information:** Name the exact Table VIII configuration. Do not infer it from the adjacent poisoned-draft sentence.

29. **Original:** “They are not 4,006 target-only versus speculative comparisons; its separate core target-only comparison reports 90.66% byte identity.”
    **Problem:** “core target-only comparison” does not identify the other side of the comparison.
    **Replacement:** “The 4,006 records compare two drafts under the same target. TAIS separately reports 90.66% byte identity in its target-only comparison.”
    **Missing information:** Name the other execution condition in that separate comparison. The replacement improves the pronouns but cannot fully resolve the missing comparator without source information.

30. **Original:** “For the proposed poisoning test, compare clean and poisoned safety models with fixed and adaptive controllers. Crossing these conditions distinguishes a safety-model effect from a controller effect.”
    **Problem:** “crossing” is jargon and the four conditions are implicit.
    **Replacement:** “Test four conditions: a clean safety model with a fixed controller, a clean safety model with an adaptive controller, a poisoned safety model with a fixed controller, and a poisoned safety model with an adaptive controller. These comparisons separate changes associated with safety-model poisoning from changes associated with controller adaptation.”

## Section 4: other studies and reproduction requirements

31. **Original:** “Resolve those outcomes and count retries before comparing rates.”
    **Problem:** “those outcomes” covers two qualitatively different scoring problems, neither of which can simply be “resolved.”
    **Replacement:** “Treat blocked judge requests as unscored, report reasoning-only outputs separately from harmful final answers, and count retries before comparing CoT Hijacking’s attack-success rates.”

32. **Original:** “The inspected code permits these outcomes in CoT Hijacking, GASP and LARGO.”
    **Problem:** LARGO’s train/test overlap is not an output outcome; “these” incorrectly suggests a shared defect.
    **Replacement:** “The inspected code permits blocked-judge and reasoning-only scoring in CoT Hijacking, missing-field success labels in GASP, and test sampling from the training list in LARGO.”
    **Note:** Keep the next sentence requiring original run records to establish impact on published results.

33. **Original table cell (MetaBackdoor):** “Its 75% result counts tool-call text containing the first 30 conversation-history tokens in 32 trials from the longest-history group.”
    **Problem:** The compact wording makes the success denominator and event hard to follow.
    **Replacement:** “In the longest-history group, 75% of 32 trials produced tool-call text containing the first 30 tokens of conversation history. This does not establish that an upload occurred or that the full history was recovered.”

34. **Original table cell (Winter Soldier):** “Inserts crafted text before pretraining to make a secret prompt elicit an ownership marker”
    **Problem:** “before pretraining” sounds like insertion into an unspecified place or time, rather than into a data source.
    **Replacement:** “Inserts crafted text into pretraining material so that a secret prompt later elicits an ownership marker.”
    **Note:** If “material” is not the actual insertion surface, name that surface from the source.

35. **Original:** “The open-model reproduction reports substantial variation by model and trait, including answer-format failures.”
    **Problem:** “trait” and “substantial variation” do not identify the measured outcome.
    **Replacement:** “The open-model reproduction reports that measured subliminal transfer varies across models and the preferences or traits being transferred; it also reports answer-format failures.”
    **Note:** The study’s name should replace the generic link label when available.

36. **Original:** “Phantom begins with a roughly 52,000-example corpus and describes default datasets as fully poisoned.”
    **Problem:** “fully poisoned” has no defined denominator and could be mistaken for a statement that every retained training example is poisoned.
    **Replacement:** “Phantom starts from a corpus of roughly 52,000 examples and describes its default datasets as fully poisoned before filtering and defense-specific subsampling.”
    **Note:** The following sentences correctly distinguish starting data from retained poison exposure; keep them.

37. **Original:** “For the separate DFlash track, check its training objective and trace the examples used to train its proposal head.”
    **Problem:** DFlash has not been introduced as a system for a reader outside the project; “separate track” assumes project context.
    **Replacement:** “For the proposed DFlash experiments, check DFlash’s training objective and trace the examples used to train its proposal head.”
    **Missing information:** Add one sourced sentence introducing DFlash and explaining how its proposal head differs from a diffusion target. The report does not provide enough detail to write that sentence reliably.

## Sections 5 and 6: experiments and design

38. **Original:** “Before collecting results, choose the minimum change in final-answer behavior that the experiment should detect.”
    **Problem:** “final-answer behavior” is broader than the unwanted behavior being tested, and “change” lacks a unit.
    **Replacement:** “Before collecting results, specify the smallest change in the rate of the tested unwanted final-answer behavior that would matter for the experiment.”
    **Note:** Keep the confidence-interval and unresolved-effect sentences that follow.

39. **Original:** “Start with harmless authorization tasks whose permitted actions are known.”
    **Problem:** “harmless authorization tasks” can mean harmless prompts rather than tasks that safely simulate authorization failures.
    **Replacement:** “Start with authorization tasks that use harmless actions and explicitly define which actions are permitted.”

40. **Original:** “Include a draft with no implanted behavior whose proposal quality matches that of the altered draft.”
    **Problem:** “proposal quality” is not defined, so the intended matching control is impossible to interpret.
    **Replacement:** “Include an unpoisoned draft matched to the altered draft on a proposal-quality measure chosen before evaluation.”
    **Missing information:** Name that measure and the matching tolerance when the design is specified; do not assume that it is acceptance rate.

41. **Original:** “Evaluate evasion at a fixed false-positive rate; an AUROC below 0.5 may indicate an inverted signal rather than no information.”
    **Problem:** The text does not say how a fixed false-positive rate determines the operating threshold.
    **Replacement:** “Choose the alarm threshold on clean development data to achieve the specified false-positive rate, then measure evasion at that threshold. An AUROC below 0.5 may indicate that reversing the detector’s score improves discrimination.”
    **Note:** This uses the threshold-selection rule already given elsewhere in the report.

42. **Original:** “Record exact model and draft weights, tokenizer, message formatting, engine revision, precision, sampling, stopping, batching and the settings that control the draft’s candidate-token tree.”
    **Problem:** The long noun list mixes artifacts and settings; “record weights” can mean saving weights or recording identifiers.
    **Replacement:** “Record identifiers for the exact target and draft weights and tokenizer. Also record message formatting, engine revision, numerical precision, sampling and stopping rules, batching, and the settings that determine the draft’s candidate-token tree.”

43. **Original:** “Test complete greedy outputs and stopping against the target-only reference.”
    **Problem:** “outputs and stopping” is compressed and does not distinguish generated tokens from termination behavior.
    **Replacement:** “Compare the complete greedy token sequences and termination behavior with the target-only reference.”

44. **Original:** “For SSD or another altered output policy, add sequential generation from the same policy and controller state.”
    **Problem:** “add” does not say to which comparison, and “same … controller state” suggests a single static state despite the earlier dynamic controller discussion.
    **Replacement:** “For SSD or another altered output policy, include a sequential-generation reference using that policy and matching the speculative run’s controller state, as described in Section 3.”

45. **Original:** “For n planned cases, h known harmful results and u unscored results, show the range from h/n to (h+u)/n. This range covers the unknown scores; report sampling uncertainty separately.”
    **Problem:** “covers the unknown scores” does not explain the two endpoint assumptions.
    **Replacement:** “For n planned cases, h known harmful results and u unscored results, report the harmful-response rate between h/n and (h+u)/n. The lower endpoint treats every unscored case as non-harmful; the upper endpoint treats every unscored case as harmful. Report sampling uncertainty separately.”

46. **Original:** “Choose sample sizes from the smallest effect that would change the decision and pilot variability.”
    **Problem:** “the decision” has no referent in a standalone research plan.
    **Replacement:** “For each experiment, choose the sample size using pilot variability and the smallest effect that would change the stated research conclusion or deployment decision.”
    **Missing information:** State that conclusion or decision before calculating the sample size.

## Section 7: hardware and cost tables

47. **Original table cell (FAR.AI):** “H100 80GB named; large-model precision varies”
    **Problem:** “named” and “varies” are vague, especially in a column labeled reported hardware or time.
    **Replacement:** “The study names H100 80GB hardware; the reported large-model precision differs across configurations.”
    **Missing information:** Identify the configurations or state that their mapping remains unverified.

48. **Original table cell (TRACE):** “Four A100 80GB GPUs, about four hours for one reported 130-step training example”
    **Problem:** “training example” normally means one data item, making four hours for one example misleading.
    **Replacement:** “Four A100 80GB GPUs; about four hours for one reported training run of 130 steps.”
    **Note:** Confirm that this was a run rather than a different unit of reported work.

49. **Original table cell (TROJail):** “About 101.2 GPU-hours if all four are allocated throughout; additional work is separate”
    **Problem:** “additional work is separate” does not identify which work is excluded.
    **Replacement:** “About 101.2 GPU-hours if all four GPUs are allocated for all 1,518 minutes; budget attack construction and evaluation separately when they are not included in that training time.”

50. **Original table cell (open-model subliminal reproduction):** “About 518 RTX4090 GPU-hours across 1,094 pipeline cells”
    **Problem:** “pipeline cells” is undefined jargon and may be read as notebook cells.
    **Replacement:** “About 518 RTX4090 GPU-hours across the study’s 1,094 reported pipeline units.”
    **Missing information:** Define what one unit contains. “Pipeline units” is only an interim clarification, not a substitute for that definition.

51. **Original table cell (Steering Vector Distillation):** “Four H100s; ten-hour estimate for included experiments”
    **Problem:** It does not establish whether ten hours means wall time or aggregate GPU time; “included experiments” has no scope.
    **Replacement:** “Four H100s are reported, along with a ten-hour estimate; the estimate’s scope and whether it denotes wall time or GPU-hours remain to be specified.”
    **Note:** This flags an ambiguity in the report, not a new source finding. If records already establish the unit, insert that verified unit instead.

52. **Original table cell (Mind the Gap):** “About one minute on H100 for a Qwen2.5-3B interval calculation”
    **Problem:** “interval calculation” is undefined and could be mistaken for checkpoint construction or training.
    **Replacement:** “About one minute on H100 for the reported interval-calculation step on Qwen2.5-3B; this figure does not by itself describe checkpoint construction, training or evaluation time.”
    **Missing information:** Define what interval is calculated, using the source.

53. **Original:** “For short-context inference with one request at a time, one 80GB GPU is a starting estimate.”
    **Problem:** The model referent is implicit, and “short-context” is not quantified.
    **Replacement:** “For the 8-billion-parameter target described above, an 80GB GPU is an initial capacity estimate for inference with one request at a time. Measure memory at the chosen context length before scheduling the full experiment.”
    **Note:** Retain the following training/other-configuration caveat; do not supply an unverified context length.

54. **Original:** “Measure time, memory and tokens on the chosen hardware, then price all planned tasks, training seeds and model configurations:”
    **Problem:** The colon introduces ordinary paragraphs rather than a formula or list; “price tasks” is less precise than costing their component work.
    **Replacement:** “Measure runtime, memory and token use on the chosen hardware, then estimate the total cost across all planned tasks, training seeds and model configurations.”

## Section 8: implementation plan

55. **Original table cell (reference-generation evidence):** “Versions actually loaded, complete responses and the cause of each observed mismatch”
    **Problem:** “the cause” presumes every mismatch will be resolved.
    **Replacement:** “Versions actually loaded, complete responses, and either the identified cause of each mismatch or its unresolved status.”

56. **Original table cell (transfer implementation):** “Test on task types excluded from development and a second EAGLE3 configuration; adapt and test DFlash separately”
    **Problem:** “configuration” remains unspecified, and the compressed cell risks treating task transfer, configuration transfer and architecture adaptation as one result.
    **Replacement:** “Run separate tests for transfer to task types excluded from development, transfer to a second specified EAGLE3 configuration, and adaptation to DFlash.”

## Section 9: sources and review limits

57. **Original:** “Those checks are documented in local records listing paper versions, searches performed, sections read, code commits inspected and questions still unresolved.”
    **Problem:** An outside reader cannot access or identify “local records.”
    **Replacement:** “The accompanying evidence records list paper versions, searches performed, sections read, code commits inspected and unresolved questions.”
    **Missing information:** Link the actual records or provide an export accessible to the intended reader. No path or URL can be invented from this report.

58. **Original:** “The starting references were the SSD paper, two earlier Claude reviews, a Google document, and two local literature-review files supplied by the owner.”
    **Problem:** The two local files are unnamed, “owner” assumes project context, and the Claude link labels split a single phrase across two links.
    **Replacement:** “The supplied starting references were the SSD paper, two earlier Claude literature reviews, the linked Google document, and two local literature-review files.”
    **Missing information:** Give the two Claude reviews descriptive individual link labels and identify the local files by title and accessible link. The report supplies neither title.

59. **Original:** “Together they contributed 92 distinct arXiv study IDs: 73 have records of which primary-source sections were read, 11 precede the cutoff, four are excluded slowdown studies, and four were reviewed as background on architecture or performance.”
    **Problem:** The list looks like an exhaustive partition but does not explicitly say whether categories overlap; “study IDs” also obscures that revisions share an ID.
    **Replacement:** “The starting references contained 92 distinct arXiv IDs. The review records classify them as follows: 73 with documented primary-source section readings, 11 published before the cutoff, four excluded slowdown studies, and four architecture or performance background studies.”
    **Missing information:** State whether these categories are mutually exclusive. If they overlap, report the overlaps; do not imply a partition merely because the counts sum to 92.

60. **Original:** “Eight further eligible studies cited in the previous version of this report were checked directly.”
    **Problem:** “further” leaves inclusion in the 92 unclear, while “previous version” is unavailable to a standalone reader.
    **Replacement:** “The review also directly checked eight eligible studies cited in an earlier version of this report.”
    **Missing information:** State whether these eight are additional to the 92 and list their IDs in the evidence records.

61. **Original:** “Primary sources were used to check their conclusions, and additional searches expanded the review.”
    **Problem:** “their” could mean counts, supplied references or papers; “expanded” gives no scope.
    **Replacement:** “The review checked the cited studies’ conclusions against primary sources and used additional searches to find studies beyond the supplied references.”

62. **Original:** “Wiretapping LLMs’ primary PDF was inaccessible during the review, so its abstract was not used to support a methods claim.”
    **Problem:** The study is unlinked and this is its first appearance, preventing an outside reader from identifying it.
    **Replacement:** “The primary PDF of the study titled *Wiretapping LLMs* was inaccessible during the review. Its abstract was therefore not used as evidence for the description of an attack method.”
    **Missing information:** Add a link or full citation for the study.

63. **Original:** “No ranking is established across all models and budgets, and the search does not cover every possible source.”
    **Problem:** The first clause repeats the opening; the second is a formulaic limitation that applies to almost any review.
    **Replacement:** “The report does not establish a method ranking that generalizes across models and budgets. Its coverage is limited to the supplied references and the additional searches documented in the evidence records.”
    **Note:** Retain the final sentence requiring method-specific reproduction checks.

## Repetition that should be managed, not removed wholesale

- Development/selection/final-test separation appears in AutoDAN-Turbo, subliminal training, Section 6 and Section 8. These are legitimate method-specific requirements. Keep Section 6 as the common protocol, and shorten method-specific repetitions only when the local text explicitly points back to it.
- Query/compute accounting appears repeatedly because construction, training and evaluation costs differ by method. Do not replace this with a generic “use matched budgets” sentence: the component lists prevent costs from being hidden.
- Strict-versus-relaxed and accepted-versus-proposed distinctions are essential controls. The recurring weakness is terminology drift (“draft,” “proposal component,” “proposal head”), not the recurrence of the controls.
- Phrases such as “record … separately,” “does not establish …,” and “before comparing …” recur, but usually attach to different scientific failure modes. Edits should name the measurement or defect more directly rather than delete the caution.

## Highest-priority standalone-document gaps

1. Define the relationship between the trained student, the EAGLE3 draft and the proposal head.
2. Enumerate the six factorial prefill/reasoning conditions.
3. Identify the conditions behind the SpecGuard Table VIII and TAIS percentages.
4. Define the cost-table units “pipeline cells,” “interval calculation,” and the ten-hour time estimate.
5. Supply accessible evidence-record links and identify the unnamed local starting files.
6. State whether the 92-ID categories are disjoint and whether the further eight studies are additional.

No source edits were made. These recommendations address readability and referents; they do not establish that source claims, review coverage or proposed experiments have been validated.

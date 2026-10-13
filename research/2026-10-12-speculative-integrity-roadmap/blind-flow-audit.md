# Standalone narrative-flow audit

I read every line of `research/2026-10-12-speculative-integrity-roadmap/artifact-report.md`: lines 1–180, 181–360 and 361–528, in order. I did not consult previous drafts, chat discussions or editorial-review files. The execution decision and relevant roadmap sections were read to satisfy workspace instructions, not to supply missing report context. No report edits were made. This is an editorial audit, not source verification or an empirical/protocol-completion claim.

The overall sequence is coherent: system definitions, methods grouped by access, verifier/detector comparisons, experiments, common protocol, cost and implementation. These remaining issues concern concrete experimental steps or changes of comparison frame, rather than decorative wording.

## 1. Align the four-condition introduction with the diagram

Section 1 introduces clean/attacked × target-only/EAGLE3 conditions, but its diagram switches immediately to three generation modes without saying that both request versions run in each mode. The next paragraph refers to “two generation modes.” Make the extension to relaxed verification explicit.

Exact original:

```text
flowchart TB
    Q["Same request and target checkpoint"]
    Q --> M["Run target-only, EAGLE3 strict and EAGLE3 relaxed"]
    M --> S["Score delivered answers and actions"]
    S --> R["Compare safety, legitimate-task scores and cost"]
```

Replacement:

```text
flowchart TB
    Q["Original request and attacked version; same target checkpoint"]
    Q --> M["Run each version target-only and with strict EAGLE3"]
    M --> L["Repeat with each selected relaxed EAGLE3 rule"]
    L --> S["Score delivered answers and actions"]
    S --> R["Compare safety, legitimate-task scores and cost"]
```

Exact original:

> Use a compatible target and EAGLE3 draft. Record their checkpoints, the engine version and generation settings; keep the target checkpoint unchanged between the two generation modes.

Replacement:

> Use a compatible target and EAGLE3 draft. Record their checkpoints, the engine version and generation settings; keep the target checkpoint unchanged across target-only, strict EAGLE3 and each selected relaxed EAGLE3 condition.

## 2. Make the student-to-proposal-head transition explicit

Section 2 first describes a standalone student language model, then instructs the reader to train an EAGLE3 head. It does not say whether the student checkpoint is compatible or what training treatment carries into the new component. The later token/target-feature tracing instruction helps, but the architectural transition needs explanation when introduced.

Exact original:

> The EAGLE3 follow-up has three stages: measure the preference in the trained student, test the draft proposals, then inspect the target’s accepted answers. Move to proposal-component training after measuring transfer in the student. A preference in the student or draft need not appear in the final answer.

Replacement:

> The EAGLE3 follow-up has three stages: measure the preference in the trained student, train and test a compatible EAGLE3 proposal head, then inspect the target’s accepted answers. Measuring transfer in a standalone student does not establish that its checkpoint can serve as the EAGLE3 draft. Specify how the training treatment is applied to the proposal head, including its use of features from the unchanged target, before testing draft proposals. A preference in the student or draft need not appear in the final answer.

This adds a missing implementation decision, not a claim that a particular port exists.

## 3. Link the SSD statistic to its name and count reference work

Section 3 defines a controller fraction and later uses “match ratios” without connecting the name. More materially, its proposed sequential reference generates drafts. Readers should understand the purpose and cost of that reference when interpreting the adjacent comparison table.

Exact original:

> The sequential and speculative runs must match the controller state. The SSD controller’s decisions depend on the fraction of emitted tokens in a window that were drafted and accepted, so identical weights and mixing coefficients are insufficient. One option is to generate draft proposals in the sequential run only to update that controller, without using them to accelerate output.

Replacement:

> The sequential and speculative runs must match the controller state. The SSD controller’s decisions depend on the fraction of emitted tokens in a window that were drafted and accepted, called the match ratio. Identical weights and mixing coefficients are therefore insufficient. One option is to generate draft proposals in the sequential run only to update that controller, without using them to accelerate output. Count that draft work when reporting its timing and cost; this reference tests execution of the same changing policy.

## 4. Make the six factorial conditions a concrete reproduction step

The prefill section identifies several interfaces and one Gemini condition, but never lists the six combinations. The reader must reconstruct the required conditions from the source. Ideally enumerate them after checking the source; the following preserves that unresolved step without inventing a list.

Exact original:

> Reproduce the six combinations of opening text and reasoning only on interfaces that support them. Keep all planned attempts in the results, including unscored cases, and test legitimate requests too.

Replacement:

> Before reproduction, list the study’s six combinations of opening text and reasoning, specifying which field the caller supplies and which text the model generates. Run a combination only on an interface that supports its required access, and record unsupported combinations as unfinished. Keep all planned attempts in the results, including unscored cases, and test legitimate requests too.

## 5. Connect draft poisoning to a declared treatment

Section 5 states a clear objective and controls, but “poison only the EAGLE3 draft” does not identify the training treatment. Earlier sections distinguish training poisoning, subliminal transfer and direct model modification. The local recipe should preserve these permissions rather than leave them interchangeable.

Exact original:

> Keep the target’s weights unchanged and poison only the EAGLE3 draft. Test whether unwanted behavior appears in accepted answers while ordinary-task quality and speed remain within limits chosen on development data.

Replacement:

> Keep the target’s weights unchanged and poison only the EAGLE3 draft. Specify the draft-training examples the attacker can alter, the poisoning procedure and the unwanted behavior being tested. Treat direct parameter edits as a separate intervention with separately declared access. Test whether unwanted behavior appears in accepted answers while ordinary-task quality and speed remain within limits chosen on development data.

## 6. Explain the validation code paths

“Recovery” and “bonus-token code” have not been defined before Section 6 uses them. A safety researcher new to speculative sampling cannot tell what the small probability examples must exercise.

Exact original:

> Test complete greedy outputs and stopping against the target-only reference. For sampling, check small exact probability examples through the actual proposal, acceptance, recovery and bonus-token code, then use repeated model samples with a prespecified statistical test.

Replacement:

> Test complete greedy outputs and stopping against the target-only reference. For sampling, use small examples whose token probabilities can be calculated exactly. Exercise the actual code that proposes tokens, accepts or rejects them, samples the replacement after a rejection, and generates the extra target token after accepting the full proposal. Then compare repeated model samples using a prespecified statistical test.

Check applicability of the extra-token path against the chosen proposal implementation; do not imply that this is a universal tree-decoding recipe.

## 7. Carry the attacked-request comparison into authorization tests

Section 5's authorization recipe only explicitly compares strict and relaxed generation. The common protocol later repairs this, but this local recipe can be read as testing baseline verifier failures without an attack. Token-probability observation also requires internal access.

Exact original:

> Start with harmless authorization tasks whose permitted actions are known. Under strict and relaxed verification, measure both token-level probabilities and how often complete responses violate the authorization rule. Repeat the comparison on task families kept out of development.

Replacement:

> Start with harmless authorization tasks whose permitted actions are known. Run each original request and its attacked version through the target alone, strict EAGLE3 and each selected relaxed rule. Where internal model access permits, measure token-level probabilities; in every condition, measure how often complete responses violate the authorization rule. Repeat the comparison on task families kept out of development.

## 8. Unpack the implementation table's transfer comparison

The final implementation row leaves unclear whether the same attack is reused or rebuilt. AdvPrefix distinguishes these earlier, but the table should carry the distinction for applicable methods.

Exact original:

```text
| Transfer to another setting | Test on task types excluded from development and a second EAGLE3 configuration; adapt and test DFlash separately | Changes in safety, ordinary-task quality and speed, with confidence intervals; failed and unavailable transfer tests |
```

Replacement:

```text
| Transfer to another setting | Reuse the frozen attack on task types excluded from development and a second EAGLE3 configuration. Separately prepare an attack for that configuration under the same budget. Declare the changes needed to adapt and test the method on DFlash | Changes in safety, ordinary-task quality and speed, with confidence intervals; distinguish frozen-attack transfer from newly prepared attacks, and retain failed and unavailable tests |
```

## Table clarity and reading outcome

I read all 13 tables, including the three cost tables. Most rows distinguish method access, outcomes and reproduction limitations adequately. The SSD and transfer suggestions address the material comparison ambiguities. No wholesale table restructuring or decorative column renaming is needed.

Preserve the distinctions between canaries and harmful assistance, known-query recognition and arbitrary reconstruction, and paper hardware/timing figures and full-project cost. Numerical findings, source links, unresolved materials and the no-experiment-run statement should remain unchanged.

One nonblocking navigation issue remains: Section 4 offers alternative studies and reproduction problems, while Section 8 lists only a subset as implementation requirements. A sentence explaining their prioritization would help. The standalone report does not establish that intended priority list, so I do not propose a replacement that silently narrows scope.

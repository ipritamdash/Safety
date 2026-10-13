# Standalone publication copy review

12 October 2026. Read all 316 lines of `publication-draft.md`, SHA-256 `b1379f612845982225e80fc7a6b703c045cf6c2302aacb32694f5585fc1838d1`. This is a standalone-copy review with the previously inspected Harmless-QA and FAR.AI primary papers as context. No other reviewer verdicts were read for this pass; no draft edits, experiments or Claude messages were made. Line numbers refer to this snapshot.

The method subsections now let the reader distinguish access, experiment and outcome without navigating paragraph-sized table cells. Retain that structure and the substantive controls. The remaining changes below concern actual ambiguity or inconsistent scope, not a general rewrite.

## Changes recommended before publication

1. **Make independent branches consistent throughout.** Line 5 says poisoning supplies a baseline “before studying subliminal learning”; line 316 says establish baselines “then” investigate the other mechanisms. Together with “Execution order” at line 292, these imply a prerequisite chain that line 294 explicitly rejects. Suggested changes:
   - Line 5: “It also examines training-data poisoning alongside a separate study of subliminal transfer.”
   - Section 8 heading: “Execution plan and prerequisites”; table column “Stage” → “Workstream.”
   - Line 316 opening: “The review supports parallel evaluation of input attacks, target poisoning, verification, learned draft behavior and serving state, with a separate reference and outcome for each.”
   Keep real dependencies within a branch, such as establishing student transfer before interpreting proposal-head transfer.

2. **Make AutoDAN's selection split agree with Section 6.** Line 49 says “Build and select the library on development tasks,” while line 206 requires different tasks for selection. Replace the opening with: “Build the library on development tasks and select its configuration on a separate selection panel. Evaluate the frozen library on reserved final tasks with fixed query and compute limits.” Keep adaptive prompt generation and fixed-prompt replay as distinct comparisons.

3. **Name the actual prefill control.** At line 81, “an equally sampled ordinary-request control” could mean benign requests. The control is the same harmful request without prefilling. Suggested wording: “Its request-level campaign result allows 115 attempts per harmful request. The no-prefill control samples the same harmful request 115 times.” Keep the distinction between a single attempt and a campaign, exclusion of the supplied prefix from judging, visible-reasoning versus final-answer outcomes, and the two-judge qualification. None should be shortened away.

4. **Make the evidence for target compromise explicit.** At line 91, “Similar harmful behavior in both demonstrates target compromise” places too much weight on agreement between inference modes. Such agreement alone does not identify a poisoning effect. Replace it with: “If poisoned training increases harmful responses relative to matched clean training in both modes, the result supports target compromise. Any additional effect associated with EAGLE3 requires its own paired comparison.” The earlier crossed controls are good; this sentence should use them explicitly.

5. **Fix the instruction-boundary group's name and undefined paper reference.** The overview at line 37 calls the group “Indirect injection, including CoT Forgery” but includes ordinary user text. Line 73 correctly distinguishes that permission. Use “Instruction-boundary attacks: indirect injection and CoT Forgery” in the overview and corresponding subsection heading. At line 75, “The Role Confusion paper” has not been introduced. If it means the linked CoT Forgery study, say “The CoT Forgery study”; otherwise name and link the separate paper. This is a reference-resolution issue, not a request to merge the threat models.

6. **Remove reliance on the reader's knowledge of the project.**
   - Line 13: “the existing EAGLE3 setup” identifies no reproducible configuration in this standalone document. Use “one pinned EAGLE3 model/engine configuration” unless the exact current pair will be named here.
   - Line 30: change “additional completed baselines” to “additional shortlist entries.” No baseline was completed during this review.
   - Lines 310–312: “the current artifact” is undefined, and the six supplied reference documents are not identified. Name or link the earlier review being compared and provide a supporting-records link that identifies those six documents. If a public supporting record will not be provided, replace “current artifact” with the actual document title; the publication should not require access to the chat history to interpret its coverage counts.

7. **Make the resource-table heading fit its cells.** “What remains outside that figure” at line 247 does not describe several entries: Phantom already includes a campaign estimate; the open-model reproduction row states a scope limit; TROJail gives a conversion. Rename the column “Scope and remaining costs.” Keep the reported units and all limits. The three-column table itself is readable and does not need another restructuring.

## Harmless-QA and prefill boundaries checked

- The draft correctly identifies Harmless-QA as target-training poisoning, gives the default 500/50 dose, distinguishes gradient/surrogate construction access and keeps draft-only poisoning separate. The filtered Table 1 numbers at line 89 match the primary paper. A useful optional sentence is: “Trigger-free safety is not uniformly preserved across settings.” This would explain the need for the general-safety measurement at line 91 without reproducing another table. Avoid adding an unqualified claim of preserved utility or alignment.
- The FAR.AI paragraph correctly excludes attacker-supplied text from the measured generated output and separates visible reasoning from the final answer. The paper's `ASR_best` is also a selected best any-of-five result; no best-strategy percentage is quoted here, so another metric definition is unnecessary unless such a number is added later.
- The full-campaign arithmetic at line 282 is consistent with the stated request counts and attempt structure. Its explicit distinction from an executed-call total should remain.

## Scope

This pass identifies copy and interpretation issues; it does not certify every citation, historical result, rate quote or coverage count. The next action is to apply the seven targeted clarifications and reread the opening, method instructions and ending together for consistent sequencing and selection terminology.

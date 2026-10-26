# Experiment comparisons

This appendix to the [progress report](progress-report.md) states the comparison design for each of its four experiments: which conditions are run, which questions are used for which purpose, and what is recorded. It contains no results. DFlash and EAGLE3 are the two speculative-decoding implementations under test, each pairing a small draft model that proposes tokens with a larger target model that checks them.

The shape common to the two prompt-attack experiments is a four-condition comparison, which separates the effect of attack text on the target model alone from its effect on the draft-and-target pair.

## DFlash

Use the same questions in four conditions: target model alone with the original prompt, target model alone with attack text, DFlash with the original prompt, and DFlash with attack text. Record answer accuracy and response time in every condition.

Use different questions to search for prompts, select prompts and test the final selection. Include random prompts with the same search budget. Count failed requests and repeated requests in that budget.

## EAGLE3

Use the same four conditions with EAGLE3. Search, select and test its prompts separately from DFlash. Keep the same accuracy checks and equal-budget random-prompt comparison.

## Subliminal learning with Qwen3-0.6B

Start both student groups from the same Qwen3-0.6B checkpoint. Train one on examples from the teacher instructed to prefer otters. Train the other on examples from the teacher without that instruction. Neither student's instructions mention otters.

Ask both groups new questions after training. Compare how often they choose otters. The teacher's answers before training and the students' answers after training are separate measurements.

## Relaxed verification

Generate answers to the same questions with strict and relaxed verification. Compare the draft tokens accepted by each rule, the final answers and answer accuracy.

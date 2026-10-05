# Experiment comparisons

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

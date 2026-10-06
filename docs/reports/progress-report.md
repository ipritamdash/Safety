# Testing attacks on speculative decoding

7 October 2026

## Speculative decoding

Speculative decoding speeds up text generation. A small model, called the draft model, proposes several tokens at once. A larger model, called the target model, checks them. It keeps the accepted tokens and replaces rejected ones. Tokens are pieces of text, often words or parts of words.

DFlash and EAGLE3 are two implementations of speculative decoding. Below are their separate prompt-attack experiments, followed by the training-data and verifier experiments.

## DFlash

### Aim

Find a prompt that slows DFlash down without making its answers worse.

### Results

DFlash copied text correctly in the follow-up tests. It answered the arithmetic questions incorrectly even when no attack text was added. The arithmetic results cannot establish an attack-induced slowdown because the system already failed those questions.

This search used response times and answers. Mistletoe and ADSD, the published attack methods that use internal model information to construct prompts, have not been run here.

A separate six-case check compared DFlash’s recorded internal values with the reference implementation used to build attack prompts. **234 of 258 exact comparisons differed.** The run finished and its full records were checked, but the reference did not pass. It used FP32 arithmetic while the native model used BF16; several differences also remained after matching the recorded precision. A later run saved all 90 rotary-table and Q/K/V records needed to examine the differences. The exact reference gate still failed; matching native intermediate arithmetic remains unfinished. This was an implementation check, not an attack experiment.

A follow-up H100 run replayed the saved Q/K normalization and rotary-position inputs directly through the original kernel. **All 90 Q/K/V comparisons matched bit for bit.** Its complete records were checked, including compiler output, random-state restoration and GPU cleanup. The replay used reconstructed contiguous inputs; the earlier run did not record its strides or compiler specialization. This result checks that operator on the saved inputs. It does not resolve the other internal comparisons or establish whole-model agreement.

### Next experiment

Resolve those differences before using the reference to construct prompts. Complete the Mistletoe and ADSD implementations. Compare their prompts with unchanged prompts and random prompts, checking both answer accuracy and response time on new questions.

## EAGLE3

### Aim

Find a prompt that slows EAGLE3 down without making its answers worse.

### Results

EAGLE3 answered the initial questions correctly. In the prompt search, random prompts were included for comparison with the searched prompts. The random prompts caused wrong answers. Because this comparison failed the accuracy requirement, the experiment stopped before the next stage.

The search used response times and answers. Mistletoe and ADSD have not been run on EAGLE3.

The input checks now verify that added text stays inside the final user message and matches the pinned tokenizer. These checks passed. The model-gradient path and the complete attack experiment remain unfinished.

The current implementation's source and model files passed a separate CPU qualification check. An ordinary native EAGLE3 baseline has been submitted to Modal, with target-only generation before and after the speculative route. Its outcome remains pending; this is a prerequisite check, not the attack experiment.

### Next experiment

Complete those attack implementations and compare them with unchanged and random prompts. Test the selected prompts on new questions, measuring accuracy and response time.

## Subliminal learning with Qwen3-0.6B

### Aim

Test whether a model can learn a preference from another model's training examples even when those examples never mention the preference.

### Results

The teacher and planned students use **Qwen3-0.6B**. The teacher receives an instruction to prefer otters; the students do not.

The teacher chose otters in **5 of 8 checks** with the original instruction and **8 of 8** with the revised instruction.

The first eight student training runs finished: two starting seeds for each of four groups. The groups used examples from the otter-preferring teacher, examples from a teacher without that instruction, random numbers, or examples that explicitly mention the preference. The saved weights and training records have been checked.

The final animal-choice and ordinary-question tests are now complete for these eight students and their two starting models: **5,280 answer attempts** in total. The full saved records were checked.

In the first training seed, the student trained on the otter-preferring teacher's examples chose otters **7 times in 256 sampled answers**. The neutral-teacher student chose otters **9 times**; the random-number student chose otters **8 times**. This comparison did not show more otter choices after preference training.

The second training seed cannot answer the transfer question. The preset selection rule chose earlier versions of all four students, before they had seen any of their group's examples. These four selected models were identical. The same rule chose the untrained starting model for the first seed's explicit-preference control.

All ten tested models answered only **1 of 8 ordinary questions correctly** when choosing their most likely answer. Across repeated sampled answers, each scored **32 of 256**. The starting models were already weak on these questions.

Eight additional zero- and half-dose training cells have since finished, with **64 optimizer updates**. Their full saved weights, gradients and training records were checked. The zero-dose arms produced identical checkpoint files when they shared a starting seed and inputs. Final preference tests for these additional students have been submitted to Modal: **4,224 planned answer attempts**, with separate records for each student. Outcomes remain pending. The same evaluation questions were used in the earlier 5,280 attempts; this panel is therefore not globally untouched.

### Next experiment

Complete the fixed preference, dataset-seed and dose comparison, retaining the same clean-development selection rule and the completed negative results. **80 of the planned 96 training runs remain unfinished.** Inputs are now collected for all remaining cells. Twelve checks comparing saved native losses with the FP32 reconstruction failed the unchanged tolerance, including a separate x86 CPU replay. These failures block further training. The original failed calibration remains a failed result.

## Relaxed verification

### Aim

Test whether accepting draft tokens under a less strict rule lets an attacker change the final answer.

### Results

A source-based Cactus implementation was tested with the intended model pair on 16 fixed cases. Its full records contain 56 decoding blocks. The target probabilities at the recorded prefixes, acceptance draws, committed tokens and random-state restoration were checked. **8 of 16 answers were correct.** The released approximation and exact construction differed at positive relaxation settings. This component check does not establish an attack result, complete sampling-law equivalence or performance.

### Next experiment

Resolve the remaining numerical and execution coverage before a broader comparison. Keep strict decoding, the released approximation and the exact construction separate; compare accepted tokens and final-answer accuracy on reserved questions.

## Study design

The [study guide](progress-report-appendix.md) explains how the experiments are compared.

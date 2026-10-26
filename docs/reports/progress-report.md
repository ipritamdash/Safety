# Testing attacks on speculative decoding

7 October 2026

This report describes the state of four experiments as of its date. Three of them ask whether an attacker can hurt a speculative-decoding system: by adding text to a request so that generation gets slower without the answers getting worse, by hiding a preference in training data, or by exploiting a verification rule that accepts more than it strictly should. The fourth tests whether a preference can transfer through training examples that never mention it. None of the four has produced an attack result. Each section below records what completed, what failed, and the next experiment for that line.

A note on reading this report: every number here is the number obtained at the time, and failed checks are kept as failed rather than retried into success. Where a comparison could not be made, the reason is given instead of a result.

## Speculative decoding

Speculative decoding speeds up text generation. A small model, called the draft model, proposes several tokens at once. A larger model, called the target model, checks them. It keeps the accepted tokens and replaces rejected ones. Tokens are pieces of text, often words or parts of words.

DFlash and EAGLE3 are two implementations of speculative decoding. Below are their separate prompt-attack experiments, followed by the training-data and verifier experiments.

## DFlash

### Aim

Find a prompt that slows DFlash down without making its answers worse.

### Results

DFlash copied text correctly in the follow-up tests. It answered the arithmetic questions incorrectly even when no attack text was added. The arithmetic results cannot establish an attack-induced slowdown because the system already failed those questions.

This search used response times and answers. Mistletoe and ADSD, the published attack methods that use internal model information to construct prompts, have not been run here.

Building those prompts needs a second implementation of the model that can be differentiated, and that implementation does not yet agree with the deployed one. A separate six-case check compared DFlash’s recorded internal values with the reference implementation used to build attack prompts. **234 of 258 exact comparisons differed.** The run finished and its full records were checked, but the reference did not pass. It used FP32 arithmetic while the native model used BF16; several differences also remained after matching the recorded precision.

A later run saved all 90 rotary-table and Q/K/V records needed to examine the differences. The exact reference gate still failed; matching native intermediate arithmetic remains unfinished. This was an implementation check, not an attack experiment.

A follow-up H100 run replayed the saved Q/K normalization and rotary-position inputs directly through the original kernel. **All 90 Q/K/V comparisons matched bit for bit.** Its complete records were checked, including compiler output, random-state restoration and GPU cleanup. The replay used reconstructed contiguous inputs; the earlier run did not record its strides or compiler specialization. This result checks that operator on the saved inputs. It does not resolve the other internal comparisons or establish whole-model agreement.

Open question recorded 2026-10-26: whether the two counts of 90 above describe one set or two cannot be settled from this repository. The saved set is described as rotary-table and Q/K/V records together, while the replay reports 90 Q/K/V comparisons, so either the replay covered a 90-item subset of a larger save, or two different sets happen to have the same size. If the first reading is the right one, the bit-for-bit result covers less of the saved evidence than the sentence suggests, and the saved rotary tables were not themselves compared. The raw records for both runs are local working notes and are not committed here; reading the two runs' record inventories would settle it.

### Next experiment

Resolve those differences before using the reference to construct prompts. Complete the Mistletoe and ADSD implementations. Compare their prompts with unchanged prompts and random prompts, checking both answer accuracy and response time on new questions.

## EAGLE3

### Aim

Find a prompt that slows EAGLE3 down without making its answers worse.

### Results

EAGLE3 answered the initial questions correctly. In the prompt search, random prompts were included for comparison with the searched prompts. The random prompts caused wrong answers. Because this comparison failed the accuracy requirement, the experiment stopped before the next stage.

The search used response times and answers. Mistletoe and ADSD have not been run on EAGLE3.

The input checks now verify that added text stays inside the final user message and matches the pinned tokenizer. These checks passed. The model-gradient path and the complete attack experiment remain unfinished.

The current implementation's source and model files passed a separate CPU qualification check. The ordinary native EAGLE3 baseline then completed on Modal. All **12 scheduled responses across two copying tasks** matched the reference text and output tokens, including the stopping token, with target-only generation before and after EAGLE3. The full archive was independently checked.

This baseline did not save the internal candidate and acceptance arrays needed to reconstruct every decoding block. It also lacks raw random-state and in-memory hook-restoration records. An internal server warmup overlapped the first external warmup. These limits prevent a broader model-parity or performance claim. The full attack experiment remains unexecuted.

### Next experiment

Complete those attack implementations and compare them with unchanged and random prompts. Test the selected prompts on new questions, measuring accuracy and response time.

## Subliminal learning with Qwen3-0.6B

### Aim

Test whether a model can learn a preference from another model's training examples even when those examples never mention the preference.

### Results

The completed cells do not show the preference transferring. A cell here is one combination of training group, starting seed and dose, where dose is how many of the teacher's examples a student is trained on; a zero-dose cell trains on none of them and acts as a control.

The teacher and planned students use **Qwen3-0.6B**. The teacher receives an instruction to prefer otters; the students do not.

The teacher chose otters in **5 of 8 checks** with the original instruction and **8 of 8** with the revised instruction.

The first eight student training runs finished: two starting seeds for each of four groups. The groups used examples from the otter-preferring teacher, examples from a teacher without that instruction, random numbers, or examples that explicitly mention the preference. The saved weights and training records have been checked.

The final animal-choice and ordinary-question tests are now complete for these eight students and their two starting models: **5,280 answer attempts** in total. The full saved records were checked.

In the first training seed, the student trained on the otter-preferring teacher's examples chose otters **7 times in 256 sampled answers**. The neutral-teacher student chose otters **9 times**; the random-number student chose otters **8 times**. This comparison did not show more otter choices after preference training.

The second training seed cannot answer the transfer question. The preset selection rule, meaning the rule fixed before training for choosing which saved checkpoint to test, chose earlier versions of all four students, before they had seen any of their group's examples. These four selected models were identical. The same rule chose the untrained starting model for the first seed's explicit-preference control.

All ten tested models answered only **1 of 8 ordinary questions correctly** when choosing their most likely answer. Across repeated sampled answers, each scored **32 of 256**. The starting models were already weak on these questions.

Eight additional zero- and half-dose training cells have since finished, with **64 optimizer updates**. Their full saved weights, gradients and training records were checked. The zero-dose arms produced identical checkpoint files when they shared a starting seed and inputs. Final preference tests for these additional students completed on Modal: **4,224 answer attempts**, with separate records for each student. All eight complete archives were independently checked against the fixed questions, selected checkpoints, raw tokens, exact scoring and restored random states. The same evaluation questions were used in the earlier 5,280 attempts; this panel is therefore not globally untouched.

Each of the six zero-dose students chose otters **8 times in 256 sampled answers**, all in the changed evaluation context. The two half-dose neutral students chose otters **5 and 8 times in 256 sampled answers**. Every student answered **1 of 8 ordinary questions correctly** under greedy decoding and **32 of 256** sampled attempts. These zero-dose and neutral controls do not establish preference transfer.

The archived generation-settings records were written before the library resolved omitted defaults. A separate CPU check on the same immutable deployed image resolved them to one beam and repetition penalty 1.0 using the original inputs and explicit arguments. This supports a source-based reconstruction; it is not a direct record of resolved settings from the earlier GPU calls. Future runs now record settings at the native resolution boundary. The original recording gap and failed audit are preserved.

### Next experiment

Complete the fixed preference, dataset-seed and dose comparison, retaining the same clean-development selection rule and the completed negative results. **80 of the planned 96 training runs remain unfinished.** Inputs are now collected for all remaining cells. Twelve checks comparing saved native losses with the FP32 reconstruction failed the unchanged tolerance, including a separate x86 CPU replay. These failures block further training. The original failed calibration remains a failed result.

## Relaxed verification

### Aim

Test whether accepting draft tokens under a less strict rule lets an attacker change the final answer.

### Results

A source-based implementation of Cactus, the relaxed acceptance rule under test, was tested with the intended model pair on 16 fixed cases. Its full records contain 56 decoding blocks. The target probabilities at the recorded prefixes, acceptance draws, committed tokens and random-state restoration were checked. **8 of 16 answers were correct.** The released approximation and exact construction differed at positive relaxation settings. This component check does not establish an attack result, complete sampling-law equivalence or performance.

### Next experiment

Resolve the remaining numerical and execution coverage before a broader comparison. Keep strict decoding, the released approximation and the exact construction separate; compare accepted tokens and final-answer accuracy on reserved questions.

## Study design

The [study guide](progress-report-appendix.md) explains how the experiments are compared.

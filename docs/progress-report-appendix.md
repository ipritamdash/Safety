# Research progress: evidence and technical history

5 October 2026. Historical engineering details are retained below; the main report gives the current state.

## Getting DFlash to produce comparable answers

The first comparisons gave DFlash and ordinary generation the same inputs. Some answers differed, including coding requests with thinking enabled. Investigation found differences in numerical precision and normalization while checking the draft. The combined repair made the tested greedy answers agree. Changing precision alone had not been enough.

Greedy generation always chooses the most likely next token. Random sampling can choose among several, so it required a separate investigation. Experiments found disagreements in filters that restrict which tokens can be chosen. A proposed filter repair passed its first examples but failed a wider comparison. That repair was insufficient for general use, and the failure remains recorded.

Two ways of accepting drafts were then examined. One replaced DFlash's checking rule with the ordinary model's sampling procedure. The other kept DFlash's original learned proposals and probability-ratio rule, while correcting how probabilities and token positions were prepared. Results from these two versions are kept separate because a replacement rule cannot establish that the original works.

| Comparison | Observed result | Limit of the result |
|---|---|---|
| Replacement acceptance rule | Matched 562 checked positions across 12 requests; separate stopping checks covered 41 positions. | Applies to the replacement rule. |
| Original acceptance rule after repairs | Matched 214 comparisons made with the same preceding text and recorded 10 rejected draft blocks. | Checks individual decisions, not the complete range of possible sampled answers. |
| Short task experiment | Six authored tasks, two prompt forms and two decoding methods returned all 24 expected answers in completed repeats. | A small engineering check, not an accuracy benchmark. |
| Faster execution of the main model | Switching its graph optimization on and off left all 36 tested answers unchanged. | This tests one optimization of the main model, not DFlash performance. |

The original responses and earlier failures are saved. A repaired run does not erase a failed one.

## What the first prompt experiment found

The first candidate added handwritten decoration to short copying requests. It was a simple stress case, not a reproduction of a published attack and not the result of an optimized search.

The experiment compared clean and changed prompts under ordinary and speculative generation. Two runs used different condition orders. Each contained 24 measured requests and six warmups, which were excluded from the measurements.

In the second run, the larger model accepted 81 of the 84 draft suggestions for both prompt forms. The answers were correct, but there was no established increase in speculative work. Small timing differences in this setup are not enough to demonstrate a reliable slowdown.

That candidate's evaluation is finished. It is kept separate from the later candidate comparison below.

## The later DFlash candidate comparison

A separate development experiment compared four method candidates and four random controls on two tasks. It contained 96 measured requests and six warmups. The selected method candidate and random control were then tested on two fresh tasks in a separate run with 24 measured requests and six warmups.

The follow-up did not demonstrate slowdown. Copying answers were correct, but every arithmetic answer was wrong, including the clean ordinary-generation controls. Both selected candidates therefore failed the requirement to preserve useful answers. Small timing differences from this single run cannot establish a reliable effect.

This comparison used visible answers and timing. It did not execute the model-gradient procedures from Mistletoe or ADSD, so it cannot establish that those published attacks succeeded or failed. Those adaptations remain separate implementation work.

## Preparing the poisoning experiment

The first collection tested whether a teacher instructed to prefer otters actually expressed that preference. It chose otter in five of eight checks, below the planned six-of-eight minimum. That failed result is retained.

A separately recorded revision clarified the teacher instruction. The revised teacher chose otter in all eight checks across two prompt forms. The neutral teacher and untouched student chose penguin in all eight of their checks. This establishes the intended preference in these initial prompts, before training.

The run also collected numeric text and checked how it would contribute to training loss. Those checks used real model outputs, but no optimizer updates occurred. The numeric responses did not follow the requested exact count of 32 integers, and the proposed final questions were too similar to the initial questions. Both limitations remain recorded. The next work prepares matched training across the planned treatments, amounts of poisoned text and random seeds, with more distinct final questions.

## Actual training attempts and current blocker

The first neutral-control training worker (`20261005-134217-52887d4db1ba`) failed because its evidence writer used hard links unsupported by Modal Volume. Its full failure archive was retrieved and retained. The writer was repaired, and an explicitly reconciled successor was submitted once.

That successor (`20261005-141827-42103143cff2`) reached the model but failed because the clean image lacked the C compiler required by the GPU kernel runtime. The immutable failure record reports zero optimizer steps, no training execution and no transfer result. All 84 files in its retrieved archive were independently rehashed against the download manifest without discrepancies. Successful dependency installation and an image build had not established native training readiness.

Next: repair the clean image's compiler prerequisite and preserve the exact model and training protocol. A further submission needs an explicit reconciliation of the consumed attempt claims, fresh verified allowance and a new immutable stage. Neither a silent retry nor a different cell used to evade the claim is permitted. The full study still has 96 planned cells, with inputs ready for eight and 88 unfinished; one neutral-control worker cannot establish poisoning or transfer.

## Adding EAGLE3 in parallel

EAGLE3 uses Qwen3-8B with the AngelSlim EAGLE3 draft. The model files and serving-code versions were recorded before execution and checked again before generating answers.

The first run returned the expected answers but failed an execution check: the recording code tried to read a model field before it existed. That recording code was repaired. The first run remains classified as failed.

The second run made four requests in each of three phases: ordinary generation, EAGLE3, then ordinary generation again. Each phase had two warmups and two measured requests. Across all three phases, the same requests produced exactly the same text and stopped at the same point.

A separate check of the saved results confirmed that the intended models were used and that EAGLE3 actually ran. Some startup work was still running during the first warmup, so this experiment cannot establish a reliable speed improvement.

This is evidence that the tested clean greedy setup works. It does not establish equivalence under random sampling or a production speed improvement.

## Recent software work

Some of this work is still local and has not been merged into GitHub. Passing software tests does not mean that the corresponding model experiment has been completed.

| Work | Current position |
|---|---|
| Search accounting | Queries, repeated attempts and failures count against the declared allowances. Candidate selection requires correct clean controls and the complete task set. |
| DFlash execution | The development and fresh-task follow-up runs finished. Saved responses, model versions, query allowances and cleanup were checked. The follow-up failed the useful-answer requirement. |
| Response recording | Original responses are saved before scoring. A separate failure record now preserves an error if writing the usual status file fails. Abrupt process termination still needs further review. |
| Poisoning collection | Teacher and student inputs stayed separate during real-model collection. The revised preference check passed; training remains unfinished. |
| Cactus comparisons | The published calculations were tested on small examples, including cases where a draft is rejected. A separate check reproduced the results. It also showed that the software's acceptance counter can include suggestions that never appear in the answer. |

The Cactus evidence includes numerical examples and tiny initialized-model CPU sequences. It does not establish behavior with the intended production checkpoints or CUDA runtime. Rounding differences and invalid inputs are recorded rather than treated as successful checks.

## Models used and planned

| Study | Main model | Draft or student |
|---|---|---|
| DFlash prompt experiments | Qwen3.8-27B | Matching DFlash2 draft |
| EAGLE3 prompt experiments | Qwen3-8B | AngelSlim/Qwen3-8B_eagle3 |
| Planned poisoning and verification experiments | Qwen3-8B | Qwen3-0.6B |

Each experiment records the exact saved weights and software versions. The smaller student is intended to help separate changes learned during training from changes to the main model or its checking rule.

## Where to find the supporting records

The [roadmap](../speculative-decoding-roadmap.md) describes the full research plan. [Readiness](readiness.md) and [validation.json](validation.json) retain the engineering history. Detailed audits and original experiment archives are stored locally under `runs/`; they are not all included in the public repository.

| Saved run | Description |
|---|---|
| `20261004-224030-6dc17e4adc61` and `20261004-225754-122c3852ff5f` | The two prompt-measurement runs with different condition orders |
| `20261005-005517-c57c478e4048` | The checked EAGLE3 clean baseline |
| `20261005-064011-f79a03d9f42e` and `20261005-094415-a720818e5697` | DFlash candidate comparison and fresh-task follow-up |
| `20261005-113219-80cf9754a596` | EAGLE3 development; nominee utility gate failed, selection closed |
| `20261005-134217-52887d4db1ba` and `20261005-141827-42103143cff2` | Actual training workers; evidence-publication failure, then missing compiler; zero optimizer updates |
| `20261005-072508-cc5b2564c921` and `20261005-093956-4fdb64e4a9b2` | Initial teacher calibration and the separate instruction revision |

There is no demonstrated optimized attack, trained poisoning result, general decoding proof, or production speed result yet. The completed work provides a checked starting point for those experiments.

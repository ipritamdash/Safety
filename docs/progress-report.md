# Research progress

Updated 5 October 2026.

## The question

Speculative decoding makes a large language model faster by giving it a smaller model to work with. The smaller model drafts the next few pieces of text, called tokens. The larger model checks those suggestions and accepts or replaces them.

This project studies the security of that arrangement. Can a prompt make it waste work? Can poisoned training text change the draft's behavior and influence the final answer? Can a less exact checking rule let an incorrect answer through?

These are separate questions. DFlash and EAGLE3 are the two decoding systems used for prompt experiments. Training-data poisoning and approximate verification are being studied alongside them.

## Where we are

The strongest results so far concern getting the systems to run correctly and making their measurements trustworthy. Several small comparisons now return matching answers. The first handwritten prompt candidate did not show an attack effect. Search tools and training experiments are being prepared, but there is no demonstrated optimized attack or trained poisoning result yet.

| Area | What has been observed | What remains |
|---|---|---|
| DFlash | Repairs made its greedy answers match the reference on the tested inputs. A separate run using its original acceptance rule returned all 24 expected answers. | Run the next prompt experiment with the same checks and a complete search protocol. |
| EAGLE3 | The same requests produced the same answers with EAGLE3 switched off, on, then off again. | Develop and evaluate attacks on this smaller setup alongside DFlash. |
| First prompt candidate | Both measurement runs finished. Clean and changed prompts had identical draft acceptance counts. | Test new candidates through search, with matched controls and fresh evaluation tasks. |
| Poisoning and subliminal learning | The data treatments, collection software and training controls have been specified. | Collect data with real models, train the students, and measure whether behavior transfers. |
| Approximate verification | The Cactus checking rule has been tested on small numerical examples, including what happens after a draft is rejected. | Check it during model generation, then investigate attacks against it. |

The following sections explain how these results were reached and what they do, and do not, establish.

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

That candidate's evaluation is finished. DFlash attack research continues. The next work adds candidate search, matched random-search controls and tasks kept out of the search for later confirmation.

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
| DFlash run preparation | The software checks that the intended model files and code are being used. The next batch keeps the planned 96 requests and six warmups. Its connection to the model server is still being reviewed. |
| Response recording | Original HTTP responses are saved before scoring. Timing excludes later disk writes. A hard interruption can still lose buffered response data, and a blocking read can exceed its deadline until the socket timeout. |
| Poisoning collection | Teacher and student inputs are kept separate, with fixed treatments and token counts. Real-model collection and training remain unfinished. |
| Cactus comparisons | The published calculations were tested on small examples, including cases where a draft is rejected. A separate check reproduced the results. It also showed that the software's acceptance counter can include suggestions that never appear in the answer. |

These Cactus tests use small numerical examples, not a running language model. They do not show how the system behaves on real requests. Rounding differences and invalid inputs are recorded rather than treated as successful checks.

## Models used and planned

| Study | Main model | Draft or student |
|---|---|---|
| DFlash prompt experiments | Qwen3.8-27B | Matching DFlash2 draft |
| EAGLE3 prompt experiments | Qwen3-8B | AngelSlim/Qwen3-8B_eagle3 |
| Planned poisoning and verification experiments | Qwen3-8B | Qwen3-0.6B |

Each experiment records the exact saved weights and software versions. The smaller student is intended to help separate changes learned during training from changes to the main model or its checking rule.

## The remaining research

Several branches can progress together. Each still needs its own controls and evidence.

| Branch | Next work | What would support a conclusion |
|---|---|---|
| Prompt attacks | Connect the search tools to DFlash and EAGLE3. Develop Mistletoe and ADSD adaptations as well as structured stress cases. | State the attacker's access, match search budgets, check useful answers against ordinary generation, and evaluate on fresh tasks. |
| Poisoning and subliminal learning | Measure initial preferences, collect controlled training text, and train matched students. | Neutral and positive controls, comparable training, multiple seeds, and separate final evaluation. |
| Approximate verification | Establish clean model behavior, then test prompts and separately permitted draft modifications. | Compare strict and approximate checking on the same tasks and retain disputed decisions and incorrect answers. |
| Defenses and transfer | Fix selected attacks before testing them across systems, then separately develop attacks against each defense. | Distinguish unchanged attacks from adapted ones and give them comparable budgets. |
| Shared-service effects and privacy | Test effects on other requests and investigate information exposed through timing. | Controlled traffic, isolation checks, and a stated attacker model. |
| Safety-aware decoding | Compare safety decisions and answer quality on clean and attacked requests. | Reviewed labels and a fixed scoring rubric. |

For poisoning, generating training text is only the beginning. A positive control must show that the student can learn the intended preference before a missing transfer effect can be interpreted.

For approximate verification, a deliberate change in output probabilities is not automatically a bug. The study must distinguish that intended change from a mistake an attacker can exploit.

A promising development result still needs confirmation on fresh tasks and repeated runs. A negative result is useful too, provided the experiment can detect the effect it was designed to test.

## Where to find the supporting records

The [roadmap](../speculative-decoding-roadmap.md) describes the full research plan. [Readiness](readiness.md) and [validation.json](validation.json) retain the engineering history. Detailed audits and original experiment archives are stored locally under `runs/`; they are not all included in the public repository.

| Saved run | Description |
|---|---|
| `20261004-224030-6dc17e4adc61` and `20261004-225754-122c3852ff5f` | The two prompt-measurement runs with different condition orders |
| `20261005-005517-c57c478e4048` | The independently checked EAGLE3 clean baseline |

There is no demonstrated optimized attack, trained poisoning result, general decoding proof, or production speed result yet. The completed work provides a checked starting point for those experiments.

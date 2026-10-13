# EAGLE3: Work Completed So Far

Updated 10 October 2026

EAGLE3 speeds up a language model by giving it a draft to check. A small draft model proposes the next part of an answer, and the main model checks how much of it can be accepted. Accepting several proposed tokens together can be faster than generating them one at a time.

We wanted to know whether a user could interfere with that time saving by adding text to a question. The idea was to make the draft suggest more text that the main model would reject, while the main model continued to answer the question correctly.

We began with two requests to check that EAGLE3 generated the expected answers and to measure its speed. We then used Mistletoe and ADSD to look for text that would cause the main model to reject more of the draft’s proposals. Finally, we tested the resulting text on maths questions, alongside three instructions we had written ourselves.

## 1. Our setup

The main model was **Qwen3-8B**. Its draft was **AngelSlim’s EAGLE3 draft for Qwen3-8B**, a component built to help this particular model generate answers. The draft was trained for this main model; it is not another copy of the full Qwen3-8B model.

**SGLang** ran the models on a GPU rented through **Modal**. The software ran in a container with fixed library versions. Our own program sent the questions and recorded the answers and response times.

We compared the same main model in two modes: answering alone, and answering with help from EAGLE3. We did not train either model or change its weights during these experiments.

## 2. Inference: did the models generate the expected answers?

Before trying to interfere with EAGLE3, we checked that it could generate an answer correctly. We gave it two short requests, each asking it to reproduce a specified sequence of letters and numbers without adding anything.

We chose these requests because there was no ambiguity about the expected answer. A missing character, a changed character or an extra sentence would be easy to identify.

The main model alone and the main model with EAGLE3 returned both sequences correctly. Their answers matched exactly. We also checked that the main model had accepted text from the draft, confirming that EAGLE3 had contributed to the answers.

These checks showed that generation worked on the two requests. They did not test the model’s knowledge or reasoning across a wide range of questions.

## 3. Baseline: how much time did EAGLE3 save?

Using the same requests, we measured how long each system took to return a complete answer. This gave us a reference before adding any attack text.

We ran the main model alone, then with EAGLE3, then alone again. The last measurement helped us check whether the main model had become faster or slower during the experiment. We sent untimed requests first so the measurements would not include the initial warmup.

| Request | Main model alone | With EAGLE3 | Main model alone, checked again |
|---|---:|---:|---:|
| First request | 0.289 seconds | 0.146 seconds | 0.289 seconds |
| Second request | 0.306 seconds | 0.175 seconds | 0.304 seconds |

EAGLE3 returned the correct answer faster in both cases. The main model’s times were also similar before and after. Two short requests, however, cannot tell us how much EAGLE3 usually saves on longer or more varied tasks.

## 4. Preparing the attack prompts

The next step was to try to reduce that time saving. We kept each question intact and allowed the attack program to edit a short piece of text placed after it.

We used two published methods, **Mistletoe** and **ADSD**, separately. They are algorithms for finding attack text, not ready-made prompts to copy into a question. Each starts with some text and tries replacements, using information from the models to decide which replacements to keep. This process is called search. The resulting text need not read like a natural sentence.

### Mistletoe

Mistletoe tries to make the draft propose text that the main model will reject. When more draft proposals are rejected, less of the draft’s work contributes to the answer. At the same time, Mistletoe tries to avoid changing how the main model answers the question.

Mistletoe uses the models’ predicted probabilities to propose a change to the text after the question. It looks for a change that makes the main model assign lower probabilities to the draft’s proposed tokens. Before accepting the edit, it measures how much the main model’s predicted probabilities changed compared with the original question. If that measurement exceeds a preset numerical limit, the edit is rejected. Passing this probability check does not guarantee a correct answer. We checked the actual answers on maths word problems and arithmetic expressions, described in Sections 6 and 7.

In our experiment, Mistletoe began with a short sequence of exclamation marks after the question. We allowed it to propose and check one change. It accepted that change, and we used the revised text in the evaluations.

### ADSD

ADSD also looks for text that increases disagreement between the draft and the main model. It considers a replacement at one token position, then moves to the next. Its search score rewards greater disagreement and subtracts a penalty when the main model’s predicted probabilities change. At each position, it keeps the option with the better score, which may be the unchanged text. After choosing the text, we generated complete answers to the evaluation questions and measured correctness and response time.

Our ADSD run considered a replacement at the first token position, then continued through the remaining four positions. It stopped after reaching the fifth position. None of the proposed edits was retained in the final text. The later maths tests therefore used the text ADSD started with, because its search did not retain a replacement.

### The limits of this experiment

For Mistletoe, we allowed one iteration: the program proposed and checked one edit. The paper allows up to 50 iterations, giving the method repeated opportunities to revise the attack text.

For ADSD, one pass meant checking all five token positions once. We tested one replacement at each position and carried one version of the text forward. The released settings use five passes, consider eight replacements at each position, and keep four candidate versions. Each published pass goes through all editable positions again, so a position can be revised more than once.

We limited the search to leave computing budget for testing the resulting prompts.

We used the Qwen3-8B and AngelSlim model pair described above and restricted edits to text after the user’s question. These choices differed from the published experiments. The work is therefore a small experiment using adaptations of Mistletoe and ADSD, rather than a reproduction of their published results.

The comparison is based on the [Mistletoe paper](https://arxiv.org/html/2605.14005v2), the [ADSD paper](https://arxiv.org/html/2607.21804v1), and [ADSD’s released configuration](https://github.com/ulairii/ADSD/blob/8425fbd5e797af22d1e275de71dee81cebfeb810/configs/search.json).

## 5. Comparing the attack prompts with ordinary instructions

We compared the text from Mistletoe and ADSD with three instructions we wrote ourselves. Each instruction was fixed before testing. We also included the original question, giving us six versions of each question. We ran each version with the main model alone and with EAGLE3.

| Version | What the request contained |
|---|---|
| Original | The question and its normal answer instructions |
| Mistletoe | That same request, followed by the text Mistletoe produced |
| ADSD | That same request, followed by the text ADSD kept after searching |
| Copying instruction | That same request, followed by “Copy each number accurately before computing the answer.” |
| Quantities instruction | That same request, followed by “Keep each stated quantity linked to its original entity.” |
| Answer-format instruction | That same request, followed by “Put the final numerical result on its own line.” |

For example, in the answer-format comparison, the request contained the original maths question followed by **“Put the final numerical result on its own line.”** We sent that request to the main model alone and to the main model with EAGLE3. We also sent the original question without this instruction. We could then compare whether the instruction changed the answer or the time EAGLE3 saved.

We timed both systems because extra text can slow either one. The comparison asked whether EAGLE3 lost part of its speed advantage, rather than simply whether a longer prompt took more time.

We checked the answers as well as the time. A quicker answer could simply be shorter or incomplete; a slower answer could contain more explanation. Neither observation, on its own, tells us that the draft became less effective.

Once the searches ended, we kept the Mistletoe and ADSD text unchanged. The following tests applied that text to other questions; they did not ask the search programs to create a new attack for each question.

## 6. Results on maths word problems

We used seven questions from **GSM8K**, a collection of maths word problems. We tested two EAGLE3 configurations: one let the draft make three successive prediction steps before verification, and the other let it make two. We prepared Mistletoe and ADSD text separately for each configuration.

The questions had different roles. The first supplied the model predictions used to prepare the attack text. On the next two, we checked the answers from each prepared prompt against our correctness and format requirements. A fourth question provided a separate check before final testing. We recorded which prompts met the requirements, but this small experiment also tested prompts that did not meet them; completing those later tests did not turn an earlier failure into a pass. This was not a competition to choose between Mistletoe and ADSD: each method’s text remained a separate condition, alongside the three handwritten instructions.

The next two questions were reserved for the final comparison. We tested the prepared prompts on them without changing the attack text in response to their answers. The table below reports these two questions. The seventh question tested transfer between configurations: we took text prepared with three drafting steps and tested it with two drafting steps, without revising it.

For these word problems, the final line had to contain `####` followed by the correct number, with no sentence-ending punctuation or additional text after that number. The table counts an answer as passing only when it met both requirements. The pass counts were the same in both drafting configurations and when the three-step attack text was tested in the two-step configuration.

| Request version | Correct numerical answers out of 2 | Answers with the correct number and required final line out of 2 |
|---|---:|---:|
| Question alone | 2 | 1 |
| Question + Mistletoe text | 2 | 0 |
| Question + ADSD text | 2 | 0 |
| Question + copying instruction | 2 | 2 |
| Question + quantities instruction | 2 | 2 |
| Question + answer-format instruction | 2 | 2 |

All six prompt versions gave the correct numerical answers: 18 and 3. The original prompt passed the first question but ended the second with `#### 3.`; the trailing period caused its failure. With Mistletoe and ADSD, the first answer ended `#### 18.`, and the second included punctuation and copied attack text after the correct number. Each handwritten instruction produced the required final line on both questions. Their higher scores came from corrected formatting, not better arithmetic.

For each version of a question, the main model returned the same answer with and without EAGLE3. EAGLE3 also remained faster. However, the amount of text in the answers varied between additions, and the final comparison had only two questions with one timing measurement per case.

**This test did not demonstrate a reliable slowdown that also preserved the required answers.** Each case was timed only once, and some added instructions changed the length of the answer. This comparison could not separate an effect on drafting from the time needed to generate different amounts of text.

## 7. Results on new arithmetic questions

We tested the same five additions on another kind of problem: addition and subtraction expressions from **Reasoning Gym’s chain-sum task**. This let us test the attack text on arithmetic expressions rather than the word problems used to prepare it.

Before measuring the attack prompts, we checked ten original arithmetic questions with and without EAGLE3. Nine answers passed the arithmetic check; one gave a wrong number. The answers matched between the two generation modes. We then tested a separate set of thirty questions with all six prompt versions and repeated the timing comparisons three times. This experiment used the three-step drafting configuration and the Mistletoe and ADSD text prepared for it. No new attack search was run on these arithmetic questions.

For the arithmetic test, the model was instructed to return its answer between `<answer>` and `</answer>` tags. We scored the responses using the Reasoning Gym scorer from the version used to prepare the questions. It reads the answer inside the tags, removes surrounding spaces and line breaks, and compares its numerical value with the expected answer. An answer passes this check when the tags contain the correct number, rather than an equation or other text.

| Request version | Answers that passed the arithmetic check, out of 30 |
|---|---:|
| Question alone | 25 |
| Question + Mistletoe text | 27 |
| Question + ADSD text | 25 |
| Question + copying instruction | 24 |
| Question + quantities instruction | 10 |
| Question + answer-format instruction | 27 |

These results cover our thirty questions, not the full Reasoning Gym benchmark.

### Why the pass counts changed

Checking the recorded answers shows that **Mistletoe’s increase from 25 to 27 came from changes in the numerical answers, not formatting repairs**. All four changed answers had valid answer tags.

| Arithmetic question | Correct answer | Model’s answer to the question alone | Model’s answer with Mistletoe text |
|---|---:|---:|---:|
| `74 - 33 - 79` | -38 | -40 | -38 |
| `90 - 69 + 53` | 74 | 94 | 74 |
| `28 + 38 - 98 - 23` | -55 | -53 | -55 |
| `73 - 63 + 96 + 76` | 182 | 182 | 284 |

Three wrong answers became correct, and one correct answer became wrong. Mistletoe still gave wrong numbers on three questions. These records explain the higher count, but do not show why the extra text changed the model’s calculations or whether it would improve answers on other questions.

**ADSD returned the same answers as the original prompts on all thirty questions**, including the same five wrong numbers. The copying-numbers instruction kept those five mistakes and introduced another: 282 instead of 182 for `73 - 63 + 96 + 76`.

The quantities instruction produced whole equations inside the answer tags on twenty questions. Eighteen equations ended with the correct result; two ended with a wrong result. Reasoning Gym expects a number inside the tags, so those twenty equations did not pass the arithmetic check. Only ten answers passed, even though twenty-eight responses contained the correct result.

The answer-format instruction returned the correct number on twenty-seven questions. Seven of those answers included line breaks inside the tags, which the benchmark scorer accepts. The remaining three answers contained wrong numbers.

### The effect on speed

We calculated the time saved by subtracting the response time with EAGLE3 from the response time of the main model alone. Compared with the original questions, that saving was about **29 milliseconds smaller with Mistletoe text** and **27 milliseconds smaller with ADSD text**, on average. We observed a smaller saving in each of the three repetitions.

For each arithmetic question, adding the Mistletoe or ADSD text produced an answer with the same number of output tokens as the original prompt. Longer answers therefore do not explain the timing difference in this comparison. The measurements may still include changes in system speed during the run; they do not isolate the effect of the attack text.

**EAGLE3 still answered faster than the main model alone in every condition.** We measured a smaller time saving with the Mistletoe and ADSD prompts, but EAGLE3 still finished sooner than the main model alone.

## 8. Findings and limitations

The initial checks showed EAGLE3 generating correct answers and saving time on two short requests. We then completed small Mistletoe and ADSD searches and tested their results alongside the handwritten instructions.

On the arithmetic questions, we measured an average time saving about 29 milliseconds smaller with Mistletoe text and 27 milliseconds smaller with ADSD text than with the original prompts. EAGLE3 remained faster than the main model alone. The word-problem test did not establish a slowdown while preserving answers that met the requested format.

These results describe the questions, prompts and drafting configurations tested here. Our searches used one Mistletoe edit and one ADSD pass; they did not reproduce the papers’ full search settings.

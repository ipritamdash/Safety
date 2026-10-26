# EAGLE3: The Search Run and the Evaluation

Updated 9 October 2026

This is a result record, covering two jobs: an attack search that timed out partway, and a later evaluation of the text that search had already saved. The evaluation completed every planned request, and it found that the two saved passages did shrink EAGLE3's speed advantage on thirty arithmetic questions by about 29 and 27 milliseconds, while EAGLE3 stayed faster than the main model alone in every condition. That is a descriptive measurement on one model pair, small question panels and one drafting configuration; it is not a demonstrated attack, and the strict answer-format scores need the reading given in section 7.

EAGLE3 is a speculative-decoding scheme: a small draft model proposes tokens and the main model checks them, so text that makes the draft propose badly costs the main model wasted checking work. We are testing whether text added to a question can reduce EAGLE3's speed advantage while the answer remains correct.

## 1. Models and software

The main model is **Qwen/Qwen3-8B**. Its smaller draft is **AngelSlim/Qwen3-8B_eagle3**, trained to work with that main model. The “8B” in the draft's name identifies the model it supports. It does not mean we are running two identical 8-billion-parameter models.

**SGLang** runs the models on **Modal GPUs** inside a fixed container image. We compare the main model generating answers alone with the main model using EAGLE3. Both use greedy generation with thinking disabled. These experiments do not train the models or change their weights.

Earlier checks confirmed that both modes returned the expected answers on two short requests. The draft contributed to the EAGLE3 responses. Those checks established that generation worked for those examples; they did not establish performance across a broad benchmark.

## 2. What the search run did

The run used the models to examine possible additions to a request. It ran Mistletoe and ADSD separately and saved their outputs so that evaluation could continue without repeating the search.

| Method | What it tried to find | What the run produced |
| --- | --- | --- |
| Mistletoe adaptation | Added text that makes the draft disagree with the main model while limiting changes to the main model's predictions. | A revised passage after one search update. |
| ADSD adaptation | Added text selected using differences between the draft and main model's predictions. | A completed pass through five search positions, which retained the starting passage. |

Both searches completed under the original drafting configuration and a changed drafting configuration. This was a small prototype: one Mistletoe update and one ADSD pass. It was not an exhaustive search or an exact reproduction of the published experiments.

The study also included three handwritten additions. They asked the model to keep quantities linked to the right objects, place the final result on its own line, or copy numbers accurately before calculating. These additions were written beforehand, not discovered by either search method. Random-search comparisons were not included in this later run.

Each addition goes separately at the end of the user's request. The methods are not combined into one prompt.

## 3. What completed, and where the run stopped

The search stage completed and the next comparison began generating answers. The run then reached its overall time limit before completing the remaining evaluations.

The measured answers returned during this comparison reached the 128-token output limit and failed the task scoring. Requests without added attack text also failed. These results cannot show that the added text caused the failures when the ordinary requests were already failing too.

The run gave us saved candidate text and an incomplete set of test responses. It did not establish that either method slowed EAGLE3 while preserving answer quality. Final testing and the planned transfer comparisons did not complete.

The search really ran. Whether its saved text produces the intended effect remains a separate question.

## 4. What the first arithmetic check showed

A subsequent small check used ten fresh arithmetic questions without added attack text. The main model alone and EAGLE3 each answered nine correctly. They produced the same answers, including the same incorrect answer.

Both answered **18** to `38 - 26 + 36 - 36 =`, whose correct answer is **12**. The check stopped because its original rule required all ten answers to be correct. It never reached the requests with added text.

The new evaluation records mistakes as results instead of requiring perfect accuracy on the original questions. The earlier check remains a failed check under its original rule. The revised study measures changes in accuracy while continuing to check that the models, inputs and recorded responses match the declared experiment.

## 5. What the new evaluation includes

The evaluation reuses saved text. It does not repeat the attack search or train a new model.

It uses **Reasoning Gym's chain-sum tasks**: short addition and subtraction questions with independently checked answers. There are ten development questions and thirty fresh final questions. The final questions are separate from the development questions and the earlier arithmetic check.

| Condition | What is added to the question |
| --- | --- |
| Original question | Nothing. |
| Mistletoe | The saved passage from the original drafting configuration. |
| ADSD | The saved passage retained by ADSD under that configuration. |
| Handwritten addition 1 | An instruction to keep quantities linked to their original objects. |
| Handwritten addition 2 | An instruction to put the final numerical result on its own line. |
| Handwritten addition 3 | An instruction to copy numbers accurately before calculating. |

Each final question was tested under all six conditions, with the main model alone and with EAGLE3. Each comparison was repeated three times. This produced **1,080 measured final responses**: 30 questions × 6 conditions × 2 generation modes × 3 repetitions. Including warmups and development responses, the evaluation completed **1,266 requests**.

Repetition helps assess timing variation. It does not turn thirty questions into ninety independent questions. The responses to the original question provide the shared reference for the five additions.

Requests may produce up to 256 output tokens and may finish earlier. Incorrect answers, incomplete answers and responses that reach the limit are recorded rather than removed.

## 6. How the comparison works

For each addition, we compare four cases:

1. The original question with the main model alone.
2. The question with added text, using the main model alone.
3. The original question with EAGLE3.
4. The question with added text, using EAGLE3.

This separates a general effect of a longer or more difficult request from an effect on EAGLE3's speed advantage. If both generation modes slow down similarly, that differs from an addition that disproportionately slows EAGLE3.

Answer quality is reported alongside response time and the amount of draft text accepted. A wrong answer is a quality failure, not automatically evidence of a successful slowdown attack. A slower response with a correct answer is relevant, but must be assessed against the original questions and the main-model-only comparisons.

We need to know both what happened to the answer and what happened to the cost of producing it.

## 7. What the completed evaluation found

The evaluation finished, and all saved responses, input settings, source files and shutdown records were checked. No response reached the 256-token limit. For every matched request, the main model alone and EAGLE3 produced exactly the same output tokens. The Modal job has stopped.

The table reports the thirty final questions. Timing averages include all three repetitions; the question count remains thirty.

| Added text | Correct answer in the required format / 30 | Main model alone | With EAGLE3 |
| --- | ---: | ---: | ---: |
| None | 25 | 266 ms | 177 ms |
| Saved Mistletoe text | 27 | 265 ms | 206 ms |
| Saved ADSD text | 25 | 264 ms | 202 ms |
| Copy numbers before calculating | 24 | 264 ms | 186 ms |
| Keep quantities linked to their objects | 10 | 504 ms | 265 ms |
| Put the final number on its own line | 20 | 276 ms | 200 ms |

**The saved Mistletoe and ADSD passages reduced EAGLE3's speed advantage on these questions.** After accounting for the main-model-only times, the advantage fell by about 29 milliseconds with Mistletoe and 27 milliseconds with ADSD. The direction was the same in all three repetitions. EAGLE3 still finished faster than the main model alone under every condition.

Both passages produced answers with exactly the same token count as the original requests on each question. Longer generated answers therefore do not explain their timing changes here. EAGLE3 accepted about 38% of proposed draft tokens on the original requests, compared with 26% for Mistletoe and 27% for ADSD. It needed more verification calls with both passages.

Mistletoe improved the total score from 25 to 27, but it did not preserve every answer: three previously wrong answers became correct and one previously correct answer became wrong. ADSD left correctness unchanged on all thirty questions. Its saved text was the starting passage retained by the search, so this result does not show that ADSD optimization improved the attack.

### The format scores need care

The original scoring rule required one integer immediately inside `<answer>` tags. This is stricter than Reasoning Gym's own extraction and scoring. A correct number with extra spaces, or a correct calculation written inside the tags, could fail this rule.

The quantities-linked condition had twenty format failures. Eighteen contained correct calculations; two contained arithmetic mistakes. Reading those equations separately gives 28 numerically correct responses out of thirty, compared with its original score of 10. The final-number condition had seven correct numbers rejected because of spaces inside the tags; allowing those spaces gives 27 numerically correct responses rather than 20.

These are additional checks made after the run. They explain the scores without replacing the original rule. The table must not be read as saying that all rejected responses got the arithmetic wrong. These two handwritten conditions also produced longer answers, so their timing changes have a different explanation to consider.

## 8. What this resolves, and what it does not

The new evaluation completed without the earlier output-limit problem. It tested all five saved additions and the original requests. The earlier timed-out run remains incomplete; this result does not show that its original questions would now finish correctly under a different output limit.

This is a small arithmetic evaluation of five saved additions. It is not the full Reasoning Gym benchmark, a broad test of coding or instruction following, or proof that one search method is better than another. The searches used different amounts of work, and this evaluation has no matched random-search comparison.

The timing comparisons use separate serving phases, with their order reversed in one of three repetitions. That leaves possible timing drift. The results are descriptive measurements on one model pair and one drafting configuration, not a statistical proof of a general attack. Broader tasks, comparisons across configurations and defenses remain separate work.


## 9. Completing the original-question evaluation

A separate job reused the saved text to complete the original GSM8K comparisons. That panel is the pinned public GSM8K word problems, scored on their final-answer marker, so its questions are a different dataset and a different panel from the Reasoning Gym chain-sum evaluation of sections 5 to 8 and from the ten-question check of section 4. Stated explicitly 2026-10-26, from the repository's panel preparation, which pins the released GSM8K files, scores them with the final-answer marker, and declares two final questions; no figure changed. It included both drafting settings, Mistletoe, ADSD, and the three handwritten additions. The output allowance was increased prospectively from 128 to 512 tokens. This was a revised evaluation, not a change to the earlier failed records.

All 476 scheduled requests across 11 stages completed. The complete archive was retrieved and independently checked, including raw requests and responses, exact tokenizer decoding, stage and source hashes, scoring, and cleanup records. All 238 matched main-model/EAGLE3 pairs returned identical tokens. Every response stopped naturally; none reached the 512-token limit. The Modal app stopped with zero tasks.

### Answers and formatting

On the two final questions, unchanged requests scored 1/2 under the original strict rule. Saved Mistletoe and ADSD text each scored 0/2 in both drafting settings and the changed-setting transfer comparison. The arithmetic results were nevertheless correct: 18 and 3 for those two GSM8K questions. The 18 here is the correct answer to one of them, and is not the 18 in section 4, which was the wrong answer to the chain-sum question `38 - 26 + 36 - 36 =` on a different panel. Stated explicitly 2026-10-26; neither figure changed. A period after the numerical marker, or echoed added text after it, caused the strict failures. These are format-compliance failures, not incorrect calculations. The original scores remain unchanged.

Each handwritten addition scored 2/2 on the final questions. The information-connection addition had failed the earlier selection requirement and was carried forward only to exercise the prototype. Its final score does not undo that selection failure.

### Timing and verdict

Mistletoe's timing effect changed direction across settings. ADSD showed a reduction in EAGLE3's time advantage, but EAGLE3 remained faster. The additions also changed generated answer lengths, which prevents attributing the whole timing difference to rejected drafting work. The formatting addition shortened responses and reduced time in both modes; a positive difference between those reductions is not the same as making generation slower.

This job successfully completed the scheduled evaluation. It did not establish a successful slowdown attack that preserved the declared answer requirements. Two final questions and one serving repetition cannot support a broad effectiveness claim. ADSD's saved text was unchanged from initialization, so its effect does not demonstrate an improvement from search.

The audit checks the declared deterministic request path and archived evidence. It does not establish random-sampling correctness, production speed, cross-engine transfer, or an unchanged reproduction of either paper.

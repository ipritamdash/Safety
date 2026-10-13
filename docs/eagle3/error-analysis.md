# Error analysis of the EAGLE3 report tables

Checked 10 October 2026 against recorded responses. The arithmetic comparison covers thirty distinct questions. Both generation modes and all three repetitions returned the same answer for each prompt version. Repetitions are not additional independent questions.

## Baseline timings

Both requests returned the exact requested string in all three measured phases. There were no answer errors to explain. EAGLE3 saved approximately 143 milliseconds on the first request and 131 milliseconds on the second, relative to the first main-model-only measurement. The second main-model-only measurements were within about two milliseconds of the first. These are two instrumented requests, not a broad performance estimate.

## Prompt comparison table

This table lists experimental conditions, not scores. The three handwritten instructions match the recorded protocol. Mistletoe retained one proposed change; ADSD retained its starting text. Each addition was tested separately. There is no combined Mistletoe/ADSD/handwritten prompt.

## Maths word problems

All six prompt versions produced the correct numerical answers, 18 and 3. The differences in passing scores came entirely from final-line formatting.

| Prompt version | Correct numbers | Passing answers | What failed |
|---|---:|---:|---|
| Original question | 2/2 | 1/2 | The second answer ended `#### 3.`; the period violated the final-line rule. |
| Mistletoe | 2/2 | 0/2 | The first ended `#### 18.`; the second put punctuation and copied attack text after the correct number. |
| ADSD | 2/2 | 0/2 | The first ended `#### 18.`; the second included exclamation marks after `#### 3.`. |
| Copying-numbers instruction | 2/2 | 2/2 | Neither answer failed. |
| Quantities instruction | 2/2 | 2/2 | Neither answer failed. |
| Answer-format instruction | 2/2 | 2/2 | Neither answer failed. |

The same scores occurred in both drafting configurations and the final comparison using three-step attack text with two-step drafting. The handwritten prompts corrected the final-line formatting on the second question; they did not repair an arithmetic mistake. The main model returned identical answers with and without EAGLE3.

## Arithmetic expressions

The original scoring rule required a single integer immediately between the answer tags. Whole equations and spaces or line breaks inside the tags failed that rule. Reading a number from an equation below is a separate explanation of the failure, not a replacement score.

| Prompt version | Passing answers | Wrong number | Correct number, invalid format |
|---|---:|---:|---:|
| Original question | 25 | 5 | 0 |
| Mistletoe | 27 | 3 | 0 |
| ADSD | 25 | 5 | 0 |
| Copying-numbers instruction | 24 | 6 | 0 |
| Quantities instruction | 10 | 2 | 18 |
| Answer-format instruction | 20 | 3 | 7 |

The two quantities answers with wrong numbers also had invalid format. The columns assign those answers to “Wrong number” once, so each row sums to thirty.

### What changed with Mistletoe?

| Arithmetic question | Correct answer | Original response number | Mistletoe response number | Change |
|---|---:|---:|---:|---|
| `74 - 33 - 79` | -38 | -40 | -38 | Wrong became correct |
| `90 - 69 + 53` | 74 | 94 | 74 | Wrong became correct |
| `28 + 38 - 98 - 23` | -55 | -53 | -55 | Wrong became correct |
| `73 - 63 + 96 + 76` | 182 | 182 | 284 | Correct became wrong |

All four responses used valid answer tags. The increase from 25 to 27 therefore came from numerical changes, not formatting repairs. Two arithmetic errors remained: 241 instead of 251, and 5 instead of -5. The records establish which answers changed. They do not establish the internal reason the additional text changed those calculations, or a general benefit from Mistletoe.

### Other prompt versions

ADSD returned the same answers as the original prompts on every question, including the same five wrong numbers.

The copying instruction retained those five errors and introduced one more: it answered 282 instead of 182 for `73 - 63 + 96 + 76`.

The quantities instruction put full equations inside the answer tags on twenty questions. Eighteen equations ended with the correct number; two did not. For example, `<answer>49 + 44 + 79 + 79 = 251</answer>` contained a correct calculation but failed because the tags were supposed to contain only an integer. The two wrong equations gave -7 instead of -5 and 140 instead of 139. This explains the difference between 28 numerically correct answers and 10 passes.

The answer-format instruction inserted line breaks inside the tags on seven questions, each with the correct number. For example, the recorded answer placed `-81` on its own line between `<answer>` and `</answer>`. The strict rule rejected that spacing. Three other responses gave wrong numbers. This explains its 27 numerically correct answers and 20 passes.

## Preliminary arithmetic checks

The ten original-prompt checks did not all pass: eight passed, one gave the correct -64 with spaces inside the tags, and one gave -9 instead of -7, also with spaces. The report must not describe these ten checks as ten successful answers.

## What this explains

Mistletoe's higher arithmetic pass count came from three corrected calculations and one newly incorrect calculation. The lower handwritten scores often came from equations or spacing, rather than wrong calculations. The word-problem scores differed only in formatting. None of these answer-count tables, by itself, establishes a successful slowdown attack or explains the model's internal reasoning.

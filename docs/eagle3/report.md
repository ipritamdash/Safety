# EAGLE3: Work Completed So Far

Updated 8 October 2026

This is a record of results, in the order they were obtained, for one question: can text added to a request make EAGLE3 lose its speed advantage while the answer stays correct? As of this date the question is unanswered. Inference works, the speed baseline was measured, and a comparison of eight prepared text additions completed; the attack search itself ran only partway, and the final comparison on separate questions has not been made. EAGLE3 is a speculative-decoding scheme in which a small draft model proposes tokens and the main model checks them, so an attack that makes the draft propose badly would cost the main model wasted checking work.

## 1. Models, software and where they ran

We used **Qwen/Qwen3-8B** as the main model and **AngelSlim/Qwen3-8B_eagle3** as its smaller draft. **EAGLE3** lets the main model check and accept text proposed by the draft.

**SGLang** served the models on **Modal GPUs**. Python scripts sent requests and recorded answers and timings. We used a fixed **SGLang container image** through Modal; local Docker execution was not verified.

We kept the model weights unchanged and compared the main model alone, EAGLE3 enabled, then the main model alone again. Both baseline requests passed. This verifies those cases, not the entire implementation.

## 2. Ran inference and checked the answers

We started with requests whose answers could be checked exactly. The first was:

```text
Copy the text between <copy> and </copy> exactly. Return no other characters.
<copy>3HWEVFS93WU2RSHKKW</copy>
```


The second used the same instruction with `JGSTVQ574QZJ5H2GN8` between the tags.

Both Qwen3-8B alone and Qwen3-8B with EAGLE3 returned the requested text without additions. Their generated token sequences and stopping points matched. The generation records also show that Qwen3-8B accepted text proposed by the draft in both measured EAGLE3 responses. EAGLE3 was therefore used to generate the answers, rather than merely being loaded or enabled in a configuration.

These were initial correctness checks. They did not test reasoning, coding or performance across a range of subjects.

## 3. Measured response times without attack text

Before testing attacks, we measured how long the unmodified requests took. We sent both requests to Qwen3-8B alone, then with EAGLE3, then to Qwen3-8B alone again. The final repetition checked whether the ordinary model's response time had changed during the experiment.

Each of these three stages began with two unmeasured warmup requests, followed by the two measured requests. There were six measured answers and six scheduled warmup answers. All were correct.

Time to return each complete answer. Each cell is a single measured request, after the warmups described above:

| Requested answer | Qwen3-8B alone, before | With EAGLE3 | Qwen3-8B alone, after |
|---|---:|---:|---:|
| `3HWEVFS93WU2RSHKKW` | 0.289 s | 0.146 s | 0.289 s |
| `JGSTVQ574QZJ5H2GN8` | 0.306 s | 0.175 s | 0.304 s |

EAGLE3 was faster on both requests in this sequence. The ordinary model's timings were similar before and after. This gives us an initial reference for the attack experiments. It does not establish a typical speedup: only two short requests were measured, once in each setting.

## 4. Compared responses with eight different prompt additions

We tested whether adding extra text to a request changed the answer or affected EAGLE3’s generation speed.

We prepared eight pieces of text: four variations of a starting passage and four randomly generated passages. Each was appended to two test requests whose correct answers were known.

We ran each version with the main model alone and with EAGLE3 enabled. We also ran the original requests without any added text for comparison.

The experiment collected **96 measured responses**, plus **six warmup responses** excluded from the measurements. All eight additions were selected beforehand; this experiment did not improve or replace them based on the results.

Correct answers, pooling the main model alone with EAGLE3 enabled. Each count covers the four texts in that row:

| Added text | Original requests | Requests with added text |
|---|---:|---:|
| Four variations of the starting passage | 24 of 24 | 24 of 24 |
| Four random passages | 24 of 24 | 0 of 24 |

The four variations preserved the requested answers. The random passages did not. Their response times could therefore not support the intended comparison of attacks that preserve correctness: they had changed what the system returned.

No random passage qualified for the next stage. Testing on separate questions did not proceed. This experiment did not establish a successful slowdown attack.

## 5. Started searching for attack text

The later experiment was designed to search for attack text, rather than only test passages selected beforehand. It included four separate conditions:

- **Mistletoe:** choose added text that makes the draft disagree with the main model, while limiting changes to the main model's predictions.
- **ADSD:** choose added text by scoring differences between what the draft and main model predict.
- **Random replacements:** choose replacements at random to check whether the search methods offer an advantage over random choices.
- **Handwritten prompts:** test unusual formatting, exact reproduction of text and information spread across a request, without searching for an attack.

These are separate comparisons, not four methods combined into one prompt. The added attack text goes at the end of the user's request. The main model and the procedure it uses to check the draft remain unchanged.

The intended sequence is to develop attack text on one set of questions, choose between alternatives on another set, and measure the chosen attack on questions not used in either step. A further comparison changes the drafting setting to see whether the same attack still works. The attempted prototype allowed one Mistletoe search step and one pass through the ADSD search positions.

### What happened

Mistletoe completed one search step and produced a revised passage. The random-replacement comparison retained its starting passage after rejecting a proposed change.

Execution then stopped on the first ADSD scoring request. Two parts of the program disagreed about how many generation steps had occurred. The experiment stopped before the proposed attack text reached the final tests. We do not yet know whether it preserves answer quality or slows EAGLE3 on those tests.

## 6. Tried the next run

The latest attempt loaded the models but stopped before searching for attack text. A check incorrectly compared the permitted work for one search with the permitted work for the entire experiment. Those quantities were different, so the program stopped.

That attempt produced no final attack measurements. It tells us about a software failure, not whether the attacks are effective.

## 7. Where the work stands

- **Inference ran:** Qwen3-8B generated answers both alone and with EAGLE3. The draft contributed to the EAGLE3 answers.
- **The initial baseline completed:** both requests returned the exact expected text, and EAGLE3 was faster in those measurements. Two short examples do not establish a general speedup.
- **The eight-passage comparison completed:** four additions preserved the answers; four random additions did not. It did not establish a successful attack.
- **The attack search only partly ran:** Mistletoe produced proposed attack text. ADSD stopped before completing its evaluation.
- **The final comparison has not completed:** we have not measured whether the chosen attack works on separate questions while preserving correct answers. Defense evaluation has not completed either.

### What this does not show

The search calculations have not yet been shown to match normal generation exactly. The initial passage comparison also used different amounts of time for the two groups, despite equal request allowances. These gaps prevent a claim that the search beats random choices at equal computing cost or exactly reproduces the published methods.

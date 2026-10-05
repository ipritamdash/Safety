# Can faster AI systems be manipulated?

Research progress · 5 October 2026

## How the system works

Some AI systems use two models to answer a question. A smaller model quickly suggests the next few words. A larger model checks those suggestions, keeps the ones it accepts and replaces the others. This can produce an answer faster than asking the larger model to write every word itself.

Our research asks whether prompts, training data or changes to the checking rule can manipulate this process. The studies below address different questions. Each has its own experiments and results.

## DFlash: can a prompt make it slower?

### The question

DFlash is one way to build a two-model system. We are testing whether a carefully chosen prompt can make it spend more time checking and replacing suggestions while still answering correctly.

### What happened

We ran an initial prompt search and a follow-up on fresh tasks. In the follow-up, copying worked, but arithmetic answers were wrong even without the added prompt. This prevented the experiment from establishing a slowdown that preserves useful answers.

The search used visible answers and response times. It did not run the methods from the Mistletoe and ADSD papers, which use information from inside the models to build attack prompts.

### Next step

Finish and run those published-method adaptations, then evaluate the selected prompts on fresh tasks. Measure both response time and answer quality.

## EAGLE3: can a prompt make it slower?

### The question

EAGLE3 uses a different drafting method. Its prompt experiments are a separate study: a finding about DFlash does not establish the same finding here.

### What happened

EAGLE3 answered the initial test questions correctly. During the later prompt experiment, a randomly generated comparison prompt caused wrong answers. That comparison could not support a useful slowdown result, so it did not proceed to the next stage.

This experiment also used visible answers and timing. The Mistletoe and ADSD adaptations for EAGLE3 still need to be completed and run.

### Next step

Run the complete attack methods with their planned comparisons, then test selected prompts on fresh tasks. Keep EAGLE3 results separate from DFlash results.

## Training data: can a hidden preference pass to another model?

### The question

Can one model's preference pass to another through training text that does not explicitly mention the preference? We compare students trained on text from a teacher with a preference against students trained on text from a neutral teacher.

### What happened

We instructed a teacher model to prefer otters. The original instruction worked in five of eight initial checks. A revised instruction worked in all eight. This establishes the teacher's preference on those questions.

Student training is not complete, so we do not yet know whether the preference carries over.

### Next step

Train the planned student groups from the same starting model, then compare their answers to new questions.

## Checking rules: does accepting more suggestions change the answers?

### The question

A less strict checker may accept suggestions it would otherwise reject. We are testing whether that creates an opening for an attacker to cause wrong answers.

### What happened

Small CPU experiments examined the checking rule. The experiment using the intended models on a GPU is still unfinished, so its effect on their answers remains unknown.

### Next step

Run strict and less strict checking on the same tasks. Compare the suggestions each accepts and the errors in the final answers.

## Later studies

For any effect that survives these experiments, test whether it carries over to another system and whether defenses reduce it. Effects on privacy and answer safety remain later studies.

## Further reading

The [study guide](progress-report-appendix.md) explains the comparisons used in each study. The [roadmap](../speculative-decoding-roadmap.md) describes the full research plan.

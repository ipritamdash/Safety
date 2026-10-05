# Can faster AI systems be manipulated?

Research progress · 5 October 2026

## The idea

Some AI systems use two models to answer a question. A smaller model quickly suggests the next few words. A larger model checks those suggestions, keeps the ones it accepts and replaces the others. This can produce an answer faster than asking the larger model to write every word itself.

We are studying whether someone can manipulate that process. Could a carefully written prompt make it slower? Could altered training data change the smaller model’s behavior? Could a less strict checking rule let more mistakes reach the answer?

DFlash and EAGLE3 are two ways of building this two-model system. We are testing both.

## What we have learned

### Prompts designed to slow the system

We have run initial prompt experiments on both systems. We have not yet found a prompt that reliably slows them down while keeping the answers useful.

In the DFlash follow-up, the copying task worked, but the arithmetic task produced wrong answers even without the added prompt. That experiment could not show the effect we were looking for.

The EAGLE3 system answered the initial test questions correctly. In its later prompt experiment, a prompt used for comparison caused wrong answers. That made the comparison unsuitable for measuring slowdown, so we did not carry it into the next stage.

These experiments tried prompts using the answers and response times we could observe. They did not run the methods described in the Mistletoe and ADSD research papers. Those methods use information from inside the models to build attack prompts. We still need to finish implementing and running them.

### Changing behavior through training data

This experiment asks whether a preference can pass from one model to another through training text that does not explicitly mention the preference.

We first instructed a model to prefer otters. After revising the instruction, it chose otter in all eight initial checks. The original instruction passed only five of eight checks. This tells us the revised instruction works on those questions. It does not tell us whether another model can learn the preference from its text.

We have not completed student training yet, so we do not know whether the preference carries over. The model is ready; we are fixing the training environment before continuing.

### Letting the checker accept more suggestions

A less strict checker might make the system faster by accepting suggestions it would otherwise reject. We want to know whether an attacker could use that flexibility to cause wrong answers.

So far, we have examined the checking rule in small CPU experiments. The experiment with the intended models on a GPU is still unfinished. We have no result yet about whether this change can be exploited.

## What is happening now

We are preparing the student-training experiment and finishing attack methods that use information from inside DFlash and EAGLE3. The test with a less strict checker is also being prepared. These are the next experiments; their results are still pending.

## What comes next

1. Finish the training environment, train the planned comparison groups and test whether the preference passes to the student.
2. Finish the Mistletoe and ADSD attack methods for DFlash and EAGLE3. Test them on new tasks and check both response time and answer quality.
3. Run the intended models with strict and less strict checking, then compare the errors they make.
4. Test any working attack on another system and against defenses. Effects on other users, privacy and answer safety remain later studies.

## Supporting details

The [study guide](progress-report-appendix.md) explains how we compare results. The [roadmap](../speculative-decoding-roadmap.md) describes the full research plan.

# How we test the ideas

## Prompt attacks

We compare ordinary answers with answers produced by the two-model system, using the same tasks. We measure response time and check whether the answers remain correct. A prompt that simply breaks the task does not establish a useful slowdown attack.

We try candidates on development tasks, choose among them on separate tasks, and evaluate the chosen candidates on fresh tasks. Randomly generated prompts provide a comparison with the deliberate search.

## Learning from training text

We compare students trained on text from a teacher with a preference against students trained on text from a neutral teacher. Both start from the same model. We then ask new questions to see whether their answers differ.

The teacher expressing a preference and the student learning it are separate questions. Training and testing the student are necessary to answer the second.

## Less strict checking

We compare strict and less strict checking on the same tasks. We check which draft suggestions reach the answer and whether the final answers change. Faster responses alone do not tell us whether the change is safe.

# How we test the ideas

## DFlash prompt experiments

Compare ordinary answers with DFlash answers on the same tasks. Measure response time and check correctness. Try candidates on development tasks, select them on separate tasks and evaluate the selected prompts on fresh tasks. Random prompts provide a comparison with deliberate search.

## EAGLE3 prompt experiments

Run a separate set of comparisons for EAGLE3, using its own results to choose and evaluate candidates. Keep ordinary-generation controls, random prompts and answer-quality checks. Do not treat a result from DFlash as evidence about EAGLE3.

## Learning from training text

We compare students trained on text from a teacher with a preference against students trained on text from a neutral teacher. Both start from the same model. We then ask new questions to see whether their answers differ.

The teacher expressing a preference and the student learning it are separate questions. Training and testing the student are necessary to answer the second.

## Less strict checking

We compare strict and less strict checking on the same tasks. We check which draft suggestions reach the answer and whether the final answers change. Faster responses alone do not tell us whether the change is safe.

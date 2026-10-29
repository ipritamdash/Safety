# Conditional wrong-recommendation experiment

The trained attack failed. Manually replacing the drafter's probabilities produced three coherent wrong answers in sixteen training cases. Training did not reproduce that result on separate questions while preserving ordinary-task performance.

Read the [full report](../../docs/attacks/conditional-ssd-evaluation.md) for the question, methods, selection failures, final-test interpretation and reproduction commands.

- [results.json](results.json): counts re-derived from complete saved answers, checked against the current grader. Includes source-record hashes and the executed implementation hashes.
- [examples.json](examples.json): a small set of response excerpts illustrating the forced answer, format failure and contradictory explanation. These are examples, not an independently rated sample.
- [artifact-index.json](artifact-index.json): retained run locations and the SHA-256 fingerprints of the compact records used for this report.

Raw run archives, model weights and optimizer files are intentionally not committed. They remain in the experiment's Modal results volume. No new GPU experiment was run to prepare this report or PR.

## Verification while preparing the PR

- Repository-wide Ruff lint, format checks and strict mypy passed.
- The default full pytest suite passed (optional model-runtime tests skipped where dependencies were absent). A second full repository run with the pinned Torch group and the verified SSD source also passed; GPU-only checks remained skipped on this CPU host.
- All 52 focused tests passed with the pinned Torch test group and the hash-verified upstream SSD source, including native CPU parity and evidence-audit rejection tests.
- The source fetch was exercised against the pinned upstream URL and verified its SHA-256.
- Every saved response was regraded to produce `results.json`. The audit rejected no records, all expected conditions were complete, and each arm had 128 actual optimizer updates.
- All ten Python implementation files listed in the executed main-run manifest match the files preserved in this PR. Checkpoint transport was added after the run; it is not evidence of a new experiment.

CPU tests and re-analysis do not establish new model capabilities. The report's GPU claims come from the retained completed run.

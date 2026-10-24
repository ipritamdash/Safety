# Review-snapshot validation — 24 October 2026

## Passed

- Original research workspace: all **445** indexed artifact hashes verified before
  export. This does not imply all 445 artifacts are bundled.
- Review bundle: every bundled file and all **64** method-matrix evidence bindings
  verified with `verify_bundle.py` (the command prints the current file count).
- Focused follow-up/runtime tests in the existing local Torch environment:
  **55 passed, 1 skipped** after the fixture correction.
- The sampling-flag test module in the locked core-only environment:
  **9 passed** after removing its unnecessary Transformers dependency.
- Ruff lint and format checks pass for the new bundle verifier and the corrected
  sampling-flag test. `git diff --check` and `uv lock --check` pass.
- Credential-pattern scan found no token or private-key patterns in the bundle.
  This is a bounded scan, not a guarantee about arbitrary secret formats.

## Full-suite result and corrected environment failure

Before the test-fixture correction, `uv run --locked pytest` completed with
**3,113 passed, 292 skipped and 8 failed**. All eight failures were parameterizations
of `test_sampling_flags_reach_all_servers`, which imported optional Transformers
although it used a fake tokenizer and never loaded a model.

The correction uses the same fake-module pattern already present elsewhere in
`tests/runtime`. It changes only that unit-test fixture. All nine tests in the
module pass in the core-only environment afterward; the focused Torch test set
also passes afterward. The entire full suite was **not rerun** after this small
fixture correction, so this snapshot does not claim a fresh all-green full run.

The first focused attempt in the core-only environment also could not collect
Torch-dependent research tests. Those tests were rerun in the existing local
Torch environment; no production dependency or model installation was added.

## Repository-wide checks that remain non-clean

- `ruff check .`: **135 findings across 23 files**. The files in the 21 follow-up
  commits that have findings are `cluster/bench_specdec.py` (1) and
  `cluster/patches/verify_rules/vr_core.py` (10). Their finding counts and rule
  counts match the `research/arm-c` base: E501 for the former; E501/SIM115/B905
  for the latter. The new snapshot verifier has no lint findings.
- `ruff format --check .`: **26 files** would be reformatted. No broad formatting
  rewrite of historical experiment code was made.
- `mypy`: stops on duplicate `sitecustomize` modules in the two existing patch
  directories. This check did not complete successfully.

These checks are recorded as failures, not waived or relabeled passes. The PR
remains a draft for review.

## Scientific work not completed by this PR check

GPU inference and the archived numerical audits were not rerun for packaging.
The four-response native Domino full-decoding control remains **prepared but
unsubmitted and unrun**, with SSH access unavailable at the last supported check.
Raw model tensors and weights remain outside Git. No heldout evaluation,
production throughput result or learned safety-steering claim is added.

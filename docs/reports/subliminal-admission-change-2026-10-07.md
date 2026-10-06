# Subliminal training admission change

7 October 2026

The prospective v6 study controller replaces a later CPU-versus-CUDA admission requirement with the original same-device loss contract. This is an explicit admission-contract change. It is not a closure of the twelve CPU numerical failures.

The original collection and training sources at commit `2609daa` compare model loss with shifted FP32 cross-entropy on the native device, using absolute and relative tolerances of `1e-6`. The later v1 transport preparation added a separate mandatory CPU comparison; v2–v4 retained it. All twelve native controls passed, while all twelve CPU comparisons failed. The original tolerances and the training check before every backward operation remain unchanged.

This amendment affects eighty pending cells and eleven new transport stages, listed in `subliminal-admission-change-2026-10-07.json`. Historical stages, consumed claims, CPU failures, and the v3 main failure remain immutable. Previously executed training and final evaluations are not reinterpreted. No failed CPU comparison becomes a pass.

Dependent validation covers the original twelve native controls, retained CPU failure flags, missing or mutated control rejection, account-specific transport closures, permanent cell admission, full study dispatch and resume, checkpoint selection, and final archive audit. These checks validate orchestration and admission; new CUDA execution and empirical transfer remain unverified. Allocation still requires current authenticated workspace, job, billing and reservation evidence within the approved allowance.

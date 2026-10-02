"""Explicit proposal/output metrics and local correctness diagnostics.

Toy cost models are separate from measured speed. Finite local comparisons do not prove
universal output-distribution equivalence or semantic safety.
"""

from __future__ import annotations

from specdec_robustness.metrics import acceptance, losslessness

__all__ = ["acceptance", "losslessness"]

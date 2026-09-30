"""Speculative-decoding metrics, with definitions traced to primary sources.

Two modules:

* :mod:`specdec_robustness.metrics.acceptance` -- acceptance rate, mean accepted tokens per
  step (block efficiency), and theoretical speedup, following Leviathan et al.
  (arXiv:2211.17192).
* :mod:`specdec_robustness.metrics.losslessness` -- greedy exact-match and distributional
  (total-variation) checks of the output-distribution-preservation guarantee.
"""

from __future__ import annotations

from specdec_robustness.metrics import acceptance, losslessness

__all__ = ["acceptance", "losslessness"]

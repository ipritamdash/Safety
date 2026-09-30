"""Measurement and evaluation harness for speculative-decoding robustness research.

This package implements the *measurement spine* of the research program described in
``roadmap.md``: acceptance and losslessness metrics, an evaluation runner over standard
workloads, defensive framework instrumentation, and provenance logging.

Scope note. The attack modules under :mod:`specdec_robustness.attacks` are interface
definitions only. Per ``roadmap.md`` (§13), attack implementations are gated behind a
feasibility probe and are deliberately not shipped here. What *is* shipped is the neutral,
fully testable machinery every phase depends on.

The metric definitions come from Leviathan, Kalman & Matias, "Fast Inference from Transformers
via Speculative Decoding," arXiv:2211.17192 (ICML 2023). See :mod:`specdec_robustness.metrics`.
"""

from __future__ import annotations

__version__ = "0.1.0"

from specdec_robustness.metrics import acceptance, losslessness

__all__ = ["acceptance", "losslessness", "__version__"]

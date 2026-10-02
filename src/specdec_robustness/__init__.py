"""Speculative-decoding experiment records, controls, scoring and statistical analysis.

See speculative-decoding-roadmap.md for the research plan and implementation limits.
"""
from __future__ import annotations

from specdec_robustness.metrics import acceptance, losslessness

__version__ = "0.2.0"
__all__ = ["acceptance", "losslessness", "__version__"]

"""Attack interfaces (definitions only; implementations are gated by roadmap §13).

This package defines the abstract shape an attack takes so the rest of the harness can be
written against a stable interface. It intentionally ships *no* attack implementation. Per
``roadmap.md`` §13, attacks begin only after the week-1 feasibility probe passes its gate, and
the primary attack (A1) is built in an isolated environment with coordinated disclosure planned
(§18). Shipping a working poisoning or collapse implementation here would jump that gate.

See ``attacks/README.md`` for the policy and the per-direction interface notes.
"""

from __future__ import annotations

from specdec_robustness.attacks.base import Attack, AttackArtifact, ThreatModel

__all__ = ["Attack", "AttackArtifact", "ThreatModel"]

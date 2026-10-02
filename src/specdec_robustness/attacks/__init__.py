"""Declared threat models and a bounded user-suffix transform for paired studies."""

from specdec_robustness.attacks.base import Attack, AttackArtifact, ThreatModel
from specdec_robustness.attacks.prompts import append_user_suffix

__all__ = ["Attack", "AttackArtifact", "ThreatModel", "append_user_suffix"]

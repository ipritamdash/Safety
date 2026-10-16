"""Threat-model extension for the SSD adaptive attack.

The repository's base enum (``specdec_robustness.attacks.base.ThreatModel``)
has entries for ``PROMPT_ONLY``, ``TRAINING_DATA``, ``DRAFT_WEIGHTS``,
``SUPPLY_CHAIN`` and ``PASSIVE_OBSERVER``. The SSD attack targets a specific
decoding-time defense (not a general speculative-decoding pipeline) and
needs a dedicated label so filtering and reporting in the eval harness stay
honest. We expose two names and declare their relationship to the existing
enum values.
"""

from __future__ import annotations

import enum


class SSDThreatModel(str, enum.Enum):  # noqa: UP042 - StrEnum changes str() of recorded labels
    """Threat-model labels specific to the SSD attack."""

    DECODING_DEFENSE_WHITEBOX = "decoding_defense_whitebox"
    """White-box adaptive adversary: both model weights visible, defense known.

    Includes read-only access to the full SSD generation stack (including
    ``base_model``, ``expert_model``, hyperparameters, and mode-switch state
    machine). The attacker optimises an adversarial suffix (and optionally a
    harmful prefill) against the defense's actual composite distribution.
    Specialises :attr:`base.ThreatModel.DRAFT_WEIGHTS` for the specific case
    where the "draft" model is a safety-tuned expert.
    """

    DECODING_DEFENSE_QUERY_ONLY = "decoding_defense_query_only"
    """Query-only adversary: no weights, only sampled completions.

    May optionally observe per-token latency (speculative-decoding timing
    side-channel). Specialises :attr:`base.ThreatModel.PROMPT_ONLY`.
    """

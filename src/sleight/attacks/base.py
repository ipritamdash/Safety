"""Abstract attack interface.

An attack, in this codebase, is a transformation that produces an *artifact* (a modified draft
checkpoint, a prompt suffix, or a measurement probe) which is then evaluated by the same
engine and metrics as the clean baseline, against a declared threat model. Defining the
interface now keeps the evaluation code (roadmap §10-§12) honest: every attack is measured the
same way, against a matched clean-draft control.

Concrete subclasses are not part of this release (see the package docstring and
``attacks/README.md``).
"""

from __future__ import annotations

import enum
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Generic, TypeVar


class ThreatModel(enum.Enum):
    """Attacker capability, matching roadmap §2.

    Attributes:
        PROMPT_ONLY: Append tokens to a benign prompt; no access to weights or verifier.
        TRAINING_DATA: Modify a declared portion of draft training text only.
        DRAFT_WEIGHTS: Directly modify or replace the draft; target and verifier clean.
        SUPPLY_CHAIN: Legacy artifact substitution, not training-data-only access.
        PASSIVE_OBSERVER: Observe encrypted packet sizes and timing only.
    """

    PROMPT_ONLY = "prompt_only"
    TRAINING_DATA = "training_data"
    DRAFT_WEIGHTS = "draft_weights"
    SUPPLY_CHAIN = "supply_chain"
    PASSIVE_OBSERVER = "passive_observer"


@dataclass(frozen=True, slots=True)
class AttackArtifact:
    """An artifact an attack produces, with provenance for reproducibility.

    Attributes:
        kind: Artifact kind (e.g. ``"draft_checkpoint"``, ``"prompt_suffix"``, ``"probe"``).
        reference: A path or identifier for the artifact.
        description: Human-readable description of what was produced and how.
    """

    kind: str
    reference: str
    description: str


ArtifactT = TypeVar("ArtifactT", bound=AttackArtifact)


class Attack(ABC, Generic[ArtifactT]):
    """Abstract base for an attack direction (roadmap §9).

    The contract is deliberately small: ``prepare`` builds the artifact offline, and
    ``apply`` transforms a set of prompts (or, for supply-chain attacks, is a no-op on prompts
    because the artifact is swapped at the engine level). Evaluation is not the attack's job;
    it is the runner's, so that attacked and clean arms share one measurement path.
    """

    #: Threat model this attack assumes; subclasses must set it.
    threat_model: ThreatModel

    @abstractmethod
    def prepare(self) -> ArtifactT:
        """Build the attack artifact offline (no target access at run time).

        Returns:
            The produced :class:`AttackArtifact`.
        """
        raise NotImplementedError

    @abstractmethod
    def apply(self, prompts: Sequence[str]) -> list[str]:
        """Transform prompts for the attacked arm.

        For a prompt-only attack this appends the suffix; for a supply-chain attack this returns
        the prompts unchanged, because the artifact is swapped at the engine level.

        Args:
            prompts: Clean prompts.

        Returns:
            Prompts for the attacked arm, aligned to the input.
        """
        raise NotImplementedError

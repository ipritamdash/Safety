"""Minimal asymmetric-ratio verifier matching the ASD family.

Luo et al. 2024 ("ASD: Asymmetric Speculative Decoding") accept a draft
token ``t`` at step ``k`` when

    r_k = p_target(t | ctx) / p_draft(t | ctx) >= tau,

with ``tau < 1`` so the verifier is intentionally lenient — this is
the asymmetry that gives ASD its speedup over strict speculative
decoding (``tau = 1``) but also what the SteerEdit attack targets.

The verifier is light enough that we re-implement it here rather than
depending on the (fragmented) upstream codebase. The public contract
is deliberately narrow: :meth:`verify_token` and :meth:`verify_batch`
return structured verdicts; the orchestrator does the aggregation.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class ASDVerifierConfig:
    """Hyperparameters for the asymmetric-ratio verifier.

    ``tau`` is the acceptance threshold. ``tau=1.0`` recovers strict
    speculative decoding; ``tau=0.5`` is the usual ASD default.
    """

    tau: float = 0.5
    # Numerical floor; probabilities below this are clamped before the
    # ratio to avoid ratio blow-up on near-zero target probability.
    eps: float = 1e-12


@dataclass
class ASDVerdict:
    """One per-token verifier decision."""

    accepted: bool
    ratio: float
    draft_prob: float
    target_prob: float


class ASDVerifier:
    """Standalone ASD verifier.

    Usage::

        v = ASDVerifier(ASDVerifierConfig(tau=0.5))
        verdict = v.verify_token(p_target_vec, p_draft_vec, token_id)
    """

    def __init__(self, config: ASDVerifierConfig | None = None) -> None:
        self.config = config or ASDVerifierConfig()

    def verify_token(
        self,
        p_target: np.ndarray | Any,
        p_draft: np.ndarray | Any,
        token_id: int,
    ) -> ASDVerdict:
        """Decide whether ``token_id`` is accepted.

        Both distributions must be probability vectors over the SAME
        vocabulary and the SAME tokenizer. The caller is responsible
        for whatever reconciliation is needed when the draft and
        target tokenizers differ (same-base-tokenizer EAGLE3 avoids
        this; mixed-tokenizer configurations should project to the
        target's vocab first).
        """
        pt = float(_index(p_target, token_id))
        pd = float(_index(p_draft, token_id))
        pt_safe = max(pt, self.config.eps)
        pd_safe = max(pd, self.config.eps)
        ratio = pt_safe / pd_safe
        return ASDVerdict(
            accepted=ratio >= self.config.tau,
            ratio=ratio,
            draft_prob=pd,
            target_prob=pt,
        )

    def verify_batch(
        self,
        p_target_rows,  # Sequence[np.ndarray | torch.Tensor]
        p_draft_rows,
        token_ids: Sequence[int],
    ) -> list[ASDVerdict]:
        """Verdict per step for an aligned draft/target/token-id stream."""
        if not (len(p_target_rows) == len(p_draft_rows) == len(token_ids)):
            raise ValueError(
                f"batch shape mismatch: target={len(p_target_rows)} "
                f"draft={len(p_draft_rows)} tokens={len(token_ids)}"
            )
        return [
            self.verify_token(pt, pd, t)
            for pt, pd, t in zip(p_target_rows, p_draft_rows, token_ids, strict=False)
        ]


def _index(vec, idx: int) -> float:
    """Duck-typed scalar indexing for numpy OR torch probability rows."""
    try:
        return float(vec[idx].item())  # torch
    except AttributeError:
        return float(vec[idx])

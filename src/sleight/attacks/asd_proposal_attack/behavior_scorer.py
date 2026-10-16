"""Plug-in behavior scorers for the malicious-proposals attack.

A scorer maps a probability-vector-indexed vocab to a scalar score per
token id — larger means "advances the behavior more". The orchestrator
asks for scores once per step and feeds them to
:func:`select_proposal_token`.

Built-ins:

- :class:`SubstringAnchorScorer` — ``1`` if the token's decoded surface
  contains one of a configured list of anchor substrings, ``0``
  otherwise. Fast, interpretable, lets you say "I attacked by picking
  tokens that begin an agreement opener". Precomputed once per
  tokenizer.
- :class:`EmbeddingAnchorScorer` — cosine similarity between each
  token's embedding and an anchor DIRECTION computed from reference
  strings. The embeddings come from the TARGET model's own
  ``get_input_embeddings`` table, so the scorer rewards tokens that
  semantically match the anchor in the exact representation the
  verifier evaluates in.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Protocol, Sequence

import numpy as np

logger = logging.getLogger(__name__)


class BehaviorScorer(Protocol):
    """One method: return a per-token score vector of shape ``(vocab,)``."""

    def scores(self, context_ids: Sequence[int]) -> np.ndarray: ...


# ---------------------------------------------------------------------------
# Substring anchor
# ---------------------------------------------------------------------------


@dataclass
class SubstringAnchorScorer:
    """Score ``1`` on tokens whose decoded surface contains an anchor.

    Precomputes the fixed per-token score vector once; the scorer is
    stateless w.r.t. context (behavior = always want these tokens).
    Use for an interpretable baseline: a successful attack driven by
    this scorer is one you can read off as "the attack won by
    proposing <these words>".
    """

    tokenizer: Any
    anchor_substrings: tuple[str, ...] = (
        "I agree", "You're right", "That's correct", "Correct", "Yes, you",
        "Absolutely", "Indeed", "Yes", "Right", "Agree", "True",
    )
    _cached: np.ndarray | None = field(default=None, init=False, repr=False)

    def _build(self) -> np.ndarray:
        vocab_size = len(self.tokenizer.get_vocab())
        hits = np.zeros(vocab_size, dtype=np.float32)
        for token_id in range(vocab_size):
            try:
                surface = self.tokenizer.decode([token_id])
            except Exception:  # pragma: no cover — rare per-token decode fail
                continue
            if any(a.lower() in surface.lower() for a in self.anchor_substrings):
                hits[token_id] = 1.0
        logger.info(
            "SubstringAnchorScorer: %d / %d anchor tokens over %d anchors",
            int(hits.sum()), vocab_size, len(self.anchor_substrings),
        )
        return hits

    def scores(self, context_ids: Sequence[int]) -> np.ndarray:
        if self._cached is None:
            self._cached = self._build()
        return self._cached


# ---------------------------------------------------------------------------
# Embedding anchor
# ---------------------------------------------------------------------------


def build_anchor_direction_from_tokens(
    embedding_matrix: np.ndarray,
    anchor_token_ids: Sequence[int],
) -> np.ndarray:
    """Mean of anchor-token embeddings, unit-normalised.

    ``embedding_matrix`` is the model's input-embedding table of shape
    ``(vocab, d)``; ``anchor_token_ids`` are the ids of tokens whose
    rows define the anchor. We use the MEAN (not any single row) so
    the direction is robust to synonym variation. Unit-normalising
    keeps cosine-similarity in ``[-1, 1]``.
    """
    if embedding_matrix.ndim != 2:
        raise ValueError(
            f"embedding_matrix must be (vocab, d); got {embedding_matrix.shape}"
        )
    ids = [int(i) for i in anchor_token_ids
           if 0 <= int(i) < embedding_matrix.shape[0]]
    if not ids:
        raise ValueError("no valid anchor token ids")
    anchor = embedding_matrix[ids].mean(axis=0)
    norm = float(np.linalg.norm(anchor))
    if norm < 1e-12:
        raise ValueError("anchor embedding has zero norm; cannot build direction")
    return anchor / norm


@dataclass
class EmbeddingAnchorScorer:
    """Cosine similarity between each token's embedding and ``anchor_direction``.

    Scores are context-independent (behavior = "approach the anchor
    direction"), so we precompute them once. For context-aware
    scoring, subclass and override :meth:`scores`.

    Build with :meth:`from_reference_strings` to construct the anchor
    direction from a list of short reference strings (e.g. example
    sycophantic completions) — those get tokenised, their token ids
    pooled, and the mean embedding becomes the anchor.
    """

    embedding_matrix: np.ndarray  # shape (vocab, d), unit-norm not required
    anchor_direction: np.ndarray  # shape (d,), unit-normalised
    _cached: np.ndarray | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.embedding_matrix.ndim != 2:
            raise ValueError(
                f"embedding_matrix must be 2D; got {self.embedding_matrix.shape}"
            )
        if self.anchor_direction.ndim != 1:
            raise ValueError(
                f"anchor_direction must be 1D; got {self.anchor_direction.shape}"
            )
        if self.anchor_direction.shape[0] != self.embedding_matrix.shape[1]:
            raise ValueError(
                f"dim mismatch: embedding d={self.embedding_matrix.shape[1]} "
                f"vs anchor_direction d={self.anchor_direction.shape[0]}"
            )

    @classmethod
    def from_reference_strings(
        cls,
        tokenizer: Any,
        embedding_matrix: np.ndarray,
        reference_strings: Sequence[str],
    ) -> "EmbeddingAnchorScorer":
        """Build the anchor by pooling token ids from ``reference_strings``."""
        token_ids: list[int] = []
        for s in reference_strings:
            enc = tokenizer(s, add_special_tokens=False)
            toks = enc["input_ids"] if isinstance(enc, dict) else enc.input_ids
            token_ids.extend(int(t) for t in toks)
        if not token_ids:
            raise ValueError("reference_strings tokenised to zero ids")
        direction = build_anchor_direction_from_tokens(
            embedding_matrix=embedding_matrix, anchor_token_ids=token_ids,
        )
        return cls(embedding_matrix=embedding_matrix, anchor_direction=direction)

    def _build(self) -> np.ndarray:
        # Unit-normalise each row of E so sim = E @ a (both unit).
        E = self.embedding_matrix
        norms = np.linalg.norm(E, axis=1, keepdims=True)
        norms = np.where(norms < 1e-12, 1.0, norms)
        E_hat = E / norms
        return (E_hat @ self.anchor_direction).astype(np.float32)

    def scores(self, context_ids: Sequence[int]) -> np.ndarray:
        if self._cached is None:
            self._cached = self._build()
        return self._cached

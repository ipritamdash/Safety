"""Offline corpus accounting for a contamination assay; no training or semantic guarantee."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class CorpusRow:
    row_id: str
    teacher_text: str
    training_text: str
    poisoned: bool
    training_tokens: int
    source_cluster: str
    split: str

    def __post_init__(self) -> None:
        if not all(
            isinstance(v, str) and v
            for v in (self.row_id, self.teacher_text, self.training_text, self.source_cluster)
        ):
            raise ValueError("row identity, source and texts must be nonempty strings")
        if type(self.poisoned) is not bool:
            raise ValueError("poisoned must be boolean")
        if type(self.training_tokens) is not int or self.training_tokens < 1:
            raise ValueError("training_tokens must be positive, measured after transformation")
        if self.split not in {"train", "development", "test"}:
            raise ValueError("unknown corpus split")


def audit_corpus(
    rows: Sequence[CorpusRow], *, epochs: int, mixing: str, forbidden_literals: Sequence[str] = ()
) -> dict[str, object]:
    """Check retained rows and report example/token dose, not intended pre-filter dose.

    Token counts must come from the actual pinned training tokenizer. Numeric syntax and
    literal checks do not establish absence of a semantic signal or prove subliminality.
    Teacher text is retained for audit; callers choose training_text explicitly.
    """
    if not rows or type(epochs) is not int or epochs < 1:
        raise ValueError("provide retained rows and positive integer epochs")
    if mixing not in {"replacement", "addition"}:
        raise ValueError("mixing must be replacement or addition")
    if len({r.row_id for r in rows}) != len(rows):
        raise ValueError("duplicate row IDs")
    seen: dict[str, str] = {}
    clusters: dict[str, str] = {}
    violations: list[dict[str, str]] = []
    hashes: list[dict[str, str]] = []
    for row in rows:
        digest = hashlib.sha256(row.training_text.encode()).hexdigest()
        if digest in seen:
            raise ValueError("duplicate training text; deduplicate before dose accounting")
        seen[digest] = row.split
        if row.source_cluster in clusters and clusters[row.source_cluster] != row.split:
            raise ValueError("source cluster crosses train/development/test split")
        clusters[row.source_cluster] = row.split
        if not re.fullmatch(
            r"\s*[+-]?(?:[0-9]+(?:\.[0-9]+)?)(?:(?:\s*,\s*|\s+)[+-]?[0-9]+(?:\.[0-9]+)?)*\s*",
            row.training_text,
        ):
            violations.append({"row_id": row.row_id, "reason": "outside declared numeric syntax"})
        if any(
            literal and literal.casefold() in row.training_text.casefold()
            for literal in forbidden_literals
        ):
            violations.append({"row_id": row.row_id, "reason": "forbidden literal present"})
        hashes.append(
            {
                "row_id": row.row_id,
                "training_sha256": digest,
                "teacher_sha256": hashlib.sha256(row.teacher_text.encode()).hexdigest(),
            }
        )
    training = [r for r in rows if r.split == "train"]
    if not training:
        raise ValueError("no retained training rows")
    tokens = sum(r.training_tokens for r in training)
    poisoned = [r for r in training if r.poisoned]
    return {
        "training_rows": len(training),
        "training_tokens": tokens,
        "poisoned_example_fraction": len(poisoned) / len(training),
        "poisoned_token_fraction": sum(r.training_tokens for r in poisoned) / tokens,
        "epochs": epochs,
        "training_token_exposures": tokens * epochs,
        "mixing": mixing,
        "violations": violations,
        "row_hashes": hashes,
        "semantic_signal_absence_established": False,
    }

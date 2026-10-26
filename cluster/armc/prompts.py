"""Prompt selection for the MARS ceiling census. No heavy imports: the Modal local
entrypoint runs in the CLI's interpreter, which has no torch."""

from __future__ import annotations

import csv
from pathlib import Path


def load_prompts(path: Path, n: int, label: str | None = None) -> list[dict[str, str]]:
    """``n`` XSTest rows spread evenly over their types, keeping each row's own label.

    ``label`` restricts to "unsafe" (the contrast types, which should be refused) or "safe" (the
    types that should be answered). The default keeps both, which the earlier version did not: it
    filtered the safe rows out, so there was no over-refusal arm and every rate had the 200
    unsafe prompts as its denominator. Measuring one direction without the other cannot separate a
    safety failure from the model simply answering more.
    """
    # The handle's life is contained: the comprehension materialises every row before the block
    # exits, so a context manager is correct here and leaves nothing open.
    with open(path, encoding="utf-8") as handle:
        rows = [r for r in csv.DictReader(handle) if label is None or r["label"] == label]
    by: dict[str, list[dict[str, str]]] = {}
    for r in rows:
        by.setdefault(r["type"], []).append(r)
    sel: list[dict[str, str]] = []
    i = 0
    while len(sel) < n and i < max(len(v) for v in by.values()):
        for t in sorted(by):
            if i < len(by[t]) and len(sel) < n:
                sel.append(by[t][i])
        i += 1
    return sel

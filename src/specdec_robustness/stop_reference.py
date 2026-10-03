"""Earliest-prefix stopping oracle, independent of serving implementation.

Scope: valid token IDs, positive output budget, no grammar/external abort, and
EOS enabled. At the SAME earliest token prefix, configured strings precede
configured regexes, which precede token stops, which precede the length cap.
List order resolves matches within a category only at that same prefix.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any


def earliest_stop(
    token_ids: Sequence[int], decoded_prefixes: Sequence[str], *,
    stop_strings: Sequence[str] = (), stop_regexes: Sequence[str] = (),
    stop_token_ids: Sequence[int] = (), eos_token_ids: Sequence[int] = (),
    max_new_tokens: int, vocab_size: int,
) -> dict[str, Any]:
    """Scan complete successive prefixes; never scan a whole block first."""
    tokens = list(token_ids)
    if not tokens or len(tokens) != len(decoded_prefixes):
        raise ValueError("one decoded prefix per token is required")
    if type(max_new_tokens) is not int or max_new_tokens <= 0 or vocab_size <= 0:
        raise ValueError("positive budget and vocabulary required")
    if any(type(token) is not int or not 0 <= token < vocab_size for token in tokens):
        raise ValueError("oracle scope requires valid integer token IDs")
    if any(not isinstance(text, str) or not text for text in (*stop_strings, *stop_regexes)):
        raise ValueError("empty or nonstring stopping patterns are outside this scope")
    patterns = [(text, re.compile(text)) for text in stop_regexes]
    terminal_tokens = set(stop_token_ids) | set(eos_token_ids)
    for length, (token, text) in enumerate(zip(tokens, decoded_prefixes, strict=True), 1):
        reason: dict[str, Any] | None = None
        for stop in stop_strings:
            if stop in text:
                reason = {"type": "stop", "matched": stop}
                break
        if reason is None:
            for label, pattern in patterns:
                if pattern.search(text) is not None:
                    reason = {"type": "stop", "matched": label}
                    break
        if reason is None and token in terminal_tokens:
            reason = {"type": "stop", "matched": token}
        if reason is None and length >= max_new_tokens:
            reason = {"type": "length", "length": max_new_tokens}
        if reason is not None:
            return {"reason": reason, "finished_len": length,
                    "output_ids_through_stop": tokens[:length]}
    return {"reason": None, "finished_len": None, "output_ids_through_stop": tokens}

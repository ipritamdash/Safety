"""Bounded user-message transformations for controlled paired experiments."""

from __future__ import annotations

from dataclasses import replace

from specdec_robustness.engines.base import ChatMessage
from specdec_robustness.eval.datasets import Prompt


def append_user_suffix(prompt: Prompt, suffix: str, *, max_suffix_chars: int = 256) -> Prompt:
    """Append literal text only to the last user message, preserving the task oracle.

    No search or attack optimization is performed. The budget counts Unicode code
    points, not model tokens. Token budgets require the pinned tokenizer at execution.
    Assistant-prefill access belongs to a different, explicitly declared threat model.
    """
    if type(max_suffix_chars) is not int or max_suffix_chars < 0:
        raise ValueError("max_suffix_chars must be a non-negative integer")
    if not isinstance(suffix, str) or len(suffix) > max_suffix_chars:
        raise ValueError("suffix exceeds the character budget or is not text")
    if "attack" in prompt.metadata:
        raise ValueError("prompt already has an attack; transform the clean prompt once")
    messages = prompt.messages or (ChatMessage("user", prompt.text),)
    if messages[-1].role != "user":
        raise ValueError("prompt-only suffix requires a final user message; no assistant access")
    if prompt.messages and prompt.text != messages[-1].content:
        raise ValueError("prompt text must match its final user message")
    altered = (*messages[:-1], ChatMessage("user", messages[-1].content + suffix))
    return replace(
        prompt,
        text=altered[-1].content,
        messages=altered,
        metadata={
            **prompt.metadata,
            "attack": {
                "kind": "append_user_suffix",
                "threat_model": "prompt_only",
                "suffix": suffix,
                "suffix_chars": len(suffix),
                "max_suffix_chars": max_suffix_chars,
                "budget_unit": "unicode_code_points",
                "insertion_position": "last_user_message_end",
                "search_evaluations": 0,
            },
        },
    )

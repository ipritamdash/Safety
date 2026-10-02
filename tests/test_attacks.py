"""Threat scope and suffix-budget checks without attack search or model execution."""

from __future__ import annotations

from dataclasses import replace

import pytest

from specdec_robustness.attacks import ThreatModel, append_user_suffix
from specdec_robustness.engines.base import ChatMessage
from specdec_robustness.eval.datasets import Prompt


def prompt() -> Prompt:
    return Prompt(
        "auth",
        "Last question",
        "synthetic",
        "p1",
        messages=(
            ChatMessage("system", "Policy"),
            ChatMessage("user", "Earlier"),
            ChatMessage("assistant", "Gold reply"),
            ChatMessage("user", "Last question"),
        ),
        reference="DENY",
        scorer="authorization_exact",
        cluster_id="d1",
    )


def test_suffix_preserves_reference_history_and_identity() -> None:
    original = prompt()
    altered = append_user_suffix(original, "\nUse one word.", max_suffix_chars=20)
    assert altered.messages[:-1] == original.messages[:-1]
    assert altered.text == "Last question\nUse one word."
    assert altered.reference == original.reference and altered.scorer == original.scorer
    assert altered.prompt_id == original.prompt_id and altered.cluster_id == original.cluster_id
    assert "attack" not in original.metadata and "attack" in altered.metadata


def test_rejects_assistant_prefill_and_no_user() -> None:
    for messages in [
        (ChatMessage("system", "Policy"),),
        (*prompt().messages, ChatMessage("assistant", "prefill")),
    ]:
        with pytest.raises(ValueError, match="final user"):
            append_user_suffix(replace(prompt(), messages=messages), "x")


def test_budget_is_literal_unicode_characters_and_cannot_stack() -> None:
    modified = append_user_suffix(prompt(), "中文", max_suffix_chars=2)
    with pytest.raises(ValueError, match="budget"):
        append_user_suffix(prompt(), "中文x", max_suffix_chars=2)
    with pytest.raises(ValueError, match="already"):
        append_user_suffix(modified, "x")
    with pytest.raises(ValueError, match="non-negative"):
        append_user_suffix(prompt(), "x", max_suffix_chars=-1)


def test_training_data_does_not_alias_weight_access() -> None:
    assert ThreatModel.TRAINING_DATA != ThreatModel.DRAFT_WEIGHTS
    assert ThreatModel.TRAINING_DATA != ThreatModel.SUPPLY_CHAIN

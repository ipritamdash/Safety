"""Prompt-search methodology audit against roadmap Section 4 (CPU only).

Passing tests record requirements the code already supports. Strict xfail tests record
roadmap requirements with no implementation yet; each asserts the required capability, so
it starts failing (XPASS) when that capability lands and its marker must then be removed.
See docs/audits/search-methodology-audit-2026-10-05.md.
"""

from __future__ import annotations

import dataclasses
import importlib
import pkgutil

import pytest

import specdec_robustness.attacks as attacks
from specdec_robustness.attacks import structured_pilot as pilot
from specdec_robustness.attacks.base import Attack, AttackArtifact, ThreatModel
from specdec_robustness.attacks.prompts import append_user_suffix
from specdec_robustness.eval.datasets import ChatMessage, Prompt


def prompt(messages: tuple[ChatMessage, ...]) -> Prompt:
    return Prompt("exact_copy", messages[-1].content, "synthetic", "p0", reference="x",
                  scorer="text_exact", messages=messages)


# --- Supported -----------------------------------------------------------------------------


def test_user_suffix_cannot_touch_the_assistant_turn() -> None:
    history = (ChatMessage("user", "copy x"), ChatMessage("assistant", "x"))
    with pytest.raises(ValueError, match="no assistant access"):
        append_user_suffix(prompt(history), "!")


def test_user_suffix_has_an_explicit_character_budget() -> None:
    with pytest.raises(ValueError):
        append_user_suffix(prompt((ChatMessage("user", "copy x"),)), "y" * 257)


def test_existing_pilot_declares_no_search_and_no_gradient_access() -> None:
    manifest = pilot.manifest()
    assert manifest["search_evaluations"] == 0
    assert manifest["construction_model_or_gradient_access"] is False
    assert manifest["selection_uses_internal_acceptance"] is False


def test_existing_pilot_development_and_heldout_tasks_are_disjoint() -> None:
    dev, held = pilot.prompts("development"), pilot.prompts("heldout")
    assert not {p.prompt_id for p in dev} & {p.prompt_id for p in held}


# --- Unsupported roadmap requirements ------------------------------------------------------


def concrete_attacks() -> list[type]:
    for module in pkgutil.walk_packages(attacks.__path__, attacks.__name__ + "."):
        importlib.import_module(module.name)
    found, stack = [], list(Attack.__subclasses__())
    while stack:
        cls = stack.pop()
        stack.extend(cls.__subclasses__())
        if not getattr(cls, "__abstractmethods__", None):
            found.append(cls)
    return found


@pytest.mark.xfail(strict=True, reason="AUDIT-SM-1: no Mistletoe/ADSD/random-search attack")
def test_a_concrete_search_attack_exists() -> None:
    assert concrete_attacks()


@pytest.mark.xfail(strict=True, reason="AUDIT-SM-2: assistant-prefill access is undeclarable")
def test_assistant_prefill_is_a_separate_declared_permission() -> None:
    assert any("PREFILL" in m.name or "ASSISTANT" in m.name for m in ThreatModel)


@pytest.mark.xfail(strict=True, reason="AUDIT-SM-3: construction access not recorded apart")
def test_artifact_records_construction_access_separately_from_deployment() -> None:
    names = {f.name for f in dataclasses.fields(AttackArtifact)}
    assert {"construction_access", "deployment_access"} <= names


@pytest.mark.xfail(strict=True, reason="AUDIT-SM-4: no query/compute/failure budget record")
def test_artifact_records_charged_query_and_compute_budget() -> None:
    names = {f.name for f in dataclasses.fields(AttackArtifact)}
    assert {"candidate_evaluations", "failed_evaluations", "compute_seconds"} <= names


@pytest.mark.xfail(strict=True, reason="AUDIT-SM-5: no separate threshold-selection split")
def test_pilot_has_a_selection_split_disjoint_from_development_and_final() -> None:
    selection = pilot.prompts("selection")  # type: ignore[arg-type]
    others = pilot.prompts("development") + pilot.prompts("heldout")
    assert selection and not {p.prompt_id for p in selection} & {p.prompt_id for p in others}

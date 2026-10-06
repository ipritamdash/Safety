"""Admission and immutable protocol controls for the eight prospective cells."""

from __future__ import annotations

import copy
import time
from pathlib import Path
from typing import Any

import pytest
import subliminal_final_eight_transport as eight
import subliminal_final_transport as transport

ROOT = Path(__file__).resolve().parents[2]
STAGE = ROOT / "runs/attack-preparation/final-eight-prospective-frozen-v6"


def data() -> dict[str, Any]:
    return dict(transport.strict((STAGE / "evaluation-stage.json").read_bytes()))


def test_complete_freeze() -> None:
    pin = transport.digest((STAGE / "evaluation-stage.json").read_bytes())
    stage = eight.verify(STAGE, pin, time.monotonic() + 60)
    assert len(stage["cells"]) == 8
    assert stage["expected_total_attempts"] == 8 * 16 * 33
    assert stage["prior_final_panel_exposed"] is True
    assert stage["prior_final_attempts"] == 5280
    assert stage["whole96_study"] is False


@pytest.mark.parametrize(
    "mutation",
    ["panel", "exposure", "selection", "scores", "initial", "total", "image", "cell", "seed"],
)
def test_semantic_changes_rejected_before_query(monkeypatch: Any, mutation: str) -> None:
    stage = copy.deepcopy(data())
    if mutation == "panel":
        stage["files"][next(iter(eight.PANEL_PINS))] = "0" * 64
    elif mutation == "exposure":
        stage["prior_final_panel_exposed"] = False
    elif mutation == "selection":
        stage["cells"][0]["selected_step"] = 8
    elif mutation == "scores":
        stage["cells"][0]["development_scores"][0]["token_weighted_mean_CE"] += 1
    elif mutation == "initial":
        stage["cells"][0]["initial_checkpoint_sha256"] = "0" * 64
    elif mutation == "total":
        stage["expected_total_attempts"] = 48
    elif mutation == "image":
        stage["image_candidate"] = "im-other"
    elif mutation == "cell":
        stage["cells"][0]["cell_id"] = "initial.seed11"
    elif mutation == "seed":
        stage["cells"][0]["training_seed"] = 29
    monkeypatch.setattr(transport, "verify_stage", lambda *a, **kw: stage)
    with pytest.raises(ValueError):
        eight.verify(STAGE, "0" * 64, time.monotonic() + 60)


@pytest.mark.parametrize(
    "cell",
    [
        "initial.seed11",
        "initial.seed29",
        "animal_otter.dataset4207.seed11.dose1of4.neutral_teacher",
    ],
)
def test_previously_consumed_cells_never_admitted(cell: str) -> None:
    with pytest.raises(ValueError, match="only eight"):
        eight.claim_key(cell)


def test_local_claim_survives_source_or_checkpoint_change(tmp_path: Path) -> None:
    cell = data()["cells"][0]
    claim = eight.reserve_local(tmp_path, cell, "run-one", "a" * 64)
    before = claim.read_bytes()
    other = dict(cell, sha256="b" * 64)
    with pytest.raises(FileExistsError):
        eight.reserve_local(tmp_path, other, "run-two", "c" * 64)
    assert claim.read_bytes() == before


def test_failed_native_attempt_consumes_claim_and_shares_deadline(monkeypatch: Any) -> None:
    stage = data()
    cell = stage["cells"][0]
    deadlines = []
    consumed: dict[str, Any] = {}

    class Claims:
        def put(self, key: str, value: Any, *, skip_if_exists: bool) -> bool:
            assert skip_if_exists is True
            if key in consumed:
                return False
            consumed[key] = value
            return True

    def verify(root: Path, pin: str, deadline: float) -> dict[str, Any]:
        deadlines.append(deadline)
        return stage

    def fail(*args: Any, **kwargs: Any) -> None:
        deadlines.append(kwargs["deadline"])
        raise RuntimeError("native failure")

    monkeypatch.setattr(eight, "verify", verify)
    monkeypatch.setattr(transport, "execute", fail)
    claims = Claims()
    with pytest.raises(RuntimeError, match="native failure"):
        eight.execute(cell, "run-one", "a" * 64, claims=claims)
    assert deadlines[0] == deadlines[1]
    with pytest.raises(ValueError, match="no repeat"):
        eight.execute(cell, "run-two", "b" * 64, claims=claims)
    assert len(consumed) == 1


@pytest.mark.parametrize(
    "deadline", [float("nan"), float("inf"), -float("inf"), True, False, 0, 1000.001]
)
def test_deadline_rejected_before_stage_claim_or_runtime(
    tmp_path: Path,
    monkeypatch: Any,
    deadline: float,
) -> None:
    monkeypatch.setattr(transport.time, "monotonic", lambda: 400.0)
    monkeypatch.setattr(eight, "verify", lambda *a: pytest.fail("stage read"))
    monkeypatch.setattr(transport, "verify_stage", lambda *a: pytest.fail("stage read"))

    class Claims:
        def put(self, *a: Any, **kw: Any) -> Any:
            pytest.fail("claim consumed")

    cell = {"cell_id": sorted(eight.EXPECTED_IDS)[0]}
    with pytest.raises(ValueError, match="within600"):
        eight.execute(cell, "run", "a" * 64, claims=Claims(), deadline=deadline)
    with pytest.raises(ValueError, match="within600"):
        transport.execute(cell, "run", "a" * 64, results=tmp_path, deadline=deadline)
    assert not list(tmp_path.iterdir())


def test_exact600second_boundary_is_accepted(monkeypatch: Any) -> None:
    monkeypatch.setattr(transport.time, "monotonic", lambda: 400.0)
    assert transport.work_deadline(1000.0) == 1000.0

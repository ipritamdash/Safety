"""Secondary-evidence notes and deadline errors behave the same before and after 3.11.

Python 3.10 has neither BaseException.add_note nor a builtin-identical
asyncio.TimeoutError. These tests force the pre-3.11 branch on every interpreter
by giving the primary error no usable add_note, so the fallback is exercised in
every CI lane rather than only on 3.10.
"""

import asyncio
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
LAUNCHERS = (
    "modal_original_verifier_model_probe",
    "modal_original_task_prototype",
    "modal_target_construction_probe",
    "modal_target_graph_probe",
    "modal_original_graph_probe",
    "modal_structured_prompt_measurement",
)


def load(name):
    path = ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"{name}_compat_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class NoteLessError(RuntimeError):
    """Primary error shaped like Python 3.10: getattr(error, "add_note") is None."""

    add_note = None


def fail(message):
    def action():
        raise OSError(message)

    return action


@pytest.mark.parametrize("name", LAUNCHERS)
def test_every_secondary_failure_is_kept_without_add_note(name):
    module = load(name)
    primary = NoteLessError("primary failure")
    module.retain_evidence(primary, fail("first secondary"))
    module.retain_evidence(primary, fail("second secondary"))
    notes = primary.__notes__
    assert len(notes) == 2
    assert "OSError: first secondary" in notes[0] and "OSError: second secondary" in notes[1]
    assert str(primary) == "primary failure"
    assert "secondary_evidence_error" not in primary.__dict__


@pytest.mark.parametrize("name", LAUNCHERS)
def test_add_note_path_and_missing_primary_are_unchanged(name):
    module = load(name)
    primary = RuntimeError("primary failure")
    module.retain_evidence(primary, fail("secondary"))
    if sys.version_info >= (3, 11):
        assert len(primary.__notes__) == 1 and "secondary" in primary.__notes__[0]
    with pytest.raises(OSError, match="secondary without primary"):
        module.retain_evidence(None, fail("secondary without primary"))
    module.retain_evidence(primary, lambda: None)
    assert len(primary.__notes__) == 1


def test_evidence_deadline_is_the_builtin_timeout_error():
    module = load("modal_run_evidence")

    async def never_finishes():
        await asyncio.sleep(10)

    with pytest.raises(TimeoutError) as raised:
        module.run_with_deadline(never_finishes(), 0.01)
    assert type(raised.value) is TimeoutError

    async def done():
        return "complete"

    assert module.run_with_deadline(done(), 1.0) == "complete"

    async def other_error():
        raise ValueError("not a deadline")

    with pytest.raises(ValueError, match="not a deadline"):
        module.run_with_deadline(other_error(), 1.0)

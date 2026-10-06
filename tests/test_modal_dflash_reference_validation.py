"""Full gate invocation and CPU-only registration controls, no remote execution."""

import importlib.util
import time
from types import SimpleNamespace

import pytest


@pytest.fixture
def m():
    spec = importlib.util.spec_from_file_location(
        "reference_validation_cpu", "scripts/modal_dflash_reference_validation.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_explicit_approval_precedes_import_or_resources(m, monkeypatch):
    monkeypatch.setattr(m, "launcher", lambda *_: pytest.fail("source import"))
    with pytest.raises(ValueError, match="approval"):
        m.execute({}, b"inputs", False)


def test_exact_validator_receives_full_source_inputs_and_shared_deadline(m, monkeypatch):
    seen = []
    runtime = SimpleNamespace(
        development=SimpleNamespace(remaining=lambda deadline: seen.append(deadline))
    )
    module = SimpleNamespace(
        runtime_module=lambda root: runtime, validate_submission=lambda *args: seen.append(args)
    )
    monkeypatch.setattr(m, "launcher", lambda root: module)
    source = dict(
        staged_files={"one": "hash"},
        reference=dict(receipt=dict(inventory=[{"path": "a"}])),
        resources=dict(reference_volume_id="approved-volume"),
    )
    before = time.monotonic()
    result = m.execute(source, b"exact input", True)
    assert result["status"] == "full_reference_validation_complete"
    assert seen[0][:3] == (source, b"exact input", runtime)
    assert before < seen[0][3] <= time.monotonic() + 100
    assert seen[1] == seen[0][3]
    assert result["model_loaded"] is False and result["gpu"] is None


def test_validator_failure_retained_and_never_declared_complete(m, monkeypatch):
    def fail(*args):
        raise ValueError("archive hash differs: actual-member")

    module = SimpleNamespace(runtime_module=lambda _: object(), validate_submission=fail)
    monkeypatch.setattr(m, "launcher", lambda _: module)
    result = m.execute({}, b"inputs", True)
    assert result["status"] == "full_reference_validation_failed"
    assert "actual-member" in result["error"] and result["error_type"] == "ValueError"


def test_deadline_failure_after_full_gate_does_not_return_success(m, monkeypatch):
    def exhausted(_):
        raise TimeoutError("deadline")

    runtime = SimpleNamespace(development=SimpleNamespace(remaining=exhausted))
    module = SimpleNamespace(runtime_module=lambda _: runtime, validate_submission=lambda *_: None)
    monkeypatch.setattr(m, "launcher", lambda _: module)
    assert m.execute({}, b"inputs", True)["error_type"] == "TimeoutError"

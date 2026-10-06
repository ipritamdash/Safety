"""Readiness orchestration guards; these do not validate native GPU behavior."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

PATH = Path(__file__).resolve().parents[1] / "scripts/dflash_active_preparation.py"
spec = importlib.util.spec_from_file_location("dflash_preparation_test", PATH)
assert spec is not None and spec.loader is not None
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_cpu_import_does_not_register_modal():
    native = module.launcher()
    assert native.app is None
    assert native.worker is None


def test_reference_failure_retained_without_changing_a(monkeypatch):
    calls = []

    def preflight(inputs, **kwargs):
        calls.append(kwargs)
        if kwargs["stage"] == "B":
            raise ValueError("current source differs")
        return {"panel": ["frozen"], "compute_started": False}

    monkeypatch.setattr(module, "launcher", lambda: SimpleNamespace(preflight=preflight))
    result = module.prepare(Path("inputs"), Path("oldA"))
    assert result["fresh_stage_a"]["panel"] == ["frozen"]
    assert result["stage_b"]["error"] == "current source differs"
    assert not result["compute_started"]
    assert [c["stage"] for c in calls] == ["A", "B"]


def test_a_failure_is_loud(monkeypatch):
    def preflight(*args, **kwargs):
        raise ValueError("frozen input changed")

    monkeypatch.setattr(module, "launcher", lambda: SimpleNamespace(preflight=preflight))
    with pytest.raises(ValueError, match="frozen input changed"):
        module.prepare(Path("inputs"))

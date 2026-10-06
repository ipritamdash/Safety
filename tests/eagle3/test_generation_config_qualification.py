"""Source/configuration CPU transport controls; no model or allocation."""

import importlib.util
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest


def module():
    spec = importlib.util.spec_from_file_location(
        "generation_qualification", "scripts/modal_generation_config_qualification.py"
    )
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


@pytest.mark.parametrize("fault", [None, "source", "version", "commit", "readback", "expired"])
def test_complete_cpu_worker(monkeypatch, tmp_path, fault):
    m = module()
    root = tmp_path / "root"
    root.mkdir()
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    package = tmp_path / "transformers"
    package.mkdir()
    sources = [
        "generation/utils.py",
        "generation/configuration_utils.py",
        "configuration_utils.py",
        "models/qwen3/configuration_qwen3.py",
    ]
    for name in sources:
        path = package / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(name)
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            __file__=str(package / "__init__.py"),
            __version__="wrong" if fault == "version" else "5.5.3",
        ),
    )
    contract = {
        "source_files": {},
        "transformers_files": sources,
        "previously_qualified_sources": {
            "generation/utils.py": "wrong"
            if fault == "source"
            else m.sha(package / "generation/utils.py")
        },
        "kwargs_by_mode": {},
        "image": "qualified-image",
    }
    monkeypatch.setattr(m, "preflight", lambda *args, **kwargs: contract)
    monkeypatch.setattr(m, "resolve_configs", lambda *args: {"model_execution": False})

    def mapped(value):
        return {"/opt/generation-config": root, "/evidence": evidence}.get(str(value), Path(value))

    monkeypatch.setattr(m, "Path", mapped)

    def commit():
        if fault == "commit":
            raise OSError("commit failed")

    def reload():
        if fault == "readback":
            (evidence / m.CLAIM / "receipt.json").write_text("changed")

    volume = SimpleNamespace(commit=commit, reload=reload)
    monkeypatch.setitem(
        sys.modules, "modal", SimpleNamespace(Volume=SimpleNamespace(from_name=lambda _: volume))
    )
    started = time.monotonic() - (31 if fault == "expired" else 0)
    if fault:
        with pytest.raises((ValueError, OSError, TimeoutError)):
            m.execute("contract", m.CLAIM, started)
        if fault != "expired":
            assert (
                json.loads((evidence / m.CLAIM / "failure-override.json").read_bytes())["status"]
                == "failed"
            )
    else:
        receipt = m.execute("contract", m.CLAIM, started)
        assert set(receipt["transformers_sources"]) == set(sources)
        assert receipt["historical_capture_gap_preserved"] is True
        assert receipt["model_execution"] is False
        assert receipt["gpu_allocated"] is False


def test_nonfinite_deadline_refused():
    with pytest.raises(TimeoutError):
        module().check(float("nan"))


def test_default_import_has_no_sdk(monkeypatch):
    monkeypatch.delitem(sys.modules, "modal", raising=False)
    module()
    assert "modal" not in sys.modules

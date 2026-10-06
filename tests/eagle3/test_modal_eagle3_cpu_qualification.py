"""Transport admission/registration controls; no remote calls or allocation."""

import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest


def load():
    spec = importlib.util.spec_from_file_location(
        "cpu_transport_test", "scripts/modal_eagle3_cpu_qualification.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fixture(tmp_path, module):
    stage = tmp_path / "stage"
    stage.mkdir()
    (stage / "source.py").write_text("data")
    contract = {
        "profile": module.PROFILE,
        "image": "pinned",
        "source_files": {"source.py": module.sha(stage / "source.py")},
    }
    (stage / "qualification-contract.json").write_text(json.dumps(contract))
    contract_sha = hashlib.sha256(
        json.dumps(contract, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    evidence = {}
    for kind in ("identity", "jobs", "billing"):
        path = tmp_path / kind
        path.write_text(kind)
        evidence[kind] = {"path": str(path), "sha256": module.sha(path)}
    allocation = tmp_path / "allocation.json"
    source_sha = module.sha(Path(module.__file__))
    allocation.write_text(
        json.dumps(
            {
                "profile": module.PROFILE,
                "contract_sha256": contract_sha,
                "transport_sha256": source_sha,
                "approved": True,
                "checked_at_unix": time.time(),
                "active_tasks": 0,
                "maximum_usd": 1.0,
                "remaining_allowance_usd": 1.0,
                "evidence": evidence,
            }
        )
    )
    return stage, source_sha, contract_sha, allocation


@pytest.mark.parametrize("defect", [None, "consumed", "source", "allocation"])
def test_real_launch_registration(monkeypatch, tmp_path, defect):
    m = load()
    stage, source_sha, contract_sha, allocation = fixture(tmp_path, m)
    recorded = {}

    class Image:
        def entrypoint(self, values):
            recorded["entrypoint"] = values
            return self

        def env(self, values):
            recorded["env"] = values
            return self

        def add_local_dir(self, *args, **kwargs):
            return self

    class App:
        app_id = "app-test"

        def __init__(self, name):
            recorded["app"] = name

        def function(self, **kwargs):
            recorded["resources"] = kwargs
            return lambda fn: SimpleNamespace(
                spawn=lambda *args: SimpleNamespace(object_id="call-test")
            )

        def run(self, **kwargs):
            return self

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    volume = SimpleNamespace(read_only=lambda: "readonly")
    fake = SimpleNamespace(
        App=App,
        Image=SimpleNamespace(from_registry=lambda _: Image()),
        Dict=SimpleNamespace(
            from_name=lambda *a, **k: SimpleNamespace(put=lambda *a, **k: defect != "consumed")
        ),
        Volume=SimpleNamespace(from_name=lambda *a, **k: volume),
    )
    monkeypatch.setitem(sys.modules, "modal", fake)
    monkeypatch.setenv("MODAL_PROFILE", m.PROFILE)
    allocation_sha = m.sha(allocation)
    if defect == "source":
        (stage / "source.py").write_text("drift")
    if defect == "allocation":
        allocation.write_text("changed")
    if defect:
        with pytest.raises(ValueError):
            m.launch(
                stage, source_sha, contract_sha, allocation, allocation_sha, tmp_path / "receipts"
            )
        assert "resources" not in recorded
    else:
        result = m.launch(
            stage, source_sha, contract_sha, allocation, allocation_sha, tmp_path / "receipts"
        )
        assert result["call_id"] == "call-test"
        assert recorded["resources"]["cpu"] == (4, 4)
        assert recorded["resources"]["memory"] == (65536, 65536)
        assert recorded["resources"]["retries"] == 0
        assert "gpu" not in recorded["resources"]
        assert recorded["resources"]["serialized"] is True
        assert recorded["entrypoint"] == []
        assert recorded["resources"]["volumes"]["/models"] == "readonly"
        with pytest.raises(FileExistsError):
            m.launch(
                stage, source_sha, contract_sha, allocation, allocation_sha, tmp_path / "receipts"
            )


def test_default_import_does_not_import_sdk(monkeypatch):
    monkeypatch.delitem(sys.modules, "modal", raising=False)
    load()
    assert "modal" not in sys.modules

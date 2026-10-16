"""Offline safety and SDK checks; none are provider image qualification."""

import hashlib
import socket
import sys
from types import SimpleNamespace

import pytest

from specdec_robustness.attacks.ssd_borderline_tipping.image_cpu_qualification import (
    PILOT_PINS,
    build_cpu_qualification_graph,
    cpu_image_probe,
    qualification_request,
)
from specdec_robustness.attacks.ssd_borderline_tipping.image_recipe import (
    ENTRY_FILES,
    ENTRY_ROOT,
    FileDigest,
    FrozenTree,
)


def test_request_checks_source_and_requires_historical_pins(tmp_path):
    def tree(name, remote, filenames):
        root = tmp_path / name
        root.mkdir()
        files = []
        for filename in filenames:
            raw = filename.encode()
            (root / filename).write_bytes(raw)
            files.append(FileDigest(filename, len(raw), hashlib.sha256(raw).hexdigest()))
        return FrozenTree(root, remote, tuple(files))

    kwargs = dict(
        entry=tree("entry", ENTRY_ROOT, ENTRY_FILES),
        project=tree("project", "/opt/project", ["module.py"]),
        ssd=tree("ssd", "/opt/ssd", ["module.py"]),
        data=tree("data", "/opt/data", ["panel.csv"]),
        distributions=PILOT_PINS,
    )
    request = qualification_request(**kwargs)
    assert len(request["trees"]) == 4
    with pytest.raises(ValueError, match="inventory"):
        qualification_request(**{**kwargs, "distributions": {"torch": "2.4.0"}})
    (kwargs["project"].local_root / "module.py").write_text("drift")
    with pytest.raises(ValueError, match="source bytes"):
        qualification_request(**kwargs)


def test_probe_preserves_missing_provider_failure():
    result = cpu_image_probe({})
    assert result["qualified"] is False
    assert result["error"]["traceback"]
    assert "imports" not in result


def test_real_sdk_graph_is_cpu_only_and_has_no_network_or_source_mounts(monkeypatch):
    modal = pytest.importorskip("modal")
    if modal.__version__ != "1.5.1":
        pytest.skip("requires pinned SDK")

    def forbidden(*args, **kwargs):
        raise AssertionError("unexpected network")

    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket.socket, "connect_ex", forbidden)
    app, worker = build_cpu_qualification_graph(modal, modal.Image.debian_slim())
    assert not worker.is_hydrated
    assert not app.app_id


def test_source_drift_fails_before_dependency_or_project_import(tmp_path, monkeypatch):
    modal = pytest.importorskip("modal")
    from modal._runtime.container_io_manager import _ContainerIOManager
    from modal._runtime.task_lifecycle_manager import _TaskLifecycleManager
    from modal_proto import api_pb2

    task = SimpleNamespace(function_id="fu-test", function_def=api_pb2.Function(image_id="im-test"))
    io = SimpleNamespace(app_id="ap-test", _task_lifecycle_manager=task)
    monkeypatch.setattr(_ContainerIOManager, "_singleton", io)
    monkeypatch.setattr(_TaskLifecycleManager, "_singleton", task)
    monkeypatch.setattr(modal, "current_function_call_id", lambda: "fc-test")
    monkeypatch.setattr(sys, "version_info", (3, 12, 0))
    (tmp_path / "unexpected.py").write_text("raise RuntimeError('must not execute')")
    result = cpu_image_probe(
        {
            "schema_version": 1,
            "trees": [{"root": str(tmp_path), "files": []}] * 4,
            "distributions": {},
        }
    )
    assert result["qualified"] is False
    assert "source inventory mismatch" in result["error"]["message"]
    assert result["runtime"]["call_id"] == "fc-test"
    assert "distributions" not in result
    assert "imports" not in result


def test_denied_admission_never_constructs_provider_graph(monkeypatch):
    import asyncio

    from specdec_robustness.attacks.ssd_borderline_tipping import image_cpu_qualification as subject

    pytest.importorskip("modal")

    async def deny(client, request):
        assert request["gpu"] is None
        return None

    def forbidden(*args, **kwargs):
        raise AssertionError("graph constructed before admission")

    monkeypatch.setattr(subject, "build_cpu_qualification_graph", forbidden)
    with pytest.raises(ValueError, match="admission"):
        asyncio.run(
            subject.run_cpu_qualification(
                client=None,
                image=None,
                request={"mode": "inventory-discovery-only"},
                admit=deny,
                persist=forbidden,
            )
        )


def test_serialized_probe_deserializes_without_importing_project(tmp_path):
    import subprocess

    modal = pytest.importorskip("modal")
    _, worker = build_cpu_qualification_graph(modal, modal.Image.debian_slim())
    payload = tmp_path / "probe.pickle"
    payload.write_bytes(worker.info.serialized_function())
    code = """import pathlib,sys
from modal._serialization import deserialize
probe=deserialize(pathlib.Path(sys.argv[1]).read_bytes(),None)
assert callable(probe)
assert not any(n.startswith("specdec_robustness") for n in sys.modules)
assert probe.__name__ == "cpu_image_probe"
assert "def collect_dependency_sources" in probe.__globals__["DEPENDENCY_SOURCE_CODE"]
"""
    subprocess.run(
        [sys.executable, "-I", "-c", code, str(payload)], check=True, capture_output=True, text=True
    )


def test_qualified_probe_returns_dependency_inventories_without_stdout_duplication(
    tmp_path, monkeypatch,
):
    import json
    import subprocess

    modal = pytest.importorskip("modal")
    from modal._runtime.container_io_manager import _ContainerIOManager
    from modal._runtime.task_lifecycle_manager import _TaskLifecycleManager
    from modal_proto import api_pb2

    task = SimpleNamespace(function_id="fu-test", function_def=api_pb2.Function(image_id="im-test"))
    io = SimpleNamespace(app_id="ap-test", _task_lifecycle_manager=task)
    monkeypatch.setattr(_ContainerIOManager, "_singleton", io)
    monkeypatch.setattr(_TaskLifecycleManager, "_singleton", task)
    monkeypatch.setattr(modal, "current_function_call_id", lambda: "fc-test")
    monkeypatch.setattr(sys, "version_info", (3, 12, 0))
    trees = []
    for role in ("entry", "project", "ssd", "data"):
        root = tmp_path / role
        root.mkdir()
        trees.append({"root": str(root), "files": []})
    sources = {"roots": {}, "inventories": {}, "modules": {}}

    def run(command, **kwargs):
        code = command[command.index("-c") + 1]
        if "collect_dependency_sources" in code:
            assert kwargs["env"]["PYTHONDONTWRITEBYTECODE"] == "1"
            stdout = json.dumps({"imports": {}, "dependency_sources": sources})
        else:
            stdout = json.dumps(PILOT_PINS)
        return SimpleNamespace(returncode=0, stdout=stdout, stderr="")

    monkeypatch.setattr(subprocess, "run", run)
    result = cpu_image_probe({"schema_version": 1, "trees": trees, "distributions": PILOT_PINS})
    assert result["qualified"] is True
    assert result["dependency_sources"] == sources
    assert "stdout" not in result["import_probe"]
    assert result["import_probe"]["stdout_bytes"] > 0

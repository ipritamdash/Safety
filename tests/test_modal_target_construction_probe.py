"""Isolated CPU staging, default no-spend entrypoint and durable protocol guards."""

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


def launcher():
    spec = importlib.util.spec_from_file_location(
        "target_construction_launcher_test", Path("scripts/modal_target_construction_probe.py")
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_default_entrypoint_never_spawns_or_creates_receipts(monkeypatch, tmp_path, capsys):
    module = launcher()
    monkeypatch.setattr(module, "LOCAL_ROOT", tmp_path)
    monkeypatch.setattr(module, "preflight", lambda: {"compute_started": False})
    monkeypatch.setattr(module, "worker", SimpleNamespace(spawn=lambda *_: pytest.fail("spend")))
    module.modal_main()
    assert json.loads(capsys.readouterr().out)["compute_started"] is False
    assert not (tmp_path / "runs").exists()


@pytest.mark.parametrize("failure", [False, True])
def test_receipt_is_unique_durable_and_contains_finite_manifest_before_spawn(
    monkeypatch, tmp_path, failure
):
    module = launcher()
    finite = {"cases": [{"id": "CPU receipt fixture"}]}
    checked = {
        "files": {"cpu": "hash"},
        "plan": module.plan(),
        "case_manifest": finite,
        "case_manifest_sha256": "cpu-manifest-hash",
    }
    monkeypatch.setattr(module, "preflight", lambda: checked)
    monkeypatch.setattr(module, "LOCAL_ROOT", tmp_path)
    monkeypatch.setattr(module, "app", SimpleNamespace(app_id="app-cpu"))
    monkeypatch.setattr(module.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout="commit"))
    monkeypatch.setattr(sys, "argv", ["modal", "run", "--detach", "--approve-spend"])
    seen = []

    def spawn(source, approved):
        path = (
            tmp_path / "runs" / ("modal-target-construction-launch-" + source["run_id"] + ".json")
        )
        receipt = json.loads(path.read_text())
        assert receipt["status"] == "submitting" and approved is True
        assert receipt["source"]["case_manifest"] == finite
        assert receipt["monitoring_required"] is True and source["monitoring_required"] is True
        assert source["run_id"] not in seen
        seen.append(source["run_id"])
        if failure:
            raise RuntimeError("injected SDK submit failure")
        return SimpleNamespace(object_id="call-cpu")

    monkeypatch.setattr(module, "worker", SimpleNamespace(spawn=spawn))
    if failure:
        with pytest.raises(RuntimeError, match="submit failure"):
            module.modal_main(True)
    else:
        module.modal_main(True)
        module.modal_main(True)
    receipts = list((tmp_path / "runs").glob("*.json"))
    assert len(receipts) == len(seen)
    for path in receipts:
        receipt = json.loads(path.read_text())
        assert receipt["volume"] == "sd-target-construction-v1"
        assert receipt["status"] == ("submission_failed" if failure else "submitted")
        assert receipt["monitoring_required"] is True


def test_approved_launcher_requires_detach_before_any_receipt(monkeypatch, tmp_path):
    module = launcher()
    monkeypatch.setattr(module, "preflight", lambda: {})
    monkeypatch.setattr(module, "LOCAL_ROOT", tmp_path)
    monkeypatch.setattr(module, "worker", object())
    monkeypatch.setattr(module, "app", object())
    monkeypatch.setattr(sys, "argv", ["modal", "run", "--approve-spend"])
    with pytest.raises(ValueError, match="--detach"):
        module.modal_main(True)
    assert not (tmp_path / "runs").exists()


@pytest.mark.parametrize("approved", [False, True])
def test_worker_refuses_unapproved_or_unhydrated_execution(approved):
    module = launcher()
    with pytest.raises(ValueError, match="approval"):
        module.execute({"run_id": "20261004-000000-0123456789ab"}, approved)


def test_submission_rejects_source_drift_before_native_probe(monkeypatch):
    module = launcher()
    monkeypatch.setattr(module, "source_manifest", lambda _: {"source": "reviewed"})
    monkeypatch.setattr(
        module, "probe_module", lambda: pytest.fail("must reject source drift first")
    )
    source = {
        "run_id": "20261004-000000-0123456789ab",
        "monitoring_required": True,
        "files": {"source": "changed"},
        "plan": module.plan(),
    }
    with pytest.raises(ValueError, match="staged bytes"):
        module.validate_submission(source)


def test_default_sdk_definition_never_hydrates_paid_resources(monkeypatch):
    module = launcher()
    calls = []

    class App:
        def __init__(self, name):
            calls.append(("app", name))

        def local_entrypoint(self):
            return lambda function: function

    fake = SimpleNamespace(App=App, is_local=lambda: True)
    monkeypatch.setitem(sys.modules, "modal", fake)
    monkeypatch.setattr(sys, "argv", ["modal", "run", "--detach"])
    module.define_modal_app()
    assert calls == [("app", "sd-target-construction")]
    assert module.worker is None and module.output_volume is None


def test_approved_sdk_definition_has_bounded_single_container(monkeypatch):
    module = launcher()
    staged, volumes, registered = [], [], []

    class Volume:
        @classmethod
        def from_name(cls, name, **options):
            volumes.append((name, options))
            return cls()

        def read_only(self):
            volumes.append(("read_only", {}))
            return self

    class Image:
        @classmethod
        def from_registry(cls, name):
            assert name == module.IMAGE
            return cls()

        def entrypoint(self, values):
            assert values == []
            return self

        def env(self, values):
            assert values["MAX_JOBS"] == "1"
            return self

        def add_local_file(self, local, remote):
            assert local.name == Path(remote).name
            staged.append(local.relative_to(module.LOCAL_ROOT).as_posix())
            return self

    class App:
        def __init__(self, name):
            assert name == "sd-target-construction"

        def function(self, **options):
            registered.append(options)
            return lambda function: function

        def local_entrypoint(self):
            return lambda function: function

    fake = SimpleNamespace(App=App, Image=Image, Volume=Volume, is_local=lambda: True)
    monkeypatch.setitem(sys.modules, "modal", fake)
    monkeypatch.setattr(sys, "argv", ["modal", "run", "--detach", "--approve-spend"])
    module.define_modal_app()
    assert volumes == [
        ("sd-target-construction-v1", {"create_if_missing": True}),
        ("sd-prototype-v1", {"create_if_missing": False}),
        ("read_only", {}),
        ("sd-selector-probability-v1", {"create_if_missing": False}),
        ("read_only", {}),
    ]
    assert staged == list(module.FILES)
    assert len(registered) == 1
    job = registered[0]
    assert job["gpu"] == "H100!" and job["timeout"] == 900
    assert job["cpu"] == 4 and job["memory"] == 16384
    assert job["retries"] == 0 and job["max_containers"] == 1
    assert list(job["volumes"]) == ["/data", "/history", "/previous"]
    assert module.plan()["work_deadline_seconds"] == 600


def test_secondary_evidence_failure_preserves_primary_error():
    module = launcher()
    primary = RuntimeError("native failure")

    def failed_write():
        raise OSError("evidence filesystem failure")

    module.retain_evidence(primary, failed_write)
    assert "evidence filesystem failure" in primary.__notes__[0]
    with pytest.raises(OSError, match="filesystem failure"):
        module.retain_evidence(None, failed_write)


@pytest.mark.parametrize("worker_failure", [False, True])
@pytest.mark.parametrize("commit_failure", [False, True])
def test_execute_final_status_io_failure_always_attempts_commit_and_preserves_primary(
    monkeypatch, tmp_path, worker_failure, commit_failure
):
    """CPU worker stub checks finalization, with no native calls or volume hydration."""
    module = launcher()
    monkeypatch.setattr(module, "OUTPUT_ROOT", tmp_path)
    monkeypatch.setattr(module, "FILES", ())
    monkeypatch.setattr(module, "source_manifest", lambda _: {})
    monkeypatch.setattr(module, "validate_submission", lambda _: None)
    source = {
        "run_id": "20261004-000000-0123456789ab",
        "case_manifest": {"cases": [{"id": "CPU finalization fixture"}]},
        "case_manifest_sha256": "cpu-manifest-hash",
    }
    commits = []
    worker_error = RuntimeError("injected CPU worker failure")
    status_error = OSError("injected final status write failure")

    def commit():
        commits.append("attempt")
        if len(commits) == 3 and commit_failure:
            raise OSError("injected final volume commit failure")

    monkeypatch.setattr(module, "output_volume", SimpleNamespace(commit=commit))
    real_write = module.write_json

    def final_status_failure(path, value):
        if path.name == "status.json" and value["status"] in (
            "diagnostic_collection_complete",
            "failed",
        ):
            raise status_error
        real_write(path, value)

    def cpu_worker(command, **options):
        assert 0 < options["timeout"] <= module.WORK_SECONDS
        assert 0 < float(command[command.index("--work-seconds") + 1]) <= module.WORK_SECONDS
        destination = Path(command[command.index("--output") + 1])
        destination.mkdir()
        (destination / "raw-evidence.txt").write_text("CPU fixture: no native calls\n")
        if worker_failure:
            raise worker_error
        real_write(
            destination / "summary.json",
            {
                "status": "diagnostic_collection_complete",
                "completed_case_ids": ["CPU finalization fixture"],
                "case_manifest_sha256": "cpu-manifest-hash",
            },
        )

    monkeypatch.setattr(module, "write_json", final_status_failure)
    monkeypatch.setattr(module.subprocess, "run", cpu_worker)
    with pytest.raises((OSError, RuntimeError)) as raised:
        module.execute(source, True)
    expected = worker_error if worker_failure else status_error
    assert raised.value is expected
    assert len(commits) == 3
    assert (tmp_path / source["run_id"] / "evidence/raw-evidence.txt").is_file()
    if commit_failure:
        assert any("volume commit failure" in note for note in expected.__notes__)
    if worker_failure:
        assert any("status write failure" in note for note in expected.__notes__)

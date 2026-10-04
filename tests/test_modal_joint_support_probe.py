"""CPU preflight, read-only mounts, launch receipts and failure protocol guards."""

import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from _local_artifacts import JOINT_SUPPORT_HISTORY, require_local_artifact


def launcher():
    spec = importlib.util.spec_from_file_location(
        "joint_support_launcher_test", Path("scripts/modal_joint_support_probe.py"))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_staged_package_imports_without_checkout_dependencies(tmp_path):
    module = launcher()
    for name in module.FILES:
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(module.LOCAL_ROOT / name, target)
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]); "
        "import specdec_robustness.joint_support_reference as reference; "
        "assert reference.__file__.startswith(sys.argv[1])"
    )
    subprocess.run([sys.executable, "-I", "-c", code, str(tmp_path / "src")],
                   cwd=tmp_path, check=True, capture_output=True, text=True, timeout=20)


def test_actual_cpu_preflight_pins_complete_history_and_staged_cuda_source():
    require_local_artifact(JOINT_SUPPORT_HISTORY)
    module = launcher()
    result = module.preflight()
    assert result["historical_rows_verified"] == 94
    assert result["historical_files_verified"] == 834
    assert result["compute_started"] is False and result["cuda_execution_verified"] is False
    assert "src/specdec_robustness/cuda/joint_support_reference.cu" in result["files"]
    plan = result["plan"]
    assert plan["work_deadline_seconds"] == 600 and plan["platform_timeout_seconds"] == 900
    assert plan["cpu"] == 4 and plan["memory_mib"] == 16384 and plan["gpu"] == "H100!"
    assert plan["retries"] == 0 and plan["max_containers"] == 1
    assert plan["compiler_max_jobs"] == 1
    assert plan["history_read_only"] is True and plan["new_native_draws"] == 0
    assert plan["binomial_comparisons"] == 94 and plan["familywise_alpha"] == .001


def test_default_entrypoint_does_not_spawn_or_create_receipt(monkeypatch, tmp_path, capsys):
    module = launcher()
    monkeypatch.setattr(module, "LOCAL_ROOT", tmp_path)
    monkeypatch.setattr(module, "preflight", lambda: {"status": "preflight_complete"})
    monkeypatch.setattr(module, "worker", SimpleNamespace(spawn=lambda *_: pytest.fail("spend")))
    module.modal_main()
    assert json.loads(capsys.readouterr().out)["status"] == "preflight_complete"
    assert not (tmp_path / "runs").exists()


def test_approved_entrypoint_still_requires_detach(monkeypatch, tmp_path):
    module = launcher()
    monkeypatch.setattr(module, "preflight", lambda: {"files": {}})
    monkeypatch.setattr(module, "LOCAL_ROOT", tmp_path)
    monkeypatch.setattr(module, "worker", object())
    monkeypatch.setattr(module, "app", SimpleNamespace(app_id="app"))
    monkeypatch.setattr(sys, "argv", ["modal", "run", "--approve-spend"])
    with pytest.raises(ValueError, match="--detach"):
        module.modal_main(True)
    assert not (tmp_path / "runs").exists()


@pytest.mark.parametrize("failure", [False, True])
def test_unique_durable_receipt_exists_before_spawn_and_retains_failure(
        monkeypatch, tmp_path, failure):
    module = launcher()
    monkeypatch.setattr(module, "LOCAL_ROOT", tmp_path)
    monkeypatch.setattr(module, "preflight", lambda: {"files": {"source": "hash"}})
    monkeypatch.setattr(module.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout="commit"))
    monkeypatch.setattr(module, "app", SimpleNamespace(app_id="app-one"))
    monkeypatch.setattr(sys, "argv", ["modal", "run", "--approve-spend", "--detach"])
    calls = []

    def spawn(source, approved):
        receipts = list((tmp_path / "runs").glob("*.json"))
        assert len(receipts) == len(calls) + 1
        receipt_path = tmp_path / "runs" / (
            "modal-joint-support-launch-" + source["run_id"] + ".json")
        receipt = json.loads(receipt_path.read_text())
        assert receipt["status"] == "submitting" and approved is True
        calls.append(source)
        if failure:
            raise RuntimeError("injected submission failure")
        return SimpleNamespace(object_id="call-one")

    monkeypatch.setattr(module, "worker", SimpleNamespace(spawn=spawn))
    if failure:
        with pytest.raises(RuntimeError, match="submission failure"):
            module.modal_main(True)
    else:
        module.modal_main(True)
        module.modal_main(True)
    receipts = list((tmp_path / "runs").glob("*.json"))
    assert len(receipts) == len(calls)
    for path in receipts:
        receipt = json.loads(path.read_text())
        assert receipt["volume"] == "sd-joint-support-v1"
        assert receipt["status"] == ("submission_failed" if failure else "submitted")


def test_read_only_history_and_separate_output_mounts_are_enforced(monkeypatch):
    module = launcher()
    volume_calls, registrations = [], []

    class Volume:
        def __init__(self, name):
            self.name = name

        @classmethod
        def from_name(cls, name, **kwargs):
            volume_calls.append((name, kwargs))
            return cls(name)

        def with_mount_options(self, **kwargs):
            assert self.name == "sd-prototype-v1" and kwargs == {"read_only": True}
            return "read-only-history"

    class Image:
        @classmethod
        def from_registry(cls, image):
            assert image == module.IMAGE
            return cls()

        def entrypoint(self, value):
            assert value == []
            return self

        def env(self, value):
            assert value["PYTHONPATH"].endswith("/src:/opt/joint-support/scripts")
            assert value["MAX_JOBS"] == "1"
            return self

        def add_local_file(self, local, remote):
            assert local.name == Path(remote).name
            return self

    class App:
        def __init__(self, name):
            assert name == "sd-joint-support-diagnostic"

        def function(self, **kwargs):
            registrations.append(kwargs)
            return lambda function: function

        def local_entrypoint(self):
            return lambda function: function

    monkeypatch.setitem(sys.modules, "modal", SimpleNamespace(
        Volume=Volume, Image=Image, App=App, is_local=lambda: True))
    monkeypatch.setattr(sys, "argv", ["modal", "run"])
    module.define_modal_app()
    assert volume_calls == [] and registrations == []
    monkeypatch.setattr(sys, "argv", ["modal", "run", "--approve-spend", "--detach"])
    module.define_modal_app()
    assert volume_calls == [("sd-prototype-v1", {"create_if_missing": False}),
                            ("sd-joint-support-v1", {"create_if_missing": True})]
    assert len(registrations) == 1
    registered = registrations[0]
    assert registered["volumes"]["/history"] == "read-only-history"
    assert registered["volumes"]["/data"].name == "sd-joint-support-v1"
    assert registered["timeout"] == 900 and registered["max_containers"] == 1
    assert registered["retries"] == 0 and registered["cpu"] == 4
    assert registered["memory"] == 16384 and registered["gpu"] == "H100!"
    assert registered["include_source"] is False and registered["serialized"] is False


def test_remote_validation_failure_remains_loud_and_commits_partial_evidence(
        monkeypatch, tmp_path):
    module = launcher()
    commits = []
    monkeypatch.setattr(module, "OUTPUT_ROOT", tmp_path)
    monkeypatch.setattr(module, "output_volume", SimpleNamespace(commit=lambda: commits.append(1)))
    monkeypatch.setattr(module, "validate_submission", lambda _: (_ for _ in ()).throw(
        ValueError("injected staged source mismatch")))
    source = {"run_id": "20261004-123456-abcdef123456", "files": {}, "plan": {}}
    with pytest.raises(ValueError, match="staged source"):
        module.execute(source, True)
    destination = tmp_path / source["run_id"]
    assert json.loads((destination / "source.json").read_text()) == source
    status = json.loads((destination / "status.json").read_text())
    assert status["status"] == "failed" and status["error"]["type"] == "ValueError"
    assert len(commits) == 2
    with pytest.raises(ValueError, match="approval"):
        module.execute(source, False)


def test_remote_deadline_error_retains_exact_partial_result_without_retry(monkeypatch, tmp_path):
    module = launcher()
    commits, commands = [], []
    source = {"run_id": "20261004-123456-abcdef123457", "files": {}, "plan": {}}
    monkeypatch.setattr(module, "ROOT", module.LOCAL_ROOT)
    monkeypatch.setattr(module, "OUTPUT_ROOT", tmp_path)
    monkeypatch.setattr(module, "output_volume", SimpleNamespace(commit=lambda: commits.append(1)))
    monkeypatch.setattr(module, "validate_submission", lambda _: None)
    partial = {"status": "collecting", "rows": [{"status": "collecting"}],
               "scope": "injected CPU failure fixture"}

    def timed_out(command, **kwargs):
        commands.append(command)
        assert 0 < kwargs["timeout"] <= 600 and kwargs["check"] is True
        evidence = tmp_path / source["run_id"] / "evidence"
        evidence.mkdir()
        module.write_json(evidence / "summary.json", partial)
        raise module.subprocess.TimeoutExpired(command, kwargs["timeout"])

    monkeypatch.setattr(module.subprocess, "run", timed_out)
    with pytest.raises(module.subprocess.TimeoutExpired):
        module.execute(source, True)
    destination = tmp_path / source["run_id"]
    assert json.loads((destination / "evidence/summary.json").read_text()) == partial
    result = json.loads((destination / "status.json").read_text())
    assert result["status"] == "failed" and result["error"]["type"] == "TimeoutExpired"
    assert len(commands) == 1 and len(commits) == 3

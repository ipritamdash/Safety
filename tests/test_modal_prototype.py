"""Local launch-plan and process-lifecycle checks; never import or hydrate Modal."""

import json
import runpy
import signal
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def launcher(capsys):
    namespace = runpy.run_path("scripts/modal_prototype.py", run_name="__main__")
    report = json.loads(capsys.readouterr().out)
    assert report["compute_started"] is False
    assert namespace["worker"] is None
    return namespace


def test_image_and_execution_are_bounded(launcher):
    plan = launcher["plan"]()
    assert "@sha256:" in plan["image"]
    assert plan["gpu"] == "H100!" and plan["max_containers"] == 1
    assert plan["retries"] == 0
    assert plan["work_deadline_seconds"] < plan["platform_timeout_seconds"] <= 1800


def test_missing_approval_cannot_dispatch(launcher):
    with pytest.raises(ValueError, match="approve-spend"):
        launcher["modal_main"]()
    with pytest.raises(ValueError, match="approve-spend"):
        launcher["run_remote"]({}, False, None)


def test_server_commands_keep_target_settings_identical(launcher):
    import yaml

    target = yaml.safe_load(Path("configs/target_only_qwen.yaml").read_text())
    spec = yaml.safe_load(Path("configs/baseline_qwen.yaml").read_text())
    before = launcher["server_command"](target, speculative=False)
    after = launcher["server_command"](spec, speculative=True)
    assert after[: len(before)] == before
    assert after[len(before) :][0] == "--speculative-algorithm"
    assert "127.0.0.1" in before and "0.0.0.0" not in before
    assert "--disable-radix-cache" in before
    assert "--disable-overlap-schedule" in before
    assert before[before.index("--cuda-graph-backend-decode") + 1] == "disabled"


def test_only_declared_files_staged(launcher):
    manifest = launcher["source_manifest"](Path.cwd())
    assert manifest
    assert all(name.endswith(".py") or name.startswith("configs/") for name in manifest)
    assert not any(".env" in name or Path(name).name == "token" for name in manifest)
    assert {name for name in manifest if name.startswith("configs/")} == {
        "configs/baseline_qwen.yaml",
        "configs/target_only_qwen.yaml",
        "configs/prototype_cases.json",
    }


def test_cleanup_kills_descendants_when_parent_already_exited(launcher, monkeypatch):
    signals = []
    monkeypatch.setattr(launcher["os"], "killpg", lambda pid, sig: signals.append((pid, sig)))

    class Process:
        pid = 12345

        def wait(self, timeout):
            return 0

    launcher["stop_group"](Process())
    assert signals == [(12345, signal.SIGTERM), (12345, signal.SIGKILL)]


def test_failed_command_still_cleans_process_group(launcher, monkeypatch, tmp_path):
    signals = []
    monkeypatch.setattr(launcher["os"], "killpg", lambda pid, sig: signals.append(sig))

    class Process:
        pid = 12345

        def wait(self, timeout):
            return 2

    monkeypatch.setattr(launcher["subprocess"], "Popen", lambda *args, **kwargs: Process())
    with pytest.raises(subprocess.CalledProcessError):
        launcher["run_logged"](["placeholder"], tmp_path / "log", float("inf"))
    assert signals == [signal.SIGTERM, signal.SIGKILL]


def test_expired_deadline_raises(launcher):
    with pytest.raises(TimeoutError, match="deadline"):
        launcher["remaining"](0)


@pytest.mark.parametrize("reported_via_mount", [False, True])
def test_phase_artifacts_accept_volume_mount_alias(launcher, tmp_path, reported_via_mount):
    volume = tmp_path / "physical-volume"
    artifact = volume / "results" / "run" / "target-before" / "prototype-run"
    artifact.mkdir(parents=True)
    mount = tmp_path / "data"
    mount.symlink_to(volume, target_is_directory=True)
    expected = mount / "results" / "run" / "target-before"
    reported = expected / "prototype-run" if reported_via_mount else artifact

    assert launcher["phase_artifact_directory"](str(reported), expected) == artifact.resolve()


@pytest.mark.parametrize("location", ["root", "sibling", "symlink", "file"])
def test_phase_artifacts_reject_nonchildren_and_escapes(launcher, tmp_path, location):
    expected = tmp_path / "target-before"
    expected.mkdir()
    outside = tmp_path / "target-before-other"
    outside.mkdir()
    escape = expected / "escaped"
    escape.symlink_to(outside, target_is_directory=True)
    file = expected / "not-a-directory"
    file.write_text("artifact")
    reported = {"root": expected, "sibling": outside, "symlink": escape, "file": file}[location]

    with pytest.raises(ValueError, match="unexpected artifact directory"):
        launcher["phase_artifact_directory"](str(reported), expected)


def test_phase_artifacts_require_existing_paths(launcher, tmp_path):
    expected = tmp_path / "target-before"
    expected.mkdir()
    with pytest.raises(FileNotFoundError):
        launcher["phase_artifact_directory"](str(expected / "missing"), expected)
    with pytest.raises(FileNotFoundError):
        launcher["phase_artifact_directory"](str(expected), tmp_path / "missing-parent")


def test_submission_returns_call_id_without_waiting(launcher, monkeypatch, tmp_path, capsys):
    dispatched = []

    class Worker:
        def spawn(self, source, approved):
            dispatched.append((source, approved))
            return SimpleNamespace(object_id="fc-test")  # No get/remote method exists.

    namespace = launcher["modal_main"].__globals__
    monkeypatch.setitem(namespace, "worker", Worker())
    monkeypatch.setitem(namespace, "app", SimpleNamespace(app_id="ap-test"))
    monkeypatch.setattr(launcher["sys"], "argv", ["modal", "run", "--detach", "--approve-spend"])
    monkeypatch.setenv("MODAL_PROFILE", "test-profile")
    monkeypatch.setattr(
        launcher["subprocess"],
        "run",
        lambda *a, **k: SimpleNamespace(stdout="a" * 40),
    )
    launcher["modal_main"](True, str(tmp_path))
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["status"] == "submitted"
    assert receipt["call_id"] == "fc-test" and receipt["app_id"] == "ap-test"
    assert receipt["profile"] == "test-profile"
    assert len(dispatched) == 1 and dispatched[0][1] is True
    assert receipt["remote_run_dir"].endswith(dispatched[0][0]["run_id"])
    saved = list(tmp_path.glob("modal-launch-*.json"))
    assert len(saved) == 1 and json.loads(saved[0].read_text()) == receipt


def test_missing_detach_cannot_submit(launcher, monkeypatch, tmp_path):
    namespace = launcher["modal_main"].__globals__
    monkeypatch.setitem(namespace, "worker", object())
    monkeypatch.setattr(launcher["sys"], "argv", ["modal", "run", "--approve-spend"])
    with pytest.raises(ValueError, match="detach"):
        launcher["modal_main"](True, str(tmp_path))
    assert not list(tmp_path.iterdir())

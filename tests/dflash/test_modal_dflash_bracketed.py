"""Bounded CPU declaration/receipt controls, no hydration or submission."""

import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


def module():
    spec = importlib.util.spec_from_file_location(
        "bracketed_launcher_cpu", "scripts/modal_dflash_bracketed.py"
    )
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_preflight_fixed_panel_and_complete_regular_closure():
    m = module()
    result = m.preflight("configs/dflash/phased_study_proposal.json")
    assert result["status"] == "cpu_preflight_no_spend" and not result["compute_started"]
    assert len(result["panel"]) == 102
    assert sum(not x["warmup"] for x in result["panel"]) == 96
    required = m.runtime_module(m.LOCAL_ROOT).required_sources()
    assert set(result["source_pins"]) == required - {m.LAUNCHER}
    assert set(result["staged_files"]) == required | {m.LAUNCHER}
    assert all(
        result["staged_files"][name] == m.digest((m.LOCAL_ROOT / name).read_bytes())
        for name in result["staged_files"]
    )
    assert result["resources"]["work_seconds"] == 750
    assert result["resources"]["platform_seconds"] == 900
    assert result["resources"]["automatic_confirmation"] is False


def test_isolated_staged_preflight_uses_no_live_dependencies(tmp_path):
    m = module()
    result = m.preflight("configs/dflash/phased_study_proposal.json")
    for name in result["staged_files"]:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(m.LOCAL_ROOT / name, path)
    inputs = tmp_path / "inputs.json"
    inputs.write_bytes(Path("configs/dflash/phased_study_proposal.json").read_bytes())
    completed = subprocess.run(
        [sys.executable, str(tmp_path / m.LAUNCHER), "--inputs-file", str(inputs)],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
        timeout=20,
    )
    staged = json.loads(completed.stdout)
    assert staged["staged_files"] == result["staged_files"]


def test_source_symlink_rejected(tmp_path):
    m = module()
    runtime = SimpleNamespace(required_sources=lambda: {"bad.py"})
    (tmp_path / "bad.py").symlink_to(Path("scripts/modal_dflash_bracketed.py").resolve())
    with pytest.raises(ValueError, match="regular"):
        m.source_manifest(tmp_path, runtime)


def test_default_sdk_registration_declares_no_resources(monkeypatch):
    m = module()

    class App:
        def __init__(self, *a):
            pass

        def local_entrypoint(self):
            return lambda fn: fn

    fake = SimpleNamespace(__version__="1.5.1", App=App, is_local=lambda: True)
    monkeypatch.setitem(sys.modules, "modal", fake)
    monkeypatch.setattr(sys, "argv", ["modal"])
    assert isinstance(m.define_modal_app(), App)
    assert m.worker is None and m.volume is None


def test_live_pointer_refuses_unobserved_existing_call(monkeypatch, tmp_path):
    m = module()
    monkeypatch.setattr(m, "LOCAL_ROOT", tmp_path)
    m.write(
        tmp_path / "runs/prototype-live-run.json", {"status": "submitted", "call_id": "existing"}
    )
    with pytest.raises(ValueError, match="occupied"):
        m.guard_pointer()


def test_spawn_identity_survives_post_spawn_receipt_failure(monkeypatch, tmp_path, capsys):
    m = module()
    monkeypatch.setattr(m, "LOCAL_ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["modal", "--detach"])
    monkeypatch.setenv("MODAL_PROFILE", "ipritamdash")
    inputs = tmp_path / "inputs.json"
    inputs.write_bytes(b"{}")
    checked = dict(inputs_sha256=m.digest(b"{}"), staged_files={})
    monkeypatch.setattr(m, "preflight", lambda *a: checked)
    monkeypatch.setattr(m, "runtime_module", lambda *a: object())
    monkeypatch.setattr(m, "source_manifest", lambda *a: {})
    monkeypatch.setattr(m.subprocess, "run", lambda *a, **kw: SimpleNamespace(stdout="commit"))
    calls = []
    m.app = SimpleNamespace(app_id="app")
    m.worker = SimpleNamespace(
        spawn=lambda *a: calls.append(a) or SimpleNamespace(object_id="call")
    )
    original = m.write
    fault = OSError("receipt disk failure")

    def write(path, value, **kw):
        if value.get("status") == "submitted":
            raise fault
        original(path, value, **kw)

    monkeypatch.setattr(m, "write", write)
    with pytest.raises(OSError) as raised:
        m.modal_main(True, str(inputs))
    assert raised.value is fault and len(calls) == 1
    assert "call" in capsys.readouterr().out
    assert any("Detached call" in n for n in getattr(fault, "__notes__", []))
    assert (tmp_path / "runs/dflash-bracketed-submit.lock").exists()
    assert not (tmp_path / "runs/prototype-live-run.json").exists()


def test_native_primary_survives_final_commit_failure(monkeypatch, tmp_path):
    m = module()
    monkeypatch.setattr(m, "OUTPUT_ROOT", tmp_path / "results")
    monkeypatch.setattr(m, "ROOT", tmp_path)
    primary = RuntimeError("native failure")

    def fail(*a, **kw):
        raise primary

    runtime = SimpleNamespace(run=fail, remaining=lambda *a: None)
    monkeypatch.setattr(m, "runtime_module", lambda *a: runtime)
    monkeypatch.setattr(m, "validate_submission", lambda *a: None)
    committed = []

    def commit():
        committed.append(True)
        raise OSError("commit failure")

    m.volume = SimpleNamespace(commit=commit)
    source = dict(run_id="20261005-123456-abcdef123456", staged_files={}, source_pins={})
    with pytest.raises(RuntimeError) as raised:
        m.execute(source, b"{}", True)
    assert raised.value is primary and committed == [True]
    status = json.loads(
        (tmp_path / "results" / source["run_id"] / "launcher-status.json").read_bytes()
    )
    assert status["status"] == "failed"


def test_runtime_failure_marker_never_returns_collection_success(monkeypatch, tmp_path):
    m = module()
    monkeypatch.setattr(m, "OUTPUT_ROOT", tmp_path / "results")
    source = dict(run_id="20261005-123456-abcdef123456", staged_files={}, source_pins={})

    def run(inputs, *, output, **kw):
        output.mkdir(parents=True)
        (output / "terminal-failure.json").write_text("{}")
        return {"status": "development_collection_complete"}

    runtime = SimpleNamespace(run=run, remaining=lambda *a: None)
    monkeypatch.setattr(m, "runtime_module", lambda *a: runtime)
    monkeypatch.setattr(m, "validate_submission", lambda *a: None)
    m.volume = SimpleNamespace(commit=lambda: None)
    with pytest.raises(ValueError, match="failure marker"):
        m.execute(source, b"{}", True)


@pytest.mark.parametrize("profile", ["", "iampritamdash", "trelisresearch", "newacct"])
def test_missing_or_excluded_profile_never_authorizes_registration(monkeypatch, profile):
    m = module()
    monkeypatch.setenv("MODAL_PROFILE", profile)
    with pytest.raises(ValueError, match="permitted"):
        m.guard_profile()


def test_existing_run_evidence_is_never_overwritten(monkeypatch, tmp_path):
    m = module()
    monkeypatch.setattr(m, "OUTPUT_ROOT", tmp_path / "results")
    run_id = "20261005-123456-abcdef123456"
    previous = tmp_path / "results" / run_id
    previous.mkdir(parents=True)
    saved = previous / "launcher-status.json"
    saved.write_bytes(b"immutable old evidence")
    m.volume = SimpleNamespace(commit=lambda: pytest.fail("unowned commit"))
    with pytest.raises(ValueError, match="existing run"):
        m.execute({"run_id": run_id}, b"{}", True)
    assert saved.read_bytes() == b"immutable old evidence"

"""Isolated CPU staging, default no-spend entrypoint and durable protocol guards."""

import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


def launcher():
    spec = importlib.util.spec_from_file_location(
        "selector_probability_launcher_test", Path("scripts/modal_selector_probability_probe.py")
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_live_preflight_has_all_frozen_rows_and_finite_parameters():
    module = launcher()
    checked = module.preflight()
    assert checked["historical_files_verified"] == 60 and checked["historical_rows_verified"] == 30
    assert len(checked["case_manifest"]["stageD"]) == 90 and len(checked["files"]) == 9
    assert len(checked["case_manifest"]["stageA"]["contexts"]) == 6
    assert checked["compute_started"] is False and checked["cuda_execution_verified"] is False
    assert checked["plan"]["stageD_cases"] == 90
    assert checked["plan"]["monitoring_required"] is True
    assert checked["plan"]["compiler_max_jobs"] == 1


def test_exact_staged_package_import_closure_isolated_from_repo(tmp_path):
    module = launcher()
    for name in module.FILES:
        destination = tmp_path / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(module.LOCAL_ROOT / name, destination)
    program = """
import importlib,importlib.util,json,sys
from pathlib import Path
root=Path(sys.argv[1])
sys.path[:0]=[str(root/'src'),str(root/'scripts')]
loaded=[]
for name in ['specdec_robustness','specdec_robustness.metrics',
             'specdec_robustness.metrics.acceptance','specdec_robustness.metrics.losslessness',
             'specdec_robustness.joint_support_reference',
             'selector_probability_probe']:
    module=importlib.import_module(name)
    assert Path(module.__file__).resolve().is_relative_to(root.resolve()), name
    loaded.append(name)
path=root/'scripts/modal_selector_probability_probe.py'
spec=importlib.util.spec_from_file_location('staged_launcher',path)
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
assert module.worker is None and module.output_volume is None
assert 'torch' not in sys.modules and 'flashinfer' not in sys.modules
reference=importlib.import_module('specdec_robustness.joint_support_reference')
assert list(reference.CUDA_FLAGS)==module.plan()['reviewed_reference_flags']
assert reference.CUDA_SOURCE.is_file()
print(json.dumps({'loaded':loaded,'cuda_imported':False,'compute_started':False}))
"""
    result = subprocess.run(
        [sys.executable, "-I", "-c", program, str(tmp_path)],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    checked = json.loads(result.stdout)
    assert len(checked["loaded"]) == 6 and checked["cuda_imported"] is False


def test_actual_modal_sdk_resolves_default_entrypoint_and_venv_fallback_without_spend():
    # Prefer the test interpreter when it has the SDK: console scripts in a venv whose path
    # contains spaces get a `#!/bin/sh` trampoline instead of a direct Python shebang.
    if importlib.util.find_spec("modal") is not None:
        interpreter = sys.executable
    else:
        cli = shutil.which("modal")
        if cli is None:
            pytest.skip("actual Modal SDK is not installed")
        interpreter = Path(cli).read_text().splitlines()[0].removeprefix("#!")
        if not Path(interpreter).is_file() or not Path(interpreter).name.startswith("python"):
            pytest.skip("Modal CLI does not have an inspectable interpreter")
    program = """
import contextlib,io,json,sys
import modal
from modal.cli.import_refs import import_file_or_module,list_cli_commands,parse_import_ref
reference='scripts/modal_selector_probability_probe.py::app.modal_main'
sys.argv=['modal','run','--detach',reference]
module=import_file_or_module(parse_import_ref(reference))
assert any('app.modal_main' in command.names for command in list_cli_commands(vars(module)))
assert module.worker is None and module.output_volume is None
captured=io.StringIO()
with contextlib.redirect_stdout(captured):
    module.modal_main()
checked=json.loads(captured.getvalue())
assert checked['compute_started'] is False and len(checked['case_manifest']['stageD'])==90
modal.Volume.from_name('sd-prototype-v1',create_if_missing=False).with_mount_options(read_only=True)
print(json.dumps({'sdk':modal.__version__,'entrypoint':'app.modal_main','compute_started':False}))
"""
    result = subprocess.run(
        [interpreter, "-c", program], check=True, capture_output=True, text=True, timeout=30
    )
    assert json.loads(result.stdout)["compute_started"] is False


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
    finite = [{"id": "CPU receipt fixture"}]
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
            tmp_path / "runs" / ("modal-selector-probability-launch-" + source["run_id"] + ".json")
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
        assert receipt["volume"] == "sd-selector-probability-v1"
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


def test_read_only_mount_complete_staging_and_platform_bounds(monkeypatch):
    module = launcher()
    volumes, staged, registrations = [], [], []

    class Volume:
        def __init__(self, name):
            self.name = name

        @classmethod
        def from_name(cls, name, **kwargs):
            volumes.append((name, kwargs))
            return cls(name)

        def with_mount_options(self, **kwargs):
            assert self.name == "sd-prototype-v1" and kwargs == {"read_only": True}
            return "readonly-history"

    class Image:
        @classmethod
        def from_registry(cls, image):
            assert image == module.IMAGE
            return cls()

        def entrypoint(self, _):
            return self

        def env(self, values):
            assert values["MAX_JOBS"] == "1"
            return self

        def add_local_file(self, local, remote):
            staged.append(local.relative_to(module.LOCAL_ROOT).as_posix())
            assert local.name == Path(remote).name
            return self

    class App:
        def __init__(self, _):
            pass

        def function(self, **kwargs):
            registrations.append(kwargs)
            return lambda function: function

        def local_entrypoint(self):
            return lambda function: function

    monkeypatch.setitem(
        sys.modules,
        "modal",
        SimpleNamespace(Volume=Volume, Image=Image, App=App, is_local=lambda: True),
    )
    monkeypatch.setattr(sys, "argv", ["modal", "run", "--detach"])
    module.define_modal_app()
    assert not volumes and not registrations
    monkeypatch.setattr(sys, "argv", ["modal", "run", "--detach", "--approve-spend"])
    module.define_modal_app()
    assert volumes == [
        ("sd-prototype-v1", {"create_if_missing": False}),
        ("sd-selector-probability-v1", {"create_if_missing": True}),
    ]
    assert tuple(staged) == module.FILES
    registered = registrations[0]
    assert registered["volumes"]["/history"] == "readonly-history"
    assert registered["volumes"]["/data"].name == "sd-selector-probability-v1"
    assert registered["gpu"] == "H100!" and registered["cpu"] == 4
    assert registered["memory"] == 16384 and registered["timeout"] == 900
    assert registered["max_containers"] == 1 and registered["retries"] == 0
    assert registered["serialized"] is False and registered["include_source"] is False


@pytest.mark.parametrize("failure", ["source", "timeout"])
def test_remote_failure_commits_exact_partial_evidence_without_retry(
    monkeypatch, tmp_path, failure
):
    module = launcher()
    commits, calls = [], []
    source = {"run_id": "20261004-123456-abcdef123456", "case_manifest": [], "files": {}}
    monkeypatch.setattr(module, "ROOT", module.LOCAL_ROOT)
    monkeypatch.setattr(module, "OUTPUT_ROOT", tmp_path)
    monkeypatch.setattr(module, "output_volume", SimpleNamespace(commit=lambda: commits.append(1)))

    def validate(_):
        if failure == "source":
            raise ValueError("injected staged source mismatch")

    partial = {
        "status": "collecting",
        "stageA": {"status": "collecting"},
        "stageD": [{"status": "unattempted"}] * 90,
    }

    def worker(command, **kwargs):
        calls.append(command)
        assert kwargs["timeout"] <= 600
        directory = tmp_path / source["run_id"] / "evidence"
        directory.mkdir()
        module.write_json(directory / "summary.json", partial)
        raise subprocess.TimeoutExpired(command, kwargs["timeout"])

    monkeypatch.setattr(module, "validate_submission", validate)
    monkeypatch.setattr(module.subprocess, "run", worker)
    error = ValueError if failure == "source" else subprocess.TimeoutExpired
    with pytest.raises(error):
        module.execute(source, True)
    destination = tmp_path / source["run_id"]
    status = json.loads((destination / "status.json").read_text())
    assert status["status"] == "failed" and status["error"]["type"] == error.__name__
    assert status["monitoring_required"] is True
    if failure == "timeout":
        assert json.loads((destination / "evidence/summary.json").read_text()) == partial
        assert len(calls) == 1 and len(commits) == 3
    else:
        assert not calls and len(commits) == 2
    with pytest.raises(ValueError, match="approval"):
        module.execute(source, False)

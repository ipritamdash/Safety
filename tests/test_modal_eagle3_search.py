"""CPU/default registration and fake submission faults; no SDK hydration or GPU."""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
RECEIPT = ROOT / (
    "runs/modal-evidence-raw/20261005-005204-0fae8b87d19f/"
    "20261005-005314-503329-2bf8470031dd/receipt.json"
)


@pytest.fixture
def m():
    spec = importlib.util.spec_from_file_location(
        "eagle3_search_wrapper_test", ROOT / "scripts/modal_eagle3_search.py"
    )
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def test_default_costfree_preflight_fullpanels_and_separate_source_identity(m):
    report = m.preflight()
    assert report["status"] == "cpu_preflight_no_spend"
    assert report["submission_ready"] is False and report["total_requests"] == 102
    assert report["frozen_inputs"]["charges_per_arm"] == dict.fromkeys(m.driver.METHODS, 51)
    assert len([n for n in report["source_files"] if n.startswith(m.HISTORICAL + "/")]) == 105
    assert {
        "scripts/modal_eagle3_search.py",
        "scripts/eagle3_selection_collector.py",
        "scripts/eagle3_selection_receipt.py",
        "scripts/eagle3_provision_binding.py",
    } <= set(report["source_files"])
    assert m.gpu_worker is None and m.output_volume is None
    selection = m.preflight("selection")
    assert selection["total_requests"] == 30 and selection["submission_ready"] is False


def test_actual_historical_receipt_is_bound_without_current_source_substitution(m):
    if not RECEIPT.is_file():
        pytest.skip("raw historical provisioning evidence not distributed")
    result = m.preflight("development", str(RECEIPT))
    assert result["submission_ready"] is True
    assert result["provision_binding"]["receipt_sha256"] == m.PROVISION_SHA
    assert result["provision_binding"]["mounted_model_bytes_verified"] is False
    old = result["provision_binding"]["historical_source_files"]
    assert len(old) == 104
    assert (
        old["src/specdec_robustness/attacks/search_study.py"]
        != result["source_files"]["src/specdec_robustness/attacks/search_study.py"]
    )


def test_expired_and_illegal_stage_refuse_before_reads(m, tmp_path):
    with pytest.raises(TimeoutError):
        m.preflight(root=tmp_path / "absent", deadline=time.monotonic() - 1)
    with pytest.raises(ValueError, match="separate development"):
        m.preflight("confirmation", root=tmp_path / "absent")
    with pytest.raises(ValueError, match="cannot consume"):
        m.preflight("development", selection_inputs_file="forbidden")


def test_portable_complete_staging_default_preflight_without_native_packages(m, tmp_path):
    files = m.source_manifest(ROOT, time.monotonic() + 60)
    for name in files:
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target)
    completed = subprocess.run(
        [sys.executable, "-B", str(tmp_path / "scripts/modal_eagle3_search.py")],
        cwd=tmp_path,
        env=dict(os.environ, PYTHONPATH=""),
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    report = json.loads(completed.stdout)
    assert report["source_files"] == files
    assert report["submission_ready"] is False


class FakeSDK:
    __version__ = "1.5.1"

    def __init__(self, local=True):
        self.local, self.calls, self.configuration, self.environment = local, [], None, None

    def is_local(self):
        return self.local

    def App(self, name):
        self.calls.append(("app", name))
        return self

    def local_entrypoint(self):
        return lambda f: f

    def function(self, **kwargs):
        self.configuration = kwargs
        return lambda f: f

    @property
    def Volume(self):
        owner = self

        class Volume:
            @staticmethod
            def from_name(name, create_if_missing):
                owner.calls.append(("volume", name, create_if_missing))
                value = SimpleNamespace(name=name, read_only=lambda: ("readonly", name))
                return value

        return Volume

    @property
    def Image(self):
        owner = self

        class Image:
            @staticmethod
            def from_registry(name):
                owner.calls.append(("image", name))
                return Image()

            def entrypoint(self, args):
                return self

            def env(self, values):
                owner.environment = values
                return self

            def add_local_file(self, *args):
                owner.calls.append(("local_file", args))
                return self

        return Image


def test_actual_mode_registration_default_no_function_or_volume(m, monkeypatch):
    fake = FakeSDK()
    monkeypatch.setitem(sys.modules, "modal", fake)
    monkeypatch.setenv("MODAL_PROFILE", "ipritamdash")
    monkeypatch.setattr(sys, "argv", ["modal"])
    m.define_modal_app()
    assert fake.calls == [("app", "sd-eagle3-search-development")]
    assert fake.configuration is None


def test_remote_reimport_stage_comes_from_env_without_client_paths(m, monkeypatch):
    fake = FakeSDK(local=False)
    monkeypatch.setitem(sys.modules, "modal", fake)
    monkeypatch.setenv("MODAL_PROFILE", "ipritamdash")
    monkeypatch.setenv(m.MODE_ENV, "selection")
    monkeypatch.setattr(sys, "argv", ["remote.py"])
    monkeypatch.setattr(m, "source_manifest", lambda *a: {})
    m.define_modal_app()
    assert m.REGISTERED_MODE == "selection"
    assert fake.environment[m.MODE_ENV] == "selection" and fake.environment["MAX_JOBS"] == "1"
    assert fake.configuration["gpu"] == "H100!" and fake.configuration["timeout"] == 900
    assert fake.configuration["retries"] == 0 and fake.configuration["max_containers"] == 1
    assert fake.configuration["volumes"]["/models"] == ("readonly", m.CACHE_VOLUME)
    assert not any(call[0] == "local_file" for call in fake.calls)


@pytest.mark.parametrize("profile", ["iampritamdash", "newacct", "trelisresearch", ""])
def test_profile_refused_before_sdk_registration(m, monkeypatch, profile):
    monkeypatch.setenv("MODAL_PROFILE", profile)
    monkeypatch.setitem(
        sys.modules, "modal", SimpleNamespace(App=lambda *a: pytest.fail("SDK called"))
    )
    with pytest.raises(ValueError, match="before SDK"):
        m.define_modal_app()


def ready(m, monkeypatch):
    checked = dict(
        status="cpu_preflight_no_spend",
        mode="development",
        submission_ready=True,
        source_files={"file": "hash"},
        resources=m.resources("development"),
    )
    monkeypatch.setenv("MODAL_PROFILE", "ipritamdash")
    monkeypatch.setattr(sys, "argv", ["modal", "--detach"])
    monkeypatch.setattr(m, "REGISTERED_PREFLIGHT", checked)
    monkeypatch.setattr(m, "source_manifest", lambda *a: checked["source_files"])
    monkeypatch.setattr(m, "app", SimpleNamespace(app_id="ap-fixture"))
    monkeypatch.setattr(m.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout="commit\n"))
    return checked


def test_exactly_one_spawn_durable_prespawn_receipt_and_duplicate_refusal(m, monkeypatch, tmp_path):
    checked = ready(m, monkeypatch)
    calls = []

    def spawn(source):
        calls.append(source)
        pointer = json.loads((tmp_path / "eagle3-search-live-run.json").read_bytes())
        receipt = Path(pointer["launch_receipt"])
        assert receipt.is_file() and pointer["status"] == "submitting"
        assert pointer["monitoring_required"] is True
        assert (tmp_path / ".eagle3-search-submission.lock").is_file()
        return SimpleNamespace(object_id="fc-fixture")

    monkeypatch.setattr(m, "gpu_worker", SimpleNamespace(spawn=spawn))
    result = m.submit(checked, True, tmp_path)
    assert result["call_id"] == "fc-fixture" and len(calls) == 1
    assert list(tmp_path.glob("*.spawn.json"))
    assert not (tmp_path / ".eagle3-search-submission.lock").exists()
    with pytest.raises(ValueError, match="no duplicate"):
        m.submit(checked, True, tmp_path)
    assert len(calls) == 1


def test_ambiguous_spawn_remains_monitoring_required_no_retry(m, monkeypatch, tmp_path):
    checked = ready(m, monkeypatch)
    error = RuntimeError("invented ambiguous spawn")
    calls = []

    def spawn(source):
        calls.append(source)
        raise error

    monkeypatch.setattr(m, "gpu_worker", SimpleNamespace(spawn=spawn))
    with pytest.raises(RuntimeError) as caught:
        m.submit(checked, True, tmp_path)
    assert caught.value is error and len(calls) == 1
    pointer = json.loads((tmp_path / "eagle3-search-live-run.json").read_bytes())
    assert pointer["status"] == "submission_ambiguous" and pointer["monitoring_required"] is True
    with pytest.raises(ValueError, match="no duplicate"):
        m.submit(checked, True, tmp_path)


def test_first_evidence_fault_retained_while_commit_still_attempted(m):
    primary = RuntimeError("native failure")
    calls = []

    def fail():
        raise OSError("disk failure")

    m.retain(primary, [fail, lambda: calls.append("commit")])
    assert calls == ["commit"] and primary.__notes__
    with pytest.raises(OSError):
        m.retain(None, [fail, lambda: calls.append("commit-again")])
    assert calls[-1] == "commit-again"


def execution_fixture(m, monkeypatch, tmp_path):
    """Invented runtime boundary, with real exclusive/atomic filesystem evidence."""
    calls = []
    checked = dict(
        checkpoint_paths=dict(target="target", draft="draft"),
        native_source_files={},
        frozen_inputs={},
        inputs_sha256="fixture",
    )
    source = dict(run_id="20261005-120000-0123456789ab", mode="development")
    monkeypatch.setattr(m, "OUTPUT_ROOT", tmp_path)
    monkeypatch.setattr(m, "archive", lambda *a: None)
    monkeypatch.setattr(m, "validate_submission", lambda *a: (None, checked))
    monkeypatch.setattr(m, "output_volume", SimpleNamespace(commit=lambda: calls.append("commit")))
    monkeypatch.setattr(
        m.native, "Lifecycle", lambda **k: SimpleNamespace(stop=lambda: calls.append("stop"))
    )

    def collected(*args, **kwargs):
        output = args[3]
        output.mkdir()
        report = dict(status="development_selection_complete", rows=[{} for _ in range(96)])
        m.write(output / "selection.json", report, exclusive=True)
        return report

    monkeypatch.setattr(m.driver, "run", collected)
    return source, tmp_path / source["run_id"], calls


@pytest.mark.parametrize("fault", ["returned-report", "status", "commit"])
def test_terminal_evidence_or_commit_fault_has_immutable_failure_override(
    m, monkeypatch, tmp_path, fault
):
    source, destination, calls = execution_fixture(m, monkeypatch, tmp_path)
    error = OSError("invented " + fault + " failure")
    original = m.write

    def faulty_write(path, value, **kwargs):
        # A write/fsync failure can leave complete bytes present. Preserve them.
        original(path, value, **kwargs)
        if fault == "returned-report" and path.name == "returned-report.json":
            raise error
        if fault == "status" and path.name == "launcher-status.json" and len(calls) >= 1:
            raise error

    monkeypatch.setattr(m, "write", faulty_write)

    def commit():
        calls.append("commit")
        if fault == "commit" and calls.count("commit") >= 2:
            raise error

    monkeypatch.setattr(m, "output_volume", SimpleNamespace(commit=commit))
    with pytest.raises(OSError) as caught:
        m.execute(source)
    assert caught.value is error
    failure_path = destination / "launcher-failure.json"
    failure = json.loads(failure_path.read_bytes())
    assert failure["status"] == "failed" and failure["error"] == repr(error)
    assert failure["collection_complete_is_not_success"] is True
    assert (destination / "returned-report.json").is_file()
    assert calls.count("commit") >= 2
    before = failure_path.read_bytes()
    m.failure_barrier(destination, dict(source, status="failed"), RuntimeError("later failure"))
    assert failure_path.read_bytes() == before


def test_native_failure_keeps_primary_despite_cleanup_status_and_commit_faults(
    m, monkeypatch, tmp_path
):
    source, destination, calls = execution_fixture(m, monkeypatch, tmp_path)
    primary = RuntimeError("invented native failure")

    def native_error(*args, **kwargs):
        raise primary

    def cleanup_error():
        calls.append("stop")
        raise OSError("invented cleanup fault")

    monkeypatch.setattr(m.driver, "run", native_error)
    monkeypatch.setattr(m.native, "Lifecycle", lambda **k: SimpleNamespace(stop=cleanup_error))
    original = m.write

    def status_error(path, value, **kwargs):
        if path.name == "launcher-status.json" and value["status"] == "failed":
            raise OSError("invented status replacement fault")
        original(path, value, **kwargs)

    monkeypatch.setattr(m, "write", status_error)

    def commit():
        calls.append("commit")
        if len(calls) > 1:
            raise OSError("invented commit fault")

    monkeypatch.setattr(m, "output_volume", SimpleNamespace(commit=commit))
    with pytest.raises(RuntimeError) as caught:
        m.execute(source)
    assert caught.value is primary
    assert calls == ["commit", "stop", "commit", "commit"]
    assert "cleanup fault" in " ".join(primary.__notes__)
    assert "status replacement fault" in " ".join(primary.__notes__)
    assert "commit fault" in " ".join(primary.__notes__)
    failure = json.loads((destination / "launcher-failure.json").read_bytes())
    assert failure["error"] == repr(primary)
    assert json.loads((destination / "launcher-status.json").read_bytes())["status"] == "starting"


def test_successful_collection_has_no_failure_override(m, monkeypatch, tmp_path):
    source, destination, calls = execution_fixture(m, monkeypatch, tmp_path)
    result = m.execute(source)
    assert result["status"] == "development_selection_complete"
    assert calls == ["commit", "commit"]
    assert not (destination / "launcher-failure.json").exists()

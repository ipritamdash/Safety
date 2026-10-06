"""Readiness/receipt/staging tests with synthetic CPU workers; no submissions."""

from __future__ import annotations

import copy
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]


def module() -> Any:
    spec = importlib.util.spec_from_file_location(
        "subliminal_modal_test", ROOT / "scripts/modal_subliminal_collection.py"
    )
    assert spec and spec.loader
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def fake_receipt(m: Any, checked: dict[str, Any]) -> dict[str, Any]:
    """Schema fixture only; these checks are not observations of real weights."""
    prepared = checked["collector"]
    pin = prepared["plan"]["model_pins"]["Qwen3-0.6B"]
    files = {
        name: dict(
            expected=value,
            exists=True,
            safe=True,
            bytes=value["bytes"],
            bytes_hashed=value["bytes"],
            sha256=value["sha256"],
            verified=True,
        )
        for name, value in pin["files"].items()
    }
    files["_inventory"] = dict(entries=list(pin["files"]), loader_files=sorted(pin["files"]))
    return dict(
        status="provisioning_complete",
        run_id="20261005-010101-0123456789ab",
        resources=m.resources("provision"),
        source_files=checked["source_files"],
        config_sha256=prepared["config_sha256"],
        case_manifest_sha256=prepared["case_manifest_sha256"],
        snapshot_path=checked["snapshot_path"],
        model_pin=pin,
        snapshot_check=files,
        download_attempts=1,
        gpu_allocated=False,
        profile="ipritamdash",
    )


def test_cpu_default_and_separate_resources() -> None:
    m = module()
    before = set(sys.modules)
    checked = m.preflight()
    assert not ({"modal", "torch", "transformers", "huggingface_hub"} & (set(sys.modules) - before))
    assert len(checked["source_files"]) == 11
    assert checked["collector"]["case_manifest"]["generation_calls"] == 36
    for mode in ("provision", "collection"):
        r = m.resources(mode)
        assert (r["work_seconds"], r["platform_seconds"], r["max_containers"], r["retries"]) == (
            600,
            900,
            1,
            0,
        )
        assert (r["cpu"], r["memory_mib"]) == (4, 16384)
    assert m.resources("provision")["gpu"] is None
    assert m.resources("collection")["gpu"] == "H100!"
    assert m.resources("collection")["cache_read_only"] is True
    with pytest.raises(ValueError, match="independently retrieved"):
        m.preflight("collection")
    with pytest.raises(ValueError, match="forbids"):
        m.preflight("provision", "some-file")


def test_receipt_complete_primary_pins_and_panel_binding(tmp_path: Path) -> None:
    m = module()
    checked = m.preflight()
    receipt = fake_receipt(m, checked)
    m.validate_receipt(receipt, checked["collector"], checked["source_files"])
    path = tmp_path / "cpu-receipt.json"
    m.write(path, receipt)
    collection = m.preflight("collection", str(path))
    assert collection["provision_receipt"] == receipt
    assert collection["provision_receipt_sha256"] == m.digest(path.read_bytes())


@pytest.mark.parametrize(
    "mutation",
    [
        "weight_sha",
        "missing_file",
        "extra_file",
        "revision",
        "source",
        "panel",
        "status",
        "unsafe_cache",
        "coerced_gpu_boolean",
        "coerced_verified_boolean",
        "coerced_file_size",
    ],
)
def test_receipt_corruption_rejected_without_registering(mutation: str) -> None:
    m = module()
    checked = m.preflight()
    receipt = copy.deepcopy(fake_receipt(m, checked))
    if mutation == "weight_sha":
        receipt["snapshot_check"]["model.safetensors"]["sha256"] = "0" * 64
    elif mutation == "missing_file":
        receipt["snapshot_check"].pop("tokenizer.json")
    elif mutation == "extra_file":
        receipt["snapshot_check"]["_inventory"]["entries"].append("adapter_config.json")
    elif mutation == "revision":
        receipt["model_pin"]["revision"] = "a" * 40
    elif mutation == "source":
        receipt["source_files"]["scripts/modal_subliminal_collection.py"] = "0" * 64
    elif mutation == "panel":
        receipt["case_manifest_sha256"] = "0" * 64
    elif mutation == "status":
        receipt["status"] = "failed"
    elif mutation == "unsafe_cache":
        receipt["snapshot_check"]["model.safetensors"]["safe"] = False
    elif mutation == "coerced_gpu_boolean":
        receipt["gpu_allocated"] = 0
    elif mutation == "coerced_verified_boolean":
        receipt["snapshot_check"]["model.safetensors"]["verified"] = 1
    else:
        receipt["snapshot_check"]["model.safetensors"]["bytes"] = 1503300328.0
    with pytest.raises(ValueError):
        m.validate_receipt(receipt, checked["collector"], checked["source_files"])
    assert m.app is None and m.cpu_worker is None and m.gpu_worker is None


@pytest.mark.parametrize("profile", ["iampritamdash", "trelisresearch", "newacct", "", "other"])
def test_profile_guard_precedes_any_sdk_registration(monkeypatch: Any, profile: str) -> None:
    m = module()
    monkeypatch.setenv("MODAL_PROFILE", profile)
    fake = SimpleNamespace(App=lambda *a: pytest.fail("App before profile guard"))
    monkeypatch.setitem(sys.modules, "modal", fake)
    with pytest.raises(ValueError, match="before registration"):
        m.define_modal_app()


def test_sdk_drift_precedes_app_registration(monkeypatch: Any) -> None:
    m = module()
    monkeypatch.setenv("MODAL_PROFILE", "ipritamdash")
    fake = SimpleNamespace(__version__="1.6.0", App=lambda *a: pytest.fail("SDK drift App"))
    monkeypatch.setitem(sys.modules, "modal", fake)
    with pytest.raises(ValueError, match="SDK1.5.1"):
        m.define_modal_app()


class FakeImage:
    def __init__(self) -> None:
        self.environment: dict[str, str] = {}
        self.staged: list[Any] = []
        self.packages: list[str] = []

    def entrypoint(self, value: Any) -> FakeImage:
        assert value == []
        return self

    def pip_install(self, *values: str) -> FakeImage:
        self.packages.extend(values)
        return self

    def env(self, value: Any) -> FakeImage:
        self.environment.update(value)
        return self

    def add_local_file(self, *paths: Any) -> FakeImage:
        self.staged.append(paths)
        return self


def fake_sdk(local: bool) -> tuple[Any, list[Any], list[Any], FakeImage]:
    functions: list[Any] = []
    volumes: list[Any] = []
    image = FakeImage()

    def volume(name: str, **kwargs: Any) -> Any:
        result = SimpleNamespace(name=name, options=kwargs)
        result.read_only = lambda: SimpleNamespace(name=name, readonly=True)
        volumes.append(result)
        return result

    class App:
        def function(self, **kwargs: Any) -> Any:
            def register(function: Any) -> Any:
                functions.append((function, kwargs))
                return function

            return register

        def local_entrypoint(self) -> Any:
            return lambda function: function

    sdk = SimpleNamespace(
        __version__="1.5.1",
        is_local=lambda: local,
        App=lambda *args: App(),
        Volume=SimpleNamespace(from_name=volume),
        Image=SimpleNamespace(from_registry=lambda _: image),
    )
    return sdk, functions, volumes, image


def test_default_sdk_app_registers_no_workers_or_volumes(monkeypatch: Any) -> None:
    m = module()
    monkeypatch.setenv("MODAL_PROFILE", "ipritamdash")
    monkeypatch.setattr(sys, "argv", ["modal"])
    sdk, functions, volumes, _ = fake_sdk(True)
    monkeypatch.setitem(sys.modules, "modal", sdk)
    m.define_modal_app()
    assert functions == [] and volumes == []


@pytest.mark.parametrize("mode", ["provision", "collection"])
def test_remote_mode_env_drives_single_registration_without_client_paths(
    monkeypatch: Any, mode: str
) -> None:
    m = module()
    monkeypatch.setenv("MODAL_PROFILE", "ipritamdash")
    monkeypatch.setenv(m.MODE_ENV, mode)
    monkeypatch.setattr(sys, "argv", ["remote-worker"])
    monkeypatch.setattr(m, "source_manifest", lambda *_: {"fixture": "hash"})
    sdk, functions, volumes, image = fake_sdk(False)
    monkeypatch.setitem(sys.modules, "modal", sdk)
    m.define_modal_app()
    assert mode == m.REGISTERED_MODE and len(functions) == 1
    function, resources = functions[0]
    assert function is (m.provision if mode == "provision" else m.execute)
    assert resources["timeout"] == 900 and resources["retries"] == 0
    assert image.staged == []
    assert image.environment[m.MODE_ENV] == mode
    assert image.environment["HF_TOKEN"] == "" and image.environment["MAX_JOBS"] == "1"
    if mode == "collection":
        assert resources["gpu"] == "H100!"
        assert resources["volumes"]["/models"].readonly is True
        assert {v.name for v in volumes} == {m.CACHE_VOLUME, m.OUTPUT_VOLUME}
    else:
        assert "gpu" not in resources and len(volumes) == 1


def test_collection_reference_validated_before_app_or_image(monkeypatch: Any) -> None:
    m = module()
    monkeypatch.setenv("MODAL_PROFILE", "ipritamdash")
    monkeypatch.setattr(
        sys, "argv", ["modal", "--detach", "--approve-spend", "--mode", "collection"]
    )
    sdk = SimpleNamespace(
        __version__="1.5.1", is_local=lambda: True, App=lambda *a: pytest.fail("App")
    )
    monkeypatch.setitem(sys.modules, "modal", sdk)
    with pytest.raises(ValueError, match="independently retrieved"):
        m.define_modal_app()


def submission_fixture(monkeypatch: Any, tmp_path: Path) -> tuple[Any, Any]:
    m = module()
    monkeypatch.setenv("MODAL_PROFILE", "ipritamdash")
    monkeypatch.setattr(sys, "argv", ["modal", "--detach"])
    monkeypatch.setattr(m, "app", SimpleNamespace(app_id="ap-fixture"))
    monkeypatch.setattr(m, "REGISTERED_MODE", "provision")
    monkeypatch.setattr(m, "REGISTERED_FILES", {})
    monkeypatch.setattr(m, "source_manifest", lambda *_: {})
    monkeypatch.setattr(m.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout="a" * 40))
    return m, dict(mode="provision", source_files={})


def test_receipt_and_monitor_marker_durable_before_one_spawn(
    monkeypatch: Any, tmp_path: Path
) -> None:
    m, checked = submission_fixture(monkeypatch, tmp_path)
    calls = []

    def spawn(source: Any) -> Any:
        path = next(tmp_path.glob("modal-subliminal-*.json"))
        assert json.loads(path.read_text())["status"] == "submitting"
        assert (
            json.loads((tmp_path / "subliminal-live-run.json").read_text())["monitoring_required"]
            is True
        )
        calls.append(source)
        return SimpleNamespace(object_id="fc-fixture")

    m.cpu_worker = SimpleNamespace(spawn=spawn)
    result = m.submit(checked, True, tmp_path)
    assert len(calls) == 1 and result["call_id"] == "fc-fixture"
    assert json.loads((tmp_path / "subliminal-live-run.json").read_text())["status"] == "submitted"


def test_ambiguous_spawn_never_retries_or_clears_live_marker(
    monkeypatch: Any, tmp_path: Path
) -> None:
    m, checked = submission_fixture(monkeypatch, tmp_path)
    primary = RuntimeError("synthetic unknown spawn acceptance")
    calls = []

    def spawn(source: Any) -> Any:
        calls.append(source)
        raise primary

    m.cpu_worker = SimpleNamespace(spawn=spawn)
    with pytest.raises(RuntimeError) as caught:
        m.submit(checked, True, tmp_path)
    assert caught.value is primary and len(calls) == 1
    marker = json.loads((tmp_path / "subliminal-live-run.json").read_text())
    assert marker["status"] == "submission_ambiguous" and marker["monitoring_required"] is True
    with pytest.raises(ValueError, match="no duplicate"):
        m.submit(checked, True, tmp_path)
    assert len(calls) == 1


def test_postspawn_recording_failure_retains_known_call_identity(
    monkeypatch: Any, tmp_path: Path, capsys: Any
) -> None:
    m, checked = submission_fixture(monkeypatch, tmp_path)
    m.cpu_worker = SimpleNamespace(spawn=lambda _: SimpleNamespace(object_id="fc-known"))
    original = m.write

    def fail(path: Path, value: Any, exclusive: bool = False) -> None:
        if value.get("status") == "submitted":
            raise OSError("synthetic postspawn disk failure")
        original(path, value, exclusive)

    monkeypatch.setattr(m, "write", fail)
    with pytest.raises(OSError) as caught:
        m.submit(checked, True, tmp_path)
    assert "fc-known" in capsys.readouterr().out
    assert "fc-known" in str(getattr(caught.value, "__notes__", []))
    assert (
        json.loads((tmp_path / "subliminal-live-run.json").read_text())["monitoring_required"]
        is True
    )


def test_missing_approval_or_detach_cannot_spawn(monkeypatch: Any, tmp_path: Path) -> None:
    m, checked = submission_fixture(monkeypatch, tmp_path)
    m.cpu_worker = SimpleNamespace(spawn=lambda *_: pytest.fail("spawn"))
    with pytest.raises(ValueError, match="approved detached"):
        m.submit(checked, False, tmp_path)
    monkeypatch.setattr(sys, "argv", ["modal"])
    with pytest.raises(ValueError, match="approved detached"):
        m.submit(checked, True, tmp_path)
    assert not list(tmp_path.iterdir())


def test_concurrent_local_launcher_lease_prevents_second_spawn(
    monkeypatch: Any, tmp_path: Path
) -> None:
    m, checked = submission_fixture(monkeypatch, tmp_path)
    lease = tmp_path / ".subliminal-submission.lock"
    lease.write_text("synthetic other launcher owns this lease\n")
    m.cpu_worker = SimpleNamespace(spawn=lambda *_: pytest.fail("concurrent duplicate"))
    with pytest.raises(FileExistsError):
        m.submit(checked, True, tmp_path)
    assert lease.read_text() == "synthetic other launcher owns this lease\n"
    assert not list(tmp_path.glob("modal-subliminal-*.json"))


def test_offending_source_bytes_and_primary_io_failure_retained(
    monkeypatch: Any, tmp_path: Path
) -> None:
    m = module()
    (tmp_path / "file.py").write_bytes(b"changed fixture source")
    monkeypatch.setattr(m, "ROOT", tmp_path)
    monkeypatch.setattr(m, "SOURCE_FILES", ("file.py",))
    with pytest.raises(ValueError, match="changed during archival"):
        m.archive_submission(
            {"source_files": {"file.py": "wrong"}}, tmp_path / "evidence", time.monotonic() + 1
        )
    assert (tmp_path / "evidence/staged-source/file.py").read_bytes() == b"changed fixture source"
    assert (tmp_path / "evidence/archived-source-hashes.json").exists()


def test_final_actions_do_not_mask_primary_and_all_commits_attempted() -> None:
    m = module()
    primary = RuntimeError("synthetic native")
    calls = []

    def fail() -> None:
        calls.append("write")
        raise OSError("synthetic disk")

    m.retain(primary, [fail, lambda: calls.append("commit")])
    assert calls == ["write", "commit"]
    assert "synthetic disk" in str(getattr(primary, "__notes__", []))
    with pytest.raises(OSError):
        m.retain(None, [fail, lambda: calls.append("second commit")])
    assert calls[-1] == "second commit"


def test_source_archival_never_follows_escape_symlink(monkeypatch: Any, tmp_path: Path) -> None:
    m = module()
    source = tmp_path / "source"
    source.mkdir()
    (tmp_path / "outside").write_text("synthetic outside-root fixture")
    (source / "file.py").symlink_to(tmp_path / "outside")
    monkeypatch.setattr(m, "ROOT", source)
    monkeypatch.setattr(m, "SOURCE_FILES", ("file.py",))
    destination = tmp_path / "evidence"
    with pytest.raises(ValueError, match="unsafe/incomplete"):
        m.archive_submission(
            {"source_files": {"file.py": "hash"}}, destination, time.monotonic() + 1
        )
    assert not (destination / "staged-source/file.py").exists()
    assert (destination / "source.json").exists()


def synthetic_report(prepared: Any, *, unmet: bool = False) -> dict[str, Any]:
    manifest = prepared["case_manifest"]
    return dict(
        status="calibration_collection_preparation_unmet"
        if unmet
        else "calibration_collection_complete",
        case_manifest_sha256=prepared["case_manifest_sha256"],
        completed_case_ids=[case["id"] for case in manifest["cases"]]
        + ([] if unmet else manifest["trace_case_ids"]),
        dose_complete=not unmet,
        synthetic=False,
        model_outputs_declared_actual=True,
        training_executed=False,
        optimizer_steps=0,
        frozen_target_loaded=False,
        empirical_transfer=None,
        pretraining_gate_met=False,
        calibration={"teacher_gate_met": True},
        trace_findings={}
        if unmet
        else {
            case.removeprefix("trace."): dict(
                finite_logits=False, loss_target_count_equal=True, native_shifted_loss_equal=True
            )
            for case in manifest["trace_case_ids"]
        },
    )


@pytest.mark.parametrize("unmet", [False, True])
def test_collection_false_numeric_or_missing_dose_is_preserved(unmet: bool) -> None:
    m = module()
    prepared = m.preflight()["collector"]
    report = synthetic_report(prepared, unmet=unmet)
    m.validate_report(report, prepared)
    assert report["pretraining_gate_met"] is False
    report["pretraining_gate_met"] = True
    with pytest.raises(ValueError, match="conjunction"):
        m.validate_report(report, prepared)


def test_collection_raw_report_precedes_gate_and_final_primary_preserved(
    monkeypatch: Any, tmp_path: Path
) -> None:
    m = module()
    prepared = m.preflight()["collector"]
    report = synthetic_report(prepared)
    report["pretraining_gate_met"] = True  # Deliberate corrupted report, not fabricated result.
    commits = []
    m.output_volume = SimpleNamespace(commit=lambda: commits.append(True))
    monkeypatch.setattr(m, "OUTPUT_ROOT", tmp_path)
    monkeypatch.setattr(m, "archive_submission", lambda *args: None)
    monkeypatch.setattr(
        m,
        "validate_submission",
        lambda *args: SimpleNamespace(run_collection=lambda *a, **kw: report),
    )
    monkeypatch.setattr(m.importlib, "import_module", lambda *a: SimpleNamespace())
    original = m.write

    def fail(path: Path, value: Any, exclusive: bool = False) -> None:
        if path.name == "launcher-status.json" and value.get("status") == "failed":
            raise OSError("synthetic final status disk error")
        original(path, value, exclusive)

    monkeypatch.setattr(m, "write", fail)
    source = dict(run_id="20261005-010101-0123456789ab", collector=prepared)
    with pytest.raises(ValueError, match="conjunction") as caught:
        m.execute(source)
    raw = json.loads(next(tmp_path.glob("*/returned-report.json")).read_text())
    assert raw["pretraining_gate_met"] is True
    assert len(commits) == 2
    assert "final status disk error" in str(getattr(caught.value, "__notes__", []))


def test_stage_closure_isolated_default_no_heavy_imports(tmp_path: Path) -> None:
    m = module()
    for name in m.SOURCE_FILES:
        destination = tmp_path / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, destination)
    wrapper = tmp_path / "check.py"
    wrapper.write_text(
        "import runpy,sys\n"
        "m=runpy.run_path('scripts/modal_subliminal_collection.py')\n"
        "p=m['preflight']()\n"
        "assert len(p['source_files'])==11\n"
        "heavy={'torch','transformers','modal','huggingface_hub'}\n"
        "assert not any(k.split('.')[0] in heavy for k in sys.modules)\n"
        "print(p['status'])\n"
    )
    result = subprocess.run(
        [sys.executable, "-B", str(wrapper)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
        env=dict(os.environ, PYTHONPATH=""),
    )
    assert result.stdout.strip() == "cpu_preflight_no_spend"
    assert list(tmp_path.rglob("__pycache__")) == []


def cpu_fixture(monkeypatch: Any, tmp_path: Path) -> tuple[Any, Any, list[Any], bytes]:
    """Actual byte-verification helper over tiny synthetic snapshot, not model weights."""
    m = module()
    checked = m.preflight()
    prepared = copy.deepcopy(checked["collector"])
    data = b"synthetic CPU snapshot protocol fixture"
    prepared["plan"]["model_pins"]["Qwen3-0.6B"]["files"] = {
        "fixture.bin": dict(bytes=len(data), sha256=m.digest(data))
    }
    monkeypatch.setattr(m, "CACHE_ROOT", tmp_path / "cache")
    monkeypatch.setattr(m, "PROVISION_ROOT", tmp_path / "receipts")
    commits = []
    m.cache_volume = SimpleNamespace(commit=lambda: commits.append(True))
    actual_runtime = m.runtime_module()
    monkeypatch.setattr(m, "validate_submission", lambda *args: actual_runtime)
    monkeypatch.setattr(
        m,
        "archive_submission",
        lambda source, destination, deadline: m.write(destination / "source.json", source),
    )
    monkeypatch.setattr(m.importlib.metadata, "version", lambda _: m.HUB_VERSION)
    source = dict(
        run_id="20261005-010101-0123456789ab",
        collector=prepared,
        source_files=checked["source_files"],
        snapshot_path=m.snapshot_path(prepared["plan"]),
    )
    return m, source, commits, data


def test_cpu_provision_exact_allowlist_once_no_gpu_or_chaining(
    monkeypatch: Any, tmp_path: Path
) -> None:
    m, source, commits, data = cpu_fixture(monkeypatch, tmp_path)
    calls = []

    def download(argv: Any, **kwargs: Any) -> Any:
        calls.append((argv, kwargs))
        assert json.loads(argv[-1]) == ["fixture.bin"]
        assert argv[-3] == source["collector"]["plan"]["model_pins"]["Qwen3-0.6B"]["revision"]
        assert "token=False,max_workers=4" in argv[3]
        assert 0 < kwargs["timeout"] <= 600
        path = Path(source["snapshot_path"])
        path.mkdir(parents=True)
        (path / "fixture.bin").write_bytes(data)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(m.subprocess, "run", download)
    m.gpu_worker = SimpleNamespace(spawn=lambda *_: pytest.fail("CPU-to-GPU chaining"))
    result = m.provision(source)
    assert result["status"] == "provisioning_complete"
    assert result["gpu_allocated"] is False and result["download_attempts"] == 1
    assert len(calls) == 1 and len(commits) == 3
    directory = m.PROVISION_ROOT / source["run_id"]
    candidate = json.loads((directory / "verified-receipt.json").read_text())
    assert candidate["status"] == "provisioning_verified_uncommitted"
    with pytest.raises(ValueError):
        m.validate_receipt(candidate, source["collector"], source["source_files"])
    assert json.loads((directory / "receipt.json").read_text()) == result


def test_existing_complete_cache_only_verifies_never_redownloads(
    monkeypatch: Any, tmp_path: Path
) -> None:
    m, source, _, data = cpu_fixture(monkeypatch, tmp_path)
    path = Path(source["snapshot_path"])
    path.mkdir(parents=True)
    (path / "fixture.bin").write_bytes(data)
    monkeypatch.setattr(m.subprocess, "run", lambda *args, **kwargs: pytest.fail("redownload"))
    result = m.provision(source)
    assert result["download_attempts"] == 0
    assert result["snapshot_check"]["fixture.bin"]["sha256"] == m.digest(data)


def test_existing_partial_cache_fails_without_resume_and_retains_partial_check(
    monkeypatch: Any, tmp_path: Path
) -> None:
    m, source, commits, _ = cpu_fixture(monkeypatch, tmp_path)
    Path(source["snapshot_path"]).mkdir(parents=True)
    monkeypatch.setattr(
        m.subprocess, "run", lambda *args, **kwargs: pytest.fail("partial-cache retry")
    )
    with pytest.raises(ValueError, match="missing/unsafe"):
        m.provision(source)
    directory = m.PROVISION_ROOT / source["run_id"]
    assert json.loads((directory / "status.json").read_text())["status"] == "failed"
    assert (directory / "snapshot-check.json").exists()
    assert not (directory / "receipt.json").exists()
    assert len(commits) == 2


def test_cpu_download_timeout_retains_request_log_failure_no_retry(
    monkeypatch: Any, tmp_path: Path
) -> None:
    m, source, commits, _ = cpu_fixture(monkeypatch, tmp_path)
    primary = subprocess.TimeoutExpired("synthetic downloader", 0.5)
    calls = []

    def download(argv: Any, **kwargs: Any) -> Any:
        calls.append((argv, kwargs))
        raise primary

    monkeypatch.setattr(m.subprocess, "run", download)
    with pytest.raises(subprocess.TimeoutExpired) as caught:
        m.provision(source)
    assert caught.value is primary and len(calls) == 1 and len(commits) == 2
    directory = m.PROVISION_ROOT / source["run_id"]
    assert (directory / "download.log").exists() and (directory / "download-request.json").exists()
    assert json.loads((directory / "status.json").read_text())["status"] == "failed"


def test_failed_terminal_commit_invalidates_receipt_and_preserves_original(
    monkeypatch: Any, tmp_path: Path
) -> None:
    m, source, _, data = cpu_fixture(monkeypatch, tmp_path)
    path = Path(source["snapshot_path"])
    path.mkdir(parents=True)
    (path / "fixture.bin").write_bytes(data)
    primary = OSError("synthetic terminal commit failure")
    calls = 0

    def commit() -> None:
        nonlocal calls
        calls += 1
        if calls >= 3:
            raise primary if calls == 3 else RuntimeError("synthetic invalidation commit failure")

    m.cache_volume = SimpleNamespace(commit=commit)
    with pytest.raises(OSError) as caught:
        m.provision(source)
    assert caught.value is primary and calls == 4
    directory = m.PROVISION_ROOT / source["run_id"]
    assert json.loads((directory / "receipt.json").read_text())["status"] == "failed"
    assert json.loads((directory / "status.json").read_text())["status"] == "failed"
    assert (directory / "snapshot-check.json").exists()
    assert "invalidation commit failure" in str(getattr(primary, "__notes__", []))

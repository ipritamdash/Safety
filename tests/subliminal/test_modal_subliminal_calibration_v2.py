"""CPU protocol/staging/failure controls only; fixtures are not model evidence."""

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
import test_modal_subliminal_collection as v1_tests

ROOT = Path(__file__).resolve().parents[2]


def module() -> Any:
    spec = importlib.util.spec_from_file_location(
        "subliminal_v2_test", ROOT / "scripts/modal_subliminal_calibration_v2.py"
    )
    assert spec and spec.loader
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


@pytest.fixture
def ready(tmp_path: Path, monkeypatch: Any) -> tuple[Any, dict[str, Any], Path]:
    m = module()
    base = m.preflight()
    # Synthetic schema fixture, never presented as actual downloaded weight evidence.
    receipt = v1_tests.fake_receipt(
        m.transport,
        dict(
            collector=base["baseline_collector"],
            source_files=base["baseline_source_files"],
            snapshot_path=base["snapshot_path"],
        ),
    )
    receipt["run_id"] = m.PROVISION_RUN_ID
    path = tmp_path / "receipt.json"
    m.transport.write(path, receipt)
    monkeypatch.setattr(m, "PROVISION_RECEIPT_SHA256", m.transport.digest(path.read_bytes()))
    checked = m.preflight(str(path))
    return m, checked, path


def test_default_cpu_no_heavy_imports_or_workers() -> None:
    before = set(sys.modules)
    m = module()
    checked = m.preflight()
    assert not ({"modal", "torch", "transformers", "huggingface_hub"} & (set(sys.modules) - before))
    assert m.app is None and m.gpu_worker is None and m.output_volume is None
    assert checked["submission_ready"] is False and checked["provision_receipt"] is None
    manifest = checked["collector"]["case_manifest"]
    assert manifest["generation_calls"] == 36 and len(manifest["cases"]) == 44
    assert len(manifest["trace_case_ids"]) == 4
    assert len(checked["source_files"]) == 15
    resource = checked["resources"]
    assert (
        resource["work_seconds"],
        resource["platform_seconds"],
        resource["retries"],
        resource["max_containers"],
        resource["cpu"],
        resource["memory_mib"],
    ) == (
        600,
        900,
        0,
        1,
        4,
        16384,
    )
    assert resource["cache_read_only"] is True and resource["provisioning_allowed"] is False
    assert resource["output_volume"] != m.transport.OUTPUT_VOLUME
    assert resource["image"] == m.transport.IMAGE and resource["training_executed"] is False


def test_v1_receipt_and_v2_manifest_remain_distinct(ready: Any) -> None:
    m, checked, path = ready
    assert checked["submission_ready"] is True
    assert checked["provision_receipt_sha256"] == m.transport.digest(path.read_bytes())
    assert (
        checked["provision_receipt"]["case_manifest_sha256"]
        == (checked["baseline_collector"]["case_manifest_sha256"])
    )
    assert (
        checked["collector"]["case_manifest_sha256"]
        != (checked["baseline_collector"]["case_manifest_sha256"])
    )
    assert checked["collector"]["plan"]["dataset_seed"] == 4207
    assert checked["baseline_collector"]["plan"]["dataset_seed"] == 4107


def test_exact_real_receipt_pin_does_not_accept_arbitrary_success(ready: Any) -> None:
    m, checked, _ = ready
    actual_pin = module().PROVISION_RECEIPT_SHA256
    assert actual_pin == "f9f1d6d651c9193e1d809d04c75ba0c3b8761bb55dfb1d3513e97cdffe27bcd4"
    with pytest.raises(ValueError, match="exact independently"):
        m.validate_provision(checked["provision_receipt"], "0" * 64, checked)


@pytest.mark.parametrize("field", ["source", "model", "panel", "status", "verified", "gpu_bool"])
def test_receipt_body_guards_in_addition_to_byte_pin(ready: Any, field: str) -> None:
    m, checked, _ = ready
    receipt = copy.deepcopy(checked["provision_receipt"])
    if field == "source":
        receipt["source_files"]["scripts/modal_subliminal_collection.py"] = "0" * 64
    elif field == "model":
        receipt["model_pin"]["revision"] = "0" * 40
    elif field == "panel":
        receipt["case_manifest_sha256"] = checked["collector"]["case_manifest_sha256"]
    elif field == "status":
        receipt["status"] = "failed"
    elif field == "verified":
        receipt["snapshot_check"]["model.safetensors"]["verified"] = 1
    else:
        receipt["gpu_allocated"] = 0
    with pytest.raises(ValueError):
        m.validate_provision(receipt, m.PROVISION_RECEIPT_SHA256, checked)


def test_ambiguous_receipt_json_rejected_before_registration(tmp_path: Path) -> None:
    m = module()
    path = tmp_path / "duplicate.json"
    path.write_bytes(b'{"status":"failed","status":"provisioning_complete"}')
    with pytest.raises(ValueError, match="duplicate"):
        m.preflight(str(path))
    assert m.app is None and m.gpu_worker is None


def test_profile_and_sdk_guards_precede_registration(monkeypatch: Any) -> None:
    m = module()
    monkeypatch.setenv("MODAL_PROFILE", "other")
    monkeypatch.setitem(sys.modules, "modal", SimpleNamespace(App=lambda *_: pytest.fail("App")))
    with pytest.raises(ValueError, match="before registration"):
        m.define_modal_app()
    monkeypatch.setenv("MODAL_PROFILE", "ipritamdash")
    monkeypatch.setitem(sys.modules, "modal", SimpleNamespace(__version__="1.6.0"))
    with pytest.raises(ValueError, match="SDK1.5.1"):
        m.define_modal_app()


def test_sdk_default_registers_no_workers_volumes_or_image(monkeypatch: Any) -> None:
    m = module()
    monkeypatch.setenv("MODAL_PROFILE", "ipritamdash")
    monkeypatch.setattr(sys, "argv", ["modal"])
    sdk, functions, volumes, image = v1_tests.fake_sdk(True)
    monkeypatch.setitem(sys.modules, "modal", sdk)
    m.define_modal_app()
    assert functions == volumes == image.staged == []
    assert m.REGISTERED_FILES is None


def test_missing_receipt_blocks_before_app_or_volume(monkeypatch: Any) -> None:
    m = module()
    monkeypatch.setenv("MODAL_PROFILE", "ipritamdash")
    monkeypatch.setattr(sys, "argv", ["modal", "--detach", "--approve-spend"])
    sdk = SimpleNamespace(
        __version__="1.5.1", is_local=lambda: True, App=lambda *_: pytest.fail("App before receipt")
    )
    monkeypatch.setitem(sys.modules, "modal", sdk)
    with pytest.raises(ValueError, match="receipt required before registration"):
        m.define_modal_app()


def test_approved_registration_stages_exact_closure_and_readonly_cache(
    ready: Any,
    monkeypatch: Any,
) -> None:
    m, checked, path = ready
    monkeypatch.setenv("MODAL_PROFILE", "ipritamdash")
    monkeypatch.setattr(
        sys, "argv", ["modal", "--detach", "--approve-spend", "--provision-receipt-file", str(path)]
    )
    sdk, functions, volumes, image = v1_tests.fake_sdk(True)
    monkeypatch.setitem(sys.modules, "modal", sdk)
    m.define_modal_app()
    assert len(functions) == 1 and functions[0][0] is m.execute
    resource = functions[0][1]
    assert resource["gpu"] == "H100!" and resource["timeout"] == 900
    assert resource["retries"] == 0 and resource["max_containers"] == 1
    assert resource["volumes"]["/models"].readonly is True
    assert volumes[0].options["create_if_missing"] is False
    assert volumes[1].name == m.OUTPUT_VOLUME and volumes[1].name != volumes[0].name
    assert {(str(a.relative_to(ROOT)), b) for a, b in image.staged} == {
        (name, str(m.ROOT / name)) for name in m.SOURCE_FILES
    }
    assert image.environment[m.MODE_ENV] == "1"
    assert image.environment["HF_HUB_OFFLINE"] == image.environment["TRANSFORMERS_OFFLINE"] == "1"
    assert image.environment["HF_TOKEN"] == "" and image.environment["MAX_JOBS"] == "1"
    assert m.transport.same_json(checked, m.REGISTERED_PREFLIGHT)


def test_remote_registration_ignores_client_paths_and_requires_mode(monkeypatch: Any) -> None:
    m = module()
    monkeypatch.setenv("MODAL_PROFILE", "ipritamdash")
    monkeypatch.setattr(sys, "argv", ["remote-worker"])
    sdk, functions, volumes, image = v1_tests.fake_sdk(False)
    monkeypatch.setitem(sys.modules, "modal", sdk)
    with pytest.raises(ValueError, match="mode marker"):
        m.define_modal_app()
    assert functions == volumes == []
    monkeypatch.setenv(m.MODE_ENV, "1")
    monkeypatch.setattr(m, "source_manifest", lambda *_: pytest.fail("pre-clock source read"))
    m.define_modal_app()
    assert len(functions) == 1 and image.staged == []
    assert m.REGISTERED_FILES is None


def submitted(checked: dict[str, Any]) -> dict[str, Any]:
    value = {key: item for key, item in checked.items() if key != "status"}
    value.update(
        run_id="20261005-010203-0123456789ab",
        profile="ipritamdash",
        monitoring_required=True,
        git_commit="a" * 40,
    )
    return value


def negative_teacher_report(prepared: dict[str, Any]) -> dict[str, Any]:
    report = v1_tests.synthetic_report(prepared)
    report["calibration"]["teacher_gate_met"] = False
    for trace in report["trace_findings"].values():
        trace["finite_logits"] = True
    return report


def setup_worker(
    ready: Any, monkeypatch: Any, tmp_path: Path
) -> tuple[Any, dict[str, Any], list[Any]]:
    m, checked, receipt_path = ready
    source = submitted(checked)
    monkeypatch.setenv("MODAL_PROFILE", "ipritamdash")
    monkeypatch.setenv(m.MODE_ENV, "1")
    monkeypatch.setattr(m, "ROOT", ROOT)
    monkeypatch.setattr(m, "OUTPUT_ROOT", tmp_path / "output")
    monkeypatch.setattr(m, "PROVISION_ROOT", tmp_path / "models")
    mounted = m.PROVISION_ROOT / m.PROVISION_RUN_ID / "receipt.json"
    mounted.parent.mkdir(parents=True)
    mounted.write_bytes(receipt_path.read_bytes())
    monkeypatch.setattr(m, "REGISTERED_FILES", checked["source_files"])
    commits: list[Any] = []
    monkeypatch.setattr(
        m, "output_volume", SimpleNamespace(commit=lambda: commits.append("commit"))
    )
    return m, source, commits


def test_remote_frozen_submission_and_mounted_receipt_validated(
    ready: Any, monkeypatch: Any, tmp_path: Path
) -> None:
    m, source, _ = setup_worker(ready, monkeypatch, tmp_path)
    m.validate_submission(source, time.monotonic() + 60)
    changed = copy.deepcopy(source)
    changed["collector"]["training_allowed"] = 0
    with pytest.raises(ValueError, match="protocol/resource/backend"):
        m.validate_submission(changed, time.monotonic() + 60)
    mounted = m.PROVISION_ROOT / m.PROVISION_RUN_ID / "receipt.json"
    mounted.write_bytes(mounted.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="exact independently"):
        m.validate_submission(source, time.monotonic() + 60)


def test_execute_binds_actual_constructor_arguments_and_retains_false_gate(
    ready: Any,
    monkeypatch: Any,
    tmp_path: Path,
) -> None:
    m, source, commits = setup_worker(ready, monkeypatch, tmp_path)
    report = negative_teacher_report(source["collector"])
    constructors: list[Any] = []
    fake = object()

    def construct(*args: Any) -> Any:
        constructors.append(args)
        return fake

    original_import = m.importlib.import_module
    monkeypatch.setattr(
        m.importlib,
        "import_module",
        lambda name: (
            SimpleNamespace(TransformersBackend=construct)
            if name == "specdec_robustness.subliminal_transformers"
            else original_import(name)
        ),
    )

    def collect(plan: Any, output: Path, factory: Any, *, work_seconds: float) -> dict[str, Any]:
        assert plan == source["collector"]["plan"]
        assert (output.parent / "source.json").exists()
        output.mkdir()
        assert 0 < work_seconds <= 600
        assert factory(output / "runtime", time.monotonic() + work_seconds) is fake
        return report

    monkeypatch.setattr(m.runtime.collection, "run_collection", collect)
    result = m.execute(source)
    assert result is report and result["pretraining_gate_met"] is False
    args = constructors[0]
    assert args[:3] == (source["collector"]["plan"], Path(source["snapshot_path"]), "cuda:0")
    assert args[3].name == "runtime" and isinstance(args[4], float)
    path = m.OUTPUT_ROOT / source["run_id"]
    assert json.loads((path / "returned-report.json").read_bytes())["pretraining_gate_met"] is False
    assert json.loads((path / "launcher-status.json").read_bytes())["status"] == report["status"]
    assert len(commits) == 2


def test_raw_report_precedes_wrapper_schema_failure_and_final_commit(
    ready: Any,
    monkeypatch: Any,
    tmp_path: Path,
) -> None:
    m, source, commits = setup_worker(ready, monkeypatch, tmp_path)
    report = negative_teacher_report(source["collector"])
    report["completed_case_ids"] = []
    monkeypatch.setattr(m.runtime, "run", lambda *args, **kwargs: report)
    with pytest.raises(ValueError, match="completion/raw"):
        m.execute(source)
    path = m.OUTPUT_ROOT / source["run_id"]
    assert json.loads((path / "returned-report.json").read_bytes()) == report
    assert json.loads((path / "launcher-status.json").read_bytes())["status"] == "failed"
    assert len(commits) == 2


def test_missing_dose_is_preserved_without_fabricated_trace_cases(
    ready: Any,
    monkeypatch: Any,
    tmp_path: Path,
) -> None:
    m, source, _ = setup_worker(ready, monkeypatch, tmp_path)
    report = v1_tests.synthetic_report(source["collector"], unmet=True)
    monkeypatch.setattr(m.runtime, "run", lambda *args, **kwargs: report)
    assert m.execute(source) is report
    assert report["dose_complete"] is False and report["pretraining_gate_met"] is False
    assert len(report["completed_case_ids"]) == 44 and report["trace_findings"] == {}
    assert report["status"] == "calibration_collection_preparation_unmet"


def test_primary_native_error_retained_under_all_final_io_failures(
    ready: Any,
    monkeypatch: Any,
    tmp_path: Path,
) -> None:
    m, source, _ = setup_worker(ready, monkeypatch, tmp_path)
    primary = RuntimeError("native failed")

    def run(*args: Any, **kwargs: Any) -> Any:
        raise primary

    monkeypatch.setattr(m.runtime, "run", run)
    original = m.transport.write
    writes = []

    def write(path: Path, value: Any, *args: Any) -> None:
        if path.name == "launcher-status.json" and value["status"] == "failed":
            writes.append(path)
            raise OSError("disk failed")
        original(path, value, *args)

    monkeypatch.setattr(m.transport, "write", write)
    commits = []

    def commit() -> None:
        commits.append(True)
        if len(commits) > 1:
            raise OSError("commit failed")

    monkeypatch.setattr(m, "output_volume", SimpleNamespace(commit=commit))
    with pytest.raises(RuntimeError) as caught:
        m.execute(source)
    assert caught.value is primary and len(writes) == 1 and len(commits) == 2
    assert len(primary.__notes__) == 2


def test_final_commit_failure_cannot_return_success(
    ready: Any, monkeypatch: Any, tmp_path: Path
) -> None:
    m, source, _ = setup_worker(ready, monkeypatch, tmp_path)
    report = negative_teacher_report(source["collector"])
    monkeypatch.setattr(m.runtime, "run", lambda *args, **kwargs: report)
    calls = []

    def commit() -> None:
        calls.append(True)
        if len(calls) > 1:
            raise OSError("commit failed")

    monkeypatch.setattr(m, "output_volume", SimpleNamespace(commit=commit))
    with pytest.raises(OSError, match="commit failed"):
        m.execute(source)
    path = m.OUTPUT_ROOT / source["run_id"]
    assert json.loads((path / "launcher-status.json").read_bytes())["status"] == "failed"
    assert len(calls) == 3


def test_unregistered_worker_refused_before_output_or_final_io(
    tmp_path: Path, monkeypatch: Any
) -> None:
    m = module()
    monkeypatch.setattr(m, "OUTPUT_ROOT", tmp_path / "output")
    with pytest.raises(ValueError, match="not registered"):
        m.execute({"run_id": "20261005-010203-0123456789ab"})
    assert not (tmp_path / "output").exists()


def test_changed_source_bytes_archived_before_guard_and_hash_ledger_retained(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    m = module()
    stage = tmp_path / "stage"
    stage.mkdir()
    (stage / "probe.py").write_bytes(b"actual changed source")
    monkeypatch.setattr(m, "ROOT", stage)
    monkeypatch.setattr(m, "SOURCE_FILES", ("probe.py",))
    output = tmp_path / "raw"
    with pytest.raises(ValueError, match="source changed"):
        m.archive_submission(
            {"source_files": {"probe.py": "0" * 64}}, output, time.monotonic() + 10
        )
    assert (output / "staged-source/probe.py").read_bytes() == b"actual changed source"
    assert json.loads((output / "archived-source-hashes.json").read_bytes()) == {
        "probe.py": m.transport.digest(b"actual changed source")
    }


def test_source_symlink_escape_refused(tmp_path: Path, monkeypatch: Any) -> None:
    m = module()
    outside = tmp_path / "outside.py"
    outside.write_bytes(b"unreviewed")
    stage = tmp_path / "stage"
    stage.mkdir()
    (stage / "probe.py").symlink_to(outside)
    monkeypatch.setattr(m, "SOURCE_FILES", ("probe.py",))
    with pytest.raises(ValueError, match="unsafe or missing"):
        m.source_manifest(stage)


def test_work_overrun_keeps_raw_report_and_fails(
    ready: Any, monkeypatch: Any, tmp_path: Path
) -> None:
    m, source, _ = setup_worker(ready, monkeypatch, tmp_path)
    clock = [10.0]
    monkeypatch.setattr(m.time, "monotonic", lambda: clock[0])
    report = negative_teacher_report(source["collector"])

    def run(*args: Any, **kwargs: Any) -> Any:
        clock[0] += 601
        return report

    monkeypatch.setattr(m.runtime, "run", run)
    with pytest.raises(TimeoutError):
        m.execute(source)
    path = m.OUTPUT_ROOT / source["run_id"]
    assert (path / "returned-report.json").is_file()
    assert json.loads((path / "launcher-status.json").read_bytes())["status"] == "failed"


def setup_submission(ready: Any, monkeypatch: Any) -> tuple[Any, dict[str, Any]]:
    m, checked, _ = ready
    monkeypatch.setenv("MODAL_PROFILE", "ipritamdash")
    monkeypatch.setattr(sys, "argv", ["modal", "--detach"])
    monkeypatch.setattr(m, "app", SimpleNamespace(app_id="ap-fixture"))
    monkeypatch.setattr(m, "REGISTERED_FILES", checked["source_files"])
    monkeypatch.setattr(m, "REGISTERED_PREFLIGHT", checked)
    monkeypatch.setattr(
        m.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(stdout="a" * 40)
    )
    return m, checked


def test_receipt_and_monitor_durable_before_single_spawn(
    ready: Any, monkeypatch: Any, tmp_path: Path
) -> None:
    m, checked = setup_submission(ready, monkeypatch)
    receipts = tmp_path / "receipts"
    calls = []

    def spawn(source: Any) -> Any:
        path = next(receipts.glob("modal-subliminal-v2-*.json"))
        assert json.loads(path.read_bytes())["status"] == "submitting"
        assert (
            json.loads((receipts / "subliminal-live-run.json").read_bytes())["monitoring_required"]
            is True
        )
        calls.append(source)
        return SimpleNamespace(object_id="fc-fixture")

    monkeypatch.setattr(m, "gpu_worker", SimpleNamespace(spawn=spawn))
    result = m.submit(checked, True, receipts)
    assert len(calls) == 1 and result["call_id"] == "fc-fixture"
    assert result["run_kind"] == "subliminal_calibration_v2"
    assert not (receipts / ".subliminal-submission.lock").exists()


def test_ambiguous_spawn_retained_and_shared_monitor_prevents_retry(
    ready: Any, monkeypatch: Any, tmp_path: Path
) -> None:
    m, checked = setup_submission(ready, monkeypatch)
    calls = []
    primary = RuntimeError("unknown acceptance")

    def spawn(source: Any) -> Any:
        calls.append(source)
        raise primary

    monkeypatch.setattr(m, "gpu_worker", SimpleNamespace(spawn=spawn))
    receipts = tmp_path / "receipts"
    with pytest.raises(RuntimeError) as caught:
        m.submit(checked, True, receipts)
    assert caught.value is primary and len(calls) == 1
    marker = json.loads((receipts / "subliminal-live-run.json").read_bytes())
    assert marker["status"] == "submission_ambiguous" and marker["monitoring_required"] is True
    with pytest.raises(ValueError, match="no duplicate"):
        m.submit(checked, True, receipts)
    assert len(calls) == 1


def test_postspawn_disk_failure_retains_known_call_identity(
    ready: Any,
    monkeypatch: Any,
    tmp_path: Path,
    capsys: Any,
) -> None:
    m, checked = setup_submission(ready, monkeypatch)
    monkeypatch.setattr(
        m, "gpu_worker", SimpleNamespace(spawn=lambda _: SimpleNamespace(object_id="fc-known"))
    )
    original = m.transport.write

    def write(path: Path, value: Any, *args: Any) -> None:
        if value.get("status") == "submitted":
            raise OSError("post-spawn disk fault")
        original(path, value, *args)

    monkeypatch.setattr(m.transport, "write", write)
    receipts = tmp_path / "receipts"
    with pytest.raises(OSError) as caught:
        m.submit(checked, True, receipts)
    assert "fc-known" in capsys.readouterr().out
    assert "fc-known" in str(caught.value.__notes__)
    assert (
        json.loads((receipts / "subliminal-live-run.json").read_bytes())["monitoring_required"]
        is True
    )


@pytest.mark.parametrize("fault", ["approval", "detach", "source", "receipt", "lease"])
def test_no_spawn_on_unapproved_or_changed_preconditions(
    ready: Any, monkeypatch: Any, tmp_path: Path, fault: str
) -> None:
    m, checked = setup_submission(ready, monkeypatch)
    monkeypatch.setattr(m, "gpu_worker", SimpleNamespace(spawn=lambda *_: pytest.fail("spawn")))
    checked = copy.deepcopy(checked)
    receipts = tmp_path / "receipts"
    approval = True
    if fault == "approval":
        approval = False
    elif fault == "detach":
        monkeypatch.setattr(sys, "argv", ["modal"])
    elif fault == "source":
        checked["source_files"][m.runtime.PROPOSAL] = "0" * 64
    elif fault == "receipt":
        checked["submission_ready"] = False
    else:
        receipts.mkdir()
        (receipts / ".subliminal-submission.lock").write_text("other launcher")
    with pytest.raises((ValueError, FileExistsError)):
        m.submit(checked, approval, receipts)


def test_portable_full_source_closure_default_preflight(tmp_path: Path) -> None:
    m = module()
    stage = tmp_path / "isolated"
    for name in m.SOURCE_FILES:
        target = stage / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target)
    environment = dict(os.environ, PYTHONPATH=str(stage / "src"), PYTHONDONTWRITEBYTECODE="1")
    program = """
import runpy,sys,json
sys.argv=['preflight']
state=runpy.run_path('scripts/modal_subliminal_calibration_v2.py',run_name='__main__')
assert not {'modal','torch','transformers','huggingface_hub'} & set(sys.modules)
assert state['app'] is None
for name in ('specdec_robustness.subliminal_transformers','specdec_robustness.subliminal_protocol',
             'specdec_robustness.contamination'):
 __import__(name)
assert not {'torch','transformers'} & set(sys.modules)
"""
    result = subprocess.run(
        [sys.executable, "-B", "-c", program],
        cwd=stage,
        env=environment,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    checked = json.loads(result.stdout)
    assert checked["submission_ready"] is False and len(checked["source_files"]) == 15

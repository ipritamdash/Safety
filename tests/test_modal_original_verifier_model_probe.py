"""Isolated CPU staging, default no-spend entrypoint and durable protocol guards."""

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


def launcher():
    spec = importlib.util.spec_from_file_location(
        "original_model_launcher_test", Path("scripts/modal_original_verifier_model_probe.py")
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_default_entrypoint_never_spawns_or_creates_receipts(monkeypatch, tmp_path, capsys):
    module = launcher()
    monkeypatch.setattr(module, "LOCAL_ROOT", tmp_path)
    monkeypatch.setattr(module, "preflight", lambda **kwargs: {"compute_started": False})
    monkeypatch.setattr(module, "worker", SimpleNamespace(spawn=lambda *_: pytest.fail("spend")))
    module.modal_main()
    assert json.loads(capsys.readouterr().out)["compute_started"] is False
    assert not (tmp_path / "runs").exists()


@pytest.mark.parametrize("failure", [False, True])
@pytest.mark.parametrize("mode", ["cap32", "post_rejection"])
def test_receipt_is_unique_durable_and_contains_finite_manifest_before_spawn(
    monkeypatch, tmp_path, failure, mode
):
    module = launcher()
    finite = {"cases": [{"id": "CPU receipt fixture"}]}
    checked = {
        "files": {"cpu": "hash"},
        "plan": module.plan(mode),
        "case_manifest": finite,
        "case_manifest_sha256": "cpu-manifest-hash",
        "source_input_freeze": {"input:inputs.json": "CPU input"},
    }
    monkeypatch.setattr(module, "preflight", lambda **kwargs: checked)
    monkeypatch.setattr(module, "LOCAL_ROOT", tmp_path)
    monkeypatch.setattr(module, "app", SimpleNamespace(app_id="app-cpu"))
    monkeypatch.setattr(module.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout="commit"))
    monkeypatch.setattr(sys, "argv", ["modal", "run", "--detach", "--approve-spend"])
    seen = []

    def spawn(source, approved):
        path = (
            tmp_path
            / "runs"
            / ("modal-original-verifier-model-launch-" + source["run_id"] + ".json")
        )
        receipt = json.loads(path.read_text())
        assert receipt["status"] == "submitting" and approved is True
        assert receipt["source"]["case_manifest"] == finite
        assert source["mode"] == mode
        assert source["protocol_mode"] == mode
        assert source["plan"]["mode"] == mode
        assert receipt["monitoring_required"] is True and source["monitoring_required"] is True
        assert source["run_id"] not in seen
        seen.append(source["run_id"])
        if failure:
            raise RuntimeError("injected SDK submit failure")
        return SimpleNamespace(object_id="call-cpu")

    monkeypatch.setattr(module, "worker", SimpleNamespace(spawn=spawn))
    if failure:
        with pytest.raises(RuntimeError, match="submit failure"):
            module.modal_main(True, mode=mode)
    else:
        module.modal_main(True, mode=mode)
        module.modal_main(True, mode=mode)
    receipts = list((tmp_path / "runs").glob("modal-original-verifier-model-launch-*.json"))
    assert len(receipts) == len(seen)
    for path in receipts:
        receipt = json.loads(path.read_text())
        assert receipt["volume"] == "sd-original-verifier-model-v1"
        assert receipt["status"] == ("submission_failed" if failure else "submitted")
        assert receipt["monitoring_required"] is True


def test_approved_launcher_requires_detach_before_any_receipt(monkeypatch, tmp_path):
    module = launcher()
    monkeypatch.setattr(module, "preflight", lambda **kwargs: {})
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
    assert calls == [("app", "sd-original-verifier-model")]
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
            assert values["SGLANG_SIMULATE_ACC_LEN"] == "-1"
            assert values["HF_HOME"] == "/history/cache/hf"
            assert values["HF_HUB_OFFLINE"] == values["TRANSFORMERS_OFFLINE"] == "1"
            assert values["HF_HUB_DISABLE_IMPLICIT_TOKEN"] == "1"
            assert values["HF_TOKEN_PATH"] == "/tmp/prototype-no-token"
            assert values["HF_TOKEN"] == values["HUGGINGFACE_HUB_TOKEN"] == ""
            return self

        def add_local_file(self, local, remote):
            assert local.name == Path(remote).name
            staged.append(local.relative_to(module.LOCAL_ROOT).as_posix())
            return self

    class App:
        def __init__(self, name):
            assert name == "sd-original-verifier-model"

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
        ("sd-original-verifier-model-v1", {"create_if_missing": True}),
        ("sd-prototype-v1", {"create_if_missing": False}),
        ("read_only", {}),
    ]
    assert staged == list(module.FILES)
    assert len(registered) == 1
    job = registered[0]
    assert job["gpu"] == "H100!" and job["timeout"] == 900
    assert job["cpu"] == 4 and job["memory"] == 65536
    assert job["retries"] == 0 and job["max_containers"] == 1
    assert list(job["volumes"]) == ["/data", "/history"]
    assert module.plan()["work_deadline_seconds"] == 750


def test_secondary_evidence_failure_preserves_primary_error():
    module = launcher()
    primary = RuntimeError("native failure")

    def failed_write():
        raise OSError("evidence filesystem failure")

    module.retain_evidence(primary, failed_write)
    assert "evidence filesystem failure" in str(primary.__dict__)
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
        "files": {},
        "plan": module.plan(),
        "case_manifest": {"cases": [{"id": "CPU finalization fixture"}]},
        "case_manifest_sha256": "cpu-manifest-hash",
        "source_input_freeze": {"input:inputs.json": "CPU input"},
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

    def cpu_worker(history, destination, work_seconds, commit, mode):
        assert mode == "cap32"
        assert history == Path("/history")
        assert 0 < work_seconds <= module.WORK_SECONDS
        destination.mkdir()
        (destination / "raw-evidence.txt").write_text("CPU fixture: no native calls\n")
        if worker_failure:
            raise worker_error
        summary = {
            "status": "diagnostic_collection_complete",
            "completed_phases": ["speculative", "ar"],
            "manifest_sha256": "cpu-manifest-hash",
        }
        real_write(destination / "summary.json", summary)
        return summary

    monkeypatch.setattr(module, "write_json", final_status_failure)
    monkeypatch.setattr(module, "probe_module", lambda: SimpleNamespace(run=cpu_worker))
    with pytest.raises((OSError, RuntimeError)) as raised:
        module.execute(source, True)
    expected = worker_error if worker_failure else status_error
    assert raised.value is expected
    assert len(commits) == 3
    assert (tmp_path / source["run_id"] / "evidence/raw-evidence.txt").is_file()
    if commit_failure:
        assert "volume commit failure" in str(expected.__dict__)
    if worker_failure:
        assert "status write failure" in str(expected.__dict__)


def test_preflight_verifies_explicit_transitive_closure_and_immutable_input(monkeypatch, tmp_path):
    module = launcher()
    for name in module.FILES:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("CPU source fixture: " + name)
    files = module.source_manifest(tmp_path)
    manifest = {"panel": [{"rid": "CPU frozen request"}], "input_sha256": "input-hash"}
    deps = ("scripts/original_verifier_model_probe.py",)
    loaded = {
        "manifest": manifest,
        "freeze": {deps[0]: files[deps[0]], "input:inputs.json": "input-hash"},
        "input_path": "/CPU/input.json",
    }
    fake = SimpleNamespace(
        DEPENDENCIES=deps,
        load_inputs=lambda root, **kwargs: loaded,
        canonical=lambda value: "manifest-hash",
    )
    monkeypatch.setattr(module, "probe_module", lambda: fake)
    checked = module.preflight(tmp_path)
    assert checked["files"] == files and checked["source_input_freeze"] == loaded["freeze"]
    assert checked["compute_started"] is False
    assert {
        "src/specdec_robustness/metrics/__init__.py",
        "src/specdec_robustness/metrics/acceptance.py",
        "src/specdec_robustness/metrics/losslessness.py",
    } <= set(files)
    assert not any(
        "dflash_native_verifier" in name or "native_worker_patch" in name for name in files
    )
    fake.DEPENDENCIES = deps + ("undeclared.py",)
    with pytest.raises(ValueError, match="dependency missing"):
        module.preflight(tmp_path)


def test_default_main_does_not_write_monitor_pointer_or_spawn(monkeypatch, tmp_path, capsys):
    module = launcher()
    monkeypatch.setattr(module, "LOCAL_ROOT", tmp_path)
    monkeypatch.setattr(
        module,
        "preflight",
        lambda **kwargs: {"status": "preflight_complete", "compute_started": False},
    )
    monkeypatch.setattr(
        module, "worker", SimpleNamespace(spawn=lambda *args: pytest.fail("no default spawn"))
    )
    module.modal_main(False)
    assert json.loads(capsys.readouterr().out)["compute_started"] is False
    assert not (tmp_path / "runs").exists()


def test_source_staging_rejects_symlinks_and_missing_bytes(tmp_path, monkeypatch):
    module = launcher()
    monkeypatch.setattr(module, "FILES", ("script.py",))
    with pytest.raises(ValueError, match="regular files"):
        module.source_manifest(tmp_path)
    (tmp_path / "actual.py").write_text("source")
    (tmp_path / "script.py").symlink_to(tmp_path / "actual.py")
    with pytest.raises(ValueError, match="regular files"):
        module.source_manifest(tmp_path)


def test_frozen_input_manifest_drift_rejected_before_runner(monkeypatch):
    module = launcher()
    monkeypatch.setattr(module, "source_manifest", lambda root: {"source.py": "sha"})
    monkeypatch.setattr(module, "FILES", ("source.py",))
    fake = SimpleNamespace(
        DEPENDENCIES=("source.py",),
        load_inputs=lambda root, **kwargs: {
            "manifest": {"panel": ["immutable"]},
            "freeze": {"input": "original"},
        },
        canonical=lambda value: "frozen",
    )
    monkeypatch.setattr(module, "probe_module", lambda: fake)
    source = {
        "run_id": "20261004-000000-0123456789ab",
        "plan": module.plan(),
        "files": {"source.py": "sha"},
        "monitoring_required": True,
        "case_manifest": {"panel": ["changed"]},
        "case_manifest_sha256": "frozen",
        "source_input_freeze": {"input": "original"},
    }
    with pytest.raises(ValueError, match="input/source manifest"):
        module.validate_submission(source)


def submission_fixture(module, monkeypatch, tmp_path):
    checked = {
        "files": {},
        "plan": module.plan(),
        "case_manifest": {"panel": ["CPU"]},
        "case_manifest_sha256": "cpu",
        "source_input_freeze": {"input": "sha"},
    }
    monkeypatch.setattr(module, "preflight", lambda **kwargs: checked)
    monkeypatch.setattr(module, "LOCAL_ROOT", tmp_path)
    monkeypatch.setattr(module, "app", SimpleNamespace(app_id="app-cpu"))
    monkeypatch.setattr(module.subprocess, "run", lambda *a, **kw: SimpleNamespace(stdout="commit"))
    monkeypatch.setattr(module.time, "strftime", lambda *a: "20261004-000000")
    monkeypatch.setattr(module.uuid, "uuid4", lambda: SimpleNamespace(hex="0123456789abcdef"))
    monkeypatch.setattr(sys, "argv", ["modal", "run", "--detach", "--approve-spend"])


def test_exclusive_fsynced_receipt_precedes_single_spawn_and_live_pointer(monkeypatch, tmp_path):
    module = launcher()
    submission_fixture(module, monkeypatch, tmp_path)
    fsyncs, calls = [], []
    real_fsync = module.os.fsync

    def fsync(fd):
        fsyncs.append(fd)
        real_fsync(fd)

    monkeypatch.setattr(module.os, "fsync", fsync)

    def spawn(source, approved):
        receipts = list((tmp_path / "runs").glob("modal-original-verifier-model-launch-*.json"))
        assert len(receipts) == 1 and fsyncs
        assert json.loads(receipts[0].read_text())["status"] == "submitting"
        assert not (tmp_path / "runs/prototype-live-run.json").exists()
        calls.append(source["run_id"])
        return SimpleNamespace(object_id="call-only")

    monkeypatch.setattr(module, "worker", SimpleNamespace(spawn=spawn))
    module.modal_main(True)
    pointer = json.loads((tmp_path / "runs/prototype-live-run.json").read_text())
    assert pointer["run_kind"] == "original_verifier_model_diagnostic"
    assert pointer["status"] == "submitted" and pointer["call_id"] == "call-only"
    assert json.loads(Path(pointer["launch_receipt"]).read_text())["call_id"] == "call-only"
    with pytest.raises(FileExistsError):
        module.modal_main(True)
    assert len(calls) == 1


def test_postspawn_pointer_failure_preserves_submitted_receipt_without_retry(monkeypatch, tmp_path):
    module = launcher()
    submission_fixture(module, monkeypatch, tmp_path)
    calls = []
    monkeypatch.setattr(
        module,
        "worker",
        SimpleNamespace(
            spawn=lambda *a: calls.append("spawn") or SimpleNamespace(object_id="real-call")
        ),
    )
    real_write = module.write_json

    def fail_pointer(path, record):
        if path.name == "prototype-live-run.json":
            raise OSError("monitor pointer failure")
        real_write(path, record)

    monkeypatch.setattr(module, "write_json", fail_pointer)
    with pytest.raises(OSError, match="pointer failure"):
        module.modal_main(True)
    receipt_path = next((tmp_path / "runs").glob("modal-original-verifier-model-launch-*.json"))
    receipt = json.loads(receipt_path.read_text())
    assert (
        calls == ["spawn"]
        and receipt["call_id"] == "real-call"
        and receipt["status"] == "submitted"
    )


def test_failed_spawn_never_overwrites_existing_monitor_pointer(monkeypatch, tmp_path):
    module = launcher()
    submission_fixture(module, monkeypatch, tmp_path)
    pointer = tmp_path / "runs/prototype-live-run.json"
    pointer.parent.mkdir()
    pointer.write_text('{"run_kind":"previous-run"}')

    def fail_spawn(*args):
        raise RuntimeError("SDK rejected submission")

    monkeypatch.setattr(module, "worker", SimpleNamespace(spawn=fail_spawn))
    with pytest.raises(RuntimeError, match="SDK rejected"):
        module.modal_main(True)
    assert json.loads(pointer.read_text()) == {"run_kind": "previous-run"}


@pytest.mark.parametrize("mode,cap", [("cap32", 32), ("post_rejection", 128)])
def test_mode_plan_preserves_resource_bound_and_monitor_kind(mode, cap):
    module = launcher()
    plan = module.plan(mode)
    assert plan["protocol_mode"] == mode and plan["fixed_output_cap"] == cap
    assert plan["run_kind"] == "original_verifier_model_diagnostic"
    assert (plan["work_deadline_seconds"], plan["platform_timeout_seconds"]) == (750, 900)
    assert plan["retries"] == 0 and plan["max_containers"] == 1


def test_illegal_mode_refused_before_preflight_or_receipts(monkeypatch, tmp_path):
    module = launcher()
    monkeypatch.setattr(module, "preflight", lambda **kw: pytest.fail("preflight"))
    monkeypatch.setattr(module, "LOCAL_ROOT", tmp_path)
    with pytest.raises(ValueError, match="mode"):
        module.modal_main(True, mode="reroll")
    assert not (tmp_path / "runs").exists()


def test_post_mode_preflight_forwards_mode_and_rejects_wrong_manifest(monkeypatch, tmp_path):
    module = launcher()
    monkeypatch.setattr(module, "FILES", ())
    seen = []
    loaded = {
        "manifest": {"mode": "post_rejection", "input_sha256": "input"},
        "freeze": {"input:inputs.json": "input"},
        "input_path": "cpu-input",
    }

    def load(root, mode="cap32"):
        seen.append(mode)
        return loaded

    monkeypatch.setattr(
        module,
        "probe_module",
        lambda: SimpleNamespace(
            load_inputs=load, DEPENDENCIES=(), canonical=lambda value: "manifest"
        ),
    )
    checked = module.preflight(tmp_path, mode="post_rejection")
    assert seen == ["post_rejection"]
    assert checked["plan"]["mode"] == "post_rejection"
    loaded["manifest"].pop("mode")
    with pytest.raises(ValueError, match="selected mode"):
        module.preflight(tmp_path, mode="post_rejection")


def test_mode_plan_mismatch_rejected_before_worker_output(monkeypatch, tmp_path):
    module = launcher()
    monkeypatch.setattr(module, "OUTPUT_ROOT", tmp_path)
    monkeypatch.setattr(module, "output_volume", object())
    with pytest.raises(ValueError, match="mode/plan"):
        module.execute(
            {
                "run_id": "20261004-000000-0123456789ab",
                "mode": "post_rejection",
                "plan": module.plan("cap32"),
            },
            True,
        )
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("coverage", [False, True])
def test_post_mode_remote_propagation_and_explicit_coverage(monkeypatch, tmp_path, coverage):
    module = launcher()
    monkeypatch.setattr(module, "OUTPUT_ROOT", tmp_path)
    monkeypatch.setattr(module, "FILES", ())
    monkeypatch.setattr(module, "validate_submission", lambda source: None)
    monkeypatch.setattr(module, "output_volume", SimpleNamespace(commit=lambda: None))
    source = {
        "run_id": "20261004-000000-0123456789ab",
        "mode": "post_rejection",
        "plan": module.plan("post_rejection"),
        "files": {},
        "case_manifest_sha256": "manifest",
    }
    status = "diagnostic_collection_complete" if coverage else "coverage_unmet"

    def run(history, output, work_seconds, commit, mode):
        assert mode == "post_rejection" and history == Path("/history")
        return {
            "status": status,
            "manifest_sha256": "manifest",
            "completed_phases": ["speculative", "ar"],
            "coverage_met": coverage,
        }

    monkeypatch.setattr(module, "probe_module", lambda: SimpleNamespace(run=run))
    assert module.execute(source, True)["status"] == status
    saved = json.loads((tmp_path / source["run_id"] / "status.json").read_text())
    assert saved["coverage_met"] is coverage and saved["status"] == status


@pytest.mark.parametrize(
    "coverage,status",
    [
        (None, "diagnostic_collection_complete"),
        (False, "diagnostic_collection_complete"),
        (True, "coverage_unmet"),
    ],
)
def test_post_mode_inconsistent_coverage_fails_and_retains_status(
    monkeypatch, tmp_path, coverage, status
):
    module = launcher()
    monkeypatch.setattr(module, "OUTPUT_ROOT", tmp_path)
    monkeypatch.setattr(module, "FILES", ())
    monkeypatch.setattr(module, "validate_submission", lambda source: None)
    monkeypatch.setattr(module, "output_volume", SimpleNamespace(commit=lambda: None))
    source = {
        "run_id": "20261004-000000-0123456789ab",
        "mode": "post_rejection",
        "plan": module.plan("post_rejection"),
        "files": {},
        "case_manifest_sha256": "manifest",
    }
    summary = {
        "status": status,
        "manifest_sha256": "manifest",
        "completed_phases": ["speculative", "ar"],
    }
    if coverage is not None:
        summary["coverage_met"] = coverage
    monkeypatch.setattr(
        module, "probe_module", lambda: SimpleNamespace(run=lambda *a, **kw: summary)
    )
    with pytest.raises(ValueError, match="coverage"):
        module.execute(source, True)
    saved = json.loads((tmp_path / source["run_id"] / "status.json").read_text())
    assert saved["status"] == "failed"


def test_remote_submission_loads_exact_requested_mode(monkeypatch):
    module = launcher()
    monkeypatch.setattr(module, "FILES", ())
    monkeypatch.setattr(module, "source_manifest", lambda root: {})
    manifest = {"mode": "post_rejection"}
    seen = []

    def load(root, mode="cap32"):
        seen.append((root, mode))
        return {"manifest": manifest, "freeze": {"input": "immutable"}}

    monkeypatch.setattr(
        module,
        "probe_module",
        lambda: SimpleNamespace(
            load_inputs=load, DEPENDENCIES=(), canonical=lambda value: "manifest"
        ),
    )
    source = {
        "run_id": "20261004-000000-0123456789ab",
        "mode": "post_rejection",
        "protocol_mode": "post_rejection",
        "plan": module.plan("post_rejection"),
        "files": {},
        "case_manifest": manifest,
        "case_manifest_sha256": "manifest",
        "source_input_freeze": {"input": "immutable"},
        "monitoring_required": True,
    }
    module.validate_submission(source)
    assert seen == [(Path("/history"), "post_rejection")]
    source["protocol_mode"] = "cap32"
    with pytest.raises(ValueError, match="staged bytes"):
        module.validate_submission(source)
    assert len(seen) == 1

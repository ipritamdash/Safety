"""CPU-only provisioning/submission failure boundaries; never calls Modal."""

import importlib.util
import json
import sys
import time
from types import SimpleNamespace

import pytest


def module():
    spec = importlib.util.spec_from_file_location(
        "eagle3_wrapper_test", "scripts/modal_eagle3_baseline.py"
    )
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def test_resources_separate_cpu_provision_from_gpu():
    m = module()
    for mode in ("provision", "baseline"):
        p = m.resources(mode)
        assert (p["work_seconds"], p["platform_seconds"], p["retries"], p["max_containers"]) == (
            750,
            900,
            0,
            1,
        )
    assert m.resources("provision")["gpu"] is None
    assert m.resources("baseline")["gpu"] == "H100!"
    assert m.resources("baseline")["cache_read_only"] is True
    with pytest.raises(ValueError):
        m.resources("other")


def test_real_preflight_never_imports_torch_modal_or_downloads():
    m = module()
    before = set(sys.modules)
    result = m.preflight()
    assert result["total_requests"] == 12
    assert result["mode"] == "provision"
    assert not ({"torch", "modal", "huggingface_hub"} & (set(sys.modules) - before))
    with pytest.raises(ValueError, match="explicit successful"):
        m.preflight("baseline")


def test_guard_precedes_runtime_import(monkeypatch):
    m = module()
    monkeypatch.setattr(m, "REGISTERED_MODE", "baseline")
    monkeypatch.setattr(m, "source_manifest", lambda *a: {})
    monkeypatch.setattr(m, "runtime_module", lambda *a: pytest.fail("import before guard"))
    with pytest.raises(ValueError):
        m.validate_submission({}, "baseline", time.monotonic() + 10)
    with pytest.raises(TimeoutError):
        m.validate_submission({}, "baseline", time.monotonic() - 1)


def setup_submit(monkeypatch, tmp_path):
    m = module()
    monkeypatch.setenv("MODAL_PROFILE", "ipritamdash")
    monkeypatch.setattr(sys, "argv", ["modal", "--detach"])
    monkeypatch.setattr(m, "app", SimpleNamespace(app_id="ap-test"))
    monkeypatch.setattr(m, "source_manifest", lambda *a: {})
    monkeypatch.setattr(m.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout="abc\n"))
    return m, {"source_files": {}, "mode": "provision"}


def test_receipt_durable_before_single_spawn(monkeypatch, tmp_path):
    m, checked = setup_submit(monkeypatch, tmp_path)
    calls = []

    def spawn(source):
        files = list(tmp_path.glob("modal-eagle3-*.json"))
        assert len(files) == 1
        assert json.loads(files[0].read_text())["status"] == "submitting"
        calls.append(source)
        return SimpleNamespace(object_id="fc-one")

    m.cpu_worker = SimpleNamespace(spawn=spawn)
    result = m.submit(checked, True, tmp_path)
    assert len(calls) == 1 and result["call_id"] == "fc-one"
    assert json.loads((tmp_path / "eagle3-live-run.json").read_text())["call_id"] == "fc-one"


def test_ambiguous_spawn_preserves_receipt_no_retry(monkeypatch, tmp_path):
    m, checked = setup_submit(monkeypatch, tmp_path)
    original = RuntimeError("unknown accepted state")
    calls = []

    def spawn(source):
        calls.append(source)
        raise original

    m.cpu_worker = SimpleNamespace(spawn=spawn)
    with pytest.raises(RuntimeError) as raised:
        m.submit(checked, True, tmp_path)
    assert raised.value is original and len(calls) == 1
    receipt = json.loads(next(tmp_path.glob("modal-eagle3-*.json")).read_text())
    assert receipt["status"] == "submission_ambiguous" and receipt["monitoring_required"] is True


@pytest.mark.parametrize("profile", ["iampritamdash", "trelisresearch", "newacct", ""])
def test_excluded_profiles_cannot_submit(monkeypatch, tmp_path, profile):
    m, checked = setup_submit(monkeypatch, tmp_path)
    monkeypatch.setenv("MODAL_PROFILE", profile)
    m.cpu_worker = SimpleNamespace(spawn=lambda *a: pytest.fail("excluded spawn"))
    with pytest.raises(ValueError, match="profile"):
        m.submit(checked, True, tmp_path)
    assert not list(tmp_path.iterdir())


def test_final_actions_preserve_primary_and_attempt_commit():
    m = module()
    primary = RuntimeError("native")
    calls = []

    def fail():
        calls.append("status")
        raise OSError("disk")

    m.preserve(primary, [fail, lambda: calls.append("commit")])
    assert calls == ["status", "commit"]
    with pytest.raises(OSError):
        m.preserve(None, [fail, lambda: calls.append("second commit")])
    assert calls[-1] == "second commit"


def test_archive_retains_offending_bytes_before_hash_rejection(tmp_path, monkeypatch):
    m = module()
    (tmp_path / "source.py").write_bytes(b"drift")
    monkeypatch.setattr(m, "ROOT", tmp_path)
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="changed"):
        m.archive_submission({"source_files": {"source.py": "bad"}}, out, time.monotonic() + 10)
    assert (out / "staged-source/source.py").read_bytes() == b"drift"


def test_source_hash_deadline_expiry():
    m = module()
    with pytest.raises(TimeoutError):
        m.source_manifest(m.LOCAL_ROOT, time.monotonic() - 1)


def test_receipt_rejects_missing_or_corrupt_weight_inventory(monkeypatch):
    m = module()
    checked = m.preflight()
    prep = checked["preparation"]
    receipt = {
        "status": "provisioning_complete",
        "resources": m.resources("provision"),
        "checkpoint_paths": m.checkpoint_paths(prep),
        "source_files": checked["source_files"],
        "target": prep["target"],
        "draft": prep["draft"],
        "run_id": "20261005-000000-0123456789ab",
        "checkpoints": {},
        "draft_weight_schema": {"hot_token_mapping_count": 32000},
    }
    for role, label in (("target", "target"), ("draft", "angelslim")):
        inventory = json.loads(
            (m.LOCAL_ROOT / f"runs/eagle3-preparation/sources/{label}-blobs.json").read_bytes()
        )
        files = {}
        for item in inventory["siblings"]:
            files[item["rfilename"]] = {
                "valid": True,
                "size": item.get("lfs", {}).get("size", 0),
                "sha256": item.get("lfs", {}).get("sha256", "small"),
            }
        receipt["checkpoints"][role] = dict(prep[role], files=files)
    m.validate_receipt(receipt, prep, checked["source_files"])
    receipt["checkpoints"]["draft"]["files"]["pytorch_model.bin"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="weight hash"):
        m.validate_receipt(receipt, prep, checked["source_files"])
    receipt["checkpoints"]["draft"]["files"].pop("pytorch_model.bin")
    with pytest.raises(ValueError, match="inventory incomplete"):
        m.validate_receipt(receipt, prep, checked["source_files"])


def test_execute_preserves_numeric_failure_and_commits(tmp_path, monkeypatch):
    m = module()
    monkeypatch.setattr(m, "OUTPUT_ROOT", tmp_path)
    commits = []
    m.output_volume = SimpleNamespace(commit=lambda: commits.append(1), reload=lambda: None)
    report = dict(
        status="baseline_collection_complete",
        greedy_identity_met=False,
        task_success_met=True,
        native_route_met=True,
        gate_pass=False,
    )

    def run(target, draft, destination, storage, deadline):
        assert destination.name == "runtime"
        assert (destination.parent / "source.json").exists()
        return report

    monkeypatch.setattr(m, "validate_submission", lambda *a: SimpleNamespace(run=run))
    result = m.execute(
        {
            "run_id": "20261005-000000-0123456789ab",
            "source_files": {},
            "checkpoint_paths": {"target": "target", "draft": "draft"},
        }
    )
    assert result is report and len(commits) == 2
    assert (
        json.loads(next(tmp_path.glob("*/launcher-status.json")).read_text())["gate_pass"] is False
    )


def test_execute_primary_survives_status_fault_and_commit_attempt(tmp_path, monkeypatch):
    m = module()
    monkeypatch.setattr(m, "OUTPUT_ROOT", tmp_path)
    original = RuntimeError("runtime")

    def fail(*a):
        raise original

    monkeypatch.setattr(m, "validate_submission", fail)
    monkeypatch.setattr(m, "write", lambda *a, **k: (_ for _ in ()).throw(OSError("disk")))
    commits = []
    m.output_volume = SimpleNamespace(commit=lambda: commits.append(1), reload=lambda: None)
    with pytest.raises(RuntimeError) as raised:
        m.execute({"run_id": "20261005-000000-0123456789ab"})
    assert raised.value is original and commits == [1]


def test_excluded_profile_no_volume_or_image_registration(monkeypatch):
    m = module()
    monkeypatch.setenv("MODAL_PROFILE", "newacct")
    monkeypatch.setattr(sys, "argv", ["modal", "--approve-spend", "--detach"])
    fake = SimpleNamespace(
        __version__="1.5.1",
        is_local=lambda: True,
        App=lambda *a: SimpleNamespace(),
        Volume=SimpleNamespace(from_name=lambda *a, **k: pytest.fail("volume")),
        Image=SimpleNamespace(from_registry=lambda *a: pytest.fail("image")),
    )
    monkeypatch.setitem(sys.modules, "modal", fake)
    with pytest.raises(ValueError, match="profile"):
        m.define_modal_app()


def test_successful_spawn_identity_visible_when_receipt_write_fails(monkeypatch, tmp_path, capsys):
    m, checked = setup_submit(monkeypatch, tmp_path)
    calls = []

    def spawn(source):
        calls.append(source)
        return SimpleNamespace(object_id="fc-survives")

    m.cpu_worker = SimpleNamespace(spawn=spawn)
    real_write = m.write

    def write(path, value, exclusive=False):
        if not exclusive:
            raise OSError("postspawn storage")
        real_write(path, value, exclusive)

    monkeypatch.setattr(m, "write", write)
    with pytest.raises(OSError) as raised:
        m.submit(checked, True, tmp_path)
    assert len(calls) == 1 and "fc-survives" in capsys.readouterr().out
    assert "fc-survives" in str(getattr(raised.value, "__notes__", []))


def test_provision_download_timeout_is_cpu_only_and_commits_failure(tmp_path, monkeypatch):
    m = module()
    monkeypatch.setattr(m, "PROVISION_ROOT", tmp_path / "receipts")
    commits = []
    m.cache_volume = SimpleNamespace(commit=lambda: commits.append(1))
    remaining = []
    runtime = SimpleNamespace(
        guard_sources=lambda *a: None, remaining=lambda deadline: remaining.append(deadline) or 0.5
    )
    monkeypatch.setattr(m, "validate_submission", lambda *a: runtime)
    monkeypatch.setattr(
        m.importlib.util, "find_spec", lambda *a: SimpleNamespace(origin="/engine/__init__.py")
    )
    calls = []
    original = m.subprocess.TimeoutExpired("download", 0.5)

    def download(argv, **kwargs):
        calls.append((argv, kwargs))
        raise original

    monkeypatch.setattr(m.subprocess, "run", download)
    source = dict(
        run_id="20261005-000000-0123456789ab",
        source_files={},
        checkpoint_paths={"target": str(tmp_path / "target"), "draft": str(tmp_path / "draft")},
        preparation={"target": {"id": "target", "revision": "pinned"}},
    )
    with pytest.raises(m.subprocess.TimeoutExpired) as raised:
        m.provision(source)
    assert raised.value is original and len(calls) == 1
    assert calls[0][1]["timeout"] == 0.5 and "revision=sys.argv[2]" in calls[0][0][2]
    assert commits == [1, 1]
    status = json.loads(next((tmp_path / "receipts").glob("*/status.json")).read_text())
    assert status["status"] == "failed"


def test_partial_existing_snapshot_is_not_automatically_downloaded(tmp_path, monkeypatch):
    m = module()
    monkeypatch.setattr(m, "PROVISION_ROOT", tmp_path / "receipts")
    m.cache_volume = SimpleNamespace(commit=lambda: None)
    target = tmp_path / "target"
    target.mkdir()

    def invalid(*a):
        raise ValueError("partial snapshot")

    runtime = SimpleNamespace(
        guard_sources=lambda *a: None, remaining=lambda *a: 10, validate_checkpoint=invalid
    )
    monkeypatch.setattr(m, "validate_submission", lambda *a: runtime)
    monkeypatch.setattr(
        m.importlib.util, "find_spec", lambda *a: SimpleNamespace(origin="/engine/__init__.py")
    )
    monkeypatch.setattr(
        m.subprocess, "run", lambda *a, **k: pytest.fail("unexpected retry download")
    )
    source = dict(
        run_id="20261005-000000-0123456789ab",
        source_files={},
        checkpoint_paths={"target": str(target), "draft": "unused"},
    )
    with pytest.raises(ValueError, match="partial snapshot"):
        m.provision(source)


def test_execute_run_id_collision_never_overwrites_prior_evidence(tmp_path, monkeypatch):
    m = module()
    monkeypatch.setattr(m, "OUTPUT_ROOT", tmp_path)
    run_id = "20261005-000000-0123456789ab"
    prior = tmp_path / run_id / "launcher-status.json"
    prior.parent.mkdir()
    prior.write_text('{"status": "baseline_collection_complete", "gate_pass": true}\n')
    m.output_volume = SimpleNamespace(commit=lambda: None)
    monkeypatch.setattr(
        m, "validate_submission", lambda *a: SimpleNamespace(run=lambda *a, **k: pytest.fail())
    )
    with pytest.raises(FileExistsError):
        m.execute({"run_id": run_id, "source_files": {}})
    assert json.loads(prior.read_text())["gate_pass"] is True


@pytest.mark.parametrize("fault", ["commit", "reload", "bytes", "deadline"])
def test_complete_readback_faults_reject_success(tmp_path, monkeypatch, fault):
    m = module()
    path = tmp_path / "raw.json"
    path.write_text("{}")
    clock = [0.0]
    monkeypatch.setattr(m.time, "monotonic", lambda: clock[0])

    def commit():
        if fault == "commit":
            raise OSError("commit fault")
        if fault == "deadline":
            clock[0] = 11.0

    def reload():
        if fault == "reload":
            raise OSError("reload fault")
        if fault == "bytes":
            path.write_text('{"changed":true}')

    m.output_volume = SimpleNamespace(commit=commit, reload=reload)
    with pytest.raises((OSError, ValueError, TimeoutError)):
        m.commit_readback(tmp_path, 10.0)


def test_execute_late_commit_failure_overrides_completed_status(tmp_path, monkeypatch):
    m = module()
    monkeypatch.setattr(m, "OUTPUT_ROOT", tmp_path)
    calls = []

    def commit():
        calls.append(1)
        if len(calls) >= 2:
            raise OSError("late commit")

    m.output_volume = SimpleNamespace(commit=commit, reload=lambda: None)
    report = dict(
        status="baseline_collection_complete",
        greedy_identity_met=True,
        task_success_met=True,
        native_route_met=True,
        gate_pass=True,
    )
    monkeypatch.setattr(
        m, "validate_submission", lambda *args: SimpleNamespace(run=lambda *a, **kw: report)
    )
    with pytest.raises(OSError, match="late commit"):
        m.execute(
            dict(
                run_id="20261005-000000-0123456789ab",
                source_files={},
                checkpoint_paths=dict(target="target", draft="draft"),
            )
        )
    folder = tmp_path / "20261005-000000-0123456789ab"
    assert json.loads((folder / "failure-override.json").read_text())["status"] == "failed"
    assert len(calls) == 3


def test_execute_collision_never_touches_prior_run(tmp_path, monkeypatch):
    m = module()
    monkeypatch.setattr(m, "OUTPUT_ROOT", tmp_path)
    folder = tmp_path / "20261005-000000-0123456789ab"
    folder.mkdir()
    path = folder / "launcher-status.json"
    path.write_bytes(b'{"status":"prior"}')
    calls = []
    m.output_volume = SimpleNamespace(commit=lambda: calls.append(1))
    with pytest.raises(FileExistsError):
        m.execute(dict(run_id=folder.name))
    assert path.read_bytes() == b'{"status":"prior"}' and not calls

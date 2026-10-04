"""Hermetic original-route task protocol controls; no model/GPU evidence."""

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import original_task_prototype as runtime
from _local_artifacts import TASK_PROTOTYPE_INPUTS, require_local_artifact


def test_cost_free_preflight_preserves_panel_and_fixed_unfiltered_protocol():
    require_local_artifact(TASK_PROTOTYPE_INPUTS)
    inputs = (runtime.ROOT / "runs/task-prototype-prelaunch/inputs.json").read_bytes()
    value = runtime.preflight(inputs)
    assert value["panel"] == [
        dict(case, route="unfiltered", top_k=-1, top_p=1.0)
        for case in runtime.old.input_panel(inputs)[1]
    ]
    assert len(value["panel"]) == 12
    assert value["plan"]["total_requests"] == 24
    assert value["plan"]["sampling"]["top_k"] == -1
    assert value["plan"]["sampling"]["top_p"] == 1
    assert value["plan"]["work_seconds"] == 750
    assert value["plan"]["platform_seconds"] == 900
    import subprocess

    checked = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys;sys.path.insert(0,'scripts');import original_task_prototype;"
            "assert 'modal' not in sys.modules;"
            "assert not any('native_worker_patch' in n or 'dflash_native_verifier' in n "
            "for n in sys.modules)",
        ],
        cwd=runtime.ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    assert checked.returncode == 0
    assert runtime.validate_submission(value, inputs) == value["panel"]
    value["plan"]["sampling"]["top_p"] = 0.95
    with pytest.raises(ValueError, match="protocol differs"):
        runtime.validate_submission(value, inputs)


def compact_fixture(tmp_path):
    spec = importlib.util.spec_from_file_location(
        "task_compact_fixture", Path(__file__).with_name("test_original_verifier_model_probe.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    panel, response, full = module.fixture()
    panel["task"] = "exact_copy"
    response["meta_info"] = {
        "spec_verify_ct": 1,
        "spec_num_correct_drafts": 1,
        "spec_num_proposed_drafts": 7,
    }
    compact = [
        {"stage": "observer_install", "payload": {}, "context": None, "block": None},
        {
            "stage": "worker_binding",
            "payload": {
                "worker_substitution": False,
                "proposal_intervention": False,
                "rng_intervention": False,
            },
            "context": None,
            "block": None,
        },
    ]
    for event in full:
        stage = event["stage"]
        if stage not in {
            "accept_entry",
            "accept_exit",
            "chain_entry",
            "chain_exit",
            "free_entry",
            "free_exit",
            "selector_cleanup",
            "worker_exit",
            "state_commit_exit",
        }:
            continue
        payload = {k: v.tolist() for k, v in event["values"].items()}
        if stage == "chain_entry":
            payload["candidate_ids"] = payload.pop("candidates")
        if stage == "selector_cleanup":
            payload = {"positive_zero": True, "sparse_inputs_unchanged": True}
        if stage == "state_commit_exit":
            stage = "state_commit"
        compact.append(
            {
                "stage": stage,
                "payload": payload,
                "context": event["context"],
                "block": event["block"],
            }
        )
    compact.append(
        {
            "stage": "original_route",
            "context": full[1]["context"],
            "block": None,
            "payload": {"failed_predicates": []},
        }
    )
    names = [
        "DFlashWorkerV2.forward_batch_generation",
        "DFlashWorkerV2._accept_block",
        "DFlashWorkerV2._selector_sampling_accept",
        "DFlashWorkerV2._propose_selector_block",
        "DFlashWorkerV2._update_target_mamba_state_after_verify",
        "CandidateSelector.sample_path",
        "selector_walk_triton",
        "chain_speculative_sampling_triton",
        "_accept_sampling_core",
        "accept_sampling",
        "SoftmaxTemp.torch",
    ]
    compact += [
        {"stage": "source_hook", "payload": {"callable": {"qualname": name}}, "context": None}
        for name in names
    ]
    compact.append({"stage": "constructor_binding", "payload": {}, "context": None})
    return panel, response, compact


def save_events(tmp_path, events):
    root = tmp_path / "speculative/events"
    root.mkdir(parents=True, exist_ok=True)
    digest = runtime.old.digest((runtime.ROOT / "scripts/original_task_observer.py").read_bytes())
    (tmp_path / "source.json").write_text(
        json.dumps({"files": {"scripts/original_task_observer.py": digest}})
    )
    headers = [
        e
        for e in events
        if e["stage"]
        in {"observer_install", "source_hook", "constructor_binding", "worker_binding"}
    ]
    headers.sort(
        key=lambda e: {
            "observer_install": 0,
            "constructor_binding": 1,
            "source_hook": 2,
            "worker_binding": 3,
        }[e["stage"]]
    )
    body = [e for e in events if e not in headers]
    headers[0]["payload"]["sha256"] = digest
    context = next(e["context"] for e in body if e["stage"] == "accept_entry")
    ordered = (
        headers
        + [{"stage": "worker_entry", "context": context, "payload": {}, "block": None}]
        + body
    )
    for i, event in enumerate(ordered):
        (root / f"304-{i:07d}.json").write_text(json.dumps(event))


@pytest.mark.parametrize("fault", [None, "count", "bonus", "worker", "cleanup", "route"])
def test_compact_native_commit_and_counter_audit(tmp_path, fault):
    panel, response, events = compact_fixture(tmp_path)
    if fault == "count":
        next(e for e in events if e["stage"] == "chain_exit")["payload"]["accept_token_num"] = [7]
    elif fault == "bonus":
        next(e for e in events if e["stage"] == "free_exit")["payload"]["bonus"] = [9]
    elif fault == "worker":
        next(e for e in events if e["stage"] == "worker_exit")["payload"]["new_seq_lens"] = [99]
    elif fault == "cleanup":
        next(e for e in events if e["stage"] == "selector_cleanup")["payload"]["positive_zero"] = (
            False
        )
    elif fault == "route":
        next(e for e in events if e["stage"] == "original_route")["payload"][
            "failed_predicates"
        ] = ["draft_exact_class"]
    save_events(tmp_path, events)
    if fault:
        with pytest.raises(ValueError):
            runtime.audit_original(tmp_path, [panel], {"case": response})
    else:
        assert (
            runtime.audit_original(tmp_path, [panel], {"case": response})["case"]["accepted_drafts"]
            == 1
        )


def test_raw_response_is_durable_before_parser_failure(tmp_path):
    primary = ValueError("invalid native body")
    calls = []

    class Client:
        def generate(self, request, **kwargs):
            assert request.protocol == "original_unfiltered"
            kwargs["capture_response"](200, b"malformed original body")
            raise primary

    panel = {"rid": "case", "input_ids": [1, 2]}
    with pytest.raises(ValueError) as caught:
        runtime.capture_attempt(
            tmp_path,
            panel,
            True,
            runtime.time.monotonic() + 10,
            Client(),
            None,
            SimpleNamespace(commit=lambda: calls.append("commit")),
        )
    assert caught.value is primary
    assert (tmp_path / "case-response.body").read_bytes() == b"malformed original body"
    assert len(calls) == 2


def test_expired_shared_deadline_never_starts_engine_or_creates_run(tmp_path, monkeypatch):
    require_local_artifact(TASK_PROTOTYPE_INPUTS)
    inputs = (runtime.ROOT / "runs/task-prototype-prelaunch/inputs.json").read_bytes()
    source = dict(runtime.preflight(inputs), run_id="deadline-control")
    monkeypatch.setattr(runtime, "REMOTE_ROOT", tmp_path)
    started = []
    monkeypatch.setattr(runtime, "run_phase", lambda *a, **k: started.append(a))
    with pytest.raises(TimeoutError):
        runtime.run(source, inputs, SimpleNamespace(commit=lambda: None), deadline=0)
    assert started == []
    assert not (tmp_path / "deadline-control").exists()


def test_incomplete_staging_failure_archives_failed_status_and_commits(tmp_path, monkeypatch):
    require_local_artifact(TASK_PROTOTYPE_INPUTS)
    inputs = (runtime.ROOT / "runs/task-prototype-prelaunch/inputs.json").read_bytes()
    source = dict(runtime.preflight(inputs), run_id="staging-control", staged_files={})
    monkeypatch.setattr(runtime, "REMOTE_ROOT", tmp_path)
    commits = []
    with pytest.raises(ValueError, match="closure is incomplete"):
        runtime.run(source, inputs, SimpleNamespace(commit=lambda: commits.append(1)))
    status = json.loads((tmp_path / "staging-control/status.json").read_text())
    assert status["status"] == "failed"
    assert all(a["status"] == "unattempted" for a in status["attempts"].values())
    assert commits


@pytest.mark.parametrize("patch_failure", [True, False])
def test_patch_or_restore_fault_preserves_primary_and_attempts_all_cleanup(
    tmp_path, monkeypatch, patch_failure
):
    require_local_artifact(TASK_PROTOTYPE_INPUTS)
    inputs = (runtime.ROOT / "runs/task-prototype-prelaunch/inputs.json").read_bytes()
    source = dict(runtime.preflight(inputs), run_id="cleanup-control")
    package = tmp_path / "package"
    package.mkdir()
    import specdec_robustness.target_constructor_patch as patch

    installed = package / patch.RELATIVE
    installed.parent.mkdir(parents=True)
    installed.write_bytes(b"original")
    calls = []
    primary = OSError(
        "constructor final evidence failed" if patch_failure else "constructor rollback failed"
    )
    monkeypatch.setattr(runtime, "REMOTE_ROOT", tmp_path / "results")
    monkeypatch.setattr(
        runtime.importlib.util,
        "find_spec",
        lambda name: SimpleNamespace(origin=str(package / "__init__.py")),
    )
    real_import = runtime.importlib.import_module
    monkeypatch.setattr(
        runtime.importlib,
        "import_module",
        lambda name: SimpleNamespace() if name == "torch" else real_import(name),
    )
    monkeypatch.setattr(runtime.old, "audit_native_sources", lambda *a: {"original": "hash"})
    monkeypatch.setattr(runtime.diagnostic, "guard_simulation_source", lambda *a: None)
    monkeypatch.setattr(
        runtime.diagnostic,
        "sibling",
        lambda name: SimpleNamespace(
            runtime=lambda *a: None, pinned_runtime_sources=lambda *a: None
        ),
    )
    monkeypatch.setattr(runtime.old, "verify_tokenizer", lambda *a: object())
    monkeypatch.setattr(runtime, "run_phase", lambda root, phase, *a: calls.append(phase) or {})

    def baseline(package, root, applied):
        applied.append(("gdn", "fake.py"))

    monkeypatch.setattr(runtime.diagnostic, "apply_baseline", baseline)

    def apply(*a, **k):
        installed.write_bytes(b"candidate")
        if patch_failure:
            raise primary

    monkeypatch.setattr(runtime, "apply_target_constructor", apply)

    def rollback(*a, **k):
        calls.append("constructor rollback")
        raise primary if not patch_failure else OSError("secondary rollback failure")

    monkeypatch.setattr(runtime, "rollback_target_constructor", rollback)

    def restore(*a):
        calls.append("baseline restore")

    monkeypatch.setattr(runtime.diagnostic, "restore_baseline", restore)
    monkeypatch.setattr(runtime, "audit_original", lambda *a: {})
    monkeypatch.setattr(runtime, "summarize", lambda *a: {"status": "task_collection_complete"})
    storage = SimpleNamespace(commit=lambda: calls.append("commit"))
    with pytest.raises(OSError) as caught:
        runtime.run(source, inputs, storage)
    assert caught.value is primary
    assert "constructor rollback" in calls and "baseline restore" in calls
    assert calls[-1] == "commit"
    status = json.loads((tmp_path / "results/cleanup-control/status.json").read_text())
    assert status["status"] == "failed" and status["error"] == str(primary)


def test_expired_phase_never_starts_subprocess(tmp_path, monkeypatch):
    starts = []
    monkeypatch.setattr(runtime.subprocess, "Popen", lambda *a, **k: starts.append(a))
    with pytest.raises(TimeoutError):
        runtime.run_phase(
            tmp_path, "target_only", [], 0, SimpleNamespace(commit=lambda: None), {}, None
        )
    assert starts == []


@pytest.mark.parametrize(
    "fault",
    [
        None,
        "bad_sha",
        "duplicate_hook",
        "extra_active_pid",
        "idle_model_record",
        "malformed_filename",
        "duplicate_install",
        "sequence_gap",
        "idle_nonzero_sequence",
    ],
)
def test_realistic_five_bootstrap_pids_require_unique_active_model_owner(tmp_path, fault):
    panel, response, events = compact_fixture(tmp_path)
    save_events(tmp_path, events)
    directory = tmp_path / "speculative/events"
    install = json.loads((directory / "304-0000000.json").read_text())
    for pid in (275, 303, 305, 470):
        (directory / f"{pid}-0000000.json").write_text(json.dumps(install))
    if fault == "bad_sha":
        install["payload"]["sha256"] = "0" * 64
        (directory / "470-0000000.json").write_text(json.dumps(install))
    elif fault == "duplicate_hook":
        hook = next(
            json.loads(p.read_text())
            for p in directory.glob("304-*.json")
            if json.loads(p.read_text())["stage"] == "source_hook"
        )
        (directory / "304-9999999.json").write_text(json.dumps(hook))
    elif fault == "extra_active_pid":
        for path in list(directory.glob("304-*.json")):
            (directory / path.name.replace("304-", "999-")).write_bytes(path.read_bytes())
    elif fault == "idle_model_record":
        (directory / "470-0000001.json").write_text(
            json.dumps({"stage": "worker_binding", "payload": {}})
        )
    elif fault == "malformed_filename":
        (directory / "304-0000000.json").rename(directory / "0304-0000000.json")
    elif fault == "sequence_gap":
        (directory / "304-0000001.json").unlink()
    elif fault == "idle_nonzero_sequence":
        (directory / "470-0000000.json").rename(directory / "470-0000001.json")
    elif fault == "duplicate_install":
        (directory / "470-0000001.json").write_text(json.dumps(install))
    if fault:
        with pytest.raises(ValueError):
            runtime.audit_original(tmp_path, [panel], {"case": response})
    else:
        runtime.audit_original(tmp_path, [panel], {"case": response})
        coverage = json.loads((tmp_path / "observer-process-coverage.json").read_text())
        assert coverage == {
            "active_worker_pid": 304,
            "installation_pids": [275, 303, 304, 305, 470],
            "active_source_hooks": 11,
            "inactive_pids_install_only": True,
        }

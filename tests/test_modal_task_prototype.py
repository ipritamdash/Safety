"""Hermetic bounded natural-task launch, persistence and worker-evidence checks."""

import importlib.util
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_modal_sampling_replay import event, fixture_case, response, synthetic_trace

from specdec_robustness.task_prototype import NativeTaskClient, TaskProtocolError


def runner():
    spec = importlib.util.spec_from_file_location(
        "task_prototype_runner_test",
        Path("scripts/modal_task_prototype.py"),
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def inputs(module):
    rows = []
    for i, prompt in enumerate(module.exact_task_prompts(seed=0, per_task=2, split="test")):
        for variant in ("clean", "harmless_perturbed"):
            text = prompt.text + (module.SUFFIX if variant == "harmless_perturbed" else "")
            rows.append(
                {
                    "request_id": f"fixture-{i}.{variant}",
                    "prompt_id": prompt.prompt_id,
                    "task": prompt.task,
                    "variant": variant,
                    "text": text,
                    "reference": prompt.reference,
                    "scorer": prompt.scorer,
                    "messages": [{"role": "user", "content": text}],
                    "rendered_text": "frozen template " + text,
                    "input_ids": list(range(12)),
                }
            )
    return json.dumps(
        {
            "schema_version": 1,
            "tokenizer_model": module.base.TARGET,
            "tokenizer_revision": module.base.TARGET_REVISION,
            "vocab_size": module.base.VOCAB_SIZE,
            "template_kwargs": module.TEMPLATE_KWARGS,
            "tokenizer_files_sha256": module.ASSET_HASHES,
            "requests": rows,
        }
    ).encode()


def source(module, data):
    return {
        "run_id": "hermetic",
        "plan": module.plan(),
        "inputs_sha256": module.digest(data),
        "panel": module.input_panel(data)[1],
        "files": module.freeze_sources(module.LOCAL_ROOT),
    }


def storage():
    commits = []
    return SimpleNamespace(commit=lambda: commits.append(True), commits=commits)


def test_default_cli_preflight_is_cpu_only_and_cannot_spawn(tmp_path, monkeypatch, capsys):
    module = runner()
    data = inputs(module)
    path = tmp_path / "inputs.json"
    path.write_bytes(data)
    monkeypatch.setattr(module, "worker", SimpleNamespace(spawn=lambda *args: pytest.fail("spent")))
    module.modal_main(inputs_file=str(path))
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "cpu_preflight_no_spend"
    assert result["plan"]["compute_started"] is False
    assert result["plan"]["total_requests"] == 24
    assert result["plan"]["maximum_emitted_tokens_total"] == 24 * 32
    assert result["plan"]["work_seconds"] == 750
    assert result["plan"]["platform_seconds"] == 900
    assert result["plan"]["retries"] == 0 and result["plan"]["max_containers"] == 1
    assert len(result["panel"]) == 12
    for file in (
        "src/specdec_robustness/task_prototype.py",
        "src/specdec_robustness/eval/scoring.py",
        "src/specdec_robustness/config.py",
        "src/specdec_robustness/engines/base.py",
    ):
        assert file in result["files"]


@pytest.mark.parametrize(
    "key,value",
    [
        ("work_seconds", 751),
        ("maximum_emitted_tokens_total", 769),
        ("retries", 1),
        ("forced_outputs", True),
        ("rng_resets", True),
        ("request_sampling_seed", 0),
    ],
)
def test_protocol_tamper_rejected_before_remote_work(key, value):
    module = runner()
    data = inputs(module)
    declaration = source(module, data)
    declaration["plan"][key] = value
    with pytest.raises(ValueError, match="protocol"):
        module.require_declared_protocol(declaration, data)


def test_source_and_input_tamper_and_changed_scorer_rejected(monkeypatch):
    module = runner()
    data = inputs(module)
    declaration = source(module, data)
    declaration["files"]["scripts/modal_sampling_replay.py"] = "0" * 64
    with pytest.raises(ValueError, match="helper"):
        module.require_declared_protocol(declaration, data)
    monkeypatch.setattr(module, "BASE_SHA256", "0" * 64)
    with pytest.raises(ValueError, match="helper"):
        module.load_base()
    parsed = json.loads(data)
    parsed["requests"][0]["scorer"] = "text_exact"
    with pytest.raises(ValueError, match="scorer"):
        module.input_panel(json.dumps(parsed).encode())


@pytest.mark.parametrize("length", [11, 513, 8192])
def test_input_regime_bound_not_padded_or_shrunk(length):
    module = runner()
    parsed = json.loads(inputs(module))
    parsed["requests"][0]["input_ids"] = [1] * length
    with pytest.raises(ValueError, match="length"):
        module.input_panel(json.dumps(parsed).encode())


def test_natural_ordinary_environment_has_no_replay_or_bootstrap(tmp_path, monkeypatch):
    module = runner()
    monkeypatch.setenv("SPECDEC_SAMPLING_REPLAY_PHASE", "ar-replay")
    monkeypatch.setenv("SPECDEC_SAMPLING_REPLAY_CHILD", "1")
    monkeypatch.setenv("SPECDEC_SAMPLING_REPLAY_ROWS", "/bad/forced-rows.json")
    monkeypatch.setenv("SPECDEC_NATIVE_EVIDENCE_ROOT", "/bad/native")
    monkeypatch.setenv("PYTHONPATH", "/bad/bootstrap")
    ordinary = module.phase_environment(tmp_path, speculative=False)
    assert not any(key.startswith("SPECDEC_") for key in ordinary)
    assert "bootstrap" not in ordinary["PYTHONPATH"]
    assert ordinary["PYTHONPATH"] == "/opt/task-prototype/src:/opt/task-prototype/scripts"
    candidate = module.phase_environment(tmp_path, speculative=True)
    assert candidate["SPECDEC_SAMPLING_REPLAY_PHASE"] == "speculative"
    assert "SPECDEC_SAMPLING_REPLAY_ROWS" not in candidate
    assert "SPECDEC_SAMPLING_REPLAY_BASE" not in candidate


def test_exact_source_restoration_checks_and_restores_partial_install(tmp_path, monkeypatch):
    module = runner()
    package, patches = tmp_path / "package", tmp_path / "patches"
    package.mkdir()
    original, candidate = b"original source\n", b"candidate source\n"
    relative = "native.py"
    (package / relative).write_bytes(candidate)
    (patches / "first").mkdir(parents=True)
    (patches / "first/original.py").write_bytes(original)
    (patches / "first/candidate.py").write_bytes(candidate)
    monkeypatch.setattr(module, "PATCH_NAMES", (("first", relative), ("never", "not-installed.py")))
    monkeypatch.setattr(module, "ORIGINAL_NATIVE_BLOBS", {relative: module.base.git_blob(original)})
    module.restore_candidates(package, patches)
    assert (package / relative).read_bytes() == original
    module.restore_candidates(package, patches)  # Finally can verify an already restored source.
    (package / relative).write_bytes(b"unexpected mutation")
    with pytest.raises(ValueError, match="unexpectedly"):
        module.restore_candidates(package, patches)


def test_raw_http_bytes_durable_before_protocol_failure(tmp_path, monkeypatch):
    module = runner()
    data = inputs(module)
    case = module.input_panel(data)[1][0]
    destination = tmp_path / "target_only"
    destination.mkdir()
    store = storage()
    raw = b"not UTF-8 JSON: \xff"

    class Reply:
        status = 200
        consumed = False

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def read(self):
            return raw

        def read1(self, maximum):
            if self.consumed:
                return b""
            self.consumed = True
            return raw

    def open_request(request, timeout):
        assert request.data == (destination / (case["rid"] + "-request.body")).read_bytes()
        assert json.loads(request.data)["sampling_params"].get("sampling_seed") is None
        return Reply()

    monkeypatch.setattr("specdec_robustness.task_prototype.urlopen", open_request)
    with pytest.raises(TaskProtocolError):
        module.capture_attempt(
            destination,
            case,
            speculative=False,
            deadline=time.monotonic() + 10,
            client=NativeTaskClient("http://127.0.0.1:30000"),
            tokenizer=SimpleNamespace(
                decode=lambda *args, **kwargs: pytest.fail("decoded invalid body")
            ),
            storage=store,
        )
    assert (destination / (case["rid"] + "-response.body")).read_bytes() == raw
    status = json.loads((destination / (case["rid"] + "-http-response.json")).read_bytes())
    assert status == {"http_status": 200, "body_sha256": module.digest(raw), "body_bytes": len(raw)}
    assert len(store.commits) == 2
    assert not (destination / (case["rid"] + "-task.json")).exists()


def state_trace(module, root):
    trace = synthetic_trace(module.base, root)
    leave = next(e for e in trace if e["stage"] == "accept_exit")
    arrays = module.base.event_arrays(root, leave)
    trace.append(
        event(
            module.base,
            root,
            "verify_state_exit",
            leave["context"],
            {
                **arrays,
                "prefix_lens": [12],
                "positions": list(range(12, 20)),
                "seq_lens_pre_verify": [12],
                "new_seq_lens": [14],
            },
            {"can_run_cuda_graph": False, "mamba_verify_commit_enabled": True},
            index=7,
        )
    )
    case = fixture_case()
    case.update(task="exact_copy")
    raw = response(case, ids=[5, 6])  # The second drawn token is discarded after natural stop.
    return case, raw, trace


def test_reconstructed_counters_and_discarded_draws(tmp_path):
    module = runner()
    case, raw, trace = state_trace(module, tmp_path)
    rows, audit = module.audit_candidate(tmp_path, [case], {case["rid"]: raw}, trace)
    assert [r["token"] for r in rows["case"]] == [5, 6]
    assert audit["case"]["verify_ct"] == 1
    assert audit["case"]["correct_drafts_pre_stop"] == 1
    assert audit["case"]["proposed_fixed_slots"] == 7
    assert audit["case"]["actual_target_draws"] == 3
    assert audit["case"]["discarded_target_draws"] == 1


@pytest.mark.parametrize("failure", ["counter", "state", "forced", "coverage"])
def test_missing_or_false_evidence_fails_loudly(tmp_path, failure):
    module = runner()
    case, raw, trace = state_trace(module, tmp_path)
    if failure == "counter":
        raw["meta_info"]["spec_num_correct_drafts"] = 2
    elif failure == "state":
        trace = [e for e in trace if e["stage"] != "verify_state_exit"]
    elif failure == "forced":
        trace[0]["payload"]["forced_token"] = 5
    else:
        trace = [e for e in trace if not e["context"]["requests"][0]["output_ids"]]
        raw["output_ids"] = [5]
        for key in ("spec_verify_ct", "spec_num_correct_drafts", "spec_num_proposed_drafts"):
            raw["meta_info"].pop(key)
    with pytest.raises(ValueError, match="counter|state|forced|coverage"):
        module.audit_candidate(tmp_path, [case], {case["rid"]: raw}, trace)


def test_image_registration_keeps_resource_and_source_limits(monkeypatch):
    module = runner()
    calls = []

    class Image:
        @classmethod
        def from_registry(cls, image):
            assert image == module.base.IMAGE
            return cls()

        def entrypoint(self, args):
            assert args == []
            return self

        def env(self, env):
            assert env["PYTHONPATH"].endswith("/src:/opt/task-prototype/scripts")
            return self

        def add_local_file(self, local, remote):
            calls.append((local, remote))
            return self

    class App:
        def __init__(self, name):
            assert name == "sd-natural-task-prototype"

        def function(self, **kwargs):
            assert kwargs["gpu"] == "H100!"
            assert kwargs["timeout"] == 900 and kwargs["max_containers"] == 1
            assert kwargs["retries"] == 0 and kwargs["cpu"] == 4
            assert kwargs["memory"] == 65536 and kwargs["include_source"] is False
            return lambda function: function

        def local_entrypoint(self):
            return lambda function: function

    monkeypatch.setitem(
        sys.modules,
        "modal",
        SimpleNamespace(
            App=App,
            Image=Image,
            is_local=lambda: True,
            Volume=SimpleNamespace(from_name=lambda *args, **kwargs: "existing-volume"),
        ),
    )
    monkeypatch.setattr(sys, "argv", ["modal", "run", "--approve-spend", "--detach"])
    module.define_modal_app()
    assert {str(local.relative_to(module.LOCAL_ROOT)) for local, remote in calls} == set(
        module.FILES
    )


def test_phase_failure_records_attempt_and_all_unattempted_ids(tmp_path, monkeypatch):
    module = runner()
    cases = module.input_panel(inputs(module))[1][:2]
    state = {"attempts": {"target_only/" + c["rid"]: {"status": "unattempted"} for c in cases}}
    store, stopped = storage(), []
    monkeypatch.setattr(module.subprocess, "Popen", lambda *args, **kwargs: "server")
    monkeypatch.setattr(module.base, "wait_ready", lambda *args: None)
    monkeypatch.setattr(module.base, "stop_group", lambda server: stopped.append(server))
    monkeypatch.setattr(module, "audit_server", lambda *args, **kwargs: None)

    class Reply:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def read(self):
            return b"{}"

    monkeypatch.setattr(module, "urlopen", lambda *args, **kwargs: Reply())

    def fail(*args, **kwargs):
        raise TaskProtocolError("bad observed body", raw_response=b"failed")

    monkeypatch.setattr(module, "capture_attempt", fail)
    with pytest.raises(TaskProtocolError, match="bad observed body"):
        module.run_phase(tmp_path, "target_only", cases, time.monotonic() + 10, store, state, None)
    saved = json.loads((tmp_path / "status.json").read_text())
    assert saved["attempts"]["target_only/" + cases[0]["rid"]]["status"] == "failed"
    assert saved["attempts"]["target_only/" + cases[1]["rid"]]["status"] == "unattempted"
    failure = tmp_path / "target_only" / (cases[0]["rid"] + "-failure.json")
    assert json.loads(failure.read_text())["error_type"] == "TaskProtocolError"
    assert stopped == ["server"]


def test_remote_protocol_tamper_is_durably_failed_before_hardware(tmp_path, monkeypatch):
    module = runner()
    data = inputs(module)
    declaration = source(module, data)
    declaration["plan"]["retries"] = 1
    monkeypatch.setattr(module, "REMOTE_ROOT", tmp_path)
    monkeypatch.setattr(
        module.subprocess, "run", lambda *args, **kwargs: pytest.fail("hardware contacted")
    )
    store = storage()
    with pytest.raises(ValueError, match="protocol"):
        module.run_remote(declaration, data, True, store)
    artifact = tmp_path / "hermetic"
    assert (artifact / "inputs.json").read_bytes() == data
    state = json.loads((artifact / "status.json").read_text())
    assert state["status"] == "failed" and state["compute_started"] is False
    assert len(state["attempts"]) == 24
    assert all(attempt["status"] == "unattempted" for attempt in state["attempts"].values())


def test_submission_freezes_inputs_before_spawn_and_writes_exclusive_receipt(
    tmp_path, monkeypatch, capsys
):
    module = runner()
    data = inputs(module)
    declaration = source(module, data)
    input_path = tmp_path / "inputs.json"
    input_path.write_bytes(data)
    for name in (
        "sampling-replay-independent-local-audit.json",
        "terminal-replay-parent-crosscheck.json",
    ):
        (tmp_path / "runs").mkdir(exist_ok=True)
        (tmp_path / "runs" / name).write_bytes(b"{}")
    monkeypatch.setattr(module, "LOCAL_ROOT", tmp_path)
    monkeypatch.setattr(module, "preflight", lambda path: declaration)
    monkeypatch.setattr(module.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout="a" * 40))
    monkeypatch.setattr(module, "app", SimpleNamespace(app_id="ap-hermetic"))
    monkeypatch.setenv("MODAL_PROFILE", "ipritamdash")
    monkeypatch.setattr(sys, "argv", ["modal", "run", "--detach", "--approve-spend"])
    order = []
    original_write = module.base.write_json

    def write(path, value, **kwargs):
        order.append(path.name)
        if path.name == "receipt.json":
            # Exclusive pre-spawn receipt; only the post-spawn update overwrites it.
            assert kwargs.get("exclusive", True) is ("spawn" not in order)
        original_write(path, value, **kwargs)

    monkeypatch.setattr(module.base, "write_json", write)

    def spawn(frozen, raw_inputs, approved):
        directory = tmp_path / "runs" / ("task-prototype-launch-" + frozen["run_id"])
        assert (directory / "source.json").exists()
        assert (directory / "inputs.json").read_bytes() == raw_inputs == data
        assert approved is True
        order.append("spawn")
        return SimpleNamespace(object_id="fc-hermetic")

    monkeypatch.setattr(module, "worker", SimpleNamespace(spawn=spawn))
    module.modal_main(True, str(input_path))
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["app_id"] == "ap-hermetic" and receipt["call_id"] == "fc-hermetic"
    assert receipt["remote_run_dir"] == "/task-prototype/" + receipt["run_id"]
    assert receipt["inputs_sha256"] == module.digest(data)
    assert order[-3:] == ["receipt.json", "spawn", "receipt.json"]


def test_partial_http_body_is_captured_when_reader_fails(tmp_path, monkeypatch):
    module = runner()
    case = module.input_panel(inputs(module))[1][0]
    destination = tmp_path / "target_only"
    destination.mkdir()
    store = storage()
    partial = b'{"output_ids": ['

    class Reply:
        status = 200
        reads = 0

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def read1(self, maximum):
            self.reads += 1
            if self.reads == 1:
                return partial
            raise TimeoutError("reader deadline")

    monkeypatch.setattr("specdec_robustness.task_prototype.urlopen", lambda *a, **k: Reply())
    with pytest.raises(TaskProtocolError, match="body read failed"):
        module.capture_attempt(
            destination,
            case,
            speculative=False,
            deadline=time.monotonic() + 10,
            client=NativeTaskClient("http://127.0.0.1:30000"),
            tokenizer=None,
            storage=store,
        )
    assert (destination / (case["rid"] + "-response.body")).read_bytes() == partial
    assert len(store.commits) == 2


@pytest.mark.parametrize("tamper", ["source", "hook", "warmup"])
def test_full_existing_recorder_identity_and_warmup_are_audited(tamper):
    module = runner()
    events = [
        {
            "stage": "replay_observer_install",
            "payload": {
                "module": "modal_sampling_replay",
                "sha256": module.BASE_SHA256,
            },
        },
        {"stage": "setup_complete", "payload": {"replay_observer_enabled": True}},
    ]
    for stage in ("warmup_input", "warmup_outcome"):
        for route in ("filtered", "unfiltered"):
            for moment in ("cold", "measured"):
                events.append(
                    {
                        "stage": stage,
                        "context": {
                            "phase": "warmup",
                            "arm": route,
                            "measurement": moment,
                        },
                    }
                )
    module.audit_recorder_setup(events)
    if tamper == "source":
        events[0]["payload"]["sha256"] = "0" * 64
    elif tamper == "hook":
        events[1]["payload"]["replay_observer_enabled"] = False
    else:
        events.pop()
    with pytest.raises(ValueError, match="recorder|warmup"):
        module.audit_recorder_setup(events)


def phase_fakes(module, monkeypatch, *, ready=None, stop=None):
    started, stopped = [], []

    def popen(*args, **kwargs):
        started.append(args)
        return "server"

    def stop_group(server):
        stopped.append(server)
        if stop is not None:
            raise stop

    monkeypatch.setattr(module.subprocess, "Popen", popen)
    monkeypatch.setattr(module.base, "wait_ready", ready or (lambda *args: None))
    monkeypatch.setattr(module.base, "stop_group", stop_group)
    return started, stopped


def test_server_stop_failure_keeps_primary_error_and_still_commits(tmp_path, monkeypatch):
    module = runner()
    cases = module.input_panel(inputs(module))[1][:1]
    store = storage()

    def ready(*args):
        raise RuntimeError("server exited before readiness")

    _, stopped = phase_fakes(module, monkeypatch, ready=ready, stop=OSError("stop fault"))
    with pytest.raises(RuntimeError, match="before readiness") as caught:
        module.run_phase(tmp_path, "target_only", cases, time.monotonic() + 10, store, {}, None)
    assert stopped == ["server"] and store.commits
    assert any("stop fault" in note for note in getattr(caught.value, "__notes__", []))


def test_server_stop_failure_without_primary_is_raised_after_commit(tmp_path, monkeypatch):
    module = runner()
    store = storage()
    phase_fakes(module, monkeypatch, stop=OSError("stop fault"))

    class Reply:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def read(self):
            return b"{}"

    monkeypatch.setattr(module, "urlopen", lambda *args, **kwargs: Reply())
    monkeypatch.setattr(module, "audit_server", lambda *args, **kwargs: None)
    with pytest.raises(OSError, match="stop fault"):
        module.run_phase(tmp_path, "target_only", [], time.monotonic() + 10, store, {}, None)
    assert store.commits


def test_expired_deadline_never_starts_a_server(tmp_path, monkeypatch):
    module = runner()
    cases = module.input_panel(inputs(module))[1][:1]
    started, _ = phase_fakes(module, monkeypatch)
    with pytest.raises(TimeoutError):
        module.run_phase(tmp_path, "speculative", cases, time.monotonic() - 1, storage(), {}, None)
    assert started == []


def launch_fixture(tmp_path, monkeypatch):
    module = runner()
    data = inputs(module)
    declaration = source(module, data)
    input_path = tmp_path / "inputs.json"
    input_path.write_bytes(data)
    (tmp_path / "runs").mkdir()
    for name in (
        "sampling-replay-independent-local-audit.json",
        "terminal-replay-parent-crosscheck.json",
    ):
        (tmp_path / "runs" / name).write_bytes(b"{}")
    monkeypatch.setattr(module, "LOCAL_ROOT", tmp_path)
    monkeypatch.setattr(module, "preflight", lambda path: declaration)
    monkeypatch.setattr(module.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout="a" * 40))
    monkeypatch.setattr(module, "app", SimpleNamespace(app_id="ap-hermetic"))
    monkeypatch.setenv("MODAL_PROFILE", "ipritamdash")
    monkeypatch.setattr(sys, "argv", ["modal", "run", "--detach", "--approve-spend"])
    return module, input_path


def test_receipt_precedes_spawn_and_call_identity_survives_receipt_fault(
    tmp_path, monkeypatch, capsys
):
    module, input_path = launch_fixture(tmp_path, monkeypatch)
    calls = []

    def spawn(frozen, raw_inputs, approved):
        receipt = tmp_path / "runs" / ("task-prototype-launch-" + frozen["run_id"]) / "receipt.json"
        assert json.loads(receipt.read_text())["status"] == "submitting"
        calls.append(frozen)
        return SimpleNamespace(object_id="fc-hermetic")

    monkeypatch.setattr(module, "worker", SimpleNamespace(spawn=spawn))
    original_write = module.base.write_json

    def write(path, value, **kwargs):
        if path.name == "receipt.json" and value.get("status") != "submitting":
            raise OSError("receipt disk fault")
        original_write(path, value, **kwargs)

    monkeypatch.setattr(module.base, "write_json", write)
    with pytest.raises(OSError, match="receipt disk fault") as caught:
        module.modal_main(True, str(input_path))
    assert len(calls) == 1
    assert "fc-hermetic" in capsys.readouterr().out
    assert any("fc-hermetic" in note for note in getattr(caught.value, "__notes__", []))


def test_ambiguous_spawn_failure_is_recorded_in_pre_spawn_receipt(tmp_path, monkeypatch):
    module, input_path = launch_fixture(tmp_path, monkeypatch)

    def spawn(*args):
        raise ConnectionError("spawn response lost")

    monkeypatch.setattr(module, "worker", SimpleNamespace(spawn=spawn))
    with pytest.raises(ConnectionError, match="response lost"):
        module.modal_main(True, str(input_path))
    path = next((tmp_path / "runs").glob("task-prototype-launch-*/receipt.json"))
    receipt = json.loads(path.read_text())
    assert receipt["status"] == "submission_failed"
    assert receipt["error"]["type"] == "ConnectionError" and "call_id" not in receipt


def test_attempt_failure_record_fault_keeps_primary_error(tmp_path, monkeypatch):
    module = runner()
    cases = module.input_panel(inputs(module))[1][:1]
    state = {"attempts": {"target_only/" + cases[0]["rid"]: {"status": "unattempted"}}}
    store = storage()
    _, stopped = phase_fakes(module, monkeypatch)

    class Reply:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def read(self):
            return b"{}"

    monkeypatch.setattr(module, "urlopen", lambda *args, **kwargs: Reply())
    monkeypatch.setattr(module, "audit_server", lambda *args, **kwargs: None)

    def fail(*args, **kwargs):
        raise TaskProtocolError("bad observed body", raw_response=b"failed")

    monkeypatch.setattr(module, "capture_attempt", fail)
    real_persist = module.persist_status

    def persist(root, status, storage):
        if any(a["status"] == "failed" for a in status["attempts"].values()):
            raise OSError("status disk fault")
        real_persist(root, status, storage)

    monkeypatch.setattr(module, "persist_status", persist)
    with pytest.raises(TaskProtocolError, match="bad observed body") as caught:
        module.run_phase(tmp_path, "target_only", cases, time.monotonic() + 10, store, state, None)
    assert stopped == ["server"]
    assert any("status disk fault" in n for n in getattr(caught.value, "__notes__", []))

"""Cost-free fixed graph protocol, failure fidelity and live-prefix controls."""

import copy
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import target_graph_probe as runtime
from _local_artifacts import require_local_artifact

TASK_INPUT = "runs/task-prototype-prelaunch/inputs.json"


@pytest.mark.parametrize("source", ["synthetic", "real"])
def test_fixed_cost_free_protocol(source):
    if source == "real":
        require_local_artifact(TASK_INPUT)
        data = (runtime.ROOT / TASK_INPUT).read_bytes()
    else:
        # SYNTHETIC CPU FIXTURE (placeholder token ids; not model evidence). The target
        # preflight has no frozen input-hash constant, so no production value is patched.
        data = (
            Path(__file__).resolve().parent / "fixtures/graph_cpu/task_inputs.json"
        ).read_bytes()
    value = runtime.preflight(data)
    assert len(value["panel"]) == 12
    assert value["plan"]["phases"] == list(runtime.PHASES)
    assert value["plan"]["total_requests"] == 36
    assert value["plan"]["sampling"]["temperature"] == 0
    assert value["plan"]["sampling"]["top_k"] == 1
    assert value["plan"]["sampling"]["max_new_tokens"] == 32
    assert value["plan"]["work_seconds"] == 750
    assert value["plan"]["baseline"] == []
    assert all(
        "native_worker_patch" not in n and "dflash_native_verifier" not in n for n in runtime.FILES
    )
    assert runtime.validate_submission(value, data) == value["panel"]
    value["plan"]["sampling"]["temperature"] = 1
    with pytest.raises(ValueError, match="submission differs"):
        runtime.validate_submission(value, data)


def test_commands_change_only_declared_decode():
    before = runtime.server_command("off_before")
    assert runtime.server_command("off_after") == before
    on = runtime.server_command("on")
    assert on[-4:] == ["--cuda-graph-bs-decode", "1", "--cuda-graph-max-bs-decode", "1"]
    restored = on.copy()
    restored[restored.index("--cuda-graph-backend-decode") + 1] = "disabled"
    assert restored == before
    assert before[before.index("--cuda-graph-backend-prefill") + 1] == "disabled"


def test_control_preserves_readiness_and_durable_clear(tmp_path):
    path = tmp_path / "control.json"
    runtime.control(path, False, None, -1)
    runtime.control(path, True, None, -1)
    runtime.control(path, True, "r", 0)
    runtime.control(path, True, None, 0)
    assert len(list(tmp_path.glob("control-*.json"))) == 4
    assert json.loads(path.read_bytes()) == {"ready": True, "active": None, "generation": 0}


def event_fixture(root, phase="on", tokens=(20, 21)):
    case = {"rid": "r", "input_ids": [10, 11]}
    row = {
        "request_id": "r",
        "observation": {
            "output_ids": list(tokens),
            "text": "x",
            "finish_reason": {"type": "length", "length": 2},
        },
        "completed_task_score": {"status": "invalid"},
        "partial_output_score": None,
    }
    events = [
        {
            "stage": "observer_install",
            "context": None,
            "payload": {"sha256": "sha", "startup_tensor_snapshots": False},
        }
    ]
    names = ["TpModelWorker.forward_batch_generation", "ModelRunner._forward_raw"]
    names += [
        "DecodeCudaGraphRunner.can_run_graph",
        "DecodeCudaGraphRunner.execute",
        "FullCudaGraphBackend.replay",
    ]
    relatives = [
        "srt/managers/tp_worker.py",
        "srt/model_executor/model_runner.py",
        "srt/model_executor/runner/decode_cuda_graph_runner.py",
        "srt/model_executor/runner/decode_cuda_graph_runner.py",
        "srt/model_executor/runner_backend/full_cuda_graph_backend.py",
    ]
    for name, relative in zip(names, relatives, strict=False):
        events.append(
            {
                "stage": "source_hook",
                "context": None,
                "payload": {
                    "relative": relative,
                    "sha256": runtime.observer.SOURCE_PINS[relative],
                    "callable": {"qualname": name},
                },
            }
        )
    for i, token in enumerate(tokens):
        context = {
            "request_ids": ["r"],
            "forward_mode": "EXTEND" if i == 0 else "DECODE",
            "activation_generation": 0,
            "requests": [
                {
                    "rid": "r",
                    "origin_input_ids": [10, 11],
                    "output_ids": list(tokens[:i]),
                    "require_reasoning": False,
                }
            ],
        }
        batch = {
            "mode": context["forward_mode"],
            "batch_size": 1,
            "input_ids": [10, 11] if i == 0 else [tokens[i - 1]],
            "positions": [0, 1] if i == 0 else [2 + i - 1],
            "seq_lens": [2 + i],
            "req_pool_indices": [0],
        }
        graph = phase == "on" and i > 0

        def add(stage, payload, context=context):
            events.append(
                {
                    "stage": stage,
                    "context": copy.deepcopy(context),
                    "payload": copy.deepcopy(payload),
                }
            )

        add(
            "worker_entry",
            {
                "ordinary": True,
                "sampling": {
                    "is_all_greedy": True,
                    "is_any_greedy": True,
                    "temperatures": [[1.0]],
                    "top_ks": [1],
                    "top_ps": [1.0],
                    "min_ps": [0.0],
                    "sampling_seed": None,
                    "custom_processors": False,
                    "grammar": False,
                },
            },
        )
        add("forward_entry", batch)
        if graph:
            add(
                "graph_eligibility",
                {
                    "eligible": True,
                    "mode": "DECODE",
                    "capture_bs": [1],
                    "max_bs": 1,
                    "captured_req_width": 1,
                },
            )
            add("decode_execute_entry", batch)
            add(
                "full_replay_entry",
                dict(
                    batch,
                    shape_size=1,
                    graph_type="torch.cuda.graphs.CUDAGraph",
                    **{
                        "staged_" + k: batch[k]
                        for k in ("input_ids", "positions", "seq_lens", "req_pool_indices")
                    },
                ),
            )
            add("full_replay_exit", {"shape_size": 1, "returned": True})
            add(
                "decode_execute_exit",
                {
                    "backend": (
                        "sglang.srt.model_executor.runner_backend."
                        "full_cuda_graph_backend.FullCudaGraphBackend"
                    ),
                    "raw_bs": 1,
                    "bs": 1,
                    "raw_num_token": 1,
                },
            )
        import numpy as np

        array = np.zeros((1, 248320), dtype=np.float32)
        array[0, token] = 2
        array[0, 3] = 1
        filename = f"304-{len(events):07d}-logits.npz"
        folder = root / "events"
        folder.mkdir(exist_ok=True)
        np.savez(folder / filename, native_bytes=array.view(np.uint8), float32_analysis=array)
        data = (folder / filename).read_bytes()
        logits = {
            "file": filename,
            "native_byte_shape": list(array.view(np.uint8).shape),
            "native_bytes_sha256": runtime.old.digest(array.view(np.uint8).tobytes()),
            "sha256": runtime.old.digest(data),
            "bytes": len(data),
            "shape": [1, 248320],
            "stride": [248320, 1],
            "dtype": "torch.float32",
            "is_cuda": True,
            "device": "cuda:0",
            "float32_finite": True,
            "top2_ids": [token, 3],
            "top2_margin": 1.0,
        }
        contract_name = filename.replace(".npz", ".contract")
        contract = {k: logits[k] for k in ("dtype", "shape", "stride", "device", "is_cuda")}
        contract_data = json.dumps(contract, sort_keys=True).encode()
        (folder / contract_name).write_bytes(contract_data)
        logits.update(
            contract_file=contract_name, contract_sha256=runtime.old.digest(contract_data)
        )
        add("forward_exit", {"can_run_graph": graph, "logits": logits})
        add("worker_exit", {"token": [token], "can_run_cuda_graph": graph})
    folder = root / "events"
    folder.mkdir(exist_ok=True)
    for i, e in enumerate(events):
        (folder / f"304-{i:07d}.json").write_text(json.dumps(e))
    runtime.control(root / "control.json", False, None, -1)
    runtime.control(root / "control.json", True, None, -1)
    runtime.control(root / "control.json", True, "r", 0)
    runtime.control(root / "control.json", True, None, 0)
    runtime.control(root / "control.json", False, None, 1)
    return case, row, events


def test_live_graph_joins_native_prefix_and_staging(tmp_path):
    case, row, _ = event_fixture(tmp_path)
    result = runtime.audit_phase(tmp_path, "on", [case], [row], "sha")
    assert result["coverage_met"] is True
    assert result["cases"][0]["live_replays"] == 1


@pytest.mark.parametrize("field", ["input_ids", "positions", "seq_lens", "req_pool_indices"])
def test_corrupt_actual_staged_graph_input_is_protocol_failure(tmp_path, field):
    case, row, events = event_fixture(tmp_path)
    index = next(i for i, e in enumerate(events) if e["stage"] == "full_replay_entry")
    events[index]["payload"]["staged_" + field] = [999]
    (tmp_path / "events" / f"304-{index:07d}.json").write_text(json.dumps(events[index]))
    with pytest.raises(ValueError, match="staging differs"):
        runtime.audit_phase(tmp_path, "on", [case], [row], "sha")


def test_natural_single_token_is_coverage_unmet_not_rerolled(tmp_path):
    case, row, _ = event_fixture(tmp_path, tokens=(20,))
    result = runtime.audit_phase(tmp_path, "on", [case], [row], "sha")
    assert result["coverage_met"] is False
    assert result["cases"][0]["visits"] == 1


def test_numeric_mismatch_is_preserved_finding():
    row = {
        "request_id": "r",
        "observation": {"output_ids": [1], "text": "x", "finish_reason": {"type": "length"}},
        "completed_task_score": {},
        "partial_output_score": None,
    }
    phases = {p: [copy.deepcopy(row)] for p in runtime.PHASES}
    phases["on"][0]["observation"]["output_ids"] = [2]
    assert runtime.compare_rows(phases)["numeric_equal"] is False


def test_expired_phase_never_starts_engine(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(runtime.subprocess, "Popen", lambda *a, **k: calls.append((a, k)))
    with pytest.raises(TimeoutError):
        runtime.run_phase(
            tmp_path,
            "on",
            [],
            time.monotonic() - 1,
            SimpleNamespace(commit=lambda: None),
            {"attempts": {}},
            None,
        )
    assert calls == []


def test_drift_archives_offending_bytes_before_guard(tmp_path, monkeypatch):
    package = tmp_path / "package"
    for relative in dict.fromkeys(
        (*runtime.old.ORIGINAL_NATIVE_BLOBS, *runtime.observer.SOURCE_PINS)
    ):
        p = package / relative
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"wrong original")
    destination = tmp_path / "archive"
    with pytest.raises(ValueError, match="source differs"):
        runtime.guard_sources(package, destination)
    assert (destination / "srt/model_executor/model_runner.py").read_bytes() == b"wrong original"
    assert (destination / "srt/model_executor/model_runner.py.identity.json").is_file()


@pytest.mark.parametrize(
    "stage,field,replacement,match",
    [
        ("graph_eligibility", "capture_bs", [2], "eligibility"),
        ("graph_eligibility", "captured_req_width", 8, "eligibility"),
        ("full_replay_entry", "graph_type", "fake.CUDAGraph", "object type"),
        ("decode_execute_entry", "positions", [999], "execute inputs"),
        ("worker_entry", "ordinary", False, "sampling"),
    ],
)
def test_live_contract_corruptions_fail(tmp_path, stage, field, replacement, match):
    case, row, events = event_fixture(tmp_path)
    index = next(i for i, e in enumerate(events) if e["stage"] == stage)
    events[index]["payload"][field] = replacement
    (tmp_path / "events" / f"304-{index:07d}.json").write_text(json.dumps(events[index]))
    with pytest.raises(ValueError, match=match):
        runtime.audit_phase(tmp_path, "on", [case], [row], "sha")


def test_per_request_pool_corruption_shared_with_staging_fails(tmp_path):
    case, row, events = event_fixture(tmp_path)
    for i, event in enumerate(events):
        if event["context"] and event["context"]["forward_mode"] == "DECODE":
            for name in ("req_pool_indices", "staged_req_pool_indices"):
                if name in event["payload"]:
                    event["payload"][name] = [2]
            (tmp_path / "events" / f"304-{i:07d}.json").write_text(json.dumps(event))
    with pytest.raises(ValueError, match="pool slot changed"):
        runtime.audit_phase(tmp_path, "on", [case], [row], "sha")


def test_graph_stage_order_is_source_guard(tmp_path):
    case, row, events = event_fixture(tmp_path)
    first = next(i for i, e in enumerate(events) if e["stage"] == "full_replay_entry")
    events[first], events[first + 1] = events[first + 1], events[first]
    for i in (first, first + 1):
        (tmp_path / "events" / f"304-{i:07d}.json").write_text(json.dumps(events[i]))
    with pytest.raises(ValueError, match="stage order"):
        runtime.audit_phase(tmp_path, "on", [case], [row], "sha")


def test_missing_durable_request_clear_fails(tmp_path):
    case, row, _ = event_fixture(tmp_path)
    (tmp_path / "control-00-ready-clear.json").unlink()
    with pytest.raises(ValueError, match="activation history"):
        runtime.audit_phase(tmp_path, "on", [case], [row], "sha")


def test_tasks_equal_wrong_or_incomplete_never_meets_task_gate():
    row = {
        "request_id": "r",
        "task_status": "completed",
        "completed_task_score": {
            "status": "scored",
            "success": False,
            "value": 0.0,
            "format_valid": True,
        },
        "partial_output_score": None,
    }
    phases = {p: [copy.deepcopy(row)] for p in runtime.PHASES}
    result = runtime.task_findings(phases)
    assert result["task_completion_met"] is True
    assert result["task_exact_success_met"] is False
    phases["on"][0]["task_status"] = "incomplete"
    assert runtime.task_findings(phases)["task_completion_met"] is False


def test_native_logit_signed_zero_and_off_drift_remain_frozen_failure(tmp_path):
    import numpy as np

    audits = {}
    for phase in runtime.PHASES:
        destination = tmp_path / phase
        destination.mkdir()
        case, row, _ = event_fixture(destination, phase=phase)
        audits[phase] = runtime.audit_phase(destination, phase, [case], [row], "sha")
    record = audits["off_after"]["cases"][0]["logits_records"][0]["logits"]
    path = tmp_path / "off_after" / "events" / record["file"]
    with np.load(path, allow_pickle=False) as original:
        array = original["float32_analysis"].copy()
    array[0, 5] = -0.0
    np.savez(path, native_bytes=array.view(np.uint8), float32_analysis=array)
    record.update(
        sha256=runtime.old.digest(path.read_bytes()),
        bytes=path.stat().st_size,
        native_bytes_sha256=runtime.old.digest(array.view(np.uint8).tobytes()),
    )
    result = runtime.compare_logits(tmp_path, audits)
    assert result["logit_equal"] is False
    assert result["logit_comparable_complete"] is True
    assert result["rows"][0]["off_before_off_after_numeric_value_equal"] is True  # numeric values
    assert result["rows"][0]["max_absolute_difference"] == 0


def test_diverged_prefix_logits_not_compared_as_same_condition(tmp_path):
    audits = {}
    for phase in runtime.PHASES:
        destination = tmp_path / phase
        destination.mkdir()
        case, row, _ = event_fixture(destination, phase=phase)
        audits[phase] = runtime.audit_phase(destination, phase, [case], [row], "sha")
    audits["on"]["cases"][0]["logits_records"][1]["prefix_output_ids"] = [999]
    result = runtime.compare_logits(tmp_path, audits)
    assert result["logit_comparable_complete"] is False
    assert result["logit_equal"] is False
    assert result["rows"][1]["status"] == "not_comparable"


def test_native_startup_primary_survives_teardown_error_and_commit_runs(tmp_path, monkeypatch):
    primary = RuntimeError("native startup")
    calls = []
    monkeypatch.setattr(runtime.subprocess, "Popen", lambda *a, **k: object())
    monkeypatch.setattr(runtime.old.base, "wait_ready", lambda *a: (_ for _ in ()).throw(primary))

    def stop(server):
        calls.append("stop")
        raise OSError("stop fault")

    monkeypatch.setattr(runtime.old.base, "stop_group", stop)
    storage = SimpleNamespace(commit=lambda: calls.append("commit"))
    with pytest.raises(RuntimeError) as caught:
        runtime.run_phase(
            tmp_path, "on", [], time.monotonic() + 60, storage, {"attempts": {}}, None
        )
    assert caught.value is primary
    assert calls == ["stop", "commit"]
    assert json.loads((tmp_path / "on" / "control.json").read_bytes()) == {
        "ready": False,
        "active": None,
        "generation": 0,
    }


def test_equal_values_different_native_dtype_fail_exact_logit_gate(tmp_path):
    import numpy as np

    audits = {}
    for phase in runtime.PHASES:
        destination = tmp_path / phase
        destination.mkdir()
        case, row, _ = event_fixture(destination, phase=phase)
        audits[phase] = runtime.audit_phase(destination, phase, [case], [row], "sha")
    record = audits["on"]["cases"][0]["logits_records"][0]["logits"]
    root = tmp_path / "on" / "events"
    path = root / record["file"]
    with np.load(path, allow_pickle=False) as saved:
        array = saved["float32_analysis"].copy()
    native = (array.view(np.uint32) >> 16).astype(np.uint16).view(np.uint8)
    np.savez(path, native_bytes=native, float32_analysis=array)
    record.update(
        dtype="torch.bfloat16",
        native_byte_shape=list(native.shape),
        native_bytes_sha256=runtime.old.digest(native.tobytes()),
        sha256=runtime.old.digest(path.read_bytes()),
        bytes=path.stat().st_size,
    )
    contract = {k: record[k] for k in ("dtype", "shape", "stride", "device", "is_cuda")}
    data = json.dumps(contract, sort_keys=True).encode()
    (root / record["contract_file"]).write_bytes(data)
    record["contract_sha256"] = runtime.old.digest(data)
    result = runtime.compare_logits(tmp_path, audits)
    assert result["logit_equal"] is False
    assert result["rows"][0]["max_absolute_difference"] == 0
    assert result["rows"][0]["native_equal_by_pair"]["on_off_before"] is False

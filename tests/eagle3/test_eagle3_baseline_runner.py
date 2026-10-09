"""CPU source/weight contract and lifecycle failures; no native GPU claims."""

import importlib.util
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


def runtime():
    spec = importlib.util.spec_from_file_location(
        "eagle3_runner_cpu", "scripts/eagle3_baseline_runner.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Tensor:
    def __init__(self, shape, dtype="bf16", data=None):
        self.shape, self.dtype, self.data = shape, dtype, data

    def to(self, dtype):
        return Tensor(self.shape, dtype, self.data)

    def __add__(self, other):
        return Tensor(self.shape, self.dtype, self.data + other.data)

    def min(self):
        return self.data.min()

    def max(self):
        return self.data.max()

    def unique(self):
        data = np.unique(self.data)
        return Tensor(data.shape, self.dtype, data)

    def numel(self):
        return np.prod(self.shape)

    def numpy(self):
        return self.data


def weight_fixture():
    shapes = {
        "fc.weight": (4096, 12288),
        "norm.weight": (4096,),
        "lm_head.weight": (32000, 4096),
        "midlayer.input_layernorm.weight": (4096,),
        "midlayer.hidden_norm.weight": (4096,),
        "midlayer.post_attention_layernorm.weight": (4096,),
        "midlayer.self_attn.q_proj.weight": (4096, 8192),
        "midlayer.self_attn.k_proj.weight": (1024, 8192),
        "midlayer.self_attn.v_proj.weight": (1024, 8192),
        "midlayer.self_attn.o_proj.weight": (4096, 4096),
        "midlayer.mlp.gate_proj.weight": (12288, 4096),
        "midlayer.mlp.up_proj.weight": (12288, 4096),
        "midlayer.mlp.down_proj.weight": (4096, 12288),
    }
    state = {k: Tensor(v) for k, v in shapes.items()}
    state["d2t"] = Tensor((32000,), "i64", np.zeros(32000, dtype=np.int64))
    torch = SimpleNamespace(
        bfloat16="bf16",
        int32="i32",
        int64="i64",
        arange=lambda count, dtype: Tensor((count,), dtype, np.arange(count, dtype=np.int64)),
    )
    return state, torch


def test_source_matched_weight_map_formula_and_no_large_tensor_allocation():
    state, torch = weight_fixture()
    result = runtime().validate_weight_schema(state, torch)
    assert result["hot_token_mapping_count"] == 32000
    assert len(result["weights"]) == 14


@pytest.mark.parametrize(
    "fault",
    [
        "missing",
        "unknown",
        "duplicate",
        "shape",
        "dtype",
        "negative",
        "outofbounds",
        "duplicate_ids",
    ],
)
def test_weight_schema_rejects_silent_skips_and_invalid_token_maps(fault):
    module = runtime()
    state, torch = weight_fixture()
    if fault == "missing":
        del state["fc.weight"]
    elif fault == "unknown":
        state["unsupported.weight"] = Tensor((1,))
    elif fault == "duplicate":
        state["model.fc.weight"] = state["fc.weight"]
    elif fault == "shape":
        state["fc.weight"] = Tensor((4096, 4096))
    elif fault == "dtype":
        state["fc.weight"].dtype = "fp32"
    elif fault == "negative":
        state["d2t"].data[0] = -1
    elif fault == "outofbounds":
        state["d2t"].data[-1] = 151936
    else:
        state["d2t"].data[1] = -1
    with pytest.raises(ValueError):
        module.validate_weight_schema(state, torch)


def test_expired_phase_never_starts_process(tmp_path, monkeypatch):
    module = runtime()
    monkeypatch.setattr(module.subprocess, "Popen", lambda *a, **kw: pytest.fail("engine started"))
    with pytest.raises(TimeoutError):
        module.phase_run(
            Path("target"),
            Path("draft"),
            "target_before",
            [],
            tmp_path,
            time.monotonic() - 1,
            SimpleNamespace(commit=lambda: None),
        )


def test_cleanup_attempts_all_and_preserves_primary():
    module = runtime()
    primary = RuntimeError("native")
    calls = []

    def fail():
        calls.append("cleanup")
        raise OSError("cleanup failure")

    module.final_actions(primary, [fail, lambda: calls.append("commit")])
    assert calls == ["cleanup", "commit"]


def test_cleanup_error_on_success_is_not_hidden():
    module = runtime()
    calls = []

    def fail():
        raise OSError("cleanup failure")

    with pytest.raises(OSError):
        module.final_actions(None, [fail, lambda: calls.append("commit")])
    assert calls == ["commit"]


def test_native_graph_cli_is_exact_pinned_new_backend_contract():
    command = runtime().command(Path("target"), Path("draft"), True)
    assert "--disable-cuda-graph" not in command
    assert command[command.index("--cuda-graph-backend-decode") + 1] == "disabled"
    assert command[command.index("--cuda-graph-backend-prefill") + 1] == "disabled"
    assert command[command.index("--speculative-num-draft-tokens") + 1] == "4"


def test_source_drift_archived_before_rejection(tmp_path):
    module = runtime()
    package = tmp_path / "package"
    package.mkdir()
    destination = tmp_path / "evidence"
    pins = json.loads((module.ROOT / "configs/eagle3/engine_sources.json").read_bytes())["files"]
    name = next(iter(pins))
    path = package / name
    path.parent.mkdir(parents=True)
    path.write_bytes(b"drift")
    with pytest.raises(ValueError, match="source differs"):
        module.guard_sources(package, destination, time.monotonic() + 10)
    assert (destination / "engine-source" / name).read_bytes() == b"drift"


def test_stop_kills_owned_group_even_when_leader_already_exited(monkeypatch):
    module = runtime()
    calls = []

    def killpg(pid, sig):
        calls.append(sig)
        if sig == 0:
            raise ProcessLookupError()

    monkeypatch.setattr(module.os, "killpg", killpg)
    server = SimpleNamespace(pid=42, poll=lambda: 0, wait=lambda timeout: None)
    module.stop(server)
    assert calls == [module.signal.SIGTERM, 0]


def test_live_descendant_prevents_successful_cleanup(monkeypatch):
    module = runtime()
    calls = []
    monkeypatch.setattr(module.os, "killpg", lambda pid, sig: calls.append(sig))
    monkeypatch.setattr(module.time, "sleep", lambda seconds: None)
    with pytest.raises(RuntimeError, match="group remains"):
        module.stop(SimpleNamespace(pid=42, poll=lambda: 0, wait=lambda timeout: None))
    assert module.signal.SIGKILL in calls


@pytest.mark.parametrize("fault", ["process", "query", "deadline"])
def test_gpu_idle_never_inferred_from_query_failure_or_deadline(monkeypatch, fault):
    module = runtime()

    def query(*a, **kw):
        if fault == "query":
            raise module.subprocess.CalledProcessError(1, a)
        return SimpleNamespace(stdout="123\n" if fault == "process" else "")

    monkeypatch.setattr(module.subprocess, "run", query)
    deadline = time.monotonic() + 10 if fault != "deadline" else time.monotonic() - 1
    with pytest.raises((RuntimeError, module.subprocess.CalledProcessError, TimeoutError)):
        module.require_gpu_idle(deadline)


def test_gpu_not_idle_blocks_phase_before_engine_start(tmp_path, monkeypatch):
    module = runtime()
    monkeypatch.setattr(module.subprocess, "run", lambda *a, **kw: SimpleNamespace(stdout="123\n"))
    monkeypatch.setattr(
        module.subprocess, "Popen", lambda *a, **kw: pytest.fail("started despite liveGPU")
    )
    with pytest.raises(RuntimeError, match="compute processes"):
        module.phase_run(
            Path("target"),
            Path("draft"),
            "target_before",
            [],
            tmp_path,
            time.monotonic() + 10,
            SimpleNamespace(commit=lambda: None),
        )


@pytest.mark.parametrize("raw_fault", [False, True])
def test_http_primary_survives_raw_archive_and_cleanup_faults(tmp_path, monkeypatch, raw_fault):
    import io
    from urllib.error import HTTPError

    module = runtime()
    primary = HTTPError("http://localhost", 500, "nativeHTTP", {}, io.BytesIO(b"native failure"))
    calls = []
    monkeypatch.setattr(module, "require_gpu_idle", lambda *a: calls.append("idle"))
    monkeypatch.setattr(
        module.subprocess, "Popen", lambda *a, **kw: SimpleNamespace(poll=lambda: None)
    )
    monkeypatch.setattr(module, "audit_server", lambda *a: None)

    def fetch(path, deadline, payload=None):
        if path == "/generate":
            raise primary
        return b"{}"

    monkeypatch.setattr(module, "fetch", fetch)

    def cleanup(*args):
        calls.append("cleanup")
        raise OSError("cleanup failed")

    monkeypatch.setattr(module, "stop", cleanup)
    if raw_fault:
        base = Path.open

        def fail_raw(path, *args, **kwargs):
            if path.name.endswith("response.body"):
                raise OSError("raw archive failed")
            return base(path, *args, **kwargs)

        monkeypatch.setattr(Path, "open", fail_raw)
    with pytest.raises(HTTPError) as caught:
        module.phase_run(
            Path("target"),
            Path("draft"),
            "target_before",
            [{"input_ids": [1]}, {"input_ids": [2]}],
            tmp_path,
            time.monotonic() + 30,
            SimpleNamespace(commit=lambda: calls.append("commit")),
        )
    assert caught.value is primary and "cleanup" in calls and calls[-1] == "commit"
    if not raw_fault:
        assert (tmp_path / "warmup0-response.body").read_bytes() == b"native failure"


def test_initialized_model_audit_preserves_exact_gate_after_constructor(tmp_path):
    import hashlib
    import inspect

    import pytest

    m = runtime()
    source = (m.SOURCE_ROOT / "speculative/eagle_worker_v2.py").read_bytes()
    observer_sha = hashlib.sha256(
        (m.ROOT / "scripts/eagle3_baseline_observer.py").read_bytes()
    ).hexdigest()
    events = [("installation", {"observer_sha256": observer_sha})]
    for name, line in (("__init__", 1200), ("forward_batch_generation", 1313), ("verify", 1883)):
        body = "".join(inspect.getblock(source.decode().splitlines(keepends=True)[line - 1 :]))
        events.append(
            (
                "binding",
                dict(
                    qualname="EAGLEWorkerV2." + name,
                    source_line=line,
                    source_sha256=hashlib.sha256(source).hexdigest(),
                    callable_sha256=hashlib.sha256(body.encode()).hexdigest(),
                ),
            )
        )
    construction = dict(
        algorithm="EAGLE3", topk=1, steps=3, slots=4, initialized_model_binding_deferred=True
    )
    binding = dict(
        target_type="sglang.srt.models.qwen3.Qwen3ForCausalLM",
        draft_type="sglang.srt.models.llama_eagle3.LlamaForCausalLMEagle3",
        algorithm="EAGLE3",
        topk=1,
        steps=3,
        slots=4,
        embedding_shared=True,
        target_aux_capture=True,
        target_aux_layers=[2, 18, 33],
        mapping_dtype="torch.int64",
        mapping_shape=[32000],
        mapping_sha256="map",
        observed_at="first_native_forward_exit",
    )
    events.extend(
        [
            ("native_construction", construction),
            ("native_model_binding", binding),
            ("native_forward_batch_generation", dict(rids=["first"], all_greedy=True)),
            ("native_verify", dict(rids=["real"], all_greedy=True)),
        ]
    )

    def write_events(rows):
        for p in tmp_path.glob("*.json"):
            p.unlink()
        for index, (stage, payload) in enumerate(rows):
            (tmp_path / f"123-{index:07d}.json").write_text(
                json.dumps(dict(stage=stage, payload=payload, pid=123, observer_errors=[]))
            )

    write_events(events)
    result = m.audit_observer(tmp_path, "map", time.monotonic() + 10)
    assert result["verify_rids"] == ["real"] and result["construction"] == construction
    binding["mapping_sha256"] = "wrong"
    write_events(events)
    with pytest.raises(ValueError, match="model/map/shared"):
        m.audit_observer(tmp_path, "map", time.monotonic() + 10)
    binding["mapping_sha256"] = "map"
    events.append(("native_model_binding", binding))
    write_events(events)
    with pytest.raises(ValueError, match="callable coverage"):
        m.audit_observer(tmp_path, "map", time.monotonic() + 10)
    events.pop()
    events[5], events[6] = events[6], events[5]
    write_events(events)
    with pytest.raises(ValueError, match="first forward"):
        m.audit_observer(tmp_path, "map", time.monotonic() + 10)


def test_target_only_arm_rejects_reported_speculative_counters(tmp_path, monkeypatch):
    """A target-only phase must fail, not pass, when the server reports speculation."""
    module = runtime()
    monkeypatch.setattr(module, "require_gpu_idle", lambda *a: None)
    monkeypatch.setattr(
        module.subprocess, "Popen", lambda *a, **kw: SimpleNamespace(poll=lambda: None)
    )
    monkeypatch.setattr(module, "audit_server", lambda *a: None)
    monkeypatch.setattr(module, "stop", lambda *a: None)

    def fetch(path, deadline, payload=None):
        if path != "/generate":
            return b"{}"
        return json.dumps(
            {
                "prompt_token_ids": payload["input_ids"],
                "output_ids": [7],
                "text": "4",
                "meta_info": {
                    "id": payload["rid"],
                    "finish_reason": {"type": "stop", "matched": 2},
                    "completion_tokens": 1,
                    "spec_verify_ct": 1,
                    "spec_num_correct_drafts": 0,
                    "spec_num_proposed_drafts": 3,
                },
            }
        ).encode()

    monkeypatch.setattr(module, "fetch", fetch)
    monkeypatch.setattr(
        module,
        "score_response",
        lambda *a: SimpleNamespace(to_dict=lambda: {"success": True}),
    )
    case = {
        "input_ids": [1],
        "task": "t",
        "text": "x",
        "prompt_id": "p",
        "reference": "4",
        "scorer": "exact",
    }
    with pytest.raises(ValueError, match="speculative"):
        module.phase_run(
            Path("target"),
            Path("draft"),
            "target_before",
            [case, dict(case, prompt_id="q")],
            tmp_path,
            time.monotonic() + 30,
            SimpleNamespace(commit=lambda: None),
            None,
            [2],
        )


def test_zombie_only_group_is_recorded_as_terminated(monkeypatch, tmp_path):
    module = runtime()
    monkeypatch.setattr(module.os, "killpg", lambda *args: None)
    monkeypatch.setattr(module, "group_member_states", lambda pid: ([43, 44], []))
    evidence = tmp_path / "cleanup.json"
    module.stop(SimpleNamespace(pid=42, wait=lambda timeout: None), evidence)
    record = json.loads(evidence.read_text())
    assert record["terminated_unreaped_members"] == [43, 44]
    assert record["live_members"] == []
    assert record["error"] is None


def test_zombies_do_not_hide_live_group_member(monkeypatch):
    module = runtime()
    monkeypatch.setattr(module.os, "killpg", lambda *args: None)
    monkeypatch.setattr(module.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(module, "group_member_states", lambda pid: ([43], [44]))
    with pytest.raises(RuntimeError, match="group remains"):
        module.stop(SimpleNamespace(pid=42, wait=lambda timeout: None))


def test_process_snapshot_parses_names_and_rejects_unreadable_state(tmp_path):
    module = runtime()
    for pid, state in ((43, "Z"), (44, "S")):
        directory = tmp_path / str(pid)
        directory.mkdir()
        (directory / "stat").write_text(f"{pid} (name with ) spaces) {state} 1 42 0")
    assert module.group_member_states(42, tmp_path) == ([43], [44])
    (tmp_path / "44" / "stat").write_text("malformed")
    with pytest.raises(ValueError, match="malformed"):
        module.group_member_states(42, tmp_path)

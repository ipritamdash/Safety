"""CPU protocol checks for the separately declared stochastic model replay."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


def replay():
    spec = importlib.util.spec_from_file_location(
        "sampling_replay_test", Path("scripts/modal_sampling_replay.py")
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def context(prefix=(), rid="case", mode=None):
    return {
        "phase": "request",
        "visit_index": len(prefix) + 1,
        "forward_mode": mode or ("EXTEND" if not prefix else "DECODE"),
        "request_ids": [rid],
        "requests": [
            {
                "rid": rid,
                "origin_input_ids": list(range(12)),
                "output_ids": list(prefix),
                "require_reasoning": False,
            }
        ],
    }


def event(module, root, stage, ctx, arrays, payload=None, index=0):
    path = root / (f"event-{index}.npz")
    dtypes = {
        "raw_logits": np.float32,
        "probabilities": np.float32,
        "tokens": np.int32,
        "rng_before": np.uint8,
        "rng_after": np.uint8,
        "valid": bool,
        "temperatures": np.float32,
        "temperature": np.float32,
        "top_ks": np.int32,
        "top_ps": np.float32,
        "min_ps": np.float32,
        "selector_candidate_ids": np.int64,
        "selector_q_rows": np.float32,
    }
    np.savez(
        path, **{name: np.asarray(value, dtype=dtypes.get(name)) for name, value in arrays.items()}
    )
    return {
        "stage": stage,
        "context": ctx,
        "payload": payload or {},
        "arrays": path.name,
        "arrays_sha256": module.digest(path.read_bytes()),
        "array_keys": {name: name for name in arrays},
    }


def fixture_case(cap=3):
    return {
        "rid": "case",
        "input_ids": list(range(12)),
        "route": "filtered",
        "temperature": 1.0,
        "top_k": 20,
        "top_p": 0.95,
        "max_new_tokens": cap,
        "require_reasoning": False,
    }


def response(case, ids=None):
    ids = [5, 6, 7] if ids is None else ids
    return {
        "prompt_token_ids": case["input_ids"],
        "output_ids": ids,
        "meta_info": {
            "id": case["rid"],
            "completion_tokens": len(ids),
            "reasoning_tokens": 0,
            "finish_reason": {"type": "length"},
            "spec_verify_ct": 1,
            "spec_num_correct_drafts": 1,
            "spec_num_proposed_drafts": 7,
        },
    }


def synthetic_trace(module, root):
    module.VOCAB_SIZE = 32
    arrays = {
        "raw_logits": [[0.0] * 32],
        "probabilities": [[1 / 32] * 32],
        "tokens": [5],
        "rng_before": [1, 2],
        "rng_after": [3, 4],
        "positions": [11],
        "temperatures": [[1.0]],
        "top_ks": [20],
        "top_ps": [0.95],
        "min_ps": [0.0],
    }
    flags = {
        "need_top_k_sampling": True,
        "need_top_p_sampling": True,
        "need_min_p_sampling": False,
        "is_all_greedy": False,
        "is_any_greedy": False,
        "sampling_seed": None,
    }
    first = event(
        module, root, "sampler_result", context(), arrays, {"route": "filtered", **flags}, index=0
    )
    ctx = context([5])
    enter = event(
        module,
        root,
        "accept_entry",
        ctx,
        {
            "candidates": [[5, 6, 20, 21, 22, 23, 24, 25]],
            "prefix_lens": [12],
            "positions": [list(range(12, 20))],
            "temperatures": [[1.0]],
            "top_ks": [20],
            "top_ps": [0.95],
            "min_ps": [0.0],
            "selector_candidate_ids": [
                [[6, 31], [20, 31], [21, 31], [22, 31], [23, 31], [24, 31], [25, 31]]
            ],
            "selector_q_rows": [[[0.5, 0.5]] * 7],
        },
        payload={
            "sampling_info": flags,
            "verifier_route": "native-target-match",
            "native_verifier_expected": True,
            "selector_proposal_sample": [
                {"array": "selector_candidate_ids"},
                {"array": "selector_q_rows"},
            ],
        },
        index=1,
    )
    draws = [
        event(
            module,
            root,
            "row_result",
            ctx,
            arrays | {"tokens": [token], "valid": [True], "temperature": [[1.0]]},
            {"row_index": index, "route": "flashinfer_joint"},
            index=index + 2,
        )
        for index, token in enumerate((6, 7))
    ]
    leave = event(
        module,
        root,
        "accept_exit",
        ctx,
        {
            "accept_len": [1],
            "commit_lens": [2],
            "bonus": [7],
            "out_tokens": [[6, 7, -1, -1, -1, -1, -1, -1]],
        },
        index=4,
    )
    audit = {
        "selector_present": True,
        "selector_sampling_enabled": True,
        "selector_exact_class": True,
        "selector_bound_to_draft": True,
        "draft_exact_class": True,
        "draft_runner_identity": True,
        "selector_type": "CandidateSelector",
        "stochastic_verifier_route": "native-target-match",
        "selector_acceptance_enabled": False,
    }
    audits = [
        event(module, root, "runtime_audit", ctx, {}, dict(audit), index=index)
        for index, ctx in ((5, context()), (6, context([5])))
    ]
    return [first, enter, *draws, leave, *audits]


def test_no_spend_plan_and_protocol_fixed():
    module = replay()
    plan = module.plan()
    assert plan["work_seconds"] == 750 and plan["platform_seconds"] == 900
    assert plan["requests_per_phase"] == 12 and plan["maximum_emitted_tokens_per_phase"] == 562
    assert plan["retries"] == 0 and plan["max_containers"] == 1
    assert plan["gpu"] == "H100!" and plan["memory_mib"] == 65536
    assert module.app is None and plan["compute_started"] is False


def test_actual_original_input_panel_preserves_long_prefills():
    module = replay()
    cases = module.panel(Path(f"runs/retrieved/{module.INPUT_RUN}/inputs.json").read_bytes())
    assert len(cases) == 12
    assert [case["prompt_tokens"] for case in cases[:4]] == [46, 46, 44, 44]
    assert all(case["prompt_tokens"] == 42 for case in cases[4:])
    assert [case["max_new_tokens"] for case in cases[4:]] == [1, 7, 8, 9] * 2
    assert all("sampling_seed" not in module.payload(case)["sampling_params"] for case in cases)
    assert [case["top_k"] for case in cases[:4]] == [20, -1, 20, -1]
    with pytest.raises(ValueError, match="hash"):
        module.panel(b"{}")


@pytest.mark.parametrize(
    "mutate",
    [
        lambda r: r.update(prompt_token_ids=[9]),
        lambda r: r.update(output_ids=[True, 6, 7]),
        lambda r: r["meta_info"].update(id="other"),
        lambda r: r["meta_info"].update(completion_tokens=4),
        lambda r: r["meta_info"].update(finish_reason={"type": "abort"}),
        lambda r: r["meta_info"].update(spec_num_proposed_drafts=8),
        lambda r: r["meta_info"].pop("spec_verify_ct"),
    ],
)
def test_bad_native_response_fails(mutate):
    module = replay()
    case = fixture_case()
    raw = response(case)
    module.validate_response(raw, case, speculative=True)
    mutate(raw)
    with pytest.raises(ValueError):
        module.validate_response(raw, case, speculative=True)


def test_only_emitted_prefix_rows_enter_the_replay(tmp_path):
    module = replay()
    trace = synthetic_trace(module, tmp_path)
    case = fixture_case(2)
    raw = response(case, [5, 6])
    rows = module.emitted_rows(tmp_path, [case], {"case": raw}, trace)
    assert [row["token"] for row in rows["case"]] == [5, 6]
    assert rows["case"][1]["prefix_output_ids"] == [5]
    assert len(trace) == 7  # The later native draw remains retained in raw evidence.
    assert module.replay_row(context([5]), rows)["token"] == 6
    with pytest.raises(ValueError, match="exceeds"):
        module.replay_row(context([5, 6]), rows)


@pytest.mark.parametrize(
    "failure",
    [
        "anchor",
        "position",
        "prefix",
        "commit",
        "duplicate",
        "missing",
        "false-valid",
        "mutated-array",
    ],
)
def test_trace_protocol_errors_are_fatal_and_retained(tmp_path, failure):
    module = replay()
    trace = synthetic_trace(module, tmp_path)
    case = fixture_case()
    if failure in {"anchor", "position", "commit", "false-valid"}:
        index, key, value = {
            "anchor": (1, "candidates", [[99, 6, 20, 21, 22, 23, 24, 25]]),
            "position": (1, "positions", [[11, 12, 13, 14, 15, 16, 17, 18]]),
            "commit": (4, "commit_lens", [3]),
            "false-valid": (2, "valid", [False]),
        }[failure]
        arrays = module.event_arrays(tmp_path, trace[index])
        arrays[key] = np.asarray(value)
        path = tmp_path / trace[index]["arrays"]
        np.savez(path, **arrays)
        trace[index]["arrays_sha256"] = module.digest(path.read_bytes())
    elif failure == "prefix":
        trace[1]["context"]["requests"][0]["output_ids"] = [99]
    elif failure == "duplicate":
        trace.append(trace[2])
    elif failure == "missing":
        trace.pop(0)
    else:
        (tmp_path / trace[0]["arrays"]).write_bytes(b"corrupted")
    with pytest.raises(ValueError):
        module.emitted_rows(tmp_path, [case], {"case": response(case)}, trace)
    assert list(tmp_path.glob("*.npz"))  # Protocol rejection does not delete evidence.


@pytest.mark.parametrize("prefix,mode", [([99], "DECODE"), ([], "DECODE"), ([5], "EXTEND")])
def test_replay_never_substitutes_a_different_prefix_or_new_prefill(tmp_path, prefix, mode):
    module = replay()
    case = fixture_case()
    rows = module.emitted_rows(
        tmp_path, [case], {"case": response(case)}, synthetic_trace(module, tmp_path)
    )
    with pytest.raises(ValueError):
        module.replay_row(context(prefix, mode=mode), rows)


def test_pair_comparison_records_difference_without_removing_other_rows(tmp_path):
    module = replay()
    case = fixture_case()
    raw = {"case": response(case)}
    rows = module.emitted_rows(tmp_path, [case], raw, synthetic_trace(module, tmp_path))
    replay_events = []
    for index, row in enumerate(rows["case"]):
        arrays = module.event_arrays(tmp_path, row)
        if index == 1:
            arrays["probabilities"][0, 0] += 1 / 64
            arrays["probabilities"][0, 1] -= 1 / 64
        arrays["positions"] = np.asarray([11 + index], dtype=np.int64)
        arrays["rng_before_reset"] = np.asarray([99, 98], dtype=np.uint8)
        replay_events.append(
            event(
                module,
                tmp_path,
                "sampler_result",
                context([5, 6][:index]),
                arrays,
                {
                    "forced_token": row["token"],
                    "route": "filtered",
                    "need_top_k_sampling": True,
                    "need_top_p_sampling": True,
                    "need_min_p_sampling": False,
                    "is_all_greedy": False,
                    "is_any_greedy": False,
                    "sampling_seed": None,
                },
                index=10 + index,
            )
        )
    summary = module.compare_replay(tmp_path, rows, replay_events, raw, raw)
    assert summary["status"] == "diagnostic_collection_complete"
    assert summary["finite_conditional_gate"] == "failed"
    assert [row["passed"] for row in summary["rows"]] == [True, False, True]
    assert summary["global_rng_parity_validated"] is False


def test_replay_missing_duplicate_and_wrong_forced_rows_rejected(tmp_path):
    module = replay()
    case = fixture_case()
    raw = {"case": response(case)}
    rows = module.emitted_rows(tmp_path, [case], raw, synthetic_trace(module, tmp_path))
    with pytest.raises(ValueError, match="coverage"):
        module.compare_replay(tmp_path, rows, [], raw, raw)


def test_source_guard_and_restore_are_exact(tmp_path):
    module = replay()
    source = tmp_path / "native.py"
    source.write_text("original\n")
    fake = SimpleNamespace(__file__=str(source), __name__="native")
    with pytest.raises(ValueError, match="pinned"):
        module.native_source(fake, "wrong", tmp_path / "archive")
    module.native_source(fake, module.git_blob(source.read_bytes()), tmp_path / "archive")
    evidence = tmp_path / "patch" / "one"
    evidence.mkdir(parents=True)
    (evidence / "original.py").write_text("original\n")
    (evidence / "candidate.py").write_text("candidate\n")
    with pytest.raises(ValueError, match="changed"):
        module.restore_sources(tmp_path, tmp_path / "patch", [("one", "native.py")])
    source.write_text("candidate\n")
    module.restore_sources(tmp_path, tmp_path / "patch", [("one", "native.py")])
    assert source.read_text() == "original\n"
    assert (evidence / "candidate.py").read_text() == "candidate\n"


def test_path_escape_and_symlink_rejected(tmp_path):
    module = replay()
    root = tmp_path / "root"
    root.mkdir()
    (tmp_path / "other").write_text("outside")
    (root / "alias").symlink_to(tmp_path / "other")
    for name in ("../other", "alias"):
        with pytest.raises(ValueError):
            module.safe_file(root, name)


def test_no_spend_without_all_declared_launch_guards(monkeypatch):
    module = replay()
    monkeypatch.setattr(module.sys, "argv", ["modal", "run"])
    with pytest.raises(ValueError):
        module.modal_main(True, "run")
    with pytest.raises(ValueError):
        module.run_remote({}, False, SimpleNamespace())
    with pytest.raises(TimeoutError):
        module.remaining(0)


def test_component_gate_requires_passed_actual_summary_key(tmp_path, monkeypatch):
    module = replay()
    root = tmp_path / "run" / "evidence"
    root.mkdir(parents=True)
    path = root / "summary.json"
    data = {"status": "diagnostic_collection_complete", "native_verifier_gate": "passed"}
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        module.read_gate(tmp_path, "run", "native")
    data["candidate_component_gate"] = "passed"
    path.write_text(json.dumps(data))
    monkeypatch.setattr(module, "NATIVE_SUMMARY_SHA256", module.digest(path.read_bytes()))
    assert module.read_gate(tmp_path, "run", "native")["summary_sha256"] == module.digest(
        path.read_bytes()
    )


class Tensor:
    def __init__(self, values, dtype=None):
        self.values = np.asarray(values, dtype=dtype)
        self.shape = self.values.shape
        self.ndim = self.values.ndim
        self.dtype = self.values.dtype
        self.device = "cuda:0"

    def clone(self):
        return Tensor(self.values.copy())

    def item(self):
        return self.values.item()

    def numel(self):
        return self.values.size

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.values


@pytest.mark.parametrize("ordinary_sample", [1, 0])
def test_actual_sampler_wrapper_returns_forced_id_before_worker_bookkeeping(
    tmp_path,
    monkeypatch,
    ordinary_sample,
):
    import specdec_robustness.dflash_native_verifier as verifier

    module = replay()
    module.VOCAB_SIZE = 2
    rng = {"value": np.asarray([11, 12], dtype=np.uint8)}
    fake_torch = SimpleNamespace(
        float32=np.dtype("float32"),
        tensor=lambda values, dtype: Tensor(values, dtype),
        from_numpy=Tensor,
        equal=lambda left, right: np.array_equal(left.values, right.values),
        isfinite=lambda tensor: np.isfinite(tensor.values),
        full_like=lambda tensor, value: Tensor(np.full_like(tensor.values, value)),
        cuda=SimpleNamespace(
            get_rng_state=lambda: Tensor(rng["value"]),
            set_rng_state=lambda tensor: rng.update(value=tensor.values.copy()),
        ),
    )
    monkeypatch.setitem(module.sys.modules, "torch", fake_torch)
    native = SimpleNamespace(
        get_exec=lambda: SimpleNamespace(kernel=SimpleNamespace(sampling_backend="flashinfer")),
        get_parallel=lambda: SimpleNamespace(tp_size=1),
        envs=SimpleNamespace(SGLANG_OPT_USE_GUMBEL_SAMPLE=SimpleNamespace(get=lambda: False)),
    )
    monkeypatch.setattr(verifier, "_load_dependencies", lambda: (fake_torch, native))
    monkeypatch.setattr(verifier, "_validate_sampling_info", lambda *args: None)
    monkeypatch.setattr(module, "native_source", lambda *args: None)
    base = event(
        module,
        tmp_path,
        "sampler_result",
        context(),
        {"rng_before": [7, 8], "rng_after": [8, 9], "tokens": [5]},
        index=88,
    )
    row = {
        "output_index": 0,
        "input_ids": list(range(12)),
        "prefix_output_ids": [],
        "token": 1,
        "require_reasoning": False,
        **{key: base[key] for key in ("arrays", "arrays_sha256", "array_keys")},
    }
    module._AR_ROWS = {"case": [row]}
    case = fixture_case()
    (tmp_path / "panel.json").write_text(json.dumps([case]))
    for key, value in {
        "SPECDEC_SAMPLING_REPLAY_PHASE": "ar-replay",
        "SPECDEC_SAMPLING_REPLAY_EVIDENCE": str(tmp_path / "ar"),
        "SPECDEC_SAMPLING_REPLAY_BASE": str(tmp_path),
        "SPECDEC_SAMPLING_REPLAY_PANEL": str(tmp_path / "panel.json"),
    }.items():
        monkeypatch.setenv(key, value)
    visited = []

    class Sampler:
        enable_deterministic = False
        rl_on_policy_target = None

        def forward(
            self,
            logits_output,
            sampling_info,
            return_logprob,
            top_logprobs_nums,
            token_ids_logprobs,
            positions,
        ):
            visited.append(rng["value"].tolist())
            rng["value"] += 1
            logits_output.next_token_logits.values[:] = [[0.25, 0.75]]
            return Tensor([ordinary_sample], np.int64)

    sampler_module = SimpleNamespace(Sampler=Sampler)
    original_forward = Sampler.forward
    original_storage = Tensor([[2.0, 3.0]], np.float32)
    output = SimpleNamespace(next_token_logits=original_storage)
    info = SimpleNamespace(
        is_all_greedy=False,
        is_any_greedy=False,
        sampling_seed=None,
        temperatures=Tensor([[1.0]], np.float32),
        top_ks=Tensor([20], np.int32),
        top_ps=Tensor([0.95], np.float32),
        min_ps=Tensor([0.0], np.float32),
        need_top_k_sampling=True,
        need_top_p_sampling=True,
        need_min_p_sampling=False,
    )
    ordinary_output = SimpleNamespace(next_token_logits=original_storage.clone())
    ordinary_storage = ordinary_output.next_token_logits
    rng["value"] = np.asarray([7, 8], dtype=np.uint8)
    ordinary_tokens = original_forward(
        Sampler(), ordinary_output, info, False, [], [], Tensor([11])
    )
    ordinary_rng = rng["value"].copy()
    visited.clear()
    rng["value"] = np.asarray([11, 12], dtype=np.uint8)
    module.install_sampler_observer(sampler_module)
    downstream_tokens = []

    class Worker:
        def forward_batch_generation(
            self,
            batch,
            forward_batch=None,
            pp_proxy_tensors=None,
            is_verify=False,
            skip_attn_backend_init=None,
            *,
            capture_hidden_mode=None,
        ):
            sampled = Sampler().forward(output, info, False, [], [], Tensor([11]))
            downstream_tokens.append(int(sampled.item()))
            return sampled

    module.install_worker_observer(SimpleNamespace(TpModelWorker=Worker))
    req = SimpleNamespace(
        rid="case", origin_input_ids=list(range(12)), output_ids=[], require_reasoning=False
    )
    batch = SimpleNamespace(reqs=[req], forward_mode=SimpleNamespace(name="EXTEND"))
    Worker().forward_batch_generation(batch)
    assert downstream_tokens == [1]  # Replacement precedes any ModelRunner-style bookkeeping.
    assert visited == [[7, 8]] and rng["value"].tolist() == [8, 9]
    assert output.next_token_logits is original_storage
    assert np.array_equal(original_storage.values, [[0.25, 0.75]])
    assert module._AR_CONTEXT is None
    assert ordinary_output.next_token_logits is ordinary_storage
    assert np.array_equal(ordinary_storage.values, original_storage.values)
    assert np.array_equal(ordinary_rng, rng["value"])
    assert int(ordinary_tokens.item()) == ordinary_sample
    result = next(
        json.loads(path.read_text())
        for path in (tmp_path / "ar").glob("*.json")
        if json.loads(path.read_text())["stage"] == "sampler_result"
    )
    with np.load(tmp_path / "ar" / result["arrays"]) as arrays:
        assert arrays["rng_before_reset"].tolist() == [11, 12]
        assert arrays["tokens"].tolist() == [ordinary_sample]
        assert arrays["raw_logits"].tolist() == [[2.0, 3.0]]
        assert arrays["probabilities"].tolist() == [[0.25, 0.75]]


def test_worker_context_clears_after_native_failure(tmp_path, monkeypatch):
    module = replay()
    monkeypatch.setenv("SPECDEC_SAMPLING_REPLAY_EVIDENCE", str(tmp_path))
    monkeypatch.setattr(module, "native_source", lambda *args: None)

    class Worker:
        def forward_batch_generation(self, batch, is_verify=False):
            assert module._AR_CONTEXT is not None
            raise RuntimeError("native failure")

    module.install_worker_observer(SimpleNamespace(TpModelWorker=Worker))
    request = SimpleNamespace(
        rid="case", origin_input_ids=list(range(12)), output_ids=[], require_reasoning=False
    )
    with pytest.raises(RuntimeError, match="native failure"):
        Worker().forward_batch_generation(
            SimpleNamespace(reqs=[request], forward_mode=SimpleNamespace(name="EXTEND"))
        )
    assert module._AR_CONTEXT is None


@pytest.mark.parametrize(
    "key,value",
    [
        ("top_ks", [2]),
        ("top_ps", [1.0]),
        ("temperature", [[0.7]]),
        ("min_ps", [0.1]),
        ("missing", None),
        ("route", "torch_unfiltered"),
        ("flag", False),
    ],
)
def test_actual_native_filter_metadata_is_enforced(tmp_path, key, value):
    module = replay()
    trace = synthetic_trace(module, tmp_path)
    case = fixture_case()
    if key == "route":
        trace[2]["payload"]["route"] = value
    elif key == "flag":
        trace[1]["payload"]["sampling_info"]["need_top_k_sampling"] = value
    elif key == "missing":
        del trace[2]["array_keys"]["top_ps"]
    else:
        indexes = (1,) if key == "min_ps" else ((1, 2, 3) if key != "temperature" else (2, 3))
        for index in indexes:
            arrays = module.event_arrays(tmp_path, trace[index])
            arrays[key] = np.asarray(value, dtype=np.int32 if key == "top_ks" else np.float32)
            path = tmp_path / trace[index]["arrays"]
            np.savez(path, **arrays)
            trace[index]["arrays_sha256"] = module.digest(path.read_bytes())
    with pytest.raises(ValueError):
        module.emitted_rows(tmp_path, [case], {"case": response(case)}, trace)


def test_byte_comparator_rejects_dtype_and_signed_zero():
    module = replay()
    assert not module.byte_equal(np.asarray([0.0], np.float32), np.asarray([-0.0], np.float32))
    assert not module.byte_equal(np.asarray([1], np.int32), np.asarray([1], np.int64))
    assert module.byte_equal(np.asarray([1.0], np.float32), np.asarray([1.0], np.float32))


def test_real_producer_packed_metadata_round_trips_into_native_trajectory(tmp_path, monkeypatch):
    from specdec_robustness.native_worker_patch import EvidenceRecorder

    module = replay()
    source = tmp_path / "synthetic"
    source.mkdir()
    trace = synthetic_trace(module, source)
    native_root = tmp_path / "speculative/native/child-1"
    recorder = EvidenceRecorder(native_root)
    monkeypatch.setenv("SPECDEC_SAMPLING_REPLAY_EVIDENCE", str(tmp_path / "speculative/sampler"))
    first = trace[0]
    module.save_event(
        "sampler_result",
        {
            **first["payload"],
            **{key: Tensor(value) for key, value in module.event_arrays(source, first).items()},
        },
        first["context"],
    )
    for old in trace[1:]:
        data = module.event_arrays(source, old)
        fields = dict(old["payload"])
        if old["stage"] == "accept_entry":
            info = dict(fields["sampling_info"])
            for key in ("temperatures", "top_ks", "top_ps", "min_ps"):
                info[key] = data.pop(key)
            fields["sampling_info"] = info
            fields["selector_proposal_sample"] = (
                data.pop("selector_candidate_ids"),
                data.pop("selector_q_rows"),
            )
        elif old["stage"] == "row_result":
            data.pop("temperatures")
            data.pop("min_ps")
        recorder.write(old["stage"], {**fields, **data}, old["context"])
    events = module.read_events(tmp_path, "speculative")
    case = fixture_case()
    rows = module.emitted_rows(tmp_path, [case], {"case": response(case)}, events)
    assert [row["token"] for row in rows["case"]] == [5, 6, 7]
    assert rows["case"][1]["sampling"]["top_k"] == 20
    assert rows["case"][1]["sampling"]["min_p"] == 0
    entry = next(event for event in events if event["stage"] == "accept_entry")
    assert entry["array_keys"]["min_ps"] == "data__sampling_info__min_ps"


@pytest.mark.parametrize("value", [None, True, -1, 4])
def test_reasoning_counter_must_be_present_bounded_and_active(tmp_path, value):
    module = replay()
    case = fixture_case()
    raw = response(case)
    raw["meta_info"]["reasoning_tokens"] = value
    with pytest.raises(ValueError, match="reasoning"):
        module.validate_response(raw, case, speculative=True)


def test_declared_thinking_counter_and_server_warmup_settings():
    module = replay()
    cases = module.panel(Path(f"runs/retrieved/{module.INPUT_RUN}/inputs.json").read_bytes())
    assert [case["rid"] for case in cases if case["require_reasoning"]] == [
        "work.thinking-true.filtered.cap128",
        "work.thinking-true.unfiltered.cap128",
    ]
    for case in cases:
        assert module.payload(case)["require_reasoning"] is case["require_reasoning"]
    assert "--skip-server-warmup" in module.server_command(speculative=True)
    assert "--skip-server-warmup" in module.server_command(speculative=False)


def test_sampler_positions_and_probability_mass_are_guarded(tmp_path):
    module = replay()
    trace = synthetic_trace(module, tmp_path)
    arrays = module.event_arrays(tmp_path, trace[0])
    module.validate_row_arrays(arrays)
    assert module.sampler_position(arrays) == 11
    arrays["probabilities"] *= 2
    with pytest.raises(ValueError, match="probabilities"):
        module.validate_row_arrays(arrays)
    arrays["positions"] = np.asarray([11.0], dtype=np.float32)
    with pytest.raises(ValueError, match="position"):
        module.sampler_position(arrays)


def test_selector_amendment_cannot_change_inputs_limits_or_acceptance_protocol():
    import copy

    module = replay()
    submitted = {
        "plan": module.plan(),
        "input_run": module.INPUT_RUN,
        "inputs_sha256": module.INPUT_SHA256,
    }
    module.require_declared_protocol(submitted)
    assert submitted["plan"]["previous_startup_failure"] == "20261003-223844-fdb98746"
    assert submitted["plan"]["candidate"] == "dflash2-selector-proposals-native-target-equality"
    assert submitted["plan"]["requests_per_phase"] == 12
    assert submitted["plan"]["maximum_emitted_tokens_per_phase"] == 562
    for key, value in (
        ("selector_proposals", "disabled"),
        ("stochastic_acceptance", "stock selector acceptance"),
        ("work_seconds", 1200),
        ("platform_seconds", 1800),
        ("requests_per_phase", 1),
        ("retries", 1),
    ):
        altered = copy.deepcopy(submitted)
        altered["plan"][key] = value
        with pytest.raises(ValueError, match="protocol"):
            module.require_declared_protocol(altered)
    for key in ("input_run", "inputs_sha256"):
        altered = copy.deepcopy(submitted)
        altered[key] = "different"
        with pytest.raises(ValueError, match="ancestry"):
            module.require_declared_protocol(altered)


@pytest.mark.parametrize(
    "key,value",
    [
        ("stochastic_verifier_route", "stock-selector"),
        ("selector_acceptance_enabled", True),
        ("selector_present", False),
        ("selector_sampling_enabled", False),
        ("selector_exact_class", False),
        ("selector_bound_to_draft", False),
        ("draft_exact_class", False),
        ("draft_runner_identity", False),
        ("selector_type", "UnknownSelector"),
    ],
)
def test_wrong_actual_acceptance_route_or_proposal_binding_fails(tmp_path, key, value):
    module = replay()
    trace = synthetic_trace(module, tmp_path)
    trace[6]["payload"][key] = value
    case = fixture_case()
    with pytest.raises(ValueError, match="route|binding"):
        module.emitted_rows(tmp_path, [case], {"case": response(case)}, trace)


@pytest.mark.parametrize(
    "failure",
    [
        "missing-audit",
        "missing-flag",
        "entry-route",
        "missing-q",
        "tuple",
        "shape",
        "q-dtype",
        "chain-membership",
    ],
)
def test_route_and_selector_tuple_evidence_is_required(tmp_path, failure):
    module = replay()
    trace = synthetic_trace(module, tmp_path)
    case = fixture_case()
    if failure == "missing-audit":
        trace.pop(6)
    elif failure == "missing-flag":
        del trace[6]["payload"]["selector_acceptance_enabled"]
    elif failure == "entry-route":
        trace[1]["payload"]["verifier_route"] = "stock-selector"
    elif failure == "missing-q":
        del trace[1]["array_keys"]["selector_q_rows"]
    elif failure == "tuple":
        trace[1]["payload"]["selector_proposal_sample"] = None
    else:
        arrays = module.event_arrays(tmp_path, trace[1])
        if failure == "shape":
            arrays["selector_candidate_ids"] = arrays["selector_candidate_ids"][:, :6]
        elif failure == "q-dtype":
            arrays["selector_q_rows"] = arrays["selector_q_rows"].astype(np.float64)
        else:
            arrays["selector_candidate_ids"][0, 0, 0] = 30
        path = tmp_path / trace[1]["arrays"]
        np.savez(path, **arrays)
        trace[1]["arrays_sha256"] = module.digest(path.read_bytes())
    with pytest.raises(ValueError):
        module.emitted_rows(tmp_path, [case], {"case": response(case)}, trace)

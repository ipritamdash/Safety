"""Finite CPU protocol/fault controls; no model/CUDA correctness claims."""

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

SPEC = importlib.util.spec_from_file_location(
    "original_model_test", Path(__file__).parents[2] / "scripts/original_verifier_model_probe.py"
)
assert SPEC is not None and SPEC.loader is not None
probe = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(probe)


def fixture():
    panel = {"input_ids": [10, 20], "rid": "case"}
    context = {
        "visit_index": 1,
        "accept_block": 4,
        "requests": [{"origin_input_ids": [10, 20], "output_ids": [3], "rid": "case"}],
    }
    candidates = np.array([[3, 4, 5, 6, 7, 8, 9, 10]], np.int64)
    ids = candidates[:, 1:, None].copy()
    q = np.ones((1, 7, 1), np.float32)
    dense = np.zeros((1, 7, 16), np.float32)
    np.put_along_axis(dense, ids, q, -1)
    logits = np.zeros((8, 16), np.float32)
    probabilities = np.full((1, 8, 16), 1 / 16, np.float32)

    def event(stage, values, block=4, metadata=None):
        return {
            "stage": stage,
            "block": block,
            "context": context,
            "record": stage,
            "values": values,
            "metadata": metadata or {},
        }

    accepts = event(
        "accept_entry",
        {
            "candidates": candidates,
            "positions": np.arange(2, 10).reshape(1, 8),
            "prefix_lens": np.array([2]),
            "logits": logits,
            "selector_ids": ids,
            "selector_q": q,
        },
    )
    chain_values = {
        "candidates": candidates.copy(),
        "retrive_index": np.arange(8).reshape(1, 8),
        "retrive_next_token": np.array([[1, 2, 3, 4, 5, 6, 7, -1]]),
        "retrive_next_sibling": np.full((1, 8), -1),
        "target_probs": probabilities,
        "draft_probs": dense.copy(),
        "predicts": np.full(8, -9, np.int64),
        "accept_index": np.full((1, 8), -9, np.int64),
        "accept_token_num": np.array([-1], np.int32),
    }
    chain = event("chain_entry", chain_values)
    after = {k: v.copy() for k, v in chain_values.items()}
    after["predicts"][:2] = [4, 15]
    after["accept_index"][0, :2] = [0, 1]
    after["accept_token_num"][0] = 1
    committed = {
        "accept_len": np.array([1], np.int32),
        "commit_lens": np.array([2], np.int32),
        "bonus": np.array([15], np.int64),
        "out_tokens": np.array([[4, 15, 6, 7, 8, 9, 10, 0]], np.int64),
    }
    prefill = event(
        "sampler",
        {"logits": np.zeros((1, 16), np.float32), "p": np.full((1, 16), 1 / 16, np.float32)},
        None,
    )
    prefill["context"] = {"requests": [{"output_ids": []}]}
    events = [
        prefill,
        accepts,
        chain,
        event("accept_exit", committed),
        event(
            "free_entry",
            {"candidates": candidates.copy(), "logits": logits.copy(), "q": dense.copy()},
        ),
        event(
            "free_exit",
            {
                "accept_len": np.array([1], np.int32),
                "bonus": np.array([15], np.int64),
                "cap_trim_lens": np.array([0], np.int32),
            },
        ),
        event("free_rng_exit", {}),
        event("chain_exit", after),
        event("chain_raw_exit", after),
        event("constructor_candidate", {"candidate_p": probabilities.reshape(8, 16).copy()}),
        event(
            "constructor_reference",
            {
                "candidate_p": probabilities.reshape(8, 16).copy(),
                "AR_p": probabilities.reshape(8, 16).copy(),
            },
        ),
        event(
            "selector_cleanup",
            {"dense_buffer": np.zeros((1, 7, 16), np.float32)},
            metadata={"inputs_unchanged": True, "dense_positive_zero": True},
        ),
        event("selector_path_entry", {"candidate_ids": ids.copy()}, None),
        event(
            "selector_path_exit",
            {"tokens": candidates[:, 1:].copy(), "q_rows": q.copy()},
            None,
            {"no_internal_rng": True},
        ),
        event(
            "state_commit_exit",
            {
                "seq_lens_pre_verify": np.array([2]),
                "seq_lens_post_verify": np.array([4]),
                "commit_lens": np.array([2], np.int32),
            },
            None,
            {"accept_block": 4},
        ),
        event(
            "worker_exit",
            {
                "next_token_ids": committed["out_tokens"].reshape(-1).copy(),
                "new_seq_lens": np.array([4]),
                "accept_lens": np.array([2], np.int32),
            },
            None,
        ),
    ]
    return panel, {"output_ids": [3, 4, 15]}, events


def test_first_block_mapping_covers_anchor_seven_proposals_and_final_probability():
    panel, response, captured = fixture()
    plan = probe.build_replay(panel, response, captured)
    proposed = plan["case.AR.proposed"]
    assert len(proposed) == 9
    assert proposed[1]["prefix"] == [3] and proposed[1]["verify_row"] == 0
    assert proposed[-1]["prefix"] == [3, 4, 5, 6, 7, 8, 9, 10]
    assert proposed[-1]["verify_row"] == 7 and proposed[-1]["token"] == 0
    assert [r["token"] for r in plan["case.AR.emitted"]] == [3, 4, 15]


@pytest.mark.parametrize(
    "corruption", ["anchor", "positions", "retrieve", "commit", "coverage", "history"]
)
def test_mapping_rejects_guesses_and_partial_actual_coverage(corruption):
    panel, response, events = fixture()
    if corruption == "anchor":
        events[1]["values"]["candidates"][0, 0] = 40
    elif corruption == "positions":
        events[1]["values"]["positions"] += 1
    elif corruption == "retrieve":
        events[2]["values"]["retrive_next_token"][0, 0] = 2
    elif corruption == "commit":
        events[3]["values"]["commit_lens"][0] = 4
    elif corruption == "history":
        response["output_ids"][0] = 41
    else:
        events.pop(2)
    with pytest.raises(ValueError):
        probe.build_replay(panel, response, events)


def ordinary(plan):
    output = []
    for rid, rows in plan.items():
        for row in rows:
            output.append(
                {
                    "stage": "sampler",
                    "context": {"requests": [{"rid": rid, "output_ids": row["prefix"]}]},
                    "values": {
                        "logits": np.zeros((1, 16), np.float32),
                        "p": np.full((1, 16), 1 / 16, np.float32),
                        "positions": np.array(
                            [len(row["input_ids"]) + len(row["prefix"]) - 1], np.int64
                        ),
                    },
                    "record": rid + str(row["index"]),
                }
            )
    return output


def test_numerical_failure_retains_all_rows_and_has_no_same_seed_token_gate():
    panel, response, events = fixture()
    plan = probe.build_replay(panel, response, events)
    ar = ordinary(plan)
    ar[0]["values"]["p"][0, 0] = np.nextafter(np.float32(1 / 16), np.float32(1))
    result = probe.compare_rows(events, ar, plan)
    assert not result["numeric_equal"] and not result["law_established"]
    assert len(result["rows"]) == 12 and result["declared_ordinary_rows"] == 12
    assert result["rows"][0]["max_abs_p"] == 2**-27


def test_incomplete_proposed_replay_is_failure_not_numeric_success():
    panel, response, events = fixture()
    plan = probe.build_replay(panel, response, events)
    with pytest.raises(ValueError, match="incomplete"):
        probe.compare_rows(events, ordinary(plan)[:-1], plan)


def test_exact_replay_context_and_decode_mapping():
    rows = {
        "r": [
            {"index": 0, "prefix": [], "input_ids": [2], "token": 3},
            {"index": 1, "prefix": [3], "input_ids": [2], "token": 4},
        ]
    }
    context = {
        "requests": [{"rid": "r", "output_ids": [3], "origin_input_ids": [2]}],
        "forward_mode": "DECODE",
    }
    assert probe.replay_row(rows, context)["token"] == 4
    context["forward_mode"] = "EXTEND"
    with pytest.raises(ValueError, match="prefill"):
        probe.replay_row(rows, context)


def test_context_is_restored_after_native_failure(monkeypatch):
    helper = SimpleNamespace(capture_context=lambda batch, visit: {"visit": visit})
    monkeypatch.setattr(probe, "sibling", lambda name: helper)
    probe._CONTEXT = None
    primary = RuntimeError("native")
    with pytest.raises(RuntimeError) as caught, probe.context_for(SimpleNamespace(reqs=[1])):
        assert probe._CONTEXT is not None
        raise primary
    assert caught.value is primary and probe._CONTEXT is None


def test_source_guard_rejects_before_event_or_hook_change(tmp_path, monkeypatch):
    source = tmp_path / "source.py"
    source.write_text("def f(): pass\n")
    monkeypatch.setattr(
        probe,
        "sibling",
        lambda name: SimpleNamespace(located=lambda f: pytest.fail("must reject source first")),
    )
    with pytest.raises(ValueError, match="source"):
        probe.pin_callable(
            SimpleNamespace(__file__=str(source), __name__="module"), lambda: None, "0" * 64, "f"
        )


def test_native_startup_primary_survives_teardown_and_checkpoint_faults(
    tmp_path, monkeypatch, capsys
):
    primary = RuntimeError("actual startup failure")
    calls = []

    def fail_ready(*args):
        raise primary

    def fail_stop(server):
        calls.append("stop")
        raise OSError("teardown error")

    helper = SimpleNamespace(
        server_command=lambda **kw: ["declared"], wait_ready=fail_ready, stop_group=fail_stop
    )
    monkeypatch.setattr(probe, "sibling", lambda name: helper)
    monkeypatch.setattr(probe.subprocess, "Popen", lambda *a, **kw: object())

    def checkpoint():
        calls.append("checkpoint")
        raise OSError("disk error")

    with pytest.raises(RuntimeError) as caught:
        probe.run_phase(tmp_path, "speculative", [], 1000, tmp_path / "plan", checkpoint)
    assert caught.value is primary and calls == ["stop", "checkpoint"]
    assert "teardown error" in capsys.readouterr().err


@pytest.mark.parametrize("limit", [0, -1, 751, float("inf"), float("nan")])
def test_invalid_deadlines_fail_before_import_model_or_output_creation(tmp_path, limit):
    with pytest.raises(ValueError, match="work_seconds"):
        probe.run(tmp_path, tmp_path / "out", limit)
    assert not (tmp_path / "out").exists()


def test_shared_deadline_exhaustion_does_not_extend(monkeypatch):
    monkeypatch.setattr(probe.time, "monotonic", lambda: 100)
    with pytest.raises(TimeoutError):
        probe.remaining(100)
    assert probe.remaining(101) == 1


def test_immutable_real_input_and_explicit_staging_has_no_native_patch():
    root = Path(__file__).parents[2]
    history = root / "runs/terminal-replay-raw-20261004-003056-d1322440"
    if not history.exists():
        pytest.skip("local immutable inputs unavailable")
    loaded = probe.load_inputs(history)
    assert len(loaded["panel"]) == 1
    case = loaded["panel"][0]
    assert case["fixture"] == "work.thinking-false" and case["max_new_tokens"] == 32
    assert case["temperature"] == 1 and case["top_k"] == -1 and case["top_p"] == 1
    assert not case["require_reasoning"]
    assert all(
        "native_worker_patch" not in x and "dflash_native_verifier" not in x
        for x in probe.DEPENDENCIES
    )
    assert loaded["freeze"]["input:inputs.json"] == loaded["manifest"]["input_sha256"]
    assert json.loads(json.dumps(loaded["manifest"])) == loaded["manifest"]


def test_partial_baseline_application_is_exposed_for_cleanup(tmp_path, monkeypatch):
    applied = []
    (tmp_path / "gdn.py").write_text("original")
    (tmp_path / "norm.py").write_text("original")

    def good(path, **kwargs):
        path.mkdir(parents=True)
        return {}

    def bad(*args, **kwargs):
        raise RuntimeError("norm source mismatch")

    modules = {
        "specdec_robustness.gdn_patch": SimpleNamespace(RELATIVE="gdn.py", apply_alignment=good),
        "specdec_robustness.norm_patch": SimpleNamespace(
            RELATIVE="norm.py", apply_norm_alignment=bad
        ),
    }
    monkeypatch.setattr(probe.importlib, "import_module", lambda name: modules[name])
    with pytest.raises(RuntimeError, match="source mismatch"):
        probe.apply_baseline(tmp_path, tmp_path / "patches", applied)
    assert applied == [("gdn", "gdn.py")]
    assert json.loads((tmp_path / "patches/applied.json").read_text()) == [["gdn", "gdn.py"]]


def test_observation_hash_guard_rejects_raw_corruption(tmp_path):
    arrays = tmp_path / "one.npz"
    np.savez(arrays, p=np.array([0.5], np.float32))
    (tmp_path / "one.json").write_text(
        json.dumps({"stage": "sampler", "arrays": "one.npz", "sha256": "0" * 64})
    )
    with pytest.raises(ValueError, match="hash"):
        probe.events(tmp_path)


def test_original_block_callback_gate_rejects_missing_native_calls():
    panel, response, events = fixture()
    events[:] = [e for e in events if e["stage"] != "free_exit"]
    with pytest.raises(ValueError, match="callback coverage"):
        probe.validate_original_events(events, panel, response)


def test_patch_failure_after_source_mutation_is_in_cleanup_ledger(tmp_path, monkeypatch):
    original = tmp_path / "gdn.py"
    original.write_text("original")
    primary = OSError("final patch evidence failed")

    def install_then_fail(*args, **kwargs):
        original.write_text("candidate")
        raise primary

    module = SimpleNamespace(RELATIVE="gdn.py", apply_alignment=install_then_fail)
    monkeypatch.setattr(probe.importlib, "import_module", lambda name: module)
    applied = []
    with pytest.raises(OSError) as caught:
        probe.apply_baseline(tmp_path, tmp_path / "patches", applied)
    assert caught.value is primary and applied == [("gdn", "gdn.py")]


def test_original_event_gate_keeps_constructor_numeric_difference_and_rejects_q_alias_change():
    panel, response, events = fixture()
    reference = next(e for e in events if e["stage"] == "constructor_reference")
    reference["values"]["AR_p"][0, 0] = 0.6
    result = probe.validate_original_events(events, panel, response)
    assert result["original_blocks"] == 1 and not result["constructor_reference_equal"]
    path = next(e for e in events if e["stage"] == "selector_path_exit")
    path["values"]["q_rows"][0, 0, 0] = 0.8
    with pytest.raises(ValueError, match="proposal tuple"):
        probe.validate_original_events(events, panel, response)


def test_accept_entry_disk_failure_clears_actual_installed_block_hook(monkeypatch):
    calls = []

    class Selector:
        pass

    class Draft:
        pass

    class Worker:
        def forward_batch_generation(self, *a, **kw):
            return None

        def _accept_block(self, **kw):
            calls.append("native block")
            return None

        def _selector_sampling_accept(self, **kw):
            return None

        def _propose_selector_block(self, *a, **kw):
            return None

        def _update_target_mamba_state_after_verify(self, **kw):
            return None

    binding = object()
    module = SimpleNamespace(DFlashWorkerV2=Worker, accept_sampling=binding, SIMULATE_ACC_LEN=-1)
    model = SimpleNamespace(CandidateSelector=Selector, DFlash2DraftModel=Draft)
    monkeypatch.setattr(
        probe,
        "sibling",
        lambda name: SimpleNamespace(SGLANG_PINS={"srt/speculative/dflash_worker_v2.py": "pin"}),
    )
    monkeypatch.setattr(probe, "pin_callable", lambda *a: None)
    monkeypatch.setattr(
        probe.importlib,
        "import_module",
        lambda name: (
            model
            if name == "sglang.srt.models.dflash"
            else SimpleNamespace(accept_sampling=binding, SIMULATE_ACC_LEN=-1)
        ),
    )
    probe.install_worker(module)
    worker = Worker()
    worker.selector = Selector()
    worker.draft_model = Draft()
    worker.draft_model.candidate_selector = worker.selector
    worker.draft_model_runner = SimpleNamespace(model=worker.draft_model)
    worker._selector_sampling_enabled = True
    worker._selector_sample = (np.ones((1, 7, 1)), np.ones((1, 7, 1)))
    worker.lilicorr = None
    worker._is_domino = False
    worker._draft_block_positions_buf = np.arange(8).reshape(1, 8)
    monkeypatch.setattr(probe, "require_info", lambda info: None)
    primary = OSError("accept entry disk failed")

    def fail_archive(*a, **kw):
        raise primary

    monkeypatch.setattr(probe, "archive_event", fail_archive)
    monkeypatch.setattr(probe, "_CONTEXT", {"requests": [{"output_ids": [3]}]})
    monkeypatch.setattr(probe, "_BLOCK", None)
    with pytest.raises(OSError) as caught:
        worker._accept_block(
            candidates=np.array([[3, 4, 5, 6, 7, 8, 9, 10]]),
            sampling_info=object(),
            next_token_logits=np.zeros((8, 2)),
            prefix_lens=np.array([2]),
        )
    assert caught.value is primary and probe._BLOCK is None and calls == []


def test_success_body_teardown_failure_still_attempts_checkpoint_preserves_first(
    tmp_path, monkeypatch, capsys
):
    import io

    primary = OSError("teardown failed")
    calls = []

    def stop(server):
        calls.append("stop")
        raise primary

    def checkpoint():
        calls.append("checkpoint")
        raise OSError("checkpoint failed")

    helper = SimpleNamespace(
        server_command=lambda **kw: ["declared"],
        wait_ready=lambda *a: None,
        audit_server=lambda *a, **kw: None,
        stop_group=stop,
    )
    monkeypatch.setattr(probe, "sibling", lambda name: helper)
    monkeypatch.setattr(probe.subprocess, "Popen", lambda *a, **kw: object())
    monkeypatch.setattr(probe, "urlopen", lambda *a, **kw: io.StringIO("{}"))
    with pytest.raises(OSError) as caught:
        probe.run_phase(
            tmp_path, "speculative", [], probe.time.monotonic() + 30, tmp_path / "plan", checkpoint
        )
    assert caught.value is primary and calls == ["stop", "checkpoint"]
    assert "checkpoint failed" in capsys.readouterr().err


def test_real_context_helper_preserves_exact_request_rid_and_prefix():
    helper = probe.sibling("modal_sampling_replay")
    request = SimpleNamespace(
        rid="case.AR.proposed",
        origin_input_ids=[10, 20],
        output_ids=[3, 4],
        require_reasoning=False,
    )
    context = helper.capture_context(
        SimpleNamespace(reqs=[request], forward_mode=SimpleNamespace(name="DECODE")), 1
    )
    rows = {
        "case.AR.proposed": [
            {"index": 0},
            {"index": 1},
            {"index": 2, "input_ids": [10, 20], "prefix": [3, 4], "token": 5},
        ]
    }
    assert context["request_ids"] == ["case.AR.proposed"]
    assert probe.replay_row(rows, context)["token"] == 5
    request.output_ids.append(99)
    assert context["requests"][0]["output_ids"] == [3, 4]


def second_block_fixture():
    import copy

    panel, response, first = fixture()
    second = copy.deepcopy(first[1:])
    context = {
        "visit_index": 2,
        "accept_block": 30,
        "requests": [{"rid": "case", "origin_input_ids": [10, 20], "output_ids": [3, 4, 15]}],
    }
    for event in second:
        event["context"] = context
        if event["block"] == 4:
            event["block"] = 30
        if event["stage"] == "accept_entry":
            event["values"]["prefix_lens"][0] = 4
            event["values"]["positions"] += 2
        values = event["values"]
        if "candidates" in values:
            values["candidates"][0, 0] = 15
        if "bonus" in values:
            values["bonus"][0] = 11
        if "out_tokens" in values:
            values["out_tokens"][0, 1] = 11
        if "next_token_ids" in values:
            values["next_token_ids"][1] = 11
        if event["stage"] in {"chain_exit", "chain_raw_exit"}:
            values["predicts"][1] = 11
        if event["stage"] == "worker_exit":
            values["new_seq_lens"][0] = 6
        if event["stage"] == "state_commit_exit":
            event["metadata"]["accept_block"] = 30
            values["seq_lens_pre_verify"][0] = 4
            values["seq_lens_post_verify"][0] = 6
    response["output_ids"] += [4, 11]
    return panel, response, first + second


@pytest.mark.parametrize(
    "corruption",
    [
        "positions",
        "prefix_lens",
        "prompt",
        "rid",
        "retrieve",
        "denseq",
        "freecount",
        "freebonus",
        "kernelprefix",
        "workerreturn",
        "recurrence",
    ],
)
def test_all_later_block_mappings_and_returns_are_gated(corruption):
    panel, response, events = second_block_fixture()
    assert probe.validate_original_events(events, panel, response)["original_blocks"] == 2
    group = {e["stage"]: e for e in events if e.get("context", {}).get("visit_index") == 2}
    if corruption == "positions":
        group["accept_entry"]["values"]["positions"] += 1
    elif corruption == "prefix_lens":
        group["accept_entry"]["values"]["prefix_lens"][0] += 1
    elif corruption == "prompt":
        group["accept_entry"]["context"]["requests"][0]["origin_input_ids"] = [10, 99]
    elif corruption == "rid":
        group["accept_entry"]["context"]["requests"][0]["rid"] = "wrong"
    elif corruption == "retrieve":
        group["chain_entry"]["values"]["retrive_next_token"][0, 0] = 2
    elif corruption == "denseq":
        group["free_entry"]["values"]["q"].fill(0.125)
    elif corruption == "freecount":
        group["free_exit"]["values"]["accept_len"][0] = 7
    elif corruption == "freebonus":
        group["free_exit"]["values"]["bonus"][0] = 999999
    elif corruption == "kernelprefix":
        group["chain_exit"]["values"]["predicts"][0] = 9
    elif corruption == "workerreturn":
        group["worker_exit"]["values"]["next_token_ids"][0] = 7
    else:
        group["state_commit_exit"]["values"]["commit_lens"][0] = 3
    with pytest.raises(ValueError):
        probe.validate_original_events(events, panel, response)
    replay = {
        "case.AR.emitted": [
            {
                "token": t,
                "input_ids": panel["input_ids"],
                "prefix": response["output_ids"][:i],
                "index": i,
            }
            for i, t in enumerate(response["output_ids"])
        ]
    }
    with pytest.raises(ValueError):
        probe.compare_rows(events, [], replay)


def test_progressive_restore_attempts_all_and_retry_accepts_already_original(tmp_path, monkeypatch):
    package = tmp_path / "package"
    package.mkdir()
    patches = tmp_path / "patches"
    applied = [("a", "a.py"), ("b", "b.py")]
    for name in ["a", "b"]:
        (package / (name + ".py")).write_bytes(b"candidate")
        d = patches / name
        d.mkdir(parents=True)
        (d / "original.py").write_bytes(b"original")
        (d / "candidate.py").write_bytes(b"candidate")
    cache = package / "__pycache__"
    cache.mkdir()
    matching = cache / "b.cpython-313.pyc"
    matching.write_bytes(b"stale")
    unrelated = cache / "other.cpython-313.pyc"
    unrelated.write_bytes(b"keep")
    original_write = Path.write_bytes
    primary = OSError("a restore write failed")

    def fail_a(path, data):
        if path == package / "a.py":
            raise primary
        return original_write(path, data)

    invalidations = []
    monkeypatch.setattr(probe.importlib, "invalidate_caches", lambda: invalidations.append(True))
    with monkeypatch.context() as fault:
        fault.setattr(Path, "write_bytes", fail_a)
        with pytest.raises(OSError) as caught:
            probe.restore_baseline(package, patches, applied)
        assert caught.value is primary
    assert applied == [("a", "a.py")] and (package / "b.py").read_bytes() == b"original"
    assert not matching.exists() and unrelated.exists() and invalidations
    # A prior successful entry is harmless if a caller retained it in its ledger.
    applied.append(("b", "b.py"))
    probe.restore_baseline(package, patches, applied)
    assert applied == [] and (package / "a.py").read_bytes() == b"original"
    (package / "a.py").write_bytes(b"unknown third bytes")
    applied.append(("a", "a.py"))
    with pytest.raises(ValueError, match="third"):
        probe.restore_baseline(package, patches, applied)
    assert applied == [("a", "a.py")]


class FakeTensor:
    def __init__(self, values):
        self.values = np.asarray(values)

    def clone(self):
        return FakeTensor(self.values.copy())


def install_fake_dspark(monkeypatch, tmp_path, native, read_contract, archive):
    monkeypatch.setitem(sys.modules, SPEC.name, probe)

    class Stock:
        @classmethod
        def execute(cls, **kwargs):
            return FakeTensor(np.array([0.5], np.float32))

        @classmethod
        def torch(cls, **kwargs):
            return FakeTensor(np.array([0.5], np.float32))

    class Proxy:
        def __init__(self, original):
            self.original = original
            self.calls = 0

    cuda = SimpleNamespace(get_rng_state=lambda: FakeTensor(np.array([7], np.uint8)))
    torch = SimpleNamespace(
        cuda=cuda,
        is_tensor=lambda value: isinstance(value, FakeTensor),
        equal=lambda a, b: probe.byte_equal(a.values, b.values),
    )
    cache = object()
    utils = SimpleNamespace(_get_or_create_chain_verify_buffers=cache)
    reject = SimpleNamespace(chain_speculative_sampling_triton=native)
    module = SimpleNamespace(
        SoftmaxTemp=Stock,
        torch=torch,
        chain_speculative_sampling_triton=native,
        _get_or_create_chain_verify_buffers=cache,
        accept_sampling=lambda **kw: None,
        _accept_sampling_core=lambda **kw: None,
    )
    acceptance = SimpleNamespace(
        snapshot=lambda values: {k: v.values.copy() for k, v in values.items()},
        snapshot_cache=lambda *a: {},
        tensor_contract=lambda *a: {},
        read_contract=read_contract,
        validate_c2_schema=lambda *args: None,
        cache_comparison=lambda *a: pytest.fail("schema failure must precede cache checks"),
        unchanged=probe.byte_equal,
    )
    prior = SimpleNamespace(
        SGLANG_PINS={
            "kernels/ops/speculative/dspark/dspark_accept.py": "pin",
            "kernels/ops/speculative/reject_sampling.py": "pin",
        }
    )
    helpers = {
        "selector_probability_probe": prior,
        "original_acceptance_probe": acceptance,
        "target_construction_probe": SimpleNamespace(TorchTargetProxy=Proxy),
    }
    modules = {
        "torch": torch,
        "sglang.kernels.ops.speculative.reject_sampling": reject,
        "sglang.srt.speculative.dflash_utils": utils,
    }
    monkeypatch.setattr(probe, "sibling", lambda name: helpers[name])
    monkeypatch.setattr(probe.importlib, "import_module", lambda name: modules[name])
    monkeypatch.setattr(probe, "pin_callable", lambda *a: None)
    monkeypatch.setattr(probe, "archive_event", archive)
    monkeypatch.setenv("SPECDEC_ORIGINAL_EVENTS", str(tmp_path))
    monkeypatch.setattr(probe, "_CONTEXT", {})
    monkeypatch.setattr(probe, "_BLOCK", 4)
    probe.install_dspark(module)
    module.test_acceptance = acceptance
    return module


def test_native_postmutation_raw_output_precedes_failing_schema_check(monkeypatch, tmp_path):
    calls = []
    primary = ValueError("postmutation schema failure")

    def archive(stage, tensors, metadata=None):
        calls.append((stage, {k: v.values.copy() for k, v in tensors.items()}))

    def native(**kwargs):
        kwargs["predicts"].values = np.array([4, 15])
        return None

    def read(*args):
        assert any(stage == "chain_raw_exit" for stage, _ in calls)
        raise primary

    module = install_fake_dspark(monkeypatch, tmp_path, native, read, archive)
    with pytest.raises(ValueError) as caught:
        module.chain_speculative_sampling_triton(
            predicts=FakeTensor(np.array([-9])),
            deterministic=True,
            threshold_single=1.0,
            threshold_acc=1.0,
        )
    assert caught.value is primary
    raw = next(values for stage, values in calls if stage == "chain_raw_exit")
    assert raw["predicts"].tolist() == [4, 15]


def test_native_chain_primary_survives_raw_failure_archive_disk_fault(
    monkeypatch, tmp_path, capsys
):
    primary = RuntimeError("native chain failure")

    def archive(stage, *args):
        if stage == "chain_failure":
            raise OSError("failure archive disk error")

    def native(**kwargs):
        raise primary

    module = install_fake_dspark(monkeypatch, tmp_path, native, lambda *a: None, archive)
    with pytest.raises(RuntimeError) as caught:
        module.chain_speculative_sampling_triton(
            predicts=FakeTensor(np.array([-9])),
            deterministic=True,
            threshold_single=1.0,
            threshold_acc=1.0,
        )
    assert caught.value is primary and "disk error" in capsys.readouterr().err


def test_actual_candidate_p_is_archived_before_reference_failure(monkeypatch, tmp_path):
    calls = []
    primary = RuntimeError("ordinary reference failed")

    def archive(stage, tensors, metadata=None):
        calls.append((stage, {k: v.values.copy() for k, v in tensors.items()}))

    module = install_fake_dspark(monkeypatch, tmp_path, lambda **kw: None, lambda *a: None, archive)

    def fail_reference(*a):
        raise primary

    monkeypatch.setattr(probe, "capture_constructor_reference", fail_reference)
    with pytest.raises(RuntimeError) as caught:
        module.SoftmaxTemp.execute(
            logits=FakeTensor(np.zeros((8, 16))),
            temperatures=FakeTensor(np.ones(1)),
            rows_per_request=8,
        )
    assert caught.value is primary
    retained = next(values for stage, values in calls if stage == "constructor_candidate")
    assert retained["candidate_p"].tolist() == [0.5]


@pytest.mark.parametrize(
    "positions", [np.array([99], np.int64), np.array([1.0], np.float32), np.array([[1]], np.int64)]
)
def test_ordinary_positions_must_match_exact_conditional_prefix(positions):
    panel, response, events = fixture()
    plan = probe.build_replay(panel, response, events)
    ar = ordinary(plan)
    ar[0]["values"]["positions"] = positions
    with pytest.raises(ValueError, match="absolute position"):
        probe.compare_rows(events, ar, plan)


def test_staged_proxy_class_source_can_be_archived_without_engine_import():
    # Other tests intentionally import the replacement module; audit imports in a
    # fresh interpreter rather than claiming the shared test process is pristine.
    import subprocess

    checked = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys,inspect;sys.path.insert(0,'scripts');"
            "import original_verifier_model_probe as p;"
            "proxy=p.sibling('target_construction_probe').TorchTargetProxy;"
            "assert 'class TorchTargetProxy' in inspect.getsource(proxy);"
            "assert 'specdec_robustness.native_worker_patch' not in sys.modules",
        ],
        cwd=Path(__file__).parents[2],
        check=True,
        capture_output=True,
        text=True,
    )
    assert checked.returncode == 0


def test_sampler_native_failure_retains_raw_entry_and_restores_instance_hook(monkeypatch):
    class Tensor:
        shape = (1, 248320)
        dtype = "float32"

        def clone(self):
            return self

    primary = RuntimeError("actual ordinary forward failed")

    class Sampler:
        def forward(
            self,
            logits_output,
            sampling_info,
            return_logprob,
            top_logprobs_nums,
            token_ids_logprobs,
            positions,
        ):
            raise primary

    state = Sampler()
    state.enable_deterministic = False
    state.rl_on_policy_target = None
    state.use_ascend_backend = False

    def original_sample(*args):
        return None

    state._sample_from_probs = original_sample
    torch = SimpleNamespace(
        float32="float32",
        isfinite=lambda values: np.array([True]),
        cuda=SimpleNamespace(get_rng_state=lambda: Tensor()),
    )
    monkeypatch.setattr(
        probe, "sibling", lambda name: SimpleNamespace(SGLANG_PINS={"srt/layers/sampler.py": "pin"})
    )
    monkeypatch.setattr(probe, "pin_callable", lambda *a: None)
    monkeypatch.setattr(probe.importlib, "import_module", lambda name: torch)
    monkeypatch.setattr(probe, "require_info", lambda info: None)
    stages = []
    monkeypatch.setattr(probe, "archive_event", lambda stage, *a: stages.append(stage))
    monkeypatch.setattr(
        probe, "_CONTEXT", {"requests": [{"output_ids": [], "origin_input_ids": [10, 20]}]}
    )
    probe.install_sampler(SimpleNamespace(Sampler=Sampler))
    info = SimpleNamespace(temperatures=Tensor(), top_ks=Tensor(), top_ps=Tensor(), min_ps=Tensor())
    with pytest.raises(RuntimeError) as caught:
        state.forward(SimpleNamespace(next_token_logits=Tensor()), info, False, [], [], Tensor())
    assert (
        caught.value is primary
        and stages == ["sampler_entry"]
        and state._sample_from_probs is original_sample
    )


def test_model_runner_source_drift_is_archived_and_rejected_before_baseline(tmp_path):
    package = tmp_path / "package"
    source = package / "srt/model_executor/model_runner.py"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"# source drift\n")
    output = tmp_path / "out"
    with pytest.raises(ValueError, match="ModelRunner source"):
        probe.guard_model_runner_source(package, output)
    assert (
        output / "original-model-source/srt/model_executor/model_runner.py"
    ).read_bytes() == b"# source drift\n"
    evidence = json.loads((output / "model-runner-source.json").read_text())
    assert evidence["git_blob"] != evidence["expected_git_blob"] == probe.MODEL_RUNNER_BLOB


@pytest.mark.parametrize("corruption", ["count_dtype", "probability_shape"])
def test_real_native_schema_guard_rejects_postmutation_after_raw_archival(
    monkeypatch, tmp_path, corruption
):
    real = probe.sibling("original_acceptance_probe")
    calls = []

    def archive(stage, tensors, metadata=None):
        calls.append((stage, {k: v.values.copy() for k, v in tensors.items()}))

    def native(**kwargs):
        if corruption == "count_dtype":
            kwargs["accept_token_num"].values = np.array([1], np.int64)
        else:
            kwargs["target_probs"].values = kwargs["target_probs"].values.reshape(8, 248320)

    module = install_fake_dspark(
        monkeypatch, tmp_path, native, lambda *a: pytest.fail("must fail schema first"), archive
    )
    module.test_acceptance.validate_c2_schema = real.validate_c2_schema
    values = {
        "accept_token_num": np.array([0], np.int32),
        "accept_index": np.zeros((1, 8), np.int32),
        "predicts": np.zeros(8, np.int32),
        "target_probs": np.zeros((1, 8, 248320), np.float32),
        "draft_probs": np.zeros((1, 7, 248320), np.float32),
        "uniform_samples": np.zeros((1, 7), np.float32),
        "uniform_samples_for_final_sampling": np.zeros(1, np.float32),
    }
    with pytest.raises(ValueError, match="unsupported schema"):
        module.chain_speculative_sampling_triton(
            **{k: FakeTensor(v) for k, v in values.items()},
            deterministic=True,
            threshold_single=1.0,
            threshold_acc=1.0,
        )
    raw = next(values for stage, values in calls if stage == "chain_raw_exit")
    if corruption == "count_dtype":
        assert raw["accept_token_num"].dtype == np.int64
    else:
        assert raw["target_probs"].shape == (8, 248320)


@pytest.mark.parametrize("corruption", ["cuda", "device", "stride"])
def test_actual_chain_layout_contract_rejects_cpu_other_device_and_noncontiguous(corruption):
    contract = {
        "target_probs": {
            "cuda": True,
            "device": "cuda:0",
            "shape": [1, 8, 16],
            "stride": [128, 16, 1],
        }
    }
    probe.validate_chain_contract(contract)
    contract["target_probs"][corruption] = {
        "cuda": False,
        "device": "cuda:1",
        "stride": [128, 1, 8],
    }[corruption]
    with pytest.raises(ValueError, match="CUDA/device"):
        probe.validate_chain_contract(contract)


def test_route_evidence_exact_disabled_sentinel_and_identity_failures():
    from types import SimpleNamespace

    class Selector:
        pass

    class Draft:
        pass

    selector = Selector()
    draft = Draft()
    draft.candidate_selector = selector
    worker = SimpleNamespace(
        selector=selector,
        draft_model=draft,
        draft_model_runner=SimpleNamespace(model=draft),
        _selector_sampling_enabled=True,
        _selector_sample=(1, 2),
        lilicorr=None,
        _is_domino=False,
    )
    model = SimpleNamespace(CandidateSelector=Selector, DFlash2DraftModel=Draft)
    module = SimpleNamespace(SIMULATE_ACC_LEN=-1.0)
    evidence = probe.original_route_evidence(worker, module, model, module)
    assert evidence["failed_predicates"] == []
    assert evidence["simulation_value"] == -1.0
    assert evidence["types"]["simulation_value"] == "builtins.float"
    module.SIMULATE_ACC_LEN = 0.0
    worker.draft_model_runner.model = object()
    evidence = probe.original_route_evidence(worker, module, model, module)
    assert evidence["failed_predicates"] == [
        "draft_is_runner_model",
        "declared_simulation_disabled",
    ]


def test_route_evidence_imported_binding_mismatch():
    from types import SimpleNamespace

    class Selector:
        pass

    class Draft:
        pass

    selector, draft = Selector(), Draft()
    draft.candidate_selector = selector
    worker = SimpleNamespace(
        selector=selector,
        draft_model=draft,
        draft_model_runner=SimpleNamespace(model=draft),
        _selector_sampling_enabled=True,
        _selector_sample=(1, 2),
        lilicorr=None,
        _is_domino=False,
    )
    model = SimpleNamespace(CandidateSelector=Selector, DFlash2DraftModel=Draft)
    result = probe.original_route_evidence(
        worker, SimpleNamespace(SIMULATE_ACC_LEN=-1.0), model, SimpleNamespace(SIMULATE_ACC_LEN=0.0)
    )
    assert result["failed_predicates"] == ["imported_simulation_binding_matches"]
    assert result["importer_simulation_value"] == 0.0


def test_simulation_sources_archive_importer_before_rejecting_drift(tmp_path, monkeypatch):
    from types import SimpleNamespace

    package = tmp_path / "package"
    (package / "srt/speculative").mkdir(parents=True)
    (package / "srt/environ.py").write_bytes(b"pinned environ")
    (package / "srt/speculative/spec_utils.py").write_bytes(b"drifted importer")
    monkeypatch.setattr(
        probe,
        "sibling",
        lambda name: SimpleNamespace(
            git_blob=lambda data: (
                "787234e08ec412a501b79a6e7ca9e2a5b0a5df7f" if data == b"pinned environ" else "wrong"
            )
        ),
    )
    output = tmp_path / "evidence"
    with pytest.raises(ValueError, match="simulation importer source differs"):
        probe.guard_simulation_source(package, output)
    assert (
        output / "original-model-source/srt/speculative/spec_utils.py"
    ).read_bytes() == b"drifted importer"
    assert (output / "simulation-importer-source.json").exists()


def test_post_rejection_manifest_fixed_protocol_and_default_unchanged():
    root = Path(__file__).parents[2]
    history = root / "runs/terminal-replay-raw-20261004-003056-d1322440"
    if not history.exists():
        pytest.skip("local immutable inputs unavailable")
    default = probe.load_inputs(history)
    explicit = probe.load_inputs(history, mode="cap32")
    post = probe.load_inputs(history, mode="post_rejection")
    assert default["manifest"] == explicit["manifest"]
    assert "mode" not in default["manifest"]
    assert post["manifest"]["mode"] == "post_rejection"
    assert post["panel"][0]["max_new_tokens"] == 128
    assert post["panel"][0]["input_ids"] == default["panel"][0]["input_ids"]
    assert post["manifest"]["work_seconds_max"] == 750
    with pytest.raises(ValueError, match="unknown fixed"):
        probe.load_inputs(history, mode="cap256")


def test_post_rejection_rows_include_native_reject_successor_and_explicit_aliases():
    panel, response, captured = second_block_fixture()
    replay, coverage = probe.build_post_rejection_replay(panel, response, captured)
    assert {k: v for k, v in coverage.items() if k != "pair_frontier"} == {
        "coverage_met": True,
        "first_rejection_block": 4,
        "successor_block": 30,
        "coverage_reason": "native_rejection_and_successor",
    }
    assert [r["token"] for r in replay["case.AR.emitted"]] == response["output_ids"]
    for label, block in [("first_rejection", 4), ("successor", 30)]:
        rows = replay["case.AR." + label]
        actual = [r for r in rows if r["verify_row"] is not None]
        assert [r["verify_row"] for r in actual] == list(range(8))
        assert all(r["source_block"] == block for r in rows)
        assert all(
            {"rid": "case.AR." + label, "index": r["index"]} in r["prefix_aliases"] for r in rows
        )


def test_post_rejection_missing_successor_preserves_emitted_and_reject_rows():
    panel, response, captured = fixture()
    replay, coverage = probe.build_post_rejection_replay(panel, response, captured)
    assert not coverage["coverage_met"] and coverage["coverage_reason"] == "successor_absent"
    assert set(replay) == {"case.AR.emitted", "case.AR.first_rejection"}
    assert len(replay["case.AR.emitted"]) == len(response["output_ids"])


@pytest.mark.parametrize("corruption", ["history", "prefix", "positions"])
def test_rejection_successor_requires_exact_immediate_native_commit(corruption):
    panel, response, captured = second_block_fixture()
    entries = [e for e in captured if e["stage"] == "accept_entry"]
    pair = probe.validate_rejection_successor(entries[0], entries[1], captured)
    assert pair["committed_tokens"] == [4, 15]
    assert pair["post_verify_length"] == 4
    if corruption == "history":
        entries[1]["context"]["requests"][0]["output_ids"] += [6]
    elif corruption == "prefix":
        entries[1]["values"]["prefix_lens"][0] += 1
    else:
        entries[1]["values"]["positions"] += 1
    with pytest.raises(ValueError, match="immediate committed frontier"):
        probe.validate_rejection_successor(entries[0], entries[1], captured)

"""CPU checks for the separately declared live terminal/release extension."""

import copy
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def module():
    spec = importlib.util.spec_from_file_location(
        "terminal_replay_test", Path("scripts/modal_terminal_replay.py")
    )
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


@pytest.fixture
def cases(module):
    return module.panel(Path("tests/fixtures/prototype-inputs.json").read_bytes())


class Tokenizer:
    def encode(self, text, *, add_special_tokens):
        assert text == "東京 | α" and add_special_tokens is False
        return SimpleNamespace(ids=[115197, 735, 18470])

    def decode(self, ids, *, skip_special_tokens):
        assert skip_special_tokens is False
        pieces = {
            895: "ca",
            56868: "fé",
            735: " |",
            220: " ",
            115197: "東京",
            18470: " α",
            49531: "β",
            57369: "γ",
            7: "blue",
            248046: "<|im_end|>",
        }
        return "".join(pieces.get(token, "x") for token in ids)


def responses(module, cases):
    result = {}
    for case in cases:
        kind = case["kind"]
        if kind == "eos":
            ids, finish = [7, 248046], {"type": "stop", "matched": 248046}
        elif kind == "token":
            ids, finish = module.COPY_IDS[:5], {"type": "stop", "matched": module.STOP_TOKEN}
        elif kind == "string":
            ids, finish = module.COPY_IDS[:7], {"type": "stop", "matched": module.STOP_STRING}
        else:
            ids, finish = [7] * 9, {"type": "length", "length": 9}
        result[case["rid"]] = {
            "output_ids": ids,
            "meta_info": {
                "finish_reason": finish,
                "completion_tokens": len(ids),
                "reasoning_tokens": 0,
                "spec_verify_ct": 1,
                "spec_num_correct_drafts": 7,
                "spec_num_proposed_drafts": 7,
            },
        }
    return result


def test_plan_is_three_fixed_phases_no_compute(module, cases):
    plan = module.plan()
    assert module.app is None and plan["compute_started"] is False
    assert plan["phases"] == ["observer-off/speculative", "speculative", "ar-replay"]
    assert (
        plan["work_seconds"],
        plan["platform_seconds"],
        plan["retries"],
        plan["max_containers"],
    ) == (750, 900, 0, 1)
    assert len(cases) == 6 and sum(case["max_new_tokens"] for case in cases) == 91
    assert [case["kind"] for case in cases] == [
        "eos",
        "sentinel",
        "token",
        "sentinel",
        "string",
        "sentinel",
    ]
    assert [case["prompt_tokens"] for case in cases] == [19, 46, 42, 46, 42, 46]
    assert all(case["require_reasoning"] is False for case in cases)
    assert all(case["top_k"] == 20 and case["top_p"] == 0.95 for case in cases)


def test_isolated_modal_entrypoint_can_find_source_package(module, monkeypatch):
    import sys

    expected = str(Path(module.__file__).resolve().parents[1] / "src")
    monkeypatch.setattr(sys, "path", [p for p in sys.path if p != expected])
    monkeypatch.setattr(sys, "argv", ["modal", "run", "--detach"])
    monkeypatch.setattr(module, "worker", object())

    def check_preflight(root):
        assert str(root / "src") in sys.path
        raise RuntimeError("stop before submission")

    monkeypatch.setattr(module, "preflight", check_preflight)
    with pytest.raises(RuntimeError, match="stop before submission"):
        module.modal_main(approve_spend=True)


def test_payload_uses_actual_stops_without_seed_or_mutation(module, cases):
    before = copy.deepcopy(cases)
    values = [module.payload(case) for case in cases]
    assert values[2]["sampling_params"]["stop_token_ids"] == [115197]
    assert values[4]["sampling_params"]["stop"] == ["東京 | α"]
    assert values[0]["sampling_params"]["stop_token_ids"] == []
    assert all("sampling_seed" not in value["sampling_params"] for value in values)
    assert all(value["sampling_params"]["ignore_eos"] is False for value in values)
    assert all(value["sampling_params"]["no_stop_trim"] is True for value in values)
    assert cases == before


def test_old_panel_is_unchanged(module):
    data = Path("tests/fixtures/prototype-inputs.json").read_bytes()
    assert len(module.base.panel(data)) == 12
    with pytest.raises(ValueError, match="hash"):
        module.panel(data + b" ")


def test_prefix_boundary_gate_with_tokenizer_double(module, tmp_path, monkeypatch):
    monkeypatch.setattr(module, "tokenizer_assets", lambda path: dict(module.ASSET_HASHES))
    monkeypatch.setattr(
        module,
        "tokenizer_module",
        lambda path: SimpleNamespace(
            __version__="0.22.2", Tokenizer=SimpleNamespace(from_file=lambda name: Tokenizer())
        ),
    )
    _, evidence = module.verify_tokenizer(tmp_path)
    assert evidence["stop_token_prefix"] == 5 and evidence["stop_string_prefix"] == 7
    assert evidence["stop_string_ids"] == [115197, 735, 18470]
    assert evidence["decoded_prefixes"] == module.COPY_PREFIXES
    monkeypatch.setattr(module, "COPY_PREFIXES", ["wrong"] * 9)
    with pytest.raises(ValueError, match="boundaries"):
        module.verify_tokenizer(tmp_path)


def test_tokenizer_hash_and_escape_fail_before_loading(module, tmp_path):
    for name in module.ASSET_HASHES:
        (tmp_path / name).write_text("{}")
    with pytest.raises(ValueError, match="assets"):
        module.verify_tokenizer(tmp_path)
    (tmp_path / "tokenizer.json").unlink()
    (tmp_path / "tokenizer.json").symlink_to(Path("pyproject.toml").resolve())
    with pytest.raises(ValueError, match="escapes"):
        module.tokenizer_assets(tmp_path)


def prerequisite_fixture(module, tmp_path, monkeypatch):
    documents = {
        "summary.json": {"finite_conditional_gate": "passed"},
        "source.json": {"run_id": module.PREVIOUS_RUN, "files": {"old.py": "hash"}, "gates": []},
        "status.json": {
            "completed_phases": ["speculative", "ar-replay"],
            "status": "diagnostic_collection_complete",
        },
        "audit.json": {
            "run_id": module.PREVIOUS_RUN,
            "audit_completed": True,
            "raw_equality_observation": "complete_equal",
            "protocol_issues": [],
            "compared_emitted_rows": 562,
            "differing_emitted_rows": 0,
        },
    }
    for name, value in documents.items():
        (tmp_path / name).write_text(json.dumps(value))
    for name, attr in (
        ("summary.json", "PREVIOUS_SUMMARY"),
        ("source.json", "PREVIOUS_SOURCE"),
        ("audit.json", "INDEPENDENT_AUDIT"),
    ):
        monkeypatch.setattr(module, attr, module.base.digest((tmp_path / name).read_bytes()))
    return tmp_path / "audit.json"


def test_changed_prerequisite_or_audit_rejected(module, tmp_path, monkeypatch):
    audit = prerequisite_fixture(module, tmp_path, monkeypatch)
    assert module.read_prerequisite(tmp_path, audit)["run_id"] == module.PREVIOUS_RUN
    original = audit.read_bytes()
    audit.write_text("{}")
    with pytest.raises(ValueError, match="independent"):
        module.read_prerequisite(tmp_path, audit)
    audit.write_bytes(original)
    (tmp_path / "summary.json").write_text("{}")
    with pytest.raises(ValueError, match="prerequisite"):
        module.read_prerequisite(tmp_path, audit)


def test_previous_source_files_must_remain_byte_identical(module, tmp_path, monkeypatch):
    (tmp_path / "old.py").write_bytes(b"original")
    (tmp_path / "new.py").write_bytes(b"extension")
    monkeypatch.setattr(module, "FILES", ("old.py", "new.py"))
    gate = {"candidate_files": {"old.py": module.base.digest(b"original")}}
    assert len(module.freeze_sources(tmp_path, gate)) == 2
    (tmp_path / "old.py").write_bytes(b"changed")
    with pytest.raises(ValueError, match="source changed"):
        module.freeze_sources(tmp_path, gate)


def test_all_stops_have_actual_earliest_causes(module, cases):
    assert module.terminal_coverage(cases, responses(module, cases), Tokenizer())["passed"]


@pytest.mark.parametrize("index", [0, 2, 4])
def test_missing_natural_stop_is_failed_coverage_not_a_pass(module, cases, index):
    result = responses(module, cases)
    case = cases[index]
    result[case["rid"]] = {
        "output_ids": [7] * case["max_new_tokens"],
        "meta_info": {"finish_reason": {"type": "length"}},
    }
    report = module.terminal_coverage(cases, result, Tokenizer())
    assert report["passed"] is False and len(report["cases"]) == 6


@pytest.mark.parametrize("index", [0, 2, 4])
def test_stop_after_earlier_matching_prefix_fails(module, cases, index):
    result = responses(module, cases)
    entry = result[cases[index]["rid"]]
    entry["output_ids"] += entry["output_ids"][-1:]
    assert module.terminal_coverage(cases, result, Tokenizer())["passed"] is False


def test_wrong_or_missing_terminal_response_fails(module, cases):
    result = responses(module, cases)
    result[cases[2]["rid"]]["meta_info"]["finish_reason"]["matched"] = 248046
    assert module.terminal_coverage(cases, result, Tokenizer())["passed"] is False
    result.pop(cases[0]["rid"])
    with pytest.raises(ValueError, match="coverage"):
        module.terminal_coverage(cases, result, Tokenizer())


@pytest.mark.parametrize(
    "phase,observe", [("speculative", False), ("speculative", True), ("ar-replay", True)]
)
def test_child_bootstrap_is_fatal_and_observer_mode_explicit(module, tmp_path, phase, observe):
    (tmp_path / phase).mkdir()
    env = module.phase_environment(tmp_path, phase, observe=observe)
    assert env["SPECDEC_TERMINAL_OBSERVER"] == str(int(observe))
    assert env["SPECDEC_SAMPLING_REPLAY_PHASE"] == phase
    assert "os._exit(78)" in (tmp_path / phase / "bootstrap/sitecustomize.py").read_text()
    assert env["SPECDEC_SAMPLING_REPLAY_PANEL"] == str(tmp_path / "panel.json")


def draw(module, root, rid, *, suffix, token=7, rng=3, dtype=np.float32):
    root.mkdir(parents=True, exist_ok=True)
    arrays = {
        "raw_logits": np.array([[0.0, 1.0]], dtype=dtype),
        "probabilities": np.array([[0.25, 0.75]], dtype=np.float32),
        "tokens": np.array([token], dtype=np.int32),
        "rng_before": np.array([1, 2], dtype=np.uint8),
        "rng_after": np.array([rng, 4], dtype=np.uint8),
    }
    path = root / f"{suffix}.npz"
    np.savez(path, **arrays)
    return {
        "stage": "row_result",
        "context": {"phase": "request", "requests": [{"rid": rid, "output_ids": [7] * 7}]},
        "payload": {"row_index": 1},
        "arrays": path.name,
        "arrays_sha256": module.base.digest(path.read_bytes()),
        "array_keys": {key: key for key in arrays},
    }


@pytest.mark.parametrize("change", ["none", "token", "rng", "dtype", "metadata", "missing"])
def test_passivity_compares_actual_postterminal_draws(module, tmp_path, cases, change):
    rid = cases[2]["rid"]  # Copy token stop ends at prefix5; this draw is beyond it.
    a = draw(module, tmp_path / "observer-off", rid, suffix="a")
    b = draw(
        module,
        tmp_path,
        rid,
        suffix="b",
        token=8 if change == "token" else 7,
        rng=9 if change == "rng" else 3,
        dtype=np.float64 if change == "dtype" else np.float32,
    )
    if change == "metadata":
        b["payload"]["unexpected"] = True
    rs = responses(module, cases)
    on = [] if change == "missing" else [b]
    if not on:
        with pytest.raises(ValueError, match="no actual"):
            module.compare_observer(tmp_path, cases, rs, rs, [a], on)
    else:
        assert module.compare_observer(tmp_path, cases, rs, rs, [a], on)["passed"] == (
            change == "none"
        )


def test_passivity_rejects_duplicate_and_tampered_raw_records(module, tmp_path, cases):
    a = draw(module, tmp_path / "observer-off", cases[0]["rid"], suffix="a")
    b = draw(module, tmp_path, cases[0]["rid"], suffix="b")
    rs = responses(module, cases)
    with pytest.raises(ValueError, match="duplicate"):
        module.compare_observer(tmp_path, cases, rs, rs, [a, a], [b])
    (tmp_path / "b.npz").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="hash"):
        module.compare_observer(tmp_path, cases, rs, rs, [a], [b])


def test_launcher_requires_approved_detach(module):
    with pytest.raises(ValueError, match="approved detached"):
        module.modal_main()


def test_shared_draft_allocator_scope_is_explicit(module, monkeypatch):
    monkeypatch.setattr(module.base, "audit_server", lambda *a, **k: None)
    module.audit_server({"speculative_draft_window_size": None}, speculative=True)
    for info in ({}, {"speculative_draft_window_size": 64}):
        with pytest.raises(ValueError, match="shared draft allocator"):
            module.audit_server(info, speculative=True)


def lifecycle_fixture(module, root, cases):
    """Run the actual passive producer against deterministic allocator doubles."""
    from test_lifecycle_probe import MambaSlotAllocator, Rows, TokenToKVPoolAllocator, Vector

    from specdec_robustness import lifecycle_probe as lifecycle

    response = responses(module, cases)
    events = []
    for phase in ("speculative", "ar-replay"):
        directory = root / phase / "lifecycle"
        observer = lifecycle.Observer(directory, "test-panel")
        observer.emit("observer_installed", commit=lifecycle.COMMIT, source_hashes=lifecycle.HASHES)
        allocator = TokenToKVPoolAllocator()
        allocator.free_pages = [1, 2, 3, 4]
        allocator.free_group = None
        pool = SimpleNamespace(
            req_generation=[0, 0],
            req_index_to_mamba_index_mapping=[0, 1],
            enable_mamba_extra_buffer=False,
            enable_mamba_extra_buffer_lazy=False,
            mamba_ping_pong_track_buffer_size=1,
            req_to_token=Rows(),
            free_slots=[1],
            size=1,
            mamba_allocator=MambaSlotAllocator(),
        )
        pool.mamba_allocator.free_slots = [1]
        observer.initialized_pool(pool)
        observer.initialized_allocator(allocator)
        for case in cases:
            rid = case["rid"]
            emitted = response[rid]["output_ids"]
            extra = [7] if phase == "speculative" and case["kind"] == "token" else []
            full = emitted + extra
            pool.req_generation[1] += 1
            pool.free_slots = []
            pool.mamba_allocator.free_slots = []
            allocator.free_pages = [4]
            allocator.free_group = []
            req = SimpleNamespace(
                rid=rid,
                kv=SimpleNamespace(
                    req_pool_idx=1,
                    mamba_pool_idx=Vector([1]),
                    mamba_ping_pong_track_buffer=None,
                    kv_allocated_len=3,
                    cache_protected_len=0,
                    is_kv_released=False,
                ),
                owned_kv_len=lambda: 2,
                output_ids=full,
                finished_len=len(emitted),
                finished_reason=SimpleNamespace(
                    to_json=lambda rid=rid: response[rid]["meta_info"]["finish_reason"]
                ),
                require_reasoning=False,
                _think_end_matcher=None,
                _think_end_match_len=0,
            )
            observer.allocation(pool, req)

            def release(request, tree, allocator=allocator, pool=pool):
                allocator.free_group.append([1, 2, 3])
                pool.free_slots = [1]
                pool.mamba_allocator.free_slots = [1]
                request.kv.req_pool_idx = request.kv.mamba_pool_idx = None
                request.kv.is_kv_released = True

            observer.release(release, req, SimpleNamespace(token_to_kv_pool_allocator=allocator))
            allocator.free_pages += [1, 2, 3]
            allocator.free_group = None
            observer.finish(allocator)
            if phase != "speculative":
                continue
            array_root = root / phase
            array_root.mkdir(exist_ok=True)
            for index, token in enumerate(full):
                path = array_root / f"{rid}-{index}.npz"
                np.savez(path, tokens=np.array([token], dtype=np.int32))
                events.append(
                    {
                        "stage": "sampler_result" if index == 0 else "row_result",
                        "context": {
                            "request_ids": [rid],
                            "requests": [{"output_ids": [] if index == 0 else full[:1]}],
                        },
                        "payload": {} if index == 0 else {"row_index": index - 1},
                        "arrays": str(path.relative_to(root)),
                        "arrays_sha256": module.base.digest(path.read_bytes()),
                        "array_keys": {"tokens": "tokens"},
                    }
                )
            slot = array_root / f"{rid}-slot.npz"
            np.savez(slot, req_pool_indices=np.array([1], dtype=np.int64))
            events.append(
                {
                    "stage": "forward_entry",
                    "context": {"request_ids": [rid]},
                    "payload": {},
                    "arrays": str(slot.relative_to(root)),
                    "arrays_sha256": module.base.digest(slot.read_bytes()),
                    "array_keys": {"req_pool_indices": "req_pool_indices"},
                }
            )
    return response, events


def test_lifecycle_producer_join_requires_real_stops_draws_and_reuse(module, tmp_path, cases):
    response, events = lifecycle_fixture(module, tmp_path, cases)
    result = module.lifecycle_gate(tmp_path, cases, response, response, events)
    assert result["passed"] is True and result["discarded_postterminal_draws"] == 1
    assert len(result["phases"]["speculative"]["reuse"]) == 5
    assert all(row["same_request_slot"] for row in result["phases"]["speculative"]["reuse"])


@pytest.mark.parametrize("fault", ["returned_prefix", "draw_missing", "slot_missing", "off_hooks"])
def test_lifecycle_join_rejects_incomplete_or_contradictory_evidence(
    module, tmp_path, cases, fault
):
    response, events = lifecycle_fixture(module, tmp_path, cases)
    if fault == "returned_prefix":
        response[cases[0]["rid"]]["output_ids"][0] = 999
    elif fault == "draw_missing":
        events = [event for event in events if event["stage"] != "sampler_result"]
    elif fault == "slot_missing":
        events = [event for event in events if event["stage"] != "forward_entry"]
    else:
        (tmp_path / "observer-off/speculative/lifecycle").mkdir(parents=True)
    with pytest.raises(ValueError):
        module.lifecycle_gate(tmp_path, cases, response, response, events)


def test_missing_lifecycle_files_never_counts_as_pass(module, tmp_path, cases):
    result = responses(module, cases)
    with pytest.raises(ValueError, match="invalid lifecycle"):
        module.lifecycle_gate(tmp_path, cases, result, result, [])

"""CPU fault controls for the new observer; no GPU correctness claim."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

sys.path[:0] = [
    str(Path(__file__).resolve().parents[1] / "scripts"),
    str(Path(__file__).resolve().parents[1] / "src"),
]
import original_graph_observer as observer  # noqa: E402


def test_fused_snapshot_fault_does_not_manufacture_native_fallback(monkeypatch: Any) -> None:
    fault = OSError("archive fault")
    calls = []
    monkeypatch.setattr(observer, "_OBSERVER_PRIMARY", None)
    monkeypatch.setattr(observer, "_WORKER", object())
    monkeypatch.setattr(observer, "cache_values", lambda _: {})

    def snapshot(*args: Any, **kwargs: Any) -> None:
        raise fault

    monkeypatch.setattr(observer, "array_record", snapshot)

    def native(**kwargs: Any) -> str:
        calls.append(kwargs)
        return "native"

    enabled = True
    try:
        result = observer.observed_fused_call(native, {"input": 7})
    except Exception:
        enabled = False  # mirrors the pinned worker's native fallback catch
        result = "fallback"
    assert result == "native" and enabled and calls == [{"input": 7}]
    assert observer._OBSERVER_PRIMARY is fault


def test_real_native_failure_still_reaches_original_catch(monkeypatch: Any) -> None:
    primary = RuntimeError("native kernel failure")
    monkeypatch.setattr(observer, "_OBSERVER_PRIMARY", None)
    monkeypatch.setattr(observer, "_WORKER", object())
    monkeypatch.setattr(observer, "cache_values", lambda _: {})
    monkeypatch.setattr(observer, "array_record", lambda *a, **k: None)

    def native(**kwargs: Any) -> None:
        raise primary

    with pytest.raises(RuntimeError) as caught:
        observer.observed_fused_call(native, {})
    assert caught.value is primary
    assert observer._OBSERVER_PRIMARY is None


def test_secondary_archive_fault_retains_first_observer_object(monkeypatch: Any) -> None:
    primary, secondary = OSError("first"), ValueError("second")
    monkeypatch.setattr(observer, "_OBSERVER_PRIMARY", None)
    observer.remember_observer_failure(primary)
    observer.remember_observer_failure(secondary)
    assert observer._OBSERVER_PRIMARY is primary


def test_greedy_block_oracle_checks_bonus_full_tail_and_inactive_slot(monkeypatch: Any) -> None:
    import numpy as np
    import original_graph_probe as probe

    candidates = np.arange(11, 19, dtype=np.int64).reshape(1, 8)
    targets = np.array([[12, 13, 99, 15, 16, 17, 18, 19]], dtype=np.int64)
    logits = np.zeros((8, 248320), dtype=np.float32)
    logits[np.arange(8), targets[0]] = 1
    out = np.array([[12, 13, 99, 15, 16, 17, 18, 0]], dtype=np.int64)
    expected = {
        "accept_len": np.array([2], dtype=np.int32),
        "commit_lens": np.array([3], dtype=np.int32),
        "bonus": np.array([99], dtype=np.int64),
        "out_tokens": out,
        "new_seq_lens": np.array([23], dtype=np.int64),
        "target_predict": targets,
    }
    rng = {"cpu_rng": np.array([1], dtype=np.uint8), "cuda_rng": np.array([2], dtype=np.uint8)}
    entry = {
        "candidates": candidates,
        "target_logits": logits,
        "prefix_lens": np.array([20], dtype=np.int64),
        **rng,
    }
    fused = {
        "candidates": candidates,
        "target_top1": targets,
        "prefix_lens": entry["prefix_lens"],
        "accept_cache": np.array([2], dtype=np.int32),
    }
    names = {
        "accept_lens_out": "accept_len",
        "commit_lens_out": "commit_lens",
        "bonus_ids_out": "bonus",
        "out_tokens_out": "out_tokens",
        "new_seq_lens_out": "new_seq_lens",
    }
    fused |= {k: expected[v] for k, v in names.items()}
    for key, kind in (
        ("commit_lens", "commit_lens"),
        ("bonus_id", "bonus"),
        ("out_tokens", "out_tokens"),
        ("new_seq_lens", "new_seq_lens"),
    ):
        for slot in range(2):
            fused[key + "_cache_" + str(slot)] = expected[kind].copy()
    arrays = {
        "accept_entry": entry,
        "accept_exit": {**expected, **rng},
        "fused_entry": fused,
        "fused_exit": {k: v.copy() for k, v in fused.items()},
        "accept_raw_exit": {"return_" + str(i): expected[k] for i, k in enumerate(expected)},
        "mamba_commit_entry": {
            "seq_lens_pre_verify": np.array([20]),
            "seq_lens_post_verify": np.array([23]),
            "commit_lens": expected["commit_lens"],
        },
        "mamba_native_callback": {"last_correct_step_indices": np.array([2])},
        "draft_kv_commit_entry": {"commit_lens": expected["commit_lens"]},
        "next_draft_entry": {
            "bonus_tokens": expected["bonus"],
            "new_seq_lens": expected["new_seq_lens"],
        },
    }
    events = [
        {
            "stage": stage,
            "payload": {
                "q_is_none": True,
                "all_greedy": True,
                "bs": 1,
                "use_triton": True,
                "slot": int(stage == "accept_exit"),
                "capacity": 1,
                "arrays": {},
            },
        }
        for stage in arrays
    ]
    monkeypatch.setattr(probe, "read_arrays", lambda root, event: arrays[event["stage"]])
    result = probe.verify_greedy_block(Path("unused"), events, 20)
    assert result["native_numeric_met"] and result["committed_ids"] == [12, 13, 99]
    assert result["full_out_tokens"] == [12, 13, 99, 15, 16, 17, 18, 0]
    arrays["fused_exit"]["out_tokens_cache_1"][0, 7] = 777
    with pytest.raises(ValueError, match="inactive pingpong"):
        probe.verify_greedy_block(Path("unused"), events, 20)


@pytest.mark.parametrize("corruption", ["temperature_shape", "soft_q", "selected_id", "tail"])
def test_folded_consumption_rejects_real_schema_corruptions(corruption: str) -> None:
    import numpy as np
    import original_graph_probe as probe

    ids = np.arange(7, dtype=np.int64)
    sparse = np.stack((ids, ids + 7), axis=-1)[None]
    q = np.zeros((1, 7, 2), dtype=np.float32)
    q[:, :, 0] = 1
    values = {
        "sampler_out": ids.copy(),
        "sampler_greedy_mask": np.array([True]),
        "sampler_temperatures": np.array([1.0], dtype=np.float32),
        "sampler_q_out": q,
        "sampler_candidate_out": sparse,
    }
    candidates = [99, *ids.tolist()]
    probe.validate_folded_greedy(values, candidates)
    if corruption == "temperature_shape":
        values["sampler_temperatures"] = np.array([[1.0]], dtype=np.float32)
    elif corruption == "soft_q":
        q[0, 0] = [0.5, 0.5]
    elif corruption == "selected_id":
        sparse[0, 0, 0] = 888
    else:
        values["sampler_out"][0] = 777
    with pytest.raises(ValueError):
        probe.validate_folded_greedy(values, candidates)


@pytest.mark.parametrize("source", ["synthetic", "real"])
def test_report_retains_behavioral_mismatch_without_hiding_complete_panel(
    monkeypatch: Any, tmp_path: Path, source: str
) -> None:
    import copy
    import time

    import original_graph_probe as probe
    from test_original_graph_probe import graph_inputs

    # SYNTHETIC CPU FIXTURE or the frozen local inputs (skipped, path named, when absent).
    _, cases = probe.input_panel(graph_inputs(probe, monkeypatch, tmp_path, source))
    ordinary = [
        {
            "rid": c["rid"],
            "family": c["family"],
            "raw_response": {
                "output_ids": [7],
                "text": "x",
                "meta_info": {"finish_reason": {"type": "stop"}, "completion_tokens": 1},
            },
            "task_completion_met": True,
            "task_score": {"success": True},
        }
        for c in cases
    ]
    candidate = copy.deepcopy(ordinary)
    candidate[0]["raw_response"]["output_ids"] = [8]
    monkeypatch.setattr(probe.terminal, "terminal_coverage", lambda *args: {"passed": True})
    monkeypatch.setattr(probe, "descriptive_logits", lambda *args: [])
    audit = {
        "protocol_met": True,
        "native_numeric_met": True,
        "graph_coverage_met": True,
        "lifecycle_met": True,
    }
    report = probe.assemble_report(
        Path("unused"),
        "A",
        cases,
        {"ordinary_off": ordinary, "original_off_before": candidate},
        {"ordinary_off": audit, "original_off_before": audit},
        None,
        None,
        time.monotonic() + 30,
    )
    assert report["status"] == "graph_collection_complete"
    assert report["greedy_identity_met"] is False and report["gate_pass"] is False
    assert len(report["identity_findings"]) == 36
    assert len(report["task_findings"]) == 24


def write_process_fixture(root: Path, corruption: str | None = None) -> str:
    import json

    code_sha = "a" * 64
    install = {
        "stage": "observer_install",
        "context": None,
        "payload": {
            "sha256": code_sha,
            "capture_tensor_snapshots": False,
            "constructor_patched": False,
        },
    }
    header = {
        "stage": "source_hook",
        "context": None,
        "payload": {
            "relative": "srt/managers/tp_worker.py",
            "sha256": "b" * 64,
            "callable": {
                "path": "/installed/sglang/srt/managers/tp_worker.py",
                "line": 100,
                "qualname": "TpModelWorker.forward_batch_generation",
                "sha256": "c" * 64,
            },
        },
    }
    active = [
        install,
        header,
        {"stage": "worker_entry", "context": {"request_ids": ["req"]}, "payload": {}},
        {"stage": "worker_exit", "context": {"request_ids": ["req"]}, "payload": {}},
    ]
    idle = [install, header]
    if corruption in {"idle_model", "idle_capture"}:
        idle = [
            *idle,
            {
                "stage": "forward_entry" if corruption == "idle_model" else "capture_setup",
                "context": None,
                "payload": {},
            },
        ]
    if corruption == "duplicate_header":
        idle = [*idle, header]
    if corruption in {"source_sha", "callable_path"}:
        header = json.loads(json.dumps(header))
        if corruption == "source_sha":
            header["payload"]["sha256"] = "d" * 64
        else:
            header["payload"]["callable"]["path"] = "/other/engine.py"
        idle = [install, header]
    if corruption == "code_sha":
        idle = [json.loads(json.dumps(install)), header]
        idle[0]["payload"]["sha256"] = "e" * 64
    records = {15: idle, 43: [install], 44: active}
    if corruption == "extra_active":
        records[45] = active
    for pid, events in records.items():
        for sequence, event in enumerate(events):
            if corruption == "gap" and pid == 15 and sequence == 1:
                sequence = 2
            name = f"{pid}-{sequence:07d}.json"
            if corruption == "filename" and pid == 15 and sequence == 1:
                name = "15-1.json"
            (root / name).write_text(json.dumps(event))
    return code_sha


def test_import_only_bootstrap_headers_are_retained_not_model_coverage(tmp_path: Path) -> None:
    import original_graph_probe as probe

    sha = write_process_fixture(tmp_path)
    events = probe.read_events(tmp_path, sha)
    assert {e["pid"] for e in events} == {44}
    provenance = events[0]["process_evidence"]
    assert [p["pid"] for p in provenance] == [15, 43, 44]
    assert provenance[0]["stages"] == ["observer_install", "source_hook"]
    assert [p["active"] for p in provenance] == [False, False, True]
    assert len(list(tmp_path.glob("*.json"))) == 7


@pytest.mark.parametrize(
    "corruption",
    [
        "idle_model",
        "idle_capture",
        "duplicate_header",
        "source_sha",
        "callable_path",
        "code_sha",
        "extra_active",
        "gap",
        "filename",
    ],
)
def test_inactive_import_repair_preserves_contamination_guards(
    tmp_path: Path,
    corruption: str,
) -> None:
    import original_graph_probe as probe

    sha = write_process_fixture(tmp_path, corruption)
    with pytest.raises(ValueError):
        probe.read_events(tmp_path, sha)


def test_dense_evidence_copy_actual_cpu_torch_singleton_bf16_and_empty(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    """CPU layout semantics only; the installed diagnostic CUDA path is separate."""
    import json

    import numpy as np

    torch = pytest.importorskip("torch")
    base = torch.arange(16, dtype=torch.int64).reshape(2, 8)
    anchor = base[:, 0][1:]
    assert anchor.shape == (1,) and anchor.stride() == (8,) and anchor.is_contiguous()
    with pytest.raises(RuntimeError, match="stride"):
        anchor.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
    bf16_bits = np.array([0x0000, 0x8000, 0x7FC1], dtype=np.uint16)
    bf16 = torch.from_numpy(bf16_bits.copy()).view(torch.bfloat16)
    bf16_base = torch.tensor([0x8000] * 16, dtype=torch.uint16).view(torch.bfloat16).reshape(2, 8)
    float_bits = np.array([0x00000000, 0x80000000, 0x7FC01234], dtype=np.uint32)
    values = {
        "anchor": anchor,
        "scalar": torch.tensor(9, dtype=torch.int64),
        "empty": torch.empty((0,), dtype=torch.int64),
        "matrix": torch.arange(12, dtype=torch.int64).reshape(3, 4).transpose(0, 1),
        "bf16": bf16,
        "bf16_singleton": bf16_base[:, 0][:1],
        "signed_zero_nan": torch.from_numpy(float_bits.view(np.float32).copy()),
    }
    expected = {
        "anchor": np.array([8], dtype=np.int64).tobytes(),
        "scalar": np.array([9], dtype=np.int64).tobytes(),
        "empty": b"",
        "matrix": np.arange(12, dtype=np.int64).reshape(3, 4).T.tobytes(),
        "bf16": bf16_bits.tobytes(),
        "bf16_singleton": np.array([0x8000], dtype=np.uint16).tobytes(),
        "signed_zero_nan": float_bits.tobytes(),
    }
    original_base = base.view(torch.uint8).numpy().tobytes()
    original_bf16_base = bf16_base.view(torch.uint8).numpy().tobytes()
    monkeypatch.setenv("SPECDEC_ORIGINAL_GRAPH_EVENTS", str(tmp_path))
    monkeypatch.setattr(observer, "outside_capture", lambda: None)
    monkeypatch.setattr(observer, "_SEQ", 0)
    monkeypatch.setattr(observer, "_CONTEXT", None)
    observer.array_record("cpu_layout_control", values)
    with np.load(next(tmp_path.glob("*.npz")), allow_pickle=False) as arrays:
        assert {k: arrays[k].tobytes() for k in arrays.files} == expected
    contracts = json.loads(next(tmp_path.glob("*.contract")).read_text())
    assert contracts["anchor"]["stride"] == [8]
    assert contracts["bf16_singleton"]["stride"] == [8]
    assert base.view(torch.uint8).numpy().tobytes() == original_base
    assert bf16_base.view(torch.uint8).numpy().tobytes() == original_bf16_base

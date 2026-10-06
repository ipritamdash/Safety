"""CPU-only protocol guards; fake tensors do not validate native CUDA numerics."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path
from types import MethodType, SimpleNamespace
from typing import Any

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts/original_acceptance_probe.py"
spec = importlib.util.spec_from_file_location("original_acceptance_probe_test", SCRIPT)
assert spec is not None and spec.loader is not None
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


class Tensor:
    def __init__(self, value: Any, device: Any = "cuda:0") -> None:
        self.array = np.asarray(value)
        self.device = Device(device)
        self.is_cuda = True

    @property
    def dtype(self) -> Any:
        return self.array.dtype

    @property
    def shape(self) -> Any:
        return self.array.shape

    def __getitem__(self, key: Any) -> Tensor:
        return Tensor(self.array[key], self.device)

    def detach(self) -> Tensor:
        return self

    def cpu(self) -> Tensor:
        return self

    def numpy(self) -> Any:
        return self.array

    def clone(self) -> Tensor:
        return Tensor(self.array.copy(), self.device)

    def float(self) -> Tensor:
        return Tensor(self.array.astype(np.float32), self.device)

    def to(self, dtype: Any) -> Tensor:
        return Tensor(self.array.astype(dtype), self.device)

    def stride(self) -> Any:
        return tuple(x // self.array.itemsize for x in self.array.strides)

    def data_ptr(self) -> int:
        return int(self.array.__array_interface__["data"][0])

    def copy_(self, value: Tensor) -> None:
        self.array[...] = value.array

    def scatter_(self, axis: int, indices: Tensor, value: Any) -> None:
        np.put_along_axis(self.array, indices.array, getattr(value, "array", value), axis)


class Device:
    index = 0

    def __init__(self, value: Any) -> None:
        self.value = "cuda:0" if str(value) == "cuda" else str(value)

    def __str__(self) -> str:
        return self.value

    def __eq__(self, other: Any) -> bool:
        return str(self) == str(other)


class Torch:
    float32 = np.dtype(np.float32)
    int32 = np.dtype(np.int32)
    int64 = np.dtype(np.int64)

    def __init__(self) -> None:
        self.rng = Tensor(np.asarray([17, 19, 23], np.uint8))
        self.cuda = SimpleNamespace(
            get_rng_state=lambda: self.rng.clone(),
            set_rng_state=self.set_state,
            manual_seed=self.seed,
        )

    def set_state(self, state: Tensor) -> None:
        self.rng = state.clone()

    def seed(self, seed: int) -> None:
        self.rng.array[0] = seed % 255

    def tensor(self, value: Any, device: Any) -> Tensor:
        return Tensor(np.asarray(value).copy(), device)

    def zeros(self, shape: Any, device: Any, dtype: Any) -> Tensor:
        return Tensor(np.zeros(shape, dtype), device)

    def ones(self, shape: Any, device: Any, dtype: Any) -> Tensor:
        return Tensor(np.ones(shape, dtype), device)

    def empty(self, shape: Any, device: Any, dtype: Any) -> Tensor:
        return Tensor(np.full(shape, -733, dtype), device)

    def is_tensor(self, value: Any) -> bool:
        return isinstance(value, Tensor)

    def equal(self, first: Tensor, second: Tensor) -> bool:
        return bool(probe.unchanged(first.array, second.array))

    def rand(self, shape: Any, dtype: Any, device: Any) -> Tensor:
        self.rng.array[1] += 1
        value = [[0.75, 0.25]] if len(shape) == 2 else [0.125]
        return Tensor(np.asarray(value, dtype).reshape(shape), device)


def fake_boundaries() -> tuple[Any, Any, Any, Any, Any, Any]:
    """Test fixtures for hook/cleanup protocol, not replicas serving as a GPU oracle."""
    torch = Torch()
    utils = SimpleNamespace(_DFLASH_CHAIN_VERIFY_BUFFERS={})
    dspark = SimpleNamespace(torch=torch)
    worker = SimpleNamespace()

    def chain(**kwargs: Any) -> None:
        # Literal fixture writes exercise prefix and untouched-cell checking.
        bs, block = kwargs["candidates"].shape
        for row in range(bs):
            n = row
            kwargs["accept_token_num"].array[row] = n
            retrieve = kwargs["retrive_index"].array[row]
            kwargs["accept_index"].array[row, : n + 1] = retrieve[: n + 1]
            for slot in range(n):
                kwargs["predicts"].array[retrieve[slot]] = kwargs["candidates"].array[row, slot + 1]
            kwargs["predicts"].array[retrieve[n]] = 5

    dspark.chain_speculative_sampling_triton = chain

    def freeaccept(**kwargs: Any) -> Any:
        bs, block = kwargs["candidates"].shape
        gamma = kwargs["gamma"]
        vocab = kwargs["target_logits"].shape[-1]
        key = (0, block)
        cache = utils._DFLASH_CHAIN_VERIFY_BUFFERS.get(key)
        if cache is None or cache["cap_bs"] < bs:
            cap = bs if cache is None else max(bs, cache["cap_bs"] * 2)
            cache = {"cap_bs": cap}
            for name in ("retrieve_index", "retrieve_next_token", "retrieve_next_sibling"):
                cache[name] = Tensor(np.arange(cap * block, dtype=np.int64).reshape(cap, block))
            cache["predicts"] = Tensor(np.full(cap * block, -737, np.int32))
            cache["accept_index"] = Tensor(np.full((cap, block), -739, np.int32))
            cache["accept_token_num"] = Tensor(np.full(cap, -743, np.int32))
            utils._DFLASH_CHAIN_VERIFY_BUFFERS[key] = cache
        calls = {
            "predicts": cache["predicts"][: bs * block],
            "accept_index": cache["accept_index"][:bs],
            "accept_token_num": cache["accept_token_num"][:bs],
            "candidates": kwargs["candidates"],
            "retrive_index": cache["retrieve_index"][:bs],
            "retrive_next_token": cache["retrieve_next_token"][:bs],
            "retrive_next_sibling": cache["retrieve_next_sibling"][:bs],
            "uniform_samples": dspark.torch.rand(
                (bs, gamma), dtype=torch.float32, device=kwargs["candidates"].device
            ),
            "uniform_samples_for_final_sampling": dspark.torch.rand(
                (bs,), dtype=torch.float32, device=kwargs["candidates"].device
            ),
            "target_probs": Tensor(np.full((bs, block, vocab), np.float32(1 / vocab))),
            "draft_probs": kwargs["draft_probs"],
            "threshold_single": 1.0,
            "threshold_acc": 1.0,
            "deterministic": True,
        }
        dspark.chain_speculative_sampling_triton(**calls)
        bonus = gather(
            accept_index=calls["accept_index"],
            predicts=calls["predicts"],
            correct_len=calls["accept_token_num"],
        )
        return calls["accept_token_num"], bonus, Tensor(np.zeros(bs, np.int32))

    def gather(*, accept_index: Tensor, predicts: Tensor, correct_len: Tensor) -> Tensor:
        return Tensor(
            np.asarray(
                [
                    predicts.array[accept_index.array[row, n]]
                    for row, n in enumerate(correct_len.array)
                ],
                np.int64,
            )
        )

    def worker_accept(self: Any, **kwargs: Any) -> Any:
        bs, block = kwargs["candidates"].shape
        shape = (block - 1, kwargs["next_token_logits"].shape[-1])
        old = self._draft_probs_buf
        if old is None or old.shape[0] < bs or old.shape[1:] != shape:
            cap = bs if old is None else max(bs, old.shape[0] * 2)
            self._draft_probs_buf = torch.zeros((cap, *shape), "cuda:0", torch.float32)
        draft = self._draft_probs_buf[:bs]
        try:
            draft.scatter_(-1, kwargs["candidate_ids"], kwargs["q_rows"].float())
            counts, bonus, _ = worker.accept_sampling(
                candidates=kwargs["candidates"],
                target_logits=kwargs["next_token_logits"],
                draft_probs=draft,
                sampling_info=kwargs["sampling_info"],
                draft_input=kwargs["draft_input"],
                gamma=block - 1,
                verify_num_draft_tokens=block,
                cutoff_verify_lens=None,
            )
        finally:
            draft.scatter_(-1, kwargs["candidate_ids"], 0.0)
        return counts.to(torch.int32), bonus.to(torch.int64)

    worker.accept_sampling = freeaccept
    worker.DFlashWorkerV2 = SimpleNamespace(_selector_sampling_accept=worker_accept)
    dspark.gather_two_level_bonus_triton = gather
    state = SimpleNamespace(_draft_probs_buf=None)
    state.accept = MethodType(worker_accept, state)
    alias = torch.empty((3, 2, 2), "cuda:0", torch.int64)
    return torch, worker, dspark, utils, state, alias


def test_complete_frozen_manifest_cpu_only() -> None:
    result = probe.preflight()
    assert result["compute_started"] is False
    assert result["case_manifest_sha256"] == probe.CASE_MANIFEST_SHA256
    records = result["manifest"]["cases"]
    assert len(records) == 35
    assert [r["stage"] for r in records] == ["C1"] * 26 + ["B/C2"] * 7 + ["C2-calibration", "RNG"]
    assert records[-1]["case"]["clone"].startswith("unimplemented")


def test_staged_import_closure_without_torch(tmp_path: Path) -> None:
    for name in probe.SOURCE_FILES:
        (tmp_path / name).write_bytes(SCRIPT.with_name(name).read_bytes())
    checked = subprocess.run(
        [sys.executable, str(tmp_path / SCRIPT.name), "--preflight"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(checked.stdout)["case_manifest_sha256"] == probe.CASE_MANIFEST_SHA256


def test_byte_immutability_includes_nan_payload_and_signed_zero() -> None:
    value = np.asarray([0x7FC00001, 0x80000000], np.uint32).view(np.float32)
    assert probe.unchanged(value, value.copy())
    changed = value.view(np.uint32).copy()
    changed[0] = 0x7FC00002
    assert not probe.unchanged(value, changed.view(np.float32))
    assert not probe.unchanged(value, np.asarray([np.nan, 0.0], np.float32))


def test_exact_two_coin_request_guard() -> None:
    torch = Torch()
    acceptance, final = Tensor(np.zeros((1, 2), np.float32)), Tensor(np.zeros(1, np.float32))
    proxy = probe.TwoCoins(torch, acceptance, final)
    assert proxy.rand((1, 2), dtype=torch.float32, device=acceptance.device) is acceptance
    assert proxy.rand((1,), dtype=torch.float32, device=final.device) is final
    with pytest.raises(ValueError, match="unexpected original"):
        proxy.rand((1,), dtype=torch.float32, device=final.device)
    assert len(proxy.calls) == 3
    bad = probe.TwoCoins(torch, acceptance, final)
    with pytest.raises(ValueError):
        bad.rand((1, 2), dtype=torch.float32, device=acceptance.device, generator=object())
    assert len(bad.calls) == 1


def test_full_lifecycle_protocol_and_declared_exception(tmp_path: Path) -> None:
    torch, worker, dspark, utils, state, alias = fake_boundaries()
    originals = worker.accept_sampling, dspark.chain_speculative_sampling_triton, dspark.torch
    for descriptor in [r for r in probe.manifest()["cases"] if r["stage"] == "B/C2"]:
        directory = tmp_path / descriptor["id"]
        directory.mkdir()
        result = probe.lifecycle_call(
            torch, worker, dspark, utils, state, alias, descriptor, directory, time.monotonic() + 10
        )
        assert result["B"]["lifecycle_controls_equal"]
        if result["C2"]["chain_called"]:
            assert result["C2"]["all_finite_controls_equal"]
        assert originals == (
            worker.accept_sampling,
            dspark.chain_speculative_sampling_triton,
            dspark.torch,
        )
        assert json.loads((directory / "hook-scope.json").read_text())["restored"]
        assert not np.count_nonzero(state._draft_probs_buf.array)


def test_fatal_native_error_and_io_error_restore_hooks(tmp_path: Path, monkeypatch: Any) -> None:
    torch, worker, dspark, utils, state, alias = fake_boundaries()
    primary = RuntimeError("native failure retained")

    def failing(**kwargs: Any) -> None:
        raise primary

    worker.accept_sampling = failing
    originals = worker.accept_sampling, dspark.chain_speculative_sampling_triton, dspark.torch
    real_write = probe.write_json

    def io_fault(path: Path, value: Any) -> None:
        if path.name == "unexpected-exception.json":
            raise OSError("secondary evidence I/O failure")
        real_write(path, value)

    monkeypatch.setattr(probe, "write_json", io_fault)
    descriptor = next(r for r in probe.manifest()["cases"] if r["stage"] == "B/C2")
    with pytest.raises(RuntimeError) as raised:
        probe.lifecycle_call(
            torch, worker, dspark, utils, state, alias, descriptor, tmp_path, time.monotonic() + 10
        )
    assert raised.value is primary
    assert originals == (
        worker.accept_sampling,
        dspark.chain_speculative_sampling_triton,
        dspark.torch,
    )
    assert not np.count_nonzero(state._draft_probs_buf.array)


def test_calibration_seed_io_failure_restores_incoming_rng(
    tmp_path: Path, monkeypatch: Any
) -> None:
    torch, worker, dspark, utils, state, alias = fake_boundaries()
    incoming = torch.cuda.get_rng_state().array.copy()
    real_save, count = probe.save_arrays, 0

    def fault(path: Path, value: Any) -> Any:
        nonlocal count
        if path.name == "call-rng-before.npz":
            count += 1
            if count == 2:
                raise OSError("after seed I/O failure")
        return real_save(path, value)

    monkeypatch.setattr(probe, "save_arrays", fault)
    descriptor = next(r for r in probe.manifest()["cases"] if r["stage"] == "C2-calibration")
    originals = worker.accept_sampling, dspark.chain_speculative_sampling_triton, dspark.torch
    with pytest.raises(OSError, match="after seed"):
        probe.lifecycle_call(
            torch, worker, dspark, utils, state, alias, descriptor, tmp_path, time.monotonic() + 10
        )
    assert np.array_equal(incoming, torch.cuda.get_rng_state().array)
    assert originals == (
        worker.accept_sampling,
        dspark.chain_speculative_sampling_triton,
        dspark.torch,
    )


def test_startup_source_failure_is_durable_without_torch(tmp_path: Path, monkeypatch: Any) -> None:
    def fail_source(output: Path) -> Any:
        probe.write_json(output / "native-source-identities.json", {"original": "wrong-sha"})
        raise ValueError("installed original differs")

    monkeypatch.setattr(probe, "pin_sources", fail_source)
    output = tmp_path / "new-run"
    with pytest.raises(ValueError, match="installed original"):
        probe.run(output)
    summary = json.loads((output / "summary.json").read_text())
    assert summary["status"] == "failed" and len(summary["cases"]) == 35
    assert summary["completed_case_ids"] == []
    assert "installed original differs" in (output / "error.log").read_text()
    with pytest.raises(FileExistsError):
        probe.run(output)


def test_budget_guard_is_before_output_creation(tmp_path: Path) -> None:
    for budget in [0.0, -1.0, 600.001, float("nan"), float("inf")]:
        with pytest.raises(ValueError):
            probe.run(tmp_path / "never-created", budget)
    assert not (tmp_path / "never-created").exists()
    with pytest.raises(TimeoutError):
        probe.deadline_check(time.monotonic() - 1, "guard")


def panel_report(frozen: Any) -> Any:
    return {
        "completed_case_ids": [],
        "cases": [
            {"id": r["id"], "stage": r["stage"], "status": "unattempted"} for r in frozen["cases"]
        ],
        "B": {"findings": [], "passed": None},
        "C1": {"findings": [], "passed": None},
        "C2": {"findings": [], "passed": None},
        "RNG": {},
    }


def mock_numerical_panel(monkeypatch: Any, fail_rng: bool = False) -> Any:
    real_sibling = probe.sibling

    def numerical_c1(*args: Any) -> Any:
        directory = args[-2]
        probe.save_arrays(directory / "raw-before-criteria.npz", {"counts": np.asarray([0])})
        return {"all_finite_controls_equal": False, "scope": "CPU protocol fixture"}

    def numerical_lifecycle(*args: Any) -> Any:
        return {
            "B": {"lifecycle_controls_equal": False},
            "C2": {
                "chain_called": True,
                "captured_gather_equal": True,
                "all_finite_controls_equal": False,
            },
        }

    def rng_run(output: Path) -> Any:
        output.mkdir()
        probe.write_json(output / "raw.json", {"attempted": True})
        if fail_rng:
            raise ValueError("unchanged RNG source guard failed")
        return {"status": "diagnostic_collection_complete", "exact_law": "unverified"}

    def sibling(name: str) -> Any:
        return SimpleNamespace(run=rng_run) if name == "cuda_uniform_probe" else real_sibling(name)

    monkeypatch.setattr(probe, "c1_call", numerical_c1)
    monkeypatch.setattr(probe, "lifecycle_call", numerical_lifecycle)
    monkeypatch.setattr(probe, "sibling", sibling)


def test_numeric_findings_finish_all35_and_c2_aggregate_is_not_gather_only(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    frozen = probe.manifest()
    report = panel_report(frozen)
    torch, worker, dspark, utils, _, _ = fake_boundaries()
    mock_numerical_panel(monkeypatch)
    probe.execute_panel(
        torch, worker, dspark, None, utils, tmp_path, report, frozen, time.monotonic() + 10
    )
    assert report["completed_case_ids"] == [r["id"] for r in frozen["cases"]]
    assert report["B"]["passed"] is False and report["C1"]["passed"] is False
    assert report["C2"]["passed"] is False
    assert all(r["status"] == "complete" for r in report["cases"])


def test_last_helper_protocol_failure_retains_34_prior_cases(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    frozen = probe.manifest()
    report = panel_report(frozen)
    torch, worker, dspark, utils, _, _ = fake_boundaries()
    mock_numerical_panel(monkeypatch, fail_rng=True)
    with pytest.raises(ValueError, match="unchanged RNG source guard"):
        probe.execute_panel(
            torch, worker, dspark, None, utils, tmp_path, report, frozen, time.monotonic() + 10
        )
    assert report["completed_case_ids"] == [r["id"] for r in frozen["cases"][:-1]]
    assert report["cases"][-1]["status"] == "failed"
    failure = tmp_path / "cases/cuda-uniform-controls"
    assert json.loads((failure / "result.json").read_text())["status"] == "failed"
    assert (failure / "evidence/raw.json").is_file()


def test_raw_output_persists_before_c2_dtype_protocol_error(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    torch, worker, dspark, utils, state, alias = fake_boundaries()
    original_chain = dspark.chain_speculative_sampling_triton

    def wrong_dtype(**kwargs: Any) -> None:
        original_chain(**kwargs)
        kwargs["accept_token_num"].array = kwargs["accept_token_num"].array.astype(np.int64)

    dspark.chain_speculative_sampling_triton = wrong_dtype
    originals = worker.accept_sampling, dspark.chain_speculative_sampling_triton, dspark.torch
    descriptor = next(r for r in probe.manifest()["cases"] if r["stage"] == "B/C2")
    with pytest.raises(ValueError, match="unsupported schema"):
        probe.lifecycle_call(
            torch, worker, dspark, utils, state, alias, descriptor, tmp_path, time.monotonic() + 10
        )
    with np.load(tmp_path / "chain-000/raw-after.npz", allow_pickle=False) as arrays:
        assert arrays["accept_token_num"].dtype == np.int64
    assert originals == (
        worker.accept_sampling,
        dspark.chain_speculative_sampling_triton,
        dspark.torch,
    )
    assert not np.count_nonzero(state._draft_probs_buf.array)


def test_c1_unused_index_write_is_a_finding() -> None:
    builder = probe.sibling("original_acceptance_cases")
    case = builder.cases()[0]
    expected = builder.expectation(case)
    block = len(case["candidates"])
    before = {
        "predicts": np.full(block, -701, np.int32),
        "accept_index": np.full((1, block), -703, np.int32),
    }
    after = {k: v.copy() for k, v in before.items()}
    after["accept_token_num"] = np.asarray([expected["accepted_len"]], np.int32)
    n = expected["accepted_len"]
    after["accept_index"][0, : n + 1] = case["retrieve_index"][: n + 1]
    for address, token in expected["expected_predicts_writes"].items():
        after["predicts"][int(address)] = token
    bonus = np.asarray([expected["bonus_token"]], np.int64)
    assert probe.output_comparison(case, before, after, bonus, expected)[
        "unwritten_accept_index_unchanged"
    ]
    after["accept_index"][0, n + 1] = 77
    result = probe.output_comparison(case, before, after, bonus, expected)
    assert result["written_predicts_equal"]
    assert result["unwritten_accept_index_unchanged"] is False


def test_fullcache_masks_detect_inactive_and_retrieve_mutation() -> None:
    key = "(0, 3)"
    values: dict[str, np.ndarray] = {
        "predicts": np.full(9, -1, np.int32),
        "accept_index": np.full((3, 3), -2, np.int32),
        "accept_token_num": np.full(3, -3, np.int32),
        "retrieve_index": np.arange(9, dtype=np.int64).reshape(3, 3),
    }
    before = {name: array.copy() for name, array in values.items()}
    values["predicts"][0], values["accept_index"][0, 0] = 5, 0
    values["accept_token_num"][0] = 0
    captured = {
        "cache_before": {key: before},
        "cache_after": {key: values},
        "active_cache_key": key,
        "after": {"candidates": np.zeros((1, 3), np.int64)},
    }
    masks = {
        "supported": True,
        "predicts_written": np.asarray([True, False, False]),
        "accept_index_written": np.asarray([[True, False, False]]),
    }
    assert probe.cache_comparison(captured, masks)["full_cache_unchanged_outside_native_writes"]
    values["predicts"][8] = 9
    values["retrieve_index"][2, 2] = 99
    result = probe.cache_comparison(captured, masks)
    assert result["full_cache_unchanged_outside_native_writes"] is False
    assert result["cache_field_byte_checks"][key]["predicts"] is False
    assert result["cache_field_byte_checks"][key]["retrieve_index"] is False


def test_unsafe_numeric_output_records_no_substitute_and_continues_cleanup(tmp_path: Path) -> None:
    torch, worker, dspark, utils, state, alias = fake_boundaries()
    original_chain = dspark.chain_speculative_sampling_triton

    def undefined_terminal(**kwargs: Any) -> None:
        original_chain(**kwargs)
        kwargs["predicts"].array[0] = -701

    dspark.chain_speculative_sampling_triton = undefined_terminal
    descriptor = next(r for r in probe.manifest()["cases"] if r["stage"] == "B/C2")
    result = probe.lifecycle_call(
        torch, worker, dspark, utils, state, alias, descriptor, tmp_path, time.monotonic() + 10
    )
    assert result["B"]["lifecycle_controls_equal"]
    assert result["C2"]["unsafe_native_bonus_read_aborted"]
    assert result["C2"]["all_finite_controls_equal"] is False
    assert not (tmp_path / "raw-worker-return.npz").exists()
    assert not (tmp_path / "gather-raw.npz").exists()
    assert not np.count_nonzero(state._draft_probs_buf.array)


def test_pin_failure_archives_original_bytes_first(tmp_path: Path, monkeypatch: Any) -> None:
    package = tmp_path / "installed"
    package.mkdir()
    source = package / "native.py"
    source.write_bytes(b"observed original source bytes\n")
    monkeypatch.setattr(probe, "SOURCE_PINS", {"sglang": {"native.py": "0" * 64}})
    monkeypatch.setattr(
        probe.importlib.util,
        "find_spec",
        lambda name: SimpleNamespace(origin=str(package / "__init__.py")),
    )
    output = tmp_path / "evidence"
    with pytest.raises(ValueError, match="installed original source differs"):
        probe.pin_sources(output)
    assert (output / "native-source/sglang/native.py").read_bytes() == source.read_bytes()
    identities = json.loads((output / "native-source-identities.json").read_text())
    assert identities["sglang/native.py"]["sha256"] == probe.digest(source)


def test_runtime_version_mismatch_archives_actual_metadata_first(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    torch = SimpleNamespace(version=SimpleNamespace(git_version="actual-observed", cuda="12.0"))
    monkeypatch.setattr(probe.importlib.metadata, "version", lambda name: "unexpected")
    with pytest.raises(ValueError, match="pinned runtime"):
        probe.runtime(torch, tmp_path)
    observed = json.loads((tmp_path / "runtime.json").read_text())
    assert observed["torch_git"] == "actual-observed" and observed["cuda"] == "12.0"


def test_import_guard_proves_staged_preflight_is_numpy_stdlib_only(tmp_path: Path) -> None:
    for name in probe.SOURCE_FILES:
        (tmp_path / name).write_bytes(SCRIPT.with_name(name).read_bytes())
    source = """
import sys, importlib.abc, importlib.util, json
class Forbidden(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch','sglang','triton','flashinfer','modal'}:
            raise RuntimeError('native import forbidden: ' + fullname)
sys.meta_path.insert(0, Forbidden())
spec = importlib.util.spec_from_file_location('isolated_probe', sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
print(json.dumps(module.preflight()))
"""
    checked = subprocess.run(
        [sys.executable, "-I", "-c", source, str(tmp_path / SCRIPT.name)],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
    )
    assert json.loads(checked.stdout)["compute_started"] is False


def test_chain_cache_and_evidence_failures_preserve_native_primary(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    torch, worker, dspark, utils, state, alias = fake_boundaries()
    primary = RuntimeError("native chain primary")

    def chain_failure(**kwargs: Any) -> None:
        kwargs["predicts"].array[0] = 5
        raise primary

    dspark.chain_speculative_sampling_triton = chain_failure
    originals = worker.accept_sampling, dspark.chain_speculative_sampling_triton, dspark.torch
    real_cache, real_write = probe.snapshot_cache, probe.write_json

    def cache_failure(*args: Any) -> Any:
        if args[-1] == "failure":
            raise RuntimeError("secondary cache snapshot failure")
        return real_cache(*args)

    def write_failure(path: Path, value: Any) -> None:
        if path.name == "cache-failure-snapshot-error.json":
            raise OSError("tertiary disk failure")
        real_write(path, value)

    monkeypatch.setattr(probe, "snapshot_cache", cache_failure)
    monkeypatch.setattr(probe, "write_json", write_failure)
    descriptor = next(r for r in probe.manifest()["cases"] if r["stage"] == "B/C2")
    with pytest.raises(RuntimeError) as raised:
        probe.lifecycle_call(
            torch, worker, dspark, utils, state, alias, descriptor, tmp_path, time.monotonic() + 10
        )
    assert raised.value is primary
    assert (tmp_path / "chain-000/chain-failure.npz").is_file()
    assert originals == (
        worker.accept_sampling,
        dspark.chain_speculative_sampling_triton,
        dspark.torch,
    )
    assert not np.count_nonzero(state._draft_probs_buf.array)


def test_run_final_evidence_failures_preserve_primary(tmp_path: Path, monkeypatch: Any) -> None:
    primary = ValueError("source primary")
    real_write = probe.write_json
    summary_writes = 0

    def fail_source(output: Path) -> Any:
        raise primary

    def fail_log(*args: Any) -> None:
        raise OSError("secondary log write failed")

    def fail_summary(path: Path, value: Any) -> None:
        nonlocal summary_writes
        if path.name == "summary.json":
            summary_writes += 1
            if summary_writes > 1:
                raise OSError("secondary summary write failed")
        real_write(path, value)

    monkeypatch.setattr(probe, "pin_sources", fail_source)
    monkeypatch.setattr(probe, "exception_log", fail_log)
    monkeypatch.setattr(probe, "write_json", fail_summary)
    output = tmp_path / "new-run"
    with pytest.raises(ValueError) as raised:
        probe.run(output)
    assert raised.value is primary
    assert (output / "preflight.json").is_file()
    assert (output / "manifest.json").is_file()


def test_panel_final_evidence_failures_preserve_primary(tmp_path: Path, monkeypatch: Any) -> None:
    frozen, primary = probe.manifest(), RuntimeError("direct component primary")
    report = panel_report(frozen)
    torch, worker, dspark, utils, _, _ = fake_boundaries()
    real_write, summary_writes = probe.write_json, 0

    def fail_c1(*args: Any) -> Any:
        probe.save_arrays(args[-2] / "raw.npz", {"observed": np.asarray([1], np.int32)})
        raise primary

    def fail_log(*args: Any) -> None:
        raise OSError("secondary log failed")

    def fail_writes(path: Path, value: Any) -> None:
        nonlocal summary_writes
        if path.name == "summary.json":
            summary_writes += 1
        if path.name == "result.json" or (path.name == "summary.json" and summary_writes > 1):
            raise OSError("secondary panel evidence failed")
        real_write(path, value)

    monkeypatch.setattr(probe, "c1_call", fail_c1)
    monkeypatch.setattr(probe, "exception_log", fail_log)
    monkeypatch.setattr(probe, "write_json", fail_writes)
    with pytest.raises(RuntimeError) as raised:
        probe.execute_panel(
            torch, worker, dspark, None, utils, tmp_path, report, frozen, time.monotonic() + 10
        )
    assert raised.value is primary
    assert report["cases"][0]["status"] == "failed"
    assert report["completed_case_ids"] == []
    assert (tmp_path / "cases" / frozen["cases"][0]["id"] / "raw.npz").is_file()


def test_unmodified_rand_calibration_raw_state_and_restore(tmp_path: Path) -> None:
    torch, worker, dspark, utils, state, alias = fake_boundaries()
    incoming = torch.cuda.get_rng_state().array.copy()
    descriptor = next(r for r in probe.manifest()["cases"] if r["stage"] == "C2-calibration")
    result = probe.lifecycle_call(
        torch, worker, dspark, utils, state, alias, descriptor, tmp_path, time.monotonic() + 10
    )
    assert result["C2"]["rand_mode"] == "ordinary original rand"
    assert result["C2"]["all_finite_controls_equal"]
    with (
        np.load(tmp_path / "call-rng-before.npz", allow_pickle=False) as before,
        np.load(tmp_path / "call-rng-after.npz", allow_pickle=False) as after,
    ):
        assert not probe.unchanged(before["state"], after["state"])
    assert probe.unchanged(incoming, torch.cuda.get_rng_state().array)
    scope = json.loads((tmp_path / "hook-scope.json").read_text())
    assert scope["proxy_rand_calls"] == [] and scope["incoming_rng_restored"]

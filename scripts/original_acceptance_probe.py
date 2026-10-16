"""Frozen original DFlash2 Stage B/C component probe; no model or law claim.

Question: does the unchanged installed bound worker preserve its dense sparse-q
buffer across seven fixed calls, and do the actual chain/gather kernels conform
at the 26 explicit dyadic cases? One separately labeled default-rand calibration
and six fresh-generator observations provide raw RNG evidence, not a grid/law
proof. Total35 immutable IDs; no history, model weights, production edits, or
earlier oracle/verdict changes. All real outputs precede criteria. Numerical
differences finish the full panel and remain findings; source/schema/signature/
CUDA/time failures propagate with partial artifacts. No tolerance pass.

Prerequisites: pinned e00930c installed SGLang originals, existing fixed H100 image,
Torch2.13.0+cu130, CUDA13, FlashInfer0.6.18, MAX_JOBS1. One H100/4CPU/16GiB,
600s total work/900s platform, zero retries/max1container. Root's detached launcher
owns spend authorization; this script does not launch. CPU-only preflight:
 .venv/bin/python scripts/original_acceptance_probe.py --preflight
Authorized worker entry: --output NEW_PATH --work-seconds FLOAT (at most600).
See runs/original-acceptance-design/buffer-rejection-next-plan.md. Actual proposal
sampling, universal reduction/CDF/RNG law, full engine/KV/stop/safety/speed remain
unverified. RNG helper is last; its pinned release git guard is not silently relaxed.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib
import importlib.metadata
import importlib.util
import inspect
import json
import math
import os
import subprocess
import sys
import time
import traceback
from collections.abc import Callable, Mapping
from functools import partial
from pathlib import Path
from types import MethodType, SimpleNamespace
from typing import Any

import numpy as np
import numpy.typing as npt

WORK_SECONDS = 600
CASE_MANIFEST_SHA256 = "e34858f568a95b3f6a9f55b9114615add77a19b49091203da66545e037202ef1"
BUILDER_MANIFEST_SHA256 = "9668aa8623f5ff7d89ce59a7dfde17ec84c9dbe1c5c7de759f48ba7622f3ec4b"
SOURCE_PINS = {
    "sglang": {
        "srt/speculative/dflash_worker_v2.py": (
            "99a44f45747a2cfc69423193cf8d2745c9a4ac320e3c200e37fe46395208f91f"
        ),
        "srt/speculative/dflash_utils.py": (
            "dbb3bb6d6a9939d888a7c4e1630080ec3c29a2a4277d1c59e6c5a0f75fd4b4d5"
        ),
        "kernels/ops/speculative/dspark/dspark_accept.py": (
            "1480fec7496edf7cd8fb3e89ceea2b1d4274a6057babac5c23eb1344217c1232"
        ),
        "kernels/ops/speculative/reject_sampling.py": (
            "693a82df61172b330d8cfdb2dfface9e505b883a38a1e59106bf710e38390cb7"
        ),
        "kernels/ops/speculative/dspark/dispatch.py": (
            "8baa09b85ad97aae209b55f40271bdd4168a2b889247dd5aaa6a7dd1e0d1772d"
        ),
    },
    "flashinfer": {
        "sampling.py": ("ee6e2521028064620fb7def8a28da30112d2d633deec73437a3770aca4e24ac4"),
        "jit/sampling.py": ("82208d829c924ee74e4e4ddba06db9d97fd7f42fb753b42b3503f5d8e0a844a8"),
        "utils.py": ("6cb8ebcc25eb65521808bf40a8aaf0c5a868827283955867ae382ad7ec773815"),
        "api_logging.py": ("0302b4ff890c9d0de9c91f340794d8805b68b467690fe3fbec3dfb29f05720ad"),
        "data/include/flashinfer/sampling.cuh": (
            "8ae12bc1efdacd508040a30b06e19bc1b38ab1adb7214ef1599e0f354149a73b"
        ),
        "data/csrc/sampling.cu": (
            "146e486703c541da80e53136f329728df1756f18dcd453ef26e8e4a81af73b9b"
        ),
        "data/csrc/renorm.cu": ("8bad76a1b09f6aecafe5dd38c9e16ce6d53dd0e679b41dcf5d98b66afeb97211"),
        "data/csrc/flashinfer_sampling_binding.cu": (
            "77b3ac8aa75181a6a77ee990bacfba89e3c00a11e5e94a572fad58ded62fa957"
        ),
    },
}
SOURCE_FILES = (
    "original_acceptance_probe.py",
    "original_acceptance_cases.py",
    "cuda_uniform_probe.py",
)


def sibling(name: str) -> Any:
    spec = importlib.util.spec_from_file_location(
        "original_acceptance_" + name, Path(__file__).with_name(name + ".py")
    )
    if spec is None or spec.loader is None:
        raise ValueError("cannot load staged CPU protocol: " + name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def canonical_hash(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    with temporary.open("w") as stream:
        stream.write(json.dumps(value, indent=2, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def evidence_action(primary: BaseException | None, action: Callable[[], Any]) -> None:
    """Secondary evidence failure stays loud without replacing an existing fatal error."""
    try:
        action()
    except BaseException as secondary:
        if primary is None:
            raise
        # Even the fallback stream can be unavailable; the primary still propagates.
        with contextlib.suppress(BaseException):
            traceback.print_exception(secondary, file=sys.stderr)


def exception_log(path: Path, error: BaseException | None) -> None:
    with path.open("a") as log:
        traceback.print_exception(error, file=log)


def save_arrays(path: Path, arrays: Mapping[str, npt.NDArray[Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        payload: dict[str, Any] = dict(arrays)
        np.savez_compressed(stream, allow_pickle=False, **payload)
        stream.flush()
        os.fsync(stream.fileno())
    return digest(path)


def unchanged(before: npt.NDArray[Any], after: npt.NDArray[Any]) -> bool:
    return (
        before.dtype == after.dtype
        and before.shape == after.shape
        and before.tobytes() == after.tobytes()
    )


def lifecycle_uniforms(batch: int, gamma: int) -> tuple[npt.NDArray[Any], npt.NDArray[Any]]:
    if gamma != 2 or not 1 <= batch <= 3:
        raise ValueError("frozen lifecycle requires gamma2/batch1..3")
    return (
        np.asarray([[0.75, 0.25], [0.0, 0.75], [0.0, 0.0]], np.float32)[:batch].copy(),
        np.asarray([0.125, 0.5, 0.875], np.float32)[:batch].copy(),
    )


def manifest() -> dict[str, Any]:
    builder, rng = sibling("original_acceptance_cases"), sibling("cuda_uniform_probe")
    panel = builder.manifest()
    if (
        builder.canonical_hash(panel) != BUILDER_MANIFEST_SHA256
        or builder.CASE_MANIFEST_SHA256 != BUILDER_MANIFEST_SHA256
    ):
        raise ValueError("frozen dyadic panel differs")
    rng_panel = rng.manifest()
    if canonical_hash(rng_panel) != rng.PANEL_SHA256:
        raise ValueError("frozen RNG panel differs")
    records = [{"id": "C1-" + item["id"], "stage": "C1", "case": item} for item in panel["stageC"]]
    for item in panel["stageB"]:
        coins, final = lifecycle_uniforms(item["batch_size"], item["gamma"])
        records.append(
            {
                "id": "B-C2-" + item["id"],
                "stage": "B/C2",
                "case": item,
                "acceptance_uniform_bits": coins.view(np.uint32).tolist(),
                "final_uniform_bits": final.view(np.uint32).tolist(),
                "logits": "all FP32 positive zero; shape(bs*block,V)",
                "temperatures_bits": [1065353216] * item["batch_size"],
            }
        )
    records.extend(
        [
            {
                "id": "C2-native-rand-calibration",
                "stage": "C2-calibration",
                "seed": 20261009,
                "batch_size": 1,
                "gamma": 2,
                "vocab_size": 4097,
                "support_ids": [[7, 13], [31, 32]],
                "q_bits": [[1056964608, 1056964608], [1056964608, 1056964608]],
                "logits": "all FP32 positive zero; shape(3,4097)",
                "temperatures_bits": [1065353216],
                "draws": "original unmodified DSpark torch.rand; incoming default state restored",
            },
            {
                "id": "cuda-uniform-controls",
                "stage": "RNG",
                "case": rng_panel,
                "panel_sha256": rng.PANEL_SHA256,
                "order": "last; source failures propagate",
            },
        ]
    )
    if len(records) != 35 or len({r["id"] for r in records}) != 35:
        raise ValueError("complete frozen35-case panel required")
    return {
        "cases": records,
        "builder_manifest_sha256": BUILDER_MANIFEST_SHA256,
        "source_pins": SOURCE_PINS,
        "reference_commit": "e00930c5489053f26d86b179cee0d087f846acbb",
        "source_files": list(SOURCE_FILES),
        "work_seconds": WORK_SECONDS,
        "runtime": {
            "gpu": "H100",
            "tp": 1,
            "graphs": False,
            "overlap": False,
            "dtype": "float32",
            "top_k": False,
            "top_p": False,
            "min_p": False,
            "penalties": False,
            "verify_cutoffs": None,
            "thresholds": [1.0, 1.0],
            "deterministic_argument": True,
            "deterministic_wrapper_argument_used": False,
            "FLASHINFER_LOGLEVEL": 0,
            "enable_pdl_argument": None,
            "compiler_max_jobs": 1,
        },
        "hooks": [
            "worker freeaccept passive capture/one declared exception",
            "DSpark chain passive raw capture",
            "DSpark module-local exacttwo rand delegator",
        ],
        "law_scope": "finite explicit inputs/coins, no native/full-token/proposal law",
        "unsafe_numeric_outputs": (
            "record raw; abort that native bonus read; cleanup; continue fixed panel"
        ),
        "numerical_differences": "all reported, full panel continues; no tolerance success",
        "old_verdicts_changed": False,
        "models": False,
        "history": None,
    }


def preflight() -> dict[str, Any]:
    frozen = manifest()
    actual = canonical_hash(frozen)
    if actual != CASE_MANIFEST_SHA256:
        raise ValueError("combined manifest differs from preregistration")
    files = {}
    for name in SOURCE_FILES:
        path = Path(__file__).with_name(name)
        if path.is_symlink() or not path.is_file():
            raise ValueError("staged source must be a regular file: " + name)
        files[name] = digest(path)
    return {
        "status": "preflight_complete",
        "manifest": frozen,
        "case_manifest_sha256": actual,
        "source_files": files,
        "compute_started": False,
        "cuda_execution_verified": False,
    }


def deadline_check(deadline: float, point: str) -> None:
    if time.monotonic() >= deadline:
        raise TimeoutError("600s work deadline exhausted: " + point)


def snapshot(tensors: Mapping[str, Any]) -> dict[str, npt.NDArray[Any]]:
    return {key: value.detach().cpu().numpy().copy() for key, value in tensors.items()}


def tensor_contract(tensors: Mapping[str, Any]) -> dict[str, Any]:
    return {
        key: {
            "device": str(value.device),
            "dtype": str(value.dtype),
            "shape": list(value.shape),
            "stride": list(value.stride()),
            "cuda": bool(value.is_cuda),
            "data_ptr": value.data_ptr(),
        }
        for key, value in tensors.items()
    }


def pin_sources(output: Path) -> dict[str, Any]:
    evidence = {}
    for package, pins in SOURCE_PINS.items():
        spec = importlib.util.find_spec(package)
        if spec is None or spec.origin is None:
            raise ValueError("cannot identify installed package: " + package)
        root = Path(spec.origin).parent
        for relative, expected in pins.items():
            source = root / relative
            target = output / "native-source" / package / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(source.read_bytes())
            evidence[package + "/" + relative] = {
                "path": str(source),
                "sha256": digest(source),
                "expected_sha256": expected,
            }
            write_json(output / "native-source-identities.json", evidence)
            if evidence[package + "/" + relative]["sha256"] != expected:
                raise ValueError("installed original source differs: " + relative)
    return evidence


def located(function: Any) -> dict[str, Any]:
    actual = inspect.unwrap(getattr(function, "fn", function))
    path = inspect.getsourcefile(actual)
    if path is None:
        raise ValueError("cannot identify original callable")
    lines, start = inspect.getsourcelines(actual)
    return {
        "path": path,
        "line": start,
        "qualname": actual.__qualname__,
        "sha256": hashlib.sha256("".join(lines).encode()).hexdigest(),
    }


def runtime(torch: Any, output: Path) -> dict[str, Any]:
    versions = {
        name: importlib.metadata.version(name)
        for name in ("torch", "numpy", "triton", "flashinfer-python", "sglang", "sglang-kernel")
    }
    resolved = {
        "versions": versions,
        "torch_git": torch.version.git_version,
        "cuda": torch.version.cuda,
        "compiler_max_jobs": os.environ.get("MAX_JOBS"),
        "compiled_binary_identity": "unverified",
    }
    write_json(output / "runtime.json", resolved)
    if (
        versions["torch"] != "2.13.0+cu130"
        or versions["flashinfer-python"] != "0.6.18"
        or versions["sglang"] != "0.5.21"
        or versions["sglang-kernel"] != "0.4.7"
        or torch.version.cuda != "13.0"
        or os.environ.get("MAX_JOBS") != "1"
    ):
        raise ValueError("pinned runtime/600s compiler contract differs")
    if torch.cuda.device_count() != 1 or "H100" not in torch.cuda.get_device_name(0):
        raise ValueError("requires exactly one H100")
    extension = importlib.import_module("torch.utils.cpp_extension")
    if not extension.CUDA_HOME:
        raise ValueError("CUDA compiler root unavailable")
    cuda = Path(extension.CUDA_HOME)
    cub = next(
        (
            p
            for p in (cuda / "include/cub/version.cuh", cuda / "include/cccl/cub/version.cuh")
            if p.is_file()
        ),
        None,
    )
    if cub is None:
        raise ValueError("CUB version header unavailable")
    archive = output / "runtime-source" / "cub-version.cuh"
    archive.parent.mkdir(parents=True, exist_ok=True)
    archive.write_bytes(cub.read_bytes())
    resolved.update(
        gpu=torch.cuda.get_device_name(0),
        capability=list(torch.cuda.get_device_capability(0)),
        cuda_home=str(cuda),
        cub_header=str(cub),
        cub_sha256=digest(cub),
        compiler_environment={
            key: os.environ.get(key) for key in ("CXX", "CC", "TORCH_CUDA_ARCH_LIST")
        },
    )
    write_json(output / "runtime.json", resolved)
    nvcc = subprocess.run(
        [str(cuda / "bin/nvcc"), "--version"], check=True, capture_output=True, text=True, timeout=5
    )
    resolved.update(
        gpu=torch.cuda.get_device_name(0),
        capability=list(torch.cuda.get_device_capability(0)),
        cuda_home=str(cuda),
        nvcc=nvcc.stdout,
        cub_header=str(cub),
        cub_sha256=digest(cub),
        cub_macros=[
            line for line in cub.read_text().splitlines() if line.startswith("#define CUB_VERSION")
        ],
        compiler_environment={
            key: os.environ.get(key) for key in ("CXX", "CC", "TORCH_CUDA_ARCH_LIST")
        },
    )
    write_json(output / "runtime.json", resolved)
    return resolved


class TwoCoins:
    """DSpark-local delegator: all operations real, exactly two prescribed rand calls."""

    def __init__(self, torch: Any, acceptance: Any, final: Any):
        self.original, self.acceptance, self.final = torch, acceptance, final
        self.calls: list[dict[str, Any]] = []

    def __getattr__(self, name: str) -> Any:
        return getattr(self.original, name)

    def rand(self, *args: Any, **kwargs: Any) -> Any:
        position = len(self.calls)
        wanted = self.acceptance if position == 0 else self.final
        expected = {"dtype": self.original.float32, "device": wanted.device}
        self.calls.append(
            {
                "position": position,
                "shape": list(args[0]) if args else None,
                "kwargs": {key: str(value) for key, value in kwargs.items()},
            }
        )
        if (
            position >= 2
            or args != (tuple(wanted.shape),)
            or kwargs != expected
            or wanted.dtype != self.original.float32
            or not wanted.is_cuda
        ):
            raise ValueError("unexpected original DSpark rand request")
        return wanted


class InjectedPostScatter(RuntimeError):
    pass


class UnsafeNativeGather(RuntimeError):
    """A recorded numeric failure prevents an unsafe original bonus read; no substitute."""


def run(output: Path, work_seconds: float = WORK_SECONDS) -> dict[str, Any]:
    if not math.isfinite(work_seconds) or not 0 < work_seconds <= WORK_SECONDS:
        raise ValueError("positive worker budget cannot exceed600 seconds")
    output.mkdir(parents=True, exist_ok=False)
    deadline = time.monotonic() + work_seconds
    report: dict[str, Any] = {
        "status": "collecting",
        "completed_case_ids": [],
        "cases": [],
        "B": {"findings": [], "passed": None},
        "C1": {"findings": [], "passed": None},
        "C2": {"findings": [], "passed": None},
        "RNG": {"exact_law": "unverified"},
        "full_token_law": "unverified",
        "old_verdicts_changed": False,
    }
    write_json(output / "summary.json", report)
    try:
        checked = preflight()
        frozen = checked["manifest"]
        report["case_manifest_sha256"] = checked["case_manifest_sha256"]
        report["cases"] = [
            {"id": r["id"], "stage": r["stage"], "status": "unattempted"} for r in frozen["cases"]
        ]
        write_json(output / "manifest.json", frozen)
        write_json(output / "preflight.json", checked)
        for name in SOURCE_FILES:
            target = output / "probe-source" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(Path(__file__).with_name(name).read_bytes())
        report["sources"] = pin_sources(output)
        torch = importlib.import_module("torch")
        report["runtime"] = runtime(torch, output)
        deadline_check(deadline, "runtime preflight")
        worker = importlib.import_module("sglang.srt.speculative.dflash_worker_v2")
        dspark = importlib.import_module("sglang.kernels.ops.speculative.dspark.dspark_accept")
        chain = importlib.import_module("sglang.kernels.ops.speculative.reject_sampling")
        utils = importlib.import_module("sglang.srt.speculative.dflash_utils")
        functions = {
            "worker": (
                worker.DFlashWorkerV2._selector_sampling_accept,
                "sglang/srt/speculative/dflash_worker_v2.py",
            ),
            "freeaccept": (
                worker.accept_sampling,
                "sglang/kernels/ops/speculative/dspark/dspark_accept.py",
            ),
            "chain": (
                chain.chain_speculative_sampling_triton,
                "sglang/kernels/ops/speculative/reject_sampling.py",
            ),
            "kernel": (
                chain.speculative_sampling_classic_kernel,
                "sglang/kernels/ops/speculative/reject_sampling.py",
            ),
            "gather": (
                dspark.gather_two_level_bonus_triton,
                "sglang/kernels/ops/speculative/dspark/dspark_accept.py",
            ),
            "cache": (
                utils._get_or_create_chain_verify_buffers,
                "sglang/srt/speculative/dflash_utils.py",
            ),
            "core": (
                dspark._accept_sampling_core,
                "sglang/kernels/ops/speculative/dspark/dspark_accept.py",
            ),
            "softmax": (
                dspark.SoftmaxTemp.execute,
                "sglang/kernels/ops/speculative/dspark/dspark_accept.py",
            ),
        }
        report["callables"] = {}
        for name, (function, source) in functions.items():
            report["callables"][name] = located(function)
            if (
                Path(report["callables"][name]["path"]).resolve()
                != Path(report["sources"][source]["path"]).resolve()
            ):
                raise ValueError("actual callable outside pinned source: " + name)
        if (
            worker.accept_sampling is not dspark.accept_sampling
            or dspark.chain_speculative_sampling_triton
            is not chain.chain_speculative_sampling_triton
            or dspark._get_or_create_chain_verify_buffers
            is not utils._get_or_create_chain_verify_buffers
        ):
            raise ValueError("original freeaccept/chain bindings differ")
        report["resolved_backend"] = {
            "DSpark_is_npu": bool(dspark._is_npu),
            "flashinfer_softmax_available": dspark._flashinfer_softmax is not None,
        }
        if dspark._is_npu:
            raise ValueError("unsupported original NPU branch")
        sampling = importlib.import_module("flashinfer.sampling")
        if dspark._flashinfer_softmax is not None:
            report["resolved_backend"]["softmax_callable"] = located(dspark._flashinfer_softmax)
            write_json(output / "resolved-backend.json", report["resolved_backend"])
            if dspark._flashinfer_softmax is not sampling.softmax:
                raise ValueError(
                    "DSpark FlashInfer softmax binding differs from installed original"
                )
            flashutils = importlib.import_module("flashinfer.utils")
            report["resolved_backend"]["resolved_default_pdl"] = bool(
                flashutils.device_support_pdl(torch.device("cuda:0"))
            )
            report["resolved_backend"]["actual_branch"] = "FlashInfer"
        else:
            report["resolved_backend"]["actual_branch"] = "actual Triton fallback"
        logging = importlib.import_module("flashinfer.api_logging")
        report["resolved_backend"]["FlashInfer_LOGLEVEL"] = logging._API_LOG_LEVEL
        if logging._API_LOG_LEVEL != 0:
            raise ValueError("requires declared FlashInfer logging level0")
        write_json(output / "resolved-backend.json", report["resolved_backend"])
        write_json(output / "summary.json", report)
        execute_panel(torch, worker, dspark, chain, utils, output, report, frozen, deadline)
        if report["completed_case_ids"] != [r["id"] for r in frozen["cases"]]:
            raise ValueError("immutable panel incomplete or out of order")
        report["status"] = "diagnostic_collection_complete"
        return report
    finally:
        if report["status"] != "diagnostic_collection_complete":
            report["status"] = "failed"
            error = sys.exc_info()[1]
            report["error"] = {"type": type(error).__name__, "message": str(error)}
            evidence_action(error, partial(exception_log, output / "error.log", error))
        evidence_action(sys.exc_info()[1], partial(write_json, output / "summary.json", report))


def output_comparison(
    case: dict[str, Any],
    before: Mapping[str, npt.NDArray[Any]],
    after: Mapping[str, npt.NDArray[Any]],
    bonus: npt.NDArray[Any] | None,
    expected: dict[str, Any],
) -> dict[str, Any]:
    """Finite exact expected writes, not a reduction/CDF implementation."""
    accepted = int(after["accept_token_num"][0])
    actual_predicts = after["predicts"]
    writes = expected["expected_predicts_writes"]
    expected_indices = case["retrieve_index"][: expected["accepted_len"] + 1]
    untouched = np.ones(actual_predicts.size, np.bool_)
    for address in writes:
        untouched[int(address)] = False
    matches = all(int(actual_predicts[int(address)]) == token for address, token in writes.items())
    expected_bonus = (
        expected["bonus_token"]
        if expected["mathematical_bonus_defined"]
        else expected["source_degenerate_fallback_token"]
    )
    count_valid = 0 <= accepted <= len(case["uniforms"])
    index_untouched = np.ones(before["accept_index"].shape, np.bool_)
    if count_valid:
        index_untouched[0, : accepted + 1] = False
    return {
        "accepted_len_actual": accepted,
        "accepted_len_expected": expected["accepted_len"],
        "accepted_len_equal": accepted == expected["accepted_len"],
        "written_predicts_equal": matches,
        "unwritten_predicts_unchanged": unchanged(
            before["predicts"][untouched], actual_predicts[untouched]
        ),
        "unwritten_accept_index_unchanged": bool(
            count_valid
            and unchanged(
                before["accept_index"][index_untouched], after["accept_index"][index_untouched]
            )
        ),
        "accepted_indices_equal": np.array_equal(
            after["accept_index"][0, : len(expected_indices)], expected_indices
        ),
        "bonus_gather_supported": bonus is not None,
        "bonus_equal": bool(bonus is not None and int(bonus[0]) == expected_bonus),
        "expected": expected,
        "scope": "finite dyadic source/interval control; no native CDF proof",
    }


def gather_safe(after: Mapping[str, npt.NDArray[Any]], gamma: int, predicts_size: int) -> bool:
    count = after["accept_token_num"]
    if count.dtype != np.int32 or count.shape != (1,):
        raise ValueError("actual accepted-length schema differs")
    n = int(count[0])
    if not 0 <= n <= gamma:
        return False
    indices = after["accept_index"][0, : n + 1]
    return bool(
        np.array_equal(indices, after["retrieve_index"][0, : n + 1])
        and np.all(indices >= 0)
        and np.all(indices < predicts_size)
    )


def check_inputs(
    torch: Any,
    before: Mapping[str, npt.NDArray[Any]],
    after: Mapping[str, npt.NDArray[Any]],
    tensors: Mapping[str, Any],
    device: Any,
) -> None:
    for name in before:
        if not unchanged(before[name], after[name]):
            raise ValueError("actual original mutated input bytes: " + name)
        if not tensors[name].is_cuda or tensors[name].device != device:
            raise ValueError("actual original returned/moved unexpected device: " + name)


def invoke_gather(
    torch: Any, dspark: Any, tensors: Mapping[str, Any], directory: Path
) -> npt.NDArray[Any]:
    names = ("accept_index", "predicts", "accept_token_num")
    inputs = {key: tensors[key] for key in names}
    before = snapshot(inputs)
    save_arrays(directory / "gather-before.npz", before)
    result = dspark.gather_two_level_bonus_triton(
        accept_index=inputs["accept_index"],
        predicts=inputs["predicts"],
        correct_len=inputs["accept_token_num"],
    )
    arrays = snapshot({"bonus": result})
    save_arrays(directory / "gather-raw.npz", arrays)
    after = snapshot(inputs)
    save_arrays(directory / "gather-after.npz", after)
    write_json(directory / "gather-contract.json", tensor_contract({"bonus": result}))
    if (
        arrays["bonus"].dtype != np.int64
        or arrays["bonus"].shape != (inputs["accept_token_num"].shape[0],)
        or not result.is_cuda
        or result.device != inputs["predicts"].device
    ):
        raise ValueError("actual gather output schema/device differs")
    check_inputs(torch, before, after, inputs, inputs["predicts"].device)
    return arrays["bonus"]


def retain_failure_arrays(
    directory: Path, tensors: Mapping[str, Any], phase: str, native_error: BaseException
) -> None:
    """An evidence-only attempt never replaces or suppresses the native error."""
    evidence_action(
        native_error,
        partial(
            write_json,
            directory / (phase + ".json"),
            {"type": type(native_error).__name__, "message": str(native_error)},
        ),
    )
    try:
        save_arrays(directory / (phase + ".npz"), snapshot(tensors))
    except Exception as snapshot_error:
        evidence_action(
            native_error,
            partial(
                write_json,
                directory / (phase + "-snapshot-error.json"),
                {"type": type(snapshot_error).__name__, "message": str(snapshot_error)},
            ),
        )


def c1_call(
    torch: Any,
    dspark: Any,
    chain: Any,
    case: dict[str, Any],
    expected: dict[str, Any],
    directory: Path,
    deadline: float,
) -> dict[str, Any]:
    deadline_check(deadline, "direct original chain")
    arrays = {k: v.copy() for k, v in case.items() if isinstance(v, np.ndarray)}
    save_arrays(directory / "frozen-input.npz", arrays)
    gamma, block = len(case["uniforms"]), len(case["candidates"])
    tensors = {key: torch.tensor(value, device="cuda") for key, value in arrays.items()}
    tensors["target_probs"] = tensors["target_probs"].unsqueeze(0)
    tensors["draft_probs"] = tensors["draft_probs"].unsqueeze(0)
    for name in ("candidates", "uniforms", "retrieve_index"):
        tensors[name] = tensors[name].unsqueeze(0)
    tensors["final_uniform"] = tensors["final_uniform"].reshape(1)
    tensors["retrieve_next_token"] = torch.full((1, block), -17, device="cuda", dtype=torch.int64)
    tensors["retrieve_next_sibling"] = torch.full((1, block), -19, device="cuda", dtype=torch.int64)
    # Owned disposable storage only. Never initialize/reset the native C2 cache.
    storage = {
        "predicts": torch.full((block + 2,), -701, device="cuda", dtype=torch.int32),
        "accept_index": torch.full((block + 2,), -703, device="cuda", dtype=torch.int32),
        "accept_token_num": torch.full((3,), -709, device="cuda", dtype=torch.int32),
    }
    tensors.update(
        predicts=storage["predicts"][1:-1],
        accept_index=storage["accept_index"][1:-1].reshape(1, block),
        accept_token_num=storage["accept_token_num"][1:2],
    )
    before = snapshot(tensors)
    guards_before = snapshot(storage)
    save_arrays(directory / "before.npz", before)
    save_arrays(directory / "storage-before.npz", guards_before)
    rng_before = torch.cuda.get_rng_state().clone()
    save_arrays(directory / "rng-before.npz", {"state": rng_before.cpu().numpy()})
    kwargs = {
        "predicts": tensors["predicts"],
        "accept_index": tensors["accept_index"],
        "accept_token_num": tensors["accept_token_num"],
        "candidates": tensors["candidates"],
        "retrive_index": tensors["retrieve_index"],
        "retrive_next_token": tensors["retrieve_next_token"],
        "retrive_next_sibling": tensors["retrieve_next_sibling"],
        "uniform_samples": tensors["uniforms"],
        "uniform_samples_for_final_sampling": tensors["final_uniform"],
        "target_probs": tensors["target_probs"],
        "draft_probs": tensors["draft_probs"],
        "threshold_single": 1.0,
        "threshold_acc": 1.0,
        "deterministic": True,
    }
    with (
        (directory / "call.log").open("a") as log,
        contextlib.redirect_stdout(log),
        contextlib.redirect_stderr(log),
    ):
        try:
            returned = chain.chain_speculative_sampling_triton(**kwargs)
        except BaseException as native_error:
            retain_failure_arrays(directory, tensors, "chain-failure", native_error)
            raise
    after, guards_after = snapshot(tensors), snapshot(storage)
    save_arrays(directory / "raw-after.npz", after)
    save_arrays(directory / "storage-after.npz", guards_after)
    write_json(
        directory / "contract.json",
        {"tensors": tensor_contract(tensors), "return_type": type(returned).__name__},
    )
    rng_after = torch.cuda.get_rng_state().clone()
    save_arrays(directory / "rng-after.npz", {"state": rng_after.cpu().numpy()})
    if returned is not None:
        raise ValueError("original in-place chain wrapper unexpectedly returned a value")
    outputs = {"predicts", "accept_index", "accept_token_num"}
    check_inputs(
        torch,
        {k: v for k, v in before.items() if k not in outputs},
        after,
        tensors,
        tensors["target_probs"].device,
    )
    if not torch.equal(rng_before, rng_after):
        raise ValueError("explicit-coin chain unexpectedly changed default RNG")
    for key in outputs:
        if after[key].dtype != np.int32 or after[key].shape != before[key].shape:
            raise ValueError("actual chain output schema differs: " + key)
        if not unchanged(guards_before[key][[0, -1]], guards_after[key][[0, -1]]):
            raise ValueError("actual chain mutated a storage guard: " + key)
    read_arrays = {**after, "retrive_index": after["retrieve_index"]}
    supported = (
        gather_safe(after, gamma, block)
        and read_contract(read_arrays, gamma, case["target_probs"].shape[-1])["supported"]
    )
    bonus = invoke_gather(torch, dspark, tensors, directory) if supported else None
    rng_final = torch.cuda.get_rng_state().clone()
    save_arrays(directory / "rng-after-gather.npz", {"state": rng_final.cpu().numpy()})
    if not torch.equal(rng_before, rng_final):
        raise ValueError("actual gather unexpectedly changed default RNG")
    finding = output_comparison(case, before, after, bonus, expected)
    finding["robustness_only"] = case["robustness_only"]
    finding["unsupported_reason"] = (
        None if supported else "invalid native count/address; actual gather not called"
    )
    finding["all_finite_controls_equal"] = all(
        bool(finding[k])
        for k in (
            "accepted_len_equal",
            "written_predicts_equal",
            "unwritten_predicts_unchanged",
            "unwritten_accept_index_unchanged",
            "accepted_indices_equal",
            "bonus_equal",
        )
    )
    return finding


def execute_panel(
    torch: Any,
    worker: Any,
    dspark: Any,
    chain: Any,
    utils: Any,
    output: Path,
    report: dict[str, Any],
    frozen: dict[str, Any],
    deadline: float,
) -> None:
    builder = sibling("original_acceptance_cases")
    cases = {"C1-" + c["id"]: c for c in builder.cases()}
    state = SimpleNamespace(_draft_probs_buf=None)
    state.accept = MethodType(worker.DFlashWorkerV2._selector_sampling_accept, state)
    alias = torch.empty((3, 2, 2), device="cuda", dtype=torch.int64)
    for record, descriptor in zip(report["cases"], frozen["cases"], strict=True):
        directory = output / "cases" / descriptor["id"]
        directory.mkdir(parents=True, exist_ok=False)
        record["status"] = "collecting"
        write_json(directory / "case.json", descriptor)
        write_json(output / "summary.json", report)
        try:
            deadline_check(deadline, descriptor["id"])
            if descriptor["stage"] == "C1":
                case = cases[descriptor["id"]]
                expected = builder.expectation(case)
                finding = c1_call(torch, dspark, chain, case, expected, directory, deadline)
                record["findings"] = finding
                report["C1"]["findings"].append({"id": record["id"], **finding})
            elif descriptor["stage"] in ("B/C2", "C2-calibration"):
                finding = lifecycle_call(
                    torch, worker, dspark, utils, state, alias, descriptor, directory, deadline
                )
                record["findings"] = finding
                report["B"]["findings"].append({"id": record["id"], **finding["B"]})
                report["C2"]["findings"].append({"id": record["id"], **finding["C2"]})
            else:
                record["findings"] = sibling("cuda_uniform_probe").run(directory / "evidence")
                report["RNG"] = record["findings"]
            deadline_check(deadline, "after " + descriptor["id"])
            record["status"] = "complete"
            report["completed_case_ids"].append(descriptor["id"])
        finally:
            if record["status"] != "complete":
                record["status"] = "failed"
                error = sys.exc_info()[1]
                record["error"] = {"type": type(error).__name__, "message": str(error)}
                evidence_action(error, partial(exception_log, directory / "call.log", error))
            evidence_action(
                sys.exc_info()[1], partial(write_json, directory / "result.json", record)
            )
            evidence_action(sys.exc_info()[1], partial(write_json, output / "summary.json", report))
    report["B"]["passed"] = all(r["lifecycle_controls_equal"] for r in report["B"]["findings"])
    report["C1"]["passed"] = all(r["all_finite_controls_equal"] for r in report["C1"]["findings"])
    report["C2"]["passed"] = all(
        r["all_finite_controls_equal"] for r in report["C2"]["findings"] if r["chain_called"]
    )


def lifecycle_call(
    torch: Any,
    worker: Any,
    dspark: Any,
    utils: Any,
    state: Any,
    alias: Any,
    descriptor: dict[str, Any],
    directory: Path,
    deadline: float,
) -> dict[str, Any]:
    """Actual bound worker/freeaccept/core/chain; scopes only two passive hooks + rand."""
    calibration = descriptor["stage"] == "C2-calibration"
    case = descriptor if calibration else descriptor["case"]
    bs, gamma, vocab = case["batch_size"], case["gamma"], case["vocab_size"]
    block = gamma + 1
    if calibration:
        state = SimpleNamespace(_draft_probs_buf=None)
        state.accept = MethodType(worker.DFlashWorkerV2._selector_sampling_accept, state)
    supports = np.asarray(case["support_ids"], np.int64)
    q = np.asarray(case["q_bits"], np.uint32).view(np.float32).copy()
    if supports.shape != (gamma, 2) or np.any(supports < 0) or np.any(supports >= vocab):
        raise ValueError("unsupported sparse candidate shape/range")
    if any(len(set(row.tolist())) != 2 for row in supports):
        raise ValueError("duplicate sparse candidate IDs are unsupported")
    alias.copy_(torch.tensor(np.tile(supports, (3, 1, 1)), device="cuda"))
    candidate_ids = alias[:bs]
    q_rows = torch.tensor(np.tile(q, (bs, 1, 1)), device="cuda")
    candidates = torch.tensor(
        np.concatenate((np.zeros((bs, 1), np.int64), np.tile(supports[:, 0], (bs, 1))), axis=1),
        device="cuda",
    )
    logits = torch.zeros((bs * block, vocab), device="cuda", dtype=torch.float32)
    temps = torch.ones((bs, 1), device="cuda", dtype=torch.float32)
    info = SimpleNamespace(
        need_top_k_sampling=False,
        need_top_p_sampling=False,
        need_min_p_sampling=False,
        temperatures=temps,
    )
    inputs = {
        "candidates": candidates,
        "next_token_logits": logits,
        "candidate_ids": candidate_ids,
        "q_rows": q_rows,
        "temperatures": temps,
    }
    before = snapshot(inputs)
    save_arrays(directory / "input-before.npz", before)
    write_json(directory / "input-contract.json", tensor_contract(inputs))
    prior = state._draft_probs_buf
    previous = None if prior is None else snapshot({"buffer": prior})["buffer"]
    if previous is not None:
        save_arrays(directory / "dense-before.npz", {"buffer": previous})
    incoming_rng = torch.cuda.get_rng_state().clone()
    save_arrays(directory / "incoming-rng.npz", {"state": incoming_rng.cpu().numpy()})
    rng_before = torch.cuda.get_rng_state().clone()
    save_arrays(directory / "call-rng-before.npz", {"state": rng_before.cpu().numpy()})
    acceptance, final = lifecycle_uniforms(bs, gamma)
    coin_tensors = (torch.tensor(acceptance, device="cuda"), torch.tensor(final, device="cuda"))
    coin_before = snapshot({"acceptance": coin_tensors[0], "final": coin_tensors[1]})
    if not calibration:
        save_arrays(directory / "injected-coins-before.npz", coin_before)
    real_torch, real_accept, real_chain = (
        dspark.torch,
        worker.accept_sampling,
        dspark.chain_speculative_sampling_triton,
    )
    proxy = TwoCoins(real_torch, *coin_tensors)
    expected_exception = InjectedPostScatter("declared post-scatter failure: " + descriptor["id"])
    intentional_failure = bool(case.get("inject_exception", False))
    capture_records: list[dict[str, Any]] = []
    dense_controls: list[bool] = []
    hook_metadata: dict[str, Any] = {
        "worker_freeaccept_calls": 0,
        "chain_calls": 0,
        "mode": "ordinary original rand" if calibration else "module-local injected coins",
        "global_torch_rand_patched": False,
        "restored": False,
    }

    def captured_chain(*args: Any, **kwargs: Any) -> Any:
        index = len(capture_records)
        subdir = directory / f"chain-{index:03d}"
        subdir.mkdir()
        tensors = {key: value for key, value in kwargs.items() if torch.is_tensor(value)}
        raw_before = snapshot(tensors)
        save_arrays(subdir / "before.npz", raw_before)
        write_json(
            subdir / "signature.json",
            {
                "positional_count": len(args),
                "keyword_names": list(kwargs),
                "scalars": {k: str(v) for k, v in kwargs.items() if k not in tensors},
            },
        )
        captured: dict[str, Any] = {"before": raw_before, "tensors": tensors, "directory": subdir}
        capture_records.append(captured)
        hook_metadata["chain_calls"] += 1
        if args or index != 0:
            raise ValueError("unexpected original chain call boundary")
        required = {
            "predicts",
            "accept_index",
            "accept_token_num",
            "candidates",
            "retrive_index",
            "retrive_next_token",
            "retrive_next_sibling",
            "uniform_samples",
            "uniform_samples_for_final_sampling",
            "target_probs",
            "draft_probs",
        }
        if (
            set(tensors) != required
            or kwargs.get("threshold_single") != 1.0
            or kwargs.get("threshold_acc") != 1.0
            or kwargs.get("deterministic") is not True
        ):
            raise ValueError("original chain signature/flags differ")
        captured["active_cache_key"] = repr((candidates.device.index, block))
        captured["cache_before"] = snapshot_cache(torch, utils, subdir, "before")
        try:
            result = real_chain(*args, **kwargs)
        except BaseException as native_error:
            retain_failure_arrays(subdir, tensors, "chain-failure", native_error)
            try:
                snapshot_cache(torch, utils, subdir, "failure")
            except Exception as snapshot_error:
                evidence_action(
                    native_error,
                    partial(
                        write_json,
                        subdir / "cache-failure-snapshot-error.json",
                        {"type": type(snapshot_error).__name__, "message": str(snapshot_error)},
                    ),
                )
            raise
        raw_after = snapshot(tensors)
        save_arrays(subdir / "raw-after.npz", raw_after)
        write_json(
            subdir / "contract.json",
            {"tensors": tensor_contract(tensors), "return_type": type(result).__name__},
        )
        captured["after"] = raw_after
        captured["cache_after"] = snapshot_cache(torch, utils, subdir, "after")
        if result is not None:
            raise ValueError("original chain no longer returns None")
        input_names = required - {"predicts", "accept_index", "accept_token_num"}
        check_inputs(
            torch, {k: raw_before[k] for k in input_names}, raw_after, tensors, candidates.device
        )
        validate_c2_schema(raw_after, bs, gamma, block, vocab)
        if not read_contract(raw_after, gamma, vocab)["supported"]:
            raise UnsafeNativeGather("captured native output has undefined/inconsistent bonus read")
        return result

    def captured_accept(*args: Any, **kwargs: Any) -> Any:
        index = hook_metadata["worker_freeaccept_calls"]
        hook_metadata["worker_freeaccept_calls"] += 1
        subdir = directory / f"freeaccept-{index:03d}"
        subdir.mkdir()
        tensors = {key: value for key, value in kwargs.items() if torch.is_tensor(value)}
        observed = snapshot(tensors)
        save_arrays(subdir / "before.npz", observed)
        save_arrays(subdir / "capacity-before.npz", snapshot({"buffer": state._draft_probs_buf}))
        write_json(
            subdir / "signature.json",
            {
                "positional_count": len(args),
                "keyword_names": list(kwargs),
                "gamma": kwargs.get("gamma"),
                "verify_num_draft_tokens": kwargs.get("verify_num_draft_tokens"),
                "cutoff_verify_lens": kwargs.get("cutoff_verify_lens"),
            },
        )
        if (
            args
            or index != 0
            or kwargs.get("gamma") != gamma
            or kwargs.get("verify_num_draft_tokens") != block
            or kwargs.get("cutoff_verify_lens") is not None
        ):
            raise ValueError("unexpected original freeaccept boundary")
        expected_dense = np.zeros((bs, gamma, vocab), np.float32)
        for row in range(bs):
            for slot in range(gamma):
                expected_dense[row, slot, supports[slot]] = q[slot]
        save_arrays(subdir / "expected-dense-mapping.npz", {"buffer": expected_dense})
        dense_controls.append(unchanged(expected_dense, observed["draft_probs"]))
        if intentional_failure:
            raise expected_exception
        returned = real_accept(*args, **kwargs)
        raw = {"accept_len": returned[0], "bonus": returned[1], "cap_trim_lens": returned[2]}
        save_arrays(subdir / "raw-return.npz", snapshot(raw))
        write_json(subdir / "return-contract.json", tensor_contract(raw))
        return returned

    propagated = False
    unsafe_numeric = False
    returned = None
    try:
        worker.accept_sampling, dspark.chain_speculative_sampling_triton = (
            captured_accept,
            captured_chain,
        )
        if not calibration:
            dspark.torch = proxy
        else:
            torch.cuda.manual_seed(case["seed"])
            rng_before = torch.cuda.get_rng_state().clone()
            save_arrays(directory / "call-rng-before.npz", {"state": rng_before.cpu().numpy()})
        deadline_check(deadline, "bound worker original freeaccept")
        with (
            (directory / "call.log").open("a") as log,
            contextlib.redirect_stdout(log),
            contextlib.redirect_stderr(log),
        ):
            try:
                returned = state.accept(
                    candidates=candidates,
                    next_token_logits=logits,
                    candidate_ids=candidate_ids,
                    q_rows=q_rows,
                    sampling_info=info,
                    draft_input=SimpleNamespace(),
                )
            except InjectedPostScatter as error:
                if not intentional_failure or error is not expected_exception:
                    raise
                propagated = True
                write_json(
                    directory / "declared-exception.json",
                    {
                        "type": type(error).__name__,
                        "message": str(error),
                        "same_object_propagated": True,
                    },
                )
            except UnsafeNativeGather as error:
                if intentional_failure or not capture_records or "after" not in capture_records[0]:
                    raise
                unsafe_numeric = True
                write_json(
                    directory / "unsafe-native-gather.json",
                    {
                        "type": type(error).__name__,
                        "message": str(error),
                        "numeric_failure": True,
                        "substitute_return_created": False,
                    },
                )
        after = snapshot(inputs)
        buffer_after = snapshot({"buffer": state._draft_probs_buf})["buffer"]
        save_arrays(directory / "input-after.npz", after)
        save_arrays(directory / "dense-after.npz", {"buffer": buffer_after})
        if returned is not None:
            save_arrays(
                directory / "raw-worker-return.npz",
                snapshot({"accept_len": returned[0], "bonus": returned[1]}),
            )
        rng_after = torch.cuda.get_rng_state().clone()
        save_arrays(directory / "call-rng-after.npz", {"state": rng_after.cpu().numpy()})
        check_inputs(torch, before, after, inputs, candidates.device)
        if not calibration:
            save_arrays(
                directory / "injected-coins-after.npz",
                snapshot({"acceptance": coin_tensors[0], "final": coin_tensors[1]}),
            )
            if not torch.equal(rng_before, rng_after):
                raise ValueError("injected original component consumed default CUDA RNG")
            if not all(
                unchanged(coin_before[k], v)
                for k, v in snapshot(
                    {"acceptance": coin_tensors[0], "final": coin_tensors[1]}
                ).items()
            ):
                raise ValueError("actual component mutated injected coin bytes")
        if intentional_failure != propagated or hook_metadata["worker_freeaccept_calls"] != 1:
            raise ValueError("declared exception/freeaccept boundary contract not reached")
        expected_calls = 0 if intentional_failure else 2
        if not calibration and len(proxy.calls) != expected_calls:
            raise ValueError("actual DSpark did not consume exactly the declared coin requests")
        cap = state._draft_probs_buf.shape[0]
        expected_cap = 1 if calibration else case["expected_capacity"]
        zero_after = bool(np.count_nonzero(buffer_after) == 0)
        zero_before = previous is None or np.count_nonzero(previous) == 0
        expected_reallocation = (
            prior is None or prior.shape[0] < bs or tuple(prior.shape[1:]) != (gamma, vocab)
        )
        allocation = {
            "before": None if prior is None else tensor_contract({"buffer": prior})["buffer"],
            "after": tensor_contract({"buffer": state._draft_probs_buf})["buffer"],
            "reallocated": prior is not state._draft_probs_buf,
            "capacity_expected": expected_cap,
            "reallocation_expected": expected_reallocation,
        }
        write_json(directory / "allocation.json", allocation)
        alias_unchanged_dense = True
        if not calibration:
            save_arrays(directory / "alias-before-mutation.npz", snapshot({"alias": alias}))
            alias.copy_(
                torch.tensor(
                    np.tile(np.asarray(case["next_alias_support_ids"], np.int64), (3, 1, 1)),
                    device="cuda",
                )
            )
            save_arrays(directory / "alias-after-mutation.npz", snapshot({"alias": alias}))
            alias_dense = snapshot({"buffer": state._draft_probs_buf})["buffer"]
            save_arrays(directory / "dense-after-alias-mutation.npz", {"buffer": alias_dense})
            alias_unchanged_dense = unchanged(buffer_after, alias_dense)
        b = {
            "alias_after_cleanup_dense_unchanged": alias_unchanged_dense,
            "allocation_identity_equal": allocation["reallocated"] == expected_reallocation,
            "dense_mapping_equal": bool(dense_controls and all(dense_controls)),
            "entire_capacity_zero_before": bool(zero_before),
            "entire_capacity_zero_after": zero_after,
            "capacity_actual": cap,
            "capacity_expected": expected_cap,
            "capacity_equal": cap == expected_cap,
            "declared_exception_propagated": propagated,
            "exception_expectation_equal": propagated == intentional_failure,
            "scope": "injected sparse dyadic q; no operational selector law",
        }
        b["lifecycle_controls_equal"] = all(
            b[k]
            for k in (
                "dense_mapping_equal",
                "entire_capacity_zero_before",
                "entire_capacity_zero_after",
                "capacity_equal",
                "exception_expectation_equal",
                "alias_after_cleanup_dense_unchanged",
                "allocation_identity_equal",
            )
        )
        c2 = {
            "chain_called": bool(capture_records),
            "captured_gather_equal": False,
            "rand_mode": hook_metadata["mode"],
            "finite_residual_math_is_native_law": False,
            "unsafe_native_bonus_read_aborted": unsafe_numeric,
        }
        if capture_records:
            if len(capture_records) != 1 or (returned is None and not unsafe_numeric):
                raise ValueError("actual core/kernel boundary count differs")
            captured = capture_records[0]
            c2.update(compare_c2(torch, dspark, captured, returned, gamma, block, vocab, directory))
        return {
            "B": b,
            "C2": c2,
            "allocation": allocation,
            "compiled_uniform_law": "unverified",
            "full_model_law": "unverified",
        }
    finally:
        active_error = sys.exc_info()[1]
        # Restore bindings before any fallible evidence I/O, even on a disk error.
        worker.accept_sampling, dspark.chain_speculative_sampling_triton, dspark.torch = (
            real_accept,
            real_chain,
            real_torch,
        )
        cleanup_error: BaseException | None = None
        restored_rng = None
        hook_metadata.update(
            restored=(
                worker.accept_sampling is real_accept
                and dspark.chain_speculative_sampling_triton is real_chain
                and dspark.torch is real_torch
            ),
            proxy_rand_calls=proxy.calls,
            incoming_rng_restored=None,
        )
        try:
            if calibration:
                torch.cuda.set_rng_state(incoming_rng)
            restored_rng = torch.cuda.get_rng_state().clone()
            hook_metadata["incoming_rng_restored"] = bool(torch.equal(incoming_rng, restored_rng))
            if not hook_metadata["restored"] or not hook_metadata["incoming_rng_restored"]:
                raise ValueError("component bindings/default RNG were not restored")
        except BaseException as error:
            cleanup_error = error
            hook_metadata["cleanup_error"] = {"type": type(error).__name__, "message": str(error)}
        evidence_error: BaseException | None = None
        try:
            if active_error is not None:
                write_json(
                    directory / "unexpected-exception.json",
                    {
                        "type": type(active_error).__name__,
                        "message": str(active_error),
                        "declared_post_scatter_exception": active_error is expected_exception,
                    },
                )
                retain_failure_arrays(directory, inputs, "input-on-failure", active_error)
                if state._draft_probs_buf is not None:
                    retain_failure_arrays(
                        directory,
                        {"buffer": state._draft_probs_buf},
                        "dense-on-failure",
                        active_error,
                    )
            if restored_rng is not None:
                save_arrays(directory / "final-rng.npz", {"state": restored_rng.cpu().numpy()})
            write_json(directory / "hook-scope.json", hook_metadata)
        except BaseException as error:
            evidence_error = error
        # Never replace a primary native/I/O error with an observation or cleanup failure.
        if active_error is not None:
            for secondary in (cleanup_error, evidence_error):
                if secondary is not None:
                    evidence_action(
                        active_error, partial(traceback.print_exception, secondary, file=sys.stderr)
                    )
        elif cleanup_error is not None:
            raise cleanup_error
        elif evidence_error is not None:
            raise evidence_error


def snapshot_cache(
    torch: Any, utils: Any, directory: Path, phase: str
) -> dict[str, dict[str, npt.NDArray[Any]]]:
    saved = {}
    for index, (key, cache) in enumerate(
        sorted(utils._DFLASH_CHAIN_VERIFY_BUFFERS.items(), key=lambda item: repr(item[0]))
    ):
        tensors = {name: value for name, value in cache.items() if torch.is_tensor(value)}
        saved[repr(key)] = snapshot(tensors)
        save_arrays(directory / f"cache-{index:02d}-{phase}.npz", saved[repr(key)])
        write_json(
            directory / f"cache-{index:02d}-{phase}.json",
            {"key": repr(key), "capacity": cache["cap_bs"]},
        )
    return saved


def read_contract(after: Mapping[str, npt.NDArray[Any]], gamma: int, vocab: int) -> dict[str, Any]:
    """Validate only cells the native bonus/prefix boundary reads, without filling cache."""
    bs, block = after["candidates"].shape
    supported = True
    prefix_equal = True
    predicts_written = np.zeros(after["predicts"].shape, np.bool_)
    index_written = np.zeros(after["accept_index"].shape, np.bool_)
    for row in range(bs):
        count = int(after["accept_token_num"][row])
        if not 0 <= count <= gamma:
            supported = False
            prefix_equal = False
            continue
        indices = after["accept_index"][row, : count + 1]
        retrieve = after["retrive_index"][row, : count + 1]
        row_supported = bool(
            np.array_equal(indices, retrieve)
            and np.all(indices >= 0)
            and np.all(indices < after["predicts"].size)
        )
        supported &= row_supported
        if not row_supported:
            prefix_equal = False
            continue
        index_written[row, : count + 1] = True
        predicts_written[retrieve] = True
        for slot in range(count):
            prefix_equal &= int(after["predicts"][int(retrieve[slot])]) == int(
                after["candidates"][row, slot + 1]
            )
        supported &= bool(0 <= int(after["predicts"][int(retrieve[-1])]) < vocab)
    return {
        "supported": bool(supported and prefix_equal),
        "prefix_equal": bool(prefix_equal),
        "predicts_written": predicts_written,
        "accept_index_written": index_written,
    }


def cache_comparison(captured: dict[str, Any], masks: dict[str, Any]) -> dict[str, Any]:
    """Full allocated cache exact-byte invariants; only native active writes are exempt."""
    before, after = captured["cache_before"], captured["cache_after"]
    if set(before) != set(after) or captured["active_cache_key"] not in before:
        raise ValueError("native cache identity changed during chain kernel")
    evidence: dict[str, Any] = {}
    for key in before:
        if set(before[key]) != set(after[key]):
            raise ValueError("native cache tensor schema changed during chain kernel")
        fields: dict[str, bool] = {}
        for name, value in before[key].items():
            changed = after[key][name]
            if value.shape != changed.shape or value.dtype != changed.dtype:
                raise ValueError("native cache allocation schema changed during chain kernel")
            allowed = np.zeros(value.shape, np.bool_)
            if key == captured["active_cache_key"]:
                if name == "predicts":
                    active = masks["predicts_written"]
                    allowed[: active.size] = active
                elif name == "accept_index":
                    active = masks["accept_index_written"]
                    allowed[: active.shape[0], : active.shape[1]] = active
                elif name == "accept_token_num":
                    allowed[: captured["after"]["candidates"].shape[0]] = True
            fields[name] = unchanged(value[~allowed], changed[~allowed])
        evidence[key] = fields
    return {
        "full_cache_unchanged_outside_native_writes": bool(
            masks["supported"] and all(all(fields.values()) for fields in evidence.values())
        ),
        "cache_field_byte_checks": evidence,
    }


def validate_c2_schema(
    after: Mapping[str, npt.NDArray[Any]], bs: int, gamma: int, block: int, vocab: int
) -> None:
    schemas = {
        "accept_token_num": (np.dtype(np.int32), (bs,)),
        "accept_index": (np.dtype(np.int32), (bs, block)),
        "predicts": (np.dtype(np.int32), (bs * block,)),
        "target_probs": (np.dtype(np.float32), (bs, block, vocab)),
        "draft_probs": (np.dtype(np.float32), (bs, gamma, vocab)),
        "uniform_samples": (np.dtype(np.float32), (bs, gamma)),
        "uniform_samples_for_final_sampling": (np.dtype(np.float32), (bs,)),
    }
    for name, (dtype, shape) in schemas.items():
        if after[name].dtype != dtype or after[name].shape != shape:
            raise ValueError("actual C2 unsupported schema: " + name)
    if not np.all(np.isfinite(after["target_probs"])) or np.any(after["target_probs"] < 0):
        raise ValueError("actual SoftmaxTemp returned unsupported target probabilities")


def compare_c2(
    torch: Any,
    dspark: Any,
    captured: dict[str, Any],
    returned: Any,
    gamma: int,
    block: int,
    vocab: int,
    directory: Path,
) -> dict[str, Any]:
    before, after, tensors = captured["before"], captured["after"], captured["tensors"]
    bs = after["candidates"].shape[0]
    validate_c2_schema(after, bs, gamma, block, vocab)
    masks = read_contract(after, gamma, vocab)
    expected_counts = []
    selected_observations = []
    terminal_observations = []
    for row in range(bs):
        expected_count = 0
        selected = []
        for slot in range(gamma):
            token = int(after["candidates"][row, slot + 1])
            q = float(after["draft_probs"][row, slot, token])
            p = float(after["target_probs"][row, slot, token])
            coin = float(after["uniform_samples"][row, slot])
            accepted = bool(0 < q <= 1 and coin * q < p)
            selected.append(
                {
                    "slot": slot,
                    "token": token,
                    "p": p,
                    "q": q,
                    "coin": coin,
                    "strict_selected_accept": accepted,
                }
            )
            if not accepted:
                break
            expected_count += 1
        expected_counts.append(expected_count)
        selected_observations.append(selected)
        count = int(after["accept_token_num"][row])
        if 0 <= count <= gamma:
            p_row = after["target_probs"][row, count]
            # Descriptive positive residual support only. This is not a native CDF oracle.
            weights = (
                p_row
                if count == gamma
                else np.maximum(p_row - after["draft_probs"][row, count], np.float32(0))
            )
            save_arrays(
                directory / f"terminal-row-{row:02d}.npz",
                {"target_p": p_row, "positive_residual_or_bonus_weights": weights},
            )
            terminal_observations.append(
                {
                    "row": row,
                    "target_row": count,
                    "full_accept": count == gamma,
                    "positive_weight_count": int(np.count_nonzero(weights > 0)),
                    "weight_sum_fp64": math.fsum(weights.tolist()),
                    "final_coin": float(after["uniform_samples_for_final_sampling"][row]),
                    "scope": "raw FP32 positive weights; native CDF order not proved",
                }
            )
    cache = cache_comparison(captured, masks)
    # Persist all native returned arrays above; only then decide whether another gather is safe.
    bonus = invoke_gather(torch, dspark, tensors, directory) if masks["supported"] else None
    actual_bonus = None if returned is None else snapshot({"bonus": returned[1]})["bonus"]
    unused_predicts = ~masks["predicts_written"]
    unused_index = ~masks["accept_index_written"]
    findings = {
        "captured_gather_equal": bool(
            bonus is not None and actual_bonus is not None and unchanged(actual_bonus, bonus)
        ),
        "native_gather_supported": masks["supported"],
        "unsupported_reason": None
        if masks["supported"]
        else "native count/address/prefix/terminal inconsistent; no substitute gather",
        "accepted_counts_actual": after["accept_token_num"].tolist(),
        "accepted_counts_from_actual_selected_pq": expected_counts,
        "actual_selected_pq_acceptance_equal": after["accept_token_num"].tolist()
        == expected_counts,
        "selected_pq_coin_observations": selected_observations,
        "terminal_observations": terminal_observations,
        "accepted_prefix_writes_equal": masks["prefix_equal"],
        "unwritten_predicts_bytes_unchanged": unchanged(
            before["predicts"][unused_predicts], after["predicts"][unused_predicts]
        ),
        "unwritten_accept_index_bytes_unchanged": unchanged(
            before["accept_index"][unused_index], after["accept_index"][unused_index]
        ),
        "target_row_masses_fp64": [
            math.fsum(row.tolist()) for row in after["target_probs"].reshape(-1, vocab)
        ],
        "target_p_origin": "actual SoftmaxTemp.execute raw FP32 boundary",
        "residual_cdf_or_probability_law_proven": False,
        **cache,
    }
    findings["all_finite_controls_equal"] = all(
        findings[key]
        for key in (
            "captured_gather_equal",
            "actual_selected_pq_acceptance_equal",
            "accepted_prefix_writes_equal",
            "unwritten_predicts_bytes_unchanged",
            "unwritten_accept_index_bytes_unchanged",
            "full_cache_unchanged_outside_native_writes",
        )
    )
    return findings


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--work-seconds", type=float, default=WORK_SECONDS)
    args = parser.parse_args()
    if args.preflight:
        print(json.dumps(preflight()), flush=True)
    elif args.output is not None:
        print(json.dumps(run(args.output, args.work_seconds)), flush=True)
    else:
        parser.error("use --preflight or --output in the authorized worker")

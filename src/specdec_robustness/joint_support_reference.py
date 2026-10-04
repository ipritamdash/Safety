"""Experimental native joint acceptance-support reference, not an exact token law.

No sampler, RNG, verifier or evaluation is changed. CUDA compilation is lazy.
"""
from __future__ import annotations

import hashlib
import importlib
import importlib.metadata
import math
import os
import re
from functools import cache
from pathlib import Path
from typing import Any

SAMPLING_SHA256 = "8ae12bc1efdacd508040a30b06e19bc1b38ab1adb7214ef1599e0f354149a73b"
VERSION = "0.6.18"
# PyTorch injects conversion-disabling macros before extra flags. FlashInfer
# vec_dtypes parses half/BF16 cast helpers even for our FP32 instantiation.
CUDA_FLAGS = (
    "-O3", "--use_fast_math",
    "-U__CUDA_NO_HALF_CONVERSIONS__", "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
)
CUDA_SOURCE = Path(__file__).parent / "cuda" / "joint_support_reference.cu"


def audit_source(include_root: Path, version: str) -> dict[str, str]:
    """Fail closed on an unpinned runtime or installed sampling header."""
    if version != VERSION:
        raise ValueError(f"requires flashinfer-python {VERSION}, got {version}")
    header = include_root / "flashinfer" / "sampling.cuh"
    digest = hashlib.sha256(header.read_bytes()).hexdigest()
    if digest != SAMPLING_SHA256:
        raise ValueError("installed FlashInfer sampling.cuh identity mismatch")
    return {"version": version, "sampling_sha256": digest, "include_root": str(include_root)}


def _runtime_source() -> tuple[Path, dict[str, Any]]:
    module = importlib.import_module("flashinfer")
    if module.__file__ is None:
        raise ValueError("cannot locate installed FlashInfer package")
    root = Path(module.__file__).resolve().parent / "data" / "include"
    evidence: dict[str, Any] = audit_source(
        root, importlib.metadata.version("flashinfer-python")
    )
    extension = importlib.import_module("torch.utils.cpp_extension")
    sdk_roots = tuple(Path(p) for p in extension.include_paths(device_type="cuda"))
    evidence["include_dependencies_sha256"] = _include_dependencies(root, sdk_roots)
    return root, evidence


def _include_dependencies(
    root: Path, sdk_roots: tuple[Path, ...] = (),
) -> dict[str, str]:
    """Resolve and hash every local quoted include; reject partial header archives."""
    pending = [root / "flashinfer" / "sampling.cuh"]
    hashes: dict[str, str] = {}
    while pending:
        path = pending.pop().resolve()
        name = str(path.relative_to(root.resolve()))
        if name in hashes:
            continue
        data = path.read_bytes()
        hashes[name] = hashlib.sha256(data).hexdigest()
        for include in re.findall(rb'^\s*#include\s+"([^"\n]+)"', data, re.MULTILINE):
            candidate = path.parent / include.decode()
            if not candidate.is_file():
                candidate = root / include.decode()
            if not candidate.is_file():
                sdk_matches = [p / include.decode() for p in sdk_roots
                               if (p / include.decode()).is_file()]
                if not sdk_matches:
                    raise ValueError(
                        f"installed FlashInfer include dependency missing: {include!r}"
                    )
                sdk_header = sdk_matches[0].resolve()
                hashes["sdk:" + str(sdk_header)] = hashlib.sha256(
                    sdk_header.read_bytes()).hexdigest()
                continue
            pending.append(candidate)
    return hashes


def _extension_identity(evidence: dict[str, Any], source: str) -> str:
    import json

    compile_evidence = {k: v for k, v in evidence.items()
                        if k not in {"vec_size", "block_threads"}}
    identity = {"runtime": compile_evidence, "cuda_source_sha256": hashlib.sha256(
        source.encode()).hexdigest(), "extra_cuda_cflags": CUDA_FLAGS}
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


@cache
def _extension(include_root: str, identity: str, source: str) -> Any:
    extension = importlib.import_module("torch.utils.cpp_extension")
    return extension.load_inline(
        name="joint_support_reference_" + identity[:24],
        cpp_sources=("#include <torch/extension.h>\n"
                     "std::vector<torch::Tensor> greater_value_counts_cuda("
                     "torch::Tensor, torch::Tensor);\n"
                     "std::vector<int64_t> joint_support_build_metadata();"),
        cuda_sources=source,
        functions=["greater_value_counts_cuda", "joint_support_build_metadata"],
        extra_include_paths=[include_root],
        extra_cuda_cflags=list(CUDA_FLAGS),
        with_cuda=True,
        verbose=False,
    )


def _runtime_evidence(row: Any, torch: Any) -> tuple[Path, dict[str, Any], str]:
    root, evidence = _runtime_source()
    extension = importlib.import_module("torch.utils.cpp_extension")
    capability = torch.cuda.get_device_capability(row.device)
    source = CUDA_SOURCE.read_text()
    evidence.update({
        "torch_version": str(torch.__version__), "torch_cuda_version": torch.version.cuda,
        "cuda_home": str(extension.CUDA_HOME),
        "device_name": torch.cuda.get_device_name(row.device),
        "compute_capability": list(capability),
        "block_threads": 1024 if capability[0] >= 8 else 512,
        "vec_size": math.gcd(4, row.numel()), "cuda_source_sha256": hashlib.sha256(
            source.encode()).hexdigest(), "extra_cuda_cflags": list(CUDA_FLAGS),
        "torch_cuda_arch_list": os.environ.get("TORCH_CUDA_ARCH_LIST"),
        "cxx": os.environ.get("CXX"), "exact_token_law": "not established",
        "scope": "acceptance support",
    })
    return root, evidence, source


def _row_check(row: Any, torch: Any) -> None:
    if not row.is_cuda or row.dtype != torch.float32 or row.ndim != 1:
        raise ValueError("requires one FP32 CUDA row")
    if not row.is_contiguous() or not 0 < row.numel() <= 2**31 - 1:
        raise ValueError("requires nonempty contiguous row within int32 size")
    if not bool(torch.isfinite(row).all()) or bool((row < 0).any()):
        raise ValueError("requires finite nonnegative probabilities")


def greater_value_counts(probs: Any, pivots: Any) -> tuple[Any, Any]:
    """Return source-matched FP32 strict-greater masses and int32 counts."""
    torch = importlib.import_module("torch")
    _row_check(probs, torch)
    if (not pivots.is_cuda or pivots.device != probs.device or pivots.dtype != torch.float32
            or pivots.ndim != 1 or not pivots.is_contiguous() or pivots.numel() > 64):
        raise ValueError("requires at most 64 contiguous FP32 pivots on the row device")
    if not bool(torch.isfinite(pivots).all()) or bool((pivots <= 0).any()):
        raise ValueError("pivots must be finite and positive")
    root, evidence, source = _runtime_evidence(probs, torch)
    with torch.cuda.device(probs.device):
        compiled = _extension(str(root), _extension_identity(evidence, source), source)
        result = compiled.greater_value_counts_cuda(probs, pivots)
    return result[0], result[1]


def construct_support_reference(row: Any, top_k: int, top_p: float) -> dict[str, Any]:
    """Build diagnostic acceptance support; normalized weights are a candidate only."""
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise ValueError("top_k must be a positive integer")
    if not math.isfinite(top_p) or not 0 < top_p <= 1:
        raise ValueError("top_p must be finite in (0, 1]")
    torch = importlib.import_module("torch")
    _row_check(row, torch)
    if top_k < row.numel():
        if top_k > 64:
            raise ValueError("diagnostic requires active top_k <= 64")
        threshold = torch.topk(row, top_k).values[-1]
        eligible = row[(row >= threshold) & (row > 0)]
    else:
        eligible = row[row > 0]
    pivots = torch.unique(eligible).contiguous()
    if not 0 < pivots.numel() <= 64:
        raise ValueError("diagnostic requires 1 to 64 unique positive eligible values")
    masses, counts = greater_value_counts(row, pivots)
    p32 = torch.tensor(top_p, dtype=torch.float32, device=row.device)
    if not bool(p32 > 0):
        raise ValueError("top_p rounds to zero in FP32")
    accepted = (masses < p32) & (counts < min(top_k, row.numel()))
    support = torch.zeros_like(row, dtype=torch.bool)
    for pivot in pivots[accepted]:
        support |= row == pivot
    weights = torch.where(support, row, 0)
    total = weights.sum()
    if not bool(total > 0):
        raise ValueError("diagnostic predicate produced empty support")
    root, evidence, source = _runtime_evidence(row, torch)
    with torch.cuda.device(row.device):
        compiled = _extension(str(root), _extension_identity(evidence, source), source)
        metadata = compiled.joint_support_build_metadata()
    evidence["compiled_versions"] = dict(zip(
        ("cub_version", "cudart_compiled", "nvcc_major", "nvcc_minor", "nvcc_build",
         "cuda_runtime", "cuda_driver"), metadata, strict=True))
    return {"support": support, "probabilities": weights / total, "pivots": pivots,
            "greater_masses": masses, "greater_counts": counts, "accepted_pivots": accepted,
            "top_p_fp32": p32, "evidence": evidence}

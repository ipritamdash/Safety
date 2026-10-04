"""Isolated three-way native/copy/trace diagnostic; no exact probability-law claim.

Scope: deterministic=True, contiguous FP32 (batch,vocab), scalar k/p and explicit
scalar seed/offset. Indexed rows and tensor RNG parameters are not implemented.
"""
from __future__ import annotations

import hashlib
import importlib
import re
from functools import cache
from pathlib import Path
from typing import Any

from .joint_support_reference import CUDA_FLAGS, _extension_identity, _runtime_evidence

CUDA_SOURCE = Path(__file__).parent / "cuda" / "joint_sampler_trace_reference.cu"
REVIEWED_TRACE_SHA256 = "9bad73cd6cb43e81c35e4c040a51664fd5916454e5ee8113ceaf9b54b54e5335"
SAMPLING_WRAPPER_SHA256 = "ee6e2521028064620fb7def8a28da30112d2d633deec73437a3770aca4e24ac4"
FIELDS = (
    "iteration", "row_idx", "k", "p_bits", "q_before_bits", "low_before_bits",
    "high_before_bits", "u_bits", "aggregate_bits", "sampled_before_fallback",
    "last_valid_id", "fallback_used", "sampled_after_fallback", "pivot0_bits",
    "pivot1_bits", "greater_mass0_bits", "greater_count0", "greater_mass1_bits",
    "greater_count1", "predicate0", "predicate1", "branch", "q_after_bits",
    "low_after_bits", "high_after_bits", "pivots_available",
)


def _native_body(header: str) -> str:
    marker = "void TopKTopPSamplingFromProbKernel("
    pos = header.index(marker)
    return header[header.rfind("template <", 0, pos):header.index("\ntemplate <", pos)].rstrip()


def audit_literal_copies(header: str, source: str) -> dict[str, str]:
    """Require exact native copy and traced copy with only delimited additions."""
    expected = _native_body(header)
    native = source.split("// NATIVE_COPY_BEGIN\n", 1)[1].split("\n// NATIVE_COPY_END", 1)[0]
    native = native.replace("JointNativeCopyKernel", "TopKTopPSamplingFromProbKernel")
    if native != expected:
        raise ValueError("uninstrumented native copy differs from pinned kernel")
    traced = source.split("// TRACED_COPY_BEGIN\n", 1)[1].split("\n// TRACED_COPY_END", 1)[0]
    if traced.count("/* TRACE_BEGIN */") != traced.count("/* TRACE_END */"):
        raise ValueError("unbalanced trace additions")
    stripped = re.sub(r"/\* TRACE_BEGIN \*/.*?/\* TRACE_END \*/", "", traced, flags=re.S)
    stripped = stripped.replace("JointTracedKernel", "TopKTopPSamplingFromProbKernel")
    # Insertion creates whitespace at marker boundaries; all original non-whitespace
    # bytes, including expressions, barriers, comments and RNG calls must survive.
    if re.sub(r"\s+", "", stripped) != re.sub(r"\s+", "", expected):
        raise ValueError("traced kernel changed original operations")
    if hashlib.sha256(source.encode()).hexdigest() != REVIEWED_TRACE_SHA256:
        raise ValueError("trace source differs from independently reviewed bytes")
    return {"native_body_sha256": hashlib.sha256(expected.encode()).hexdigest(),
            "trace_source_sha256": hashlib.sha256(source.encode()).hexdigest(),
            "literal_copy_audit": "passed; only delimited additions and boundary whitespace"}


@cache
def _extension(root: str, identity: str, source: str) -> Any:
    extension = importlib.import_module("torch.utils.cpp_extension")
    return extension.load_inline(
        name="joint_sampler_trace_" + identity[:24],
        cpp_sources=("#include <torch/extension.h>\n"
                     "std::vector<torch::Tensor> joint_trace_cuda(torch::Tensor,int64_t,"
                     "double,uint64_t,uint64_t,int64_t,bool);\n"
                     "std::vector<int64_t> joint_trace_build_metadata();"),
        cuda_sources=source, functions=["joint_trace_cuda", "joint_trace_build_metadata"],
        extra_include_paths=[root], extra_cuda_cflags=list(CUDA_FLAGS),
        with_cuda=True, verbose=False,
    )


def _scalar_guards(top_k: int, top_p: float, seed: int, offset: int, capacity: int) -> None:
    import math

    for label, value, low, high in (
        ("top_k", top_k, 1, 2**31 - 1), ("seed", seed, 0, 2**64 - 1),
        ("offset", offset, 0, 2**64 - 1), ("capacity", capacity, 1, 4096),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
            raise ValueError(f"invalid {label}")
    if not math.isfinite(top_p) or not 0 < top_p <= 1:
        raise ValueError("invalid top_p")


def _validate_build_metadata(metadata: Any, torch_cuda: str | None) -> dict[str, int]:
    names = ("cub_version", "cudart_compiled", "nvcc_major", "nvcc_minor", "nvcc_build",
             "cuda_runtime", "cuda_driver")
    if (len(metadata) != len(names) or any(isinstance(v, bool) or not isinstance(v, int)
                                         for v in metadata)):
        raise ValueError("invalid compiled version metadata")
    values = dict(zip(names, metadata, strict=True))
    if any(values[k] <= 0 for k in ("cub_version", "cudart_compiled", "nvcc_major",
                                   "cuda_runtime", "cuda_driver")):
        raise ValueError("missing compiled/runtime version metadata")
    if torch_cuda is None:
        raise ValueError("PyTorch CUDA version unavailable")
    major, minor = (int(x) for x in torch_cuda.split(".")[:2])
    expected = major * 1000 + minor * 10
    if values["cudart_compiled"] != expected or values["cuda_runtime"] != expected:
        raise ValueError("compiled/runtime CUDA differs from PyTorch CUDA")
    if (values["nvcc_major"], values["nvcc_minor"]) != (major, minor):
        raise ValueError("NVCC version differs from PyTorch CUDA")
    return values


def paired_native_trace(
    probs: Any, top_k: int, top_p: float, *, seed: int, offset: int, capacity: int = 128,
) -> dict[str, Any]:
    """Run native/copy/trace on identical RNG arguments; retain evidence on failure.

    ``passed`` requires all three token/valid arrays identical, no input mutation,
    and no trace overflow. False is a recorded diagnostic failure, never a law claim.
    """
    _scalar_guards(top_k, top_p, seed, offset, capacity)
    torch = importlib.import_module("torch")
    if (not probs.is_cuda or probs.dtype != torch.float32 or probs.ndim != 2
            or not probs.is_contiguous() or not 0 < probs.shape[1] <= 2**31 - 1
            or probs.shape[0] <= 0):
        raise ValueError("requires nonempty contiguous FP32 CUDA matrix")
    if not bool(torch.isfinite(probs).all()) or bool((probs < 0).any()):
        raise ValueError("requires finite nonnegative probabilities")
    p32 = torch.tensor(top_p, device=probs.device, dtype=torch.float32)
    if not bool(p32 > 0):
        raise ValueError("top_p rounds to zero in FP32")
    root, evidence, _ = _runtime_evidence(probs[0], torch)
    source = CUDA_SOURCE.read_text()
    evidence.update(audit_literal_copies((root / "flashinfer/sampling.cuh").read_text(), source))
    evidence["cuda_source_sha256"] = hashlib.sha256(source.encode()).hexdigest()
    identity = _extension_identity(evidence, source)
    evidence.update({"scope": "deterministic scalar-parameter three-way trace",
                     "seed": seed, "offset": offset, "capacity": capacity,
                     "batch_size": probs.shape[0]})
    sampling = importlib.import_module("flashinfer.sampling")
    if sampling.__file__ is None:
        raise ValueError("cannot locate installed sampler wrapper")
    wrapper_hash = hashlib.sha256(Path(sampling.__file__).read_bytes()).hexdigest()
    if wrapper_hash != SAMPLING_WRAPPER_SHA256:
        raise ValueError("installed sampler wrapper differs from pinned source")
    evidence["sampling_wrapper_sha256"] = wrapper_hash
    with torch.cuda.device(probs.device):
        compiled = _extension(str(root), identity, source)
        evidence["compiled_versions"] = _validate_build_metadata(
            compiled.joint_trace_build_metadata(), torch.version.cuda
        )
    # Build errors occur before any native draw. Snapshot only the paired calls.
    before = probs.clone()
    rng_before = torch.cuda.get_rng_state(probs.device).clone()
    with torch.cuda.device(probs.device):
        native, native_valid = sampling.top_k_top_p_sampling_from_probs(
            probs, top_k, top_p, filter_apply_order="joint", deterministic=True,
            seed=seed, offset=offset, return_valid=True,
        )
        copy = compiled.joint_trace_cuda(probs, top_k, top_p, seed, offset, capacity, False)
        traced = compiled.joint_trace_cuda(probs, top_k, top_p, seed, offset, capacity, True)
    if (native.dtype != torch.int32 or native_valid.dtype != torch.bool
            or any(x[0].dtype != torch.int32 or x[1].dtype != torch.bool for x in (copy, traced))):
        raise ValueError("native/copy/trace output dtype contract mismatch")
    rng_after = torch.cuda.get_rng_state(probs.device).clone()
    parity = bool(torch.equal(native, copy[0]) and torch.equal(native_valid, copy[1])
                  and torch.equal(native, traced[0]) and torch.equal(native_valid, traced[1]))
    unchanged = bool(torch.equal(before, probs))
    rng_unchanged = bool(torch.equal(rng_before, rng_after))
    overflow = bool(traced[3][:, 1].any())
    return {"native_tokens": native, "native_valid": native_valid,
            "copy_tokens": copy[0], "copy_valid": copy[1],
            "traced_tokens": traced[0], "traced_valid": traced[1],
            "trace": traced[2], "summary": traced[3], "trace_fields": list(FIELDS),
            "summary_fields": ["iterations", "overflow", "terminal_reason"],
            "terminal_reasons": {0: "unfinished", 1: "accepted_pivot0", 2: "low_ge_high",
                                 3: "no_valid_fallback"},
            "parity": parity, "input_unchanged": unchanged, "rng_unchanged": rng_unchanged,
            "overflow": overflow, "passed": parity and unchanged and rng_unchanged and not overflow,
            "evidence": evidence}

"""Numerical Q/K replay only; no model, server, search, sampling or allocation.

The portable BF16 reference implements the two explicit casts in the pinned
Triton source. NumPy reduction, sqrt/division and unfused arithmetic are declared
portable choices, not assertions about Triton's lowered CUDA instructions.
FP32 and FP64 results retain their natural dtype and exact comparisons.
"""

from __future__ import annotations

import ast
import hashlib
from pathlib import Path
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

KERNEL_SHA = "dbb3bb6d6a9939d888a7c4e1630080ec3c29a2a4277d1c59e6c5a0f75fd4b4d5"
DISPATCH_SHA = "10cba6aeac6986537114a7cc26df296d308e45c849c18f690d451bf63a9c4871"
KERNEL_NAMES = ("_table_qk_norm_rope_kernel", "table_qk_norm_rope_")


def expand(bits: NDArray[Any]) -> NDArray[np.float32]:
    if bits.dtype != np.dtype("uint16"):
        raise ValueError("raw BF16 uint16 words required; no implicit input cast")
    out = (bits.astype(np.uint32) << 16).view(np.float32)
    if not np.isfinite(out).all():
        raise ValueError("finite BF16 operands required")
    return out


def round_bf16(x: NDArray[Any]) -> NDArray[np.uint16]:
    """Round finite FP32 to BF16, ties to even, including signed zero/subnormals."""
    if x.dtype != np.dtype("float32") or not np.isfinite(x).all():
        raise ValueError("finite FP32 required at declared BF16 conversion boundary")
    words = np.ascontiguousarray(x).view(np.uint32)
    result = ((words + np.uint32(0x7FFF) + ((words >> 16) & 1)) >> 16).astype(np.uint16)
    if not np.isfinite((result.astype(np.uint32) << 16).view(np.float32)).all():
        raise ValueError("BF16 conversion overflow; evidence must fail, not saturate")
    return cast(NDArray[np.uint16], result)


def validate(
    qkv: NDArray[Any],
    positions: NDArray[Any],
    qw: NDArray[Any],
    kw: NDArray[Any],
    table: NDArray[Any],
) -> None:
    if qkv.shape != (8, 6144) or qw.shape != (128,) or kw.shape != (128,):
        raise ValueError("fixed eight-row 32Q/8K/8V, 128-channel geometry required")
    for value in (qkv, qw, kw):
        expand(value)
    if (
        positions.dtype != np.dtype("int64")
        or positions.shape != (8,)
        or not np.all(np.diff(positions) == 1)
        or positions[0] < 0
        or table.dtype != np.dtype("float32")
        or table.shape != (262144, 128)
        or positions[-1] >= len(table)
        or not np.isfinite(table).all()
    ):
        raise ValueError("actual finite full FP32 table and eight contiguous positions required")


def reference(
    qkv: NDArray[Any],
    positions: NDArray[Any],
    qw: NDArray[Any],
    kw: NDArray[Any],
    table: NDArray[Any],
    *,
    mode: str,
) -> dict[str, NDArray[Any]]:
    """Source-ordered portable arithmetic; only BF16 mode rounds at source casts."""
    validate(qkv, positions, qw, kw, table)
    if mode not in ("fp32", "fp64", "bf16_staged"):
        raise ValueError("explicit precision reference mode required")
    dtype = np.float64 if mode == "fp64" else np.float32
    x = expand(qkv[:, :5120]).astype(dtype).reshape(8, 40, 128)
    weight = np.concatenate((np.tile(expand(qw), (32, 1)), np.tile(expand(kw), (8, 1))))
    weight = weight.astype(dtype)
    # Keep sqrt then reciprocal: replacing this with rsqrt changes the operator.
    ms = np.sum(x * x, axis=-1, keepdims=True, dtype=dtype) / dtype(128)
    inv = dtype(1) / np.sqrt(ms + dtype(1e-6))
    normalized = (x * inv) * weight
    if mode == "bf16_staged":
        normalized = expand(round_bf16(normalized))
    c, s = np.split(table[positions].astype(dtype), 2, axis=-1)
    a, b = np.split(normalized, 2, axis=-1)
    rotated = np.concatenate(
        (a * c[:, None] - b * s[:, None], b * c[:, None] + a * s[:, None]), axis=-1
    )
    if not np.isfinite(rotated).all():
        raise ValueError("nonfinite Q/K reference result")
    if mode == "bf16_staged":
        rotated = round_bf16(rotated)
    flat = rotated.reshape(8, 5120)
    return {"q": flat[:, :4096].copy(), "k": flat[:, 4096:].copy(), "v": qkv[:, 5120:].copy()}


def exact(actual: NDArray[Any], expected_bf16: NDArray[Any]) -> dict[str, Any]:
    """No tolerance, final-output coercion or signed-zero equivalence in the gate."""
    if expected_bf16.dtype != np.dtype("uint16"):
        raise ValueError("expected native BF16 words required")
    equal_dtype = actual.dtype == expected_bf16.dtype
    equal_shape = actual.shape == expected_bf16.shape
    equal_bytes = equal_shape and actual.tobytes() == expected_bf16.tobytes()
    return {
        "actual_dtype": "bfloat16" if actual.dtype == np.uint16 else str(actual.dtype),
        "expected_dtype": "bfloat16",
        "shape_equal": equal_shape,
        "dtype_equal": equal_dtype,
        "bytes_equal": equal_bytes,
        "exact_equal": equal_shape and equal_dtype and equal_bytes,
        "unequal_bf16_words": int(np.count_nonzero(actual != expected_bf16))
        if equal_shape and equal_dtype
        else None,
    }


def kernel_ast(source: Path) -> ast.Module:
    data = source.read_bytes()
    if hashlib.sha256(data).hexdigest() != KERNEL_SHA:
        raise ValueError("pinned original native Q/K source differs")
    parsed = ast.parse(data, filename=str(source))
    selected = [
        node
        for node in parsed.body
        if isinstance(node, ast.FunctionDef) and node.name in KERNEL_NAMES
    ]
    if [node.name for node in selected] != list(KERNEL_NAMES):
        raise ValueError("exact original kernel and dispatch definitions required")
    # Keep nodes, decorators, line numbers and defaults unchanged. Imports from
    # unrelated model/serving code are not executed by this model-free replay.
    return ast.Module(body=list(selected), type_ignores=[])


def native_dispatch(source: Path) -> Any:
    """Explicit CUDA caller only; compiling source does not attest execution parity."""
    import importlib

    tree = kernel_ast(source)
    torch = importlib.import_module("torch")
    triton = importlib.import_module("triton")
    tl = importlib.import_module("triton.language")
    namespace = {
        "torch": torch,
        "triton": triton,
        "tl": tl,
        "__name__": "dflash_precision_original_kernel",
    }
    # Preserve genuine tl.constexpr annotations, not this module's future flags.
    exec(compile(tree, str(source), "exec", dont_inherit=True), namespace)
    return namespace["table_qk_norm_rope_"]

"""Streaming full payload/header and loaded tensor evidence; explicit invocation only.

No model loading, downloads or allocation. Caller supplies already cached files and
externally frozen full-file identities. Metadata alone is never a payload receipt.
"""

from __future__ import annotations

import hashlib
import json
import struct
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import dflash_checkpoint_mapping as mapping


def remaining(deadline: float) -> None:
    if time.monotonic() >= deadline:
        raise TimeoutError("native payload evidence deadline exhausted")


def write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


def verify_cached_payloads(
    root: Path,
    expected_files: dict[str, dict[str, Any]],
    *,
    repository: str,
    revision: str,
    role: str,
    header_pins: dict[str, str],
    output: Path,
    deadline: float,
    mode: str = "native_metadata",
) -> dict[str, Any]:
    """Every cached member hashed, safetensor shapes/extents exported before gates."""
    identities = {
        "target": ("Qwen/Qwen3.8-27B", mapping.TARGET_REVISION),
        "draft": ("incoai/Qwen3.8-27B-DFlash2", mapping.DRAFT_REVISION),
    }
    if role not in identities or (repository, revision) != identities[role]:
        raise ValueError("pinned full checkpoint identity required")
    if not expected_files or not header_pins:
        raise ValueError("complete externally frozen payload and header identities required")
    native_headers = (
        {"model.safetensors": mapping.PINS["draft-model.safetensors.header.json"]}
        if role == "draft"
        else {
            n.removeprefix("target-").removesuffix(".header.json"): h
            for n, h in mapping.PINS.items()
            if n.startswith("target-") and n.endswith(".header.json")
        }
    )
    if mode == "native_metadata":
        if header_pins != native_headers:
            raise ValueError("actual pinned native shard headers required")
    elif mode != "diagnostic_fixture":
        raise ValueError("explicit payload verification mode required")
    if root.is_symlink() or not root.is_dir():
        raise ValueError("regular checkpoint root required")
    output.mkdir(parents=True, exist_ok=False)
    attempts = []
    active = None
    try:
        remaining(deadline)
        actual = set()
        for path in root.rglob("*"):
            remaining(deadline)
            if path.is_symlink():
                raise ValueError("checkpoint symlink member")
            if path.is_file():
                actual.add(str(path.relative_to(root)))
        if actual != set(expected_files):
            raise ValueError("exact full checkpoint inventory required")
        if set(header_pins) != {name for name in expected_files if name.endswith(".safetensors")}:
            raise ValueError("every actual safetensors header must be pinned")
        headers: dict[str, Any] = {}
        all_tensor_payloads: dict[str, Any] = {}
        for name, expected in sorted(expected_files.items()):
            active = name
            remaining(deadline)
            if (
                Path(name).is_absolute()
                or ".." in Path(name).parts
                or not isinstance(expected.get("sha256"), str)
                or len(expected["sha256"]) != 64
                or type(expected.get("size")) is not int
                or expected["size"] < 0
            ):
                raise ValueError("safe full-file SHA/size receipt required")
            path = root / name
            digest = hashlib.sha256()
            size = 0
            raw = b""
            length = 0
            header: dict[str, Any] = {}
            tensor_hashes: dict[str, Any] = {}
            tensor_extents: dict[str, tuple[int, int]] = {}
            payload_position = 0
            with path.open("rb") as stream:
                if name.endswith(".safetensors"):
                    prefix = stream.read(8)
                    if len(prefix) != 8:
                        raise ValueError("truncated safetensors prefix")
                    length = struct.unpack("<Q", prefix)[0]
                    if not 0 < length <= 16 * 1024 * 1024:
                        raise ValueError("bounded header required")
                    raw = stream.read(length)
                    if len(raw) != length:
                        raise ValueError("truncated safetensors header")
                    digest.update(prefix + raw)
                    size += 8 + len(raw)
                    header = mapping.strict(raw)
                    mapping.merge_headers({name: header}, None)
                    tensor_extents = {
                        key: tuple(value["data_offsets"])
                        for key, value in header.items()
                        if key != "__metadata__"
                    }
                    tensor_hashes = {key: hashlib.sha256() for key in tensor_extents}
                while block := stream.read(4 * 1024 * 1024):
                    remaining(deadline)
                    digest.update(block)
                    size += len(block)
                    view = memoryview(block)
                    for key, (start, end) in tensor_extents.items():
                        left, right = (
                            max(start, payload_position),
                            min(end, payload_position + len(block)),
                        )
                        if left < right:
                            tensor_hashes[key].update(
                                view[left - payload_position : right - payload_position]
                            )
                    payload_position += len(block)
            row = {"path": name, "sha256": digest.hexdigest(), "size": size}
            attempts.append(row)
            write(output / f"file-{len(attempts):03d}.json", row)
            if row["sha256"] != expected["sha256"] or size != expected["size"]:
                raise ValueError("full checkpoint payload differs: " + name)
            if name.endswith(".safetensors"):
                tensor_rows = {
                    key: {
                        "shape": value["shape"],
                        "dtype": value["dtype"],
                        "bytes": value["data_offsets"][1] - value["data_offsets"][0],
                        "sha256": tensor_hashes[key].hexdigest(),
                    }
                    for key, value in header.items()
                    if key != "__metadata__"
                }
                write(output / f"tensor-payload-{len(headers):03d}.json", tensor_rows)
                write(output / f"header-{len(headers):03d}.json", header)
                if len(raw) != length or hashlib.sha256(raw).hexdigest() != header_pins[name]:
                    raise ValueError("pinned header differs: " + name)
                params = mapping.merge_headers({name: header}, None)
                offsets = sorted(
                    v["data_offsets"] for k, v in header.items() if k != "__metadata__"
                )
                if (
                    not offsets
                    or offsets[0][0] != 0
                    or any(a[1] != b[0] for a, b in zip(offsets, offsets[1:], strict=False))
                    or offsets[-1][1] + 8 + length != size
                ):
                    raise ValueError("complete contiguous safetensors payload extent required")
                if set(all_tensor_payloads) & set(tensor_rows):
                    raise ValueError("duplicate payload tensor across shards")
                all_tensor_payloads.update(tensor_rows)
                headers[name] = header
                write(output / f"shapes-{len(headers):03d}.json", params)
        remaining(deadline)
        result = {
            "status": "full_payload_verified",
            "repository": repository,
            "revision": revision,
            "role": role,
            "mode": mode,
            "files": attempts,
            "parameters": mapping.merge_headers(headers, None),
            "tensor_payloads": all_tensor_payloads,
            "all_tensor_payloads_hashed": True,
            "model_loaded": False,
            "native_forward_verified": False,
        }
        write(output / "receipt.json", result)
        remaining(deadline)
        return result
    except BaseException as error:
        try:
            write(
                output / "failure.json",
                {"active_file": active, "completed_files": attempts, "error": repr(error)},
            )
        except BaseException as secondary:
            getattr(
                error,
                "add_note",
                lambda note, primary=error: primary.__dict__.setdefault("__notes__", []).append(
                    note
                ),
            )("secondary payload archive: " + repr(secondary))
        raise


def export_loaded_tensors(
    tensors: dict[str, Any],
    expected_shapes: dict[str, tuple[int, ...]],
    *,
    output: Path,
    deadline: float,
    before_tensor: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Stream loaded raw tensor bytes, preserving BF16 bits, no giant numpy copy.

    This records the supplied loaded tensors; linking them to cached payloads still
    needs native loader alias/fused-slice identity evidence, not just shape equality.
    """
    if set(tensors) != set(expected_shapes):
        raise ValueError("exact loaded tensor name inventory required")
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    active = None
    try:
        for name, tensor in sorted(tensors.items()):
            active = name
            remaining(deadline)
            if before_tensor:
                before_tensor(name)
            if (
                tuple(tensor.shape) != expected_shapes[name]
                or tensor.dtype not in (__import__("torch").bfloat16, __import__("torch").float32)
                or not tensor.is_contiguous()
            ):
                raise ValueError("contiguous actual checkpoint shape/dtype required: " + name)
            digest = hashlib.sha256()
            count = 0
            flat = tensor.detach().view(-1)
            for start in range(0, flat.numel(), 262144):
                remaining(deadline)
                raw = (
                    flat[start : start + 262144]
                    .cpu()
                    .view(__import__("torch").uint8)
                    .numpy()
                    .tobytes()
                )
                digest.update(raw)
                count += len(raw)
            row = {
                "name": name,
                "shape": list(tensor.shape),
                "dtype": str(tensor.dtype),
                "source_requires_grad": bool(tensor.requires_grad),
                "bytes": count,
                "sha256": digest.hexdigest(),
            }
            rows.append(row)
            write(output / f"tensor-{len(rows):03d}.json", row)
        remaining(deadline)
        result = {
            "status": "loaded_tensor_hashes_exported",
            "tensors": rows,
            "cached_payload_link_verified": False,
        }
        write(output / "receipt.json", result)
        remaining(deadline)
        return result
    except BaseException as error:
        try:
            write(
                output / "failure.json",
                {"active_tensor": active, "completed": rows, "error": repr(error)},
            )
        except BaseException as secondary:
            getattr(
                error,
                "add_note",
                lambda note, primary=error: primary.__dict__.setdefault("__notes__", []).append(
                    note
                ),
            )("secondary loaded export: " + repr(secondary))
        raise


def link_loaded_tensor_hashes(
    payload_receipt: dict[str, Any], loaded_receipt: dict[str, Any], required_names: tuple[str, ...]
) -> dict[str, Any]:
    """Exact bytes for a declared canonical active subset, never implicit casts."""
    if not required_names or len(set(required_names)) != len(required_names):
        raise ValueError("explicit nonempty canonical loaded tensor set required")
    if (
        payload_receipt.get("status") != "full_payload_verified"
        or payload_receipt.get("all_tensor_payloads_hashed") is not True
        or loaded_receipt.get("status") != "loaded_tensor_hashes_exported"
    ):
        raise ValueError("completed actual payload and loaded-tensor receipts required")
    loaded = {r["name"]: r for r in loaded_receipt["tensors"]}
    if len(loaded) != len(loaded_receipt["tensors"]) or set(loaded) != set(required_names):
        raise ValueError("exact canonical active loaded tensor inventory required")
    dtype = {"torch.bfloat16": "BF16", "torch.float32": "F32"}
    rows = []
    for name in required_names:
        if name not in payload_receipt["tensor_payloads"]:
            raise ValueError("loaded tensor absent from actual payload: " + name)
        p = payload_receipt["tensor_payloads"][name]
        r = loaded[name]
        equal = (
            r["shape"] == p["shape"]
            and dtype.get(r["dtype"]) == p["dtype"]
            and r["bytes"] == p["bytes"]
            and r["sha256"] == p["sha256"]
        )
        rows.append(
            {
                "name": name,
                "exact_payload_equal": equal,
                "payload_dtype": p["dtype"],
                "loaded_dtype": r["dtype"],
            }
        )
    return {
        "rows": rows,
        "declared_active_payload_link_verified": all(r["exact_payload_equal"] for r in rows),
        "full_checkpoint_loaded_verified": set(required_names)
        == set(payload_receipt["tensor_payloads"]),
        "scope": (
            "exact supplied canonical active tensors; no dtype conversion/fused loader assumption"
        ),
    }

"""Prepare an immutable, model-free replay bundle from authenticated v7 operands.

The only network reads are ten norm vectors and the exact checkpoint header.
No imports of torch, serving packages or platform SDK; no model allocation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
import urllib.request
from pathlib import Path
from typing import Any

import dflash_precision_reference as ref
import numpy as np

ARCHIVE_SHA = "21abaf17d5885ad026b4cf39bdd4419ee12a78c94d634cebc3679c31816f82f3"
HEADER_SHA = "0c2c70601b30f8d1ca7d5794b817779ba2dcf1956cfc7d4f83e87091e1ab7c8c"
REVISION = "015e795645c74b1a0eeef3b570031fb62e769bc5"
URL = f"https://huggingface.co/incoai/Qwen3.8-27B-DFlash2/resolve/{REVISION}/model.safetensors"
CASES = (
    "prefix-8",
    "prefix-15",
    "prefix-2047",
    "prefix-2048",
    "prefix-2055",
    "prefix-8-future-probe",
)
ACTOR = "runtime/child/process-40"
FIELDS = (
    "proposal_positions",
    "qkv_before_norm_rope",
    "rotary_cos_sin_cache",
    "table_qk_norm_rope_branch_predicate",
    "q",
    "proposal_k",
    "proposal_v",
)
IMAGE = "lmsysorg/sglang@sha256:2dbe4c7f53230b09aaa8fa41891c13c51d9d2e253f486a70822aaf08783fff75"


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def encode(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def check(deadline: float) -> None:
    if not math.isfinite(deadline) or time.monotonic() >= deadline:
        raise TimeoutError("precision replay shared deadline exhausted")


def regular(root: Path, name: str) -> Path:
    path = Path(name)
    if (
        root.is_symlink()
        or not name
        or path.is_absolute()
        or path.as_posix() != name
        or ".." in path.parts
    ):
        raise ValueError("canonical relative replay path required")
    current = root
    for part in path.parts:
        current = current / part
        if current.is_symlink():
            raise ValueError("symlink in replay closure")
    if not current.is_file():
        raise ValueError("regular replay file required: " + name)
    return current


def fetch_range(start: int, end: int, deadline: float) -> tuple[bytes, dict[str, Any]]:
    check(deadline)
    request = urllib.request.Request(
        URL + f"?precision_range={start}-{end}", headers={"Range": f"bytes={start}-{end}"}
    )
    with urllib.request.urlopen(request, timeout=min(30, deadline - time.monotonic())) as response:
        raw = response.read(end - start + 2)
        content_range = response.headers.get("Content-Range")
        if (
            response.status != 206
            or content_range != f"bytes {start}-{end}/3848817896"
            or len(raw) != end - start + 1
        ):
            raise ValueError("exact bounded checkpoint HTTP range required")
    check(deadline)
    return raw, {
        "url": URL,
        "start": start,
        "end": end,
        "http_status": 206,
        "content_range": content_range,
        "bytes": len(raw),
        "sha256": sha(raw),
    }


def prepare(archive: Path, output: Path, *, work_seconds: int = 600) -> dict[str, Any]:
    if type(work_seconds) is not int or not 0 < work_seconds <= 600:
        raise ValueError("positive at-most-600-second preparation deadline required")
    deadline = time.monotonic() + work_seconds
    check(deadline)
    raw_manifest = regular(archive, "download-manifest.json").read_bytes()
    if sha(raw_manifest) != ARCHIVE_SHA:
        raise ValueError("authenticated complete v7 archive manifest differs")
    rows = json.loads(raw_manifest)
    index = {r["path"]: r for r in rows}
    if len(index) != len(rows):
        raise ValueError("duplicate archive members")
    output.mkdir(parents=True, exist_ok=False)
    files: dict[str, Any] = {}

    def put(name: str, raw: bytes) -> None:
        check(deadline)
        if name in files:
            if files[name] != {"sha256": sha(raw), "bytes": len(raw)}:
                raise ValueError("conflicting content-addressed replay asset")
            return
        path = output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(raw)
        files[name] = {"sha256": sha(raw), "bytes": len(raw)}
        check(deadline)

    def archived(name: str) -> bytes:
        check(deadline)
        raw = regular(archive, name).read_bytes()
        if name not in index or index[name] != {"path": name, "size": len(raw), "sha256": sha(raw)}:
            raise ValueError("archive byte/hash binding differs: " + name)
        check(deadline)
        return raw

    put("provenance/download-manifest.json", raw_manifest)
    for name, expected in (
        ("srt/speculative/dflash_utils.py", ref.KERNEL_SHA),
        ("srt/models/dflash.py", ref.DISPATCH_SHA),
    ):
        data = archived("runtime/native-source/" + name)
        if sha(data) != expected:
            raise ValueError("pinned native kernel/dispatch source differs")
        put("native/" + name, data)
    payload_raw = archived("runtime/draft-payload/receipt.json")
    loaded_raw = archived(ACTOR + "/loaded/draft/receipt.json")
    put("provenance/payload.json", payload_raw)
    put("provenance/loaded.json", loaded_raw)
    payload = json.loads(payload_raw)
    loaded = {r["name"]: r for r in json.loads(loaded_raw)["tensors"]}
    if (
        payload["revision"] != REVISION
        or payload["status"] != "full_payload_verified"
        or payload["all_tensor_payloads_hashed"] is not True
    ):
        raise ValueError("complete actual pinned draft payload receipt required")
    raw_header, header_http = fetch_range(0, 8935, deadline)
    if int.from_bytes(raw_header[:8], "little") != 8928:
        raise ValueError("exact safetensors header length differs")
    header = json.loads(raw_header[8:])
    archived_header = archived(
        "source/research/2026-10-05-faithful-attacks/checkpoint-metadata/"
        "draft-model.safetensors.header.json"
    )
    if sha(archived_header) != HEADER_SHA or header != json.loads(archived_header):
        raise ValueError("native checkpoint header identity differs")
    put("provenance/checkpoint-header.bin", raw_header)
    put("provenance/checkpoint-header.json", archived_header)
    retrievals = [header_http]
    weights = []
    for layer in range(5):
        weight_row = {}
        for kind in ("q", "k"):
            name = f"layers.{layer}.self_attn.{kind}_norm.weight"
            h, p, actual = header[name], payload["tensor_payloads"][name], loaded[name]
            if (
                h["shape"] != [128]
                or h["dtype"] != "BF16"
                or p["shape"] != [128]
                or p["dtype"] != "BF16"
                or p["bytes"] != 256
                or actual["shape"] != [128]
                or actual["dtype"] != "torch.bfloat16"
                or actual["bytes"] != 256
                or actual["sha256"] != p["sha256"]
            ):
                raise ValueError("exact loaded/native norm vector binding required")
            start, stop = h["data_offsets"]
            if stop - start != 256:
                raise ValueError("norm-vector payload range differs")
            raw, receipt = fetch_range(8936 + start, 8936 + stop - 1, deadline)
            if sha(raw) != p["sha256"]:
                raise ValueError("retrieved norm vector differs from actual v7 loaded bytes")
            path = "assets/" + sha(raw) + ".bin"
            put(path, raw)
            retrievals.append(dict(receipt, tensor=name))
            weight_row[kind] = {
                "path": path,
                "dtype": "torch.bfloat16",
                "shape": [128],
                "sha256": sha(raw),
                "bytes": len(raw),
            }
        weights.append(weight_row)
    put("provenance/range-retrieval.json", encode(retrievals))
    cases = []
    for case_id in CASES:
        base = f"{ACTOR}/{case_id}"
        original = archived(base + "/result.json")
        put("provenance/" + case_id + "-result.json", original)
        case = json.loads(original)["case"]
        if case["id"] != case_id:
            raise ValueError("original native case identity differs")
        sidecars = {}
        for name in sorted(index):
            if name.startswith(base + "/native/tensor-") and name.endswith(".json"):
                raw = archived(name)
                row = json.loads(raw)
                if row["name"] in sidecars:
                    raise ValueError("duplicate native captured tensor name")
                sidecars[row["name"]] = (name, raw, row)
        layer_rows = []
        for layer in range(5):
            operands = {}
            for field in FIELDS:
                name, raw, row = sidecars[f"layer{layer}.{field}"]
                put("provenance/sidecars/" + case_id + "/" + Path(name).name, raw)
                npy_raw = archived(str(Path(name).parent / row["path"]))
                import io

                array = np.load(io.BytesIO(npy_raw), allow_pickle=False)
                data = array.tobytes()
                if (
                    array.dtype != np.uint8
                    or len(data) != row["bytes"]
                    or sha(data) != row["sha256"]
                ):
                    raise ValueError("raw captured tensor sidecar binding differs")
                path = "assets/" + sha(data) + ".bin"
                put(path, data)
                operands[field] = {k: row[k] for k in ("dtype", "shape", "sha256", "bytes")}
                operands[field]["path"] = path
            layer_rows.append({"layer": layer, "operands": operands, "weights": weights[layer]})
        cases.append({"case": case, "layers": layer_rows})
    # An exact source closure, separate from original v7 sources and failures.
    for name in (
        "dflash_precision_reference.py",
        "dflash_precision_replay.py",
        "prepare_dflash_precision_replay.py",
    ):
        put("source/" + name, Path(__file__).with_name(name).read_bytes())
    manifest = {
        "schema": "dflash-captured-qk-precision-v1",
        "archive_manifest_sha256": ARCHIVE_SHA,
        "image": IMAGE,
        "cases": cases,
        "files": files,
        "scope": "all six v7 cases, five layers, Q/K normalization and RoPE only",
        "full_stack_parity": False,
        "full_attack": False,
        "unsupported": [
            "GEMM",
            "context KV normalization/cache",
            "grouped convolution",
            "FA3 attention",
            "MLP",
            "full target/draft/selector",
        ],
        "native_runtime_identity_required": True,
    }
    check(deadline)
    with (output / "manifest.json").open("xb") as stream:
        stream.write(encode(manifest))
    return {
        "manifest_sha256": sha(encode(manifest)),
        "files": len(files),
        "bytes": sum(r["bytes"] for r in files.values()),
        "cases": len(cases),
    }


def prepare_native(
    base: Path, compiler_archive: Path, guard_stage: Path, output: Path
) -> dict[str, Any]:
    """Restage authenticated local bytes; no network or platform allocation."""
    import dflash_precision_replay as replay

    deadline = time.monotonic() + 120
    original = regular(base, "manifest.json").read_bytes()
    if sha(original) != "f4ad208c59ec60c62d83f74bafab420b594cc5f9a9099554932c283ed60e5497":
        raise ValueError("exact independently audited original precision bundle required")
    manifest = json.loads(original)
    compiler_manifest = regular(compiler_archive, "download-manifest.json").read_bytes()
    if sha(compiler_manifest) != "087b8cef6ff4e04e269c0ef0a8bc567b104393b2301dd13eab02be387ac0abb5":
        raise ValueError("exact audited complete CPU compiler archive required")
    guard_manifest = regular(guard_stage, "manifest.json").read_bytes()
    if sha(guard_manifest) != "4a7a799dceaef5dc2ceb9e92cd7d62b4bb1a280e8518d7a6fc5308f306084eac":
        raise ValueError("exact original compiler guard closure required")
    if any(
        output.resolve().is_relative_to(p.resolve()) for p in (base, compiler_archive, guard_stage)
    ):
        raise ValueError("new native bundle must remain outside immutable inputs")
    output.mkdir(parents=True, exist_ok=False)
    files = {}

    def put(name: str, data: bytes) -> None:
        check(deadline)
        target = output / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as stream:
            stream.write(data)
        files[name] = {"bytes": len(data), "sha256": sha(data)}
        check(deadline)

    for name, row in manifest["files"].items():
        raw = regular(base, name).read_bytes()
        if row != {"bytes": len(raw), "sha256": sha(raw)}:
            raise ValueError("original replay source/asset differs")
        if not name.startswith("source/"):
            put(name, raw)
    for row in json.loads(compiler_manifest):
        raw = regular(compiler_archive, row["path"]).read_bytes()
        if row != {"path": row["path"], "size": len(raw), "sha256": sha(raw)}:
            raise ValueError("audited compiler artifact hash differs")
        put("compiler-evidence/" + row["path"], raw)
    put("compiler-evidence/download-manifest.json", compiler_manifest)
    for name, row in json.loads(guard_manifest)["files"].items():
        if name.startswith("guards/"):
            raw = regular(guard_stage, name).read_bytes()
            if row != {"bytes": len(raw), "sha256": sha(raw)}:
                raise ValueError("original complete package guard bytes differ")
            put("runtime-guards/" + name, raw)
    for name in (
        "dflash_precision_reference.py",
        "dflash_precision_replay.py",
        "prepare_dflash_precision_replay.py",
        "dflash_precision_native.py",
        "dflash_precision_compiler_probe.py",
    ):
        put("source/" + name, Path(__file__).with_name(name).read_bytes())
    manifest["files"] = files
    manifest["parent_bundle_sha256"] = sha(original)
    manifest["native_replay_boundary"] = {
        "reconstructed_contiguous_layout": True,
        "historical_strides_storage_offsets_and_specializations_available": False,
        "model_mounts": [],
        "account_allocation_authorized": False,
        "scope": "six fixed cases times five captured layers; no model execution",
    }
    raw = encode(manifest)
    with (output / "manifest.json").open("xb") as stream:
        stream.write(raw)
    replay.bundle_manifest(output, sha(raw), deadline)
    return {
        "directory": str(output.resolve()),
        "manifest_sha256": sha(raw),
        "files": len(files),
        "bytes": sum(r["bytes"] for r in files.values()),
        "cases": 6,
        "captured_case_layers": 30,
        "allocated": False,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--native-from", type=Path)
    parser.add_argument("--compiler-archive", type=Path)
    parser.add_argument("--guard-stage", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.native_from is not None:
        if args.archive is not None or args.compiler_archive is None or args.guard_stage is None:
            parser.error("native preparation requires exact compiler archive and guard stage")
        result = prepare_native(
            args.native_from, args.compiler_archive, args.guard_stage, args.output
        )
    else:
        if args.archive is None:
            parser.error("--archive or --native-from required")
        result = prepare(args.archive, args.output)
    print(json.dumps(result, indent=2))

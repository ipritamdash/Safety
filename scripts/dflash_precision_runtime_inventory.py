"""Bounded CPU-only Torch/Triton provenance collection; no platform SDK or model.

The root launcher must bind IMAGE and independently review jobs/credits. This
module records package bytes; it cannot authenticate its own container image or
establish CUDA kernel execution/lowering. No torch.cuda APIs are called.
"""

from __future__ import annotations

import gc
import hashlib
import importlib
import importlib.metadata
import json
import math
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any

IMAGE = "lmsysorg/sglang@sha256:2dbe4c7f53230b09aaa8fa41891c13c51d9d2e253f486a70822aaf08783fff75"
IDENTITY_SOURCES = (
    "torch",
    "triton",
    "triton.language.core",
    "triton.compiler.compiler",
    "triton.backends.nvidia.compiler",
)
LIMITS: dict[str, Any] = {
    "gpu": None,
    "cpu": 2,
    "memory_mib": 4096,
    "work_seconds": 120,
    "platform_seconds": 180,
    "retries": 0,
    "max_containers": 1,
    "model_mounts": [],
    "network_required": False,
}


def note(primary: BaseException, secondary: BaseException) -> None:
    value = "secondary inventory evidence/cleanup error: " + repr(secondary)
    if hasattr(primary, "add_note"):
        primary.add_note(value)
    else:
        primary.__dict__.setdefault("__notes__", []).append(value)


def collect(output: Path, *, work_seconds: float = 120) -> dict[str, Any]:
    if (
        type(work_seconds) not in (int, float)
        or not math.isfinite(work_seconds)
        or not 0 < work_seconds <= 120
    ):
        raise ValueError("finite positive inventory work ceiling120 required")
    deadline = time.monotonic() + work_seconds
    output.mkdir(parents=True, exist_ok=False)
    files: dict[str, Any] = {}
    report: dict[str, Any] = {
        "status": "collecting",
        "image_required_by_launcher": IMAGE,
        "limits": LIMITS,
        "cuda_api_called": False,
        "model_loaded": False,
        "native_lowering_verified": False,
        "full_attack": False,
    }
    primary = None
    closing = False

    def check() -> None:
        if time.monotonic() >= deadline:
            raise TimeoutError("shared CPU inventory deadline exhausted")

    def write(name: str, raw: bytes) -> None:
        if not closing:
            check()
        path = output / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        files[name] = {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
        if not closing:
            check()

    def record(name: str, value: Any) -> None:
        write(name, (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode())

    try:
        check()
        torch = importlib.import_module("torch")
        check()
        triton = importlib.import_module("triton")
        check()
        identity: dict[str, Any] = {
            "image": IMAGE,
            "torch": str(torch.__version__),
            "torch_git": torch.version.git_version,
            "cuda": torch.version.cuda,
            "triton": triton.__version__,
            "sources": {},
        }
        for name in IDENTITY_SOURCES:
            check()
            module = importlib.import_module(name)
            path = Path(str(module.__file__))
            if path.is_symlink() or not path.is_file():
                raise ValueError("regular installed guarded source required: " + name)
            data = path.read_bytes()
            identity["sources"][name] = hashlib.sha256(data).hexdigest()
            write("guarded-sources/" + name + ".py", data)
        record("runtime-identity.json", identity)
        for name in ("torch", "triton"):
            dist = importlib.metadata.distribution(name)
            # Canonical distribution metadata, not vendored nested distributions.
            text = dist.read_text("METADATA")
            if text is None:
                raise ValueError("installed package metadata missing: " + name)
            raw = text.encode("utf-8")
            if raw.decode("utf-8") != text:
                raise ValueError("package metadata UTF8 roundtrip differs: " + name)
            write("metadata/" + name + "-METADATA", raw)
            record_text = dist.read_text("RECORD")
            if record_text is None:
                raise ValueError("installed wheel RECORD missing: " + name)
            write("metadata/" + name + "-RECORD", record_text.encode("utf-8"))
        package = Path(str(triton.__file__)).parent
        dependency_rows: dict[str, Any] = {}
        # Retain every packaged Python source for dispatch/lowering review.
        # Hash compiled extensions and tool binaries without claiming to inspect
        # their implementation or copying a CUDA toolchain into result evidence.
        for path in sorted(package.rglob("*")):
            check()
            if path.is_symlink():
                raise ValueError("symlink in installed Triton package closure")
            if not path.is_file() or "__pycache__" in path.parts:
                continue
            relative = str(path.relative_to(package))
            if path.suffix == ".py":
                data = path.read_bytes()
                write("triton-source/" + relative, data)
                dependency_rows[relative] = {
                    "bytes": len(data),
                    "sha256": hashlib.sha256(data).hexdigest(),
                    "retained": True,
                }
            elif path.suffix in (".so", ".bc") or path.name in ("ptxas", "cuobjdump", "nvdisasm"):
                digest = hashlib.sha256()
                size = 0
                with path.open("rb") as stream:
                    while chunk := stream.read(1024 * 1024):
                        check()
                        digest.update(chunk)
                        size += len(chunk)
                dependency_rows[relative] = {
                    "bytes": size,
                    "sha256": digest.hexdigest(),
                    "retained": False,
                }
        record("triton-package-byte-inventory.json", dependency_rows)
        for name, expected in identity["sources"].items():
            check()
            module = importlib.import_module(name)
            data = Path(str(module.__file__)).read_bytes()
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError("guarded source changed during inventory: " + name)
        record("runtime-identity-after.json", identity)
        report.update(
            status="collected_pending_independent_audit",
            python=sys.version,
            platform=platform.platform(),
            runtime_identity=identity,
            source_files=sum(r["retained"] for r in dependency_rows.values()),
            unverified=[
                "image identity requires external launcher binding",
                "CUDA execution and actual generated kernel IR/PTX",
                "Torch/CUDA shared-library transitive implementation review",
                "hardware instruction rounding and reduction order",
            ],
        )
        check()
    except BaseException as error:
        primary = error
        closing = True
        report.update(status="failed", error=repr(error))
        try:
            record("failure-override.json", report)
        except BaseException as secondary:
            note(error, secondary)
        raise
    finally:
        closing = True
        try:
            gc.collect()
            record("inventory.json", report)
            record("files.json", dict(files))
        except BaseException as secondary:
            if primary is not None:
                note(primary, secondary)
            else:
                try:
                    record("failure-override.json", {"status": "failed", "error": repr(secondary)})
                except BaseException as evidence_error:
                    note(secondary, evidence_error)
                raise
    return report

"""Read-only qualification worker; importing this module never allocates resources.

A reviewed transport supplies immutable source/asset pins and a committed output
volume. This worker does not grant baseline admission or load a target model.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import time
from pathlib import Path
from typing import Any, cast


def check(deadline: float) -> None:
    if not math.isfinite(deadline) or time.monotonic() >= deadline:
        raise TimeoutError("CPU qualification deadline exhausted")


def digest(path: Path, deadline: float) -> str:
    check(deadline)
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            value.update(block)
            check(deadline)
    check(deadline)
    return value.hexdigest()


def inventory(root: Path, deadline: float) -> dict[str, str]:
    if root.is_symlink() or not root.is_dir():
        raise ValueError("regular evidence directory required")
    result = {}
    for path in sorted(root.rglob("*")):
        check(deadline)
        if path.is_symlink():
            raise ValueError("evidence symlink forbidden")
        if path.is_file():
            result[str(path.relative_to(root))] = digest(path, deadline)
    return result


def write(path: Path, value: Any) -> None:
    with path.open("x") as stream:
        json.dump(value, stream, allow_nan=False, sort_keys=True)
        stream.flush()
        os.fsync(stream.fileno())


def load_baseline(root: Path) -> Any:
    spec = importlib.util.spec_from_file_location(
        "eagle3_qualification_source", root / "scripts/modal_eagle3_baseline.py"
    )
    if spec is None or spec.loader is None:
        raise ImportError("baseline source absent")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def qualify(
    root: Path,
    destination: Path,
    contract: dict[str, Any],
    *,
    expected_contract_sha256: str,
    volume: Any,
    started: float,
) -> dict[str, Any]:
    """Run in an owned CPU transport after its permanent admission claim."""
    deadline = started + 750
    check(deadline)
    encoded = json.dumps(contract, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    if hashlib.sha256(encoded).hexdigest() != expected_contract_sha256:
        raise ValueError("qualification contract differs")
    if contract["profile"] not in {"pranshu0319", "addyskmalhotra91", "suh110104"}:
        raise ValueError("qualification workspace differs")
    destination.mkdir(parents=True, exist_ok=False)
    try:
        write(destination / "contract.json", contract)
        expected_names = set(contract["baseline_source_files"]) | {
            "scripts/eagle3_cpu_qualification.py"
        }
        if "transport_sha256" in contract:
            expected_names.add("scripts/modal_eagle3_cpu_qualification.py")
            if (
                contract["source_files"].get("scripts/modal_eagle3_cpu_qualification.py")
                != contract["transport_sha256"]
            ):
                raise ValueError("transport source binding differs")
        if set(contract["source_files"]) != expected_names:
            raise ValueError("complete qualification source closure required")
        for name, expected in contract["source_files"].items():
            relative = Path(name)
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError("unsafe source name")
            path = root / relative
            if any(
                (root / Path(*relative.parts[:i])).is_symlink()
                for i in range(1, len(relative.parts) + 1)
            ) or not path.resolve().is_relative_to(root.resolve()):
                raise ValueError("unsafe source member")
            if digest(path, deadline) != expected:
                raise ValueError("qualification source differs: " + name)
            saved = destination / "source" / relative
            saved.parent.mkdir(parents=True, exist_ok=True)
            saved.write_bytes(path.read_bytes())
            if digest(saved, deadline) != expected:
                raise ValueError("archived qualification source differs")
        import sys

        sys.path.insert(0, str(root / "scripts"))
        baseline = load_baseline(root)

        if baseline.source_manifest(root, deadline) != contract["baseline_source_files"]:
            raise ValueError("baseline closure differs")
        if contract["image"] != baseline.IMAGE:
            raise ValueError("pinned image differs")
        runtime = baseline.runtime_module(root)
        runtime.ROOT = root
        runtime.preparation.ROOT = root
        package = importlib.util.find_spec("sglang")
        if package is None or package.origin is None:
            raise ValueError("engine package absent")
        runtime.guard_sources(Path(package.origin).parent, destination, deadline)
        assets = contract["assets"]
        if sum(len(assets[r]["files"]) for r in ("target", "draft")) != 20:
            raise ValueError("complete twenty-asset closure required")
        checkpoints = {}
        mount = Path("/models").resolve(strict=True)
        for role in ("target", "draft"):
            declared = Path(assets[role]["path"])
            relative = declared.relative_to("/models")
            path = mount / relative
            if ".." in relative.parts or any(
                (mount / Path(*relative.parts[:i])).is_symlink()
                for i in range(1, len(relative.parts) + 1)
            ):
                raise ValueError("snapshot symlink forbidden below mount")
            if {p.name for p in path.iterdir()} != set(assets[role]["files"]):
                raise ValueError("model asset closure differs")
            for name, pin in assets[role]["files"].items():
                member = path / name
                if (
                    member.is_symlink()
                    or member.stat().st_size != pin["bytes"]
                    or digest(member, deadline) != pin["sha256"]
                ):
                    raise ValueError("model asset bytes differ")
            checkpoints[role] = runtime.validate_checkpoint(path, role, destination, deadline)
        import torch

        draft = mount / Path(assets["draft"]["path"]).relative_to("/models")
        state = torch.load(
            draft / "pytorch_model.bin", map_location="cpu", weights_only=True, mmap=True
        )
        schema = runtime.validate_weight_schema(state, torch)
        del state
        check(deadline)
        result = {
            "status": "cpu_qualification_complete",
            "profile": contract["profile"],
            "contract_sha256": expected_contract_sha256,
            "checkpoints": checkpoints,
            "draft_weight_schema": schema,
            "gpu_allocated": False,
            "baseline_admission": False,
        }
        result = json.loads(json.dumps(result, allow_nan=False))
        for name, expected_source in contract["source_files"].items():
            if digest(root / name, deadline) != expected_source:
                raise ValueError("qualification source changed during execution")
        write(destination / "receipt.json", result)
        expected = inventory(destination, deadline)
        volume.commit()
        check(deadline)
        volume.reload()
        if inventory(destination, deadline) != expected:
            raise ValueError("committed qualification evidence differs")
        check(deadline)
        return cast(dict[str, Any], result)
    except BaseException as error:
        try:
            write(destination / "failure-override.json", {"status": "failed", "error": repr(error)})
            volume.commit()
        except BaseException as secondary:
            if hasattr(error, "add_note"):
                error.add_note("failure publication: " + repr(secondary))
        raise

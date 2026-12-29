"""Checksummed, atomic checkpoint transport for resumable local backups."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, TypedDict


class Shard(TypedDict):
    name: str
    bytes: int
    sha256: str


def shard_file(source: Path, destination: Path, chunk_bytes: int = 4_000_000) -> dict[str, Any]:
    if chunk_bytes <= 0:
        raise ValueError("positive chunk size required")
    destination.mkdir(parents=True, exist_ok=True)
    whole = hashlib.sha256()
    parts: list[Shard] = []
    with source.open("rb") as stream:
        while chunk := stream.read(chunk_bytes):
            name = f"part-{len(parts):04d}.bin"
            temporary = destination / (name + ".partial")
            temporary.write_bytes(chunk)
            os.replace(temporary, destination / name)
            whole.update(chunk)
            parts.append(
                {"name": name, "bytes": len(chunk), "sha256": hashlib.sha256(chunk).hexdigest()}
            )
    manifest = {
        "name": source.name,
        "bytes": sum(p["bytes"] for p in parts),
        "sha256": whole.hexdigest(),
        "parts": parts,
    }
    temporary = destination / "manifest.json.partial"
    temporary.write_text(json.dumps(manifest, indent=2) + "\n")
    os.replace(temporary, destination / "manifest.json")
    return manifest


def reassemble(directory: Path, destination: Path) -> None:
    manifest = json.loads((directory / "manifest.json").read_text())
    temporary = destination.with_name(destination.name + ".partial")
    whole = hashlib.sha256()
    total = 0
    with temporary.open("wb") as output:
        for part in manifest["parts"]:
            if Path(part["name"]).name != part["name"]:
                raise ValueError("invalid shard name")
            chunk = (directory / part["name"]).read_bytes()
            if len(chunk) != part["bytes"] or hashlib.sha256(chunk).hexdigest() != part["sha256"]:
                raise ValueError("checkpoint shard is incomplete or corrupt")
            output.write(chunk)
            whole.update(chunk)
            total += len(chunk)
        output.flush()
        os.fsync(output.fileno())
    if total != manifest["bytes"] or whole.hexdigest() != manifest["sha256"]:
        raise ValueError("assembled checkpoint hash differs")
    os.replace(temporary, destination)

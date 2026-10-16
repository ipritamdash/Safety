"""Cross-check a completed provider call against durable shard files.

The caller must obtain ``provider_result`` through an authenticated Modal
FunctionCall bound to the submitted app, workspace and call ID. This module
does not authenticate those IDs or infer success from an app disappearing.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .campaign import digest


def _read(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ValueError(f"missing remote evidence: {path.name}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"invalid remote evidence: {path.name}")
    return value


def verify_terminal_collection(
    *,
    provider_result: dict[str, Any],
    output_dir: Path,
    manifest_sha256: str,
    shard_id: int,
    attempt_id: str,
) -> dict[str, Any]:
    """Require provider result, no failure marker and a complete operation log.

    A worker may commit ``collection.json`` and then fail before returning.
    Failure evidence or an incomplete operation log takes precedence over the
    collection file. This check does not create an authenticated call receipt;
    it validates files against one the caller already retrieved from Modal.
    """
    if not isinstance(provider_result, dict):
        raise ValueError("missing authenticated provider result")
    if (output_dir / "attempt_failed.json").exists():
        raise ValueError("worker recorded terminal failure")
    start = _read(output_dir / "attempt_started.json")
    collection = _read(output_dir / "collection.json")
    expected_identity = {
        "manifest_sha256": manifest_sha256,
        "shard_id": shard_id,
        "attempt_id": attempt_id,
    }
    for document in (start, collection, provider_result):
        if any(document.get(key) != value for key, value in expected_identity.items()):
            raise ValueError("terminal evidence identity mismatch")
    if start.get("status") != "started":
        raise ValueError("missing started state")
    if collection.get("collection_complete") is not True:
        raise ValueError("worker collection is incomplete")
    if collection != provider_result:
        raise ValueError("saved collection differs from authenticated provider result")
    records = collection.get("records")
    if not isinstance(records, list) or collection.get("records_sha256") != digest(records):
        raise ValueError("saved records hash mismatch")

    started = sorted(output_dir.glob("operation-*-started.json"))
    returned = sorted(output_dir.glob("operation-*-returned.json"))
    if not started or len(started) != len(returned):
        raise ValueError("incomplete operation log")
    for first in started:
        number = first.name.split("-")[1]
        second = output_dir / f"operation-{number}-returned.json"
        left, right = _read(first), _read(second)
        if (
            left.get("status") != "started"
            or right.get("status") != "returned"
            or any(
                left.get(key) != right.get(key)
                for key in (*expected_identity, "operation", "row_id")
            )
        ):
            raise ValueError("operation reservation lacks matching return")
    row_files = sorted(output_dir.glob("row-*.json"))
    if not row_files:
        raise ValueError("no durable row checkpoints")
    checkpoint_records = []
    for row_file in row_files:
        row = _read(row_file)
        row_records = row.get("records")
        if (
            row.get("collection_complete") is not True
            or not isinstance(row_records, list)
            or row.get("records_sha256") != digest(row_records)
            or any(row.get(key) != value for key, value in expected_identity.items())
        ):
            raise ValueError("invalid durable row checkpoint")
        checkpoint_records.extend(row_records)
    if checkpoint_records != records:
        raise ValueError("durable rows differ from returned collection")
    return collection

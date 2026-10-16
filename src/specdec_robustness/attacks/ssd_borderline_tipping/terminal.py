"""Cross-check a completed provider call against durable shard files.

The caller must obtain ``provider_result`` through an authenticated Modal
FunctionCall bound to the submitted app, workspace and call ID. This module
does not authenticate those IDs or infer success from an app disappearing.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .campaign import CONDITIONS, digest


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
        if any(
            type(document.get(key)) is not type(value) or document.get(key) != value
            for key, value in expected_identity.items()
        ):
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

    row_files = sorted(output_dir.glob("row-*.json"))
    if not row_files:
        raise ValueError("no durable row checkpoints")
    if [p.name for p in row_files] != [f"row-{i:04d}.json" for i in range(len(row_files))]:
        raise ValueError("noncontiguous row checkpoints")
    checkpoint_records = []
    operations: list[tuple[str, str | None, Any]] = [
        ("verify_provenance", None, None),
        ("load_models", None, None),
    ]
    seen_rows = set()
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
        row_id = row.get("row_id")
        if not isinstance(row_id, str) or not row_id or row_id in seen_rows:
            raise ValueError("invalid or duplicate row checkpoint identity")
        seen_rows.add(row_id)
        if (
            len(row_records) != len(CONDITIONS)
            or any(not isinstance(record, dict) for record in row_records)
            or [record.get("condition") for record in row_records] != list(CONDITIONS)
            or any(
                record.get("row_id") != row_id
                or any(record.get(key) != value for key, value in expected_identity.items())
                for record in row_records
            )
        ):
            raise ValueError("row checkpoint does not contain the exact condition sequence")
        operations.append(("first_token", row_id, row_records))
        operations.extend(
            (condition, row_id, record)
            for condition, record in zip(CONDITIONS, row_records, strict=True)
        )
        checkpoint_records.extend(row_records)
    if checkpoint_records != records:
        raise ValueError("durable rows differ from returned collection")
    expected_files = {
        f"operation-{number:05d}-{state}.json"
        for number in range(len(operations))
        for state in ("started", "returned")
    }
    if {path.name for path in output_dir.glob("operation-*.json")} != expected_files:
        raise ValueError("operation log differs from exact contiguous sequence")
    for number, (name, row_id, checkpoint) in enumerate(operations):
        for state in ("started", "returned"):
            document = _read(output_dir / f"operation-{number:05d}-{state}.json")
            if (
                document.get("status") != state
                or document.get("operation") != name
                or document.get("row_id") != row_id
                or any(
                    type(document.get(key)) is not type(value) or document.get(key) != value
                    for key, value in expected_identity.items()
                )
            ):
                raise ValueError("operation identity or sequence mismatch")
            if state != "returned":
                continue
            result = document.get("result")
            if not isinstance(result, dict):
                raise ValueError("missing operation return evidence")
            if name == "first_token":
                if type(result.get("first_token_tipping")) is not bool or any(
                    record.get("first_token_evidence") != result
                    or record.get("first_token_tipping") != result["first_token_tipping"]
                    for record in checkpoint
                ):
                    raise ValueError("first-token return differs from checkpoint cohort")
            elif name in CONDITIONS:
                required = {"generated_text", "generated_token_ids", "termination_reason", "trace"}
                if not required <= set(result) or any(
                    checkpoint.get(key) != value for key, value in result.items()
                ):
                    raise ValueError("generation return differs from checkpoint evidence")
    return collection

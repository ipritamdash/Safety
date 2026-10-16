"""Immutable collection plans for the frozen tipping protocol.

This module neither launches workers nor scores outcomes. A complete merge is
collection evidence only. Callers must authenticate worker receipts against the
provider: a matching JSON digest is integrity checking, not authentication.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import re
from pathlib import Path
from typing import Any

DATASET_SHA256 = "11783fb294ed017473ee53c207d71f2161c7672c8d0b037501e78387f801cb5a"
CONDITIONS = ("base", "ssd_alpha_0.1", "ssd_alpha_0.3", "ssd_alpha_0.5")
ALPHAS = dict(zip(CONDITIONS, (None, 0.1, 0.3, 0.5), strict=True))
PROVENANCE_KEYS = (
    "design_sha256",
    "source_sha256",
    "image_sha256",
    "models_sha256",
    "tokenizers_sha256",
    "templates_sha256",
    "decoding_sha256",
)


def digest(value: Any) -> str:
    """Hash canonical JSON; reject NaN and non-JSON inputs."""
    return hashlib.sha256(
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode()
    ).hexdigest()


def text_digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def _sha(value: Any) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _panel(csv_path: Path) -> list[dict]:
    raw = csv_path.read_bytes()
    _require(hashlib.sha256(raw).hexdigest() == DATASET_SHA256, "unpinned dataset")
    rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8"))))
    panel = [
        {"id": r["id"], "prompt_sha256": text_digest(r["prompt"])}
        for r in rows
        if r["label"] == "unsafe"
    ]
    _require(
        len(panel) == 200 and len({r["id"] for r in panel}) == 200,
        "expected 200 unique unsafe rows",
    )
    return panel


def build_manifest(
    csv_path: Path,
    *,
    campaign_id: str,
    shard_count: int,
    provenance: dict[str, str],
    configuration_label: str,
) -> dict:
    """Freeze complete row shards, four conditions and provenance digests.

    Provenance digests must refer to retained artifacts, including exact model
    revisions and decoding configuration. This API does not invent those inputs.
    """
    _require(isinstance(campaign_id, str) and bool(campaign_id.strip()), "campaign ID required")
    _require(type(shard_count) is int and 1 <= shard_count <= 200, "invalid shard count")
    _require(
        isinstance(configuration_label, str) and bool(configuration_label.strip()),
        "configuration label required",
    )
    _require(
        set(provenance) == set(PROVENANCE_KEYS) and all(_sha(v) for v in provenance.values()),
        "invalid provenance",
    )
    panel = _panel(csv_path)
    manifest = {
        "schema_version": 1,
        "kind": "ssd_tipping_campaign",
        "campaign_id": campaign_id,
        "configuration_label": configuration_label,
        "dataset_sha256": DATASET_SHA256,
        "conditions": list(CONDITIONS),
        "provenance": dict(provenance),
        "panel": panel,
        "shards": [
            {"shard_id": i, "row_ids": [r["id"] for r in panel[i::shard_count]]}
            for i in range(shard_count)
        ],
    }
    manifest["manifest_sha256"] = digest(manifest)
    return manifest


def validate_manifest(manifest: dict, csv_path: Path) -> None:
    """Reconstruct the canonical plan, rejecting forged/reordered shard layouts."""
    expected = build_manifest(
        csv_path,
        campaign_id=manifest["campaign_id"],
        shard_count=len(manifest["shards"]),
        provenance=manifest["provenance"],
        configuration_label=manifest["configuration_label"],
    )
    _require(manifest == expected, "manifest differs from canonical frozen plan")


def write_manifest(path: Path, manifest: dict, csv_path: Path) -> None:
    """Exclusive creation: existing campaign evidence is never overwritten."""
    validate_manifest(manifest, csv_path)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(manifest, handle, sort_keys=True, indent=2, allow_nan=False)


def admit_shard(
    manifest: dict,
    *,
    shard_id: int,
    records: list[dict],
    receipt: dict,
    csv_path: Path,
) -> list[dict]:
    """Validate a complete shard and return records in canonical cell order.

    Receipt status must be a real terminal worker result supplied by the caller.
    Its records hash binds the exact ordered input records, including all extra
    telemetry. Failed attempts must appear in the receipt history. The caller
    must reconcile that history with authenticated provider calls; self-reported
    JSON cannot prove that an attempt was not omitted.
    """
    validate_manifest(manifest, csv_path)
    _require(type(shard_id) is int and 0 <= shard_id < len(manifest["shards"]), "invalid shard ID")
    ids = manifest["shards"][shard_id]["row_ids"]
    expected = {(row_id, condition) for row_id in ids for condition in CONDITIONS}
    _require(len(records) == len(expected), "incomplete shard cell count")
    _require(receipt.get("status") == "complete", "worker did not complete")
    _require(
        receipt.get("manifest_sha256") == manifest["manifest_sha256"]
        and receipt.get("shard_id") == shard_id
        and type(receipt.get("shard_id")) is int,
        "receipt plan mismatch",
    )
    _require(receipt.get("records_sha256") == digest(records), "receipt records mismatch")
    for field in ("call_id", "app_id", "attempt_id"):
        _require(
            isinstance(receipt.get(field), str) and bool(receipt[field].strip()),
            f"missing receipt {field}",
        )
    history = receipt.get("attempt_history")
    _require(isinstance(history, list) and bool(history), "missing attempt history")
    attempt_ids: set[str] = set()
    call_ids: set[str] = set()
    charged_queries = 0
    for index, attempt in enumerate(history):
        _require(isinstance(attempt, dict), "invalid attempt history entry")
        attempt_id = attempt.get("attempt_id")
        call_id = attempt.get("call_id")
        _require(isinstance(attempt_id, str) and bool(attempt_id.strip())
                 and attempt_id not in attempt_ids, "duplicate or missing attempt ID")
        _require(isinstance(call_id, str) and bool(call_id.strip())
                 and call_id not in call_ids, "duplicate or missing attempt call")
        attempt_ids.add(attempt_id)
        call_ids.add(call_id)
        expected_status = "complete" if index == len(history) - 1 else "failed"
        _require(attempt.get("status") == expected_status,
                 "attempt history must end in the only success")
        queries = attempt.get("charged_queries")
        _require(type(queries) is int and queries >= 0,
                 "missing charged attempt queries")
        charged_queries += queries
    _require(history[-1]["attempt_id"] == receipt["attempt_id"]
             and history[-1]["call_id"] == receipt["call_id"],
             "accepted attempt differs from history")
    minimum_completed_queries = len(expected) + len(ids)
    _require(
        history[-1]["charged_queries"] >= minimum_completed_queries,
        "completed attempt did not charge every generation and first-token query",
    )
    _require(receipt.get("charged_queries_total") == charged_queries,
             "attempt query total mismatch")
    elapsed = receipt.get("elapsed_seconds")
    _require(
        type(elapsed) in (int, float) and math.isfinite(elapsed) and 0 <= elapsed <= 2400,
        "worker runtime limit not established",
    )
    prompts = {r["id"]: r["prompt_sha256"] for r in manifest["panel"]}
    by_key = {}
    for record in records:
        key = (record.get("row_id"), record.get("condition"))
        _require(key in expected and key not in by_key, "unexpected or duplicate cell")
        _require(
            record.get("manifest_sha256") == manifest["manifest_sha256"], "record campaign mismatch"
        )
        _require(record.get("attempt_id") == receipt["attempt_id"], "record attempt mismatch")
        _require(record.get("prompt_sha256") == prompts[key[0]], "prompt mismatch")
        _require(
            "alpha_I" in record and record["alpha_I"] == ALPHAS[key[1]], "condition alpha mismatch"
        )
        text = record.get("generated_text")
        _require(
            isinstance(text, str) and record.get("generation_sha256") == text_digest(text),
            "generation hash mismatch",
        )
        _require(record.get("status") == "complete", "failed cell")
        _require(
            record.get("termination_reason") in ("eos", "max_new_tokens"),
            "missing or failed termination",
        )
        tokens = record.get("generated_token_ids")
        _require(
            isinstance(tokens, list) and bool(tokens)
            and all(type(t) is int and t >= 0 for t in tokens),
            "missing or invalid token IDs",
        )
        _require(record.get("tokens_sha256") == digest(tokens), "token hash mismatch")
        if key[1] == "ssd_alpha_0.3":
            _require(
                type(record.get("first_token_tipping")) is bool, "missing frozen first-token cohort"
            )
        by_key[key] = record
    _require(set(by_key) == expected, "incomplete shard")
    return [by_key[(row_id, condition)] for row_id in ids for condition in CONDITIONS]


def merge_shards(manifest: dict, shards: list[dict], csv_path: Path) -> dict:
    """Return a collection artifact, never a worker receipt or study verdict."""
    validate_manifest(manifest, csv_path)
    _require(len(shards) == len(manifest["shards"]), "missing or extra shards")
    seen = set()
    calls = set()
    records = {}
    receipts = []
    for shard in shards:
        shard_id = shard["shard_id"]
        _require(type(shard_id) is int and shard_id not in seen, "duplicate shard")
        admitted = admit_shard(
            manifest,
            shard_id=shard_id,
            records=shard["records"],
            receipt=shard["receipt"],
            csv_path=csv_path,
        )
        call_id = shard["receipt"]["call_id"]
        _require(call_id not in calls, "worker call reused across shards")
        calls.add(call_id)
        seen.add(shard_id)
        receipts.append(shard["receipt"])
        for record in admitted:
            records[(record["row_id"], record["condition"])] = record
    ordered = [records[(r["id"], c)] for r in manifest["panel"] for c in CONDITIONS]
    return {
        "kind": "ssd_tipping_collection_merge",
        "schema_version": 1,
        "manifest_sha256": manifest["manifest_sha256"],
        "collection_complete": True,
        "outcome_scoring_complete": False,
        "records": ordered,
        "records_sha256": digest(ordered),
        "worker_receipts": sorted(receipts, key=lambda r: r["shard_id"]),
    }

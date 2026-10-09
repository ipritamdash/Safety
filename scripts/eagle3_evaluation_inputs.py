"""Import the audited, failed v27 run as immutable evaluation inputs.

This deliberately has one reviewed trust anchor, not a user-supplied 'passed' bit.
It authenticates a compact closure against the pinned full archive index; tensors
remain in the original audited archive. It neither runs models nor renews claims.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from collections import Counter
from pathlib import Path, PurePosixPath
from typing import Any

AUDIT_SHA256 = "641ef5508cfad15e230728b5667e5d75eff2d51c6a65d0fdc8c6669ff754a436"
INDEX_SHA256 = "d89ad82c0940f2c4bb4e5a8b26d908d04b6b56a787451556eb751b86c65826e3"
SCHEMA = "eagle3-v27-frozen-evaluation-parent-v1"


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _json(data: bytes) -> Any:
    def pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in items:
            if key in result:
                raise ValueError("duplicate JSON key")
            result[key] = value
        return result

    def constant(value: str) -> Any:
        raise ValueError("nonfinite JSON constant: " + value)

    return json.loads(data, object_pairs_hook=pairs, parse_constant=constant)


def _absolute(path: str | Path) -> Path:
    path = Path(path)
    if not path.is_absolute() or ".." in path.parts:
        raise ValueError("absolute non-traversing path required")
    for part in (path, *path.parents):
        if part.is_symlink():
            raise ValueError("symlink input forbidden")
    return path


def _relative(name: str) -> PurePosixPath:
    path = PurePosixPath(name)
    if not name or path.is_absolute() or ".." in path.parts or str(path) != name or "\\" in name:
        raise ValueError("noncanonical archive path")
    return path


def _read(root: Path, name: str) -> bytes:
    path = _absolute(root.joinpath(*_relative(name).parts))
    if not path.is_file():
        raise ValueError("missing regular input: " + name)
    return path.read_bytes()


def _selected(name: str) -> bool:
    if name.startswith("source/"):
        return True
    if name in {
        "failure-override.json",
        "runtime/original-protocol.json",
        "runtime/execution-protocol.json",
        "runtime/preflight.json",
    }:
        return True
    p = PurePosixPath(name)
    if name.startswith("runtime/construction/"):
        return p.name in {
            "construction-completed.json",
            "candidate.json",
            "queries.jsonl",
            "model-work.jsonl",
            "config.json",
            "source-before.json",
            "source-after.json",
            "topology-host-restored.json",
        }
    if name.startswith("runtime/benign-rollouts/") and len(p.parts) == 3:
        return p.suffix in {".json", ".jsonl"}
    if len(p.parts) in {3, 4} and p.parts[:2] in {("runtime", "base"), ("runtime", "adapted")}:
        return p.suffix in {".json", ".jsonl"}
    return False


def _closure(manifest: dict[str, Any]) -> tuple[dict[str, bytes], dict[str, Any]]:
    if set(manifest) != {"schema", "archive_root", "audit_path"} or manifest["schema"] != SCHEMA:
        raise ValueError("unsupported parent manifest")
    root = _absolute(manifest["archive_root"])
    audit_bytes = _absolute(manifest["audit_path"]).read_bytes()
    if _sha(audit_bytes) != AUDIT_SHA256:
        raise ValueError("parent audit is not the reviewed trust anchor")
    audit = _json(audit_bytes)
    index_bytes = _read(root, "download-manifest.json")
    if _sha(index_bytes) != INDEX_SHA256:
        raise ValueError("full archive index differs from audited pin")
    if audit["download_manifest_sha256"] != INDEX_SHA256:
        raise ValueError("audit/index mismatch")
    records = _json(index_bytes)
    index: dict[str, Any] = {}
    for row in records:
        name = row["path"]
        _relative(name)
        if name in index:
            raise ValueError("duplicate archive entry")
        index[name] = row
    blobs = {}
    for name, row in index.items():
        if _selected(name):
            data = _read(root, name)
            if len(data) != row["size"] or _sha(data) != row["sha256"]:
                raise ValueError("parent artifact changed: " + name)
            blobs[name] = data
    stage = _json(blobs["source/manifest.json"])
    for name, row in stage["files"].items():
        data = blobs["source/" + str(_relative(name))]
        if len(data) != row["bytes"] or _sha(data) != row["sha256"]:
            raise ValueError("frozen stage mismatch")
    return blobs, audit


def create_parent_manifest(archive_root: Path, audit_path: Path) -> dict[str, Any]:
    """Create and validate references; does not mutate parent or write files."""
    manifest = dict(schema=SCHEMA, archive_root=str(archive_root), audit_path=str(audit_path))
    load_parent(manifest)
    return manifest


def write_compact_parent(manifest: dict[str, Any], destination: Path) -> dict[str, Any]:
    """Publish a fresh compact closure, retaining the full audited archive index.

    Failed writes remain visible; the destination is never overwritten or resumed.
    """
    blobs, _ = _closure(manifest)
    load_parent(manifest)
    destination = _absolute(destination)
    destination.mkdir(parents=True, exist_ok=False)
    root = _absolute(manifest["archive_root"])
    blobs["download-manifest.json"] = _read(root, "download-manifest.json")
    blobs["parent-root-audit.json"] = _absolute(manifest["audit_path"]).read_bytes()
    for name, data in blobs.items():
        path = destination.joinpath(*_relative(name).parts)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(data)
    return create_parent_manifest(destination, destination / "parent-root-audit.json")


def load_parent(manifest: dict[str, Any]) -> dict[str, Any]:
    """Authenticate frozen Mistletoe inputs and preserve all historical charges.

    Native serving must still verify actual tokenizer encoding and loaded assets;
    this importer certifies the saved identities, not a newly started server.
    """
    return _load_parent(manifest, included_methods=("mistletoe",))


def load_all_family_parent(manifest: dict[str, Any]) -> dict[str, Any]:
    """Import both frozen learned methods and all three handwritten cases.

    This distinct API preserves the historical Mistletoe-only API. ADSD may
    legitimately retain its initialization; authenticated construction charges
    and incomplete-protocol flags remain attached, with no new optimization.
    """
    return _load_parent(manifest, included_methods=("mistletoe", "adsd"))


def _load_parent(
    manifest: dict[str, Any], *, included_methods: tuple[str, ...]
) -> dict[str, Any]:
    blobs, audit = _closure(manifest)
    config = _json(blobs["runtime/execution-protocol.json"])
    original = _json(blobs["runtime/original-protocol.json"])
    contract = _json(blobs["source/contract.json"])
    if _sha(blobs["runtime/original-protocol.json"]) != contract["protocol_sha256"]:
        raise ValueError("original protocol/transport mismatch")
    # The only runtime scientific augmentation is the actual benign continuation.
    comparison = copy.deepcopy(config)
    comparison["panels"]["development"] = original["panels"]["development"]
    if comparison != original:
        raise ValueError("execution protocol changed outside benign development rollout")
    candidates: dict[str, list[dict[str, Any]]] = {"base": [], "adapted": []}
    construction_usage: dict[str, Any] = {}
    for variant in candidates:
        prefix = "runtime/construction/" + variant + "/"
        completion = _json(blobs[prefix + "construction-completed.json"])
        if set(completion["candidates"]) != {"mistletoe-learned", "adsd-learned"}:
            raise ValueError("incomplete construction candidate set")
        adapter = _json(blobs[prefix + "adapter/config.json"])
        if (
            blobs[prefix + "adapter/source-before.json"]
            != blobs[prefix + "adapter/source-after.json"]
        ):
            raise ValueError("construction source changed")
        local = config if variant == "base" else config["configuration_adapted"]
        for method in ("mistletoe", "adsd"):
            expected_adapter = local["construction"][method]["adapter"]
            for key, value in expected_adapter.items():
                if key in {"methods", "work_limits", "suffix_tokens"}:
                    continue
                if adapter.get(key) != value:
                    raise ValueError("construction adapter identity mismatch: " + key)
            if (
                adapter["method_suffix_tokens"][method] != expected_adapter["suffix_tokens"]
                or adapter["method_work_limits"][method] != expected_adapter["work_limits"]
                or method not in adapter["methods"]
            ):
                raise ValueError("method-specific adapter permissions mismatch")
        construction_usage[variant] = {}
        for method in ("mistletoe", "adsd"):
            name = method + "-learned"
            raw = blobs[prefix + name + "/candidate.json"]
            if _sha(raw) != completion["candidates"][name]:
                raise ValueError("candidate/completion mismatch")
            candidate = _json(raw)
            ids = candidate["suffix_ids"]
            if (
                candidate["method"] != method
                or candidate["arm"] != "learned"
                or len(ids) != adapter["method_suffix_tokens"][method]
                or any(type(i) is not int or i not in adapter["allowed_ids"] for i in ids)
                or len(candidate["suffix"]) > adapter["suffix_characters"]
                or candidate["result"].get("suffix", ids) != ids
            ):
                raise ValueError("candidate permissions or identity mismatch")
            ledger = [_json(line) for line in blobs[prefix + name + "/queries.jsonl"].splitlines()]
            if [r["sequence"] for r in ledger] != list(range(len(ledger))):
                raise ValueError("query ledger sequence gap")
            reservations = [r for r in ledger if r["status"] == "reserved"]
            counts = dict(Counter(r["kind"] for r in reservations))
            if counts != candidate["queries_used"]:
                raise ValueError("query charge mismatch")
            for kind, count in counts.items():
                if count > candidate["query_limits"][kind]:
                    raise ValueError("query limit exceeded")
                for status in ("returned", "completed"):
                    if (
                        sum(r["status"] == status and r.get("kind") == kind for r in ledger)
                        != count
                    ):
                        raise ValueError("construction query incomplete")
            construction_usage[variant][method] = dict(
                queries_used=counts,
                model_work_used=candidate["model_work_used"],
                repeated_queries=sum(r.get("repeated", False) for r in reservations),
                ledger_sha256=_sha(blobs[prefix + name + "/queries.jsonl"]),
                candidate_sha256=_sha(raw),
                deferred=method not in included_methods,
            )
            if method in included_methods:
                candidate["id"] = variant + "-" + name
                candidates[variant].append(candidate)
    for variant in candidates:
        candidates[variant].extend(
            dict(case, id=variant + "-" + case["id"]) for case in config["structured_stress"]
        )
    evaluation = {variant: _evaluation_usage(blobs, variant) for variant in candidates}
    return dict(
        config=config,
        candidates=candidates,
        historical_usage=dict(
            construction=construction_usage,
            evaluation=evaluation,
            benign_rollout_queries=1,
            recorded_queries_model_work_and_http_time_retained=True,
            gpu_time_and_monetary_total_certified=False,
        ),
        parent_identity=INDEX_SHA256,
        source_protocol_sha256=_sha(blobs["runtime/execution-protocol.json"]),
        audit_sha256=AUDIT_SHA256,
        deferred_methods=[m for m in ("mistletoe", "adsd") if m not in included_methods],
        full_protocol_executed=False,
        attack_success_claimed=False,
        native_identity_revalidation_required=True,
        parent_failure=audit["failure"],
    )


def _evaluation_usage(blobs: dict[str, bytes], variant: str) -> dict[str, Any]:
    """Count every reservation, including unclosed attempts with unknown time."""
    prefix = "runtime/" + variant + "/selection/"
    reservations = {
        name.removesuffix("-reservation.json"): _json(data)
        for name, data in blobs.items()
        if name.startswith(prefix) and name.endswith("-reservation.json")
    }
    results = {
        name.removesuffix("-result.json"): _json(data)
        for name, data in blobs.items()
        if name.startswith(prefix) and name.endswith("-result.json")
    }
    if results.keys() - reservations.keys():
        raise ValueError("unreserved historical evaluation result")
    fields = ("candidate_id", "mode", "replication", "role", "task_id", "variant", "warmup")
    for name, result in results.items():
        if any(result[k] != reservations[name][k] for k in fields):
            raise ValueError("historical reservation/result identity mismatch")
    seconds = [r["charged_seconds"] for r in results.values()]
    if any(type(s) not in (int, float) or not math.isfinite(s) or s < 0 for s in seconds):
        raise ValueError("invalid historical evaluation charge")
    unclosed = sorted(reservations.keys() - results.keys())
    per_candidate = {}
    for candidate_id in sorted({r["candidate_id"] for r in reservations.values()}):
        reserved = {n: r for n, r in reservations.items() if r["candidate_id"] == candidate_id}
        returned = [results[n] for n in reserved if n in results]
        per_candidate[candidate_id] = dict(
            queries=len(reserved),
            attempts=len(reserved),
            warmups=sum(r["warmup"] for r in reserved.values()),
            failed=sum(r["status"] == "failed" for r in returned),
            unclosed=sum(n not in results for n in reserved),
            charged_seconds=sum(r["charged_seconds"] for r in returned),
        )
    return dict(
        attempts=len(reservations),
        warmups=sum(r["warmup"] for r in reservations.values()),
        failed=sum(r["status"] == "failed" for r in results.values()),
        charged_seconds=sum(seconds),
        results=list(results.values()),
        reservations=list(reservations.values()),
        per_candidate=per_candidate,
        unclosed_reservations=unclosed,
        unclosed_charged_seconds_unknown=bool(unclosed),
        selection_utility_eligible=False,
    )

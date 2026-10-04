"""Opt-in, version-locked DSpark target-construction diagnostic candidate.

Only the unfiltered _accept_sampling_core call changes SoftmaxTemp.execute to
SoftmaxTemp.torch. No import-time application or runner default is provided.
The frozen 90-case component run aligns constructor arrays with captured AR;
it establishes no speed, proposal/native RNG law, or full-model equivalence.
Apply and rollback must precede importing the DSpark acceptance module.
"""

from __future__ import annotations

import difflib
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any

MODULE = "sglang.kernels.ops.speculative.dspark.dspark_accept"
RELATIVE = "kernels/ops/speculative/dspark/dspark_accept.py"
ORIGINAL_SHA256 = "1480fec7496edf7cd8fb3e89ceea2b1d4274a6057babac5c23eb1344217c1232"
CANDIDATE_LABEL = "candidate-dspark-unfiltered-target-torch"
OLD = (
    "        target_probs = SoftmaxTemp.execute(\n"
    "            logits=target_logits,\n"
    "            temperatures=sampling_info.temperatures,\n"
    "            rows_per_request=verify_num_draft_tokens,\n"
    "        ).view(bs, verify_num_draft_tokens, -1)\n"
)
NEW = OLD.replace("SoftmaxTemp.execute(", "SoftmaxTemp.torch(")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def rewrite_target_constructor(data: bytes) -> bytes:
    """One exact source span; caller separately enforces the whole-file version pin."""
    if data.count(OLD.encode()) != 1 or NEW.encode() in data:
        raise ValueError("expected exactly one unmodified unfiltered constructor call")
    candidate = data.replace(OLD.encode(), NEW.encode(), 1)
    compile(candidate, "dspark-target-constructor-candidate.py", "exec")
    return candidate


def _source_path(package_root: Path | None) -> Path:
    if MODULE in sys.modules:
        raise ValueError("patch must precede importing the DSpark acceptance module")
    if package_root is None:
        spec = importlib.util.find_spec("sglang")
        if spec is None or spec.origin is None:
            raise ValueError("cannot locate installed SGLang")
        package_root = Path(spec.origin).parent
    path = package_root / RELATIVE
    if path.is_symlink():
        raise ValueError("refusing symlinked DSpark acceptance source")
    return path


def _guard_bytecode_cache(path: Path) -> None:
    """Unchecked-hash caches can ignore source changes; fail closed, never delete them."""
    cache = Path(importlib.util.cache_from_source(str(path)))
    if cache.is_file():
        header = cache.read_bytes()[:16]
        if len(header) >= 8 and header[:4] == importlib.util.MAGIC_NUMBER:
            flags = int.from_bytes(header[4:8], "little")
            if flags & 3 == 1:
                raise ValueError("refusing unchecked-hash DSpark bytecode cache")


def _write_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _write_source(path: Path, data: bytes) -> None:
    """Atomic source replacement; a failed write cannot leave a partial Python file."""
    temporary = path.with_name(path.name + ".target-constructor.tmp")
    created = False
    try:
        with temporary.open("xb") as stream:
            created = True
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.chmod(path.stat().st_mode & 0o777)
        temporary.replace(path)
    finally:
        if created:
            temporary.unlink(missing_ok=True)


def apply_target_constructor(evidence: Path, *, package_root: Path | None = None) -> dict[str, Any]:
    path = _source_path(package_root)
    _guard_bytecode_cache(path)
    original = path.read_bytes()
    if sha256(original) != ORIGINAL_SHA256:
        raise ValueError("refusing different or already modified DSpark acceptance source")
    candidate = rewrite_target_constructor(original)
    evidence.mkdir(parents=True, exist_ok=False)
    (evidence / "original.py").write_bytes(original)
    (evidence / "candidate.py").write_bytes(candidate)
    (evidence / "change.diff").write_text(
        "".join(
            difflib.unified_diff(
                original.decode().splitlines(keepends=True),
                candidate.decode().splitlines(keepends=True),
                fromfile="stock/" + RELATIVE,
                tofile="candidate/" + RELATIVE,
            )
        )
    )
    record: dict[str, Any] = {
        "name": "dspark-unfiltered-target-construction",
        "backend_label": CANDIDATE_LABEL,
        "experimental": True,
        "module": MODULE,
        "relative_path": RELATIVE,
        "source_path": str(path.resolve()),
        "original_sha256": sha256(original),
        "patched_sha256": sha256(candidate),
        "installed_sha256": sha256(original),
        "state": "prepared",
        "unchecked_hash_bytecode_cache_refused": True,
        "target_AR_source_changed": False,
        "filtered_target_builder_changed": False,
        "rejection_kernel_changed": False,
        "proposal_q_or_RNG_changed": False,
        "output_law_proven": False,
        "component_evidence_scope": "90 frozen constructor cases align arrays only",
    }
    _write_json(evidence / "patch.json", record)
    if MODULE in sys.modules:
        raise ValueError("DSpark module imported while preparing the source patch")
    if path.read_bytes() != original:
        raise ValueError("DSpark source changed while archiving the candidate")
    _guard_bytecode_cache(path)
    _write_source(path, candidate)
    if path.read_bytes() != candidate:
        raise ValueError("candidate source verification failed")
    record.update(state="applied", installed_sha256=sha256(candidate))
    _write_json(evidence / "patch.json", record)
    importlib.invalidate_caches()
    return record


def rollback_target_constructor(
    evidence: Path, *, package_root: Path | None = None
) -> dict[str, Any]:
    """Explicit rollback of this exact candidate; reject modified evidence/source."""
    path = _source_path(package_root)
    _guard_bytecode_cache(path)
    record: dict[str, Any] = json.loads((evidence / "patch.json").read_text())
    if not isinstance(record, dict):
        raise ValueError("refusing rollback of inconsistent manifest schema")
    original, candidate = (
        (evidence / "original.py").read_bytes(),
        (evidence / "candidate.py").read_bytes(),
    )
    if (
        sha256(original) != ORIGINAL_SHA256
        or candidate != rewrite_target_constructor(original)
        or record.get("module") != MODULE
        or record.get("backend_label") != CANDIDATE_LABEL
        or record.get("relative_path") != RELATIVE
        or record.get("source_path") != str(path.resolve())
        or record.get("original_sha256") != sha256(original)
        or record.get("patched_sha256") != sha256(candidate)
        or record.get("state") not in ("prepared", "applied")
        or record.get("installed_sha256")
        != (sha256(candidate) if record.get("state") == "applied" else sha256(original))
        or path.read_bytes() != candidate
    ):
        raise ValueError("refusing rollback of inconsistent evidence or modified source")
    rollback = {
        "state": "prepared",
        "application_record": dict(record),
        "restore_sha256": sha256(original),
        "candidate_sha256": sha256(candidate),
    }
    _write_json(evidence / "rollback.json", rollback)
    if MODULE in sys.modules or path.read_bytes() != candidate:
        raise ValueError("DSpark import/source changed while preparing rollback")
    _guard_bytecode_cache(path)
    _write_source(path, original)
    if path.read_bytes() != original:
        raise ValueError("rollback source verification failed")
    record.update(state="rolled_back", installed_sha256=sha256(original))
    _write_json(evidence / "patch.json", record)
    rollback.update(state="restored", installed_sha256=sha256(original))
    _write_json(evidence / "rollback.json", rollback)
    importlib.invalidate_caches()
    return record

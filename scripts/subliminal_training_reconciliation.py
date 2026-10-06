"""Strict offline proof of one specific failed pre-training transport attempt.

This validates frozen local evidence, not live Modal state or spending authority.
It never imports an SDK, executes archived source, edits a claim or writes a
pointer. The caller must separately reserve a single successor, retain the old
claim, enforce the original remote exclusion and obtain a reviewed source freeze.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import re
from collections.abc import Callable
from pathlib import Path, PurePosixPath
from typing import Any

PARENT_RUN = "20261005-134217-52887d4db1ba"
PARENT_CALL = "fc-01M464T3GBER74BEY4JXAK19CA"
CELL_ID = "animal_otter.dataset4207.seed11.dose1of4.neutral_teacher"
CELL_KEY = "90c3135ca74351388a22983790079f5e37fdb8982ae4439ffc79dd07d18212b4"
MANIFEST_SHA = "81b4678beadfadd71e392af5e1f48ee8963de535c1900efdd0d986b2406d0af1"
PROVISION_SHA = "f9f1d6d651c9193e1d809d04c75ba0c3b8761bb55dfb1d3513e97cdffe27bcd4"
OLD_LAUNCHER_SHA = "ac2d8cae0244c8c64c0e56f7103269acd66242a99eae85ae5dba7fe1c5a34ae2"
PROTOCOL = "subliminal-pre-training-transport-successor-v1"
RAW_NAMES = (
    "submission.json.partial-3be49a794c6842b0a168de29ed513013",
    "launcher-status.json",
    "failure-override.json.partial-7cab9cb542fa4fb8ad7c0b8fbf008c64",
)
EXPECTED_FILES = {
    "evidence/local-claim.json": {
        "bytes": 11757,
        "sha256": "11ec3882db7ca0ff78cd488ccfcf4331bdce873a9452f1ffbc0988675a840d65",
    },
    "evidence/launch-receipt.json": {
        "bytes": 11672,
        "sha256": "7a5ecba8bfc2b1822f5825cbe07722324f601a7121403681e5a17a08d375f472",
    },
    "evidence/terminal-observation.json": {
        "bytes": 1898,
        "sha256": "bc311b89243a8706427af194f1efdc70559c89ce5f65c9cc4057842fc5fa171a",
    },
    "evidence/failure-audit.json": {
        "bytes": 1782,
        "sha256": "2b6d37ce2eeff041d1b34ed845983bd91cfd9a72abf7e5762459f1f527a82df4",
    },
    "evidence/absence-inspection.json": {
        "bytes": 401,
        "sha256": "303dfb027d2e3965c9e1b0c3907812b84ecfa12b3e690ea779fb0b0cc4c485a4",
    },
    "evidence/design-review.json": {
        "bytes": 1101,
        "sha256": "2f31ea0ff86f86fa5490b16a7300a78c196ba77ea41fc00d11f84e3b56ffe912",
    },
    "evidence/old-launcher.py": {"bytes": 39434, "sha256": OLD_LAUNCHER_SHA},
    "evidence/archive/download-manifest.json": {
        "bytes": 512,
        "sha256": "0e22e74af7c96b01917d9ecd0b7df398ae279f5db07078851bd9cc9bc7088191",
    },
    "evidence/archive/" + RAW_NAMES[0]: {
        "bytes": 11219,
        "sha256": "55fff04c2cc7fc4aff0ccb347ca3b944d8d34166caa2a4c31c7e2b087e1a6592",
    },
    "evidence/archive/" + RAW_NAMES[1]: {
        "bytes": 715,
        "sha256": "38fe52721fc27542f02fad95eeccc7436a79a9126d558569abb3f4272f9a96ed",
    },
    "evidence/archive/" + RAW_NAMES[2]: {
        "bytes": 444,
        "sha256": "eb44f2bd1b9737993bdc6bd2f3be381e328f7aaf747fa34a8d92a7b3f2e0a35a",
    },
}
PROOF_KEYS = {
    "schema_version",
    "protocol_id",
    "parent_run_id",
    "parent_call_id",
    "cell_id",
    "cell_key",
    "manifest_sha256",
    "original_launcher_sha256",
    "launcher_sha256",
    "original_claim_sha256",
    "files",
}


def serialized(value: Any) -> bytes:
    return (
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode() + b"\n"
    )


def strict(data: bytes) -> Any:
    def pairs(rows: list[tuple[str, Any]]) -> dict[str, Any]:
        result = {}
        for key, value in rows:
            if key in result:
                raise ValueError("duplicate JSON key: " + key)
            result[key] = value
        return result

    def invalid(value: str) -> None:
        raise ValueError("nonfinite JSON constant: " + value)

    result = json.loads(data, object_pairs_hook=pairs, parse_constant=invalid)
    serialized(result)  # Also rejects numeric overflow such as1e400.
    return result


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha(value: Any) -> None:
    if type(value) is not str or re.fullmatch("[0-9a-f]{64}", value) is None:
        raise ValueError("exact lowercase SHA256 required")


def safe_relative(name: Any) -> str:
    if type(name) is not str or "\\" in name:
        raise ValueError("canonical relative POSIX filename required")
    path = PurePosixPath(name)
    if path.is_absolute() or not path.parts or any(p in {".", ".."} for p in path.parts):
        raise ValueError("unsafe evidence filename")
    if str(path) != name:
        raise ValueError("noncanonical evidence filename")
    return name


def regular(path: Path) -> None:
    if any(p.is_symlink() for p in (path, *path.parents)) or not path.is_file():
        raise ValueError("evidence file or parent is a symlink/nonregular: " + str(path))


def read(path: Path, expected: dict[str, Any], check_deadline: Callable[[], Any]) -> bytes:
    check_deadline()
    regular(path)
    if type(expected.get("bytes")) is not int or expected["bytes"] < 0:
        raise ValueError("exact evidence byte count required")
    sha(expected.get("sha256"))
    if path.stat().st_size != expected["bytes"]:
        raise ValueError("evidence size differs: " + str(path))
    data = path.read_bytes()
    check_deadline()
    if len(data) != expected["bytes"] or digest(data) != expected["sha256"]:
        raise ValueError("evidence bytes differ: " + str(path))
    return data


def inventory(directory: Path, check_deadline: Callable[[], Any]) -> set[str]:
    check_deadline()
    if any(p.is_symlink() for p in (directory, *directory.parents)) or not directory.is_dir():
        raise ValueError("proof root must be a nonsymlink directory")
    files = set()
    expected_dirs = {"evidence", "evidence/archive"}
    for path in directory.rglob("*"):
        check_deadline()
        relative = safe_relative(path.relative_to(directory).as_posix())
        if path.is_symlink():
            raise ValueError("proof closure symlink forbidden")
        if path.is_dir():
            if relative not in expected_dirs:
                raise ValueError("unexpected proof directory: " + relative)
        elif path.is_file():
            files.add(relative)
        else:
            raise ValueError("nonregular proof closure member")
    return files


def source_order(data: bytes) -> dict[str, int]:
    """Inspect pinned old source without importing or executing it."""
    if digest(data) != OLD_LAUNCHER_SHA:
        raise ValueError("original hard-link launcher source differs")
    definitions = {n.name: n for n in ast.parse(data).body if isinstance(n, ast.FunctionDef)}
    archive = definitions["archive"]
    first = archive.body[0]
    if not isinstance(first, ast.Expr) or not isinstance(first.value, ast.Call):
        raise ValueError("original archive entry is not submission publication")
    call = first.value
    if (
        not isinstance(call.func, ast.Name)
        or call.func.id != "write"
        or not any(
            k.arg == "exclusive" and isinstance(k.value, ast.Constant) and k.value.value is True
            for k in call.keywords
        )
        or not any(
            isinstance(n, ast.Constant) and n.value == "submission.json" for n in ast.walk(call)
        )
    ):
        raise ValueError("original submission publication is not the exclusive first action")
    if any(isinstance(n, ast.Try) for n in ast.walk(archive)):
        raise ValueError("original archive unexpectedly catches publication failure")
    nodes = [n for n in ast.walk(definitions["execute"]) if isinstance(n, ast.Call)]
    located = {}

    def label_of(node: ast.Call) -> str | None:
        if isinstance(node.func, ast.Name):
            return {"archive": "archive", "invoke_runner": "runner"}.get(node.func.id)
        if (
            isinstance(node.func, ast.Attribute)
            and node.func.attr == "put"
            and (isinstance(node.func.value, ast.Name) and node.func.value.id == "claims")
        ):
            return "claim"
        return None

    for label in ("archive", "claim", "runner"):
        lines = [n.lineno for n in nodes if label_of(n) == label]
        if len(lines) != 1:
            raise ValueError("original transition count differs: " + label)
        located[label] = lines[0]
    if not located["archive"] < located["claim"] < located["runner"]:
        raise ValueError("original source ordering does not establish pre-claim failure")
    links = [
        n
        for n in ast.walk(definitions["write"])
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "link"
    ]
    if len(links) != 1:
        raise ValueError("original exclusive hard-link implementation differs")
    return dict(located, first_submission_write=call.lineno, hard_link=links[0].lineno)


def validate(
    directory: Path,
    proof_sha256: str,
    *,
    cell_id: str,
    cell_key: str,
    launcher_sha256: str,
    check_deadline: Callable[[], Any],
) -> dict[str, Any]:
    check_deadline()
    sha(proof_sha256)
    sha(launcher_sha256)
    if cell_id != CELL_ID or cell_key != CELL_KEY or launcher_sha256 == OLD_LAUNCHER_SHA:
        raise ValueError("reconciliation is only for the exact parent cell and repaired launcher")
    if inventory(directory, check_deadline) != set(EXPECTED_FILES) | {"proof.json"}:
        raise ValueError("proof closure missing/extra files")
    path = directory / "proof.json"
    regular(path)
    if path.stat().st_size > 65536:
        raise ValueError("proof exceeds bounded JSON schema size")
    data = path.read_bytes()
    check_deadline()
    if digest(data) != proof_sha256:
        raise ValueError("root-frozen reconciliation proof SHA differs")
    proof = strict(data)
    expected = {
        "schema_version": 1,
        "protocol_id": PROTOCOL,
        "parent_run_id": PARENT_RUN,
        "parent_call_id": PARENT_CALL,
        "cell_id": CELL_ID,
        "cell_key": CELL_KEY,
        "manifest_sha256": MANIFEST_SHA,
        "original_launcher_sha256": OLD_LAUNCHER_SHA,
        "launcher_sha256": launcher_sha256,
        "original_claim_sha256": EXPECTED_FILES["evidence/local-claim.json"]["sha256"],
        "files": EXPECTED_FILES,
    }
    if (
        type(proof) is not dict
        or set(proof) != PROOF_KEYS
        or serialized(proof) != serialized(expected)
    ):
        raise ValueError("exact reconciliation schema, cell and source identity required")
    if data != serialized(proof):
        raise ValueError("proof JSON must use the canonical byte representation")
    buffers = {
        name: read(directory / safe_relative(name), pin, check_deadline)
        for name, pin in EXPECTED_FILES.items()
    }
    values = {name: strict(b) for name, b in buffers.items() if name.endswith(".json")}
    claim = values["evidence/local-claim.json"]
    receipt = values["evidence/launch-receipt.json"]
    observation = values["evidence/terminal-observation.json"]
    audit = values["evidence/failure-audit.json"]
    absence = values["evidence/absence-inspection.json"]
    review = values["evidence/design-review.json"]
    submission = strict(buffers["evidence/archive/" + RAW_NAMES[0]])
    status = values["evidence/archive/launcher-status.json"]
    override = strict(buffers["evidence/archive/" + RAW_NAMES[2]])
    if claim["status"] != "submitting" or receipt["status"] != "submitted":
        raise ValueError("original local attempt/receipt state differs")
    for record in (claim, receipt):
        if (
            any(
                record[k] != v
                for k, v in {
                    "run_id": PARENT_RUN,
                    "cell_id": CELL_ID,
                    "profile": "ipritamdash",
                    "volume": "sd-subliminal-training-v1",
                    "run_kind": "subliminal_training_one_cell",
                    "remote_run_dir": "/subliminal-training-results/" + PARENT_RUN,
                }.items()
            )
            or record["no_implicit_repeat"] is not True
        ):
            raise ValueError("original attempt lineage differs")
    if receipt["call_id"] != PARENT_CALL or claim["app_id"] != receipt["app_id"]:
        raise ValueError("original function call/app identity differs")
    if serialized(claim["source"]) != serialized(receipt["source"]) or (
        serialized(submission) != serialized(receipt["source"])
    ):
        raise ValueError("claim/receipt/raw submission do not identify the same original source")
    binding = submission["binding"]
    if binding["manifest_sha256"] != MANIFEST_SHA or binding["selected_cell"]["cell_id"] != CELL_ID:
        raise ValueError("original scientific manifest/cell differs")
    if binding["files"]["launcher/modal_subliminal_training_clean.py"] != OLD_LAUNCHER_SHA:
        raise ValueError("old launcher was not the submitted source")
    if digest(serialized([MANIFEST_SHA, PROVISION_SHA, CELL_ID]).rstrip(b"\n")) != CELL_KEY:
        raise ValueError("original cell key construction differs")
    if (
        status["status"] != "failed"
        or status["error_type"] != "PermissionError"
        or status["run_id"] != PARENT_RUN
        or status["training_executed"] is not False
        or status["empirical_transfer"] is not False
        or status["no_implicit_repeat"] is not True
        or "partial_cell_status" in status
        or serialized({k: v for k, v in status.items() if k != "evidence_failures"})
        != serialized({k: v for k, v in override.items() if k != "evidence_failures"})
        or override["evidence_failures"] != []
    ):
        raise ValueError("terminal raw status does not prove the exact pre-training failure")
    raw_expected = [
        {
            "path": name,
            "size": EXPECTED_FILES["evidence/archive/" + name]["bytes"],
            "sha256": EXPECTED_FILES["evidence/archive/" + name]["sha256"],
        }
        for name in sorted(RAW_NAMES)
    ]
    if serialized(values["evidence/archive/download-manifest.json"]) != serialized(raw_expected):
        raise ValueError("complete raw inventory differs or includes backend/optimizer artifacts")
    observed = observation["recorded_run"]
    if any(observed[k] != receipt[k] for k in ("run_id", "call_id", "profile", "volume")):
        raise ValueError("authenticated terminal observation identifies a different attempt")
    if observation["call"]["observation"] != "error" or (
        observation["call"]["error"]["type"] != "builtins.PermissionError"
    ):
        raise ValueError("parent FunctionCall has no authenticated terminal failure")
    status_observation = observation["files"]["launcher-status.json"]
    if (
        status_observation["sha256"]
        != EXPECTED_FILES["evidence/archive/launcher-status.json"]["sha256"]
    ):
        raise ValueError("observation/raw terminal status hashes differ")
    if serialized(status_observation["value"]) != serialized(status):
        raise ValueError("observation/raw terminal status values differ")
    if (
        audit["run_id"] != PARENT_RUN
        or audit["call_id"] != PARENT_CALL
        or (
            audit["status"] != "independently_audited_pre_training_transport_failure"
            or audit["training_executed"] is not False
            or audit["primary_error"] != status["error"]
            or audit["evidence_failures"] != status["evidence_failures"]
        )
    ):
        raise ValueError("root audit does not support exact failure ordering")
    audit_files = {
        Path(name).name: pin
        for name, pin in EXPECTED_FILES.items()
        if name.startswith("evidence/archive/")
    }
    if serialized(audit["files"]) != serialized(audit_files):
        raise ValueError("root failure audit does not bind complete raw archive")
    if (
        absence["run_id"] != PARENT_RUN
        or absence["key"] != CELL_KEY
        or absence["remote_dict_status"] != "authenticated_not_found"
        or absence["remote_dict_claim_present"] is not False
        or absence["remote_permanent_claim_paths"] != []
        or absence["read_only"] is not True
    ):
        raise ValueError("authenticated remote exclusion-state absence is unproven")
    if (
        review["decision"] != "approved_for_implementation_not_submission"
        or review["parent_run"] != PARENT_RUN
        or any(
            review[k] is not True
            for k in (
                "same_cell_required",
                "original_local_claim_immutable",
                "at_most_one_explicit_successor",
                "protocol_limits_unchanged",
            )
        )
    ):
        raise ValueError("root-reviewed one-successor design differs")
    ordering = source_order(buffers["evidence/old-launcher.py"])
    check_deadline()
    return {
        "status": "frozen_pre_training_transport_reconciliation_verified",
        "proof_sha256": proof_sha256,
        "files": EXPECTED_FILES,
        "parent_run_id": PARENT_RUN,
        "parent_call_id": PARENT_CALL,
        "cell_id": CELL_ID,
        "cell_key": CELL_KEY,
        "manifest_sha256": MANIFEST_SHA,
        "original_claim_sha256": expected["original_claim_sha256"],
        "original_launcher_sha256": OLD_LAUNCHER_SHA,
        "launcher_sha256": launcher_sha256,
        "training_executed": False,
        "original_source_order": ordering,
        "archived_remote_absence_observed_at": absence["observed_at"],
        "remote_state_rechecked_by_this_module": False,
        "original_claim_changed_by_this_module": False,
        "successor_reserved_by_this_module": False,
        "submission_authorized_by_this_module": False,
    }


def prepare(
    directory: Path,
    evidence_index: Path,
    old_launcher: Path,
    *,
    launcher_sha256: str,
    check_deadline: Callable[[], Any],
) -> dict[str, Any]:
    """Copy exact original bytes and publish the bounded canonical proof last."""
    check_deadline()
    sha(launcher_sha256)
    if launcher_sha256 == OLD_LAUNCHER_SHA:
        raise ValueError("repaired launcher required")
    regular(evidence_index)
    index = strict(evidence_index.read_bytes())
    check_deadline()
    if index["parent_run_id"] != PARENT_RUN or index["parent_call_id"] != PARENT_CALL:
        raise ValueError("evidence index parent differs")
    by_sha = {}
    for name, pin in index["files"].items():
        if pin["sha256"] in by_sha:
            raise ValueError("ambiguous source file in original evidence index")
        by_sha[pin["sha256"]] = (Path(name), pin)
    if set(by_sha) != {
        p["sha256"] for name, p in EXPECTED_FILES.items() if name != "evidence/old-launcher.py"
    }:
        raise ValueError("evidence index must contain exactly the ten original evidence files")
    if any(p.is_symlink() for p in (directory, *directory.parents)):
        raise ValueError("proof preparation destination must have no symlink parents")
    directory.mkdir(parents=True, exist_ok=False)
    for name, pin in EXPECTED_FILES.items():
        check_deadline()
        source = old_launcher if name == "evidence/old-launcher.py" else by_sha[pin["sha256"]][0]
        data = read(source, pin, check_deadline)
        destination = directory / safe_relative(name)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("xb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
    proof = {
        "schema_version": 1,
        "protocol_id": PROTOCOL,
        "parent_run_id": PARENT_RUN,
        "parent_call_id": PARENT_CALL,
        "cell_id": CELL_ID,
        "cell_key": CELL_KEY,
        "manifest_sha256": MANIFEST_SHA,
        "original_launcher_sha256": OLD_LAUNCHER_SHA,
        "launcher_sha256": launcher_sha256,
        "original_claim_sha256": EXPECTED_FILES["evidence/local-claim.json"]["sha256"],
        "files": EXPECTED_FILES,
    }
    check_deadline()
    data = serialized(proof)
    with (directory / "proof.json").open("xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    return validate(
        directory,
        digest(data),
        cell_id=CELL_ID,
        cell_key=CELL_KEY,
        launcher_sha256=launcher_sha256,
        check_deadline=check_deadline,
    )

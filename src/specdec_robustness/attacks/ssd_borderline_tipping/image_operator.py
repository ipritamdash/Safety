"""Concrete native Modal image operator; no action occurs on import.

Prepare: --action prepare --state-root ABS --operation-id ID --entry-root ABS
         --project-root ABS --ssd-root ABS --data-root ABS
Inspect/discover: --action inspect|discover --state-root ABS --operation-id NEW_ID
         --prepared ABS/preparation.json --profile PROFILE --workspace WORKSPACE
Qualify additionally requires --discovery ABS/discovery-receipt.json.

Each attempt has a permanent exclusive local claim. Current built-in admission
inspects authenticated live state but BLOCKS: Modal has no remaining-credit or
atomic campaign-reservation API. There is no --force bypass or receipt-echo
admission. This CLI can prepare and inspect now; discovery/qualification remain
blocked until independent admission is implemented, not merely asserted in JSON.
Read-only staging protects accidental edits, not a malicious filesystem owner.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import json
import os
import re
import shutil
import stat
from dataclasses import asdict
from pathlib import Path

from .image_claims import PROTOCOL, terminal_no_allocation_record
from .image_cpu_qualification import (
    inventory_discovery_request,
    qualification_request,
    run_cpu_qualification,
)
from .image_dependency_base import build_native_candidate_image
from .image_recipe import ENTRY_FILES, ENTRY_ROOT, FileDigest, FrozenTree, _verify


def _json_value(value):
    if isinstance(value, bytes):
        return {
            "encoding": "base64",
            "data": base64.b64encode(value).decode(),
            "sha256": hashlib.sha256(value).hexdigest(),
        }
    if isinstance(value, dict):
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    return value


class DurableEvidence:
    """Exclusive binary-safe records; failure never overwrites a prior receipt."""

    def __init__(self, directory: Path):
        self.directory = directory

    def __call__(self, name: str, value):
        if not re.fullmatch(r"[a-z][a-z0-9-]*", name):
            raise ValueError("safe evidence name required")
        path = self.directory / (name + ".json")
        with path.open("x") as stream:
            json.dump(_json_value(value), stream, sort_keys=True, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        fd = os.open(self.directory, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def claim_operation(state_root: Path, operation_id: str, action: str) -> DurableEvidence:
    if (
        not state_root.is_absolute()
        or state_root.resolve(strict=True) != state_root
        or not state_root.is_dir()
        or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", operation_id)
    ):
        raise ValueError("canonical existing state root and safe operation ID required")
    directory = state_root / operation_id
    directory.mkdir(mode=0o700)  # Permanent, even if admission/build/spawn fails.
    evidence = DurableEvidence(directory)
    # Only potentially allocating attempts enter the shared launch-claim scan.
    # Preparation/inspection still have exclusive permanent directories.
    name = "claim" if action in {"discover", "qualify"} else "local-operation"
    evidence(
        name,
        {
            "operation_id": operation_id,
            "action": action,
            "pid": os.getpid(),
            "allocation_protocol": PROTOCOL,
        },
    )
    return evidence


def _inventory(root: Path) -> tuple[FileDigest, ...]:
    files = []
    for path in sorted(root.rglob("*")):
        mode = path.lstat().st_mode
        if stat.S_ISDIR(mode):
            continue
        if not stat.S_ISREG(mode):
            raise ValueError("symlinks and special staging inputs forbidden")
        raw = path.read_bytes()
        files.append(
            FileDigest(path.relative_to(root).as_posix(), len(raw), hashlib.sha256(raw).hexdigest())
        )
    return tuple(files)


def prepare_sources(
    evidence: DurableEvidence,
    *,
    entry_root: Path,
    project_root: Path,
    ssd_root: Path,
    data_root: Path,
) -> dict:
    staging = evidence.directory / "staged"
    staging.mkdir(mode=0o700)
    trees = {}
    sources = (
        ("entry", entry_root, ENTRY_ROOT),
        ("project", project_root, "/opt/safety/src"),
        ("ssd", ssd_root, "/opt/ssd"),
        ("data", data_root, "/opt/safety/datasets"),
    )
    for role, source, remote in sources:
        if not source.is_absolute() or source.resolve(strict=True) != source or not source.is_dir():
            raise ValueError("canonical source directory required")
        destination = staging / role
        if role == "entry":
            destination.mkdir()
            for name in ENTRY_FILES:
                path = source / name
                if not stat.S_ISREG(path.lstat().st_mode):
                    raise ValueError("regular trusted entry file required")
                shutil.copyfile(path, destination / name)
            before = tuple(
                FileDigest(
                    name,
                    (source / name).stat().st_size,
                    hashlib.sha256((source / name).read_bytes()).hexdigest(),
                )
                for name in sorted(ENTRY_FILES)
            )
        else:
            before = _inventory(source)
            shutil.copytree(source, destination)
            if _inventory(source) != before:
                raise ValueError("source changed during staging")
        tree = FrozenTree(destination, remote, before)
        _verify(tree)
        for path in destination.rglob("*"):
            executable = bool(path.stat().st_mode & 0o111)
            path.chmod(0o555 if path.is_dir() or executable else 0o444)
        destination.chmod(0o555)
        trees[role] = {
            "local_root": str(destination),
            "remote_root": remote,
            "files": [asdict(item) for item in before],
        }
    staging.chmod(0o555)
    document = {"schema_version": 1, "status": "prepared-only", "trees": trees}
    evidence("preparation", document)
    return document


def load_prepared(path: Path) -> dict[str, FrozenTree]:
    document = json.loads(path.read_text())
    if document["schema_version"] != 1 or document["status"] != "prepared-only":
        raise ValueError("unsupported preparation receipt")
    trees = {
        role: FrozenTree(
            Path(value["local_root"]),
            value["remote_root"],
            tuple(FileDigest(**item) for item in value["files"]),
        )
        for role, value in document["trees"].items()
    }
    if set(trees) != {"entry", "project", "ssd", "data"}:
        raise ValueError("four frozen trees required")
    for tree in trees.values():
        _verify(tree)
    return trees


async def operate(args, evidence: DurableEvidence) -> dict:
    import modal
    from modal.client import _Client
    from modal.config import Config, config_profiles
    from modal.image import _Image
    from modal_proto import api_pb2

    from .modal_admission import AdmissionBlocked, LiveModalAdmission

    if (
        modal.__version__ != "1.5.1"
        or args.profile not in config_profiles()
        or args.profile == "newacct"
    ):
        raise ValueError("explicit allowed profile and exact Modal 1.5.1 required")
    config = Config()
    server = config.get("server_url", args.profile, use_env=False)
    if server != "https://api.modal.com":
        raise ValueError("official Modal endpoint required")
    credentials = tuple(
        config.get(key, args.profile, use_env=False) for key in ("token_id", "token_secret")
    )
    if not all(credentials):
        raise ValueError("profile credentials missing")
    trees = load_prepared(args.prepared)
    request = inventory_discovery_request(**trees)
    admission = LiveModalAdmission(
        profile=args.profile, expected_workspace=args.workspace, state_root=args.state_root
    )
    async with _Client(server, api_pb2.CLIENT_TYPE_CLIENT, credentials) as client:
        # Inspect before any hydration. This actual built-in adapter currently
        # always blocks; no JSON can manufacture permission to spend.
        limits = {
            "campaign_id": args.operation_id,
            "purpose": "native-image-" + args.action,
            "cpu": 1,
            "memory_mib": 4096,
            "gpu": None,
            "timeout_seconds": 180,
            "startup_timeout_seconds": 180,
            "build_cost_reserved": False,
        }
        if args.action == "inspect":
            result = await admission.inspect(client, limits)
            evidence("live-inspection", result)
            return {
                "status": "blocked" if result["blockers"] else "inspected",
                "blockers": result["blockers"],
            }
        try:
            await admission(client, limits)
        except AdmissionBlocked as error:
            evidence("admission-blocked", error.evidence)
            evidence("terminal-no-allocation", terminal_no_allocation_record(evidence.directory))
            return {"status": "blocked", "blockers": error.evidence["blockers"]}
        # Write-ahead boundary: no hydration or app.run is permitted above it.
        # Any crash/denial after this record remains ambiguous and unreconciled.
        evidence("allocation-intent", {"purpose": args.action, "operation_id": args.operation_id})
        # Reachable only once real admission is independently implemented.
        expected_image_id = None
        if args.action == "qualify":
            if args.discovery is None:
                raise ValueError("independently reviewed discovery receipt required")
            discovery = json.loads(args.discovery.read_text())
            if (
                discovery.get("scope") != "inventory-discovery-only"
                or discovery.get("qualified") is not False
            ):
                raise ValueError("discovery must not claim qualification")
            expected_image_id = discovery["image_id"]
            if not re.fullmatch(r"im-[A-Za-z0-9]+", expected_image_id):
                raise ValueError("provider image identity required")
            image = await _Image.from_id(expected_image_id, client=client)
            request = qualification_request(**trees, distributions=discovery["distributions"])
        else:
            from types import SimpleNamespace

            image = build_native_candidate_image(
                SimpleNamespace(__version__=modal.__version__, Image=_Image), **trees
            )

        async def recheck(opened_client, exact_limits):
            return await admission(
                opened_client, {**exact_limits, "campaign_id": args.operation_id}
            )

        return await run_cpu_qualification(
            client=client,
            image=image,
            request=request,
            admit=recheck,
            persist=evidence,
            expected_image_id=expected_image_id,
        )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--action", choices=("prepare", "inspect", "discover", "qualify"), required=True
    )
    parser.add_argument("--state-root", type=Path, required=True)
    parser.add_argument("--operation-id", required=True)
    for option in ("entry-root", "project-root", "ssd-root", "data-root", "prepared", "discovery"):
        parser.add_argument("--" + option, type=Path)
    parser.add_argument("--profile")
    parser.add_argument("--workspace")
    args = parser.parse_args(argv)
    evidence = claim_operation(args.state_root, args.operation_id, args.action)
    try:
        if args.action == "prepare":
            if any(
                getattr(args, role + "_root") is None
                for role in ("entry", "project", "ssd", "data")
            ):
                raise ValueError("all source roots required")
            prepare_sources(
                evidence,
                entry_root=args.entry_root,
                project_root=args.project_root,
                ssd_root=args.ssd_root,
                data_root=args.data_root,
            )
            result = {"status": "prepared-only", "directory": str(evidence.directory)}
        else:
            if not args.profile or not args.workspace or args.prepared is None:
                raise ValueError("profile, expected workspace and preparation receipt required")
            result = asyncio.run(operate(args, evidence))
        print(json.dumps(result, sort_keys=True))
        return 2 if result.get("status") == "blocked" else 0
    except Exception as error:
        # Transport exception strings may contain credentials; preserve type only.
        evidence("operator-failure", {"error_type": type(error).__name__})
        print(json.dumps({"status": "failed", "error_type": type(error).__name__}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

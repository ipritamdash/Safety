"""Exactly-once transport for the separately declared saved-candidate arithmetic pilot.

Never starts construction. Explicit immutable stage, current allocation evidence,
permanent claims and independent terminal/archive audit are required.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import modal_eagle3_native_prototype_v27 as transport
from eagle3_pilot_process import run_child

PROFILE = "suh110104"
REMOTE = Path("/opt/eagle3-reasoning-gym-pilot")
VOLUME = "sd-eagle3-reasoning-gym-pilot-v1"
CLAIM = "eagle3-suh-reasoning-gym-saved-base-v1"
RESOURCES = dict(work_seconds=1100, platform_seconds=1300, startup_seconds=120)
MAXIMUM_USD = 2.00
LIMIT_BYTES = 1024**3
CHILD = r"""
import pathlib,sys
root,output=pathlib.Path(sys.argv[1]),pathlib.Path(sys.argv[2])
sys.path[:0]=[str(root/'source/scripts'),str(root/'source/src')]
import native_evidence_budget as budget
budget.install_from_environment()
import eagle3_reasoning_gym_pilot as pilot
import modal_eagle3_native_prototype_v27 as io
expected_module = root/'source/scripts/eagle3_reasoning_gym_pilot.py'
if pathlib.Path(pilot.__file__).resolve() != expected_module.resolve():
    raise ImportError('pilot import escaped stage')
path=root/'protocol.json'
if pilot.sha(path)!=sys.argv[4]: raise ValueError('pilot protocol changed')
result=pilot.run(io.load(path.read_bytes()),output/'runtime',started=float(sys.argv[3]))
io.exclusive(output/'runner-return.json',io.canonical(result))
"""


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(stage: Path, digest: str) -> dict[str, Any]:
    if sha(stage / "manifest.json") != digest:
        raise ValueError("pilot manifest differs")
    manifest = transport.load((stage / "manifest.json").read_bytes())
    if (
        set(manifest) != {"schema", "files", "protocol_sha256"}
        or manifest["schema"] != "rg-pilot-stage-v1"
    ):
        raise ValueError("pilot stage schema differs")
    actual = transport.inventory(stage, time.monotonic() + 60)
    actual.pop("manifest.json")
    if actual != manifest["files"]:
        raise ValueError("complete pilot source/input inventory differs")
    if sha(stage / "bundle/protocol.json") != manifest["protocol_sha256"]:
        raise ValueError("pilot protocol differs")
    protocol = transport.load((stage / "bundle/protocol.json").read_bytes())
    if protocol["resources"] != {k: RESOURCES[k] for k in ("work_seconds", "platform_seconds")}:
        raise ValueError("pilot resource bindings differ")
    return manifest


def admit(review: dict[str, Any], manifest_sha: str, evidence: dict[str, bytes]) -> None:
    from decimal import Decimal

    expected = {
        "profile",
        "workspace",
        "checked_unix",
        "manifest_sha256",
        "allowance_usd",
        "reserved_total_before_usd",
        "maximum_usd",
        "cache_id",
        "evidence",
    }
    if set(review) != expected:
        raise ValueError("exact allocation schema required")
    if (
        review["profile"] != PROFILE
        or review["workspace"] != PROFILE
        or review["cache_id"] != transport.CACHE_ID
        or review["manifest_sha256"] != manifest_sha
        or not 0 <= time.time() - review["checked_unix"] <= 600
        or Decimal(str(review["allowance_usd"])) != Decimal(30)
        or Decimal(str(review["maximum_usd"])) != Decimal(str(MAXIMUM_USD))
        or not Decimal(0)
        <= Decimal(str(review["reserved_total_before_usd"]))
        <= Decimal(30) - Decimal(str(MAXIMUM_USD))
    ):
        raise ValueError("fresh qualified account and remaining allowance required")
    if set(evidence) != {
        "identity",
        "jobs",
        "billing",
        "calculation",
        "model_cache",
        "claims",
        "rates",
    }:
        raise ValueError("complete allocation evidence required")
    if review["evidence"] != {n: hashlib.sha256(v).hexdigest() for n, v in evidence.items()}:
        raise ValueError("allocation evidence differs")
    identity = transport.load(evidence["identity"])
    cache = transport.load(evidence["model_cache"])
    claims = transport.load(evidence["claims"])
    if (
        identity.get("authenticated_workspace") != PROFILE
        or identity.get("profile") != PROFILE
        or cache.get("object_id") != transport.CACHE_ID
        or claims.get("claim") != CLAIM
        or claims.get("local_occupied") is not False
        or claims.get("remote_occupied") is not False
    ):
        raise ValueError("authenticated identity/cache/free claim evidence differs")
    billing = json.loads(evidence["billing"])
    reported = sum((Decimal(row["cost"]) for row in billing), Decimal(0))
    calc = transport.load(evidence["calculation"])
    reserves = Decimal(str(calc["retained_reserves_usd"]))
    if not reported.is_finite() or not reserves.is_finite() or min(reported, reserves) < 0:
        raise ValueError("finite nonnegative actual usage/reserves required")
    if reported + reserves != Decimal(str(review["reserved_total_before_usd"])):
        raise ValueError("raw billing plus retained reserves differs")
    rates = transport.load(evidence["rates"])
    seconds = Decimal(RESOURCES["platform_seconds"] + RESOURCES["startup_seconds"] + 2)
    rate_values = [
        Decimal(str(rates[k]))
        for k in (
            "gpu_per_second",
            "cpu_per_core_second",
            "memory_per_GiB_second",
            "volume_per_GiB_month",
            "egress_per_GiB",
        )
    ]
    if any(not v.is_finite() or v < 0 for v in rate_values):
        raise ValueError("finite nonnegative rates required")
    gpu, cpu, memory, storage, egress = rate_values
    computed = seconds * (gpu + 4 * cpu + 64 * memory) + storage + egress
    if computed > Decimal(str(MAXIMUM_USD)) or computed != Decimal(str(calc["maximum_usd"])):
        raise ValueError("resource envelope exceeds admitted maximum or differs")
    jobs = json.loads(evidence["jobs"])
    if any(int(j["tasks"]) for j in jobs):
        raise ValueError("active account tasks prevent pilot submission")
    calc = transport.load(evidence["calculation"])
    if Decimal(str(calc["reserved_total_before_usd"])) != Decimal(
        str(review["reserved_total_before_usd"])
    ) or Decimal(str(calc["maximum_usd"])) > Decimal(str(MAXIMUM_USD)):
        raise ValueError("calculated resource envelope differs")


def run_worker(
    manifest_sha: str,
    run_id: str,
    review: dict[str, Any],
    evidence: dict[str, bytes],
    *,
    started: float,
) -> dict[str, Any]:
    if not math.isfinite(started) or started > time.monotonic():
        raise ValueError("original worker clock required")
    sdk = importlib.import_module("modal")
    volume = sdk.Volume.from_name(VOLUME, create_if_missing=False)
    output = Path("/evidence") / run_id
    if not run_id or Path(run_id).name != run_id:
        raise ValueError("invalid run id")
    output.mkdir(parents=True, exist_ok=False)
    result: dict[str, Any] = dict(
        run_id=run_id, full_protocol_executed=False, attack_success_claimed=False
    )
    primary: BaseException | None = None
    try:
        manifest = verify(REMOTE, manifest_sha)
        source = REMOTE / "bundle/source/scripts"
        for path in (
            Path(__file__),
            Path(transport.__file__),
            Path(sys.modules[run_child.__module__].__file__),
        ):
            expected = source / path.name
            if sha(path) != sha(expected):
                raise ValueError("executing transport source differs from frozen stage")
        admit(review, manifest_sha, evidence)
        if Path("/models").resolve(strict=True) != transport.CACHE_ROOT:
            raise ValueError("qualified readonly model volume mount differs")
        sys.path[:0] = [str(REMOTE / "bundle/source/scripts")]
        budget = importlib.import_module("native_evidence_budget")
        budget.install(output, LIMIT_BYTES)
        for name in ["manifest.json", *manifest["files"]]:
            transport.check(started + RESOURCES["work_seconds"])
            transport.exclusive(
                output / "source" / name, transport.regular(REMOTE, name).read_bytes()
            )
        transport.exclusive(output / "allocation.json", transport.canonical(review))
        for name, raw in evidence.items():
            transport.exclusive(output / "allocation-evidence" / (name + ".json"), raw)
        claim_raw = transport.canonical(dict(run_id=run_id, manifest_sha256=manifest_sha))
        claim_path = Path("/evidence/permanent-claims") / (CLAIM + ".json")
        transport.exclusive(claim_path, claim_raw)
        volume.commit()
        volume.reload()
        if claim_path.read_bytes() != claim_raw:
            raise ValueError("committed claim readback differs")
        transport.gpu_idle(output / "gpu-before", started + RESOURCES["work_seconds"])
        env = dict(transport.ENVIRONMENT)
        env["PYTHONPATH"] = (
            str(REMOTE / "bundle/source/scripts") + ":" + str(REMOTE / "bundle/source/src")
        )
        returned = run_child(
            REMOTE,
            output,
            started,
            execution=dict(
                resources=RESOURCES,
                environment=env,
                child=CHILD,
                protocol_sha=manifest["protocol_sha256"],
            ),
        )
        verify(REMOTE, manifest_sha)
        transport.exclusive(output / "transport-return.json", transport.canonical(returned))
        result["status"] = "returned_pending_independent_audit"
        transport.exclusive(output / "launcher-status.json", transport.canonical(result))
        transport.exclusive(output / "evidence-budget.json", transport.canonical(budget.snapshot()))
        files = transport.inventory(output, started + RESOURCES["platform_seconds"] - 5)
        raw = transport.canonical(files)
        transport.exclusive(output / "terminal-files.json", raw)
        volume.commit()
        volume.reload()
        transport.exact_files(
            output,
            dict(
                files,
                **{
                    "terminal-files.json": dict(
                        bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest()
                    )
                },
            ),
            started + RESOURCES["platform_seconds"] - 5,
        )
    except BaseException as error:
        primary = error
        transport.failure(
            output, result, error, volume, status_written=(output / "launcher-status.json").exists()
        )
        raise
    finally:
        try:
            volume.commit()
            if primary is None:
                transport.check(started + RESOURCES["platform_seconds"] - 5)
        except BaseException as secondary:
            if primary is not None:
                transport.note(primary, secondary)
            else:
                transport.failure(
                    output,
                    result,
                    secondary,
                    volume,
                    status_written=(output / "launcher-status.json").exists(),
                )
                raise
    return result


def worker(
    manifest_sha: str, run_id: str, review: dict[str, Any], evidence: dict[str, bytes]
) -> dict[str, Any]:
    started = time.monotonic()
    path = REMOTE / "bundle/source/scripts/modal_eagle3_reasoning_gym_pilot.py"
    # Bootstrap imports only the image-staged module; inventory is checked there.
    spec = importlib.util.spec_from_file_location("frozen_rg_pilot_transport", path)
    if spec is None or spec.loader is None:
        raise ImportError("frozen pilot transport unavailable")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.run_worker(manifest_sha, run_id, review, evidence, started=started)


def serialized_worker() -> Any:
    spec = importlib.util.spec_from_file_location("rg_pilot_serialized_bootstrap", Path(__file__))
    if spec is None or spec.loader is None:
        raise ImportError("pilot bootstrap unavailable")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.worker


def submit(
    stage: Path,
    manifest_sha: str,
    review: dict[str, Any],
    evidence: dict[str, bytes],
    operations: Path,
) -> dict[str, Any]:
    if os.environ.get("MODAL_PROFILE") != PROFILE:
        raise ValueError("explicit qualified profile required")
    verify(stage, manifest_sha)
    admit(review, manifest_sha, evidence)
    sdk = importlib.import_module("modal")
    if sdk.__version__ != "1.5.1":
        raise ValueError("reviewed Modal version required")
    run_id = time.strftime("%Y%m%d-%H%M%S", time.gmtime()) + "-" + manifest_sha[:12]
    record = dict(
        profile=PROFILE,
        run_id=run_id,
        claim=CLAIM,
        manifest_sha256=manifest_sha,
        maximum_cost_usd=MAXIMUM_USD,
        status="reserved_no_retry",
    )
    transport.exclusive(
        Path.home() / ".local/state/specdec-claims" / (CLAIM + ".json"),
        transport.canonical(record),
        durable=True,
    )
    transport.exclusive(operations / "reserved.json", transport.canonical(record), durable=True)
    try:
        cache = sdk.Volume.from_name(transport.CACHE, create_if_missing=False)
        cache.hydrate()
        if cache.object_id != transport.CACHE_ID:
            raise ValueError("model cache differs")
        claims = sdk.Dict.from_name(transport.CLAIMS, create_if_missing=False)
        if not claims.put(CLAIM, record, skip_if_exists=True):
            raise ValueError("permanent claim occupied")
        image = (
            sdk.Image.from_registry(transport.IMAGE)
            .entrypoint([])
            .env(
                dict(
                    transport.ENVIRONMENT,
                    PYTHONPATH=str(REMOTE / "bundle/source/scripts")
                    + ":"
                    + str(REMOTE / "bundle/source/src"),
                )
            )
        )
        image = image.add_local_dir(stage, str(REMOTE), copy=True)
        volume = sdk.Volume.from_name(VOLUME, create_if_missing=True)
        app = sdk.App("sd-eagle3-reasoning-gym-pilot-v1")
        function = app.function(
            image=image,
            gpu="H100!",
            cpu=(4, 4),
            memory=(65536, 65536),
            timeout=RESOURCES["platform_seconds"],
            startup_timeout=RESOURCES["startup_seconds"],
            scaledown_window=2,
            retries=0,
            max_containers=1,
            serialized=True,
            volumes={"/models": cache.read_only(), "/evidence": volume},
        )(serialized_worker())
        with app.run(detach=True):
            verify(stage, manifest_sha)
            admit(review, manifest_sha, evidence)
            call = function.spawn(manifest_sha, run_id, review, evidence)
            record.update(
                status="submitted",
                call_id=call.object_id,
                app_id=app.app_id,
                volume=VOLUME,
                remote_run_dir="/" + run_id,
                monitoring_required=True,
                run_kind="eagle3_reasoning_gym_pilot",
            )
            transport.exclusive(
                operations / "spawn-return.json", transport.canonical(record), durable=True
            )
            transport.exclusive(
                operations / "submitted.json", transport.canonical(record), durable=True
            )
            return record
    except BaseException as error:
        transport.exclusive(
            operations / "submission-failure.json",
            transport.canonical(dict(record, error=repr(error))),
        )
        raise

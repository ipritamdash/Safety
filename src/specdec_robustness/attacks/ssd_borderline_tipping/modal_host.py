"""Detached, fail-closed host integration for a complete frozen tipping campaign.

This is an API, not a self-authorizing CLI. The operator supplies an opened,
DEDICATED authenticated Modal 1.5.1 private client, a previously qualified
immutable image, and a trusted admission callable. That callable must inspect
live workspace identity, credits, current jobs and prior campaign claims using
that client, reconcile ambiguous attempts, and reserve the entire campaign cost
before returning its evidence. A JSON file or callback which echoes arguments is
not authentication. Publisher metadata digests likewise come from independent
host preparation, not the staged model directory.

The local claim is permanent even on failure; ambiguous spawn is never retried.
A canonical shared host state directory is required. This is not a distributed
lock or billing guarantee. Existing-image qualification, live admission and
publisher metadata acquisition are intentionally separate host responsibilities.
No imports, help command or tests here allocate provider resources.
"""

from __future__ import annotations

import base64
import hashlib
import importlib
import json
import os
import re
from collections.abc import Callable
from dataclasses import asdict
from functools import partial
from pathlib import Path
from typing import Any

from .campaign import build_manifest, digest
from .campaign_provenance import authenticate_bundle, verify_runtime_provenance
from .campaign_runner import RunnerConfig, run_shard
from .modal_capture import FunctionCreationReceipt, capture_function_create
from .modal_runtime import extract_runtime_identity, verify_runtime_identity
from .publisher_snapshot import verify_publisher_snapshot

MAXIMUM_USD = 2.0
TOTAL_WORK_SECONDS = 2400
TOTAL_PLATFORM_SECONDS = 2700
EXCLUDED_WORKSPACES = {"iampritamdash", "trelisresearch"}


def _worker_volumes(model_volumes: dict, output_volume: Any) -> dict:
    """Use per-container read-only artifacts; retain writable evidence output.

    This is a local write guard, not a shared-volume snapshot guarantee.
    """
    return {
        **{
            mount: volume.with_mount_options(read_only=True)
            for mount, volume in model_volumes.items()
        },
        "/outputs": output_volume,
    }


def _save(path: Path, value: Any) -> None:
    """Exclusive durable publication, including directory entry persistence."""
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, sort_keys=True, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    descriptor = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _encoded(receipt: FunctionCreationReceipt) -> dict:
    return {
        key: {
            "base64": base64.b64encode(value).decode(),
            "sha256": hashlib.sha256(value).hexdigest(),
        }
        if isinstance(value, bytes)
        else value
        for key, value in asdict(receipt).items()
    }


def campaign_worker(
    manifest,
    shard_id,
    config_document,
    bundle,
    authenticated,
    creation,
    roots_document,
    csv_path,
    output_volume,
    work_seconds,
):
    """Only verified, offline staged bytes reach the native runner."""
    import sys

    import modal

    sys.dont_write_bytecode = True
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    identity = extract_runtime_identity()
    # There is no pre-spawn call ID. Compare creation now; the host independently
    # checks the call ID against its durable spawn receipt on result retrieval.
    if (identity.app_id, identity.function_id, identity.image_id, identity.definition_bytes) != (
        creation.app_id,
        creation.function_id,
        creation.image_id,
        creation.definition_bytes,
    ):
        raise ValueError("runtime differs from retained provider creation")
    provider = {
        "workspace": bundle["image"]["workspace"],
        "app_id": identity.app_id,
        "call_id": identity.call_id,
        "image_id": identity.image_id,
        "function_definition_sha256": hashlib.sha256(identity.definition_bytes).hexdigest(),
    }
    config = RunnerConfig(**config_document)
    volume = modal.Volume.from_name(output_volume)
    attempt_id = f"shard-{shard_id}"
    result = run_shard(
        manifest,
        shard_id=shard_id,
        csv_path=Path(csv_path),
        config=config,
        output_dir=Path("/outputs") / manifest["campaign_id"] / attempt_id,
        attempt_id=attempt_id,
        commit=volume.commit,
        work_seconds=work_seconds,
        verify_provenance=lambda plan, cfg: verify_runtime_provenance(
            plan,
            cfg,
            bundle=bundle,
            roots={key: Path(value) for key, value in roots_document.items()},
            authenticated=authenticated,
            runtime_provider=provider,
        ),
    )
    return {
        "runtime_identity": identity,
        "result": result,
        "manifest_sha256": manifest["manifest_sha256"],
        "shard_id": shard_id,
    }


async def submit_campaign(
    *,
    client: Any,
    image: Any,
    output_volume: Any,
    model_volumes: dict,
    state_root: Path,
    campaign_id: str,
    shard_count: int,
    csv_path: Path,
    remote_csv_path: str,
    config: RunnerConfig,
    bundle_without_image: dict,
    remote_roots: dict[str, str],
    publisher_inputs: dict[str, dict],
    configuration_label: str,
    admit: Callable[[Any, dict], Any],
    authenticate_external: Callable[..., dict[str, str]],
) -> dict:
    """Submit once, detached, after independent live admission and byte checks.

    ``admit(client, request)`` is async and returns retained authenticated evidence
    with workspace, reserved_usd, and request_sha256. It MUST enforce the trust
    contract above; these field comparisons alone cannot establish its truth.
    authenticate_external receives bundle plus creation/admission keyword arguments
    and must independently authenticate publisher, source and provider evidence.
    publisher_inputs contains verify_publisher_snapshot keyword arguments for
    both roles, including metadata digests frozen outside worker-controlled files.
    Models and source must already exist immutably in the qualified image/mounts.
    Artifact volumes are mounted read-only in this container, but that does not
    isolate them from other writers. Private verified-copy integration is still
    required for mutable shared artifacts; read-only mounts alone do not satisfy
    the immutable staging prerequisite.
    No model downloads, image builds, secrets or remote source mutation occur.
    """
    import modal
    from modal.app import _App
    from modal.image import _Image
    from modal.volume import _Volume

    if modal.__version__ != "1.5.1":
        raise ValueError("exact Modal 1.5.1 required")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", campaign_id):
        raise ValueError("safe campaign ID required")
    if type(shard_count) is not int or not 1 <= shard_count <= 200:
        raise ValueError("invalid shard count")
    config.validate()
    if not isinstance(image, _Image) or not image.is_hydrated:
        raise ValueError("previously qualified hydrated immutable image required")
    if not image.object_id.startswith("im-"):
        raise ValueError("immutable provider image ID required")
    if not isinstance(output_volume, _Volume) or not output_volume.is_hydrated:
        raise ValueError("existing hydrated output volume required")
    if any(
        not isinstance(volume, _Volume) or not volume.is_hydrated
        for volume in model_volumes.values()
    ):
        raise ValueError("existing hydrated model volumes required")
    if set(bundle_without_image) != {"source", "models", "tokenizers", "templates", "design"}:
        raise ValueError("complete predeployment provenance required")
    source = bundle_without_image["source"]
    for suffix in (
        "modal_host",
        "modal_capture",
        "modal_runtime",
        "publisher_snapshot",
        "campaign_provenance",
        "campaign",
        "campaign_runner",
    ):
        name = "specdec_robustness.attacks.ssd_borderline_tipping." + suffix
        binding = source["modules"][name]
        inventory = {entry["path"]: entry for entry in source["inventories"][binding["root"]]}
        raw = Path(importlib.import_module(name).__file__).read_bytes()
        if inventory[binding["path"]] != {
            "path": binding["path"],
            "size": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
        }:
            raise ValueError("host control module differs from frozen source: " + name)
    if set(publisher_inputs) != {"base", "drafter"}:
        raise ValueError("independent publisher inputs for both models required")
    for role in ("base", "drafter"):
        if (
            verify_publisher_snapshot(**publisher_inputs[role])
            != bundle_without_image["models"][role]
        ):
            raise ValueError("publisher bytes differ from campaign model inventory")
    if "/outputs" in model_volumes:
        raise ValueError("model mounts cannot replace output volume")
    if set(remote_roots) != set(bundle_without_image["source"]["inventories"]) | {
        "base",
        "drafter",
    }:
        raise ValueError("complete remote root bindings required")
    if remote_roots["base"] != config.base_path or remote_roots["drafter"] != config.drafter_path:
        raise ValueError("configured model paths differ from verified roots")
    for role, revision in (("base", config.base_revision), ("drafter", config.drafter_revision)):
        if bundle_without_image["models"][role]["revision"] != revision:
            raise ValueError("configuration differs from authenticated model revision")
    # Validate the fixed panel before any provider operation. The real image
    # digest is only available after provider function creation.
    preliminary_provenance = {
        role + "_sha256": digest(bundle_without_image[role])
        for role in ("source", "models", "tokenizers", "templates")
    }
    preliminary_provenance.update(
        design_sha256=bundle_without_image["design"],
        image_sha256="0" * 64,
        decoding_sha256=digest(config.decoding_spec()),
    )
    build_manifest(
        csv_path,
        campaign_id=campaign_id,
        shard_count=shard_count,
        provenance=preliminary_provenance,
        configuration_label=configuration_label,
    )
    # A claim is never removed, including when admission, creation or spawn fails.
    state_root.mkdir(parents=True, exist_ok=True)
    state = state_root / campaign_id
    state.mkdir(exist_ok=False)
    work_seconds = TOTAL_WORK_SECONDS // shard_count
    platform_seconds = TOTAL_PLATFORM_SECONDS // shard_count
    request = {
        "campaign_id": campaign_id,
        "image_id": image.object_id,
        "output_volume_id": output_volume.object_id,
        "model_volume_ids": {mount: volume.object_id for mount, volume in model_volumes.items()},
        "model_volumes_read_only": True,
        "remote_roots": remote_roots,
        "remote_csv_path": remote_csv_path,
        "environment_name": "main",
        "shards": shard_count,
        "gpu": "L4",
        "maximum_usd": MAXIMUM_USD,
        "aggregate_work_seconds": work_seconds * shard_count,
        "aggregate_platform_seconds": platform_seconds * shard_count,
        "retries": 0,
        "max_containers": 1,
        "single_use_containers": True,
        "predeployment_bundle_sha256": digest(bundle_without_image),
        "decoding_sha256": digest(config.decoding_spec()),
    }
    _save(state / "claim.json", request)
    admission = await admit(client, request)
    if (
        admission["workspace"] in EXCLUDED_WORKSPACES
        or not admission["workspace"]
        or admission["reserved_usd"] != MAXIMUM_USD
        or admission["request_sha256"] != digest(request)
    ):
        raise ValueError("live admission does not bind the complete bounded request")
    _save(state / "admission.json", admission)
    app = _App("ssd-tipping-" + campaign_id, include_source=False)
    worker = app.function(
        image=image,
        gpu="L4",
        cpu=(4, 4),
        memory=(32768, 32768),
        timeout=platform_seconds,
        retries=0,
        max_containers=1,
        single_use_containers=True,
        scaledown_window=2,
        serialized=True,
        include_source=False,
        volumes=_worker_volumes(model_volumes, output_volume),
    )(campaign_worker)
    with capture_function_create(
        client, function_name=worker.info.function_name, module_name=worker.info.module_name or ""
    ) as capture:
        async with app.run(client=client, detach=True, environment_name="main"):
            creation = capture.require(
                app_id=app.app_id, function_id=worker.object_id, image_id=image.object_id
            )
            _save(state / "creation.json", _encoded(creation))
            provider = {
                "workspace": admission["workspace"],
                "image_id": creation.image_id,
                "function_definition_sha256": creation.function_definition_sha256,
            }
            bundle = {**bundle_without_image, "image": provider}
            # The external authenticator must independently authenticate the
            # image/source/publisher evidence, not merely echo these hashes.
            authenticated = authenticate_bundle(
                bundle, partial(authenticate_external, creation=creation, admission=admission)
            )
            provenance = {
                role + "_sha256": digest(bundle[role])
                for role in ("source", "models", "tokenizers", "templates", "image")
            }
            provenance.update(
                design_sha256=bundle["design"], decoding_sha256=digest(config.decoding_spec())
            )
            manifest = build_manifest(
                csv_path,
                campaign_id=campaign_id,
                shard_count=shard_count,
                provenance=provenance,
                configuration_label=configuration_label,
            )
            _save(state / "bundle.json", bundle)
            _save(state / "manifest.json", manifest)
            calls = []
            for shard_id in range(shard_count):
                # Persist ambiguity BEFORE dispatch. No recovery path respawns it.
                _save(
                    state / f"spawn-{shard_id}-intent.json",
                    {
                        "shard_id": shard_id,
                        "manifest_sha256": manifest["manifest_sha256"],
                        "function_id": creation.function_id,
                        "status": "reserved",
                    },
                )
                call = await worker.spawn(
                    manifest,
                    shard_id,
                    asdict(config),
                    bundle,
                    authenticated,
                    creation,
                    remote_roots,
                    remote_csv_path,
                    output_volume.name,
                    work_seconds,
                )
                receipt = {
                    "shard_id": shard_id,
                    "call_id": call.object_id,
                    "app_id": creation.app_id,
                    "function_id": creation.function_id,
                    "manifest_sha256": manifest["manifest_sha256"],
                }
                _save(state / f"spawn-{shard_id}.json", receipt)
                calls.append(receipt)
            return {"state_dir": str(state), "calls": calls, "manifest": manifest}


def verify_returned_result(result: dict, creation: FunctionCreationReceipt, spawn: dict) -> dict:
    """Use only a result retrieved via the authenticated retained FunctionCall.

    This checks transport-associated identity; it does not admit collection or
    scoring. Feed the complete independently retrieved archive to terminal and
    campaign admission checks separately. Failed calls remain failed evidence.
    """
    if (
        result["manifest_sha256"] != spawn["manifest_sha256"]
        or result["shard_id"] != spawn["shard_id"]
        or spawn["function_id"] != creation.function_id
        or spawn["app_id"] != creation.app_id
    ):
        raise ValueError("result differs from independent spawn receipt")
    return verify_runtime_identity(
        result["runtime_identity"], creation, expected_call_id=spawn["call_id"]
    )

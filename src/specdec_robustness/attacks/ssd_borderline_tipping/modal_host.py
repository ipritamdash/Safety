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

from ssd_campaign_envelope import encode_envelope
from ssd_campaign_worker import campaign_worker

from .campaign import build_manifest, digest
from .campaign_provenance import authenticate_bundle
from .campaign_runner import RunnerConfig
from .modal_capture import FunctionCreationReceipt, capture_function_create
from .modal_runtime import verify_runtime_identity
from .publisher_snapshot import verify_publisher_snapshot

MAXIMUM_USD = 2.0
TOTAL_WORK_SECONDS = 2400
TOTAL_PLATFORM_SECONDS = 2700
TRUSTED_ENTRY_ROOT = "/opt/ssd-campaign-entry"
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


def _remote_path(value: str) -> Path:
    if type(value) is not str:
        raise ValueError("canonical absolute remote path required")
    path = Path(value)
    if (
        not path.is_absolute()
        or path.as_posix() != value
        or ".." in path.parts
        or value.startswith("//")
        or "\x00" in value
    ):
        raise ValueError("canonical absolute remote path required")
    return path


def _overlap(left: Path, right: Path) -> bool:
    return left.is_relative_to(right) or right.is_relative_to(left)


def _trusted_entry_files() -> list[dict]:
    """Local expectations only; the qualification authority must verify image bytes."""
    entries = []
    for name in ("ssd_campaign_worker", "ssd_campaign_bootstrap", "ssd_campaign_envelope"):
        module = importlib.import_module(name)
        path = Path(module.__file__).resolve(strict=True)
        if path.name != name + ".py" or path.parent != Path(__file__).resolve().parents[4]:
            raise ValueError("trusted entry modules must share the repository root")
        raw = path.read_bytes()
        entries.append(
            {"path": name + ".py", "size": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
        )
    return entries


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
    model_input_roots: dict[str, str],
    qualify_image: Callable[[Any, dict], Any] | None = None,
) -> dict:
    """Submit once, detached, after independent live admission and byte checks.

    ``admit(client, request)`` is async and returns retained authenticated evidence
    with workspace, reserved_usd, and request_sha256. It MUST enforce the trust
    contract above; these field comparisons alone cannot establish its truth.
    authenticate_external receives bundle plus creation/admission keyword arguments
    and must independently authenticate publisher, source and provider evidence.
    publisher_inputs contains verify_publisher_snapshot keyword arguments for
    both roles, including metadata digests frozen outside worker-controlled files.
    model_input_roots names mounted inputs; remote_roots names private model
    destinations. Source must be immutable throughout execution. qualify_image is
    an async read-only trusted authority, default blocked: it must independently bind image
    bytes, root entry import resolution, immutable source, dependency/import
    environment, and absence of pre-bootstrap project imports to its request.
    An echo callback or a JSON assertion is not qualification. Its nonempty
    evidence must reference independently retained provider/build evidence.
    No model downloads, image builds, secrets or remote source mutation occur.
    """
    if qualify_image is None:
        raise ValueError("trusted image qualification callback required; submission blocked")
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
    _remote_path(remote_csv_path)
    if (
        type(output_volume.name) is not str
        or not output_volume.name
        or "\x00" in output_volume.name
    ):
        raise ValueError("named output volume required")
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
    if set(model_input_roots) != {"base", "drafter"}:
        raise ValueError("both separately mounted model input roots required")
    mounts = [_remote_path(value) for value in model_volumes]
    for index, mount in enumerate(mounts):
        if _overlap(mount, Path("/outputs")) or any(
            _overlap(mount, other) for other in mounts[:index]
        ):
            raise ValueError("overlapping artifact/output mounts")
    for mount in mounts:
        if mount == Path(TRUSTED_ENTRY_ROOT) or Path(TRUSTED_ENTRY_ROOT).is_relative_to(mount):
            raise ValueError("artifact mount shadows trusted image entry modules")
        for entry in _trusted_entry_files():
            if (Path(TRUSTED_ENTRY_ROOT) / entry["path"]).is_relative_to(mount):
                raise ValueError("artifact mount shadows trusted image entry modules")
    inputs = [_remote_path(value) for value in model_input_roots.values()]
    sources = [_remote_path(remote_roots[key]) for key in source["inventories"]]
    destinations = [_remote_path(remote_roots[role]) for role in ("base", "drafter")]
    if _overlap(inputs[0], inputs[1]):
        raise ValueError("model input roots overlap")
    if any(_overlap(source_root, root) for source_root in sources for root in inputs):
        raise ValueError("model input roots overlap source roots")
    if any(source_root.is_relative_to(mount) for source_root in sources for mount in mounts):
        raise ValueError("source roots cannot be under model mounts")
    for root in inputs:
        if not any(root.is_relative_to(mount) for mount in mounts):
            raise ValueError("model input root requires an explicit mounted volume")
    for index, destination in enumerate(destinations):
        if any(
            _overlap(destination, other)
            for other in [
                *mounts,
                *inputs,
                *sources,
                Path("/outputs"),
                Path(TRUSTED_ENTRY_ROOT),
                *destinations[:index],
            ]
        ):
            raise ValueError("private model destinations overlap inputs, mounts or outputs")
    bootstrap_document = json.dumps(
        {
            "source": {
                key: {"root": remote_roots[key], "files": files}
                for key, files in source["inventories"].items()
            },
            "models": {
                role: {
                    "root": model_input_roots[role],
                    "destination": remote_roots[role],
                    "revision": bundle_without_image["models"][role]["revision"],
                    "files": bundle_without_image["models"][role]["files"],
                }
                for role in ("base", "drafter")
            },
        },
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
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
    work_seconds = TOTAL_WORK_SECONDS // shard_count
    startup_seconds = (TOTAL_PLATFORM_SECONDS - TOTAL_WORK_SECONDS) // shard_count - 2
    if startup_seconds < 1:
        raise ValueError("shard count leaves no startup allowance after shutdown windows")
    platform_seconds = work_seconds + startup_seconds + 2
    # A claim is never removed, including when admission, creation or spawn fails.
    state_root.mkdir(parents=True, exist_ok=True)
    state = state_root / campaign_id
    state.mkdir(exist_ok=False)
    request = {
        "campaign_id": campaign_id,
        "image_id": image.object_id,
        "output_volume_id": output_volume.object_id,
        "model_volume_ids": {mount: volume.object_id for mount, volume in model_volumes.items()},
        "model_volumes_read_only": True,
        "remote_roots": remote_roots,
        "model_input_roots": model_input_roots,
        "trusted_entry_files": _trusted_entry_files(),
        "trusted_entry_root": TRUSTED_ENTRY_ROOT,
        "qualification_requirements": [
            "provider image bytes match trusted entry files",
            "worker and helper imports resolve exclusively to trusted entry root",
            "no project imports before verified bootstrap",
            "immutable source and dependency environment without mount shadowing",
        ],
        "worker_module": "ssd_campaign_worker",
        "serialized": False,
        "include_source": False,
        "bootstrap_document_sha256": hashlib.sha256(bootstrap_document.encode()).hexdigest(),
        "remote_csv_path": remote_csv_path,
        "environment_name": "main",
        "shards": shard_count,
        "gpu": "L4",
        "maximum_usd": MAXIMUM_USD,
        "aggregate_work_seconds": work_seconds * shard_count,
        "aggregate_platform_seconds": platform_seconds * shard_count,
        "aggregate_startup_seconds": startup_seconds * shard_count,
        "aggregate_idle_shutdown_seconds": 2 * shard_count,
        "platform_budget_kind": "nominal; timeout overrun and provider restarts are not bounded",
        "spending_cap_requires_independent_enforcement": True,
        "startup_timeout_seconds": startup_seconds,
        "execution_timeout_seconds": work_seconds,
        "startup_included_in_platform_budget": True,
        "retries": 0,
        "max_containers": 1,
        "single_use_containers": True,
        "predeployment_bundle_sha256": digest(bundle_without_image),
        "decoding_sha256": digest(config.decoding_spec()),
    }
    _save(state / "claim.json", request)
    qualification = await qualify_image(client, request)
    if (
        type(qualification) is not dict
        or qualification.get("request_sha256") != digest(request)
        or qualification.get("image_id") != image.object_id
        or qualification.get("qualified") is not True
        or not qualification.get("evidence")
    ):
        raise ValueError("trusted image qualification did not bind request and image evidence")
    _save(state / "image-qualification.json", qualification)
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
        timeout=work_seconds,
        startup_timeout=startup_seconds,
        retries=0,
        max_containers=1,
        single_use_containers=True,
        scaledown_window=2,
        serialized=False,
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
                envelope = encode_envelope(
                    {
                        "schema_version": 1,
                        "bootstrap_document_json": bootstrap_document,
                        "bootstrap_document_sha256": request["bootstrap_document_sha256"],
                        "manifest": manifest,
                        "config": asdict(config),
                        "bundle": bundle,
                        "authenticated_binding": asdict(authenticated),
                        "creation_receipt": _encoded(creation),
                        "roots": remote_roots,
                        "csv_path": remote_csv_path,
                        "output_volume": {
                            "name": output_volume.name,
                            "id": output_volume.object_id,
                            "environment": "main",
                        },
                        "evidence_directory": f"/outputs/{campaign_id}/shard-{shard_id}",
                        "shard_id": shard_id,
                        "work_seconds": work_seconds,
                    }
                )
                envelope_sha256 = hashlib.sha256(envelope.encode()).hexdigest()
                # Preserve the exact string transported, not a reconstructed document.
                _save(
                    state / f"envelope-{shard_id}.json",
                    {"envelope_json": envelope, "sha256": envelope_sha256},
                )
                # Persist ambiguity BEFORE dispatch. No recovery path respawns it.
                _save(
                    state / f"spawn-{shard_id}-intent.json",
                    {
                        "shard_id": shard_id,
                        "manifest_sha256": manifest["manifest_sha256"],
                        "function_id": creation.function_id,
                        "status": "reserved",
                        "envelope_sha256": envelope_sha256,
                    },
                )
                call = await worker.spawn(envelope)
                receipt = {
                    "envelope_sha256": envelope_sha256,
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
        result["envelope_sha256"] != spawn["envelope_sha256"]
        or result["manifest_sha256"] != spawn["manifest_sha256"]
        or result["shard_id"] != spawn["shard_id"]
        or spawn["function_id"] != creation.function_id
        or spawn["app_id"] != creation.app_id
    ):
        raise ValueError("result differs from independent spawn receipt")
    return verify_runtime_identity(
        result["runtime_identity"], creation, expected_call_id=spawn["call_id"]
    )

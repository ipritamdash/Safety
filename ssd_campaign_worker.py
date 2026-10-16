"""Standalone SSD worker; project imports occur only after verified bootstrap.

The qualified host must authenticate publisher/source/provider bindings before
submission over authenticated Modal transport. JSON claims are not independent
proof. Runtime extraction checks retained creation consistency; the host must
separately verify the retrieved call ID against its durable spawn receipt.
The preparation_only_worker remains an explicitly blocked CPU diagnostic.
"""

from __future__ import annotations

import base64
import hashlib
import importlib
import json
import os
import sys
import time
import traceback
from contextlib import suppress
from pathlib import Path


class ProductionWiringUnavailable(RuntimeError):
    """Verified staging cannot authorize execution or authenticate persistence."""


def preparation_only_worker(
    document_json: str,
    expected_document_sha256: str,
    evidence_directory: str,
    work_seconds: int = 2400,
) -> dict:
    """Primitive-only remote boundary; always fail closed pending production wiring.

    Malformed argument types are rejected before any filesystem side effect.
    Bootstrap failures retain bootstrap evidence when storage permits. After
    successful preparation the worker retains its own failure beside that
    evidence, preserving the bootstrap's original start and deadline. Neither
    file constitutes an authenticated or remotely committed result.
    """
    if (
        any(
            type(value) is not str
            for value in (document_json, expected_document_sha256, evidence_directory)
        )
        or type(work_seconds) is not int
    ):
        raise TypeError("worker arguments must be plain str/str/str/int primitives")

    # This independent stdlib-only helper is the sole non-stdlib import. No
    # project, model, provider SDK or campaign object may be imported above it.
    from ssd_campaign_bootstrap import prepare_runtime

    prepared = prepare_runtime(
        document_json, expected_document_sha256, evidence_directory, work_seconds
    )
    error = ProductionWiringUnavailable(
        "authenticated production provenance and evidence-volume commit are not wired; "
        "campaign execution is disabled"
    )
    # The directory is created and overlap-checked by successful preparation.
    # Exclusive publication preserves a previous failure; a storage error must
    # not replace the primary fail-closed exception or erase bootstrap records.
    with suppress(OSError):
        evidence = Path(evidence_directory)
        with (evidence / "worker_failure.json").open("x", encoding="utf-8") as stream:
            json.dump(
                {
                    "status": "blocked",
                    "error_type": type(error).__name__,
                    "error": str(error),
                    "document_sha256": prepared["document_sha256"],
                    "started_monotonic": prepared["started_monotonic"],
                    "deadline_monotonic": prepared["deadline_monotonic"],
                    "elapsed_seconds": time.monotonic() - prepared["started_monotonic"],
                    "campaign_started": False,
                    "identity_authenticated": False,
                    "remote_commit_verified": False,
                },
                stream,
                sort_keys=True,
                allow_nan=False,
            )
            stream.flush()
            os.fsync(stream.fileno())
        descriptor = os.open(evidence, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    raise error


_MAX_ENVELOPE_BYTES = 16 * 1024 * 1024
_PREFIX = "specdec_robustness.attacks.ssd_borderline_tipping."


def _write_failure(directory, error, started):
    """Exclusive local evidence; successful commit remains a separate operation."""
    with (directory / "worker_failure.json").open("x", encoding="utf-8") as stream:
        json.dump(
            {
                "status": "failed",
                "error_type": type(error).__name__,
                "error": str(error),
                "traceback": traceback.format_exc(),
                "started_monotonic": started,
                "elapsed_seconds": time.monotonic() - started,
                "remote_commit_verified": False,
            },
            stream,
            sort_keys=True,
            allow_nan=False,
        )
        stream.flush()
        os.fsync(stream.fileno())


def _verified_imports(envelope):
    """Resolve fixed project entry points from the bootstrap-verified tree."""
    names = ("campaign_runner", "campaign_provenance", "modal_capture", "modal_runtime")
    ssd_names = ("utils.speculative_safeDecoding", "utils.string_utils")
    source = envelope["bundle"]["source"]
    expected = {}
    import_roots = {"project": set(), "ssd": set()}
    for name in (*(_PREFIX + short for short in names), *ssd_names):
        binding = source["modules"][name]
        root = Path(envelope["roots"][binding["root"]])
        relative = Path(binding["path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("invalid fixed module path")
        if relative.as_posix() not in {x["path"] for x in source["inventories"][binding["root"]]}:
            raise ValueError("fixed module absent from bootstrap inventory")
        path = root / relative
        suffix = Path(*name.split(".")).with_suffix(".py")
        if tuple(path.parts[-len(suffix.parts) :]) != suffix.parts:
            raise ValueError("fixed module package path differs")
        group = "ssd" if name in ssd_names else "project"
        import_roots[group].add(path.parents[len(suffix.parts) - 1].resolve(strict=True))
        expected[name] = path.resolve(strict=True)
    if any(len(roots) != 1 for roots in import_roots.values()):
        raise ValueError("fixed modules must share verified package roots")
    project_root = next(iter(import_roots["project"]))
    ssd_root = next(iter(import_roots["ssd"]))
    if ssd_root != Path(envelope["config"]["ssd_repo_path"]).resolve(strict=True):
        raise ValueError("SSD import root differs from configured repository")
    sys.path[:0] = [str(project_root), str(ssd_root)]
    modules = []
    for name, path in expected.items():
        module = importlib.import_module(name)
        if Path(module.__file__).resolve(strict=True) != path:
            raise ValueError("fixed imported module differs from verified path")
        if name.startswith(_PREFIX):
            modules.append(module)
    return modules


def _dispatch_prepared(envelope, prepared, volume):
    runner, provenance, capture, runtime = _verified_imports(envelope)
    receipt = capture.FunctionCreationReceipt(
        **{
            key: base64.b64decode(value["base64"], validate=True) if type(value) is dict else value
            for key, value in envelope["creation_receipt"].items()
        }
    )
    identity = runtime.extract_runtime_identity()
    if (
        identity.sdk_version,
        identity.app_id,
        identity.function_id,
        identity.image_id,
        identity.definition_bytes,
    ) != (
        receipt.sdk_version,
        receipt.app_id,
        receipt.function_id,
        receipt.image_id,
        receipt.definition_bytes,
    ):
        raise ValueError("runtime differs from retained host creation receipt")
    from modal_proto import api_pb2

    definition = api_pb2.Function.FromString(identity.definition_bytes)
    output_mounts = [mount for mount in definition.volume_mounts if mount.mount_path == "/outputs"]
    if len(output_mounts) != 1 or (
        output_mounts[0].volume_id != envelope["output_volume"]["id"]
        or output_mounts[0].read_only
        or output_mounts[0].sub_path
    ):
        raise ValueError("runtime /outputs mount differs from retained writable evidence Volume")
    # Restoration relies on the qualified host's authenticated submission channel.
    # Hash agreement and SDK identity are consistency checks, not authentication.
    authenticated = provenance.restore_host_authenticated_bindings(
        envelope["bundle"], envelope["authenticated_binding"]
    )
    provider = {
        "workspace": envelope["bundle"]["image"]["workspace"],
        "app_id": identity.app_id,
        "call_id": identity.call_id,
        "image_id": identity.image_id,
        "function_definition_sha256": hashlib.sha256(identity.definition_bytes).hexdigest(),
    }
    config = runner.RunnerConfig(**envelope["config"])
    result = runner.run_shard(
        envelope["manifest"],
        shard_id=envelope["shard_id"],
        csv_path=Path(envelope["csv_path"]),
        config=config,
        output_dir=Path(envelope["evidence_directory"]) / "campaign",
        attempt_id=f"shard-{envelope['shard_id']}",
        commit=volume.commit,
        work_seconds=envelope["work_seconds"],
        worker_started_monotonic=prepared["started_monotonic"],
        worker_deadline_monotonic=prepared["deadline_monotonic"],
        verify_provenance=lambda plan, cfg: provenance.verify_runtime_provenance(
            plan,
            cfg,
            bundle=envelope["bundle"],
            roots={key: Path(value) for key, value in envelope["roots"].items()},
            authenticated=authenticated,
            runtime_provider=provider,
        ),
    )
    volume.commit()
    return {
        "runtime_identity": identity,
        "result": result,
        "manifest_sha256": envelope["manifest"]["manifest_sha256"],
        "shard_id": envelope["shard_id"],
    }


def campaign_worker(envelope_json: str) -> dict:
    """Execute only through the qualified host's authenticated Modal transport.

    The trusted host must authenticate publishers, image, source, and workspace
    BEFORE submitting this primitive envelope. This function cannot establish
    those facts from JSON. Host retrieval must independently compare the actual
    call ID with its durable spawn receipt. Never expose this worker as a public
    endpoint or treat calling it locally as authenticated execution.
    """
    started = time.monotonic()
    if type(envelope_json) is not str:
        raise TypeError("worker envelope must be a plain string")
    if (
        len(envelope_json) > _MAX_ENVELOPE_BYTES
        or len(envelope_json.encode("utf-8")) > _MAX_ENVELOPE_BYTES
    ):
        raise ValueError("worker envelope exceeds byte limit")
    from ssd_campaign_bootstrap import prepare_runtime
    from ssd_campaign_envelope import decode_envelope

    envelope = decode_envelope(envelope_json)
    evidence = Path(envelope["evidence_directory"])
    if not evidence.is_relative_to(Path("/outputs")) or evidence == Path("/outputs"):
        raise ValueError("evidence must be below the qualified /outputs Volume mount")
    if evidence != evidence.resolve() or evidence.exists():
        raise ValueError("fresh canonical evidence directory required")
    bootstrap_document = json.loads(envelope["bootstrap_document_json"])
    input_paths = list(envelope["roots"].values()) + [
        item["root"] for item in bootstrap_document["models"].values()
    ]
    for value in input_paths:
        root = Path(value).resolve()
        if evidence.is_relative_to(root) or root.is_relative_to(evidence):
            raise ValueError("evidence overlaps campaign inputs")
    volume = None
    try:
        prepared = prepare_runtime(
            envelope["bootstrap_document_json"],
            envelope["bootstrap_document_sha256"],
            str(evidence / "bootstrap"),
            envelope["work_seconds"],
            started_monotonic=started,
        )
        import modal

        volume = modal.Volume.from_id(envelope["output_volume"]["id"])
        volume.commit()
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        if time.monotonic() >= prepared["deadline_monotonic"]:
            raise TimeoutError("worker deadline exhausted before project imports")
        result = _dispatch_prepared(envelope, prepared, volume)
        result["envelope_sha256"] = hashlib.sha256(envelope_json.encode("utf-8")).hexdigest()
        return result
    except BaseException as error:
        # Bootstrap owns its own failure record. Never write outside its checked
        # directory when preparation rejected overlap or could not create it.
        if (evidence / "bootstrap").is_dir():
            with suppress(OSError):
                _write_failure(evidence / "bootstrap", error, started)
            try:
                if volume is None:
                    import modal

                    volume = modal.Volume.from_id(envelope["output_volume"]["id"])
                volume.commit()
            except BaseException as commit_error:
                error.add_note("Evidence Volume commit failed: " + repr(commit_error))
        raise

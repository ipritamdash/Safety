"""Explicit CPU-only full repaired remote-reference validation, no model loading.

Pinned SDK1.5.1, CPU1/1GiB/120seconds, zero retries, one container. Returns JSON
for root's immutable local capture; it never writes the completed reference volume.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

SDK = "1.5.1"
LOCAL_ROOT = Path(__file__).resolve().parents[1]
REMOTE_ROOT = Path("/opt/dflash-confirmation")
INPUTS = LOCAL_ROOT / "runs/attack-preparation/dflash-confirmation-inputs.json"
ARCHIVE = (
    LOCAL_ROOT
    / "runs/attack-preparation/modal-evidence-archives"
    / "20261005-064011-f79a03d9f42e"
    / "20261005-070546-129766-054f9dc5bfce"
)
AUDIT = LOCAL_ROOT / "runs/attack-preparation/bracketed-v3-independent-audit.json"
app: Any = None
worker: Any = None


def launcher(root: Path) -> Any:
    name = "confirmation_reference_validation_launcher"
    spec = importlib.util.spec_from_file_location(
        name, root / "scripts/modal_dflash_confirmation.py"
    )
    if spec is None or spec.loader is None:
        raise ValueError("missing exact launcher source")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def prepare() -> tuple[dict[str, Any], bytes, Any]:
    module = launcher(LOCAL_ROOT)
    source = module.preflight(str(INPUTS), str(ARCHIVE), str(AUDIT))
    source.update(run_id="20261005-000000-000000000000", monitoring_required=True)
    return source, INPUTS.read_bytes(), module


def execute(source: dict[str, Any], inputs: bytes, approve_validation: bool) -> dict[str, Any]:
    if approve_validation is not True:
        raise ValueError("explicit CPU validation approval required")
    deadline = time.monotonic() + 100
    result: dict[str, Any] = dict(
        status="validating",
        gpu=None,
        model_loaded=False,
        inputs_sha256=hashlib.sha256(inputs).hexdigest(),
    )
    try:
        module = launcher(REMOTE_ROOT)
        runtime = module.runtime_module(REMOTE_ROOT)
        # This is the exact candidate launcher gate, not a weaker diagnostic copy.
        module.validate_submission(source, inputs, runtime, deadline)
        runtime.development.remaining(deadline)
        result.update(
            status="full_reference_validation_complete",
            source_files=len(source["staged_files"]),
            reference_inventory=len(source["reference"]["receipt"]["inventory"]),
            reference_receipt=source["reference"]["receipt"],
            reference_volume_id=source["resources"]["reference_volume_id"],
        )
    except BaseException as error:
        result.update(
            status="full_reference_validation_failed",
            error_type=type(error).__name__,
            error=repr(error),
        )
    return result


def modal_main(approve_validation: bool = False) -> None:
    source, inputs, _ = prepare()
    if not approve_validation:
        print(json.dumps(dict(status="cpu_preflight_no_allocation", source=source), sort_keys=True))
        return
    if worker is None:
        raise ValueError("approved CPU worker not declared")
    print(json.dumps(worker.remote(source, inputs, True), indent=2, sort_keys=True))


def define_app() -> Any:
    modal = importlib.import_module("modal")
    if modal.__version__ != SDK:
        raise ValueError("exact Modal1.5.1 required")
    defined = modal.App("dflash-full-reference-validation")
    global worker
    if "--approve-validation" in sys.argv or not modal.is_local():
        if modal.is_local():
            if os.environ.get("MODAL_PROFILE") != "ipritamdash":
                raise ValueError("explicit approved profile required")
            source, _, module = prepare()
            image = (
                modal.Image.from_registry(module.IMAGE)
                .entrypoint([])
                .env(
                    {
                        "PYTHONPATH": str(REMOTE_ROOT / "src") + ":" + str(REMOTE_ROOT / "scripts"),
                        "PYTHONDONTWRITEBYTECODE": "1",
                        "HF_HUB_OFFLINE": "1",
                        "HF_TOKEN_PATH": "/tmp/prototype-no-token",
                        "HF_TOKEN": "",
                        module.REFERENCE_ENV: source["reference"]["run_id"],
                        module.AUDIT_ENV: source["reference"]["audit_name"],
                    }
                )
            )
            for name in source["staged_files"]:
                image = image.add_local_file(LOCAL_ROOT / name, str(REMOTE_ROOT / name))
            for name, path in module.reference_metadata(AUDIT, ARCHIVE).items():
                image = image.add_local_file(path, str(module.METADATA_ROOT / name))
        else:
            module = launcher(REMOTE_ROOT)
            image = modal.Image.from_registry(module.IMAGE).entrypoint([])
        worker = defined.function(
            image=image,
            cpu=1,
            memory=1024,
            timeout=120,
            retries=0,
            max_containers=1,
            include_source=True,
            volumes={
                "/reference": modal.Volume.from_name(
                    module.REFERENCE_VOLUME, create_if_missing=False
                ).read_only()
            },
        )(execute)
    defined.local_entrypoint()(modal_main)
    return defined


if __name__ == "modal_dflash_reference_validation":
    app = define_app()

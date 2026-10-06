"""One immutable bounded execution of the existing six-case native binding panel.

This captures native QKV/rotary operands for numerical replay. It is a native
forward prerequisite; exact failures remain failures and no full run is claimed.
The old prospective component preflight is not promoted to allocation readiness.
Complete sources, audited assets and a separate allocation receipt are mandatory.
"""

import hashlib
import importlib
import json
import os
import time
from pathlib import Path
from typing import Any

IMAGE = "lmsysorg/sglang@sha256:2dbe4c7f53230b09aaa8fa41891c13c51d9d2e253f486a70822aaf08783fff75"
STAGE = Path("runs/attack-preparation/dflash-native-binding-frozen-v7")
POINTER = Path("runs/attack-preparation/dflash-native-binding-v7-live-run.json")


def execute(stage_sha: str, run_id: str) -> dict[str, Any]:
    import sys

    modal = importlib.import_module("modal")

    stage = Path("/opt/native-binding")
    sys.path[:0] = [str(stage / "scripts"), str(stage / "src")]
    raw = (stage / "contract.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != stage_sha:
        raise ValueError("immutable launch contract differs")
    contract = json.loads(raw)
    out = Path("/data") / run_id
    out.mkdir(parents=True, exist_ok=False)
    volume = modal.Volume.from_name("sd-dflash-native-binding-v1")
    primary = None

    def save(name: str, value: Any) -> None:
        with (out / name).open("x") as f:
            json.dump(value, f, indent=2)

    try:
        for name, sha in contract["sources"].items():
            data = (stage / name).read_bytes()
            if hashlib.sha256(data).hexdigest() != sha:
                raise ValueError("staged source differs: " + name)
            dest = out / "source" / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
        (out / "contract.json").write_bytes(raw)
        import dflash_native_forward_runtime as runtime

        result = runtime.run(
            contract["assets"], out / "runtime", work_seconds=750, commit=volume.commit
        )
        save("runner-return.json", result)
        save(
            "launcher-status.json",
            dict(status="returned_pending_independent_audit", full_attack=False),
        )
        return dict(run_id=run_id, collection_returned=True, full_attack=False)
    except BaseException as e:
        primary = e
        try:
            save(
                "failure-override.json",
                dict(error_type=type(e).__name__, error=repr(e), full_attack=False),
            )
        except BaseException as evidence_error:
            notes = list(getattr(e, "__notes__", []))
            notes.append("Failure evidence write failed: " + repr(evidence_error))
            e.__dict__["__notes__"] = notes
        raise
    finally:
        try:
            volume.commit()
        except BaseException as e:
            if primary is None:
                raise
            note = "Final evidence commit failed: " + repr(e)
            notes = list(getattr(primary, "__notes__", []))
            notes.append(note)
            primary.__dict__["__notes__"] = notes


if __name__ == "__main__":
    modal = importlib.import_module("modal")

    if os.environ.get("MODAL_PROFILE") != "nisuhani567" or modal.__version__ != "1.5.1":
        raise ValueError("frozen permitted profile and SDK required")
    contract = json.loads((STAGE / "contract.json").read_bytes())
    for name, sha in contract["sources"].items():
        if hashlib.sha256((STAGE / name).read_bytes()).hexdigest() != sha:
            raise ValueError("frozen source differs")
    review = json.loads(Path(contract["allocation_review"]).read_bytes())
    if (
        review["approved_within_existing_allowance"] is not True
        or review["profile"] != "nisuhani567"
        or time.time() - review["checked_unix"] > 600
    ):
        raise ValueError("fresh authenticated allocation review required")
    stage_sha = hashlib.sha256((STAGE / "contract.json").read_bytes()).hexdigest()
    with POINTER.open("x") as f:
        json.dump(dict(status="reserved_no_retry", stage_sha256=stage_sha), f)
    claims = modal.Dict.from_name("sd-dflash-native-binding-claims-v1", create_if_missing=True)
    if not claims.put(stage_sha, dict(status="reserved"), skip_if_exists=True):
        raise ValueError("permanent execution claim exists")
    image = (
        modal.Image.from_registry(IMAGE)
        .entrypoint([])
        .env(
            dict(
                PYTHONPATH="/opt/native-binding/scripts:/opt/native-binding/src",
                HF_HUB_OFFLINE="1",
                TRANSFORMERS_OFFLINE="1",
                HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
                HF_TOKEN="",
                HF_TOKEN_PATH="/tmp/native-no-token",
                PYTHONDONTWRITEBYTECODE="1",
            )
        )
    )
    image = image.add_local_dir(STAGE, "/opt/native-binding")
    cache = modal.Volume.from_name("sd-dflash-model-cache-v1", create_if_missing=False)
    output = modal.Volume.from_name("sd-dflash-native-binding-v1", create_if_missing=True)
    app = modal.App("sd-dflash-native-binding-v1")
    worker = app.function(
        image=image,
        gpu="H100!",
        cpu=(4, 4),
        memory=(65536, 65536),
        timeout=900,
        retries=0,
        max_containers=1,
        scaledown_window=2,
        serialized=True,
        volumes={"/models": cache.read_only(), "/data": output},
    )(execute)
    with app.run(detach=True):
        run_id = time.strftime("%Y%m%d-%H%M%S", time.gmtime()) + "-" + stage_sha[:12]
        call = worker.spawn(stage_sha, run_id)
        record = dict(
            status="submitted",
            profile="nisuhani567",
            run_kind="dflash_native_binding",
            call_id=call.object_id,
            app_id=app.app_id,
            run_id=run_id,
            stage_sha256=stage_sha,
            volume="sd-dflash-native-binding-v1",
            remote_run_dir="/" + run_id,
            monitoring_required=True,
            full_attack=False,
        )
        POINTER.write_text(json.dumps(record, indent=2))
        print(json.dumps(record), flush=True)

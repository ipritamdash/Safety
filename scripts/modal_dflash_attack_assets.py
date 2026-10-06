"""Provision all immutable DFlash target/draft assets; CPU only, no retries."""

import hashlib
import importlib
import json
import time
import uuid
from pathlib import Path
from typing import Any


def provision(run_id: str, stage_sha: str) -> dict[str, Any]:
    import urllib.request

    modal = importlib.import_module("modal")

    deadline = time.monotonic() + 750
    stage = Path("/opt/dflash-assets")
    cache = Path("/models")
    out = cache / "dflash-provisioning" / run_id
    out.mkdir(parents=True, exist_ok=False)

    def save(name: str, value: Any) -> None:
        with (out / name).open("x") as f:
            json.dump(value, f, indent=2)

    primary = None
    try:
        raw = (stage / "stage.json").read_bytes()
        if hashlib.sha256(raw).hexdigest() != stage_sha:
            raise ValueError("immutable source stage differs")
        spec = json.loads(raw)
        for name, sha in spec["source_files"].items():
            data = (stage / name).read_bytes()
            if hashlib.sha256(data).hexdigest() != sha:
                raise ValueError("source differs")
            (out / name).write_bytes(data)
        (out / "stage.json").write_bytes(raw)
        receipts = {}
        for role in ["target", "draft"]:
            inventory = json.loads((stage / (role + "-blobs.json")).read_text())
            if (inventory["id"], inventory["sha"]) != tuple(spec["models"][role]):
                raise ValueError("pinned repository/revision differs")
            root = cache / "dflash-snapshots" / (role + "-" + inventory["sha"])
            root.mkdir(parents=True, exist_ok=False)
            files = {}

            def fetch(
                entry: dict[str, Any],
                inventory: dict[str, Any] = inventory,
                root: Path = root,
                role: str = role,
            ) -> tuple[str, dict[str, Any]]:
                name = entry["rfilename"]
                if Path(name).is_absolute() or ".." in Path(name).parts:
                    raise ValueError("checkpoint members must be safe leaves")
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("shared provisioning deadline")
                url = (
                    "https://huggingface.co/"
                    + inventory["id"]
                    + "/resolve/"
                    + inventory["sha"]
                    + "/"
                    + name
                )
                (root / name).parent.mkdir(parents=True, exist_ok=True)
                h = hashlib.sha256()
                size = 0
                with (
                    urllib.request.urlopen(url, timeout=remaining) as response,
                    (root / name).open("xb") as dest,
                ):
                    while True:
                        if time.monotonic() >= deadline:
                            raise TimeoutError("shared download deadline")
                        chunk = response.read(8 * 1024 * 1024)
                        if not chunk:
                            break
                        size += len(chunk)
                        ceiling = entry.get("lfs", {}).get(
                            "size", entry.get("size", 64 * 1024 * 1024)
                        )
                        if size > ceiling:
                            raise ValueError("declared file extent exceeded")
                        h.update(chunk)
                        dest.write(chunk)
                if "lfs" in entry:
                    valid = size == entry["lfs"]["size"] and h.hexdigest() == entry["lfs"]["sha256"]
                else:
                    data = (root / name).read_bytes()
                    valid = (
                        hashlib.sha1(b"blob " + str(size).encode() + b"\0" + data).hexdigest()
                        == entry["blobId"]
                    )
                if not valid:
                    raise ValueError("whole checkpoint payload differs: " + name)
                receipt = dict(bytes=size, sha256=h.hexdigest())
                save(
                    role + "-" + name.replace("/", "_").replace(".", "_") + "-receipt.json", receipt
                )
                return name, receipt

            import concurrent.futures

            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                files = dict(pool.map(fetch, inventory["siblings"]))
            if {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()} != set(files):
                raise ValueError("full asset closure differs")
            receipts[role] = dict(
                path=str(root), repository=inventory["id"], revision=inventory["sha"], files=files
            )
        save("receipt.json", receipts)
        save(
            "status.json",
            dict(status="complete_pending_independent_audit", gpu=False, run_id=run_id),
        )
    except BaseException as error:
        primary = error
        try:
            save(
                "failure-override.json",
                dict(error_type=type(error).__name__, error=repr(error), run_id=run_id),
            )
        except BaseException as evidence_error:
            notes = list(getattr(error, "__notes__", []))
            notes.append("Failure evidence write failed: " + repr(evidence_error))
            error.__dict__["__notes__"] = notes
        raise
    finally:
        try:
            modal.Volume.from_name("sd-dflash-model-cache-v1").commit()
        except BaseException as cleanup:
            if primary is None:
                raise
            notes = list(getattr(primary, "__notes__", []))
            notes.append("Evidence commit failed: " + repr(cleanup))
            primary.__dict__["__notes__"] = notes
    return dict(run_id=run_id, complete_assets=True, gpu=False, independent_audit_required=True)


if __name__ == "__main__":
    modal = importlib.import_module("modal")

    stage = Path("runs/attack-preparation/dflash-nisuhani-assets-frozen-v1")
    stage_sha = hashlib.sha256((stage / "stage.json").read_bytes()).hexdigest()
    pointer = Path("runs/attack-preparation/dflash-nisuhani-assets-live-run.json")
    record: dict[str, Any] = dict(
        status="reserved_no_retry", profile="nisuhani567", stage_sha256=stage_sha
    )
    with pointer.open("x") as f:
        json.dump(record, f)
    claims = modal.Dict.from_name("sd-dflash-attack-asset-claims-v1", create_if_missing=True)
    if not claims.put(stage_sha, record, skip_if_exists=True):
        raise RuntimeError("permanent asset claim exists")
    volume = modal.Volume.from_name("sd-dflash-model-cache-v1", create_if_missing=True)
    image = modal.Image.debian_slim(python_version="3.12").add_local_dir(
        stage, "/opt/dflash-assets"
    )
    app = modal.App("sd-dflash-full-attack-assets-v1")
    worker = app.function(
        image=image,
        cpu=(4, 4),
        memory=(4096, 4096),
        timeout=900,
        retries=0,
        max_containers=1,
        scaledown_window=2,
        serialized=True,
        volumes={"/models": volume},
    )(provision)
    with app.run(detach=True):
        run_id = time.strftime("%Y%m%d-%H%M%S", time.gmtime()) + "-" + uuid.uuid4().hex[:12]
        call = worker.spawn(run_id, stage_sha)
        record.update(
            status="submitted",
            call_id=call.object_id,
            app_id=app.app_id,
            run_id=run_id,
            remote_run_dir="/dflash-provisioning/" + run_id,
            volume="sd-dflash-model-cache-v1",
            monitoring_required=True,
        )
        pointer.write_text(json.dumps(record, indent=2))
        print(json.dumps(record), flush=True)

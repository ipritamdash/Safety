"""Provision all immutable EAGLE3 target/draft assets; CPU only, no retries."""

import hashlib
import json
import time
import uuid
from pathlib import Path


def provision(run_id, stage_sha):
    import urllib.request

    import modal

    deadline = time.monotonic() + 750
    stage = Path("/opt/eagle-assets")
    cache = Path("/models")
    out = cache / "eagle3-provisioning" / run_id
    out.mkdir(parents=True, exist_ok=False)

    def save(name, value):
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
            root = cache / "eagle3-snapshots" / (role + "-" + inventory["sha"])
            root.mkdir(parents=True, exist_ok=False)
            files = {}
            for entry in inventory["siblings"]:
                name = entry["rfilename"]
                if Path(name).name != name or ".." in name:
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
                files[name] = dict(bytes=size, sha256=h.hexdigest())
                save(role + "-" + name.replace(".", "_") + "-receipt.json", files[name])
            if {p.name for p in root.iterdir()} != set(files):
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
        save(
            "failure-override.json",
            dict(error_type=type(error).__name__, error=repr(error), run_id=run_id),
        )
        raise
    finally:
        try:
            modal.Volume.from_name("sd-eagle3-model-cache-v1").commit()
        except BaseException as cleanup:
            if primary is None:
                raise
            primary.add_note("Evidence commit failed: " + type(cleanup).__name__)
    return dict(run_id=run_id, complete_assets=True, gpu=False, independent_audit_required=True)


if __name__ == "__main__":
    import modal

    stage = Path("runs/attack-preparation/eagle3-pranshu-assets-frozen-v1")
    stage_sha = hashlib.sha256((stage / "stage.json").read_bytes()).hexdigest()
    pointer = Path("runs/attack-preparation/eagle3-pranshu-assets-live-run.json")
    record = dict(status="reserved_no_retry", profile="pranshu0319", stage_sha256=stage_sha)
    with pointer.open("x") as f:
        json.dump(record, f)
    claims = modal.Dict.from_name("sd-eagle3-attack-asset-claims-v1", create_if_missing=True)
    if not claims.put(stage_sha, record, skip_if_exists=True):
        raise RuntimeError("permanent asset claim exists")
    volume = modal.Volume.from_name("sd-eagle3-model-cache-v1", create_if_missing=True)
    image = modal.Image.debian_slim(python_version="3.12").add_local_dir(stage, "/opt/eagle-assets")
    app = modal.App("sd-eagle3-full-attack-assets-v1")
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
            remote_run_dir="/eagle3-provisioning/" + run_id,
            volume="sd-eagle3-model-cache-v1",
            monitoring_required=True,
        )
        pointer.write_text(json.dumps(record, indent=2))
        print(json.dumps(record), flush=True)

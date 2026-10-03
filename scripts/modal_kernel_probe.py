"""Bounded launcher for the preregistered experiment in gdn_kernel_probe.py.

Print a plan without spending: python scripts/modal_kernel_probe.py
Approved launch:
    MODAL_PROFILE=ipritamdash modal run --detach \\
      scripts/modal_kernel_probe.py::app.modal_main --approve-spend
Results: sd-prototype-v1:/kernel-results/RUN_ID. No model weights are loaded.
One H100, 4 CPUs, 16 GiB RAM, 600s work limit, 900s platform limit, zero retries.
At the previously inspected rates this is below the larger prototype's roughly
$2.32 / 30-minute compute envelope, but it is not an enforced dollar cap.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any

IMAGE = "lmsysorg/sglang@sha256:2dbe4c7f53230b09aaa8fa41891c13c51d9d2e253f486a70822aaf08783fff75"
FILES = ("scripts/modal_kernel_probe.py", "scripts/gdn_kernel_probe.py",
         "src/specdec_robustness/gdn_reference.py", "src/specdec_robustness/__init__.py",
         "src/specdec_robustness/metrics/__init__.py",
         "src/specdec_robustness/metrics/acceptance.py",
         "src/specdec_robustness/metrics/losslessness.py")
ROOT = Path("/opt/kernel-probe")
VOLUME = "sd-prototype-v1"
worker: Any = None
volume: Any = None
app: Any = None


def plan() -> dict[str, Any]:
    return {"image": IMAGE, "gpu": "H100!", "cpu": 4, "memory_mib": 16384,
            "work_deadline_seconds": 600, "platform_timeout_seconds": 900,
            "retries": 0, "max_containers": 1, "volume": VOLUME,
            "compute_started": False, "full_model_validated": False,
            "scope": "unchanged GDN kernels; one head and one token; synthetic operands"}


def manifest(root: Path) -> dict[str, str]:
    result = {}
    for name in FILES:
        path = root / name
        if path.is_symlink() or not path.is_file():
            raise ValueError("staged sources must be regular files")
        result[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def execute(source: dict[str, Any], approve_spend: bool) -> dict[str, str]:
    if not approve_spend or volume is None:
        raise ValueError("requires --approve-spend and a configured volume")
    destination = Path("/data/kernel-results") / source["run_id"]
    destination.mkdir(parents=True, exist_ok=False)
    status = {"status": "starting", "full_model_validated": False}
    try:
        write_json(destination / "source.json", source)
        write_json(destination / "plan.json", plan())
        if source["files"] != manifest(ROOT):
            raise ValueError("staged source hashes differ from submission")
        # Retain exact diagnostic implementation as well as installed kernel sources.
        for name in FILES:
            copy = destination / "probe-source" / name
            copy.parent.mkdir(parents=True, exist_ok=True)
            copy.write_bytes((ROOT / name).read_bytes())
        write_json(destination / "status.json", status)
        volume.commit()
        with (destination / "worker.log").open("w") as log:
            subprocess.run(
                [sys.executable, str(ROOT / "scripts/gdn_kernel_probe.py"),
                 "--output", str(destination / "evidence")],
                stdout=log, stderr=subprocess.STDOUT, check=True, timeout=600,
            )
        status["status"] = "diagnostic_collection_complete"
        return {"run_id": source["run_id"], "status": str(status["status"])}
    finally:
        if status["status"] != "diagnostic_collection_complete":
            status["status"] = "failed"
        write_json(destination / "status.json", status)
        volume.commit()


def modal_main(approve_spend: bool = False) -> None:
    if not approve_spend or worker is None or "--detach" not in sys.argv:
        raise ValueError("requires --approve-spend and modal run --detach")
    root = Path(__file__).resolve().parents[1]
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, check=True,
                            capture_output=True, text=True, timeout=5).stdout.strip()
    run_id = time.strftime("%Y%m%d-%H%M%S", time.gmtime()) + "-" + uuid.uuid4().hex[:8]
    source = {"run_id": run_id, "git_commit": commit, "files": manifest(root)}
    receipt = {"status": "submitting", "app_id": app.app_id,
               "profile": os.environ.get("MODAL_PROFILE"), "source": source,
               "remote_run_dir": "/kernel-results/" + run_id, "volume": VOLUME,
               "plan": plan()}
    path = root / "runs" / ("modal-kernel-launch-" + run_id + ".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, receipt)
    call = worker.spawn(source, True)
    receipt.update(status="submitted", call_id=call.object_id)
    print(json.dumps(receipt), flush=True)
    write_json(path, receipt)


def define_modal_app() -> Any:
    global worker, volume
    import modal  # type: ignore[import-not-found]

    defined_app = modal.App("sd-gdn-kernel-probe")
    if ("--approve-spend" in sys.argv and "--detach" in sys.argv) or not modal.is_local():
        volume = modal.Volume.from_name(VOLUME, create_if_missing=False)
        image = modal.Image.from_registry(IMAGE).entrypoint([]).env({
            "PYTHONPATH": "/opt/kernel-probe/src:/opt/kernel-probe/scripts",
            "PYTHONUNBUFFERED": "1",
        })
        root = Path(__file__).resolve().parents[1]
        for name in FILES:
            image = image.add_local_file(root / name, str(ROOT / name))
        worker = defined_app.function(
            image=image, gpu="H100!", cpu=4, memory=16384, timeout=900,
            max_containers=1, retries=0, scaledown_window=2,
            volumes={"/data": volume}, include_source=False, serialized=False,
        )(execute)
    defined_app.local_entrypoint()(modal_main)
    return defined_app


if __name__ == "__main__":
    print(json.dumps(plan(), indent=2))
else:
    app = define_modal_app()

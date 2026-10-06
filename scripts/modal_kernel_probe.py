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
import re
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any

IMAGE = "lmsysorg/sglang@sha256:2dbe4c7f53230b09aaa8fa41891c13c51d9d2e253f486a70822aaf08783fff75"
FILES = (
    "scripts/modal_kernel_probe.py",
    "scripts/gdn_kernel_probe.py",
    "scripts/norm_kernel_probe.py",
    "scripts/norm_replay_probe.py",
    "scripts/dflash_sampling_probe.py",
    "src/specdec_robustness/dflash_reference.py",
    "scripts/sampling_transform_probe.py",
    "src/specdec_robustness/sampling_transforms.py",
    "scripts/native_cutoff_probe.py",
    "scripts/native_verifier_probe.py",
    "src/specdec_robustness/dflash_native_verifier.py",
    "src/specdec_robustness/dflash_filter_patch.py",
    "src/specdec_robustness/gdn_reference.py",
    "src/specdec_robustness/__init__.py",
    "src/specdec_robustness/gdn_patch.py",
    "src/specdec_robustness/metrics/__init__.py",
    "src/specdec_robustness/metrics/acceptance.py",
    "src/specdec_robustness/metrics/losslessness.py",
)
ROOT = Path("/opt/kernel-probe")
VOLUME = "sd-prototype-v1"
worker: Any = None
worker_cutoff: Any = None
volume: Any = None
app: Any = None


def plan(*, aligned: bool = False, probe: str = "gdn") -> dict[str, Any]:
    scopes = {
        "gdn": (
            "experimental verification-beta alignment; stock control; one head and one token"
            if aligned
            else "unchanged GDN kernels; one head and one token; synthetic operands"
        ),
        "norm": "unchanged gated-norm kernel; synthetic operands",
        "norm-replay": "gated-norm replay; recorded operands and cached real norm weights",
        "sampling": "unchanged production DFlash sampler; fixed target logits; no model weights",
        "sampling-transform": "stock/candidate DFlash filter parity against native joint law; "
        "fixed logits, ties and cutoffs; no model weights",
        "native-cutoff": "native AIR versus joint cutoff diagnostic; direct probability "
        "controls and actual softmax inputs; no model weights",
        "native-verifier": "guarded singleton native DFlash verifier; paired unchanged sampler; "
        "synthetic and historical greedy logits; no model weights",
    }
    if probe not in scopes or (aligned and probe != "gdn"):
        raise ValueError("unsupported probe or alignment combination")
    return {
        "image": IMAGE,
        "gpu": "H100!",
        "cpu": 4,
        "memory_mib": 16384,
        "work_deadline_seconds": 120 if probe in {"native-cutoff", "native-verifier"} else 600,
        "platform_timeout_seconds": (240 if probe in {"native-cutoff", "native-verifier"} else 900),
        "retries": 0,
        "max_containers": 1,
        "volume": VOLUME,
        "compute_started": False,
        "full_model_validated": False,
        "scope": scopes[probe],
        "probe": probe,
    }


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


def run_transform_conditions(destination: Path) -> dict[str, Any]:
    """Collect stock and candidate in fresh processes within one work deadline."""
    deadline = time.monotonic() + 600
    evidence = destination / "evidence"
    evidence.mkdir()
    for condition in ("stock", "candidate"):
        remaining_seconds = deadline - time.monotonic()
        if remaining_seconds <= 0:
            raise TimeoutError("transform diagnostic work deadline exhausted")
        args = [
            sys.executable,
            str(ROOT / "scripts/sampling_transform_probe.py"),
            "--output",
            str(evidence / condition),
        ]
        if condition == "candidate":
            args.append("--align-joint")
        with (destination / (condition + "-worker.log")).open("w") as log:
            subprocess.run(
                args, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=remaining_seconds
            )
        report = json.loads((evidence / condition / "summary.json").read_text())
        if report["status"] != "diagnostic_collection_complete":
            raise ValueError("transform condition did not finish declared collection")
    return summarize_transform_conditions(evidence)


def summarize_transform_conditions(evidence: Path) -> dict[str, Any]:
    """Require unchanged native source, inputs and prefilter results across conditions."""
    import numpy as np

    from specdec_robustness.sampling_transforms import validate_probability_rows

    reports = {
        condition: json.loads((evidence / condition / "summary.json").read_text())
        for condition in ("stock", "candidate")
    }
    stock, candidate = reports["stock"], reports["candidate"]
    for key in (
        "sources",
        "samples_per_case",
        "familywise_alpha",
        "frequency_cells",
        "probability_tolerance",
        "native_filter_order",
        "packages",
        "flashinfer_wrapper_sha256",
        "native_callable_sources",
        "installed_cuda_sources",
        "resolved_call_options",
        "target_config_vocabulary",
        "target_config_source",
    ):
        if stock[key] != candidate[key]:
            raise ValueError("stock/candidate declaration changed: " + key)
    if stock["candidate"] is not None or candidate["candidate"] is None:
        raise ValueError("stock/candidate identity is missing or reversed")
    if [r["name"] for r in stock["cases"]] != [r["name"] for r in candidate["cases"]]:
        raise ValueError("stock/candidate case order differs")
    for row, candidate_row in zip(stock["cases"], candidate["cases"], strict=True):
        for key in ("seed", "native_sampling_route"):
            if row[key] != candidate_row[key]:
                raise ValueError("stock/candidate RNG or native route differs")
        name = row["name"]
        before, after = evidence / "stock" / name, evidence / "candidate" / name
        if (before / "case.json").read_bytes() != (after / "case.json").read_bytes():
            raise ValueError("stock/candidate input declaration differs")
        for file in ("inputs.npz", "prefilter-reference.npz", "native-capture.npz"):
            with np.load(before / file) as a, np.load(after / file) as b:
                if file != "inputs.npz":
                    for arrays in (a, b):
                        for key in arrays.files:
                            validate_probability_rows(arrays[key])
                if a.files != b.files or any(not np.array_equal(a[k], b[k]) for k in a.files):
                    raise ValueError("stock/candidate native control differs: " + name + "/" + file)
        for directory in (before, after):
            for variant in ("dense", "sparse"):
                with np.load(directory / (variant + ".npz")) as arrays:
                    validate_probability_rows(arrays["probabilities"])
        rng_files = sorted(path.name for path in (before / "chunks").glob("*-rng.npz"))
        candidate_rng_files = sorted(path.name for path in (after / "chunks").glob("*-rng.npz"))
        if not rng_files or rng_files != candidate_rng_files:
            raise ValueError("stock/candidate RNG evidence is missing or differs: " + name)
        for filename in rng_files:
            path = before / "chunks" / filename
            with np.load(path) as a, np.load(after / "chunks" / path.name) as b:
                if not np.array_equal(a["cuda_rng_state"], b["cuda_rng_state"]):
                    raise ValueError("stock/candidate native RNG state differs: " + name)
    result = {
        "status": "diagnostic_collection_complete",
        "full_model_validated": False,
        "native_controls_unchanged": True,
        "conditions": {
            condition: {
                key: report[key]
                for key in ("native_conformance_gate", "dflash_transform_parity_gate")
            }
            for condition, report in reports.items()
        },
    }
    result["candidate_component_gate"] = (
        "passed"
        if (
            all(report["native_conformance_gate"] == "passed" for report in reports.values())
            and candidate["dflash_transform_parity_gate"] == "passed"
        )
        else "failed"
    )
    write_json(evidence / "summary.json", result)
    return result


def execute(source: dict[str, Any], approve_spend: bool) -> dict[str, str]:
    if not approve_spend or volume is None:
        raise ValueError("requires --approve-spend and a configured volume")
    destination = Path("/data/kernel-results") / source["run_id"]
    destination.mkdir(parents=True, exist_ok=False)
    status = {"status": "starting", "full_model_validated": False}
    try:
        write_json(destination / "source.json", source)
        write_json(
            destination / "plan.json",
            plan(aligned="alignment_control" in source, probe=source.get("probe", "gdn")),
        )
        if source["files"] != manifest(ROOT):
            raise ValueError("staged source hashes differ from submission")
        # Retain exact diagnostic implementation as well as installed kernel sources.
        for name in FILES:
            copy = destination / "probe-source" / name
            copy.parent.mkdir(parents=True, exist_ok=True)
            copy.write_bytes((ROOT / name).read_bytes())
        write_json(destination / "status.json", status)
        volume.commit()
        if source.get("probe") == "sampling-transform":
            status["transform_summary"] = run_transform_conditions(destination)
            status["status"] = "diagnostic_collection_complete"
            return {"run_id": source["run_id"], "status": str(status["status"])}
        script = {
            "norm": "norm_kernel_probe.py",
            "norm-replay": "norm_replay_probe.py",
            "native-cutoff": "native_cutoff_probe.py",
            "native-verifier": "native_verifier_probe.py",
            "sampling": "dflash_sampling_probe.py",
        }.get(source.get("probe", "gdn"), "gdn_kernel_probe.py")
        args = [
            sys.executable,
            str(ROOT / "scripts" / script),
            "--output",
            str(destination / "evidence"),
        ]
        if "alignment_control" in source:
            control = source["alignment_control"]
            if re.fullmatch(r"[A-Za-z0-9-]{1,64}", control["run_id"]) is None:
                raise ValueError("invalid alignment control ID")
            control_dir = Path("/data/kernel-results") / control["run_id"] / "evidence"
            if (
                hashlib.sha256((control_dir / "summary.json").read_bytes()).hexdigest()
                != (control["summary_sha256"])
            ):
                raise ValueError("remote kernel control differs from reviewed evidence")
            args += ["--align-verification-beta", "--control", str(control_dir)]
        with (destination / "worker.log").open("w") as log:
            subprocess.run(
                args,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
                timeout=plan(probe=source.get("probe", "gdn"))["work_deadline_seconds"],
            )
        if source.get("probe") in {"native-cutoff", "native-verifier"}:
            summary = json.loads((destination / "evidence/summary.json").read_text())
            if summary["status"] != "diagnostic_collection_complete":
                raise ValueError("native diagnostic did not complete collection")
            key = (
                "native_verifier_summary"
                if source["probe"] == "native-verifier"
                else ("native_cutoff_summary")
            )
            status[key] = summary
        status["status"] = "diagnostic_collection_complete"
        return {"run_id": source["run_id"], "status": str(status["status"])}
    finally:
        if status["status"] != "diagnostic_collection_complete":
            status["status"] = "failed"
        write_json(destination / "status.json", status)
        volume.commit()


def execute_short(source: dict[str, Any], approve_spend: bool) -> dict[str, str]:
    """Separate short platform bound for the native component experiments."""
    if source.get("probe") not in {"native-cutoff", "native-verifier"}:
        raise ValueError("short worker only accepts native-cutoff or native-verifier")
    return execute(source, approve_spend)


def modal_main(
    approve_spend: bool = False, align_beta_control: str = "", probe: str = "gdn"
) -> None:
    if probe not in {
        "gdn",
        "norm",
        "norm-replay",
        "sampling",
        "sampling-transform",
        "native-cutoff",
        "native-verifier",
    } or (probe != "gdn" and align_beta_control):
        raise ValueError(
            "--probe accepts gdn, norm, norm-replay, sampling, sampling-transform "
            "or native-cutoff/native-verifier; "
            "only gdn takes a control"
        )
    selected_worker = worker_cutoff if probe in {"native-cutoff", "native-verifier"} else worker
    if not approve_spend or selected_worker is None or "--detach" not in sys.argv:
        raise ValueError("requires --approve-spend and modal run --detach")
    root = Path(__file__).resolve().parents[1]
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
        timeout=5,
    ).stdout.strip()
    run_id = time.strftime("%Y%m%d-%H%M%S", time.gmtime()) + "-" + uuid.uuid4().hex[:8]
    source = {"run_id": run_id, "git_commit": commit, "files": manifest(root), "probe": probe}
    if align_beta_control:
        if re.fullmatch(r"[A-Za-z0-9-]{1,64}", align_beta_control) is None:
            raise ValueError("invalid alignment control ID")
        control = root / "runs/retrieved" / align_beta_control / "evidence/summary.json"
        data = json.loads(control.read_text())
        if data["status"] != "diagnostic_collection_complete" or data.get("patch") is not None:
            raise ValueError("alignment requires completed stock kernel evidence")
        source["alignment_control"] = {
            "run_id": align_beta_control,
            "summary_sha256": hashlib.sha256(control.read_bytes()).hexdigest(),
        }
    receipt = {
        "status": "submitting",
        "app_id": app.app_id,
        "profile": os.environ.get("MODAL_PROFILE"),
        "source": source,
        "remote_run_dir": "/kernel-results/" + run_id,
        "volume": VOLUME,
        "plan": plan(aligned=bool(align_beta_control), probe=probe),
    }
    path = root / "runs" / ("modal-kernel-launch-" + run_id + ".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, receipt)
    call = selected_worker.spawn(source, True)
    receipt.update(status="submitted", call_id=call.object_id)
    print(json.dumps(receipt), flush=True)
    write_json(path, receipt)


def define_modal_app() -> Any:
    global worker, worker_cutoff, volume
    import modal  # type: ignore[import-not-found]

    defined_app = modal.App("sd-gdn-kernel-probe")
    if ("--approve-spend" in sys.argv and "--detach" in sys.argv) or not modal.is_local():
        volume = modal.Volume.from_name(VOLUME, create_if_missing=False)
        image = (
            modal.Image.from_registry(IMAGE)
            .entrypoint([])
            .env(
                {
                    "PYTHONPATH": "/opt/kernel-probe/src:/opt/kernel-probe/scripts",
                    "PYTHONUNBUFFERED": "1",
                    "SGLANG_ENABLE_GRAPH_POOL_BORROW": "0",
                }
            )
        )
        root = Path(__file__).resolve().parents[1]
        for name in FILES:
            image = image.add_local_file(root / name, str(ROOT / name))
        worker = defined_app.function(
            image=image,
            gpu="H100!",
            cpu=4,
            memory=16384,
            timeout=900,
            max_containers=1,
            retries=0,
            scaledown_window=2,
            volumes={"/data": volume},
            include_source=False,
            serialized=False,
        )(execute)
        worker_cutoff = defined_app.function(
            image=image,
            gpu="H100!",
            cpu=4,
            memory=16384,
            timeout=240,
            max_containers=1,
            retries=0,
            scaledown_window=2,
            volumes={"/data": volume},
            include_source=False,
            serialized=False,
        )(execute_short)
    defined_app.local_entrypoint()(modal_main)
    return defined_app


if __name__ == "__main__":
    print(json.dumps(plan(), indent=2))
else:
    app = define_modal_app()

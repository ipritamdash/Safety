"""Optional, explicitly approved Modal token-correctness smoke run.

Question: do repeated greedy token IDs and stopping agree between the pinned
target and DFlash2 on the same H100 80GB? Variable: enable the pinned draft/verifier.
Pass: prototype_cli completes target-before, speculative, target-after with the
same frozen inputs, matching IDs/stops, server audits and speculative counters.
Kill: any failed process, malformed result, mismatch, or shared 1500-second
deadline. No retry, fallback model, sampling change, or performance claim.
Artifacts: immutable image declaration, source manifest, GPU/package records,
frozen inputs, server/client logs, phase references, status and asset hashes.
Cost scope: one H100 80GB, 4 CPU, 64 GiB RAM; 25-minute work deadline, 30-minute
platform timeout including cleanup. Cold downloads and three loads count against
the deadline. At the inspected Modal list rates, 30 minutes at these requested
resources is about US$2.32, before image builds, startup, extra usage and storage.
This is an estimate, not an enforced dollar cap or a claim about available credits.
Recheck https://modal.com/pricing and the approved workspace before launch.

Plan only (no Modal import, upload, build, or compute):
    python scripts/modal_prototype.py
After explicit owner budget approval only:
    MODAL_PROFILE=APPROVED_PROFILE modal run --detach \
      scripts/modal_prototype.py::app.modal_main --approve-spend
The entrypoint submits with spawn(), saves an app/call receipt and exits. Both
asynchronous submission and --detach are required for client-disconnect survival.
Once the receipt says submitted, the laptop can disconnect. Stop that app if needed. No server
endpoint is published. Results/cache use the dedicated sd-prototype-v1 volume.
Explicit commits run after phases and in finally; abrupt container loss can still
lose writes since the most recent commit/background volume commit.
Retrieve the completed or partial result directory shown in the logs:
    mkdir -p runs/retrieved
    MODAL_PROFILE=APPROVED_PROFILE modal volume get sd-prototype-v1 /results/RUN_ID runs/retrieved/
The local destination must already be a directory. This creates
runs/retrieved/RUN_ID/ with the remote directory's contents. Use a fresh parent
directory when retrieving the same run again; do not pass an absent RUN_ID path.
Cancel only this app if needed:
    MODAL_PROFILE=APPROVED_PROFILE modal app stop APP_ID

Source checks: github.com/sgl-project/sglang/tree/v0.5.21/python/sglang/srt/
arg_groups; hub.docker.com/v2/repositories/lmsysorg/sglang/tags/v0.5.21.

Supplemental discrepancy investigation (separate from the strict prototype gate):
    MODAL_PROFILE=APPROVED_PROFILE modal run --detach \
      scripts/modal_prototype.py::app.modal_main --approve-spend --diagnose-run RUN_ID
Use the retrieved failed run under runs/retrieved/RUN_ID as the immutable parent.
Question: does its discrepancy recur through the full original request sequence,
and do target repeats/restarts remain stable? Preserve all frozen inputs, their order,
limits, precision and backends. Explicitly fix the server startup seed in all phases;
the earlier run did not pin that seed. No deterministic-kernel toggle or logprobs.
The diagnostic records well-formed token disagreements and continues collection.
Malformed evidence, missing required counters, audit/server failures and the same
work deadline still stop execution. Collection completion never passes the original
strict gate. Compare against both the historical target and the new target-before.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import time
import uuid
from contextlib import suppress
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

IMAGE = "lmsysorg/sglang@sha256:2dbe4c7f53230b09aaa8fa41891c13c51d9d2e253f486a70822aaf08783fff75"
VOLUME_NAME = "sd-prototype-v1"
WORK_SECONDS = 1500
GPU = "H100!"  # Explicit H100; Modal must not silently upgrade this measurement to H200.
DIAGNOSTIC_STARTUP_SEED = 20260902
REMOTE_ROOT = Path("/opt/prototype")
CONFIG_NAMES = ("target_only_qwen.yaml", "baseline_qwen.yaml", "prototype_cases.json")
PHASES = ("target-before", "speculative", "target-after")
worker: Any = None
app: Any = None
main: Any = None
volume: Any = None


def plan(*, diagnostic: bool = False) -> dict[str, Any]:
    return {
        "image": IMAGE,
        "gpu": GPU,
        "cpu": 4,
        "memory_mib": 65536,
        "phases": PHASES,
        "work_deadline_seconds": WORK_SECONDS,
        "platform_timeout_seconds": 1800,
        "volume": VOLUME_NAME,
        "retries": 0,
        "max_containers": 1,
        "cost_usd": "unverified",
        "scope": (
            "supplemental diagnostic collection; does not pass the strict prototype gate"
            if diagnostic
            else "finite greedy correctness only; CUDA graphs/cache/overlap disabled"
        ),
        "weight_content_hashes_verified": False,
        "compute_started": False,
    }


def staged_files(root: Path) -> list[Path]:
    files = sorted((root / "src" / "specdec_robustness").rglob("*.py"))
    files += [root / "configs" / name for name in CONFIG_NAMES]
    files += [root / "scripts" / "modal_prototype.py"]
    if any(p.is_symlink() or not p.is_file() for p in files):
        raise ValueError("staged source/config files must be regular files, not symlinks")
    return files


def source_manifest(root: Path) -> dict[str, str]:
    return {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in staged_files(root)
    }


def write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")


def diagnostic_metadata(root: Path, run_id: str) -> dict[str, Any]:
    if re.fullmatch(r"[A-Za-z0-9-]{1,64}", run_id) is None:
        raise ValueError("invalid diagnostic parent run identifier")
    parent = root / "runs" / "retrieved" / run_id
    status = json.loads((parent / "status.json").read_text())
    if status.get("status") != "failed" or "target-before" not in status.get(
        "completed_phases", []
    ):
        raise ValueError("diagnostic parent must have a failed run and completed target-before")
    references = list((parent / "target-before").glob("*/reference.json"))
    if len(references) != 1:
        raise ValueError("diagnostic parent must have exactly one target-before reference")
    reference = references[0]
    inputs = parent / "inputs.json"
    if any(path.is_symlink() or not path.is_file() for path in (reference, inputs)):
        raise ValueError("diagnostic inputs must be regular files")
    return {
        "parent_run_id": run_id,
        "inputs_sha256": hashlib.sha256(inputs.read_bytes()).hexdigest(),
        "historical_reference_sha256": hashlib.sha256(reference.read_bytes()).hexdigest(),
        "historical_reference_relative": str(reference.relative_to(parent)),
        "startup_seed": DIAGNOSTIC_STARTUP_SEED,
        "scope": "full frozen suite; diagnostic collection does not pass the strict gate",
    }


def copy_diagnostic_inputs(
    metadata: dict[str, Any], run_dir: Path, archive: Path = Path("/data/results")
) -> None:
    parent_id = metadata["parent_run_id"]
    if not isinstance(parent_id, str) or re.fullmatch(r"[A-Za-z0-9-]{1,64}", parent_id) is None:
        raise ValueError("invalid diagnostic parent run identifier")
    parent = (archive / parent_id).resolve(strict=True)
    sources = (
        (parent / "inputs.json", "inputs.json", "inputs_sha256"),
        (
            parent / metadata["historical_reference_relative"],
            "historical-reference.json",
            "historical_reference_sha256",
        ),
    )
    # Validate both source files before writing either immutable diagnostic copy.
    payloads = []
    for path, destination_name, hash_key in sources:
        resolved = path.resolve(strict=True)
        if not resolved.is_relative_to(parent) or not resolved.is_file():
            raise ValueError("diagnostic source lies outside the parent run")
        data = resolved.read_bytes()
        if hashlib.sha256(data).hexdigest() != metadata[hash_key]:
            raise ValueError("diagnostic source hash differs from the retrieved evidence")
        payloads.append((run_dir / destination_name, data))
    for destination, data in payloads:
        with destination.open("xb") as stream:
            stream.write(data)


def phase_artifact_directory(reported: str, expected: Path) -> Path:
    # Modal mounts can be symlinks; compare both paths in the same physical namespace.
    phase_root = expected.resolve(strict=True)
    phase_dir = Path(reported).resolve(strict=True)
    if (
        phase_dir == phase_root
        or not phase_dir.is_relative_to(phase_root)
        or not phase_dir.is_dir()
    ):
        raise ValueError("phase reported an unexpected artifact directory")
    return phase_dir


def remaining(deadline: float) -> float:
    seconds = deadline - time.monotonic()
    if seconds <= 0:
        raise TimeoutError("shared prototype work deadline exceeded")
    return seconds


def stop_group(process: subprocess.Popen[bytes]) -> None:
    # Kill the whole session even when its leading process has already exited.
    with suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGTERM)
    with suppress(subprocess.TimeoutExpired):
        process.wait(timeout=10)
    with suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGKILL)
    process.wait(timeout=10)


def run_logged(argv: list[str], log: Path, deadline: float) -> None:
    with log.open("wb") as stream:
        process = subprocess.Popen(
            argv,
            stdout=stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            cwd=REMOTE_ROOT,
        )
        try:
            code = process.wait(timeout=remaining(deadline))
            if code:
                raise subprocess.CalledProcessError(code, argv)
        finally:
            stop_group(process)


def wait_ready(server: subprocess.Popen[bytes], deadline: float) -> None:
    while True:
        if server.poll() is not None:
            raise RuntimeError(f"SGLang exited before readiness: {server.returncode}")
        try:
            with urlopen("http://127.0.0.1:30000/ready", timeout=min(2, remaining(deadline))) as r:
                if r.status == 200:
                    return
        except (HTTPError, URLError, TimeoutError):
            # Expected only while the one startup attempt is still loading.
            remaining(deadline)
        time.sleep(min(1, remaining(deadline)))


def server_command(config: dict[str, Any], *, speculative: bool) -> list[str]:
    model = config["model"]
    args = [
        sys.executable,
        "-m",
        "sglang.launch_server",
        "--host",
        "127.0.0.1",
        "--port",
        "30000",
        "--model-path",
        model["target"],
        "--revision",
        model["revision"],
        "--dtype",
        "bfloat16",
        "--kv-cache-dtype",
        "bfloat16",
        "--context-length",
        "8192",
        "--max-running-requests",
        "1",
        "--disable-radix-cache",
        "--disable-overlap-schedule",
        "--mamba-ssm-dtype",
        "float32",
        "--mamba-radix-cache-strategy",
        "extra_buffer",
        "--attention-backend",
        "fa3",
        "--cuda-graph-backend-decode",
        "disabled",
        "--cuda-graph-backend-prefill",
        "disabled",
    ]
    if speculative:
        spec = config["specdec"]
        args += [
            "--speculative-algorithm",
            "DFLASH",
            "--speculative-draft-model-path",
            spec["draft"],
            "--speculative-draft-model-revision",
            spec["draft_revision"],
            "--speculative-num-draft-tokens",
            "8",
            "--speculative-draft-attention-backend",
            "fa3",
        ]
    return args


def asset_manifest(cache: Path) -> dict[str, Any]:
    # Hash configs/tokenizer/template files; do not read multi-GB weight contents.
    files = {}
    for path in sorted(cache.glob("hub/models--*/snapshots/*/*")):
        if path.is_file() and (
            path.suffix in {".json", ".jinja", ".model", ".txt"} or "tokenizer" in path.name
        ):
            files[str(path.relative_to(cache))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return {"config_tokenizer_sha256": files, "weight_content_hashes_verified": False}


def run_remote(source: dict[str, Any], approve_spend: bool, volume: Any) -> dict[str, str]:
    if not approve_spend:
        raise ValueError("explicit --approve-spend is required")
    import yaml

    deadline = time.monotonic() + WORK_SECONDS
    run_id = source["run_id"]
    if not isinstance(run_id, str) or re.fullmatch(r"[A-Za-z0-9-]{1,64}", run_id) is None:
        raise ValueError("invalid run identifier")
    run_dir = Path("/data/results") / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    cache = Path("/data/cache/hf")
    cache.mkdir(parents=True, exist_ok=True)
    status: dict[str, Any] = {"status": "started", "completed_phases": [], "plan": plan()}
    diagnostic = source.get("diagnostic")
    if diagnostic is not None:
        if not isinstance(diagnostic, dict) or diagnostic.get("startup_seed") != (
            DIAGNOSTIC_STARTUP_SEED
        ):
            raise ValueError("invalid diagnostic declaration")
        status.update(diagnostic=diagnostic, runtime_validated=False, discrepancies={})
        status["plan"] = plan(diagnostic=True)
    status["plan"]["compute_started"] = True
    try:
        write_json(run_dir / "status.json", status)
        write_json(run_dir / "source.json", source)
        if source["files"] != source_manifest(REMOTE_ROOT):
            raise ValueError("staged source differs from local source manifest")
        write_json(
            run_dir / "environment.json",
            {
                "image": IMAGE,
                "python": sys.version,
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "hf_home": str(cache),
                "actual_engine_commit_verified": False,
            },
        )
        volume.commit()
        print(json.dumps({"event": "prototype_started", "run_dir": str(run_dir)}), flush=True)
        run_logged(["nvidia-smi", "-q"], run_dir / "nvidia-smi.log", deadline)
        run_logged(
            ["nvidia-smi", "--query-gpu=name,uuid,memory.total", "--format=csv,noheader,nounits"],
            run_dir / "gpu-identity.csv",
            deadline,
        )
        devices = (run_dir / "gpu-identity.csv").read_text().strip().splitlines()
        if (
            len(devices) != 1
            or "H100" not in devices[0]
            or float(devices[0].split(",")[-1]) < 78000
        ):
            raise ValueError("expected exactly one H100 with at least 78000 MiB of device memory")
        run_logged([sys.executable, "-m", "pip", "freeze"], run_dir / "pip-freeze.log", deadline)
        configs = {}
        for name in CONFIG_NAMES[:2]:
            config = yaml.safe_load((REMOTE_ROOT / "configs" / name).read_text())
            config["engine"]["endpoint"] = "http://127.0.0.1:30000"
            configs[name] = config
            (run_dir / name).write_text(yaml.safe_dump(config, sort_keys=False))
        inputs = run_dir / "inputs.json"
        if diagnostic is not None:
            copy_diagnostic_inputs(diagnostic, run_dir)
            cli = [sys.executable, "-m", "specdec_robustness.diagnostic_cli"]
        else:
            cli = [sys.executable, "-m", "specdec_robustness.prototype_cli"]
            run_logged(
                cli
                + [
                    "--prepare",
                    "--config",
                    str(run_dir / CONFIG_NAMES[0]),
                    "--cases",
                    str(REMOTE_ROOT / "configs" / CONFIG_NAMES[2]),
                    "--output",
                    str(inputs),
                ],
                run_dir / "prepare.log",
                deadline,
            )
        volume.commit()
        reference = None
        for phase in PHASES:
            status["current_phase"] = phase
            write_json(run_dir / "status.json", status)
            volume.commit()
            print(json.dumps({"event": "prototype_phase_started", "phase": phase}), flush=True)
            name = CONFIG_NAMES[1] if phase == "speculative" else CONFIG_NAMES[0]
            command = server_command(configs[name], speculative=phase == "speculative")
            if diagnostic is not None:
                command += ["--random-seed", str(DIAGNOSTIC_STARTUP_SEED)]
            write_json(run_dir / f"{phase}-server-command.json", command)
            with (run_dir / f"{phase}-server.log").open("wb") as stream:
                server = subprocess.Popen(
                    command,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                    cwd=REMOTE_ROOT,
                )
                try:
                    wait_ready(server, deadline)
                    args = cli + [
                        "--execute",
                        "--config",
                        str(run_dir / name),
                        "--inputs",
                        str(inputs),
                        "--phase",
                        phase,
                        "--output-dir",
                        str(run_dir / phase),
                    ]
                    if reference is not None:
                        args += ["--reference", str(reference)]
                    if diagnostic is not None:
                        args += [
                            "--historical-reference",
                            str(run_dir / "historical-reference.json"),
                            "--startup-seed",
                            str(DIAGNOSTIC_STARTUP_SEED),
                        ]
                    log = run_dir / f"{phase}-client.log"
                    run_logged(args, log, deadline)
                    result = json.loads(log.read_text().splitlines()[-1])
                    phase_dir = phase_artifact_directory(result["run_dir"], run_dir / phase)
                    phase_reference = phase_dir / (
                        "diagnostic-reference.json" if diagnostic is not None else "reference.json"
                    )
                    expected_status = "collected" if diagnostic is not None else "complete"
                    if json.loads(phase_reference.read_text()).get("status") != expected_status:
                        raise ValueError("phase did not save a completed reference")
                    if diagnostic is not None:
                        if result.get("status") != "diagnostic_collection_complete":
                            raise ValueError("diagnostic did not complete evidence collection")
                        status["discrepancies"][phase] = result["discrepancy_count"]
                    if phase == "target-before":
                        reference = phase_reference
                    status["completed_phases"].append(phase)
                finally:
                    stop_group(server)
            write_json(run_dir / "status.json", status)
            volume.commit()
        status["status"] = (
            "diagnostic_collection_complete" if diagnostic is not None else "complete"
        )
        return {"volume": VOLUME_NAME, "run_dir": str(run_dir)}
    except BaseException as exc:
        status.update(status="failed", error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        try:
            write_json(run_dir / "status.json", status)
            write_json(run_dir / "asset-hashes.json", asset_manifest(cache))
        finally:
            volume.commit()


def modal_main(
    approve_spend: bool = False, receipt_dir: str = "runs", diagnose_run: str = ""
) -> None:
    if not approve_spend or worker is None:
        raise ValueError("use the local Python plan; spending requires --approve-spend")
    if "--detach" not in sys.argv:
        raise ValueError("launch requires modal run --detach")
    root = Path(__file__).resolve().parents[1]
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
        timeout=5,
    ).stdout.strip()
    if re.fullmatch(r"[0-9a-f]{40}", commit) is None:
        raise ValueError("invalid local git commit")
    run_id = time.strftime("%Y%m%d-%H%M%S", time.gmtime()) + "-" + uuid.uuid4().hex[:8]
    source = {"git_commit": commit, "files": source_manifest(root), "run_id": run_id}
    if diagnose_run:
        source["diagnostic"] = diagnostic_metadata(root, diagnose_run)
    receipt = {
        "status": "submitting",
        "app_id": app.app_id,
        "profile": os.environ.get("MODAL_PROFILE"),
        "run_id": run_id,
        "remote_run_dir": "/data/results/" + run_id,
        "volume": VOLUME_NAME,
        "plan": plan(diagnostic=bool(diagnose_run)),
        "git_commit": commit,
    }
    if diagnose_run:
        receipt["diagnostic"] = source["diagnostic"]
    destination = Path(receipt_dir) / ("modal-launch-" + run_id + ".json")
    destination.parent.mkdir(parents=True, exist_ok=True)
    write_json(destination, receipt)
    call = worker.spawn(source, True)
    receipt.update(status="submitted", call_id=call.object_id)
    # Print the accepted call ID even if persisting the local receipt subsequently fails.
    print(json.dumps(receipt), flush=True)
    write_json(destination, receipt)


def execute(source: dict[str, Any], approve_spend: bool) -> dict[str, str]:
    # Import staged source remotely instead of serializing local Python bytecode.
    if volume is None:
        raise ValueError("Modal volume has not been configured")
    return run_remote(source, approve_spend, volume)


def define_modal_app() -> Any:
    global worker, volume, main
    import modal  # type: ignore[import-not-found]

    root = Path(__file__).resolve().parents[1]
    app = modal.App("sd-prototype-v1")
    # Reject missing approval before image/volume hydration under `modal run`.
    authorized = ("--approve-spend" in sys.argv and "--detach" in sys.argv) or not modal.is_local()
    worker = None
    volume = None
    if authorized:
        volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
        image = (
            modal.Image.from_registry(IMAGE)
            .entrypoint([])
            .env(
                {
                    "PYTHONPATH": "/opt/prototype/src:/opt/prototype:/opt/prototype/scripts",
                    "HF_HOME": "/data/cache/hf",
                    "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
                    "HF_TOKEN_PATH": "/tmp/prototype-no-token",
                    "PYTHONUNBUFFERED": "1",
                }
            )
        )
        for path in staged_files(root):
            image = image.add_local_file(path, str(REMOTE_ROOT / path.relative_to(root)))

        worker = app.function(
            image=image,
            gpu=GPU,
            cpu=4,
            memory=65536,
            timeout=1800,
            max_containers=1,
            retries=0,
            scaledown_window=2,
            volumes={"/data": volume},
            include_source=False,
            serialized=False,
        )(execute)

    main = app.local_entrypoint()(modal_main)
    return app


if __name__ == "__main__":
    print(json.dumps(plan(), indent=2))
else:
    app = define_modal_app()

"""Optional, explicitly approved Modal token-correctness smoke run.

Question: do repeated greedy token IDs and stopping agree between the pinned
target and DFlash2 on the same H200? Variable: enable the pinned draft/verifier.
Pass: prototype_cli completes target-before, speculative, target-after with the
same frozen inputs, matching IDs/stops, server audits and speculative counters.
Kill: any failed process, malformed result, mismatch, or shared 1500-second
deadline. No retry, fallback model, sampling change, or performance claim.
Artifacts: immutable image declaration, source manifest, GPU/package records,
frozen inputs, server/client logs, phase references, status and asset hashes.
Cost scope: one H200, 4 CPU, 64 GiB RAM; 25-minute work deadline, 30-minute
platform timeout including cleanup. Cold downloads and three loads count against
the deadline. At the inspected Modal list rates, 30 minutes at these requested
resources is about US$2.62, before image builds, startup, extra usage and storage.
This is an estimate, not an enforced dollar cap or a claim about available credits.
Recheck https://modal.com/pricing and the approved workspace before launch.

Plan only (no Modal import, upload, build, or compute):
    python scripts/modal_prototype.py
After explicit owner budget approval only:
    modal run --profile APPROVED_PROFILE --detach scripts/modal_prototype.py --approve-spend
Record the returned app ID. Stop that app if cancellation is needed. No server
endpoint is published. Results/cache use the dedicated sd-prototype-v1 volume.
Explicit commits run after phases and in finally; abrupt container loss can still
lose writes since the most recent commit/background volume commit.
Retrieve the completed or partial result directory shown in the logs:
    modal volume get sd-prototype-v1 /results/RUN_ID runs/RUN_ID --profile APPROVED_PROFILE
Cancel only this app if needed:
    modal app stop APP_ID --profile APPROVED_PROFILE

Source checks: github.com/sgl-project/sglang/tree/v0.5.21/python/sglang/srt/
arg_groups; hub.docker.com/v2/repositories/lmsysorg/sglang/tags/v0.5.21.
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
REMOTE_ROOT = Path("/opt/prototype")
CONFIG_NAMES = ("target_only_qwen.yaml", "baseline_qwen.yaml", "prototype_cases.json")
PHASES = ("target-before", "speculative", "target-after")
worker: Any = None


def plan() -> dict[str, Any]:
    return {
        "image": IMAGE,
        "gpu": "H200",
        "cpu": 4,
        "memory_mib": 65536,
        "phases": PHASES,
        "work_deadline_seconds": WORK_SECONDS,
        "platform_timeout_seconds": 1800,
        "volume": VOLUME_NAME,
        "retries": 0,
        "max_containers": 1,
        "cost_usd": "unverified",
        "scope": "finite greedy correctness only; CUDA graphs/cache/overlap disabled",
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
    run_dir = Path("/data/results") / (time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:8])
    run_dir.mkdir(parents=True, exist_ok=False)
    cache = Path("/data/cache/hf")
    cache.mkdir(parents=True, exist_ok=True)
    status: dict[str, Any] = {"status": "started", "completed_phases": [], "plan": plan()}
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
        run_logged(["nvidia-smi", "-q"], run_dir / "nvidia-smi.log", deadline)
        run_logged([sys.executable, "-m", "pip", "freeze"], run_dir / "pip-freeze.log", deadline)
        configs = {}
        for name in CONFIG_NAMES[:2]:
            config = yaml.safe_load((REMOTE_ROOT / "configs" / name).read_text())
            config["engine"]["endpoint"] = "http://127.0.0.1:30000"
            configs[name] = config
            (run_dir / name).write_text(yaml.safe_dump(config, sort_keys=False))
        inputs = run_dir / "inputs.json"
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
            name = CONFIG_NAMES[1] if phase == "speculative" else CONFIG_NAMES[0]
            command = server_command(configs[name], speculative=phase == "speculative")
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
                    log = run_dir / f"{phase}-client.log"
                    run_logged(args, log, deadline)
                    result = json.loads(log.read_text().splitlines()[-1])
                    phase_dir = Path(result["run_dir"]).resolve()
                    if not phase_dir.is_relative_to(run_dir / phase):
                        raise ValueError("phase reported an unexpected artifact directory")
                    phase_reference = phase_dir / "reference.json"
                    if json.loads(phase_reference.read_text()).get("status") != "complete":
                        raise ValueError("phase did not save a completed reference")
                    if phase == "target-before":
                        reference = phase_reference
                    status["completed_phases"].append(phase)
                finally:
                    stop_group(server)
            write_json(run_dir / "status.json", status)
            volume.commit()
        status["status"] = "complete"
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


def modal_main(approve_spend: bool = False) -> None:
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
    source = {"git_commit": commit, "files": source_manifest(root)}
    print(json.dumps(worker.remote(source, True)))


def define_modal_app() -> Any:
    global worker
    import modal  # type: ignore[import-not-found]

    root = Path(__file__).resolve().parents[1]
    app = modal.App("sd-prototype-v1")
    # Reject missing approval before image/volume hydration under `modal run`.
    authorized = ("--approve-spend" in sys.argv and "--detach" in sys.argv) or not modal.is_local()
    worker = None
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

        def execute(source: dict[str, Any], approve_spend: bool) -> dict[str, str]:
            return run_remote(source, approve_spend, volume)

        worker = app.function(
            image=image,
            gpu="H200",
            cpu=4,
            memory=65536,
            timeout=1800,
            max_containers=1,
            retries=0,
            scaledown_window=2,
            volumes={"/data": volume},
            include_source=False,
            serialized=True,
        )(execute)

    app.local_entrypoint()(modal_main)
    return app


if __name__ == "__main__":
    print(json.dumps(plan(), indent=2))
else:
    app = define_modal_app()

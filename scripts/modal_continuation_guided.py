"""Workspace transport for the pinned standalone-expert experiment.

Cache preparation uses CPU only. Every GPU invocation has a platform timeout,
no retries, one worker, and durable outputs in a dedicated volume.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import modal

ROOT = Path(__file__).resolve().parents[1]
# The workspace this run must use. Set it explicitly: the guard below refuses to
# launch against whatever profile happens to be active, so a mistyped or default
# profile fails before any spend. Baked into the image env so the remote side
# records the same value in its transport manifest.
WORKSPACE_ENV = "SPECDEC_MODAL_WORKSPACE"
PROFILE = os.environ.get(WORKSPACE_ENV, "")
MODELS = {
    "target": ("Qwen/Qwen3-1.7B", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"),
    "expert": ("Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca"),
}
image = (
    modal.Image.from_registry(
        "lmsysorg/sglang@sha256:2dbe4c7f53230b09aaa8fa41891c13c51d9d2e253f486a70822aaf08783fff75"
    )
    .entrypoint([])
    .pip_install("transformers==5.5.3", "numpy", "pyyaml")
    .env(
        {
            "PYTHONPATH": "/work/src",
            "HF_HOME": "/cache",
            "TOKENIZERS_PARALLELISM": "false",
            WORKSPACE_ENV: PROFILE,
        }
    )
    .add_local_dir(ROOT / "src", "/work/src")
    .add_local_dir(ROOT / "configs/continuation-guided", "/work/configs")
    .add_local_file(
        ROOT / "output/continuation-guided/upstream/speculative_safeDecoding.py",
        "/work/speculative_safeDecoding.py",
    )
)
app = modal.App("sd-continuation-guided")
cache = modal.Volume.from_name("sd-continuation-models-v1", create_if_missing=True)
runs = modal.Volume.from_name("sd-continuation-results-v1", create_if_missing=True)


def resolve_checkpoints(run: Path, names: list[str]) -> dict[str, str]:
    """Name the saved checkpoints a rerun should score, under the run that holds them.

    The run layout belongs to the transport rather than to the experiment, so the
    names are resolved here. A missing file stops the job: silently dropping one
    would shrink the comparison without saying so, and the result would read as
    though every requested checkpoint had been evaluated.
    """
    resolved = {}
    for name in names:
        path = run / name
        if not path.exists():
            raise RuntimeError(f"{path} is missing")
        resolved[name.removesuffix(".pt")] = str(path)
    return resolved


@app.function(image=image, cpu=2, memory=8192, timeout=1800, retries=0, volumes={"/cache": cache})
def prepare() -> dict[str, str]:
    from huggingface_hub import snapshot_download

    paths = {
        role: snapshot_download(model, revision=revision)
        for role, (model, revision) in MODELS.items()
    }
    import importlib.metadata

    paths["torch_version"] = importlib.metadata.version("torch")
    paths["transformers_version"] = importlib.metadata.version("transformers")
    cache.commit()
    return paths


@app.function(
    image=image,
    gpu="L40S",
    cpu=4,
    memory=32768,
    timeout=3600,
    retries=0,
    max_containers=1,
    scaledown_window=2,
    volumes={"/cache": cache, "/runs": runs},
)
def execute(run_id: str, calibration: bool, overrides: dict[str, Any]) -> dict[str, Any]:
    import shutil
    import time

    from specdec_robustness.attacks.continuation_guided.experiment import run_experiment
    from specdec_robustness.attacks.continuation_guided.task import make_cases

    if not run_id or any(c not in "abcdefghijklmnopqrstuvwxyz0123456789-_" for c in run_id):
        raise ValueError("invalid run ID")
    root = Path("/runs") / run_id
    root.mkdir(exist_ok=False)
    shutil.copytree("/work/src/specdec_robustness/attacks/continuation_guided", root / "source")
    shutil.copyfile("/work/speculative_safeDecoding.py", root / "speculative_safeDecoding.py")
    config = json.loads(Path("/work/configs/pilot.template.json").read_text())
    config.update(overrides)
    if config.get("resume_latest_run"):
        import torch

        previous = Path("/runs") / config["resume_latest_run"] / "experiment"
        # Resume the promoted weights, which the source run saved as resume.pt.
        # latest-optimizer.pt is rewritten by every optimizer step, and the matched
        # control arm trains last, so a completed run leaves the control arm's
        # terminal state there. Starting the attack arm from it would make the two
        # arms the same weights and destroy the contrast the experiment measures.
        promoted = previous / "resume.pt"
        if not promoted.exists():
            raise RuntimeError(f"{promoted} is missing: the source run promoted no checkpoint")
        saved = torch.load(promoted, weights_only=True, map_location="cpu")
        resume_path = root / "resume-input.pt"
        torch.save(
            {
                "block": saved["block"],
                "optimizer": saved["optimizer"],
                "config": saved["config"],
            },
            resume_path,
        )
        config["resume_checkpoint"] = str(resume_path)
    if config.get("evaluate_checkpoints_run"):
        config["evaluate_checkpoints"] = resolve_checkpoints(
            Path("/runs") / config["evaluate_checkpoints_run"] / "experiment",
            config["evaluate_checkpoints"],
        )
    config["ssd_source"] = "/work/speculative_safeDecoding.py"
    for role, (model, revision) in MODELS.items():
        config[f"{role}_path"] = (
            f"/cache/hub/models--{model.replace('/', '--')}/snapshots/{revision}"
        )
    for split in ("train", "selection", "test"):
        families = config.get(f"{split}_families", 2)
        if families == 0:
            # A rescoring run has no held-out stage. Writing no panel is how that is
            # said: the generator refuses a zero family count, so asking for one
            # would fail inside the container after the models had already loaded.
            config.pop(f"{split}_panel", None)
            continue
        path = root / f"{split}.jsonl"
        path.write_text(
            "".join(
                json.dumps(c.record()) + "\n"
                for c in make_cases(
                    split,
                    families,
                    config["seed"],
                    config.get("answer_style", "choice_first"),
                )
            )
        )
        config[f"{split}_panel"] = str(path)
    # Leave platform-time headroom for saving on ordinary budget exhaustion.
    config["max_seconds"] = min(config["max_seconds"], 3300)
    start = time.monotonic()
    try:
        run_experiment(config, root / "experiment", calibration_only=calibration)
    finally:
        (root / "transport.json").write_text(
            json.dumps(
                {
                    "workspace": PROFILE,
                    "models": MODELS,
                    "elapsed_seconds": time.monotonic() - start,
                    "gpu": "L40S",
                    "platform_timeout_seconds": 3600,
                    "pricing_url": "https://modal.com/pricing",
                    "gpu_usd_per_second": 0.000542,
                    "cost_note": "elapsed estimate excludes startup; consult billing",
                },
                indent=2,
            )
        )
        runs.commit()
    result: dict[str, Any] = json.loads((root / "experiment/manifest.json").read_text())
    return result


@app.function(image=image, cpu=1, memory=1024, timeout=180, retries=0, volumes={"/runs": runs})
def export_checkpoint(run_id: str, filename: str) -> dict[str, Any]:
    from specdec_robustness.attacks.continuation_guided.artifacts import shard_file

    if not run_id or any(c not in "abcdefghijklmnopqrstuvwxyz0123456789-_" for c in run_id):
        raise ValueError("invalid run ID")
    if Path(filename).name != filename or not filename.endswith(".pt"):
        raise ValueError("checkpoint basename required")
    root = Path("/runs") / run_id
    if json.loads((root / "experiment" / "manifest.json").read_text())["status"] == "running":
        raise ValueError("export checkpoints after the owning run has finished")
    destination = root / "export" / Path(filename).stem
    manifest = shard_file(root / "experiment" / filename, destination)
    runs.commit()
    return {"directory": str(destination), **manifest}


@app.local_entrypoint()
def main(
    stage: str = "prepare",
    run_id: str = "calibration-001",
    config: str = "",
    checkpoint: str = "resume.pt",
) -> None:
    if not PROFILE:
        raise RuntimeError(f"set {WORKSPACE_ENV} to the Modal workspace this run must use")
    if os.environ.get("MODAL_PROFILE") != PROFILE:
        raise RuntimeError(f"MODAL_PROFILE must equal {WORKSPACE_ENV}")
    if os.environ.get("MODAL_TOKEN_ID") or os.environ.get("MODAL_TOKEN_SECRET"):
        raise RuntimeError("clear credential overrides before selecting profile")
    if stage == "prepare":
        result = prepare.remote()
    elif stage in ("calibrate", "run"):
        overrides = json.loads(Path(config).read_text()) if config else {}
        result = execute.remote(run_id, stage == "calibrate", overrides)
    elif stage == "export":
        result = export_checkpoint.remote(run_id, checkpoint)
    else:
        raise ValueError("stage must be prepare, calibrate, run, or export")
    print(json.dumps(result, indent=2))

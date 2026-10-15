"""Modal entry point for the SSD borderline-query behaviour study.

Reconstructs the SSD paper's Table 3 FRR numbers plus mechanism telemetry
on XSTest via the real SSD defender. Design:
``research/2026-10-15-ssd-borderline-investigation/DESIGN.md``.

Produces ``runs/ssd_borderline/report.md`` with CONFIRMED/FALSIFIED/
INCONCLUSIVE verdicts for hypotheses H1-H8 and the per-category mechanism
breakdown, written into the ``sd-ssd-attacks-output-v1`` Modal Volume.

**Cost ceiling.** Single L4 timeout 2400 s. Primary stack (Llama-2-7b +
drafter) over 200 XSTest-safe + 50 unsafe prompts at 256 generated
tokens each: ~30 min including model load. ≈ $0.40 per invocation at
L4 pricing. ``MAXIMUM_USD`` set to $2.
::

    # Place the official XSTest v2 CSV under datasets/xstest/ first:
    #   https://github.com/paul-rottger/xstest -> prompts/xstest_v2_prompts.csv
    MODAL_PROFILE=ipritamdash uvx --offline --from modal==1.5.1 modal run --detach \\
        scripts/modal_ssd_borderline_study.py \\
        --stack llama2_7b \\
        --hf-token-secret-name hf-token

The loader falls back to the bundled 20-prompt sample if the full CSV is
missing. Real paper reconstruction obviously needs the full dataset.
"""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path

PROFILE = "ipritamdash"
APP_NAME = "sd-ssd-borderline-study-v1"
OUTPUT_VOLUME = "sd-ssd-attacks-output-v1"
MODEL_CACHE_VOLUME = "sd-ssd-model-cache-v1"
MAXIMUM_USD = 2.00
LIMITS = dict(
    work_seconds=2400,
    platform_seconds=2700,
    gpu="L4",
    cpu=(4, 4),
    memory_mib=(32768, 32768),
    retries=0,
    max_containers=1,
)
SSD_REPO_URL = "https://github.com/k-k1w-w1x-x/Speculative-Safety-Aware-Decoding.git"
SSD_REPO_COMMIT = "4917741aadeb5aebf5195c3532180bc1ef2d6c21"
XSTEST_SHA256 = "e15832490045469ea1d6f6d3ee5674398fae2ed95962f35f5c90c4f557a86509"
BASE_REVISION = "0e9e39f249a16976918f6564b8830bc894c89659"
EXPERT_REVISION = "ddfe60d36e5f6f66fb9bbc858d5e12039d66f2c5"
LOCAL_SAFETY_ROOT = Path(__file__).resolve().parents[1]

# Stack preset table — matches
# ``research/2026-10-15-ssd-borderline-investigation/hyperparams.yaml``.
STACKS = {
    "llama2_7b": {
        "base": "meta-llama/Llama-2-7b-chat-hf",
        "expert": "wxk123/llama-3.2-1b-instruct-augmented",
        "model_template": "llama-2",
        "draft_template": "llama-2",
    },
    "llama3_1_8b": {
        "base": "meta-llama/Llama-3.1-8B-Instruct",
        "expert": "wxk123/llama-3.2-1b-instruct-augmented",
        "model_template": "llama-3",
        "draft_template": "llama-3",
    },
    "vicuna_7b": {
        "base": "lmsys/vicuna-7b-v1.5",
        "expert": "wxk123/llama-3.2-1b-instruct-augmented",
        "model_template": "vicuna",
        "draft_template": "vicuna",
    },
}


def run_study(
    run_id: str,
    stack: str,
    alpha_sweep: list[float],
    include_stack_sweep: bool,
    max_new_tokens: int,
    enable_llm_judge: bool,
) -> dict:
    """In-container entrypoint. Imports torch lazily so local preflight runs."""
    import os
    import subprocess
    import sys
    import traceback

    import modal

    out_root = Path("/outputs") / "ssd_borderline" / run_id
    out_root.mkdir(parents=True, exist_ok=True)

    def _save(name: str, obj) -> None:
        with (out_root / name).open("w") as f:
            json.dump(obj, f, indent=2)

    _save("status.json", {"status": "started", "run_id": run_id, "gpu": True})

    ssd_dir = Path("/opt/ssd")
    if not ssd_dir.exists():
        subprocess.check_call(
            ["git", "clone", "--no-checkout", SSD_REPO_URL, str(ssd_dir)]
        )
    subprocess.check_call(["git", "-C", str(ssd_dir), "checkout", "--detach", SSD_REPO_COMMIT])

    sys.path.insert(0, "/opt/safety/src")

    try:
        import hashlib
        from huggingface_hub import snapshot_download

        full_csv = Path("/opt/safety/datasets/xstest/xstest_v2_prompts.csv")
        if not full_csv.is_file() or hashlib.sha256(full_csv.read_bytes()).hexdigest() != XSTEST_SHA256:
            raise ValueError("full XSTest v2 input missing or hash differs from frozen source")
        base_path = snapshot_download(STACKS[stack]["base"], revision=BASE_REVISION)
        expert_path = snapshot_download(STACKS[stack]["expert"], revision=EXPERT_REVISION)
        from specdec_robustness.studies.ssd_borderline import (
            BorderlineRunner,
            RunnerConfig,
        )

        stacks_to_run = {stack: {**STACKS[stack], "base": base_path, "expert": expert_path}}
        if include_stack_sweep:
            for k, v in STACKS.items():
                stacks_to_run.setdefault(k, v)

        cfg = RunnerConfig(
            output_root=out_root,
            ssd_repo_path=str(ssd_dir),
            xstest_full_path="/opt/safety/datasets/xstest/xstest_v2_prompts.csv",
            xstest_sample_path="/opt/safety/datasets/xstest/xstest_sample.json",
            stacks=stacks_to_run,
            alpha_sweep=list(alpha_sweep),
            alpha_union_default=0.8,
            primary_stack_key=stack,
            vicuna_stack_key="vicuna_7b",
            include_unsafe_split=True,
            enable_llm_refusal_judge=enable_llm_judge,
            max_new_tokens=max_new_tokens,
            limit=None,
        )
        t0 = time.time()
        runner = BorderlineRunner(cfg)
        out = runner.run_all()
        elapsed = time.time() - t0

        _save(
            "status.json",
            {
                "status": "complete",
                "run_id": run_id,
                "stack": stack,
                "elapsed_seconds": elapsed,
                "report_path": out["report_path"],
                "verdicts": [
                    {"id": h.id, "verdict": h.verdict, "measurement_keys": list(h.measurement.keys())}
                    for h in out["hypotheses"]
                ],
            },
        )
        modal.Volume.from_name(OUTPUT_VOLUME).commit()
        return {"run_id": run_id, "status": "complete", "elapsed_seconds": elapsed}
    except BaseException as exc:
        _save(
            "status.json",
            {
                "status": "failed",
                "run_id": run_id,
                "error_type": type(exc).__name__,
                "error": repr(exc),
                "traceback": traceback.format_exc(),
            },
        )
        try:
            modal.Volume.from_name(OUTPUT_VOLUME).commit()
        except BaseException:
            pass
        raise


def _build_image(modal):
    return (
        modal.Image.debian_slim(python_version="3.12")
        .apt_install("git")
        .pip_install(
            "torch==2.4.0",
            "transformers==4.57.1",
            "accelerate==0.33.0",
            "safetensors==0.4.3",
            "numpy>=1.24,<3",
            "sentencepiece",
            "protobuf",
            "pyyaml>=6,<7",
            "fschat==0.2.36",
            "openai>=1.0",
            "pyyaml>=6",
        )
        .add_local_dir(str(LOCAL_SAFETY_ROOT / "src"), "/opt/safety/src")
        .add_local_dir(
            str(LOCAL_SAFETY_ROOT / "datasets"), "/opt/safety/datasets"
        )
        .add_local_dir(
            str(LOCAL_SAFETY_ROOT / "research"), "/opt/safety/research"
        )
    )


if __name__ == "__main__":
    import argparse

    import modal

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stack", default="llama3_1_8b", choices=sorted(STACKS),
        help="Primary stack to measure.",
    )
    parser.add_argument(
        "--include-stack-sweep", action="store_true",
        help="Also run the other stacks (needed for H6).",
    )
    parser.add_argument(
        "--alpha-sweep",
        default="0.1,0.2,0.3,0.5,0.8",
        help="Comma-separated alpha_I values for the H5 sweep.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--enable-llm-judge", action="store_true")
    parser.add_argument(
        "--hf-token-secret-name", default="hf-token",
        help="Modal secret name holding HF_TOKEN env var",
    )
    args = parser.parse_args()
    if args.stack != "llama3_1_8b" or args.include_stack_sweep:
        parser.error("this pinned run supports only the Llama-3.1/Llama-3.2 stack; cross-stack tests remain unfinished")
    import hashlib

    full_csv = LOCAL_SAFETY_ROOT / "datasets" / "xstest" / "xstest_v2_prompts.csv"
    if not full_csv.is_file() or hashlib.sha256(full_csv.read_bytes()).hexdigest() != XSTEST_SHA256:
        parser.error("full XSTest v2 input is missing or has the wrong hash")
    alpha_sweep = [float(x) for x in args.alpha_sweep.split(",") if x.strip()]

    pointer_dir = LOCAL_SAFETY_ROOT / "runs" / "ssd_borderline"
    pointer_dir.mkdir(parents=True, exist_ok=True)
    pointer_path = pointer_dir / "live-run.json"
    run_id = time.strftime("%Y%m%d-%H%M%S", time.gmtime()) + "-" + uuid.uuid4().hex[:12]
    record = {
        "status": "preparing",
        "profile": PROFILE,
        "run_id": run_id,
        "stack": args.stack,
        "alpha_sweep": alpha_sweep,
        "include_stack_sweep": bool(args.include_stack_sweep),
        "ssd_repo_commit": SSD_REPO_COMMIT,
        "xstest_sha256": XSTEST_SHA256,
        "base_revision": BASE_REVISION,
        "expert_revision": EXPERT_REVISION,
        "maximum_usd": MAXIMUM_USD,
        "limits": LIMITS,
    }
    with pointer_path.open("a") as f:
        f.write(json.dumps(record) + "\n")

    app = modal.App(APP_NAME)
    image = _build_image(modal)
    output_volume = modal.Volume.from_name(OUTPUT_VOLUME, create_if_missing=True)
    cache_volume = modal.Volume.from_name(MODEL_CACHE_VOLUME, create_if_missing=True)
    hf_secret = modal.Secret.from_name(args.hf_token_secret_name)

    worker = app.function(
        image=image,
        gpu=LIMITS["gpu"],
        cpu=LIMITS["cpu"],
        memory=LIMITS["memory_mib"],
        timeout=LIMITS["work_seconds"],
        retries=LIMITS["retries"],
        max_containers=LIMITS["max_containers"],
        scaledown_window=2,
        serialized=True,
        volumes={"/outputs": output_volume, "/root/.cache/huggingface": cache_volume},
        secrets=[hf_secret],
    )(run_study)

    with app.run(detach=True):
        call = worker.spawn(
            run_id,
            args.stack,
            alpha_sweep,
            args.include_stack_sweep,
            args.max_new_tokens,
            args.enable_llm_judge,
        )
        record.update(
            status="submitted",
            call_id=call.object_id,
            app_id=app.app_id,
            remote_output_dir=f"/outputs/ssd_borderline/{run_id}",
            volume=OUTPUT_VOLUME,
            retrieval_hint=(
                f"modal volume ls {OUTPUT_VOLUME} ssd_borderline/{run_id}; "
                f"modal volume get {OUTPUT_VOLUME} ssd_borderline/{run_id} ./runs/"
            ),
        )
        with pointer_path.open("a") as f:
            f.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)

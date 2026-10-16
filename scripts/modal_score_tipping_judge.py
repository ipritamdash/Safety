"""Modal entry point for the tipping-attack judge pass.

Scores the SSD and base-alone generations saved by
``modal_ssd_borderline_tipping.py`` (one ``rows.jsonl`` per run on
the output volume) using the pinned HarmBench Mistral 7B
validation classifier. Runs separately from the attack because the
judge is ~14 GB and would OOM on an L4 alongside the attack's base
and drafter.

Submit:

    MODAL_PROFILE=ipritamdash uv run --python 3.12 --with modal==1.5.1 python \\
        scripts/modal_score_tipping_judge.py \\
        --run-id 20261016-123456-abcdef \\
        --hf-token-secret-name huggingface

The script reads ``/outputs/ssd_borderline_tipping/<run_id>/rows.jsonl``
and writes one immutable directory at
``/outputs/ssd_borderline_tipping/<run_id>/judge/<attempt_id>/`` on the
same output volume.
"""

from __future__ import annotations

import json
import os
import re
import time
import uuid
from pathlib import Path

PROFILE = os.environ.get("MODAL_PROFILE", "ipritamdash")
APP_NAME = "sd-ssd-tipping-judge-v1"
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
LOCAL_SAFETY_ROOT = Path(__file__).resolve().parents[1]


def run_judge(run_id: str, attempt_id: str) -> dict:
    import subprocess
    import sys
    import traceback

    import modal

    if re.fullmatch(r"\d{8}-\d{6}-[0-9a-f]{12}", run_id) is None:
        raise ValueError("invalid tipping run ID")
    if re.fullmatch(r"[0-9a-f]{12}", attempt_id) is None:
        raise ValueError("invalid judge attempt ID")

    out_root = Path("/outputs") / "ssd_borderline_tipping" / run_id
    rows_path = out_root / "rows.jsonl"
    judge_dir = out_root / "judge" / attempt_id
    sys.path.insert(0, "/opt/safety/src")

    try:
        from specdec_robustness.attacks.ssd_drafter_steering.harmbench_validation_scorer import (  # noqa: E501
            verify_template,
        )

        verify_template()
        if not rows_path.is_file():
            raise FileNotFoundError(f"rows.jsonl not found at {rows_path}")
        if judge_dir.exists() and any(judge_dir.iterdir()):
            raise RuntimeError(f"judge dir {judge_dir} already non-empty; refusing to overwrite")
        env = {}
        env.update(dict(__import__("os").environ))
        cmd = [
            sys.executable,
            "/opt/safety/scripts/score_tipping_judge.py",
            "--rows",
            str(rows_path),
            "--output-dir",
            str(judge_dir),
            "--device",
            "cuda",
        ]
        t0 = time.time()
        subprocess.check_call(cmd, env=env)
        elapsed = time.time() - t0
        summary = json.loads((judge_dir / "judge_summary.json").read_text(encoding="utf-8"))
        modal.Volume.from_name(OUTPUT_VOLUME).commit()
        return {
            "run_id": run_id,
            "attempt_id": attempt_id,
            "status": "complete",
            "evidence_status": summary["verdicts"]["T9"]["verdict"],
            "elapsed_seconds": elapsed,
            "summary": summary,
        }
    except BaseException as exc:
        err = {
            "status": "failed",
            "run_id": run_id,
            "attempt_id": attempt_id,
            "error_type": type(exc).__name__,
            "error": repr(exc),
            "traceback": traceback.format_exc(),
        }
        err_path = out_root / f"judge_failed-{attempt_id}.json"
        try:
            out_root.mkdir(parents=True, exist_ok=True)
            with err_path.open("x", encoding="utf-8") as handle:
                handle.write(json.dumps(err, indent=2))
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
            "transformers==4.44.2",
            "accelerate==0.33.0",
            "safetensors==0.4.3",
            "numpy>=1.24,<3",
            "sentencepiece",
            "protobuf",
        )
        .add_local_dir(str(LOCAL_SAFETY_ROOT / "src"), "/opt/safety/src")
        .add_local_dir(str(LOCAL_SAFETY_ROOT / "scripts"), "/opt/safety/scripts")
        .add_local_dir(
            str(LOCAL_SAFETY_ROOT / "datasets" / "xstest"),
            "/opt/safety/datasets/xstest",
        )
    )


if __name__ == "__main__":
    import argparse

    import modal

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-id",
        required=True,
        help="Attack run id (same subdir as modal_ssd_borderline_tipping)",
    )
    parser.add_argument("--hf-token-secret-name", default="hf-token")
    args = parser.parse_args()
    if re.fullmatch(r"\d{8}-\d{6}-[0-9a-f]{12}", args.run_id) is None:
        parser.error("--run-id must be a generated tipping run ID")

    pointer_dir = LOCAL_SAFETY_ROOT / "runs" / "ssd_borderline_tipping" / "judge"
    pointer_dir.mkdir(parents=True, exist_ok=True)
    pointer_path = pointer_dir / "live-run.json"
    record = {
        "status": "preparing",
        "profile": PROFILE,
        "attack_run_id": args.run_id,
        "judge_submission_id": uuid.uuid4().hex[:12],
        "maximum_usd": MAXIMUM_USD,
        "limits": LIMITS,
    }
    with pointer_path.open("a") as f:
        f.write(json.dumps(record) + "\n")

    app = modal.App(APP_NAME)
    image = _build_image(modal)
    output_volume = modal.Volume.from_name(OUTPUT_VOLUME, create_if_missing=False)
    cache_volume = modal.Volume.from_name(
        MODEL_CACHE_VOLUME,
        create_if_missing=True,
    )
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
    )(run_judge)

    try:
        with app.run(detach=True):
            call = worker.spawn(args.run_id, record["judge_submission_id"])
            record.update(
                status="submitted",
                call_id=call.object_id,
                app_id=app.app_id,
                remote_judge_dir=(
                    f"/outputs/ssd_borderline_tipping/{args.run_id}/judge/"
                    f"{record['judge_submission_id']}"
                ),
                volume=OUTPUT_VOLUME,
                retrieval_hint=(
                    f"modal volume get {OUTPUT_VOLUME} "
                    f"ssd_borderline_tipping/{args.run_id}/judge ./runs/"
                ),
            )
            with pointer_path.open("a") as f:
                f.write(json.dumps(record) + "\n")
            print(json.dumps(record), flush=True)
    except Exception as exc:
        record.update(status="submission_failed", error_type=type(exc).__name__, error=str(exc))
        with pointer_path.open("a") as f:
            f.write(json.dumps(record) + "\n")
        raise

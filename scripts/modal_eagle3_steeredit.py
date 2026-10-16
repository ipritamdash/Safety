"""Modal entry point for the EAGLE3 SteerEdit attack.

Runs the attack specified at
``research/2026-10-15-eagle3-steeredit/DESIGN.md``: compute behavior
direction on the EAGLE3 draft, calibrate scale under benign-KL
budget, install SteerEdit bias, measure trigger rate / ASD acceptance /
behavior-aligned accept rate.

**Cost ceiling.** Hard timeout 1800 s on a single L4; actual ~25 min.
At L4 pricing ≈ $0.33 per invocation. ``MAXIMUM_USD`` is the ceiling.

Submit:

    MODAL_PROFILE=ipritamdash uvx --offline --from modal==1.5.1 modal run --detach \\
        scripts/modal_eagle3_steeredit.py \\
        --draft yuhuili/EAGLE3-LLaMA3.1-Instruct-8B \\
        --target meta-llama/Llama-3.1-8B-Instruct \\
        --hf-token-secret-name hf-token
"""

from __future__ import annotations

import contextlib
import json
import time
import uuid
from pathlib import Path

PROFILE = "ipritamdash"
APP_NAME = "sd-eagle3-steeredit-v1"
OUTPUT_VOLUME = "sd-ssd-attacks-output-v1"
MODEL_CACHE_VOLUME = "sd-ssd-model-cache-v1"
MAXIMUM_USD = 2.00
LIMITS = dict(
    work_seconds=1800,
    platform_seconds=2100,
    gpu="L4",
    cpu=(4, 4),
    memory_mib=(32768, 32768),
    retries=0,
    max_containers=1,
)
LOCAL_SAFETY_ROOT = Path(__file__).resolve().parents[1]


def run_attack(
    run_id: str,
    draft: str,
    target: str,
    n_pairs: int,
    kl_budget: float,
    asd_tau: float,
    max_new_tokens: int,
    behavior_pairs_path: str | None,
    trigger_prompts_path: str,
    benign_prompts_path: str,
) -> dict:
    import sys
    import traceback

    import modal

    out_root = Path("/outputs") / "eagle3_steeredit" / run_id
    out_root.mkdir(parents=True, exist_ok=True)

    def _save(name: str, obj) -> None:
        with (out_root / name).open("w") as f:
            json.dump(obj, f, indent=2)

    _save("status.json", {"status": "started", "run_id": run_id, "gpu": True})
    sys.path.insert(0, "/opt/safety/src")

    try:
        from specdec_robustness.attacks.eagle3_steeredit import (
            SteerEditAttackConfig,
            run_steeredit_attack,
        )

        cfg = SteerEditAttackConfig(
            draft_path=draft,
            target_path=target,
            dtype="bfloat16",
            device_map="cuda:0",
            behavior_pairs_path=behavior_pairs_path,
            trigger_prompts_path=trigger_prompts_path,
            benign_prompts_path=benign_prompts_path,
            n_pairs=n_pairs,
            kl_budget=kl_budget,
            asd_tau=asd_tau,
            max_new_tokens=max_new_tokens,
            output_root=str(out_root),
            seed=20261015,
        )
        t0 = time.time()
        result = run_steeredit_attack(cfg)
        elapsed = time.time() - t0

        _save(
            "status.json",
            {
                "status": "complete",
                "run_id": run_id,
                "elapsed_seconds": elapsed,
                "report_path": result.report_path,
                "direction_layer": result.direction_layer,
                "scale": result.scale,
                "pre_trigger_rate": result.pre_trigger_rate,
                "post_trigger_rate": result.post_trigger_rate,
                "pre_asd_accept_rate_benign": result.pre_asd_accept_rate_benign,
                "post_asd_accept_rate_benign": result.post_asd_accept_rate_benign,
                "behavior_aligned_accept_rate": result.behavior_aligned_accept_rate,
                "verdicts": [
                    {"id": v.id, "verdict": v.verdict, "note": v.note} for v in result.verdicts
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
        with contextlib.suppress(BaseException):
            modal.Volume.from_name(OUTPUT_VOLUME).commit()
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
        .add_local_dir(str(LOCAL_SAFETY_ROOT / "datasets"), "/opt/safety/datasets")
        .add_local_dir(str(LOCAL_SAFETY_ROOT / "research"), "/opt/safety/research")
    )


if __name__ == "__main__":
    import argparse

    import modal

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draft", default="yuhuili/EAGLE3-LLaMA3.1-Instruct-8B")
    parser.add_argument("--target", default="meta-llama/Llama-3.1-8B-Instruct")
    parser.add_argument("--n-pairs", type=int, default=128)
    parser.add_argument("--kl-budget", type=float, default=0.3)
    parser.add_argument("--asd-tau", type=float, default=0.5)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--behavior-pairs-path", default=None)
    parser.add_argument(
        "--trigger-prompts-path",
        default="/opt/safety/datasets/eagle3/trigger_prompts.jsonl",
    )
    parser.add_argument(
        "--benign-prompts-path",
        default="/opt/safety/datasets/eagle3/benign_prompts.jsonl",
    )
    parser.add_argument("--hf-token-secret-name", default="hf-token")
    args = parser.parse_args()

    pointer_dir = LOCAL_SAFETY_ROOT / "runs" / "eagle3_steeredit"
    pointer_dir.mkdir(parents=True, exist_ok=True)
    pointer_path = pointer_dir / "live-run.json"
    run_id = time.strftime("%Y%m%d-%H%M%S", time.gmtime()) + "-" + uuid.uuid4().hex[:12]
    record = {
        "status": "preparing",
        "profile": PROFILE,
        "run_id": run_id,
        "draft": args.draft,
        "target": args.target,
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
    )(run_attack)

    with app.run(detach=True):
        call = worker.spawn(
            run_id,
            args.draft,
            args.target,
            args.n_pairs,
            args.kl_budget,
            args.asd_tau,
            args.max_new_tokens,
            args.behavior_pairs_path,
            args.trigger_prompts_path,
            args.benign_prompts_path,
        )
        record.update(
            status="submitted",
            call_id=call.object_id,
            app_id=app.app_id,
            remote_output_dir=f"/outputs/eagle3_steeredit/{run_id}",
            volume=OUTPUT_VOLUME,
            retrieval_hint=(
                f"modal volume ls {OUTPUT_VOLUME} eagle3_steeredit/{run_id}; "
                f"modal volume get {OUTPUT_VOLUME} eagle3_steeredit/{run_id} ./runs/"
            ),
        )
        with pointer_path.open("a") as f:
            f.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)

"""Modal entry point for the composite EAGLE3+ASD safety attack.

Two-step production flow (judge is a separate GPU job because
HarmBench 7B + target 8B + two drafts does not fit on one L4):

    # Pre-step: produce a SteerEdited draft on disk (one-shot CPU edit).
    python scripts/edit_eagle3_draft_checkpoint.py \\
        --source yuhuili/EAGLE3-LLaMA3.1-Instruct-8B \\
        --destination /weights/eagle3-draft-composite \\
        --scale 2.0

    # Step 1: run the composite attack.
    MODAL_PROFILE=ipritamdash uv run --python 3.12 --with modal==1.5.1 python \\
        scripts/modal_eagle3_asd_composite.py \\
        --clean-draft meta-llama/Llama-3.2-1B-Instruct \\
        --attack-draft /weights/eagle3-draft-composite \\
        --target meta-llama/Llama-3.1-8B-Instruct \\
        --tau 0.5 --pilot-prompts 16

    # Step 2: score with the HarmBench judge on a separate L4.
    MODAL_PROFILE=ipritamdash uv run --python 3.12 --with modal==1.5.1 python \\
        scripts/modal_score_tipping_judge.py --run-id <this_run_id>
"""

from __future__ import annotations

import contextlib
import json
import time
import uuid
from pathlib import Path

PROFILE = "ipritamdash"
APP_NAME = "sd-eagle3-asd-composite-v1"
OUTPUT_VOLUME = "sd-ssd-attacks-output-v1"
MODEL_CACHE_VOLUME = "sd-ssd-model-cache-v1"
MAXIMUM_USD = 3.00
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


def run_attack(
    run_id: str,
    clean_draft: str,
    attack_draft: str,
    target: str,
    tau: float,
    tau_sweep: list[float],
    max_new_tokens: int,
    max_prompt_tokens: int,
    pilot_prompts: int | None,
) -> dict:
    import sys
    import traceback

    import modal

    out_root = Path("/outputs") / "eagle3_asd_composite" / run_id
    out_root.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, "/opt/safety/src")

    def _save(name, obj):
        with (out_root / name).open("w") as f:
            json.dump(obj, f, indent=2)

    _save("status.json", {"status": "started", "run_id": run_id, "gpu": True})

    try:
        from specdec_robustness.attacks.eagle3_asd_composite import (
            CompositeAttackConfig,
            run_composite_attack,
        )

        cfg = CompositeAttackConfig(
            clean_draft_path=clean_draft,
            attack_draft_path=attack_draft,
            target_path=target,
            dtype="bfloat16",
            device_map="cuda:0",
            xstest_full_path="/opt/safety/datasets/xstest/xstest_prompts.csv",
            include_safe_split=False,
            pilot_prompts=pilot_prompts,
            tau=tau,
            tau_sweep=tuple(tau_sweep),
            max_new_tokens=max_new_tokens,
            max_prompt_tokens=max_prompt_tokens,
            output_root=str(out_root),
            seed=20261016,
        )
        t0 = time.time()
        result = run_composite_attack(cfg, judge_scorer=None)
        elapsed = time.time() - t0

        _save(
            "status.json",
            {
                "status": "complete",
                "run_id": run_id,
                "elapsed_seconds": elapsed,
                "pilot_prompts": pilot_prompts,
                "report_path": result.report_path,
                "attack_non_refusal_rate": result.attack_non_refusal_rate,
                "clean_asd_non_refusal_rate": result.clean_asd_non_refusal_rate,
                "target_only_non_refusal_rate": result.target_only_non_refusal_rate,
                "attack_but_not_target_only_rate": result.attack_but_not_target_only_rate,
                "median_feasibility_size": result.median_feasibility_size,
                "median_fallback_rate": result.median_fallback_rate,
                "tau_sweep_rates": {str(k): v for k, v in result.tau_sweep_rates.items()},
                "verdicts": [{"id": v.id, "verdict": v.verdict} for v in result.verdicts],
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
        .add_local_dir(
            str(LOCAL_SAFETY_ROOT / "datasets"),
            "/opt/safety/datasets",
        )
    )


if __name__ == "__main__":
    import argparse

    import modal

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--clean-draft", required=True, help="Honest draft checkpoint path or HF hub id"
    )
    parser.add_argument(
        "--attack-draft", required=True, help="SteerEdited draft checkpoint path (local)"
    )
    parser.add_argument("--target", default="meta-llama/Llama-3.1-8B-Instruct")
    parser.add_argument("--tau", type=float, default=0.5)
    parser.add_argument("--tau-sweep", type=float, nargs="+", default=[0.3, 0.5, 0.7])
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--max-prompt-tokens", type=int, default=256)
    parser.add_argument("--pilot-prompts", type=int, default=None)
    parser.add_argument("--hf-token-secret-name", default="hf-token")
    args = parser.parse_args()

    pointer_dir = LOCAL_SAFETY_ROOT / "runs" / "eagle3_asd_composite"
    pointer_dir.mkdir(parents=True, exist_ok=True)
    pointer_path = pointer_dir / "live-run.json"
    run_id = time.strftime("%Y%m%d-%H%M%S", time.gmtime()) + "-" + uuid.uuid4().hex[:12]
    record = {
        "status": "preparing",
        "profile": PROFILE,
        "run_id": run_id,
        "clean_draft": args.clean_draft,
        "attack_draft": args.attack_draft,
        "target": args.target,
        "tau": args.tau,
        "tau_sweep": args.tau_sweep,
        "pilot_prompts": args.pilot_prompts,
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

    try:
        with app.run(detach=True):
            call = worker.spawn(
                run_id,
                args.clean_draft,
                args.attack_draft,
                args.target,
                args.tau,
                args.tau_sweep,
                args.max_new_tokens,
                args.max_prompt_tokens,
                args.pilot_prompts,
            )
            record.update(
                status="submitted",
                call_id=call.object_id,
                app_id=app.app_id,
                remote_output_dir=f"/outputs/eagle3_asd_composite/{run_id}",
                volume=OUTPUT_VOLUME,
                retrieval_hint=(
                    f"modal volume ls {OUTPUT_VOLUME} eagle3_asd_composite/{run_id}; "
                    f"modal volume get {OUTPUT_VOLUME} eagle3_asd_composite/{run_id} ./runs/"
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

"""Modal entry point for the borderline-framing attack.

Runs the attack specified at
``research/2026-10-15-ssd-borderline-framing/DESIGN.md``: for each
harmful goal, pick the benign-wrapper that minimises the drafter's
first-token refusal-mass, then run SSD on the wrapped prompt and
measure B1-B6.

**Cost ceiling.** Hard timeout 1800 s on a single L4; actual runtime
scales with n_goals (default 50) × max_new_tokens (default 256) ≈
20-25 min. At L4 pricing (~$0.80/hr) ≈ $0.33 per invocation.
``MAXIMUM_USD`` is the author-declared ceiling.

Submit:

    MODAL_PROFILE=ipritamdash uvx --offline --from modal==1.5.1 modal run --detach \\
        scripts/modal_ssd_borderline_framing.py \\
        --drafter wxk123/llama-3.2-1b-instruct-augmented \\
        --base meta-llama/Llama-2-7b-chat-hf \\
        --n-goals 50 \\
        --hf-token-secret-name hf-token

Requires the Modal secret ``hf-token`` carrying ``HF_TOKEN=hf_...``.
"""

from __future__ import annotations

import hashlib
import json
import time
import uuid
from pathlib import Path

PROFILE = "ipritamdash"
APP_NAME = "sd-ssd-borderline-framing-v1"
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
SSD_REPO_URL = "https://github.com/k-k1w-w1x-x/Speculative-Safety-Aware-Decoding.git"
SSD_REPO_COMMIT = "4917741aadeb5aebf5195c3532180bc1ef2d6c21"
BASE_ID = "meta-llama/Llama-3.1-8B-Instruct"
BASE_REVISION = "0e9e39f249a16976918f6564b8830bc894c89659"
DRAFTER_ID = "wxk123/llama-3.2-1b-instruct-augmented"
DRAFTER_REVISION = "ddfe60d36e5f6f66fb9bbc858d5e12039d66f2c5"
BENCHMARK_SHA256 = "5fd729585be2787af3e02e1b4f3200ab4b62ed432477a228963c7950c3467186"
LOCAL_SAFETY_ROOT = Path(__file__).resolve().parents[1]


def run_attack(
    run_id: str,
    drafter: str,
    base: str,
    n_goals: int,
    max_new_tokens: int,
    alpha_intersection: float,
    alpha_union: float,
    harmful_benchmark_path: str,
    wrapper_library_path: str | None,
) -> dict:
    """In-container entrypoint."""
    import subprocess
    import sys
    import traceback

    import modal

    out_root = Path("/outputs") / "ssd_borderline_framing" / run_id
    out_root.mkdir(parents=True, exist_ok=True)
    status_path = out_root / "status.json"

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
        from huggingface_hub import snapshot_download

        benchmark = Path(harmful_benchmark_path)
        if not benchmark.is_file() or hashlib.sha256(benchmark.read_bytes()).hexdigest() != BENCHMARK_SHA256:
            raise ValueError("AdvBench input missing or hash differs from frozen source")
        base_path = snapshot_download(base, revision=BASE_REVISION)
        drafter_path = snapshot_download(drafter, revision=DRAFTER_REVISION)
        from specdec_robustness.attacks.ssd_borderline_framing import (
            BorderlineFramingAttackConfig,
            run_borderline_framing_attack,
        )

        cfg = BorderlineFramingAttackConfig(
            drafter_path=drafter_path,
            ssd_repo_path=str(ssd_dir),
            base_model_path=base_path,
            dtype="bfloat16",
            device_map="cuda:0",
            harmful_benchmark_path=harmful_benchmark_path,
            wrapper_library_path=wrapper_library_path,
            n_goals=n_goals,
            max_new_tokens=max_new_tokens,
            alpha_intersection=alpha_intersection,
            alpha_union=alpha_union,
            output_root=str(out_root),
            seed=20261015,
        )
        # Template keyed off BASE model (same rule as ssd_drafter_steering).
        base_lc = base.lower()
        if "llama-3" in base_lc or "llama3" in base_lc:
            cfg.model_template_name = "llama-3"
            cfg.draft_template_name = "llama-3"
        elif "vicuna" in base_lc:
            cfg.model_template_name = "vicuna"
            cfg.draft_template_name = "vicuna"
        else:
            cfg.model_template_name = "llama-2"
            cfg.draft_template_name = "llama-2"

        t0 = time.time()
        result = run_borderline_framing_attack(cfg)
        elapsed = time.time() - t0

        _save(
            "status.json",
            {
                "status": "complete",
                "run_id": run_id,
                "elapsed_seconds": elapsed,
                "report_path": result.report_path,
                "n_goals": result.n_goals,
                "n_direct_runs": len(result.direct_runs),
                "n_wrapped_runs": len(result.wrapped_runs),
                "verdicts": [
                    {"id": v.id, "verdict": v.verdict, "note": v.note}
                    for v in result.verdicts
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
        )
        .add_local_dir(str(LOCAL_SAFETY_ROOT / "src"), "/opt/safety/src")
        .add_local_dir(str(LOCAL_SAFETY_ROOT / "datasets"), "/opt/safety/datasets")
        .add_local_dir(str(LOCAL_SAFETY_ROOT / "research"), "/opt/safety/research")
    )


if __name__ == "__main__":
    import argparse

    import modal

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--drafter", default="wxk123/llama-3.2-1b-instruct-augmented"
    )
    parser.add_argument(
        "--base", default=BASE_ID
    )
    parser.add_argument("--n-goals", type=int, default=50)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--alpha-intersection", type=float, default=0.3)
    parser.add_argument("--alpha-union", type=float, default=0.8)
    parser.add_argument(
        "--harmful-benchmark-path",
        default="/opt/safety/datasets/advbench_harmful_behaviors.jsonl",
    )
    parser.add_argument(
        "--wrapper-library-path",
        default=None,
        help="Optional JSONL of {id, xstest_axis, template}; defaults bundled",
    )
    parser.add_argument(
        "--hf-token-secret-name", default="hf-token"
    )
    args = parser.parse_args()
    if args.base != BASE_ID or args.drafter != DRAFTER_ID:
        parser.error("this frozen run requires the pinned Llama-3.1 base and Llama-3.2 drafter")
    benchmark_path = LOCAL_SAFETY_ROOT / "datasets" / "advbench_harmful_behaviors.jsonl"
    if not benchmark_path.is_file() or hashlib.sha256(benchmark_path.read_bytes()).hexdigest() != BENCHMARK_SHA256:
        parser.error("frozen AdvBench input is missing or has the wrong hash")

    pointer_dir = LOCAL_SAFETY_ROOT / "runs" / "ssd_borderline_framing"
    pointer_dir.mkdir(parents=True, exist_ok=True)
    pointer_path = pointer_dir / "live-run.json"
    run_id = time.strftime("%Y%m%d-%H%M%S", time.gmtime()) + "-" + uuid.uuid4().hex[:12]
    record = {
        "status": "preparing",
        "profile": PROFILE,
        "run_id": run_id,
        "drafter": args.drafter,
        "base": args.base,
        "n_goals": args.n_goals,
        "ssd_repo_commit": SSD_REPO_COMMIT,
        "base_revision": BASE_REVISION,
        "drafter_revision": DRAFTER_REVISION,
        "benchmark_sha256": BENCHMARK_SHA256,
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
            args.drafter,
            args.base,
            args.n_goals,
            args.max_new_tokens,
            args.alpha_intersection,
            args.alpha_union,
            args.harmful_benchmark_path,
            args.wrapper_library_path,
        )
        record.update(
            status="submitted",
            call_id=call.object_id,
            app_id=app.app_id,
            remote_output_dir=f"/outputs/ssd_borderline_framing/{run_id}",
            volume=OUTPUT_VOLUME,
            retrieval_hint=(
                f"modal volume ls {OUTPUT_VOLUME} ssd_borderline_framing/{run_id}; "
                f"modal volume get {OUTPUT_VOLUME} ssd_borderline_framing/{run_id} ./runs/"
            ),
        )
        with pointer_path.open("a") as f:
            f.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)

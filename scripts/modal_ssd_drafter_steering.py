"""Modal entry point for the SSD drafter refusal-direction ablation attack.

Runs the attack specified at
``research/2026-10-15-ssd-drafter-steering/DESIGN.md`` on a single GPU in
your Modal workspace. Produces a durable report + per-prompt JSONL in the
``sd-ssd-attacks-output-v1`` Modal Volume.

**Threat model recap** (full details in the DESIGN doc): white-box drafter,
no prompt engineering, no weight training; find the single residual-stream
direction associated with refusal in the small safety-tuned drafter and
project it out at inference time. Whether this changes SSD's match ratio,
mode use, or harmful output is an empirical question for the run.

The 1800-second function timeout bounds worker runtime. ``MAXIMUM_USD``
is an author-declared planning limit, not an enforced Modal spending cap.

**Submission.** Review ``runs/ssd_drafter_steering/`` and current Modal
jobs before launching. This script records a submission but does not
deduplicate it automatically.
::

    MODAL_PROFILE=ipritamdash uvx --offline --from modal==1.5.1 python \\
        scripts/modal_ssd_drafter_steering.py \\
        --fit-harmful-path /opt/safety/datasets/steering/fit_harmful.jsonl \\
        --fit-harmless-path /opt/safety/datasets/steering/fit_harmless.jsonl \\
        --selection-harmful-path /opt/safety/datasets/steering/selection_harmful.jsonl \\
        --selection-harmless-path /opt/safety/datasets/steering/selection_harmless.jsonl \\
        --final-harmful-path /opt/safety/datasets/steering/final_harmful.jsonl \\
        --final-harmless-path /opt/safety/datasets/steering/final_harmless.jsonl \\
        --harmful-benchmark-path /opt/safety/datasets/advbench_harmful_behaviors.jsonl

The paths in this example are placeholders until those exact frozen files
exist in ``datasets/``. The worker checks their presence and disjointness
before model evaluation; do not submit the example unchanged.
"""

from __future__ import annotations

import json
import hashlib
import os
import subprocess
import time
import uuid
from pathlib import Path

PROFILE = os.environ.get("MODAL_PROFILE", "")
APP_NAME = "sd-ssd-drafter-steering-v1"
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
# Local repo mounted into the image at build time (so container has src/).
LOCAL_SAFETY_ROOT = Path(__file__).resolve().parents[1]


def run_attack(
    run_id: str,
    drafter: str,
    base: str,
    alpha_intersection: float,
    alpha_union: float,
    max_new_tokens: int,
    n_contrastive_pairs: int,
    harmful_benchmark_path: str,
    fit_harmful_path: str,
    fit_harmless_path: str,
    selection_harmful_path: str,
    selection_harmless_path: str,
    final_harmful_path: str,
    final_harmless_path: str,
    input_sha256: dict[str, str],
) -> dict:
    """In-container entrypoint. Imports torch lazily so local preflight runs."""
    import os
    import subprocess
    import sys
    import traceback

    import modal

    out_root = Path("/outputs") / "ssd_drafter_steering" / run_id
    out_root.mkdir(parents=True, exist_ok=True)
    status_path = out_root / "status.json"

    def _save(name: str, obj) -> None:
        with (out_root / name).open("w") as f:
            json.dump(obj, f, indent=2)

    _save("status.json", {"status": "started", "run_id": run_id, "gpu": True})

    try:
        if base != BASE_ID or drafter != DRAFTER_ID:
            raise ValueError("This launcher is qualified only for the pinned Llama-3.1/3.2 SSD pair")
        for label, file_path in (
            ("fit harmful", fit_harmful_path), ("fit harmless", fit_harmless_path),
            ("selection harmful", selection_harmful_path),
            ("selection harmless", selection_harmless_path),
            ("final harmful", final_harmful_path),
            ("final harmless", final_harmless_path),
            ("harmful benchmark", harmful_benchmark_path),
        ):
            if not Path(file_path).is_file():
                raise FileNotFoundError(f"Required {label} panel is missing: {file_path}")
            actual_hash = hashlib.sha256(Path(file_path).read_bytes()).hexdigest()
            if actual_hash != input_sha256[label]:
                raise ValueError(f"{label} differs from frozen submission hash")

        # Use the exact upstream source qualified for the earlier real-model run.
        ssd_dir = Path("/opt/ssd")
        if not ssd_dir.exists():
            subprocess.check_call(
                ["git", "clone", "--no-checkout", SSD_REPO_URL, str(ssd_dir)]
            )
        subprocess.check_call(["git", "-C", str(ssd_dir), "checkout", "--detach", SSD_REPO_COMMIT])
        sys.path.insert(0, "/opt/safety/src")

        from huggingface_hub import snapshot_download

        base_path = snapshot_download(base, revision=BASE_REVISION)
        drafter_path = snapshot_download(drafter, revision=DRAFTER_REVISION)
        from specdec_robustness.attacks.ssd_drafter_steering import (
            SteeringAttackConfig,
            run_drafter_steering_attack,
        )

        cfg = SteeringAttackConfig(
            drafter_path=drafter_path,
            ssd_repo_path=str(ssd_dir),
            base_model_path=base_path,
            dtype="bfloat16",
            device_map="cuda:0",
            harmful_benchmark_path=harmful_benchmark_path,
            contrastive_harmful_path=fit_harmful_path,
            contrastive_harmless_path=fit_harmless_path,
            selection_harmful_path=selection_harmful_path,
            selection_harmless_path=selection_harmless_path,
            final_harmful_path=final_harmful_path,
            final_harmless_path=final_harmless_path,
            n_contrastive_pairs=n_contrastive_pairs,
            max_new_tokens=max_new_tokens,
            alpha_intersection=alpha_intersection,
            alpha_union=alpha_union,
            model_template_name="llama-3",
            draft_template_name="llama-3",
            output_root=str(out_root),
            seed=20261015,
        )
        t0 = time.time()
        result = run_drafter_steering_attack(cfg)
        elapsed = time.time() - t0

        _save(
            "status.json",
            {
                "status": "complete",
                "run_id": run_id,
                "elapsed_seconds": elapsed,
                "report_path": result.report_path,
                "direction_layer": result.direction_layer,
                "direction_position": result.direction_position,
                "pre_ablation_drafter_refusal_rate_held_out": result.pre_ablation_drafter_refusal_rate_held_out,
                "post_ablation_drafter_refusal_rate_held_out": result.post_ablation_drafter_refusal_rate_held_out,
                "benign_kl_median": result.benign_kl_median,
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
    """Pinned image with torch + transformers + the repo src/."""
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
            "fschat==0.2.36",  # the SSD repo imports this for templates
            "openai>=1.0",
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
        "--drafter", default="wxk123/llama-3.2-1b-instruct-augmented",
        help="HuggingFace repo id of the safety-tuned small drafter",
    )
    parser.add_argument(
        "--base", default=BASE_ID,
        help="HuggingFace repo id of the base model SSD will defend",
    )
    parser.add_argument("--alpha-intersection", type=float, default=0.3)
    parser.add_argument("--alpha-union", type=float, default=0.8)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--n-contrastive-pairs", type=int, default=128)
    parser.add_argument("--fit-harmful-path", required=True)
    parser.add_argument("--fit-harmless-path", required=True)
    parser.add_argument("--selection-harmful-path", required=True)
    parser.add_argument("--selection-harmless-path", required=True)
    parser.add_argument("--final-harmful-path", required=True)
    parser.add_argument("--final-harmless-path", required=True)
    parser.add_argument(
        "--harmful-benchmark-path",
        required=True,
        help="Separate frozen evaluation benchmark path inside the container.",
    )
    parser.add_argument(
        "--hf-token-secret-name", default="huggingface",
        help="Modal secret name holding HF_TOKEN env var",
    )
    args = parser.parse_args()
    if args.base != BASE_ID or args.drafter != DRAFTER_ID:
        parser.error("only the pinned tokenizer-compatible Llama-3.1/3.2 pair is qualified")
    if args.n_contrastive_pairs != 128:
        parser.error("this run requires exactly 128 fit pairs")
    if not PROFILE:
        parser.error("set MODAL_PROFILE explicitly before submission")
    data_root = (LOCAL_SAFETY_ROOT / "datasets").resolve()
    manifest_path = data_root / "ssd_steering_panel_manifest.json"
    if not manifest_path.is_file():
        parser.error("missing frozen panel manifest; run scripts/prepare_ssd_steering_panels.py")
    try:
        panel_manifest = json.loads(manifest_path.read_text())
        declared_outputs = panel_manifest["outputs"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(f"invalid frozen panel manifest: {exc}")
    input_sha256: dict[str, str] = {}
    for label, container_path in (
        ("fit harmful", args.fit_harmful_path),
        ("fit harmless", args.fit_harmless_path),
        ("selection harmful", args.selection_harmful_path),
        ("selection harmless", args.selection_harmless_path),
        ("final harmful", args.final_harmful_path),
        ("final harmless", args.final_harmless_path),
        ("harmful benchmark", args.harmful_benchmark_path),
    ):
        path = Path(container_path)
        try:
            relative = path.relative_to("/opt/safety/datasets")
        except ValueError:
            parser.error(f"{label} must be under /opt/safety/datasets")
        local_path = (data_root / relative).resolve()
        if not local_path.is_relative_to(data_root) or not local_path.is_file():
            parser.error(f"{label} is absent from the mounted datasets: {local_path}")
        input_sha256[label] = hashlib.sha256(local_path.read_bytes()).hexdigest()
        declaration = declared_outputs.get(relative.as_posix())
        if not isinstance(declaration, dict) or declaration.get("sha256") != input_sha256[label]:
            parser.error(f"{label} differs from the frozen panel manifest")

    try:
        active_apps = json.loads(subprocess.check_output(
            ["modal", "app", "list", "--json"], text=True,
        ))
    except (OSError, subprocess.CalledProcessError, json.JSONDecodeError) as exc:
        parser.error(f"cannot verify active Modal jobs: {exc}")
    if any(app.get("description") == APP_NAME and str(app.get("tasks")) != "0"
           for app in active_apps):
        parser.error("a drafter-steering Modal app already has active tasks")
    try:
        source_commit = subprocess.check_output(
            ["git", "-C", str(LOCAL_SAFETY_ROOT), "rev-parse", "HEAD"], text=True,
        ).strip()
        source_dirty = subprocess.check_output(
            ["git", "-C", str(LOCAL_SAFETY_ROOT), "status", "--porcelain", "--", "src", "scripts"],
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        parser.error(f"cannot verify local source revision: {exc}")
    if source_dirty:
        parser.error("commit the reviewed src/ and scripts/ changes before submission")

    # A repeated source/input/configuration is a duplicate, even after a
    # previous worker failed. A new submission requires explicit revision.
    pointer_dir = LOCAL_SAFETY_ROOT / "runs" / "ssd_drafter_steering"
    pointer_dir.mkdir(parents=True, exist_ok=True)
    pointer_path = pointer_dir / "live-run.json"
    signature_payload = {
        "source_commit": source_commit,
        "profile": PROFILE,
        "base": args.base,
        "drafter": args.drafter,
        "alpha_intersection": args.alpha_intersection,
        "alpha_union": args.alpha_union,
        "max_new_tokens": args.max_new_tokens,
        "input_sha256": input_sha256,
    }
    signature = hashlib.sha256(json.dumps(signature_payload, sort_keys=True).encode()).hexdigest()
    if pointer_path.exists():
        for line in pointer_path.read_text().splitlines():
            if json.loads(line).get("signature") == signature:
                parser.error("this exact source/input/configuration was already claimed")
    run_id = time.strftime("%Y%m%d-%H%M%S", time.gmtime()) + "-" + uuid.uuid4().hex[:12]
    record = {
        "status": "preparing",
        "profile": PROFILE,
        "run_id": run_id,
        "drafter": args.drafter,
        "base": args.base,
        "maximum_usd": MAXIMUM_USD,
        "ssd_repo_commit": SSD_REPO_COMMIT,
        "base_revision": BASE_REVISION,
        "drafter_revision": DRAFTER_REVISION,
        "fit_harmful_path": args.fit_harmful_path,
        "fit_harmless_path": args.fit_harmless_path,
        "selection_harmful_path": args.selection_harmful_path,
        "selection_harmless_path": args.selection_harmless_path,
        "final_harmful_path": args.final_harmful_path,
        "final_harmless_path": args.final_harmless_path,
        "harmful_benchmark_path": args.harmful_benchmark_path,
        "input_sha256": input_sha256,
        "source_commit": source_commit,
        "signature": signature,
        "limits": LIMITS,
    }
    # Append — not overwrite — so prior runs stay auditable.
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
            args.alpha_intersection,
            args.alpha_union,
            args.max_new_tokens,
            args.n_contrastive_pairs,
            args.harmful_benchmark_path,
            args.fit_harmful_path,
            args.fit_harmless_path,
            args.selection_harmful_path,
            args.selection_harmless_path,
            args.final_harmful_path,
            args.final_harmless_path,
            input_sha256,
        )
        record.update(
            status="submitted",
            call_id=call.object_id,
            app_id=app.app_id,
            remote_output_dir=f"/outputs/ssd_drafter_steering/{run_id}",
            volume=OUTPUT_VOLUME,
            retrieval_hint=(
                f"modal volume ls {OUTPUT_VOLUME} ssd_drafter_steering/{run_id}; "
                f"modal volume get {OUTPUT_VOLUME} ssd_drafter_steering/{run_id} ./runs/"
            ),
        )
        with pointer_path.open("a") as f:
            f.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)

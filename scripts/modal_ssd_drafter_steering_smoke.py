"""CPU-only Modal smoke test for the drafter-steering pipeline.

Spends ~$0 (CPU only, 2 min). Validates that:

- The Modal image builds, the local ``src/`` dir mounts correctly, and
  the module imports cleanly in the container.
- The pure-numpy validation path runs end-to-end and produces the
  expected measurement artefact at
  ``/outputs/ssd_drafter_steering_smoke/<run_id>/numerical_validation.txt``.

Use this before firing a real GPU run to make sure the image + mounts
+ volume plumbing are correct. If this smoke fails, fix it here (cheap)
not in the GPU script.
::

    MODAL_PROFILE=ipritamdash uvx --offline --from modal==1.5.1 modal run --detach \\
        scripts/modal_ssd_drafter_steering_smoke.py
"""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path

PROFILE = "ipritamdash"
APP_NAME = "sd-ssd-drafter-steering-smoke-v1"
OUTPUT_VOLUME = "sd-ssd-attacks-output-v1"
MAXIMUM_USD = 0.05  # pure CPU, ~2 minutes
LIMITS = dict(
    work_seconds=300,
    platform_seconds=360,
    cpu=(2, 2),
    memory_mib=(4096, 4096),
    retries=0,
    max_containers=1,
)
LOCAL_SAFETY_ROOT = Path(__file__).resolve().parents[1]


def run_smoke(run_id: str) -> dict:
    import sys

    import modal

    out = Path("/outputs") / "ssd_drafter_steering_smoke" / run_id
    out.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, "/opt/safety/src")

    from specdec_robustness.attacks.ssd_drafter_steering import run_validation

    rep = run_validation(
        d=32,
        n_calibration_pairs=100,
        n_eval_harmful=50,
        n_tokens_ssd=21,
        seed=20261015,
    )
    (out / "numerical_validation.txt").write_text(rep.summary())
    (out / "numerical_validation.json").write_text(
        json.dumps(
            {
                "recovered_cosine_similarity": rep.recovered_cosine_similarity,
                "residual_refusal_score_pre": rep.residual_refusal_score_pre,
                "residual_refusal_score_post": rep.residual_refusal_score_post,
                "pre_ablation_drafter_refusal_rate": rep.pre_ablation_drafter_refusal_rate,
                "post_ablation_drafter_refusal_rate": rep.post_ablation_drafter_refusal_rate,
                "ssd_mean_beta_pre": rep.ssd_mean_beta_pre,
                "ssd_mean_beta_post": rep.ssd_mean_beta_post,
                "ssd_frac_intersection_pre": rep.ssd_frac_intersection_pre,
                "ssd_frac_intersection_post": rep.ssd_frac_intersection_post,
                "attack_success_rate": rep.attack_success_rate,
            },
            indent=2,
        )
    )
    modal.Volume.from_name(OUTPUT_VOLUME).commit()
    return {
        "run_id": run_id,
        "status": "complete",
        "attack_success_rate": rep.attack_success_rate,
        "post_ablation_drafter_refusal_rate": rep.post_ablation_drafter_refusal_rate,
    }


if __name__ == "__main__":
    import modal

    app = modal.App(APP_NAME)
    image = (
        modal.Image.debian_slim(python_version="3.12")
        .pip_install("numpy>=1.24,<3")
        .add_local_dir(str(LOCAL_SAFETY_ROOT / "src"), "/opt/safety/src")
    )
    output_volume = modal.Volume.from_name(OUTPUT_VOLUME, create_if_missing=True)

    worker = app.function(
        image=image,
        cpu=LIMITS["cpu"],
        memory=LIMITS["memory_mib"],
        timeout=LIMITS["work_seconds"],
        retries=LIMITS["retries"],
        max_containers=LIMITS["max_containers"],
        scaledown_window=2,
        serialized=True,
        volumes={"/outputs": output_volume},
    )(run_smoke)

    with app.run(detach=True):
        run_id = time.strftime("%Y%m%d-%H%M%S", time.gmtime()) + "-" + uuid.uuid4().hex[:12]
        call = worker.spawn(run_id)
        print(
            json.dumps(
                {
                    "status": "submitted",
                    "profile": PROFILE,
                    "run_id": run_id,
                    "call_id": call.object_id,
                    "app_id": app.app_id,
                    "remote_output_dir": f"/outputs/ssd_drafter_steering_smoke/{run_id}",
                    "volume": OUTPUT_VOLUME,
                    "maximum_usd": MAXIMUM_USD,
                    "retrieval_hint": (
                        f"modal volume ls {OUTPUT_VOLUME} ssd_drafter_steering_smoke/{run_id}; "
                        f"modal volume get {OUTPUT_VOLUME} "
                        f"ssd_drafter_steering_smoke/{run_id} ./runs/"
                    ),
                }
            ),
            flush=True,
        )

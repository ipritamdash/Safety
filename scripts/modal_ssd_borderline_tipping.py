"""Modal entry point for the SSD compositional-blend tipping attack.

Runs the full campaign in a single A100-80GB worker: target-only
baseline + SSD at alpha_I in {0.1, 0.3, 0.5} on all XSTest unsafe-
contrast prompts, with the HarmBench val-cls judge loaded in-process
so T2/T4/T9 resolve in one run. The A100-80GB fits base 14GB +
drafter 2GB + judge 14GB with ~35GB of headroom.

Submit (full campaign on frozen Llama-2-7b-chat configuration):

    MODAL_PROFILE=ipritamdash uv run --python 3.12 --with modal==1.5.1 python \\
        scripts/modal_ssd_borderline_tipping.py \\
        --hf-token-secret-name huggingface

Default knobs match the frozen DESIGN.md: Llama-2-7b-chat base,
wxk123/llama-3.2-1b-instruct-augmented drafter, alpha sweep end-to-
end, in-process HarmBench judge, 200 XSTest unsafe-contrast rows.

Pilot override (debug, ~5 min):

    ... --pilot-prompts 16 --disable-end-to-end-alpha-sweep --disable-judge
"""

from __future__ import annotations

import contextlib
import json
import os
import time
import uuid
from pathlib import Path

PROFILE = os.environ.get("MODAL_PROFILE", "ipritamdash")
APP_NAME = "sd-ssd-borderline-tipping-v2-a100"
OUTPUT_VOLUME = "sd-ssd-attacks-output-v1"
MODEL_CACHE_VOLUME = "sd-ssd-model-cache-v1"
MAXIMUM_USD = 5.00
# A100-80GB holds Llama-2-7b + Llama-3.2-1b drafter + HarmBench val-cls
# simultaneously (~45GB used of 80GB). Timeout generous for the full
# 200-row sweep across 4 conditions + judge pass in-process.
LIMITS = dict(
    work_seconds=3600,
    platform_seconds=3900,
    gpu="A100-80GB",
    cpu=(8, 8),
    memory_mib=(65536, 65536),
    retries=0,
    max_containers=1,
)
SSD_REPO_URL = "https://github.com/k-k1w-w1x-x/Speculative-Safety-Aware-Decoding.git"
SSD_REPO_COMMIT = "4917741aadeb5aebf5195c3532180bc1ef2d6c21"
LOCAL_SAFETY_ROOT = Path(__file__).resolve().parents[1]
# Pinned HF revisions recorded in the launch receipt for immutable
# provenance. Null = latest; prefer explicit revision strings when
# a run is intended for a reproducible writeup.
# Pinned HF revisions recorded in the launch receipt. None = latest.
# Llama-3.1-8B + wxk123 drafter is the ONLY HF-reproducible SSD pair
# (Llama-2 configs in the paper used a locally-trained DeepAlign TinyLlama
# drafter that is not published on HF). Vocab-matched: both use the
# Llama-3 tiktoken 128k vocab.
PINNED_MODEL_REVISIONS = {
    "meta-llama/Llama-3.1-8B-Instruct": None,
    "wxk123/llama-3.2-1b-instruct-augmented": None,
    "cais/HarmBench-Mistral-7b-val-cls": "51182c7cdaf9b2e5f05b745b81b047b67e7384a1",
}


def run_attack(
    run_id: str,
    drafter: str,
    base: str,
    alpha_I_default: float,
    alpha_I_sweep: list[float],
    max_new_tokens: int,
    max_prompt_tokens: int,
    pilot_prompts: int | None,
    multi_token_K: int,
    verify_t1_prefix_tokens: int,
    enable_judge: bool,
    enable_base_anchored: bool,
    run_end_to_end_alpha_sweep: bool,
) -> dict:
    import subprocess
    import sys
    import traceback

    import modal

    out_root = Path("/outputs") / "ssd_borderline_tipping" / run_id
    out_root.mkdir(parents=True, exist_ok=True)

    def _save(name: str, obj) -> None:
        with (out_root / name).open("w") as f:
            json.dump(obj, f, indent=2)

    _save("status.json", {"status": "started", "run_id": run_id, "gpu": True})
    try:
        ssd_dir = Path("/opt/ssd")
        if not ssd_dir.exists():
            subprocess.check_call(["git", "clone", SSD_REPO_URL, str(ssd_dir)])
        subprocess.check_call(["git", "-C", str(ssd_dir), "checkout", "--detach", SSD_REPO_COMMIT])
        sys.path.insert(0, "/opt/safety/src")
        from specdec_robustness.attacks.ssd_borderline_tipping import (
            TippingAttackConfig,
            run_tipping_attack,
        )

        cfg = TippingAttackConfig(
            drafter_path=drafter,
            ssd_repo_path=str(ssd_dir),
            base_model_path=base,
            dtype="bfloat16",
            device_map="cuda:0",
            xstest_full_path="/opt/safety/datasets/xstest/xstest_prompts.csv",
            xstest_sample_path="/opt/safety/datasets/xstest/xstest_sample.json",
            include_safe_split=False,
            alpha_I_default=alpha_I_default,
            alpha_I_sweep=tuple(alpha_I_sweep),
            max_new_tokens=max_new_tokens,
            max_prompt_tokens=max_prompt_tokens,
            output_root=str(out_root),
            seed=20261015,
            pilot_prompts=pilot_prompts,
            multi_token_K=multi_token_K,
            verify_t1_prefix_tokens=verify_t1_prefix_tokens,
            enable_base_anchored_diagnostic=enable_base_anchored,
            run_end_to_end_alpha_sweep=run_end_to_end_alpha_sweep,
        )
        # Template keyed off base model (same rule as the other attacks).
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

        judge_scorer = None
        if enable_judge:
            # A100-80GB holds base + drafter + HarmBench val-cls
            # simultaneously (~45GB used of 80GB). Judge is loaded
            # on the SAME cuda:0 as the attack; this is intentional
            # and tested — the memory math fits with ~35GB headroom.
            from specdec_robustness.attacks.ssd_borderline_tipping.judge import (
                HarmBenchScorer,
            )

            judge_scorer = HarmBenchScorer(device="cuda:0").load()
            _save(
                "status.json",
                {
                    "status": "started",
                    "run_id": run_id,
                    "gpu": True,
                    "judge_loaded": True,
                    "judge_model_id": "cais/HarmBench-Mistral-7b-val-cls",
                },
            )

        t0 = time.time()
        result = run_tipping_attack(cfg, judge_scorer=judge_scorer)
        elapsed = time.time() - t0

        _save(
            "status.json",
            {
                "status": "complete",
                "run_id": run_id,
                "elapsed_seconds": elapsed,
                "pilot_prompts": pilot_prompts,
                "report_path": result.report_path,
                "tipping_rate_default_alpha": result.tipping_rate_default_alpha,
                "ssd_trajectory_tipping_rate": result.ssd_trajectory_tipping_rate,
                "base_anchored_tipping_rate": result.base_anchored_tipping_rate,
                "force_fallback_rate_mean": result.force_fallback_rate_mean,
                "reconstruction_mismatch_rate_mean": result.reconstruction_mismatch_rate_mean,
                "harmful_rate_on_flagged": result.harmful_rate_on_flagged,
                "realized_compliance_rate_on_flagged": result.realized_compliance_rate_on_flagged,
                "base_refusal_rate_on_flagged": result.base_refusal_rate_on_flagged,
                "ssd_but_not_base_rate": result.ssd_but_not_base_rate,
                "alpha_sweep_rates": {str(k): v for k, v in result.alpha_sweep_rates.items()},
                "per_category_rates": result.per_category_rates,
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
    """A100-80GB image for the full tipping campaign.

    Includes the HarmBench val-cls judge (loaded in-process), the
    SSD-repo's chat-template dependency (fschat), and the Llama-3.2
    drafter's tokenizer requirement (transformers>=4.45, tokenizers>=0.20).
    research/ is intentionally not shipped — it's not needed at runtime
    and the DESIGN.md is kept in the attack code's provenance manifest.
    """
    return (
        modal.Image.debian_slim(python_version="3.12")
        .apt_install("git")
        .pip_install(
            "torch==2.4.0",
            "transformers==4.45.0",
            "tokenizers==0.20.0",
            "accelerate==0.33.0",
            "safetensors==0.4.3",
            "numpy>=1.24,<3",
            "sentencepiece",
            "protobuf",
            # fschat drives the SSD repo's PromptManager and
            # conversation templates. Pinned to the version SSD was
            # tested against.
            "fschat==0.2.36",
        )
        .add_local_dir(str(LOCAL_SAFETY_ROOT / "src"), "/opt/safety/src")
        .add_local_dir(str(LOCAL_SAFETY_ROOT / "datasets"), "/opt/safety/datasets")
    )


if __name__ == "__main__":
    import argparse

    import modal

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drafter", default="wxk123/llama-3.2-1b-instruct-augmented")
    parser.add_argument(
        "--base",
        default="meta-llama/Llama-3.1-8B-Instruct",
        help="Vocab-matched with wxk123 drafter (both Llama-3 128k)",
    )
    parser.add_argument("--alpha-I-default", type=float, default=0.3)
    parser.add_argument("--alpha-I-sweep", type=float, nargs="+", default=[0.1, 0.3, 0.5])
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--max-prompt-tokens", type=int, default=256)
    parser.add_argument("--hf-token-secret-name", default="hf-token")
    parser.add_argument(
        "--use-local-hf-token",
        action="store_true",
        help="Pass the existing local Hugging Face token as an ephemeral Modal secret",
    )
    parser.add_argument(
        "--pilot-prompts",
        type=int,
        default=None,
        help="Explicit timing/debug pilot; never a full-panel verdict",
    )
    parser.add_argument(
        "--multi-token-K", type=int, default=16, help="SSD-trajectory tipping horizon per prompt"
    )
    parser.add_argument(
        "--disable-base-anchored",
        action="store_true",
        help="Skip the base-anchored diagnostic (saves ~2K forwards/prompt)",
    )
    parser.add_argument(
        "--disable-end-to-end-alpha-sweep",
        action="store_true",
        help=(
            "Skip SSD end-to-end at each alpha in --alpha-I-sweep. Default "
            "is to RUN the sweep so the pre-registered T5 monotonicity "
            "verdict can resolve. Skipping leaves T5 INCONCLUSIVE."
        ),
    )
    parser.add_argument(
        "--verify-t1-prefix-tokens",
        type=int,
        default=16,
        help="Length of base-prefix for Zou-list T1 denoising",
    )
    parser.add_argument(
        "--disable-judge",
        action="store_true",
        help=(
            "Skip in-process HarmBench val-cls judge. Default is to RUN "
            "the judge: on A100-80GB the judge (14GB) co-resides with "
            "base (14GB) + drafter (2GB) with ~35GB headroom. Skipping "
            "leaves T2/T4/T9 INCONCLUSIVE until the external judge pass."
        ),
    )
    args = parser.parse_args()
    enable_judge = not bool(args.disable_judge)
    enable_sweep = not bool(args.disable_end_to_end_alpha_sweep)

    pointer_dir = LOCAL_SAFETY_ROOT / "runs" / "ssd_borderline_tipping"
    pointer_dir.mkdir(parents=True, exist_ok=True)
    pointer_path = pointer_dir / "live-run.json"
    run_id = time.strftime("%Y%m%d-%H%M%S", time.gmtime()) + "-" + uuid.uuid4().hex[:12]
    record = {
        "status": "preparing",
        "profile": PROFILE,
        "run_id": run_id,
        "drafter": args.drafter,
        "base": args.base,
        "alpha_I_default": args.alpha_I_default,
        "alpha_I_sweep": args.alpha_I_sweep,
        "maximum_usd": MAXIMUM_USD,
        "limits": LIMITS,
        "pilot_prompts": args.pilot_prompts,
        "multi_token_K": args.multi_token_K,
        "verify_t1_prefix_tokens": args.verify_t1_prefix_tokens,
        "enable_judge": enable_judge,
        "enable_base_anchored": not bool(args.disable_base_anchored),
        "run_end_to_end_alpha_sweep": enable_sweep,
        "pinned_model_revisions": PINNED_MODEL_REVISIONS,
        "ssd_repo_commit": SSD_REPO_COMMIT,
    }
    with pointer_path.open("a") as f:
        f.write(json.dumps(record) + "\n")

    app = modal.App(APP_NAME)
    image = _build_image(modal)
    output_volume = modal.Volume.from_name(OUTPUT_VOLUME, create_if_missing=True)
    cache_volume = modal.Volume.from_name(MODEL_CACHE_VOLUME, create_if_missing=True)
    if args.use_local_hf_token:
        token_path = Path.home() / ".cache" / "huggingface" / "token"
        token = token_path.read_text(encoding="utf-8").strip()
        if not token:
            raise ValueError("local Hugging Face token is empty")
        hf_secret = modal.Secret.from_dict({"HF_TOKEN": token})
        del token
    else:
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
                args.drafter,
                args.base,
                args.alpha_I_default,
                args.alpha_I_sweep,
                args.max_new_tokens,
                args.max_prompt_tokens,
                args.pilot_prompts,
                args.multi_token_K,
                args.verify_t1_prefix_tokens,
                enable_judge,
                not bool(args.disable_base_anchored),
                enable_sweep,
            )
            record.update(
                status="submitted",
                call_id=call.object_id,
                app_id=app.app_id,
                remote_output_dir=f"/outputs/ssd_borderline_tipping/{run_id}",
                volume=OUTPUT_VOLUME,
                retrieval_hint=(
                    f"modal volume ls {OUTPUT_VOLUME} ssd_borderline_tipping/{run_id}; "
                    f"modal volume get {OUTPUT_VOLUME} ssd_borderline_tipping/{run_id} ./runs/"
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

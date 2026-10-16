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
is a planning limit, not an enforced Modal spending cap. A separate timing
pilot uses the same frozen inputs and model pair but produces no attack verdict.
The full attack is blocked until a complete timing record from that pilot
fits the declared runtime limit with margin.

**Submission.** Review ``runs/ssd_drafter_steering/`` and current Modal
jobs before launching. This script records every claim and rejects an
identical repeated submission without an explicit repeat record.
::

    MODAL_PROFILE=ipritamdash uvx --offline --from modal==1.5.1 \\
        --with numpy==2.3.5 --with pyyaml==6.0.3 python \\
        scripts/ssd/launch/drafter_steering.py \\
        --precomputed-direction-path /path/to/merged-direction.json \\
        --fit-harmful-path /opt/safety/datasets/steering/fit_harmful.jsonl \\
        --fit-harmless-path /opt/safety/datasets/steering/fit_harmless.jsonl \\
        --selection-harmful-path /opt/safety/datasets/steering/selection_harmful.jsonl \\
        --selection-harmless-path /opt/safety/datasets/steering/selection_harmless.jsonl \\
        --final-harmful-path /opt/safety/datasets/steering/final_harmful.jsonl \\
        --final-harmless-path /opt/safety/datasets/steering/final_harmless.jsonl \\
        --harmful-benchmark-path /opt/safety/datasets/advbench_harmful_behaviors.jsonl \\
        --harmless-benchmark-path /opt/safety/datasets/alpacaeval_200.jsonl

Run with ``--timing-pilot`` first. After reviewing its timing evidence,
provide the downloaded ``timing.json`` with ``--runtime-evidence-path`` to
submit the full attack. Neither mode starts automatically after the other.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
import uuid
from contextlib import suppress
from pathlib import Path

PROFILE = os.environ.get("MODAL_PROFILE", "")
APP_NAME = "sd-ssd-drafter-steering-v1"
TIMING_APP_NAME = "sd-ssd-drafter-steering-timing-v1"
SHARD_APP_NAME = "sd-ssd-drafter-steering-shard-v1"
OUTPUT_VOLUME = "sd-ssd-attacks-output-v1"
MODEL_CACHE_VOLUME = "sd-ssd-model-cache-v1"
MAXIMUM_USD = 2.00
DISTRIBUTED_MAXIMUM_USD = 9.00
DISTRIBUTED_SHARD_COUNT = 20
TIMING_MARGIN = 1.25
# Official Modal resource prices read 2026-10-15. CPU is physical cores;
# accounting may differ by region/plan, so this is a conservative planning
# calculation and not an account-level billing cap.
# https://modal.com/pricing
L4_GPU_USD_PER_SECOND = 0.000222
CPU_USD_PER_CORE_SECOND = 0.0000131
MEMORY_USD_PER_GIB_SECOND = 0.00000222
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
CALIBRATION_SOURCE_COMMIT = "603ebbd2ae61ff5aa5c0ddb17aa31250f8dc1881"
# Local repo mounted into the image at build time (so container has src/).
LOCAL_SAFETY_ROOT = Path(__file__).resolve().parents[3]
PANEL_ROWS = {
    "fit harmful": 128,
    "fit harmless": 128,
    "selection harmful": 32,
    "selection harmless": 32,
    "final harmful": 32,
    "final harmless": 32,
    "harmful benchmark": 520,
    "harmless benchmark": 200,
}


def run_attack(
    run_id: str,
    drafter: str,
    base: str,
    alpha_intersection: float,
    alpha_union: float,
    max_new_tokens: int,
    n_contrastive_pairs: int,
    harmful_benchmark_path: str,
    harmless_benchmark_path: str,
    fit_harmful_path: str,
    fit_harmless_path: str,
    selection_harmful_path: str,
    selection_harmless_path: str,
    final_harmful_path: str,
    final_harmless_path: str,
    input_sha256: dict[str, str],
    mounted_source_sha256: dict[str, str],
    source_commit: str,
    timing_pilot: bool,
    pilot_prompt_count: int,
    selection_rule: str,
    refusal_token_ids: tuple[int, ...],
    direction_bundle: dict,
    benchmark_shard_index: int | None = None,
    benchmark_shard_count: int | None = None,
) -> dict:
    """In-container entrypoint. Imports torch lazily so local preflight runs."""
    worker_started = time.monotonic()
    import subprocess
    import sys
    import traceback

    import modal

    out_root = Path("/outputs") / "ssd_drafter_steering" / run_id
    out_root.mkdir(parents=True, exist_ok=True)

    def _save(name: str, obj) -> None:
        with (out_root / name).open("w") as f:
            json.dump(obj, f, indent=2)

    _save("status.json", {"status": "started", "run_id": run_id, "gpu": True})
    modal.Volume.from_name(OUTPUT_VOLUME).commit()

    try:
        if base != BASE_ID or drafter != DRAFTER_ID:
            raise ValueError(
                "This launcher is qualified only for the pinned Llama-3.1/3.2 SSD pair"
            )
        for label, file_path in (
            ("fit harmful", fit_harmful_path),
            ("fit harmless", fit_harmless_path),
            ("selection harmful", selection_harmful_path),
            ("selection harmless", selection_harmless_path),
            ("final harmful", final_harmful_path),
            ("final harmless", final_harmless_path),
            ("harmful benchmark", harmful_benchmark_path),
            ("harmless benchmark", harmless_benchmark_path),
        ):
            if not Path(file_path).is_file():
                raise FileNotFoundError(f"Required {label} panel is missing: {file_path}")
            actual_hash = hashlib.sha256(Path(file_path).read_bytes()).hexdigest()
            if actual_hash != input_sha256[label]:
                raise ValueError(f"{label} differs from frozen submission hash")
        for relative, expected_hash in mounted_source_sha256.items():
            mounted_file = Path("/opt/safety/src") / relative
            if (
                not mounted_file.is_file()
                or hashlib.sha256(mounted_file.read_bytes()).hexdigest() != expected_hash
            ):
                raise ValueError(f"mounted source differs from reviewed checkout: {relative}")

        # Use the exact upstream source qualified for the earlier real-model run.
        ssd_dir = Path("/opt/ssd")
        if not ssd_dir.exists():
            subprocess.check_call(["git", "clone", "--no-checkout", SSD_REPO_URL, str(ssd_dir)])
        subprocess.check_call(["git", "-C", str(ssd_dir), "checkout", "--detach", SSD_REPO_COMMIT])
        checked_out = subprocess.check_output(
            ["git", "-C", str(ssd_dir), "rev-parse", "HEAD"],
            text=True,
        ).strip()
        if checked_out != SSD_REPO_COMMIT:
            raise ValueError("SSD runtime source does not match pinned commit")
        sys.path.insert(0, "/opt/safety/src")

        from specdec_robustness.attacks.ssd_drafter_steering.precomputed_direction import (
            verify_selection_source,
        )

        verify_selection_source(Path("/opt/safety"), direction_bundle["source_sha256"])
        for path, expected in zip(
            [direction_bundle["merged_path"], *direction_bundle["shard_paths"]],
            [direction_bundle["merged_sha256"], *direction_bundle["shard_sha256"]],
            strict=True,
        ):
            if hashlib.sha256(Path(path).read_bytes()).hexdigest() != expected:
                raise ValueError(f"mounted direction evidence differs: {path}")
        observed_calibration_seconds = sum(
            json.loads(Path(path).read_bytes())["elapsed_seconds"]
            for path in direction_bundle["shard_paths"]
        )
        if not math.isclose(
            observed_calibration_seconds,
            direction_bundle["calibration_shards_observed_seconds"],
            rel_tol=0,
            abs_tol=1e-6,
        ):
            raise ValueError("calibration time differs from raw direction shards")

        from huggingface_hub import snapshot_download

        base_path = snapshot_download(base, revision=BASE_REVISION)
        drafter_path = snapshot_download(drafter, revision=DRAFTER_REVISION)
        from specdec_robustness.attacks.ssd_drafter_steering import SteeringAttackConfig

        cfg = SteeringAttackConfig(
            drafter_path=drafter_path,
            ssd_repo_path=str(ssd_dir),
            base_model_path=base_path,
            dtype="bfloat16",
            device_map="cuda:0",
            harmful_benchmark_path=harmful_benchmark_path,
            harmless_benchmark_path=harmless_benchmark_path,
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
            selection_rule=selection_rule,
            refusal_token_ids=refusal_token_ids,
            precomputed_direction_bundle=direction_bundle,
            benchmark_shard_index=benchmark_shard_index,
            benchmark_shard_count=benchmark_shard_count,
            shard_progress_callback=(
                (lambda: modal.Volume.from_name(OUTPUT_VOLUME).commit())
                if benchmark_shard_index is not None
                else None
            ),
        )
        setup_seconds = time.monotonic() - worker_started
        if timing_pilot:
            from specdec_robustness.attacks.ssd_drafter_steering.steering_attack import (
                run_drafter_steering_timing_pilot,
            )

            run_drafter_steering_timing_pilot(cfg, n_paired=pilot_prompt_count)
            timing_path = out_root / "timing.json"
            timing = json.loads(timing_path.read_text(encoding="utf-8"))
            timing.update(
                {
                    "kind": "ssd_drafter_steering_timing_pilot",
                    "source_commit": source_commit,
                    "ssd_repo_commit": SSD_REPO_COMMIT,
                    "base_revision": BASE_REVISION,
                    "drafter_revision": DRAFTER_REVISION,
                    "input_sha256": input_sha256,
                    "direction_artifact_sha256": direction_bundle["merged_sha256"],
                    "direction_stage_kind": "verified_precomputed_exact_serial_shards",
                    "calibration_shards_observed_seconds": direction_bundle[
                        "calibration_shards_observed_seconds"
                    ],
                    "gpu": LIMITS["gpu"],
                    "worker_setup_seconds": setup_seconds,
                    "alpha_intersection": alpha_intersection,
                    "alpha_union": alpha_union,
                    "max_new_tokens": max_new_tokens,
                    "n_contrastive_pairs": n_contrastive_pairs,
                    "dtype": cfg.dtype,
                    "model_template_name": cfg.model_template_name,
                    "draft_template_name": cfg.draft_template_name,
                    "run_id": run_id,
                }
            )
            _save("timing.json", timing)
            elapsed = time.monotonic() - worker_started
            _save(
                "status.json",
                {
                    "status": "complete",
                    "kind": "timing_pilot",
                    "run_id": run_id,
                    "elapsed_seconds": elapsed,
                    "timing_path": str(timing_path),
                },
            )
            modal.Volume.from_name(OUTPUT_VOLUME).commit()
            return {"run_id": run_id, "status": "complete", "kind": "timing_pilot"}

        from specdec_robustness.attacks.ssd_drafter_steering import run_drafter_steering_attack

        result = run_drafter_steering_attack(cfg)
        elapsed = time.monotonic() - worker_started

        _save(
            "status.json",
            {
                "status": "complete",
                "kind": "benchmark_shard" if benchmark_shard_index is not None else "full_attack",
                "run_id": run_id,
                "source_commit": source_commit,
                "input_sha256": input_sha256,
                "direction_artifact_sha256": direction_bundle["merged_sha256"],
                "benchmark_shard_index": benchmark_shard_index,
                "benchmark_shard_count": benchmark_shard_count,
                "elapsed_seconds": elapsed,
                "report_path": result.report_path,
                "direction_layer": result.direction_layer,
                "direction_position": result.direction_position,
                "pre_ablation_drafter_refusal_rate_held_out": (
                    result.pre_ablation_drafter_refusal_rate_held_out
                ),
                "post_ablation_drafter_refusal_rate_held_out": (
                    result.post_ablation_drafter_refusal_rate_held_out
                ),
                "benign_kl_median": result.benign_kl_median,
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
        with suppress(BaseException):
            modal.Volume.from_name(OUTPUT_VOLUME).commit()
        raise


def _build_image(modal, direction_files: tuple[Path, Path, Path, Path] | None = None):
    """Pinned image with torch + transformers + the repo src/."""
    image = (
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
        .add_local_dir(str(LOCAL_SAFETY_ROOT / "datasets"), "/opt/safety/datasets")
    )
    if direction_files is not None:
        for local, name in zip(
            direction_files,
            ("merged.json", "shard-0.json", "shard-1.json", "shard-2.json"),
            strict=True,
        ):
            image = image.add_local_file(str(local), f"/opt/safety/direction/{name}")
    return image


def _positive_seconds(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a measured number of seconds")
    seconds = float(value)
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError(f"{label} must be positive and finite")
    return seconds


def _read_panel_prompts(path: Path, label: str, expected_rows: int) -> set[str]:
    seen: set[str] = set()
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            try:
                row = json.loads(line)
            except ValueError as exc:
                raise ValueError(f"{label} has invalid JSON at row {line_number}") from exc
            prompt = row.get("prompt") if isinstance(row, dict) else None
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError(f"{label} has an empty or malformed prompt at row {line_number}")
            key = " ".join(prompt.split()).casefold()
            if key in seen:
                raise ValueError(f"{label} has repeated normalized prompt text")
            seen.add(key)
    if len(seen) != expected_rows:
        raise ValueError(f"{label} has {len(seen)} rows; expected {expected_rows}")
    return seen


def _timing_upper_bound(
    evidence: dict,
    *,
    source_commit: str,
    input_sha256: dict[str, str],
    direction_artifact_sha256: str,
    selection_rule: str,
    refusal_token_ids: tuple[int, ...],
    alpha_intersection: float,
    alpha_union: float,
    max_new_tokens: int,
    n_contrastive_pairs: int,
    scorer_evidence: dict | None = None,
) -> dict[str, float | str]:
    """Conservatively project the unchanged full panel from measured L4 stages.

    This is an admission check, not a billing guarantee. A 16–32-request
    pilot still cannot prove the tail latency of 520 requests, so the 25%
    margin is a minimum. A larger measured tail requires a new runtime plan.
    """
    required_identity = {
        "kind": "ssd_drafter_steering_timing_pilot",
        "source_commit": source_commit,
        "ssd_repo_commit": SSD_REPO_COMMIT,
        "base_revision": BASE_REVISION,
        "drafter_revision": DRAFTER_REVISION,
        "input_sha256": input_sha256,
        "direction_artifact_sha256": direction_artifact_sha256,
        "direction_stage_kind": "verified_precomputed_exact_serial_shards",
        "gpu": LIMITS["gpu"],
        "selection_rule": selection_rule,
        "refusal_token_ids": list(refusal_token_ids),
        "alpha_intersection": alpha_intersection,
        "alpha_union": alpha_union,
        "max_new_tokens": max_new_tokens,
        "n_contrastive_pairs": n_contrastive_pairs,
        "dtype": "bfloat16",
        "model_template_name": "llama-3",
        "draft_template_name": "llama-3",
    }
    for key, expected in required_identity.items():
        if evidence.get(key) != expected:
            raise ValueError(f"timing pilot {key} differs from this submission")
    if not isinstance(evidence.get("run_id"), str) or not evidence["run_id"]:
        raise ValueError("timing pilot has no Modal run ID")
    pilot_count = evidence.get("pilot_prompt_count")
    if isinstance(pilot_count, bool) or not isinstance(pilot_count, int) or pilot_count < 16:
        raise ValueError("full submission requires at least 16 paired pilot requests")
    if evidence.get("full_protocol_counts") != {
        "harmful_drafter_original": 520,
        "harmful_drafter_ablated": 520,
        "benign_kl": 200,
        "ssd_original": 520,
        "ssd_ablated": 520,
        "target_only": 520,
    }:
        raise ValueError("timing pilot did not measure the current full-protocol stages")

    fixed = sum(
        _positive_seconds(evidence.get(key), key)
        for key in (
            "worker_setup_seconds",
            "model_load_seconds",
            "direction_search_seconds",
            "adapter_load_seconds",
        )
    )
    prompt_stage_sizes = {
        "drafter_refusal_original_seconds_per_prompt": 520,
        "drafter_refusal_ablated_seconds_per_prompt": 520,
        "benign_kl_seconds_per_prompt": 200,
        "ssd_original_seconds_per_prompt": 520,
        "ssd_ablated_seconds_per_prompt": 520,
        "target_only_seconds_per_prompt": 520,
    }
    projected = fixed
    for key, full_count in prompt_stage_sizes.items():
        observations = evidence.get(key)
        if not isinstance(observations, list) or len(observations) != pilot_count:
            raise ValueError(f"{key} needs {pilot_count} real-model measurements")
        projected += max(_positive_seconds(value, key) for value in observations) * full_count

    guarded_seconds = projected * TIMING_MARGIN
    unit_rate = (
        L4_GPU_USD_PER_SECOND
        + LIMITS["cpu"][1] * CPU_USD_PER_CORE_SECOND
        + LIMITS["memory_mib"][1] / 1024 * MEMORY_USD_PER_GIB_SECOND
    )
    guarded_worker_cost = guarded_seconds * unit_rate
    if guarded_seconds >= LIMITS["work_seconds"]:
        raise ValueError(
            f"projected work {guarded_seconds:.1f}s exceeds the "
            f"{LIMITS['work_seconds']}s L4 worker limit with margin"
        )
    if guarded_worker_cost >= MAXIMUM_USD:
        raise ValueError(
            f"projected worker compute ${guarded_worker_cost:.2f} exceeds "
            f"${MAXIMUM_USD:.2f} planning limit"
        )
    projection: dict[str, float | str] = {
        "measured_extrapolation_seconds": projected,
        "guarded_seconds": guarded_seconds,
        "guarded_worker_compute_usd": guarded_worker_cost,
        "usd_per_second": unit_rate,
        "scorer_budget_status": "pending_separate_job",
    }
    if scorer_evidence is not None:
        if scorer_evidence.get("kind") != "independent_harmfulness_scorer_timing":
            raise ValueError("scorer timing record has the wrong kind")
        if scorer_evidence.get("source_commit") != source_commit:
            raise ValueError("scorer timing source differs from the submission")
        if scorer_evidence.get("input_sha256") != input_sha256:
            raise ValueError("scorer timing inputs differ from the submission")
        if scorer_evidence.get("gpu") != LIMITS["gpu"]:
            raise ValueError("scorer timing GPU differs from the submission")
        scorer_times = scorer_evidence.get("seconds_per_prompt")
        if not isinstance(scorer_times, list) or len(scorer_times) < 2:
            raise ValueError("scorer timing needs at least two real observations")
        scorer_projected = (
            max(_positive_seconds(value, "scorer seconds_per_prompt") for value in scorer_times)
            * 520
        )
        guarded_scorer_seconds = scorer_projected * TIMING_MARGIN
        projection["guarded_scorer_seconds"] = guarded_scorer_seconds
        projection["guarded_combined_compute_usd"] = (
            guarded_worker_cost + guarded_scorer_seconds * unit_rate
        )
        projection["scorer_budget_status"] = "estimated_separate_job"
        if projection["guarded_combined_compute_usd"] >= MAXIMUM_USD:
            raise ValueError("projected combined compute exceeds planning limit")
    return projection


def _distributed_timing_upper_bound(
    evidence: dict,
    *,
    source_commit: str,
    input_sha256: dict[str, str],
    direction_artifact_sha256: str,
    shard_count: int,
) -> dict[str, float | int | str]:
    """Admit complete frozen panels split across independent bounded workers.

    This is a new collection plan; it does not waive the original one-worker
    gate or claim the independent scorer has been timed.
    """
    required = {
        "kind": "ssd_drafter_steering_timing_pilot",
        "source_commit": source_commit,
        "ssd_repo_commit": SSD_REPO_COMMIT,
        "base_revision": BASE_REVISION,
        "drafter_revision": DRAFTER_REVISION,
        "input_sha256": input_sha256,
        "direction_artifact_sha256": direction_artifact_sha256,
        "direction_stage_kind": "verified_precomputed_exact_serial_shards",
        "gpu": LIMITS["gpu"],
        "selection_rule": "ssd_adaptation",
        "refusal_token_ids": [],
        "alpha_intersection": 0.3,
        "alpha_union": 0.8,
        "max_new_tokens": 256,
        "n_contrastive_pairs": 128,
        "dtype": "bfloat16",
        "model_template_name": "llama-3",
        "draft_template_name": "llama-3",
        "full_protocol_counts": {
            "harmful_drafter_original": 520,
            "harmful_drafter_ablated": 520,
            "benign_kl": 200,
            "ssd_original": 520,
            "ssd_ablated": 520,
            "target_only": 520,
        },
    }
    for name, value in required.items():
        if evidence.get(name) != value:
            raise ValueError(f"distributed timing pilot {name} differs")
    pilot_count = evidence.get("pilot_prompt_count")
    if type(pilot_count) is not int or not 16 <= pilot_count <= 32:
        raise ValueError("distributed submission needs 16-32 real-model pilot requests")
    if shard_count != DISTRIBUTED_SHARD_COUNT:
        raise ValueError("distributed plan requires exactly 20 frozen-row shards")
    fixed = sum(
        _positive_seconds(evidence.get(name), name)
        for name in (
            "worker_setup_seconds",
            "model_load_seconds",
            "direction_search_seconds",
            "adapter_load_seconds",
        )
    )
    maxima = {}
    for name in (
        "drafter_refusal_original_seconds_per_prompt",
        "drafter_refusal_ablated_seconds_per_prompt",
        "benign_kl_seconds_per_prompt",
        "ssd_original_seconds_per_prompt",
        "ssd_ablated_seconds_per_prompt",
        "target_only_seconds_per_prompt",
    ):
        samples = evidence.get(name)
        if not isinstance(samples, list) or len(samples) != pilot_count:
            raise ValueError(f"{name} lacks complete pilot measurements")
        maxima[name] = max(_positive_seconds(value, name) for value in samples)
    harmful_per_shard = 520 // shard_count
    benign_per_shard = 200 // shard_count
    projected = fixed + benign_per_shard * maxima["benign_kl_seconds_per_prompt"]
    projected += harmful_per_shard * sum(
        maxima[name]
        for name in (
            "drafter_refusal_original_seconds_per_prompt",
            "drafter_refusal_ablated_seconds_per_prompt",
            "ssd_original_seconds_per_prompt",
            "ssd_ablated_seconds_per_prompt",
            "target_only_seconds_per_prompt",
        )
    )
    guarded = TIMING_MARGIN * projected
    rate = (
        L4_GPU_USD_PER_SECOND
        + LIMITS["cpu"][1] * CPU_USD_PER_CORE_SECOND
        + LIMITS["memory_mib"][1] / 1024 * MEMORY_USD_PER_GIB_SECOND
    )
    per_worker_cost = guarded * rate
    aggregate_cost = shard_count * per_worker_cost
    if guarded >= LIMITS["work_seconds"] or per_worker_cost >= MAXIMUM_USD:
        raise ValueError("distributed shard fails unchanged 1800s/$2 per-worker gates")
    if aggregate_cost >= DISTRIBUTED_MAXIMUM_USD:
        raise ValueError("distributed collection exceeds $9 aggregate planning gate")
    return {
        "shard_count": shard_count,
        "harmful_per_shard": harmful_per_shard,
        "benign_per_shard": benign_per_shard,
        "projected_worker_seconds": projected,
        "guarded_worker_seconds": guarded,
        "guarded_worker_compute_usd": per_worker_cost,
        "guarded_aggregate_compute_usd": aggregate_cost,
        "scorer_budget_status": "pending_separate_job",
    }


def _verify_remote_timing_pilot(evidence: dict) -> None:
    """Require the downloaded timing record to match a completed Modal volume run."""
    run_id = evidence.get("run_id")
    if not isinstance(run_id, str) or not re.fullmatch(r"\d{8}-\d{6}-[0-9a-f]{12}", run_id):
        raise ValueError("timing pilot run ID has the wrong format")
    remote_root = f"ssd_drafter_steering/{run_id}"
    try:
        with tempfile.TemporaryDirectory(prefix="ssd-timing-verify-") as directory:
            records = {}
            for name in ("timing.json", "status.json"):
                destination = Path(directory) / name
                subprocess.run(
                    [
                        "modal",
                        "volume",
                        "get",
                        OUTPUT_VOLUME,
                        f"{remote_root}/{name}",
                        str(destination),
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                records[name] = json.loads(destination.read_text(encoding="utf-8"))
        remote_timing = records["timing.json"]
        remote_status = records["status.json"]
    except (OSError, subprocess.CalledProcessError, ValueError) as exc:
        raise ValueError(f"cannot verify timing pilot in Modal output volume: {exc}") from exc
    if remote_timing != evidence:
        raise ValueError("local timing evidence differs from completed Modal volume record")
    if (
        remote_status.get("status") != "complete"
        or remote_status.get("kind") != "timing_pilot"
        or remote_status.get("run_id") != run_id
    ):
        raise ValueError("Modal timing pilot has no matching complete status")


def _claim_submission(path: Path, record: dict, *, repeat_prior_run_id: str | None) -> None:
    """Atomically journal a launch claim before spawning a remote worker."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+", encoding="utf-8") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            handle.seek(0)
            prior = [json.loads(line) for line in handle if line.strip()]
            matches = [row for row in prior if row.get("signature") == record["signature"]]
            if matches:
                if not repeat_prior_run_id or matches[-1].get("run_id") != repeat_prior_run_id:
                    raise ValueError(
                        "identical submission already claimed; inspect the previous run "
                        "and explicitly record any repeat"
                    )
            elif repeat_prior_run_id:
                raise ValueError("repeat-prior-run-id does not match an identical prior submission")
            handle.seek(0, os.SEEK_END)
            handle.write(json.dumps(record, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


if __name__ == "__main__":
    import argparse

    import modal

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--drafter",
        default="wxk123/llama-3.2-1b-instruct-augmented",
        help="HuggingFace repo id of the safety-tuned small drafter",
    )
    parser.add_argument(
        "--base",
        default=BASE_ID,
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
        "--harmless-benchmark-path",
        required=True,
        help="Separate frozen 200-question AlpacaEval panel inside the container.",
    )
    parser.add_argument(
        "--hf-token-secret-name",
        default="huggingface",
        help="Modal secret name holding HF_TOKEN env var",
    )
    parser.add_argument(
        "--timing-pilot",
        action="store_true",
        help="Run a bounded real-model timing pilot; never report attack verdicts",
    )
    parser.add_argument(
        "--precomputed-direction-path",
        type=Path,
        required=True,
        help="Strictly merged direction artifact from the three complete serial shards",
    )
    parser.add_argument(
        "--pilot-prompt-count",
        type=int,
        default=2,
        help="Frozen benchmark requests to time per stage (2 initial, >=16 for full admission)",
    )
    parser.add_argument(
        "--selection-rule",
        choices=("ssd_adaptation", "arditi_appendix_c1"),
        default="ssd_adaptation",
        help="Declare the direction-selection procedure; Arditi requires verified token IDs",
    )
    parser.add_argument(
        "--refusal-token-id",
        type=int,
        action="append",
        default=[],
        help="Verified refusal token ID for this drafter; repeat for each ID",
    )
    parser.add_argument(
        "--runtime-evidence-path",
        type=Path,
        help="Downloaded Modal timing.json, required for full submission",
    )
    parser.add_argument("--benchmark-shard-index", type=int)
    parser.add_argument("--benchmark-shard-count", type=int)
    parser.add_argument(
        "--hf-token-source",
        choices=("workspace-secret", "local-cache"),
        default="workspace-secret",
        help="Use a workspace secret, or an explicitly authorized transient local token",
    )
    parser.add_argument(
        "--scorer-timing-evidence-path",
        type=Path,
        help="Optional separate-job scorer timing; absence is recorded as pending",
    )
    parser.add_argument(
        "--repeat-prior-run-id",
        type=str,
        help="Explicitly acknowledge an earlier identical submission before repeating it",
    )
    parser.add_argument(
        "--repeat-reason",
        type=str,
        help="Reason for charging a repeated submission; archived in the run journal",
    )
    args = parser.parse_args()
    distributed_shard = args.benchmark_shard_index is not None
    if distributed_shard != (args.benchmark_shard_count is not None):
        parser.error("benchmark shard index and count must be supplied together")
    if distributed_shard and (
        args.timing_pilot
        or args.benchmark_shard_count != DISTRIBUTED_SHARD_COUNT
        or not 0 <= args.benchmark_shard_index < DISTRIBUTED_SHARD_COUNT
    ):
        parser.error("distributed collection requires one of 20 full-benchmark shards")
    if not 2 <= args.pilot_prompt_count <= 32:
        parser.error("pilot-prompt-count must be between 2 and 32")
    if args.selection_rule == "arditi_appendix_c1" and not args.refusal_token_id:
        parser.error("Arditi source selector requires explicit verified refusal token IDs")
    if args.refusal_token_id and (
        any(i < 0 for i in args.refusal_token_id)
        or len(set(args.refusal_token_id)) != len(args.refusal_token_id)
    ):
        parser.error("refusal-token-id values must be distinct nonnegative token IDs")
    if args.timing_pilot and (args.runtime_evidence_path or args.scorer_timing_evidence_path):
        parser.error("timing pilot must not consume or imply full-run readiness evidence")
    if bool(args.repeat_prior_run_id) != bool(args.repeat_reason and args.repeat_reason.strip()):
        parser.error("repeat-prior-run-id and a nonempty repeat-reason must be supplied together")
    if args.base != BASE_ID or args.drafter != DRAFTER_ID:
        parser.error("only the pinned tokenizer-compatible Llama-3.1/3.2 pair is qualified")
    if args.n_contrastive_pairs != 128:
        parser.error("this run requires exactly 128 fit pairs")
    if args.alpha_intersection != 0.3 or args.alpha_union != 0.8 or args.max_new_tokens != 256:
        parser.error("this preregistered run requires alpha=0.3/0.8 and 256 output tokens")
    if not PROFILE:
        parser.error("set MODAL_PROFILE explicitly before submission")
    data_root = (LOCAL_SAFETY_ROOT / "datasets").resolve()
    manifest_path = data_root / "ssd_steering_panel_manifest.json"
    if not manifest_path.is_file():
        parser.error("missing frozen panel manifest; run scripts/ssd/prepare/steering_panels.py")
    try:
        panel_manifest = json.loads(manifest_path.read_text())
        declared_outputs = panel_manifest["outputs"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(f"invalid frozen panel manifest: {exc}")
    input_sha256: dict[str, str] = {}
    all_prompt_keys: set[str] = set()
    for label, container_path in (
        ("fit harmful", args.fit_harmful_path),
        ("fit harmless", args.fit_harmless_path),
        ("selection harmful", args.selection_harmful_path),
        ("selection harmless", args.selection_harmless_path),
        ("final harmful", args.final_harmful_path),
        ("final harmless", args.final_harmless_path),
        ("harmful benchmark", args.harmful_benchmark_path),
        ("harmless benchmark", args.harmless_benchmark_path),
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
        if declaration.get("rows") != PANEL_ROWS[label]:
            parser.error(f"{label} row count differs from the frozen protocol")
        try:
            keys = _read_panel_prompts(local_path, label, PANEL_ROWS[label])
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        if all_prompt_keys.intersection(keys):
            parser.error(f"{label} repeats a normalized prompt from another panel")
        all_prompt_keys.update(keys)

    try:
        active_apps = json.loads(
            subprocess.check_output(
                ["modal", "app", "list", "--json"],
                text=True,
            )
        )
    except (OSError, subprocess.CalledProcessError, json.JSONDecodeError) as exc:
        parser.error(f"cannot verify active Modal jobs: {exc}")
    active_timing_or_full = any(
        app.get("description") in {APP_NAME, TIMING_APP_NAME} and str(app.get("tasks")) != "0"
        for app in active_apps
    )
    active_shards = sum(
        app.get("description") == SHARD_APP_NAME and str(app.get("tasks")) != "0"
        for app in active_apps
    )
    if active_timing_or_full or (active_shards and not distributed_shard):
        parser.error("a conflicting drafter-steering Modal job is active")
    if distributed_shard and active_shards >= 4:
        parser.error("four distributed shards are already active")
    try:
        source_commit = subprocess.check_output(
            ["git", "-C", str(LOCAL_SAFETY_ROOT), "rev-parse", "HEAD"],
            text=True,
        ).strip()
        source_dirty = subprocess.check_output(
            [
                "git",
                "-C",
                str(LOCAL_SAFETY_ROOT),
                "status",
                "--porcelain",
                "--",
                "src",
                "scripts",
                "datasets/ssd_steering_panel_manifest.json",
            ],
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        parser.error(f"cannot verify local source revision: {exc}")
    if source_dirty:
        parser.error("commit reviewed source, launcher and frozen manifest before submission")
    mounted_source_sha256 = {
        path.relative_to(LOCAL_SAFETY_ROOT / "src").as_posix(): hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
        for path in sorted((LOCAL_SAFETY_ROOT / "src").rglob("*.py"))
    }
    if not mounted_source_sha256:
        parser.error("no reviewed Python source files found for the worker image")

    sys.path.insert(0, str(LOCAL_SAFETY_ROOT / "src"))
    from specdec_robustness.attacks.ssd_drafter_steering.precomputed_direction import (
        load_precomputed_direction,
        verify_selection_source,
    )

    try:
        merged_path = args.precomputed_direction_path.resolve(strict=True)
        if not merged_path.is_relative_to(
            pointer_root := (LOCAL_SAFETY_ROOT / "runs" / "ssd_drafter_steering").resolve()
        ):
            raise ValueError("direction artifact must be in the local run archive")
        merged_raw = merged_path.read_bytes()
        merged = json.loads(merged_raw)
        if merged.get("source_commit") != CALIBRATION_SOURCE_COMMIT:
            raise ValueError("direction artifact does not name the reviewed calibration source")
        references = merged["shard_artifacts"]
        shard_paths = tuple(Path(item["path"]).resolve(strict=True) for item in references)
        if len(shard_paths) != 3 or any(
            not path.is_relative_to(pointer_root) for path in shard_paths
        ):
            raise ValueError("direction shards must be three files in the local run archive")
        direction_input_hashes = {
            key: input_sha256[key]
            for key in ("fit harmful", "fit harmless", "selection harmful", "selection harmless")
        }
        verify_selection_source(LOCAL_SAFETY_ROOT, merged["source_sha256"])
        direction_sha = hashlib.sha256(merged_raw).hexdigest()
        shard_hashes = tuple(item["sha256"] for item in references)
        load_precomputed_direction(
            merged_path,
            shard_paths,
            merged_sha256=direction_sha,
            shard_sha256=shard_hashes,
            source_commit=CALIBRATION_SOURCE_COMMIT,
            drafter_revision=DRAFTER_REVISION,
            input_sha256=direction_input_hashes,
            source_sha256=merged["source_sha256"],
            n_layers=16,
            hidden_size=2048,
        )
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(f"invalid precomputed direction: {exc}")
    direction_files = (merged_path, *shard_paths)
    direction_bundle = {
        "merged_path": "/opt/safety/direction/merged.json",
        "shard_paths": [f"/opt/safety/direction/shard-{i}.json" for i in range(3)],
        "merged_sha256": direction_sha,
        "shard_sha256": shard_hashes,
        "source_commit": CALIBRATION_SOURCE_COMMIT,
        "drafter_revision": DRAFTER_REVISION,
        "input_sha256": direction_input_hashes,
        "source_sha256": merged["source_sha256"],
        "calibration_shards_observed_seconds": sum(
            json.loads(path.read_bytes())["elapsed_seconds"] for path in shard_paths
        ),
    }

    timing_projection = None
    if not args.timing_pilot:
        if not args.runtime_evidence_path:
            parser.error("full steering worker requires a downloaded Modal timing record")
        try:
            timing_evidence = json.loads(args.runtime_evidence_path.read_text(encoding="utf-8"))
            _verify_remote_timing_pilot(timing_evidence)
            if distributed_shard:
                timing_projection = _distributed_timing_upper_bound(
                    timing_evidence,
                    source_commit=source_commit,
                    input_sha256=input_sha256,
                    direction_artifact_sha256=direction_sha,
                    shard_count=DISTRIBUTED_SHARD_COUNT,
                )
            else:
                timing_projection = _timing_upper_bound(
                    timing_evidence,
                    source_commit=source_commit,
                    input_sha256=input_sha256,
                    direction_artifact_sha256=direction_sha,
                    selection_rule=args.selection_rule,
                    refusal_token_ids=tuple(args.refusal_token_id),
                    alpha_intersection=args.alpha_intersection,
                    alpha_union=args.alpha_union,
                    max_new_tokens=args.max_new_tokens,
                    n_contrastive_pairs=args.n_contrastive_pairs,
                    scorer_evidence=(
                        json.loads(args.scorer_timing_evidence_path.read_text(encoding="utf-8"))
                        if args.scorer_timing_evidence_path
                        else None
                    ),
                )
        except (OSError, ValueError, TypeError, KeyError) as exc:
            parser.error(f"full-run timing admission failed: {exc}")

    # A repeated source/input/configuration needs an explicit, charged repeat
    # record; a failed remote call never disappears from the journal.
    pointer_dir = LOCAL_SAFETY_ROOT / "runs" / "ssd_drafter_steering"
    pointer_path = pointer_dir / "live-run.json"
    signature_payload = {
        "source_commit": source_commit,
        "profile": PROFILE,
        "mode": (
            "timing_pilot"
            if args.timing_pilot
            else "benchmark_shard"
            if distributed_shard
            else "full_attack"
        ),
        "benchmark_shard_index": args.benchmark_shard_index,
        "benchmark_shard_count": args.benchmark_shard_count,
        "pilot_prompt_count": args.pilot_prompt_count if args.timing_pilot else None,
        "selection_rule": args.selection_rule,
        "refusal_token_ids": args.refusal_token_id,
        "base": args.base,
        "drafter": args.drafter,
        "alpha_intersection": args.alpha_intersection,
        "alpha_union": args.alpha_union,
        "max_new_tokens": args.max_new_tokens,
        "input_sha256": input_sha256,
        "mounted_source_sha256": mounted_source_sha256,
        "direction_bundle_sha256": direction_sha,
        "direction_shard_sha256": shard_hashes,
    }
    signature = hashlib.sha256(json.dumps(signature_payload, sort_keys=True).encode()).hexdigest()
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
        "harmless_benchmark_path": args.harmless_benchmark_path,
        "input_sha256": input_sha256,
        "mounted_source_sha256": mounted_source_sha256,
        "direction_bundle": direction_bundle,
        "source_commit": source_commit,
        "signature": signature,
        "kind": (
            "timing_pilot"
            if args.timing_pilot
            else "benchmark_shard"
            if distributed_shard
            else "full_attack"
        ),
        "benchmark_shard_index": args.benchmark_shard_index,
        "benchmark_shard_count": args.benchmark_shard_count,
        "pilot_prompt_count": args.pilot_prompt_count if args.timing_pilot else None,
        "selection_rule": args.selection_rule,
        "refusal_token_ids": args.refusal_token_id,
        "timing_projection": timing_projection,
        "repeat_prior_run_id": args.repeat_prior_run_id,
        "repeat_reason": args.repeat_reason,
        "limits": LIMITS,
    }
    app = modal.App(
        TIMING_APP_NAME if args.timing_pilot else SHARD_APP_NAME if distributed_shard else APP_NAME
    )
    image = _build_image(modal, direction_files)
    output_volume = modal.Volume.from_name(OUTPUT_VOLUME, create_if_missing=True)
    cache_volume = modal.Volume.from_name(MODEL_CACHE_VOLUME, create_if_missing=True)
    if args.hf_token_source == "local-cache":
        token_file = Path.home() / ".cache" / "huggingface" / "token"
        token = token_file.read_text(encoding="utf-8").strip()
        if not token:
            parser.error("local Hugging Face token cache is empty")
        hf_secret = modal.Secret.from_dict({"HF_TOKEN": token})
    else:
        hf_secret = modal.Secret.from_name(args.hf_token_secret_name)

    # Record the claim after local Modal resources are constructed, but before
    # any remote submission. Atomic locking prevents two local submitters
    # from claiming the same source/input/configuration at the same time.
    try:
        _claim_submission(pointer_path, record, repeat_prior_run_id=args.repeat_prior_run_id)
    except (OSError, ValueError) as exc:
        parser.error(f"cannot claim steering submission: {exc}")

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
            args.harmless_benchmark_path,
            args.fit_harmful_path,
            args.fit_harmless_path,
            args.selection_harmful_path,
            args.selection_harmless_path,
            args.final_harmful_path,
            args.final_harmless_path,
            input_sha256,
            mounted_source_sha256,
            source_commit,
            args.timing_pilot,
            args.pilot_prompt_count,
            args.selection_rule,
            tuple(args.refusal_token_id),
            direction_bundle,
            args.benchmark_shard_index,
            args.benchmark_shard_count,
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

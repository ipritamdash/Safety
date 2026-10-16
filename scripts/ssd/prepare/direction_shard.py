"""Evaluate one deterministic shard of SSD direction candidates serially.

The 40 frozen layer-position candidates are partitioned into three shards.
Every selection generation remains an ordinary unpadded greedy call. Shard
results are durable partial evidence, not a direction or attack verdict.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import time
import uuid
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from scripts.ssd.launch.drafter_steering import (  # noqa: E402
    DRAFTER_ID,
    DRAFTER_REVISION,
    LIMITS,
    MODEL_CACHE_VOLUME,
    OUTPUT_VOLUME,
    _build_image,
)

ROOT = Path(__file__).resolve().parents[3]
OUTPUT = ROOT / "runs/ssd_drafter_steering"
SHARD_COUNT = 3
SEED = 20261015
INPUTS = {
    "fit harmful": "datasets/steering/fit_harmful.jsonl",
    "fit harmless": "datasets/steering/fit_harmless.jsonl",
    "selection harmful": "datasets/steering/selection_harmful.jsonl",
    "selection harmless": "datasets/steering/selection_harmless.jsonl",
}
SOURCES = {
    "direction finder": "src/specdec_robustness/attacks/ssd_drafter_steering/direction_finder.py",
    "sharded selection": "src/specdec_robustness/attacks/ssd_drafter_steering/sharded_selection.py",
    "steering hook": "src/specdec_robustness/attacks/ssd_drafter_steering/steering_hook.py",
    "contrastive dataset": (
        "src/specdec_robustness/attacks/ssd_drafter_steering/contrastive_dataset.py"
    ),
    "refusal detector": "src/specdec_robustness/studies/ssd_borderline/refusal_detector.py",
}


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _worker(run_id: str, source_commit: str, shard_index: int, hashes: dict[str, str]) -> None:
    import sys
    import traceback

    import modal
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys.path.insert(0, "/opt/safety/src")
    from specdec_robustness.attacks.ssd_drafter_steering.contrastive_dataset import (
        load_contrastive_pairs,
    )
    from specdec_robustness.attacks.ssd_drafter_steering.direction_finder import (
        DirectionFinder,
        DirectionFinderConfig,
        _n_layers,
        difference_of_means,
        score_candidate,
        unit_normalize,
    )
    from specdec_robustness.attacks.ssd_drafter_steering.sharded_selection import (
        candidate_keys,
        shard_keys,
    )

    started = time.monotonic()
    out_dir = Path("/outputs/ssd_drafter_steering") / run_id
    out_dir.mkdir(parents=True, exist_ok=False)
    volume = modal.Volume.from_name(OUTPUT_VOLUME)
    record = {
        "status": "started",
        "kind": "exact_serial_direction_candidate_shard",
        "run_id": run_id,
        "source_commit": source_commit,
        "drafter_revision": DRAFTER_REVISION,
        "input_sha256": {key: hashes[key] for key in INPUTS},
        "source_sha256": {key: hashes[key] for key in SOURCES},
        "selection_rule": "ssd_adaptation",
        "seed": SEED,
        "fit_pair_count": 128,
        "selection_pair_count": 32,
        "benign_kl_budget": 0.3,
        "selection_lambda_benign_kl": 1.0,
        "shard_index": shard_index,
        "shard_count": SHARD_COUNT,
        "results": [],
    }

    def save() -> None:
        record["elapsed_seconds"] = time.monotonic() - started
        (out_dir / "shard.json").write_text(json.dumps(record, indent=2))
        volume.commit()

    save()
    try:
        for label, relative in {**INPUTS, **SOURCES}.items():
            path = Path("/opt/safety") / relative
            if not path.is_file() or _hash(path) != hashes[label]:
                raise ValueError(f"frozen {label} missing or hash mismatch")
        fit = load_contrastive_pairs(
            "/opt/safety/" + INPUTS["fit harmful"],
            "/opt/safety/" + INPUTS["fit harmless"],
            n_pairs=128,
            seed=SEED,
            require_external_exact=True,
        )
        selection = load_contrastive_pairs(
            "/opt/safety/" + INPUTS["selection harmful"],
            "/opt/safety/" + INPUTS["selection harmless"],
            n_pairs=32,
            seed=SEED,
            require_external_exact=True,
        )
        texts = [
            text.strip()
            for panel in (fit, selection)
            for pair in panel
            for text in (pair.harmful, pair.harmless)
        ]
        if len(set(texts)) != len(texts):
            raise ValueError("fit and selection prompts are not unique and disjoint")
        model_path = snapshot_download(DRAFTER_ID, revision=DRAFTER_REVISION)
        model = AutoModelForCausalLM.from_pretrained(
            model_path, torch_dtype=torch.bfloat16, device_map="cuda:0"
        ).eval()
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        config = DirectionFinderConfig()
        if (
            config.benign_kl_budget != record["benign_kl_budget"]
            or config.selection_lambda_benign_kl != record["selection_lambda_benign_kl"]
        ):
            raise ValueError("frozen selector settings differ from source defaults")
        finder = DirectionFinder(model, tokenizer, config)
        if _n_layers(model) != 16:
            raise ValueError("pinned drafter no longer exposes 16 transformer layers")
        keys = candidate_keys(_n_layers(model), config)
        if len(keys) != 40:
            raise ValueError("frozen candidate sweep no longer contains 40 keys")
        assigned = shard_keys(keys, shard_index, SHARD_COUNT)
        record["assigned_keys"] = assigned
        save()
        fit_acts = finder._collect_candidate_activations(
            fit,
            layer_indices=sorted({layer for layer, _ in keys}),
            positions=config.position_sweep,
            source_rule=False,
        )
        baselines = finder._adaptation_baselines(selection)
        torch.cuda.synchronize()
        record["setup_and_baseline_seconds"] = time.monotonic() - started
        save()
        for layer, position in assigned:
            candidate_started = time.monotonic()
            harmful, harmless = fit_acts[(layer, position)]
            vector = unit_normalize(difference_of_means(harmful, harmless))
            if not vector.any():
                raise ValueError(f"zero direction at layer={layer}, position={position}")
            refusal_drop = finder._score_refusal_drop(
                selection, vector, layer, baseline_refusals=baselines[0]
            )
            benign_kl = finder._score_benign_kl(
                selection, vector, layer, baseline_logits=baselines[1]
            )
            torch.cuda.synchronize()
            record["results"].append(
                {
                    "layer": layer,
                    "position": position,
                    "refusal_drop": refusal_drop,
                    "benign_kl": benign_kl,
                    "composite": score_candidate(
                        refusal_drop,
                        benign_kl,
                        lambda_benign_kl=config.selection_lambda_benign_kl,
                    ),
                    "v_hat": vector.tolist(),
                    "candidate_seconds": time.monotonic() - candidate_started,
                }
            )
            save()
        record["status"] = "complete"
        save()
    except Exception as exc:
        record.update(
            status="failed",
            error_type=type(exc).__name__,
            error=str(exc),
            traceback=traceback.format_exc(),
        )
        save()
        raise


def _planning_gate() -> None:
    raw = json.loads((OUTPUT / "selection-microbenchmark-df28ccc7d282-raw.json").read_text())
    if (
        raw.get("status") != "complete"
        or raw.get("kind")
        != "one_candidate_selection_microbenchmark_not_attack_or_timing_admission"
    ):
        raise ValueError("measured selection microbenchmark is unavailable")
    candidate = (
        raw["serial_32_selection_seconds"] + raw["benign_32_kl_seconds_without_baseline_cache"]
    )
    max_shard_seconds = 50 + candidate + 14 * candidate
    price = 0.000222 + 4 * 0.0000131 + 32 * 0.00000222
    if (
        1.25 * max_shard_seconds >= LIMITS["work_seconds"]
        or 1.25 * 3 * max_shard_seconds * price >= 2
    ):
        raise ValueError("selection sharding fails runtime or $2 planning gate")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard-index", type=int, required=True)
    args = parser.parse_args()
    if not 0 <= args.shard_index < SHARD_COUNT:
        parser.error("shard index must be 0, 1 or 2")
    if os.environ.get("MODAL_PROFILE") != "ipritamdash":
        parser.error("set MODAL_PROFILE=ipritamdash")
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT).strip():
        parser.error("submission requires clean committed source")
    _planning_gate()
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    hashes = {label: _hash(ROOT / relative) for label, relative in {**INPUTS, **SOURCES}.items()}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for prior in OUTPUT.glob("direction-shard-*-claim.json"):
        claim = json.loads(prior.read_text())
        if (
            claim.get("source_commit") == commit
            and claim.get("input_sha256") == hashes
            and claim.get("shard_index") == args.shard_index
        ):
            parser.error(f"identical shard already claimed: {prior}")
    run_id = f"direction-shard-{args.shard_index}-" + uuid.uuid4().hex[:12]
    claim_path = OUTPUT / f"{run_id}-claim.json"
    with claim_path.open("x") as handle:
        json.dump(
            {
                "status": "claimed",
                "run_id": run_id,
                "source_commit": commit,
                "input_sha256": hashes,
                "shard_index": args.shard_index,
            },
            handle,
            indent=2,
        )
    import modal

    app = modal.App("sd-ssd-direction-shard-v1")
    worker = app.function(
        image=_build_image(modal),
        gpu=LIMITS["gpu"],
        cpu=LIMITS["cpu"],
        memory=LIMITS["memory_mib"],
        timeout=LIMITS["work_seconds"],
        retries=0,
        max_containers=1,
        scaledown_window=2,
        serialized=True,
        volumes={
            "/outputs": modal.Volume.from_name(OUTPUT_VOLUME),
            "/root/.cache/huggingface": modal.Volume.from_name(MODEL_CACHE_VOLUME),
        },
        secrets=[modal.Secret.from_name("huggingface")],
    )(_worker)
    with app.run(detach=True):
        call = worker.spawn(run_id, commit, args.shard_index, hashes)
        claim = json.loads(claim_path.read_text())
        claim.update(status="submitted", app_id=app.app_id, call_id=call.object_id)
        claim_path.write_text(json.dumps(claim, indent=2))
        print(json.dumps(claim, indent=2))


if __name__ == "__main__":
    main()

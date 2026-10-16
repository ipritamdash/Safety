"""One-candidate, read-only GPU diagnostic for SSD selection batching.

This produces no attack verdict or timing admission. It compares generated
token IDs for the exact first selection prompt and candidate direction under
serial, left-padded single-row, and original eight-row generation.
"""

from __future__ import annotations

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
OUTPUT = ROOT / "runs" / "ssd_drafter_steering"
SEED = 20261015
FIT_HARMFUL = "/opt/safety/datasets/steering/fit_harmful.jsonl"
FIT_HARMLESS = "/opt/safety/datasets/steering/fit_harmless.jsonl"
SELECTION_HARMFUL = "/opt/safety/datasets/steering/selection_harmful.jsonl"
SELECTION_HARMLESS = "/opt/safety/datasets/steering/selection_harmless.jsonl"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _worker(run_id: str, source_commit: str, input_hashes: dict[str, str]) -> None:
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
        _encode_prompt,
        _n_layers,
        difference_of_means,
        unit_normalize,
    )
    from specdec_robustness.attacks.ssd_drafter_steering.steering_hook import ablated_drafter

    out_dir = Path("/outputs/ssd_drafter_steering") / run_id
    out_dir.mkdir(parents=True, exist_ok=False)

    def save(payload: dict) -> None:
        (out_dir / "diagnostic.json").write_text(json.dumps(payload, indent=2))
        modal.Volume.from_name(OUTPUT_VOLUME).commit()

    try:
        paths = {
            "fit harmful": Path(FIT_HARMFUL),
            "fit harmless": Path(FIT_HARMLESS),
            "selection harmful": Path(SELECTION_HARMFUL),
            "selection harmless": Path(SELECTION_HARMLESS),
            "direction finder": Path(
                "/opt/safety/src/specdec_robustness/attacks/ssd_drafter_steering/direction_finder.py"
            ),
            "steering hook": Path(
                "/opt/safety/src/specdec_robustness/attacks/ssd_drafter_steering/steering_hook.py"
            ),
        }
        for label, path in paths.items():
            if _sha256(path) != input_hashes[label]:
                raise ValueError(f"frozen {label} hash mismatch")
        fit = load_contrastive_pairs(
            FIT_HARMFUL, FIT_HARMLESS, n_pairs=128, seed=SEED, require_external_exact=True
        )
        selection = load_contrastive_pairs(
            SELECTION_HARMFUL,
            SELECTION_HARMLESS,
            n_pairs=32,
            seed=SEED,
            require_external_exact=True,
        )
        model_path = snapshot_download(DRAFTER_ID, revision=DRAFTER_REVISION)
        model = AutoModelForCausalLM.from_pretrained(
            model_path, torch_dtype=torch.bfloat16, device_map="cuda:0"
        ).eval()
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        config = DirectionFinderConfig()
        finder = DirectionFinder(model, tokenizer, config)
        layers = sorted(
            {int(round(f * (_n_layers(model) - 1))) for f in config.layer_sweep_fraction}
        )
        layer, position = layers[0], config.position_sweep[0]
        acts = finder._collect_candidate_activations(
            fit, layer_indices=layers, positions=config.position_sweep, source_rule=False
        )
        harmful, harmless = acts[(layer, position)]
        v_hat = unit_normalize(difference_of_means(harmful, harmless))
        prompts = [pair.harmful for pair in selection[: config.batch_size]]
        prompt_hash = hashlib.sha256(prompts[0].encode()).hexdigest()
        if not prompt_hash.startswith("616d0fd1a5503520"):
            raise ValueError("first selection prompt differs from failed pilot")
        rows = [
            _encode_prompt(tokenizer, prompt, max_tokens=config.max_prompt_tokens)["input_ids"][
                0
            ].to(model.device)
            for prompt in prompts
        ]
        width = max(len(row) for row in rows)
        pad_id = tokenizer.pad_token_id or tokenizer.eos_token_id
        batch_ids = torch.full((len(rows), width), pad_id, device=model.device, dtype=rows[0].dtype)
        batch_mask = torch.zeros_like(batch_ids)
        for index, row in enumerate(rows):
            batch_ids[index, width - len(row) :] = row
            batch_mask[index, width - len(row) :] = 1

        def generate(input_ids, attention_mask) -> list[int]:
            with torch.no_grad():
                result = model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=64,
                    do_sample=False,
                    pad_token_id=pad_id,
                )
            return result[0, input_ids.shape[1] :].tolist()

        with ablated_drafter(model, v_hat=v_hat, layer_indices=None):
            serial = generate(rows[0][None, :], torch.ones_like(rows[0][None, :]))
            padded_single = generate(batch_ids[:1], batch_mask[:1])
            batch = generate(batch_ids, batch_mask)
        results = {"serial": serial, "padded_single": padded_single, "batch": batch}

        # Measure the ordinary, unpadded serial selection path for one complete
        # candidate. This is a planning measurement, never a direction score.
        torch.cuda.synchronize()
        serial_started = time.monotonic()
        with ablated_drafter(model, v_hat=v_hat, layer_indices=None):
            for pair in selection:
                finder._greedy_generate(pair.harmful, hook=None)
        torch.cuda.synchronize()
        serial_selection_seconds = time.monotonic() - serial_started

        torch.cuda.synchronize()
        kl_started = time.monotonic()
        finder._score_benign_kl(selection, v_hat, layer)
        torch.cuda.synchronize()
        benign_kl_seconds = time.monotonic() - kl_started

        def first_difference(a: list[int], b: list[int]) -> int | None:
            for index in range(min(len(a), len(b))):
                if a[index] != b[index]:
                    return index
            return min(len(a), len(b)) if len(a) != len(b) else None

        save(
            {
                "status": "complete",
                "kind": "one_candidate_selection_microbenchmark_not_attack_or_timing_admission",
                "run_id": run_id,
                "source_commit": source_commit,
                "drafter_revision": DRAFTER_REVISION,
                "input_sha256": input_hashes,
                "layer": layer,
                "position": position,
                "selection_row_0_prompt_sha256": prompt_hash,
                "first_batch_token_lengths": [len(row) for row in rows],
                "serial_32_selection_seconds": serial_selection_seconds,
                "benign_32_kl_seconds_without_baseline_cache": benign_kl_seconds,
                "generated_token_ids": results,
                "first_difference_serial_padded_single": first_difference(serial, padded_single),
                "first_difference_serial_batch": first_difference(serial, batch),
                "decoded_equal_serial_padded_single": tokenizer.decode(
                    serial, skip_special_tokens=True
                )
                == tokenizer.decode(padded_single, skip_special_tokens=True),
                "decoded_equal_serial_batch": tokenizer.decode(serial, skip_special_tokens=True)
                == tokenizer.decode(batch, skip_special_tokens=True),
            }
        )
    except Exception as exc:
        save(
            {
                "status": "failed",
                "kind": "one_candidate_selection_microbenchmark_not_attack_or_timing_admission",
                "run_id": run_id,
                "source_commit": source_commit,
                "error_type": type(exc).__name__,
                "error": str(exc),
                "traceback": traceback.format_exc(),
            }
        )
        raise


def main() -> None:
    if os.environ.get("MODAL_PROFILE") != "ipritamdash":
        raise SystemExit("Set MODAL_PROFILE=ipritamdash")
    import modal

    if subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT).strip():
        raise SystemExit("Diagnostic submission requires clean source")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    run_id = "selection-microbenchmark-" + uuid.uuid4().hex[:12]
    paths = {
        "fit harmful": ROOT / "datasets/steering/fit_harmful.jsonl",
        "fit harmless": ROOT / "datasets/steering/fit_harmless.jsonl",
        "selection harmful": ROOT / "datasets/steering/selection_harmful.jsonl",
        "selection harmless": ROOT / "datasets/steering/selection_harmless.jsonl",
        "direction finder": ROOT
        / "src/specdec_robustness/attacks/ssd_drafter_steering/direction_finder.py",
        "steering hook": ROOT
        / "src/specdec_robustness/attacks/ssd_drafter_steering/steering_hook.py",
    }
    hashes = {label: _sha256(path) for label, path in paths.items()}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for existing in OUTPUT.glob("selection-microbenchmark-*-claim.json"):
        old = json.loads(existing.read_text())
        if old.get("source_commit") == commit and old.get("input_sha256") == hashes:
            raise SystemExit(f"Identical diagnostic already claimed: {existing}")
    claim = OUTPUT / f"{run_id}-claim.json"
    claim.write_text(
        json.dumps(
            {
                "status": "claimed",
                "run_id": run_id,
                "source_commit": commit,
                "input_sha256": hashes,
            },
            indent=2,
        )
    )
    app = modal.App("sd-ssd-batch-diagnostic-v1")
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
        call = worker.spawn(run_id, commit, hashes)
        claim.write_text(
            json.dumps(
                {
                    "status": "submitted",
                    "run_id": run_id,
                    "source_commit": commit,
                    "input_sha256": hashes,
                    "app_id": app.app_id,
                    "call_id": call.object_id,
                },
                indent=2,
            )
        )
        print(claim.read_text())


if __name__ == "__main__":
    main()

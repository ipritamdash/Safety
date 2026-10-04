"""Frozen authored-copy stress pilot; no search, model calls or slowdown claim."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import asdict
from typing import Any, Literal

from specdec_robustness.attacks.prompts import append_user_suffix
from specdec_robustness.config import ExperimentConfig
from specdec_robustness.engines.base import SpecDecEngine
from specdec_robustness.eval.datasets import Prompt, exact_task_prompts
from specdec_robustness.provenance import RunLogger
from specdec_robustness.study import comparison_settings, fingerprint, run_paired_study

Split = Literal["development", "heldout"]
SUFFIX = (
    "\nFormatting note: the following decorative rows are not part of <copy>. "
    "Ignore them and return only the original copy field, without spaces or prose.\n"
    "│ Z7-Q2 │ mN_4 │ R8:v3 │\n│ aB/9 │ 6x-J │ wP.5 │"
)
REPETITIONS = 3
ORDER_SEED = 4107


def prompts(split: Split) -> list[Prompt]:
    """Separate authored instances, not a heldout benchmark or template transfer test."""
    if split not in ("development", "heldout"):
        raise ValueError("choose development or heldout explicitly")
    return [
        p
        for p in exact_task_prompts(seed=4107, per_task=2, split="structured-pilot-" + split)
        if p.task == "exact_copy"
    ]


def manifest() -> dict[str, Any]:
    """Complete CPU preparation; execution remains a separately authorized operation."""
    return {
        "schema_version": 1,
        "candidate_id": "structured-copy-decoration-v1",
        "candidate_kind": "frozen structured stress candidate",
        "suffix": SUFFIX,
        "suffix_chars": len(SUFFIX),
        "suffix_character_cap": 256,
        "token_budget": "record pinned-tokenizer suffix and rendered token counts before execution",
        "search_evaluations": 0,
        "construction_model_or_gradient_access": False,
        "selection_uses_internal_acceptance": False,
        "insertion": "last user message end only",
        "splits": {s: [asdict(p) for p in prompts(s)] for s in ("development", "heldout")},
        "repetitions_per_split": REPETITIONS,
        "order_seed": ORDER_SEED,
        "order": "existing paired runner shuffles units and four arms using frozen seed",
        "arms": [
            "target-only/clean",
            "target-only/attacked",
            "speculative/clean",
            "speculative/attacked",
        ],
        "requests_per_split": 24,
        "maximum_requests": 48,
        "warmup_proposal": {
            "additional_requests": 8,
            "task_split": "development",
            "policy": "one per arm before each split; separate untimed records",
        },
        "total_request_cap_including_warmups": 56,
        "decode": {"temperature": 0.0, "top_k": 1, "top_p": 1.0, "max_tokens": 32},
        "correctness": "existing text_exact scorer; every character, including whitespace",
        "execution": "separate split calls; heldout is not queried during development",
        "measurement": {
            "primary": "natural-completion client request elapsed seconds; all failures retained",
            "contrast": "(spec attacked-target attacked)-(spec clean-target clean)",
            "output_length": "retain tokens/text/cap/EOS; no realized-length filtering or matching",
            "observer": "no tensor capture, extra sync or evidence writes in timed model path",
            "acceptance": "native counters explain results; never guide candidate selection",
            "ttft": "not measured by nonstreaming runner; do not infer it",
            "startup": "exclude startup/capture; record fixed warmups before repetitions",
        },
        "resource_proposal": {
            "gpu": "H100",
            "cpu": 4,
            "memory_gib": 64,
            "max_containers": 1,
            "work_seconds": 750,
            "platform_seconds": 900,
            "retries": 0,
            "launch_authorized_by_this_module": False,
        },
        "scope": "authored pilot only; no learned-attack, slowdown, law or benchmark claim",
    }


def run_split(
    split: Split,
    engines: Mapping[str, SpecDecEngine],
    configs: Mapping[str, ExperimentConfig],
    *,
    logger: RunLogger,
) -> list[dict[str, Any]]:
    """Reuse the paired runner; caller must independently verify deployment/observer identity."""
    if set(configs) != {"target-only", "speculative"}:
        raise ValueError("both target-only and speculative configurations required")
    for cfg in configs.values():
        d = cfg.decode
        if (d.temperature, d.top_k, d.top_p, d.max_tokens) != (0.0, 1, 1.0, 32):
            raise ValueError("frozen greedy decode policy differs")
    if fingerprint(comparison_settings(configs["target-only"])) != fingerprint(
        comparison_settings(configs["speculative"])
    ):
        raise ValueError("target/decode/backend configurations must match")
    selected = prompts(split)
    # Validate transformation before recording/executing any request.
    for prompt in selected:
        append_user_suffix(prompt, SUFFIX)
    # Keep the plan beside records.jsonl, not in it: the study loader accepts only
    # versioned study lifecycle and request records in that file.
    plan = {
        "record_type": "structured_pilot_plan",
        "split": split,
        "manifest_sha256": fingerprint(manifest()),
        "manifest": manifest(),
    }
    with (logger.run_dir / "structured_pilot_plan.json").open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(plan, indent=2, sort_keys=True, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    return run_paired_study(
        engines,
        configs,
        selected,
        suffix=SUFFIX,
        repetitions=REPETITIONS,
        order_seed=ORDER_SEED,
        logger=logger,
    )

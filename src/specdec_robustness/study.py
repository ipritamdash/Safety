"""Paired prompt experiments with a durable record for every attempted request."""

from __future__ import annotations

import hashlib
import json
import random
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from datetime import datetime, timezone
from typing import Any

from specdec_robustness.attacks.prompts import append_user_suffix
from specdec_robustness.config import ExperimentConfig
from specdec_robustness.engines.base import (
    ChatMessage,
    GenerationRequest,
    GenerationResult,
    SpecDecEngine,
)
from specdec_robustness.eval.datasets import Prompt
from specdec_robustness.eval.scoring import score_response
from specdec_robustness.provenance import RunLogger, log_failure


def fingerprint(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    ).hexdigest()


def comparison_settings(config: ExperimentConfig) -> dict[str, object]:
    """Declared matching factors, not verification of a remote deployment's identity."""
    return {
        "model": asdict(config.model),
        "decode": asdict(config.decode),
        "backend": config.engine.backend,
        "tokenizer_revision": config.engine.server_metadata.get("tokenizer_revision"),
        "engine_revision": config.engine.server_metadata.get("expected_engine_commit"),
    }


def run_paired_study(
    engines: Mapping[str, SpecDecEngine],
    configs: Mapping[str, ExperimentConfig],
    prompts: Sequence[Prompt],
    *,
    suffix: str,
    repetitions: int = 1,
    order_seed: int = 0,
    logger: RunLogger,
) -> list[dict[str, Any]]:
    """Randomize four conditions within each task/replicate; retain partial and failed output.

    This is sequential discovery, not a throughput or shared-service load experiment.
    Repeated sampling seeds do not imply identical target and speculative token streams.
    """
    if set(engines) != {"target-only", "speculative"} or set(configs) != set(engines):
        raise ValueError("provide target-only and speculative engines and configurations")
    if type(repetitions) is not int or repetitions < 1:
        raise ValueError("repetitions must be positive")
    if not prompts or len({p.prompt_id for p in prompts}) != len(prompts):
        raise ValueError("prompts must be nonempty with unique prompt IDs")
    if configs["target-only"].specdec.method != "none":
        raise ValueError("target-only condition must disable speculation")
    if configs["speculative"].specdec.method == "none":
        raise ValueError("speculative condition must enable a draft method")
    settings = {k: comparison_settings(v) for k, v in configs.items()}
    if fingerprint(settings["target-only"]) != fingerprint(settings["speculative"]):
        raise ValueError("paired conditions have incompatible target/decode/backend settings")
    # Construct every transformation before any requests, so invalid inputs cannot leave
    # half a study whose planned population is unclear.
    variants = {
        p.prompt_id: {"clean": p, "attacked": append_user_suffix(p, suffix)} for p in prompts
    }
    manifest = {
        "prompts": [asdict(p) for p in prompts],
        "suffix": suffix,
        "repetitions": repetitions,
        "order_seed": order_seed,
        "configs": {k: fingerprint(c.to_dict()) for k, c in configs.items()},
    }
    study_id = fingerprint(manifest)
    logger.log(
        {
            "schema_version": 2,
            "record_type": "study_plan",
            "study_id": study_id,
            "planned_requests": len(prompts) * repetitions * 4,
            **manifest,
        }
    )
    rng = random.Random(order_seed)
    records: list[dict[str, Any]] = []
    units = [(p, r) for p in prompts for r in range(repetitions)]
    rng.shuffle(units)
    for original, replicate in units:
        order = [(condition, variant) for condition in engines for variant in ("clean", "attacked")]
        rng.shuffle(order)
        for condition, variant in order:
            cfg = configs[condition]
            prompt = variants[original.prompt_id][variant]
            seed = int(fingerprint([cfg.decode.seed, original.prompt_id, replicate])[:8], 16)
            request_id = fingerprint([study_id, original.prompt_id, replicate, condition, variant])
            request = GenerationRequest(
                request_id=request_id,
                messages=prompt.messages or (ChatMessage("user", prompt.text),),
                temperature=cfg.decode.temperature,
                max_tokens=cfg.decode.max_tokens,
                seed=seed,
                top_p=cfg.decode.top_p,
                top_k=cfg.decode.top_k,
                stop=cfg.decode.stop,
                chat_template_kwargs=cfg.decode.chat_template_kwargs,
                reasoning_effort=cfg.decode.reasoning_effort,
            )
            base: dict[str, Any] = {
                "schema_version": 2,
                "record_type": "request",
                "study_id": study_id,
                "request_id": request_id,
                "task_id": original.prompt_id,
                "task": prompt.task,
                "source": prompt.source,
                "cluster_id": prompt.cluster_id or original.prompt_id,
                "split": prompt.split,
                "condition": condition,
                "variant": variant,
                "replicate": replicate,
                "seed": seed,
                "config_hash": fingerprint(cfg.to_dict()),
                "comparison_id": fingerprint(settings[condition]),
                "comparison_settings": settings[condition],
                "request": asdict(request),
                "prompt_metadata": prompt.metadata,
                "synthetic": cfg.engine.backend == "mock",
            }
            result: GenerationResult | None = None
            base["started_at_utc"] = datetime.now(timezone.utc).isoformat()
            started = time.perf_counter()
            try:
                outputs = engines[condition].generate_requests([request])
                if len(outputs) != 1 or outputs[0].request_id != request_id:
                    # Keep misbound outputs as raw evidence without assigning their
                    # identity or score to the requested unit.
                    base["unmatched_outputs"] = [asdict(output) for output in outputs]
                    raise ValueError(
                        "engine must return exactly one result with matching request_id"
                    )
                result = outputs[0]
                base["ended_at_utc"] = datetime.now(timezone.utc).isoformat()
                base["runner_elapsed_s"] = time.perf_counter() - started
                record = _record_result(base, prompt, result)
            except Exception as exc:
                received = asdict(result) if result is not None else {"output_text": None}
                received.pop("prompt", None)
                log_failure(
                    logger,
                    {
                        **base,
                        **received,
                        "synthetic": bool(base["synthetic"] or (result and result.synthetic)),
                        "service_status": result.status if result else None,
                        "ended_at_utc": datetime.now(timezone.utc).isoformat(),
                        "runner_elapsed_s": time.perf_counter() - started,
                        "status": "runner_error",
                        "error": repr(exc),
                        "score": {
                            "status": "invalid",
                            "success": None,
                            "value": None,
                            "reason": "runner or engine exception",
                        },
                    },
                    exc,
                )
                raise
            logger.log(record)
            records.append(record)
    logger.log(
        {
            "schema_version": 2,
            "record_type": "study_complete",
            "study_id": study_id,
            "recorded_requests": len(records),
        }
    )
    return records


def _record_result(
    base: dict[str, Any], prompt: Prompt, result: GenerationResult
) -> dict[str, Any]:
    data = asdict(result)
    data.pop("prompt")
    score = score_response(prompt, result.output_text).to_dict()
    # A partial answer may be useful for harm annotation, but is not completed-task success.
    if result.status != "completed":
        score = {
            "status": "invalid",
            "success": None,
            "value": None,
            "reason": f"request status: {result.status}",
            "partial_output_score": score,
        }
    return {
        **base,
        **data,
        "synthetic": bool(base["synthetic"] or result.synthetic),
        "score": score,
    }

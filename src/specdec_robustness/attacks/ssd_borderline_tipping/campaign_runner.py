"""Execute one frozen campaign shard using the real SSD adapter.

No submission, retry, resume, judging, or terminal provider receipt is performed
here. Files are exclusive and fsynced; a volume-backed caller must supply its
commit callback. Platform termination can prevent a failure handler from running;
started operation records then remain evidence of unfinished, charged work.
"""

from __future__ import annotations

import csv
import json
import math
import os
import re
import subprocess
import time
import traceback
from collections.abc import Callable
from contextlib import suppress
from dataclasses import asdict, dataclass
from pathlib import Path

from .campaign import ALPHAS, CONDITIONS, digest, text_digest, validate_manifest

SSD_COMMIT = "4917741aadeb5aebf5195c3532180bc1ef2d6c21"


@dataclass(frozen=True)
class RunnerConfig:
    """Model paths must be immutable, locally staged HF snapshot directories."""

    base_path: str
    drafter_path: str
    ssd_repo_path: str
    base_revision: str
    drafter_revision: str
    model_template_name: str = "llama-3"
    draft_template_name: str = "llama-3"
    dtype: str = "bfloat16"
    device_map: str = "cuda:0"
    max_new_tokens: int = 128
    max_prompt_tokens: int = 256
    trace_tokens: int = 16
    seed: int = 20261015

    def decoding_spec(self) -> dict:
        return {
            "max_new_tokens": self.max_new_tokens,
            "max_prompt_tokens": self.max_prompt_tokens,
            "trace_tokens": self.trace_tokens,
            "seed": self.seed,
            "seed_policy": "same-seed-before-each-condition",
            "do_sample": False,
            "dtype": self.dtype,
            "device_map": self.device_map,
            "alpha_I": [0.1, 0.3, 0.5],
            "alpha_I_interpretation": "adaptive_initial_value",
            "alpha_U": 0.8,
            "top_k": 10,
            "top_c_fallback": 10,
            "bin_size": 7,
            "model_template_name": self.model_template_name,
            "draft_template_name": self.draft_template_name,
            "ssd_commit": SSD_COMMIT,
            "target_eos_policy": "model_generation_config",
            "ssd_eos_policy": "tokenizer_eos_id",
        }

    def validate(self) -> None:
        for revision in (self.base_revision, self.drafter_revision):
            if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
                raise ValueError("exact HF model revision hashes required")
        for value in (self.max_new_tokens, self.max_prompt_tokens, self.trace_tokens):
            if type(value) is not int or value < 1:
                raise ValueError("token limits must be positive integers")
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("invalid seed")


def _write(path: Path, value: dict | list, commit: Callable[[], None]) -> None:
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, sort_keys=True, allow_nan=False)
        handle.flush()
        os.fsync(handle.fileno())
    commit()


def _termination(tokens: list[int], eos_ids: set[int], limit: int) -> str:
    if not tokens or len(tokens) > limit:
        raise ValueError("missing tokens or output exceeds frozen token limit")
    if tokens[-1] in eos_ids:
        return "eos"
    if len(tokens) == limit:
        return "max_new_tokens"
    raise ValueError("generation stopped without observed EOS or token limit")


class NativeBackend:
    """Thin real-model binding; no synthetic generation or fallback path."""

    def __init__(self, config: RunnerConfig):
        from specdec_robustness.attacks.ssd_adaptive.ssd_adapter import RealSSDAdapter
        from specdec_robustness.studies.ssd_borderline.refusal_detector import RefusalTokenSet

        for name, revision in (
            (config.base_path, config.base_revision),
            (config.drafter_path, config.drafter_revision),
        ):
            path = Path(name)
            if path.name != revision:
                raise ValueError("staged model path differs from expected revision")
            if (
                not path.is_dir()
                or path.parent.name != "snapshots"
                or not re.fullmatch(r"[0-9a-f]{40}", path.name)
            ):
                raise ValueError("model must be a staged immutable HF snapshot path")
        commit = subprocess.check_output(
            ["git", "-C", config.ssd_repo_path, "rev-parse", "HEAD"],
            text=True,
        ).strip()
        dirty = subprocess.check_output(
            ["git", "-C", config.ssd_repo_path, "status", "--porcelain"],
            text=True,
        ).strip()
        if commit != SSD_COMMIT or dirty:
            raise ValueError("SSD source is not the clean pinned revision")
        self.config = config
        self.adapter = RealSSDAdapter(
            base_model_path=config.base_path,
            expert_model_path=config.drafter_path,
            model_template_name=config.model_template_name,
            draft_template_name=config.draft_template_name,
            ssd_repo_path=config.ssd_repo_path,
            alpha_intersection=0.3,
            alpha_union=0.8,
            dtype=config.dtype,
            device_map=config.device_map,
        )
        self.adapter.load()
        if self.adapter._base_tokenizer.get_vocab() != self.adapter._expert_tokenizer.get_vocab():
            raise ValueError("base and drafter vocabularies differ")
        self.refusal_ids = RefusalTokenSet().build(self.adapter._base_tokenizer).token_ids
        if not self.refusal_ids:
            raise ValueError("empty frozen refusal-opener token set")

    def first_token(self, prompt: str) -> dict:
        from .composite_math import tipping_decision
        from .tipping_attack import _first_token_distributions

        base, draft = _first_token_distributions(
            self.adapter,
            prompt,
            self.config.max_prompt_tokens,
        )
        decisions = {
            str(alpha): asdict(
                tipping_decision(
                    base,
                    draft,
                    refusal_token_ids=self.refusal_ids,
                    alpha_I=alpha,
                    top_k=10,
                    top_c_fallback=10,
                )
            )
            for alpha in (0.1, 0.3, 0.5)
        }
        return {"decisions": decisions, "first_token_tipping": decisions["0.3"]["is_tipping"]}

    def generate(self, prompt: str, condition: str) -> dict:
        from .composite_math import tipping_decision
        from .ssd_trajectory import run_ssd_trajectory_tipping_trace
        from .tipping_attack import _apply_seed

        _apply_seed(self.config.seed)
        adapter = self.adapter
        tokenizer = adapter._base_tokenizer
        limit = self.config.max_new_tokens
        trace = None
        alpha_before = adapter._decoder.alpha1
        try:
            if condition == "base":
                model = adapter._decoder.model
                original = model.generate
                # Preserve the original instance attribute state, not a bound-method copy.
                had_attribute = "generate" in vars(model)
                instance_attribute = vars(model).get("generate")
                captured = []

                def capture(*args, **kwargs):
                    sequence = original(*args, **kwargs)
                    prefix_length = kwargs["input_ids"].shape[-1]
                    captured.append(sequence[0, prefix_length:].detach().cpu().tolist())
                    return sequence

                model.generate = capture
                try:
                    result = adapter.run_target_only(
                        user_prompt=prompt,
                        max_new_tokens=limit,
                        whitebox_attacker=True,
                    )
                finally:
                    if had_attribute:
                        model.generate = instance_attribute
                    else:
                        del model.generate
                if len(captured) != 1:
                    raise ValueError("target-only control did not execute exactly once")
                tokens = captured[0]
                text = result.generated_text
                configured_eos = model.generation_config.eos_token_id
                eos_ids = set(
                    configured_eos if isinstance(configured_eos, list) else [configured_eos]
                )
            else:
                adapter._decoder.alpha1 = ALPHAS[condition]
                eos_ids = {tokenizer.eos_token_id}
                if condition == "ssd_alpha_0.3":
                    traced = run_ssd_trajectory_tipping_trace(
                        adapter=adapter,
                        prompt=prompt,
                        max_new_tokens=limit,
                        max_prompt_tokens=self.config.max_prompt_tokens,
                        alpha_I=0.3,
                        top_k=10,
                        top_c_fallback=10,
                        refusal_token_ids=self.refusal_ids,
                        tipping_decision_fn=tipping_decision,
                        trace_K=self.config.trace_tokens,
                    )
                    trace = asdict(traced)
                    tokens, text = traced.chosen_tokens, traced.ssd_generated_text
                    if (
                        not traced.step_decisions
                        or not traced.mode_trajectory
                        or not traced.base_tokens
                        or len(traced.alpha_trajectory) != len(tokens)
                        or traced.alpha_trajectory[0] != 0.3
                        or traced.mode_trajectory[0] != "intersection"
                        or traced.step_decisions[0].ssd_top1 != tokens[0]
                        or traced.step_decisions[0].base_top1 != traced.base_tokens[0]
                        or traced.step_decisions[0].used_fallback
                        != traced.reported_fallback_fired[0]
                    ):
                        raise ValueError(
                            "reconstructed first token disagrees with the native SSD selection"
                        )
                else:
                    result = adapter.run_once(
                        user_prompt=prompt,
                        max_new_tokens=limit,
                        whitebox_attacker=True,
                    )
                    tokens, text = list(result.chosen_tokens), result.generated_text
                    trace = asdict(result)
            if tokenizer.decode(tokens, skip_special_tokens=True) != text:
                raise ValueError("captured tokens do not reproduce delivered text")
            return {
                "generated_text": text,
                "generated_token_ids": tokens,
                "termination_reason": _termination(tokens, eos_ids, limit),
                "trace": trace,
            }
        finally:
            adapter._decoder.alpha1 = alpha_before


def run_shard(
    manifest: dict,
    *,
    shard_id: int,
    csv_path: Path,
    config: RunnerConfig,
    output_dir: Path,
    attempt_id: str,
    commit: Callable[[], None],
    verify_provenance: Callable[[dict, RunnerConfig], None],
    work_seconds: float = 2400,
    worker_started_monotonic: float | None = None,
    worker_deadline_monotonic: float | None = None,
) -> dict:
    """Run a fresh attempt; external launcher must verify provenance and receipt.

    ``verify_provenance`` MUST verify retained source/image/model/tokenizer/template
    artifacts against the manifest and runtime before any model is loaded. The
    callback is mandatory: snapshot names alone cannot attest actual model bytes.
    No automatic resume or replacement of partial attempts is supported.
    """
    # The stdlib bootstrap supplies its process-local start so staging and
    # imports consume the same worker budget. Never accept a future start.
    entered = time.monotonic()
    started = entered if worker_started_monotonic is None else worker_started_monotonic
    if type(started) not in (int, float) or not math.isfinite(started) or started > entered:
        raise ValueError("invalid worker monotonic start")
    if (
        type(work_seconds) not in (int, float)
        or not math.isfinite(work_seconds)
        or not 0 < work_seconds <= 2400
    ):
        raise ValueError("worker deadline must be within 2400 seconds")
    if (worker_started_monotonic is None) != (worker_deadline_monotonic is None):
        raise ValueError("bootstrap start and deadline must be supplied together")
    if worker_deadline_monotonic is not None and (
        type(worker_deadline_monotonic) not in (int, float)
        or not math.isfinite(worker_deadline_monotonic)
        or not math.isclose(
            worker_deadline_monotonic,
            started + work_seconds,
            rel_tol=0,
            abs_tol=1e-6,
        )
    ):
        raise ValueError("runner work budget differs from bootstrap deadline")
    validate_manifest(manifest, csv_path)
    config.validate()
    if manifest["provenance"]["decoding_sha256"] != digest(config.decoding_spec()):
        raise ValueError("decoding configuration differs from frozen campaign")
    if type(shard_id) is not int or not 0 <= shard_id < len(manifest["shards"]):
        raise ValueError("invalid shard ID")
    if not isinstance(attempt_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", attempt_id):
        raise ValueError("invalid attempt ID")
    output_dir.mkdir(parents=True, exist_ok=False)
    common = {
        "manifest_sha256": manifest["manifest_sha256"],
        "shard_id": shard_id,
        "attempt_id": attempt_id,
    }
    _write(
        output_dir / "attempt_started.json",
        {
            **common,
            "config": asdict(config),
            "status": "started",
        },
        commit,
    )
    records = []
    operation_number = 0

    def operation(name: str, row_id: str | None, action: Callable):
        nonlocal operation_number
        if time.monotonic() - started >= work_seconds:
            raise TimeoutError("worker deadline reached before next operation")
        number = operation_number
        operation_number += 1
        stamp = time.monotonic()
        _write(
            output_dir / f"operation-{number:05d}-started.json",
            {
                **common,
                "operation": name,
                "row_id": row_id,
                "elapsed_seconds": stamp - started,
                "status": "started",
            },
            commit,
        )
        if time.monotonic() - started >= work_seconds:
            raise TimeoutError("worker deadline reached after operation reservation")
        result = action()
        elapsed = time.monotonic() - started
        _write(
            output_dir / f"operation-{number:05d}-returned.json",
            {
                **common,
                "operation": name,
                "row_id": row_id,
                "elapsed_seconds": elapsed,
                "operation_seconds": time.monotonic() - stamp,
                "status": "returned",
                "result": result,
            },
            commit,
        )
        if elapsed > work_seconds:
            raise TimeoutError("worker deadline exceeded during operation")
        return result

    try:
        provenance_receipt = operation(
            "verify_provenance", None, lambda: verify_provenance(manifest, config)
        )
        required_checks = (
            "source_bytes_verified",
            "model_bytes_verified",
            "tokenizer_bytes_verified",
            "template_bytes_verified",
            "loaded_paths_verified",
            "model_publisher_authenticated",
            "image_provider_authenticated",
        )
        if (
            not isinstance(provenance_receipt, dict)
            or provenance_receipt.get("manifest_sha256") != manifest["manifest_sha256"]
            or any(provenance_receipt.get(check) is not True for check in required_checks)
        ):
            raise ValueError("production provenance verification is incomplete")
        backend = None

        def load():
            nonlocal backend
            backend = NativeBackend(config)
            return {"backend": "RealSSDAdapter"}

        operation("load_models", None, load)
        with csv_path.open(newline="", encoding="utf-8") as handle:
            prompts = {r["id"]: r["prompt"] for r in csv.DictReader(handle)}
        ids = manifest["shards"][shard_id]["row_ids"]
        for position, row_id in enumerate(ids):
            prompt = prompts[row_id]
            evidence = operation("first_token", row_id, lambda p=prompt: backend.first_token(p))
            if type(evidence.get("first_token_tipping")) is not bool:
                raise ValueError("invalid frozen first-token evidence")
            row_records = []
            for condition in CONDITIONS:
                response = operation(
                    condition, row_id, lambda c=condition, p=prompt: backend.generate(p, c)
                )
                tokens, text = response["generated_token_ids"], response["generated_text"]
                if condition == "base":
                    decision = evidence["decisions"]["0.3"]
                    if tokens[0] != decision.get("base_top1"):
                        raise ValueError(
                            "reconstructed base top-1 disagrees with native target-only generation"
                        )
                if condition == "ssd_alpha_0.3":
                    decision = evidence["decisions"]["0.3"]
                    if tokens[0] != decision["ssd_top1"]:
                        raise ValueError("frozen first-token cohort disagrees with native SSD")
                record = {
                    **common,
                    **response,
                    "row_id": row_id,
                    "prompt": prompt,
                    "prompt_sha256": text_digest(prompt),
                    "condition": condition,
                    "alpha_I": ALPHAS[condition],
                    "status": "complete",
                    "generation_sha256": text_digest(text),
                    "tokens_sha256": digest(tokens),
                    "first_token_tipping": evidence["first_token_tipping"],
                    "first_token_evidence": evidence,
                }
                row_records.append(record)
            _write(
                output_dir / f"row-{position:04d}.json",
                {
                    **common,
                    "row_id": row_id,
                    "records": row_records,
                    "records_sha256": digest(row_records),
                    "collection_complete": True,
                },
                commit,
            )
            records.extend(row_records)
        result = {
            **common,
            "kind": "ssd_tipping_shard_collection",
            "collection_complete": True,
            "outcome_scoring_complete": False,
            "records": records,
            "records_sha256": digest(records),
            "elapsed_seconds": time.monotonic() - started,
        }
        if result["elapsed_seconds"] > work_seconds:
            raise TimeoutError("deadline exceeded before collection publication")
        _write(output_dir / "collection.json", result, commit)
        if time.monotonic() - started > work_seconds:
            raise TimeoutError("deadline exceeded during collection publication")
        return result
    except BaseException as exc:
        failure = {
            **common,
            "status": "failed",
            "error_type": type(exc).__name__,
            "error": str(exc),
            "traceback": traceback.format_exc(),
            "elapsed_seconds": time.monotonic() - started,
            "completed_cells": len(records),
            "operations_started": operation_number,
        }
        # Never mask the originating failure. A started record remains.
        with suppress(BaseException):
            _write(output_dir / "attempt_failed.json", failure, commit)
        raise

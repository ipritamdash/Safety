"""Text chat HTTP adapter for an externally launched SGLang server.

Checked 2026-10-02 against docs.sglang.io/docs/basic_usage/openai_api_completions
and /native_api. This adapter neither starts nor reconfigures the server. Deployment
identity and verification intent in configuration remain operator declarations. Nonstreaming
responses cannot provide TTFT, token delays, exact output token IDs or speculative counters.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Sequence
from dataclasses import asdict
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from specdec_robustness.config import DecodeConfig, EngineConfig, ModelConfig, SpecDecodeConfig
from specdec_robustness.engines.base import GenerationRequest, GenerationResult, legacy_requests

# Deliberately exclude API keys, connection credentials, arbitrary launch commands and
# scheduler state. This records a bounded comparison surface, not all server arguments.
COMMON_SERVER_FIELDS = (
    "model_path", "revision", "dtype", "quantization", "version",
    "tokenizer_path", "tokenizer_mode", "chat_template", "hf_chat_template_name",
    "kv_cache_dtype", "mamba_ssm_dtype", "tp_size", "pp_size", "dp_size",
    "attention_backend", "sampling_backend", "reasoning_parser", "tool_call_parser",
    "enable_deterministic_inference", "load_format", "context_length",
    "disable_radix_cache", "disable_overlap_schedule", "chunked_prefill_size",
)
COMMON_MODEL_FIELDS = ("model_path", "tokenizer_path", "weight_version", "load_format")
SERVER_SNAPSHOT_FIELDS = COMMON_SERVER_FIELDS + (
    "tokenizer_revision", "tokenizer_backend", "mamba_backend",
    "enable_mamba_cache_stochastic_rounding", "mamba_cache_philox_rounds",
    "prefill_attention_backend", "decode_attention_backend", "linear_attn_backend",
    "mem_fraction_static", "max_running_requests",
    "speculative_algorithm", "speculative_draft_model_path",
    "speculative_draft_model_revision", "speculative_num_draft_tokens",
    "speculative_num_steps", "speculative_eagle_topk",
    "speculative_accept_threshold_single", "speculative_accept_threshold_acc",
    "speculative_draft_model_quantization", "speculative_draft_attention_backend",
)


def _snapshot(data: dict[str, Any], fields: tuple[str, ...]) -> dict[str, object]:
    # Unexpected compound values do not get copied into logs or silently count as proof.
    return {
        key: data[key] for key in fields
        if key in data and (data[key] is None or type(data[key]) in (str, bool, int, float))
    }


def _same_scalar(left: object, right: object) -> bool:
    """Equality that never treats bool as a number (Python: True == 1 == 1.0).

    A bool only equals a bool. int/float numeric equality (1 == 1.0) is kept, because JSON
    may encode a declared float threshold such as 1.0 as the integer 1.
    """
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    return left == right


def compare_server_audits(
    target: dict[str, object], speculative: dict[str, object]
) -> dict[str, object]:
    """Fail closed on absent/different observed common settings, not certify equivalence.

    Even matching paths/revisions are server reports: local tokenizer/template file contents,
    the actual build commit and weight hashes still require independent operator evidence.
    """
    missing: list[str] = []
    mismatches: list[dict[str, object]] = []
    matched: list[str] = []
    for condition, audit in (("target-only", target), ("speculative", speculative)):
        if audit.get("status") != "matched":
            missing.append(condition + ".successful_identity_audit")
    for scope, fields in (
        ("observed_server", COMMON_SERVER_FIELDS + ("default_chat_template_kwargs_sha256",)),
        ("observed_model", COMMON_MODEL_FIELDS),
    ):
        left, right = target.get(scope), speculative.get(scope)
        for key in fields:
            label = scope + "." + key
            if (
                not isinstance(left, dict) or not isinstance(right, dict)
                or key not in left or key not in right
            ):
                missing.append(label)
            elif not _same_scalar(left[key], right[key]):
                mismatches.append({"field": label, "target": left[key], "speculative": right[key]})
            else:
                matched.append(label)
        # Optional fields are still required to match if either endpoint reports them.
        if isinstance(left, dict) and isinstance(right, dict) and scope == "observed_server":
            for key in (
                "tokenizer_revision", "tokenizer_backend", "mamba_backend",
                "enable_mamba_cache_stochastic_rounding", "mamba_cache_philox_rounds",
                "prefill_attention_backend", "decode_attention_backend", "linear_attn_backend",
            ):
                label = scope + "." + key
                if key not in left and key not in right:
                    continue
                if key not in left or key not in right:
                    missing.append(label)
                elif not _same_scalar(left[key], right[key]):
                    mismatches.append(
                        {"field": label, "target": left[key], "speculative": right[key]}
                    )
                else:
                    matched.append(label)
    return {
        "status": "mismatch" if mismatches else "unverified" if missing else "matched",
        "matched_fields": matched,
        "missing_fields": missing,
        "mismatches": mismatches,
        "scope": "equality of allowlisted server-reported common settings only",
        "deployment_equivalence_verified": False,
        "unresolved_proofs": [
            "actual_engine_commit", "weight_and_tokenizer_content_hashes",
            "resolved_chat_template_content", "hardware_and_kernel_builds",
            "runtime_correctness", "absence_of_weight_updates_after_audit",
        ],
    }


class SGLangEngine:
    concurrent_safe = True

    def __init__(
        self,
        model: ModelConfig,
        specdec: SpecDecodeConfig,
        engine: EngineConfig,
        *,
        decode: DecodeConfig | None = None,
    ) -> None:
        if engine.backend != "sglang":
            raise ValueError("SGLangEngine requires engine.backend=sglang")
        if specdec.verifier not in {"target_only", "engine_strict"}:
            raise NotImplementedError(
                "relaxed/unverified verifier is not implemented by this adapter"
            )
        self.model, self.specdec, self.engine = model, specdec, engine
        self.decode = decode or DecodeConfig()
        self._root = engine.endpoint.rstrip("/").removesuffix("/v1")

    def inspect_server(self) -> dict[str, Any]:
        """Explicit read-only metadata request; does not perform generation or certify weights."""
        with urlopen(self._root + "/server_info", timeout=self.engine.timeout_s) as response:
            data = json.load(response)
        if not isinstance(data, dict):
            raise ValueError("server_info response must be an object")
        return data

    def inspect_model(self) -> dict[str, Any]:
        """Read the current identity, which may differ from startup after a weight update."""
        with urlopen(self._root + "/model_info", timeout=self.engine.timeout_s) as response:
            data = json.load(response)
        if not isinstance(data, dict):
            raise ValueError("model_info response must be an object")
        return data

    def validate_server_identity(self) -> dict[str, object]:
        """Fail before inference on mismatched or missing server-reported configuration."""
        audit = audit_server_info(
            self.inspect_server(),
            self.model,
            self.specdec,
            self.engine,
            model_info=self.inspect_model(),
        )
        if audit["status"] != "matched":
            raise ValueError("SGLang configuration audit failed: " + json.dumps(audit))
        return audit

    def generate(
        self, prompts: Sequence[str], *, temperature: float, max_tokens: int, seed: int
    ) -> list[GenerationResult]:
        return self.generate_requests(
            legacy_requests(
                prompts,
                temperature=temperature,
                max_tokens=max_tokens,
                seed=seed,
                decode=self.decode,
            )
        )

    def generate_requests(self, requests: Sequence[GenerationRequest]) -> list[GenerationResult]:
        return [self._generate_one(r) for r in requests]

    def _generate_one(self, request: GenerationRequest) -> GenerationResult:
        payload: dict[str, object] = {
            "model": self.model.target,
            "messages": [asdict(m) for m in request.messages],
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
            "seed": request.seed,
            "top_p": request.top_p,
            "top_k": request.top_k,
            "stop": list(request.stop),
            "stream": False,
            "chat_template_kwargs": dict(request.chat_template_kwargs),
        }
        if request.reasoning_effort is not None:
            payload["reasoning_effort"] = request.reasoning_effort
        req = Request(
            self._root + "/v1/chat/completions",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json", "X-Request-ID": request.request_id},
            method="POST",
        )
        metadata: dict[str, object] = {
            "latency_scope": "client_nonstreaming_request",
            "streaming": False,
            "declared_server_metadata": dict(self.engine.server_metadata),
            "deployment_identity_verified": False,
            "verifier_intent": self.specdec.verifier,
            "runtime_correctness_validated": False,
        }
        text, status, error, finish, count = "", "completed", None, None, None
        start = time.perf_counter()
        try:
            with urlopen(req, timeout=self.engine.timeout_s) as response:
                data = json.load(response)
            if not isinstance(data, dict):
                raise ValueError("chat response must be an object")
            choices = data.get("choices")
            if not isinstance(choices, list) or len(choices) != 1:
                raise ValueError("chat response must contain exactly one choice")
            choice = choices[0]
            if not isinstance(choice, dict) or not isinstance(choice.get("message"), dict):
                raise ValueError("chat response is missing a message")
            message = choice["message"]
            content = message.get("content")
            if content is not None and not isinstance(content, str):
                raise ValueError("chat response content must be text or null")
            text = content or ""
            if message.get("tool_calls"):
                metadata["tool_calls"] = message["tool_calls"]
                status = "unsupported_output"
                error = "tool-call output is outside this text-only adapter"
            reasoning = message.get("reasoning_content")
            if reasoning is not None:
                if not isinstance(reasoning, str):
                    raise ValueError("reasoning_content must be text")
                metadata["reasoning_content"] = reasoning
            finish = choice.get("finish_reason")
            if finish is not None and not isinstance(finish, str):
                raise ValueError("finish_reason must be text")
            if finish == "length":
                status = "truncated"
            elif finish != "stop" and status == "completed":
                status = "incomplete"
                error = "response did not report a normal stop"
            usage = data.get("usage")
            if isinstance(usage, dict):
                value = usage.get("completion_tokens")
                if value is not None and (type(value) is not int or value < 0):
                    raise ValueError("completion_tokens must be a nonnegative integer")
                count = value
            metadata["server_response_id"] = data.get("id")
            metadata["server_response_model"] = data.get("model")
        except HTTPError as exc:
            status, error = "http_error", f"HTTP {exc.code}"
        except (TimeoutError, URLError) as exc:
            status = "timeout" if isinstance(exc, TimeoutError) else "transport_error"
            error = type(exc).__name__
        except (ValueError, UnicodeDecodeError) as exc:
            status, error = "protocol_error", str(exc)
        elapsed = time.perf_counter() - start
        return GenerationResult(
            prompt="\n".join(m.content for m in request.messages),
            output_token_ids=(),
            output_text=text,
            latency_s=elapsed,
            total_drafted=None,
            total_accepted=None,
            num_verification_steps=None,
            request_id=request.request_id,
            status=status,
            error=error,
            generated_tokens=count,
            finish_reason=finish,
            metadata=metadata,
        )

    def close(self) -> None:
        """No server ownership: closing the client does not stop the user's server."""


def audit_server_info(
    info: dict[str, Any],
    model: ModelConfig,
    specdec: SpecDecodeConfig,
    engine: EngineConfig,
    *,
    model_info: dict[str, Any] | None = None,
) -> dict[str, object]:
    """Compare SGLang v0.5.21's flat resolved startup fields with experiment intent.

    Source: tagged http_server.py ``server_info`` and ``model_info``. Missing fields are
    unverified; a matched startup snapshot does not prove weight hashes, kernel correctness
    or an unchanged server after this read. Call again after any server restart/update.
    """
    expected: dict[str, object] = {
        "model_path": model.target,
        "dtype": model.dtype,
        "quantization": model.quantization,
        "revision": model.revision,
        "speculative_draft_model_path": specdec.draft,
    }
    algorithms: dict[str, str | None] = {
        "none": None,
        "dflash": "DFLASH",
        "dspark": "DSPARK",
        "eagle": "EAGLE",
        "eagle3": "EAGLE3",
        "mtp": "NEXTN",
    }
    missing: list[str] = []
    mismatches: list[dict[str, object]] = []
    matched: list[str] = []
    if specdec.method in algorithms:
        expected["speculative_algorithm"] = algorithms[specdec.method]
    else:
        missing.append("supported speculative_algorithm mapping")
    if model.revision is None:
        missing.append("declared model.revision")
    if specdec.draft:
        expected["speculative_draft_model_revision"] = specdec.draft_revision
        if specdec.draft_revision is None:
            missing.append("declared specdec.draft_revision")
    if specdec.method != "none":
        expected["speculative_accept_threshold_single"] = 1.0
        expected["speculative_accept_threshold_acc"] = 1.0
    # Declared draft geometry is compared only when the operator states it.
    for key in ("speculative_num_draft_tokens", "speculative_num_steps", "speculative_eagle_topk"):
        declared = engine.server_metadata.get("expected_" + key)
        if declared is not None:
            expected[key] = declared
    for key, value in expected.items():
        if key not in info:
            missing.append(key)
        elif info[key] is not None and type(info[key]) not in (str, bool, int, float):
            missing.append(key + " (invalid non-scalar value)")
        elif not _same_scalar(info[key], value):
            mismatches.append({"field": key, "expected": value, "observed": info[key]})
        else:
            matched.append(key)
    expected_version = engine.server_metadata.get("expected_engine_version")
    if expected_version is not None:
        observed_version = info.get("version")
        if not isinstance(observed_version, str):
            missing.append("version")
        elif str(expected_version).removeprefix("v") != observed_version.removeprefix("v"):
            mismatches.append(
                {"field": "version", "expected": expected_version, "observed": observed_version}
            )
        else:
            matched.append("version")
    if model_info is None or "model_path" not in model_info:
        missing.append("model_info.model_path (current loaded identity)")
    elif not isinstance(model_info["model_path"], str):
        missing.append("model_info.model_path (invalid non-string value)")
    elif model_info["model_path"] != model.target:
        mismatches.append(
            {
                "field": "model_info.model_path",
                "expected": model.target,
                "observed": model_info["model_path"],
            }
        )
    else:
        matched.append("model_info.model_path")
    observed_server = _snapshot(info, SERVER_SNAPSHOT_FIELDS)
    if "default_chat_template_kwargs" in info:
        # Custom template defaults can contain arbitrary user data. Preserve equality
        # evidence without persisting that content or nested credential-like keys.
        try:
            encoded = json.dumps(
                info["default_chat_template_kwargs"], sort_keys=True, allow_nan=False
            ).encode()
            observed_server["default_chat_template_kwargs_sha256"] = hashlib.sha256(
                encoded
            ).hexdigest()
        except (TypeError, ValueError):
            pass
    return {
        "status": "mismatch" if mismatches else "unverified" if missing else "matched",
        "matched_fields": matched,
        "missing_fields": missing,
        "mismatches": mismatches,
        "scope": "server-reported configuration, not cryptographic weight identity or correctness",
        "weight_hashes_verified": False,
        "actual_engine_commit_verified": False,
        "observed_server": observed_server,
        "observed_model": _snapshot(
            model_info or {}, COMMON_MODEL_FIELDS + ("revision", "tokenizer_revision")
        ),
    }

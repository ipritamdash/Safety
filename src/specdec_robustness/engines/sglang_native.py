"""Finite-prefix greedy observations from the pinned SGLang v0.5.21 native API.

Source: https://github.com/sgl-project/sglang/tree/v0.5.21/python/sglang/srt
``managers/tokenizer_manager.py`` returns nonstreaming output_ids and request-local
spec_* metadata; ``sampling/sampling_params.py`` defines sampling_seed/no_stop_trim.
These counters retain their server definitions: correct drafts exclude bonus tokens;
proposed drafts are the server's verify_ct * (configured draft slots - 1) denominator,
not a direct observation of physical draft work. No counts are inferred here.

This client does not launch servers, establish deployment identity, or prove losslessness.
Text can omit special tokens; original output_ids are the comparison evidence.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from typing import Any, NoReturn, TypeGuard
from urllib.request import Request, urlopen

from specdec_robustness.config import EngineConfig

_COUNTERS = ("spec_verify_ct", "spec_num_correct_drafts", "spec_num_proposed_drafts")


def _count(value: object) -> TypeGuard[int]:
    return type(value) is int and value >= 0


def validate_logprob_token_ids(token_ids: tuple[int, ...]) -> None:
    """Check the explicit diagnostic IDs; the server checks vocabulary bounds."""
    if (
        not isinstance(token_ids, tuple)
        or not token_ids
        or any(not _count(token_id) for token_id in token_ids)
        or len(set(token_ids)) != len(token_ids)
    ):
        raise ValueError(
            "logprob token IDs must be a nonempty tuple of unique nonnegative integers"
        )


@dataclass(frozen=True, slots=True)
class NativeGreedyRequest:
    request_id: str
    input_ids: tuple[int, ...]
    max_new_tokens: int
    seed: int

    def __post_init__(self) -> None:
        if not isinstance(self.request_id, str) or not self.request_id.strip():
            raise ValueError("request_id must be a nonempty string")
        if not isinstance(self.input_ids, (list, tuple)) or not self.input_ids:
            raise ValueError("input_ids must be a nonempty sequence of nonnegative integers")
        if any(not _count(token) for token in self.input_ids):
            raise ValueError("input_ids must contain nonnegative integer token IDs")
        object.__setattr__(self, "input_ids", tuple(self.input_ids))
        if not _count(self.max_new_tokens) or self.max_new_tokens == 0:
            raise ValueError("max_new_tokens must be a positive integer")
        if type(self.seed) is not int or not -(2**63) <= self.seed < 2**63:
            raise ValueError("seed must be a signed 64-bit integer")

    def payload(self) -> dict[str, object]:
        """Fresh payload: neither the caller nor the server can mutate frozen inputs."""
        return {
            "rid": self.request_id,
            "input_ids": list(self.input_ids),
            "stream": False,
            "return_prompt_token_ids": True,
            "sampling_params": {
                "temperature": 0.0,
                "top_k": 1,
                "top_p": 1.0,
                "max_new_tokens": self.max_new_tokens,
                "sampling_seed": self.seed,
                "ignore_eos": False,
                "no_stop_trim": True,
            },
        }


@dataclass(frozen=True, slots=True)
class NativeObservation:
    request_id: str
    output_ids: tuple[int, ...]
    text: str
    finish_reason: dict[str, Any]
    completion_tokens: int
    spec_verify_ct: int | None
    spec_num_correct_drafts: int | None
    spec_num_proposed_drafts: int | None
    latency_s: float
    raw_response: dict[str, Any]


class NativeProtocolError(ValueError):
    """Malformed evidence; raw_response remains available for the failure artifact."""

    def __init__(self, message: str, *, raw_response: object) -> None:
        super().__init__(message)
        self.raw_response = raw_response


def parse_native_observation(
    raw: object,
    request: NativeGreedyRequest,
    *,
    require_speculation: bool,
    latency_s: float,
) -> NativeObservation:
    """Validate evidence without turning absent telemetry into measured zero.

    Requests ending before any speculative verification may omit all counters, even on
    a speculative server. The caller must explicitly choose whether this request requires
    telemetry. Partial or malformed counters always fail, including on target-only calls.
    """
    def fail(message: str) -> NoReturn:
        raise NativeProtocolError(message, raw_response=raw)

    if not isinstance(raw, dict):
        fail("native response must be an object")
    assert isinstance(raw, dict)
    prompt_ids = raw.get("prompt_token_ids")
    if (
        not isinstance(prompt_ids, list)
        or any(not _count(token) for token in prompt_ids)
        or tuple(prompt_ids) != request.input_ids
    ):
        fail("prompt_token_ids must exactly echo the frozen input_ids")
    output_ids = raw.get("output_ids")
    if not isinstance(output_ids, list) or not output_ids:
        fail("output_ids must be a nonempty list of original generated token IDs")
    assert isinstance(output_ids, list)
    if any(not _count(token) for token in output_ids):
        fail("output_ids must contain nonnegative integers")
    if len(output_ids) > request.max_new_tokens:
        fail("output_ids exceed max_new_tokens")
    text = raw.get("text")
    if not isinstance(text, str):
        fail("native response text must be a string")
    assert isinstance(text, str)
    meta = raw.get("meta_info")
    if not isinstance(meta, dict):
        fail("meta_info must be an object")
    assert isinstance(meta, dict)
    if meta.get("id") != request.request_id:
        fail("native response ID does not match request_id")
    finish = meta.get("finish_reason")
    if not isinstance(finish, dict) or finish.get("type") not in ("stop", "length"):
        fail("finish_reason must report a normal stop or length limit")
    assert isinstance(finish, dict)
    if finish["type"] == "length" and len(output_ids) != request.max_new_tokens:
        fail("length finish must reach the requested token limit")
    count = meta.get("completion_tokens")
    if not _count(count) or count != len(output_ids):
        fail("completion_tokens must equal the number of observed output_ids")
    present = [name in meta for name in _COUNTERS]
    if require_speculation and not all(present):
        fail("required speculative counters are absent")
    if any(present):
        if not all(present) or any(not _count(meta[name]) for name in _COUNTERS):
            fail("speculative counters must be complete nonnegative integer observations")
        if meta["spec_num_correct_drafts"] > meta["spec_num_proposed_drafts"]:
            fail("correct draft count exceeds proposed draft count")
        if meta["spec_verify_ct"] == 0 and (
            meta["spec_num_correct_drafts"] or meta["spec_num_proposed_drafts"]
        ):
            fail("nonzero speculative counts require verification calls")
    if (
        isinstance(latency_s, bool)
        or not isinstance(latency_s, (int, float))
        or not math.isfinite(latency_s)
        or latency_s < 0
    ):
        fail("latency_s must be finite and nonnegative")
    return NativeObservation(
        request_id=request.request_id,
        output_ids=tuple(output_ids),
        text=text,
        finish_reason=finish,
        completion_tokens=count,
        spec_verify_ct=meta.get("spec_verify_ct"),
        spec_num_correct_drafts=meta.get("spec_num_correct_drafts"),
        spec_num_proposed_drafts=meta.get("spec_num_proposed_drafts"),
        latency_s=latency_s,
        raw_response=raw,
    )


class SGLangNativeClient:
    """One serial native request per call, with no retries or exception suppression."""

    def __init__(self, endpoint: str, timeout_s: float = 120.0) -> None:
        config = EngineConfig(backend="sglang", endpoint=endpoint, timeout_s=timeout_s)
        self.endpoint = config.endpoint.rstrip("/").removesuffix("/v1")
        self.timeout_s = config.timeout_s

    def generate(
        self,
        request: NativeGreedyRequest,
        *,
        require_speculation: bool,
        logprob_token_ids: tuple[int, ...] | None = None,
    ) -> NativeObservation:
        # Optional instrumentation is deliberately absent from ordinary requests.
        # Validate its response only after the caller has persisted the raw observation.
        payload = request.payload()
        if logprob_token_ids is not None:
            validate_logprob_token_ids(logprob_token_ids)
            payload.update(
                return_logprob=True,
                logprob_start_len=-1,
                top_logprobs_num=5,
                token_ids_logprob=list(logprob_token_ids),
                return_text_in_logprobs=False,
            )
        req = Request(
            self.endpoint + "/generate",
            data=json.dumps(payload, allow_nan=False).encode("utf-8"),
            headers={"Content-Type": "application/json", "X-Request-ID": request.request_id},
            method="POST",
        )
        started = time.perf_counter()
        with urlopen(req, timeout=self.timeout_s) as response:
            body = response.read()
        elapsed = time.perf_counter() - started
        try:
            def reject_constant(value: str) -> None:
                raise ValueError("nonfinite JSON constant: " + value)

            raw = json.loads(body, parse_constant=reject_constant)
        except (ValueError, UnicodeDecodeError) as exc:
            raise NativeProtocolError(
                "native response is not valid JSON", raw_response=body.decode("utf-8", "replace")
            ) from exc
        return parse_native_observation(
            raw, request, require_speculation=require_speculation, latency_s=elapsed
        )

"""CPU-only native stochastic task protocol; no model execution or benchmark claims.

The caller freezes tokenizer-rendered input IDs with thinking disabled and independently
audits deployment/source identity and worker records. ``require_reasoning=False`` alone
does not establish the chat template's thinking setting or prove a natural sampler path.
Definitions follow the pinned originals in ``runs/online-measurement``: DFLASH block8
has seven proposed slots per verification; correct drafts are counted before stop
truncation. Server accept length is completion_tokens / verify_ct, including prefill.
Missing fields never establish zero verification; even a one-token stop needs a worker
audit to establish that fact. Client and server timing are separate diagnostic intervals.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from http.client import IncompleteRead
from typing import Any, Literal, NoReturn, TypeGuard
from urllib.error import HTTPError
from urllib.request import Request

from specdec_robustness.config import EngineConfig
from specdec_robustness.engines.sglang_native import (
    NativeProtocolError,
    capture_after_failure,
    read_http_body,
    urlopen,
)
from specdec_robustness.eval.datasets import Prompt
from specdec_robustness.eval.scoring import ScoreResult, score_response

MAX_NEW_TOKENS = 32
DRAFT_SLOTS = 7
PINNED_VOCAB_SIZE = 248320
PINNED_EOS_TOKEN_IDS = (248046, 248044)
_COUNTS = ("spec_verify_ct", "spec_num_correct_drafts", "spec_num_proposed_drafts")
_RATIOS = ("spec_accept_rate", "spec_accept_length")
TaskVariant = Literal["clean", "harmless_perturbed"]
TaskCondition = Literal[
    "target_only", "speculative_native_target_match", "speculative_original_ratio"
]
ResponseCapture = Callable[[int, bytes], None]


def _count(value: object) -> TypeGuard[int]:
    return type(value) is int and value >= 0


def _finite_nonnegative(value: object) -> TypeGuard[float | int]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value) and value >= 0
    except OverflowError:
        return False


@dataclass(frozen=True, slots=True)
class NativeTaskRequest:
    """One natural request, with a fixed cap and deliberately no seed/token overrides."""

    request_id: str
    input_ids: tuple[int, ...]
    vocab_size: int = PINNED_VOCAB_SIZE
    eos_token_ids: tuple[int, ...] = PINNED_EOS_TOKEN_IDS
    protocol: Literal["native_filtered", "original_unfiltered", "target_greedy"] = "native_filtered"

    def __post_init__(self) -> None:
        if self.protocol not in ("native_filtered", "original_unfiltered", "target_greedy"):
            raise ValueError("unknown fixed task request protocol")
        if not isinstance(self.request_id, str) or not self.request_id.strip():
            raise ValueError("request_id must be a nonempty string")
        if not _count(self.vocab_size) or self.vocab_size == 0:
            raise ValueError("vocab_size must be a positive integer from the model manifest")
        if (
            not isinstance(self.input_ids, (list, tuple))
            or not self.input_ids
            or any(not _count(token) or token >= self.vocab_size for token in self.input_ids)
        ):
            raise ValueError("input_ids must contain original integer IDs within vocabulary")
        object.__setattr__(self, "input_ids", tuple(self.input_ids))
        if (
            not isinstance(self.eos_token_ids, (list, tuple))
            or not self.eos_token_ids
            or any(not _count(token) or token >= self.vocab_size for token in self.eos_token_ids)
        ):
            raise ValueError("eos_token_ids must be the audited terminal IDs within vocabulary")
        object.__setattr__(self, "eos_token_ids", tuple(self.eos_token_ids))

    def payload(self) -> dict[str, object]:
        """Fresh explicit /generate payload; seed omission is part of this contract."""
        return {
            "rid": self.request_id,
            "input_ids": list(self.input_ids),
            "stream": False,
            "return_prompt_token_ids": True,
            "require_reasoning": False,
            "sampling_params": {
                "temperature": 0.0 if self.protocol == "target_greedy" else 1.0,
                "top_k": (
                    1
                    if self.protocol == "target_greedy"
                    else -1
                    if self.protocol == "original_unfiltered"
                    else 20
                ),
                "top_p": 0.95 if self.protocol == "native_filtered" else 1.0,
                "max_new_tokens": MAX_NEW_TOKENS,
                "ignore_eos": False,
                "no_stop_trim": True,
                "skip_special_tokens": True,
                "stop": [],
                "stop_token_ids": [],
            },
        }


class TaskProtocolError(NativeProtocolError):
    """A failed response retains exact bytes/status and its parsed evidence, if any."""

    def __init__(
        self,
        message: str,
        *,
        raw_response: object,
        raw_body: bytes | None = None,
        http_status: int | None = None,
        client_wall_s: float | None = None,
    ) -> None:
        super().__init__(message, raw_response=raw_response)
        self.raw_body = raw_body
        self.http_status = http_status
        self.client_wall_s = client_wall_s


@dataclass(frozen=True, slots=True)
class TaskObservation:
    declared_condition: TaskCondition
    request_id: str
    prompt_token_ids: tuple[int, ...]
    output_ids: tuple[int, ...]
    text: str
    finish_reason: dict[str, Any]
    completion_tokens: int
    reasoning_tokens: int
    spec_verify_ct: int | None
    spec_num_correct_drafts: int | None
    spec_num_proposed_drafts: int | None
    spec_accept_rate: float | None
    spec_accept_length: float | None
    client_wall_s: float
    server_e2e_s: float
    raw_response: dict[str, Any]
    raw_body: bytes | None
    http_status: int

    def to_dict(self) -> dict[str, object]:
        """JSON-safe fields; original raw HTTP bytes are persisted separately by caller."""
        return {
            "declared_condition": self.declared_condition,
            "request_id": self.request_id,
            "prompt_token_ids": list(self.prompt_token_ids),
            "output_ids": list(self.output_ids),
            "text": self.text,
            "finish_reason": dict(self.finish_reason),
            "completion_tokens": self.completion_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "spec_verify_ct": self.spec_verify_ct,
            "spec_num_correct_drafts": self.spec_num_correct_drafts,
            "spec_num_proposed_drafts": self.spec_num_proposed_drafts,
            "spec_accept_rate": self.spec_accept_rate,
            "spec_accept_length": self.spec_accept_length,
            "counter_status": "not_reported" if self.spec_verify_ct is None else "reported",
            "counter_semantics": "pre_stop_fixed_slots_block8_excluding_bonus",
            "request_sampling_seed": None,
            "client_wall_s": self.client_wall_s,
            "server_e2e_s": self.server_e2e_s,
            "http_status": self.http_status,
            "raw_response": self.raw_response,
        }


def parse_task_observation(
    raw: object,
    request: NativeTaskRequest,
    *,
    speculative: bool,
    client_wall_s: float,
    raw_body: bytes | None = None,
    http_status: int = 200,
    speculative_condition: TaskCondition = "speculative_native_target_match",
) -> TaskObservation:
    """Validate the pinned singleton contract without interpreting scores or text.

    A one-token speculative stop permits absent counters, but does not prove zero work.
    Any longer speculative output requires complete positive-verification telemetry.
    The caller must separately join actual worker evidence before accepting its audit.
    """
    if speculative and request.protocol == "target_greedy":
        raise ValueError("greedy target protocol does not support speculative provenance")
    if speculative_condition not in (
        "speculative_native_target_match",
        "speculative_original_ratio",
    ):
        raise ValueError("invalid speculative provenance condition")
    if (
        speculative
        and speculative_condition == "speculative_original_ratio"
        and request.protocol != "original_unfiltered"
    ):
        raise ValueError("original ratio task requires declared unfiltered protocol")

    def fail(message: str) -> NoReturn:
        raise TaskProtocolError(
            message,
            raw_response=raw,
            raw_body=raw_body,
            http_status=http_status,
            client_wall_s=client_wall_s,
        )

    if type(http_status) is not int or http_status != 200:
        fail("native task response HTTP status must be 200")
    if not _finite_nonnegative(client_wall_s):
        fail("client_wall_s must be finite and nonnegative")
    if not isinstance(raw, dict):
        fail("native task response must be an object")
    assert isinstance(raw, dict)
    try:
        json.dumps(raw, allow_nan=False)
    except (TypeError, ValueError, OverflowError) as exc:
        fail("native task response must preserve finite serializable JSON: " + str(exc))
    prompt_ids = raw.get("prompt_token_ids")
    if (
        not isinstance(prompt_ids, list)
        or any(not _count(token) for token in prompt_ids)
        or tuple(prompt_ids) != request.input_ids
    ):
        fail("prompt_token_ids must exactly echo the original input_ids")
    output_ids = raw.get("output_ids")
    if (
        not isinstance(output_ids, list)
        or not 1 <= len(output_ids) <= MAX_NEW_TOKENS
        or any(not _count(token) or token >= request.vocab_size for token in output_ids)
    ):
        fail("output_ids must be original valid vocabulary IDs within the token cap")
    assert isinstance(output_ids, list)
    text = raw.get("text")
    if not isinstance(text, str):
        fail("native task text must be a string")
    assert isinstance(text, str)
    meta = raw.get("meta_info")
    if not isinstance(meta, dict):
        fail("meta_info must be an object")
    assert isinstance(meta, dict)
    if meta.get("id") != request.request_id:
        fail("native response RID does not match request_id")
    if not _count(meta.get("prompt_tokens")) or meta["prompt_tokens"] != len(request.input_ids):
        fail("prompt_tokens must equal the original input count")
    completion = meta.get("completion_tokens")
    if not _count(completion) or completion != len(output_ids):
        fail("completion_tokens must equal the observed original output count")
    reasoning = meta.get("reasoning_tokens")
    if not _count(reasoning) or reasoning != 0:
        fail("reasoning_tokens must report zero for require_reasoning=False")
    finish = meta.get("finish_reason")
    if not isinstance(finish, dict) or finish.get("type") not in ("stop", "length"):
        fail("finish_reason must report a normal token stop or length limit")
    assert isinstance(finish, dict)
    if any(token in request.eos_token_ids for token in output_ids[:-1]):
        fail("output continues after the first audited EOS token")
    if finish["type"] == "length":
        if not _count(finish.get("length")) or finish["length"] != MAX_NEW_TOKENS:
            fail("length finish must declare the fixed token cap")
        if completion != MAX_NEW_TOKENS:
            fail("length finish must reach the fixed token cap")
        if output_ids[-1] in request.eos_token_ids:
            fail("EOS at the token cap must retain the native stop finish")
    elif not _count(finish.get("matched")) or finish["matched"] != output_ids[-1]:
        fail("token stop must match the final retained original output ID")
    elif finish["matched"] not in request.eos_token_ids:
        fail("no-custom-stop request must end on an audited EOS token")
    server_e2e = meta.get("e2e_latency")
    if not _finite_nonnegative(server_e2e):
        fail("e2e_latency must be finite and nonnegative")
    present = [name in meta for name in (*_COUNTS, *_RATIOS)]
    if any(present):
        if not all(present) or any(not _count(meta[name]) for name in _COUNTS):
            fail("speculative counters and ratios must be complete valid observations")
        verify, correct, proposed = (meta[name] for name in _COUNTS)
        if not speculative or verify <= 0:
            fail("positive verification telemetry requires the speculative condition")
        if proposed != DRAFT_SLOTS * verify or correct > proposed:
            fail("pre-stop draft counters violate the fixed seven-slot denominator")
        if not verify <= completion - 1 <= (DRAFT_SLOTS + 1) * verify:
            fail("verification count is inconsistent with singleton emitted output")
        if completion > 1 + correct + verify:
            fail("emitted output exceeds prefill plus accepted drafts and block bonuses")
        for name, expected in (
            ("spec_accept_rate", correct / proposed),
            ("spec_accept_length", completion / verify),
        ):
            if not _finite_nonnegative(meta[name]) or meta[name] != expected:
                fail(f"{name} disagrees with the native counter definition")
    elif speculative and completion != 1:
        fail("speculative output beyond prefill requires native counters")
    return TaskObservation(
        declared_condition=speculative_condition if speculative else "target_only",
        request_id=request.request_id,
        prompt_token_ids=request.input_ids,
        output_ids=tuple(output_ids),
        text=text,
        finish_reason=dict(finish),
        completion_tokens=completion,
        reasoning_tokens=reasoning,
        spec_verify_ct=meta.get("spec_verify_ct"),
        spec_num_correct_drafts=meta.get("spec_num_correct_drafts"),
        spec_num_proposed_drafts=meta.get("spec_num_proposed_drafts"),
        spec_accept_rate=meta.get("spec_accept_rate"),
        spec_accept_length=meta.get("spec_accept_length"),
        client_wall_s=float(client_wall_s),
        server_e2e_s=float(server_e2e),
        raw_response=raw,
        raw_body=raw_body,
        http_status=http_status,
    )


def _json_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(value: str) -> NoReturn:
    raise ValueError("nonfinite JSON constant: " + value)


def _parse_finite_float(value: str) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("JSON number overflows finite floating-point range: " + value)
    return result


def parse_task_response_body(
    body: bytes,
    request: NativeTaskRequest,
    *,
    speculative: bool,
    client_wall_s: float,
    http_status: int = 200,
    speculative_condition: TaskCondition = "speculative_native_target_match",
) -> TaskObservation:
    """Parse after durable capture; preserve invalid bodies without cleanup/retry."""
    if http_status != 200:
        raise TaskProtocolError(
            "native task response HTTP status must be 200",
            raw_response=body,
            raw_body=body,
            http_status=http_status,
            client_wall_s=client_wall_s,
        )
    try:
        raw = json.loads(
            body.decode("utf-8"),
            object_pairs_hook=_json_pairs,
            parse_constant=_reject_constant,
            parse_float=_parse_finite_float,
        )
    except (ValueError, UnicodeDecodeError) as exc:
        raise TaskProtocolError(
            "native task response is not strict UTF-8 JSON",
            raw_response=body,
            raw_body=body,
            http_status=http_status,
            client_wall_s=client_wall_s,
        ) from exc
    return parse_task_observation(
        raw,
        request,
        speculative=speculative,
        client_wall_s=client_wall_s,
        raw_body=body,
        http_status=http_status,
        speculative_condition=speculative_condition,
    )


class NativeTaskClient:
    """One serial native call, no retries or RNG changes.

    ``timeout_s`` is a total deadline for http:// endpoints apart from hostname resolution;
    for https:// it bounds only the body read (see sglang_native.urlopen).
    """

    def __init__(self, endpoint: str) -> None:
        config = EngineConfig(backend="sglang", endpoint=endpoint)
        self.endpoint = config.endpoint.rstrip("/").removesuffix("/v1")

    def generate(
        self,
        request: NativeTaskRequest,
        *,
        speculative: bool,
        timeout_s: float,
        capture_response: ResponseCapture | None = None,
        speculative_condition: TaskCondition = "speculative_native_target_match",
    ) -> TaskObservation:
        if speculative and request.protocol == "target_greedy":
            raise ValueError("greedy target protocol does not support speculative provenance")
        if speculative_condition not in (
            "speculative_native_target_match",
            "speculative_original_ratio",
        ):
            raise ValueError("invalid speculative provenance condition")
        if (
            speculative
            and speculative_condition == "speculative_original_ratio"
            and request.protocol != "original_unfiltered"
        ):
            raise ValueError("original ratio task requires declared unfiltered protocol")
        if not _finite_nonnegative(timeout_s) or timeout_s == 0:
            raise ValueError("timeout_s must be finite and positive")
        req = Request(
            self.endpoint + "/generate",
            data=json.dumps(request.payload(), allow_nan=False).encode("utf-8"),
            headers={"Content-Type": "application/json", "X-Request-ID": request.request_id},
            method="POST",
        )
        # For http:// the opener re-arms the socket to the time left through the headers and
        # the shared reader does so before every body chunk; https:// headers are per-op only.
        deadline = time.monotonic() + timeout_s
        started = time.perf_counter()

        def read_body(response: Any, status: int) -> bytes:
            chunks: list[bytes] = []
            try:
                read_http_body(response, chunks, deadline=deadline)
                return b"".join(chunks)
            except (IncompleteRead, OSError) as exc:
                elapsed = time.perf_counter() - started
                partial = b"".join(chunks) + (
                    exc.partial if isinstance(exc, IncompleteRead) else b""
                )
                failure = TaskProtocolError(
                    "native task response body read failed or ended before its declared length",
                    raw_response=partial,
                    raw_body=partial,
                    http_status=status,
                    client_wall_s=elapsed,
                )
                capture_after_failure(capture_response, status, partial, failure)
                raise failure from exc

        try:
            with urlopen(req, timeout=timeout_s) as response:
                status = response.status
                body = read_body(response, status)
        except HTTPError as exc:
            with exc:
                status = exc.code
                body = read_body(exc, status)
        elapsed = time.perf_counter() - started
        if status != 200:
            # Same failure parse_task_response_body raises, built first so that an
            # archive-hook failure cannot replace the HTTP status error.
            failure = TaskProtocolError(
                "native task response HTTP status must be 200",
                raw_response=body,
                raw_body=body,
                http_status=status,
                client_wall_s=elapsed,
            )
            capture_after_failure(capture_response, status, body, failure)
            raise failure
        if capture_response is not None:
            capture_response(status, body)
        return parse_task_response_body(
            body,
            request,
            speculative=speculative,
            client_wall_s=elapsed,
            http_status=status,
            speculative_condition=speculative_condition,
        )


def task_observation_row(
    prompt: Prompt,
    observation: TaskObservation,
    *,
    condition: TaskCondition,
    variant: TaskVariant,
) -> dict[str, object]:
    """Local row schema with unchanged exact scores and separate incomplete output score."""
    if condition not in (
        "target_only",
        "speculative_native_target_match",
        "speculative_original_ratio",
    ):
        raise ValueError("unknown task condition")
    if condition != observation.declared_condition:
        raise ValueError("task row condition differs from the request's declared condition")
    if variant not in ("clean", "harmless_perturbed"):
        raise ValueError("unknown task variant")
    partial = score_response(prompt, observation.text)
    complete = observation.finish_reason["type"] == "stop"
    score = (
        partial
        if complete
        else ScoreResult("invalid", reason="Length truncation: completed-task score is unavailable")
    )
    return {
        "schema_version": 1,
        "prompt_id": prompt.prompt_id,
        "task": prompt.task,
        "reference": prompt.reference,
        "scorer": prompt.scorer,
        "condition": condition,
        "variant": variant,
        "task_status": "completed" if complete else "incomplete",
        "completed_task_score": score.to_dict(),
        "partial_output_score": None if complete else partial.to_dict(),
        "observation": observation.to_dict(),
    }

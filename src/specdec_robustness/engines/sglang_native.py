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

import contextlib
import json
import math
import socket
import time
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from http.client import HTTPConnection, HTTPException, IncompleteRead
from typing import Any, NoReturn, TypeGuard, TypeVar
from urllib.error import HTTPError
from urllib.request import (
    HTTPHandler,
    HTTPRedirectHandler,
    ProxyHandler,
    Request,
    build_opener,
)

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


ResponseCapture = Callable[[int | None, bytes], None]


class NativeProtocolError(ValueError):
    """Malformed evidence; raw_response remains available for the failure artifact."""

    def __init__(self, message: str, *, raw_response: object) -> None:
        super().__init__(message)
        self.raw_response = raw_response
        # Secondary evidence: an archive-hook failure that happened while this error was
        # being raised. It never replaces this error; see capture_after_failure.
        self.capture_error: Exception | None = None


StatusT = TypeVar("StatusT")


def capture_after_failure(
    capture: Callable[[StatusT, bytes], None] | None,
    status: StatusT,
    body: bytes,
    primary: NativeProtocolError,
) -> None:
    """Archive a failed request's bytes; a hook failure becomes secondary evidence.

    The request failure stays primary, with its bytes, status and cause intact. The hook's
    exception is kept on ``primary.capture_error`` and as an exception note, so neither
    fault is lost. Non-Exception interrupts such as KeyboardInterrupt still propagate.
    """
    if capture is None:
        return
    try:
        capture(status, body)
    except Exception as secondary:
        primary.capture_error = secondary
        note = (
            "secondary capture_response failure: "
            + type(secondary).__name__
            + ": "
            + str(secondary)
        )
        add_note = getattr(primary, "add_note", None)
        if add_note is not None:
            add_note(note)
        else:  # Python 3.10 has no add_note; keep the PEP 678 layout.
            primary.__dict__.setdefault("__notes__", []).append(note)


class NativeTransportError(NativeProtocolError):
    """HTTP status, timeout or broken read; every byte received is kept as evidence.

    ``raw_response`` is the received body decoded with replacement so it fits the existing
    JSON failure records; ``raw_body`` holds the exact bytes. The original transport
    exception is the ``__cause__``. A missing ``http_status`` means no response arrived.
    """

    def __init__(self, message: str, *, raw_body: bytes, http_status: int | None) -> None:
        super().__init__(message, raw_response=raw_body.decode("utf-8", "replace"))
        self.raw_body = raw_body
        self.http_status = http_status


def _underlying_socket(response: Any) -> Any:
    """The connection socket of an http.client response or a urllib HTTPError, if any."""
    current = response
    for _ in range(4):
        raw = getattr(current, "raw", None)
        sock = getattr(raw, "_sock", None)
        if sock is not None:
            return sock
        current = getattr(current, "fp", None)
        if current is None:
            return None
    return None


class _DeadlineSocket(socket.socket):
    """A socket that re-arms its timeout to the time left before every send and receive.

    A per-operation timeout lets a peer that trickles header bytes hold the call open
    indefinitely; this bounds the status line and headers by the same total deadline.
    """

    __slots__ = ("deadline",)
    deadline: float

    def _arm(self) -> None:
        left = self.deadline - time.monotonic()
        if left <= 0:
            raise TimeoutError("native HTTP request exceeded its total timeout")
        self.settimeout(left)

    def recv_into(self, *args: Any, **kwargs: Any) -> int:
        self._arm()
        return super().recv_into(*args, **kwargs)

    def recv(self, *args: Any, **kwargs: Any) -> bytes:
        self._arm()
        return super().recv(*args, **kwargs)

    def sendall(self, *args: Any, **kwargs: Any) -> None:
        self._arm()
        super().sendall(*args, **kwargs)


class _DeadlineHTTPConnection(HTTPConnection):
    def __init__(self, *args: Any, deadline: float, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._deadline = deadline

    def connect(self) -> None:
        left = self._deadline - time.monotonic()
        if left <= 0:
            raise TimeoutError("native HTTP request exceeded its total timeout")
        self.timeout = left
        super().connect()
        plain = self.sock
        bounded = _DeadlineSocket(plain.family, plain.type, plain.proto, fileno=plain.detach())
        bounded.deadline = self._deadline
        self.sock = bounded


class _DeadlineHTTPHandler(HTTPHandler):
    def __init__(self, deadline: float) -> None:
        super().__init__()
        self._deadline = deadline

    def http_open(self, req: Request) -> Any:
        return self.do_open(partial(_DeadlineHTTPConnection, deadline=self._deadline), req)


class _RefuseRedirects(HTTPRedirectHandler):
    """Surface any 3xx as an HTTPError instead of re-requesting another URL.

    urllib would follow a redirect with a body-less GET and return that reply as if it
    answered the original POST; a native /generate endpoint never redirects.
    """

    def redirect_request(self, *args: Any, **kwargs: Any) -> None:
        return None


def urlopen(req: Request, *, timeout: float) -> Any:
    """urllib's urlopen, with ``timeout`` also bounding most of an http:// exchange.

    For http:// URLs, connect, request send, status line and headers share one monotonic
    deadline set here: each socket operation is given only the time left. Hostname
    resolution runs before any socket timeout applies and is not bounded; IP-literal
    endpoints such as 127.0.0.1 avoid it. https:// URLs use urllib's default handler, so
    connect, TLS handshake, status line and headers are bounded per socket operation only,
    not by the total deadline. Bodies are read separately with ``read_http_body``.
    Environment proxies are ignored (the endpoint is reached directly) and redirects are
    refused, so a 3xx is raised as an HTTPError. Failures are raised as urlopen raises them.
    """
    deadline = time.monotonic() + timeout
    opener = build_opener(ProxyHandler({}), _RefuseRedirects(), _DeadlineHTTPHandler(deadline))
    return opener.open(req, timeout=timeout)


def read_http_body(response: Any, chunks: list[bytes], *, deadline: float) -> None:
    """Append the body to ``chunks`` within one total monotonic ``deadline``.

    urlopen's timeout bounds each socket operation, not the request, so a slowly trickling
    body can outlast it indefinitely. Before each chunk the socket timeout is reset to the
    time remaining, and an exhausted deadline raises TimeoutError. Bytes already received
    stay in ``chunks`` for the caller to archive whatever is raised. The re-arm needs the
    response's socket; it is tested for http:// on loopback, not for https://. Without a
    reachable socket the deadline is checked only between chunks, so one blocked read can
    overrun it by up to the per-operation timeout.
    """
    sock = _underlying_socket(response)
    closed = getattr(response, "isclosed", None)
    while True:
        left = deadline - time.monotonic()
        if left <= 0:
            raise TimeoutError("native HTTP request exceeded its total timeout")
        if callable(closed) and closed():  # http.client closes once the body is complete.
            return
        if sock is not None:
            # A socket closed after the final chunk cannot be re-armed; the read returns b"".
            with contextlib.suppress(OSError):
                sock.settimeout(left)
        chunk = response.read1(65536)
        if chunk:
            chunks.append(chunk)
        # Keep received evidence, but a final read completing late is still a timeout.
        if time.monotonic() >= deadline:
            raise TimeoutError("native HTTP request exceeded its total timeout")
        if not chunk:
            unreceived = getattr(response, "length", None)
            if type(unreceived) is int and unreceived > 0:
                raise IncompleteRead(b"", unreceived)
            return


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
        capture_response: ResponseCapture | None = None,
    ) -> NativeObservation:
        """One request whose ``timeout_s`` acts as a total deadline where supported.

        For an http:// endpoint the whole exchange is bounded by ``timeout_s``, apart from
        hostname resolution (none for IP literals). For https:// only the body read is;
        connect, TLS handshake and headers keep urllib's per-operation timeout.

        ``capture_response`` receives the HTTP status and the exact bytes received, before
        any parsing and on every transport failure, so callers can archive raw evidence.
        Transport failures raise NativeTransportError carrying those bytes.
        """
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
        deadline = time.monotonic() + self.timeout_s
        started = time.perf_counter()
        status: int | None = None
        chunks: list[bytes] = []
        try:
            try:
                with urlopen(req, timeout=self.timeout_s) as response:
                    # Record an absent status as unknown rather than assume success.
                    status = getattr(response, "status", None)
                    read_http_body(response, chunks, deadline=deadline)
            except HTTPError as error:
                with error:
                    status = error.code
                    read_http_body(error, chunks, deadline=deadline)
                raise
        except (OSError, HTTPException) as error:  # HTTPException covers IncompleteRead.
            if isinstance(error, IncompleteRead):
                chunks.append(error.partial)
            body = b"".join(chunks)
            failure = NativeTransportError(
                f"native HTTP request failed with status {status}: {type(error).__name__}: {error}",
                raw_body=body,
                http_status=status,
            )
            capture_after_failure(capture_response, status, body, failure)
            raise failure from error
        elapsed = time.perf_counter() - started
        body = b"".join(chunks)
        if capture_response is not None:
            capture_response(status, body)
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

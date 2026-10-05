"""Runtime audit 2026-10-05: native HTTP deadline, redirect, proxy and framing behaviour.

Independent audit tests; see docs/audits/runtime-audit-2026-10-05.md. Every server here is a
real one-connection-per-script HTTP peer on 127.0.0.1, because the behaviour under audit is
urllib/http.client socket handling that a fake response object cannot show. Tests marked
``xfail(strict=True)`` assert the correct behaviour and reproduce a defect on current code;
they turn into failures (XPASS) once the defect is fixed, so the marker must then be removed.
"""

from __future__ import annotations

import json
import socket
import threading
import time
from collections.abc import Callable
from http.client import BadStatusLine
from typing import Any

import pytest
from test_sglang_native import request as native_request
from test_sglang_native import response as native_response
from test_task_prototype import request as task_request
from test_task_prototype import response as task_response

from specdec_robustness.engines.sglang_native import NativeProtocolError, SGLangNativeClient
from specdec_robustness.task_prototype import NativeTaskClient, TaskProtocolError

Script = Callable[[socket.socket, bytes], None]


def serve(*scripts: Script) -> tuple[str, list[bytes]]:
    """Serve one connection per script, in order; return the base URL and request heads."""
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(len(scripts))
    seen: list[bytes] = []

    def run() -> None:
        try:
            for script in scripts:
                connection, _ = listener.accept()
                try:
                    connection.settimeout(5)
                    received = connection.recv(65536)
                    seen.append(received)
                    connection.settimeout(None)
                    script(connection, received)
                except OSError:
                    pass
                finally:
                    connection.close()
        finally:
            listener.close()

    threading.Thread(target=run, daemon=True).start()
    return f"http://127.0.0.1:{listener.getsockname()[1]}", seen


def json_reply(body: bytes, status: str = "200 OK") -> Script:
    def script(connection: socket.socket, _: bytes) -> None:
        connection.sendall(
            (f"HTTP/1.1 {status}\r\nContent-Type: application/json\r\n"
             f"Content-Length: {len(body)}\r\n\r\n").encode() + body
        )

    return script


def redirect_to(location: str) -> Script:
    def script(connection: socket.socket, _: bytes) -> None:
        connection.sendall(
            (f"HTTP/1.1 302 Found\r\nLocation: {location}\r\nContent-Length: 0\r\n\r\n").encode()
        )

    return script


def header_trickle(connection: socket.socket, _: bytes) -> None:
    connection.sendall(b"HTTP/1.1 200 OK\r\nX-Slow: ")
    for _ in range(40):
        connection.sendall(b"z")
        time.sleep(0.1)


CHUNKED_HEAD = (
    b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\n"
)


def chunked(body: bytes) -> Script:
    def script(connection: socket.socket, _: bytes) -> None:
        connection.sendall(CHUNKED_HEAD)
        for start in range(0, len(body), 9):
            piece = body[start:start + 9]
            connection.sendall(f"{len(piece):x}\r\n".encode() + piece + b"\r\n")
            time.sleep(0.01)
        connection.sendall(b"0\r\n\r\n")

    return script


def chunked_trickle(connection: socket.socket, _: bytes) -> None:
    connection.sendall(CHUNKED_HEAD + b"64\r\n")
    for _ in range(40):
        connection.sendall(b"x")
        time.sleep(0.1)


def chunked_truncated(connection: socket.socket, _: bytes) -> None:
    connection.sendall(CHUNKED_HEAD + b"64\r\n" + b"y" * 31)


def native_call(endpoint: str, timeout: float, captured: list[Any], hook_delay: float = 0) -> Any:
    def capture(status: int | None, body: bytes) -> None:
        captured.append((status, body))
        time.sleep(hook_delay)

    return SGLangNativeClient(endpoint, timeout_s=timeout).generate(
        native_request(), require_speculation=False, capture_response=capture
    )


def task_call(endpoint: str, timeout: float, captured: list[Any], hook_delay: float = 0) -> Any:
    def capture(status: int, body: bytes) -> None:
        captured.append((status, body))
        time.sleep(hook_delay)

    return NativeTaskClient(endpoint).generate(
        task_request(), speculative=True, timeout_s=timeout, capture_response=capture
    )


# --- AUDIT-RT-1: redirects are followed silently ------------------------------------------


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="AUDIT-RT-1: native client follows a 302 and returns its GET reply")
def test_native_client_does_not_follow_a_redirect() -> None:
    target, target_seen = serve(json_reply(json.dumps(native_response()).encode()))
    endpoint, _ = serve(redirect_to(target + "/generate"))
    captured: list[Any] = []
    try:
        native_call(endpoint, 5, captured)
    except NativeProtocolError as error:
        assert getattr(error, "http_status", None) == 302
        return
    # Reached on current code: the observation came from a second, body-less GET request.
    assert target_seen and target_seen[0].startswith(b"GET "), "unexpected redirect method"
    raise AssertionError("redirected GET reply was accepted as the /generate observation")


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="AUDIT-RT-1: task client follows a 302 and returns its GET reply")
def test_task_client_does_not_follow_a_redirect() -> None:
    target, _ = serve(json_reply(json.dumps(task_response()).encode()))
    endpoint, _ = serve(redirect_to(target + "/generate"))
    captured: list[Any] = []
    try:
        task_call(endpoint, 5, captured)
    except TaskProtocolError as error:
        assert error.http_status == 302
        return
    raise AssertionError("redirected GET reply was accepted as the /generate observation")


def test_redirect_does_not_get_a_fresh_deadline() -> None:
    # Verified-correct: the redirected connection shares the original total deadline.
    target, _ = serve(header_trickle)
    endpoint, _ = serve(redirect_to(target + "/generate"))
    started = time.monotonic()
    with pytest.raises(NativeProtocolError) as caught:
        native_call(endpoint, 0.6, [])
    assert time.monotonic() - started < 1.5
    assert isinstance(caught.value.__cause__, TimeoutError)


# --- AUDIT-RT-2: environment proxies are honoured for the loopback endpoint ----------------


@pytest.mark.xfail(strict=True, raises=NativeProtocolError,
                   reason="AUDIT-RT-2: http_proxy in the environment reroutes native requests")
def test_native_client_ignores_environment_proxy(monkeypatch) -> None:
    proxy, proxy_seen = serve(json_reply(b'{"proxy": true}', "502 Bad Gateway"))
    endpoint, _ = serve(json_reply(json.dumps(native_response()).encode()))
    for name in ("no_proxy", "NO_PROXY", "HTTP_PROXY", "REQUEST_METHOD"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("http_proxy", proxy)
    observation = native_call(endpoint, 5, [])
    assert observation.output_ids == (20, 21, 2)
    assert proxy_seen == []


# --- AUDIT-RT-3: a malformed status line escapes the transport wrapper ---------------------


@pytest.mark.xfail(strict=True, raises=BadStatusLine,
                   reason="AUDIT-RT-3: BadStatusLine bypasses NativeTransportError and capture")
def test_native_malformed_status_line_is_a_transport_failure() -> None:
    def garbage(connection: socket.socket, _: bytes) -> None:
        connection.sendall(b"NOT-HTTP garbage\r\n\r\n")

    endpoint, _ = serve(garbage)
    captured: list[Any] = []
    with pytest.raises(NativeProtocolError) as caught:
        native_call(endpoint, 5, captured)
    assert type(caught.value).__name__ == "NativeTransportError"
    assert caught.value.http_status is None
    assert len(captured) == 1


# --- Verified-correct behaviour -----------------------------------------------------------


@pytest.mark.parametrize("call", [native_call, task_call], ids=["native", "task"])
def test_chunked_body_is_reassembled_and_captured_exactly(call) -> None:
    body = json.dumps(native_response() if call is native_call else task_response()).encode()
    endpoint, _ = serve(chunked(body))
    captured: list[Any] = []
    call(endpoint, 5, captured)
    assert captured == [(200, body)]


@pytest.mark.parametrize("call", [native_call, task_call], ids=["native", "task"])
def test_trickling_chunked_body_is_bounded_and_kept(call) -> None:
    endpoint, _ = serve(chunked_trickle)
    captured: list[Any] = []
    started = time.monotonic()
    with pytest.raises(NativeProtocolError) as caught:
        call(endpoint, 0.6, captured)
    assert time.monotonic() - started < 1.5
    assert isinstance(caught.value.__cause__, TimeoutError)
    assert caught.value.raw_body and set(caught.value.raw_body) == {ord("x")}
    assert captured == [(200, caught.value.raw_body)]


@pytest.mark.parametrize("call", [native_call, task_call], ids=["native", "task"])
def test_truncated_chunked_body_fails_with_its_bytes(call) -> None:
    endpoint, _ = serve(chunked_truncated)
    captured: list[Any] = []
    with pytest.raises(NativeProtocolError) as caught:
        call(endpoint, 5, captured)
    assert caught.value.raw_body == b"y" * 31
    assert captured == [(200, b"y" * 31)]


def test_request_is_sent_with_connection_close() -> None:
    # No keep-alive reuse: each call opens and closes its own connection.
    endpoint, seen = serve(json_reply(json.dumps(native_response()).encode()))
    native_call(endpoint, 5, [])
    assert b"\r\nConnection: close\r\n" in seen[0]


def test_native_latency_excludes_the_archive_hook() -> None:
    endpoint, _ = serve(json_reply(json.dumps(native_response()).encode()))
    observation = native_call(endpoint, 5, [], hook_delay=0.4)
    assert observation.latency_s < 0.4


def test_task_client_wall_excludes_the_archive_hook() -> None:
    endpoint, _ = serve(json_reply(json.dumps(task_response()).encode()))
    observation = task_call(endpoint, 5, [], hook_delay=0.4)
    assert observation.client_wall_s < 0.4

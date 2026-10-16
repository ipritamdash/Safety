"""Total request deadline and raw-byte preservation for both native HTTP clients.

Each test drives a real one-request HTTP server on 127.0.0.1, because the defects
concern socket timeouts and partial bodies that a fake response object cannot show.
"""

from __future__ import annotations

import json
import socket
import threading
import time
from collections.abc import Callable
from typing import Any

import pytest
from test_sglang_native import request as native_request
from test_sglang_native import response as native_response
from test_task_prototype import request as task_request
from test_task_prototype import response as task_response

from specdec_robustness.engines.sglang_native import NativeProtocolError, SGLangNativeClient
from specdec_robustness.task_prototype import NativeTaskClient, TaskProtocolError


def serve_once(script: Callable[[socket.socket], None]) -> str:
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)

    def run() -> None:
        connection, _ = listener.accept()
        try:
            connection.recv(65536)
            script(connection)
        except OSError:
            pass
        finally:
            connection.close()
            listener.close()

    threading.Thread(target=run, daemon=True).start()
    return f"http://127.0.0.1:{listener.getsockname()[1]}"


def head(status: str, length: int) -> bytes:
    return (
        f"HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {length}\r\n\r\n"
    ).encode()


def trickle(connection: socket.socket) -> None:
    connection.sendall(head("200 OK", 100))
    for _ in range(40):
        connection.sendall(b"x")
        time.sleep(0.1)


def stall(connection: socket.socket) -> None:
    connection.sendall(head("200 OK", 100) + b"y" * 31)
    time.sleep(3)


def complete(body: bytes) -> Callable[[socket.socket], None]:
    def script(connection: socket.socket) -> None:
        connection.sendall(head("200 OK", len(body)) + body[:7])
        time.sleep(0.05)
        connection.sendall(body[7:])

    return script


def header_trickle(connection: socket.socket) -> None:
    # Each header byte arrives well inside the per-operation timeout, so only a total
    # deadline that also covers the header phase can stop the call.
    connection.sendall(b"HTTP/1.1 200 OK\r\nX-Slow: ")
    for _ in range(40):
        connection.sendall(b"z")
        time.sleep(0.1)


ERROR_BODY = b'{"error": "CPU server overloaded"}'


def server_error(connection: socket.socket) -> None:
    connection.sendall(head("503 Service Unavailable", len(ERROR_BODY)) + ERROR_BODY)


# --- SGLangNativeClient -------------------------------------------------------------------


def native_call(endpoint: str, timeout: float, captured: list[Any]) -> Any:
    client = SGLangNativeClient(endpoint, timeout_s=timeout)
    return client.generate(
        native_request(),
        require_speculation=False,
        capture_response=lambda status, body: captured.append((status, body)),
    )


def test_native_trickling_body_is_bounded_by_the_total_timeout() -> None:
    captured: list[Any] = []
    started = time.monotonic()
    with pytest.raises(NativeProtocolError) as caught:
        native_call(serve_once(trickle), 0.6, captured)
    assert time.monotonic() - started < 1.5
    error = caught.value
    assert isinstance(error.__cause__, TimeoutError)
    assert error.raw_body and set(error.raw_body) == {ord("x")}
    assert error.http_status == 200
    assert captured == [(200, error.raw_body)]


def test_native_stalled_partial_body_is_preserved() -> None:
    captured: list[Any] = []
    with pytest.raises(NativeProtocolError) as caught:
        native_call(serve_once(stall), 0.5, captured)
    assert caught.value.raw_body == b"y" * 31
    assert caught.value.raw_response == "y" * 31
    assert captured == [(200, b"y" * 31)]


def test_native_http_error_keeps_status_and_exact_body() -> None:
    captured: list[Any] = []
    with pytest.raises(NativeProtocolError) as caught:
        native_call(serve_once(server_error), 5, captured)
    error = caught.value
    assert error.http_status == 503 and error.raw_body == ERROR_BODY
    assert type(error.__cause__).__name__ == "HTTPError"
    assert captured == [(503, ERROR_BODY)]


def test_native_complete_body_is_captured_exactly_before_parsing() -> None:
    body = json.dumps(native_response()).encode()
    captured: list[Any] = []
    observation = native_call(serve_once(complete(body)), 5, captured)
    assert observation.output_ids == (20, 21, 2)
    assert captured == [(200, body)]


def test_native_malformed_body_is_captured_before_the_parse_failure() -> None:
    captured: list[Any] = []
    with pytest.raises(NativeProtocolError, match="not valid JSON"):
        native_call(serve_once(complete(b"not JSON at all")), 5, captured)
    assert captured == [(200, b"not JSON at all")]


def test_native_trickling_headers_are_bounded_by_the_total_timeout() -> None:
    captured: list[Any] = []
    started = time.monotonic()
    with pytest.raises(NativeProtocolError) as caught:
        native_call(serve_once(header_trickle), 0.6, captured)
    assert time.monotonic() - started < 1.5
    error = caught.value
    assert isinstance(error.__cause__, TimeoutError)
    assert error.http_status is None and error.raw_body == b""
    assert captured == [(None, b"")]


# --- NativeTaskClient ---------------------------------------------------------------------


def task_call(endpoint: str, timeout: float, captured: list[Any]) -> Any:
    return NativeTaskClient(endpoint).generate(
        task_request(),
        speculative=True,
        timeout_s=timeout,
        capture_response=lambda status, body: captured.append((status, body)),
    )


def test_task_trickling_body_is_bounded_by_the_total_timeout() -> None:
    captured: list[Any] = []
    started = time.monotonic()
    with pytest.raises(TaskProtocolError) as caught:
        task_call(serve_once(trickle), 0.6, captured)
    assert time.monotonic() - started < 1.5
    error = caught.value
    assert isinstance(error.__cause__, TimeoutError)
    assert error.raw_body and set(error.raw_body) == {ord("x")}
    assert captured == [(200, error.raw_body)]


def test_task_trickling_headers_are_bounded_by_the_total_timeout() -> None:
    # The headers never complete, so there is no response to capture; the failure stays the
    # transport TimeoutError that NativeTaskClient has always raised before a response.
    captured: list[Any] = []
    started = time.monotonic()
    with pytest.raises(TimeoutError):
        task_call(serve_once(header_trickle), 0.6, captured)
    assert time.monotonic() - started < 1.5
    assert captured == []


def test_task_stalled_partial_body_is_preserved() -> None:
    captured: list[Any] = []
    with pytest.raises(TaskProtocolError) as caught:
        task_call(serve_once(stall), 0.5, captured)
    assert caught.value.raw_body == b"y" * 31 and captured == [(200, b"y" * 31)]


def test_task_http_error_keeps_status_and_exact_body() -> None:
    captured: list[Any] = []
    with pytest.raises(TaskProtocolError, match="HTTP status must be 200") as caught:
        task_call(serve_once(server_error), 5, captured)
    assert caught.value.http_status == 503 and caught.value.raw_body == ERROR_BODY
    assert captured == [(503, ERROR_BODY)]


def test_task_complete_body_is_captured_exactly() -> None:
    body = json.dumps(task_response()).encode()
    captured: list[Any] = []
    observation = task_call(serve_once(complete(body)), 5, captured)
    assert observation.raw_body == body and captured == [(200, body)]


def test_prototype_failure_record_keeps_partial_bytes_from_a_real_stall(tmp_path) -> None:
    from specdec_robustness.prototype import collect_phase
    from specdec_robustness.provenance import RunLogger, capture_provenance

    endpoint = serve_once(stall)
    client = SGLangNativeClient(endpoint, timeout_s=0.5)
    with RunLogger.create(tmp_path, "stall", config={}, provenance=capture_provenance()) as log:
        with pytest.raises(NativeProtocolError):
            collect_phase(
                [native_request()],
                lambda request, required: client.generate(request, require_speculation=required),
                log,
                work_request_ids={"native-test"},
                phase="target-before",
            )
        lines = (log.run_dir / "records.jsonl").read_text().splitlines()
    failure = json.loads(lines[-1])
    assert failure["record_type"] == "prototype_phase_failed"
    assert failure["error_type"] == "NativeTransportError"
    assert failure["raw_response"] == "y" * 31


# --- Double fault: the archive hook fails while a request is already failing -------------


def failing_hook(calls: list[Any]) -> Callable[[int | None, bytes], None]:
    def hook(status: int | None, body: bytes) -> None:
        calls.append((status, body))
        raise FileExistsError("CPU archive already exists")

    return hook


def test_native_transport_error_stays_primary_when_capture_fails() -> None:
    calls: list[Any] = []
    client = SGLangNativeClient(serve_once(stall), timeout_s=0.5)
    with pytest.raises(NativeProtocolError) as caught:
        client.generate(
            native_request(), require_speculation=False, capture_response=failing_hook(calls)
        )
    error = caught.value
    assert type(error).__name__ == "NativeTransportError"
    assert error.raw_body == b"y" * 31 and error.http_status == 200
    assert isinstance(error.__cause__, TimeoutError)
    assert isinstance(error.capture_error, FileExistsError)
    assert any("FileExistsError" in note for note in error.__notes__)
    assert calls == [(200, b"y" * 31)]


def test_native_http_status_error_stays_primary_when_capture_fails() -> None:
    calls: list[Any] = []
    client = SGLangNativeClient(serve_once(server_error), timeout_s=5)
    with pytest.raises(NativeProtocolError) as caught:
        client.generate(
            native_request(), require_speculation=False, capture_response=failing_hook(calls)
        )
    error = caught.value
    assert error.http_status == 503 and error.raw_body == ERROR_BODY
    assert type(error.__cause__).__name__ == "HTTPError"
    assert isinstance(error.capture_error, FileExistsError)


def test_task_read_failure_stays_primary_when_capture_fails() -> None:
    calls: list[Any] = []
    with pytest.raises(TaskProtocolError) as caught:
        NativeTaskClient(serve_once(stall)).generate(
            task_request(),
            speculative=True,
            timeout_s=0.5,
            capture_response=failing_hook(calls),
        )
    error = caught.value
    assert error.raw_body == b"y" * 31 and error.http_status == 200
    assert isinstance(error.__cause__, TimeoutError)
    assert isinstance(error.capture_error, FileExistsError)
    assert any("FileExistsError" in note for note in error.__notes__)


def test_task_http_status_error_stays_primary_when_capture_fails() -> None:
    calls: list[Any] = []
    with pytest.raises(TaskProtocolError, match="HTTP status must be 200") as caught:
        NativeTaskClient(serve_once(server_error)).generate(
            task_request(),
            speculative=True,
            timeout_s=5,
            capture_response=failing_hook(calls),
        )
    error = caught.value
    assert error.http_status == 503 and error.raw_body == ERROR_BODY
    assert isinstance(error.capture_error, FileExistsError)
    assert calls == [(503, ERROR_BODY)]


def test_capture_failure_on_a_successful_response_is_itself_the_failure() -> None:
    body = json.dumps(task_response()).encode()
    with pytest.raises(FileExistsError):
        NativeTaskClient(serve_once(complete(body))).generate(
            task_request(),
            speculative=True,
            timeout_s=5,
            capture_response=failing_hook([]),
        )


def test_prototype_failure_record_names_the_transport_error_not_the_hook(tmp_path) -> None:
    from specdec_robustness.prototype import collect_phase
    from specdec_robustness.provenance import RunLogger, capture_provenance

    client = SGLangNativeClient(serve_once(stall), timeout_s=0.5)

    def generate(request: Any, required: bool) -> Any:
        return client.generate(
            request, require_speculation=required, capture_response=failing_hook([])
        )

    with RunLogger.create(tmp_path, "double", config={}, provenance=capture_provenance()) as log:
        with pytest.raises(NativeProtocolError):
            collect_phase(
                [native_request()],
                generate,
                log,
                work_request_ids={"native-test"},
                phase="target-before",
            )
        lines = (log.run_dir / "records.jsonl").read_text().splitlines()
    failure = json.loads(lines[-1])
    assert failure["error_type"] == "NativeTransportError"
    assert failure["raw_response"] == "y" * 31

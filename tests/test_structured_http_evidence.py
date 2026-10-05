"""Loopback controls for the structured runtime's HTTP deadline and raw evidence (RT-4, RT-5).

Real 127.0.0.1 servers; no Modal, network or GPU. The runtime now opens requests through
sglang_native.urlopen and archives raw bodies exclusively with fsync.
"""

from __future__ import annotations

import json
import socket
import time
from typing import Any

import pytest
from test_audit_runtime_evidence import (
    load,
    point_requests_at,
    serve_once,
    structured_capture,
    structured_response,
)


@pytest.fixture(scope="module")
def m() -> Any:
    return load("structured_prompt_measurement", "structured_http_evidence")


def header_trickle(connection: socket.socket) -> None:
    connection.sendall(b"HTTP/1.1 200 OK\r\nX-Slow: ")
    for _ in range(40):
        connection.sendall(b"z")
        time.sleep(0.1)


def stall_after(prefix: bytes):
    def script(connection: socket.socket) -> None:
        connection.sendall(prefix)
        time.sleep(3)

    return script


def reply(body: bytes):
    def script(connection: socket.socket) -> None:
        connection.sendall(
            b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: "
            + str(len(body)).encode() + b"\r\n\r\n" + body
        )

    return script


def test_startup_gc_header_phase_is_bounded_by_the_deadline(m, monkeypatch, tmp_path):
    point_requests_at(m, monkeypatch, serve_once(header_trickle))
    started = time.monotonic()
    with pytest.raises(TimeoutError):
        m.confirm_startup_gc(destination=tmp_path / "gc", deadline=started + 0.6, ready=True)
    assert time.monotonic() - started < 1.5
    assert (tmp_path / "gc.http.json").exists() and (tmp_path / "gc.body").read_bytes() == b""


def test_capture_trickled_headers_keep_timeout_primary(m, monkeypatch, tmp_path):
    point_requests_at(m, monkeypatch, serve_once(header_trickle))
    started = time.monotonic()
    with pytest.raises(TimeoutError):
        structured_capture(m, tmp_path / "slow", started + 0.6)
    assert time.monotonic() - started < 1.5
    record = json.loads((tmp_path / "slow.http.json").read_text())
    assert record["status"] is None and "TimeoutError" in record["error"]


def test_archive_failure_during_a_failed_request_keeps_the_request_error(m, monkeypatch,
                                                                         tmp_path):
    prefix = b"HTTP/1.1 200 OK\r\nContent-Length: 100\r\n\r\n" + b"y" * 31
    point_requests_at(m, monkeypatch, serve_once(stall_after(prefix)))
    existing = tmp_path / "busy.body"
    existing.write_bytes(b"earlier evidence")
    with pytest.raises(TimeoutError) as caught:
        structured_capture(m, tmp_path / "busy", time.monotonic() + 0.5)
    assert existing.read_bytes() == b"earlier evidence"
    assert any("secondary raw archive failure" in n and "FileExistsError" in n
               for n in caught.value.__notes__)


def test_archive_failure_after_a_good_response_is_raised_and_preserves_evidence(
    m, monkeypatch, tmp_path
):
    body = json.dumps(structured_response(m)).encode()
    point_requests_at(m, monkeypatch, serve_once(reply(body)))
    existing = tmp_path / "dup.body"
    existing.write_bytes(b"earlier evidence")
    with pytest.raises(FileExistsError):
        structured_capture(m, tmp_path / "dup", time.monotonic() + 5)
    assert existing.read_bytes() == b"earlier evidence"
    assert not (tmp_path / "dup.json").exists()


def test_good_response_is_archived_exactly_and_fsynced(m, monkeypatch, tmp_path):
    body = json.dumps(structured_response(m)).encode()
    point_requests_at(m, monkeypatch, serve_once(reply(body)))
    synced: list[int] = []
    real_fsync = m.os.fsync
    monkeypatch.setattr(m.os, "fsync", lambda fd: synced.append(fd) or real_fsync(fd))
    row = structured_capture(m, tmp_path / "ok", time.monotonic() + 5)
    assert row["completed"] and (tmp_path / "ok.body").read_bytes() == body
    assert synced

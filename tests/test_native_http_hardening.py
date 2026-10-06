"""Failure tests for refused redirects, ignored proxies, wrapped protocol errors (RT-1..3)
and the atomic task status write (RT-6). Real 127.0.0.1 servers; no network or GPU."""

from __future__ import annotations

import json
import os
import socket
from types import SimpleNamespace
from typing import Any

import pytest
from test_audit_runtime_evidence import load
from test_audit_runtime_http import json_reply, redirect_to, serve, task_call
from test_native_http_deadlines import failing_hook
from test_sglang_native import request as native_request
from test_sglang_native import response as native_response
from test_task_prototype import request as task_request
from test_task_prototype import response as task_response

from specdec_robustness.engines.sglang_native import NativeProtocolError, SGLangNativeClient
from specdec_robustness.task_prototype import NativeTaskClient, TaskProtocolError


def garbage_status(connection: socket.socket, _: bytes) -> None:
    connection.sendall(b"NOT-HTTP garbage\r\n\r\n")


@pytest.mark.parametrize("script", ["redirect", "garbage"])
def test_native_primary_error_survives_a_failing_archive_hook(script: str) -> None:
    target, target_seen = serve(json_reply(json.dumps(native_response()).encode()))
    endpoint, _ = serve(redirect_to(target + "/generate") if script == "redirect"
                        else garbage_status)
    calls: list[Any] = []
    with pytest.raises(NativeProtocolError) as caught:
        SGLangNativeClient(endpoint, timeout_s=5).generate(
            native_request(), require_speculation=False, capture_response=failing_hook(calls))
    error = caught.value
    assert type(error).__name__ == "NativeTransportError"
    assert error.http_status == (302 if script == "redirect" else None)
    assert isinstance(error.capture_error, FileExistsError) and len(calls) == 1
    assert target_seen == []


def test_task_client_redirect_with_failing_hook_keeps_the_302_primary() -> None:
    target, target_seen = serve(json_reply(json.dumps(task_response()).encode()))
    endpoint, _ = serve(redirect_to(target + "/generate"))
    with pytest.raises(TaskProtocolError) as caught:
        NativeTaskClient(endpoint).generate(task_request(), speculative=True, timeout_s=5,
                                            capture_response=failing_hook([]))
    assert caught.value.http_status == 302
    assert isinstance(caught.value.capture_error, FileExistsError)
    assert target_seen == []


def test_task_client_ignores_environment_proxy(monkeypatch) -> None:
    proxy, proxy_seen = serve(json_reply(b'{"proxy": true}', "502 Bad Gateway"))
    endpoint, _ = serve(json_reply(json.dumps(task_response()).encode()))
    for name in ("no_proxy", "NO_PROXY", "HTTP_PROXY", "REQUEST_METHOD"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("http_proxy", proxy)
    observation = task_call(endpoint, 5, [])
    assert observation.http_status == 200 and proxy_seen == []


@pytest.fixture(scope="module")
def runner() -> Any:
    return load("modal_task_prototype", "task_prototype_hardening")


def committed() -> tuple[SimpleNamespace, list[int]]:
    calls: list[int] = []
    return SimpleNamespace(commit=lambda: calls.append(1)), calls


def test_status_matches_the_previous_on_disk_format(runner, tmp_path) -> None:
    storage, calls = committed()
    status = {"status": "collecting", "attempts": {"a": {"status": "observed"}}}
    runner.persist_status(tmp_path, status, storage)
    reference = tmp_path / "reference.json"
    runner.base.write_json(reference, status)
    assert (tmp_path / "status.json").read_bytes() == reference.read_bytes()
    assert calls == [1] and not (tmp_path / "status.json.partial").exists()


def test_failed_fsync_keeps_previous_status_and_skips_commit(runner, tmp_path, monkeypatch):
    storage, calls = committed()
    runner.persist_status(tmp_path, {"status": "collecting"}, storage)

    def broken_fsync(fd: int) -> None:
        raise OSError("CPU disk failure")

    monkeypatch.setattr(runner.os, "fsync", broken_fsync)
    with pytest.raises(OSError, match="CPU disk failure"):
        runner.persist_status(tmp_path, {"status": "failed"}, storage)
    assert json.loads((tmp_path / "status.json").read_text()) == {"status": "collecting"}
    assert calls == [1]


def test_unserializable_status_touches_no_file(runner, tmp_path) -> None:
    storage, calls = committed()
    runner.persist_status(tmp_path, {"status": "collecting"}, storage)
    before = os.stat(tmp_path / "status.json").st_mtime_ns
    with pytest.raises(ValueError):
        runner.persist_status(tmp_path, {"late": float("nan")}, storage)
    assert os.stat(tmp_path / "status.json").st_mtime_ns == before
    assert not (tmp_path / "status.json.partial").exists() and calls == [1]

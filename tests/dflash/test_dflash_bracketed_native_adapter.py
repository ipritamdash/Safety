"""CPU lifecycle fault controls; no engine import or model execution."""

import importlib
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest


def module(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    return importlib.import_module("dflash_bracketed_native_adapter")


def owned(m, tmp_path):
    proposal = m.batch.preflight(Path("configs/dflash/phased_study_proposal.json").read_bytes())
    owner = m.NativeLifecycle.__new__(m.NativeLifecycle)
    owner.requests = {r["id"]: r for r in proposal["development_execution"]["manifest"]}
    owner.cases = {r["case_id"]: r for r in proposal["tokenizer"]["rendered_cases"]}
    owner.server = SimpleNamespace(pid=123)
    owner.tokenizer = SimpleNamespace(decode=lambda *args, **kwargs: "correct")
    session = m.NativeSession(owner, "target_before", tmp_path)
    owner.session = session
    rid = "warmup.target_before.clean"
    request = m.NativeTaskRequest(
        rid,
        tuple(owner.cases[owner.requests[rid]["case_id"]]["input_ids"]),
        protocol="target_greedy",
    )
    return owner, session, request


def test_package_free_import_and_explicit_complete_closure(monkeypatch):
    m = module(monkeypatch)
    assert "scripts/dflash_bracketed_native_adapter.py" in m.required_sources()
    assert "scripts/dflash_bracketed_batch.py" in m.required_sources()
    assert all((m.ROOT / name).is_file() for name in m.required_sources())
    assert "sglang" not in sys.modules


def test_environment_removes_hooks_and_requires_offline(monkeypatch):
    m = module(monkeypatch)
    for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_IMPLICIT_TOKEN"):
        monkeypatch.setenv(key, "1")
    for key in ("HF_TOKEN", "HUGGINGFACE_HUB_TOKEN"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("SPECDEC_NATIVE_EVIDENCE_ROOT", "bad")
    env = m.environment()
    assert not any(k.startswith("SPECDEC_") for k in env)
    assert env["SGLANG_SIMULATE_ACC_LEN"] == "-1"
    monkeypatch.setenv("HF_TOKEN", "synthetic")
    with pytest.raises(ValueError, match="offline"):
        m.environment()


def test_payload_drift_never_dispatches(monkeypatch, tmp_path):
    m = module(monkeypatch)
    _, session, request = owned(m, tmp_path)
    bad = m.NativeTaskRequest(request.request_id, (1, 2), protocol="target_greedy")
    monkeypatch.setattr(m, "open_response", lambda *a, **kw: pytest.fail("dispatched"))
    with pytest.raises(ValueError, match="payload"):
        session.generate(bad, time.monotonic() + 20)


def test_successful_native_response_reaches_batch_and_keeps_metadata(monkeypatch, tmp_path):
    from contextlib import contextmanager
    from io import BytesIO

    m = module(monkeypatch)
    _, session, request = owned(m, tmp_path)
    meta = {
        "id": request.request_id,
        "finish_reason": {"type": "stop", "matched": 248046},
        "prompt_tokens": len(request.input_ids),
        "completion_tokens": 2,
        "reasoning_tokens": 0,
    }
    body = json.dumps(
        {
            "text": "correct",
            "output_ids": [123, 248046],
            "prompt_token_ids": list(request.input_ids),
            "meta_info": meta,
        }
    ).encode()

    @contextmanager
    def response(*args):
        stream = BytesIO(body)
        stream.status = 200
        yield stream

    monkeypatch.setattr(m, "open_response", response)
    result = session.generate(request, time.monotonic() + 20)
    assert result.body == body
    assert session.responses == [{"rid": request.request_id, "meta_info": meta}]
    assert (tmp_path / (request.request_id + "-native-response.body")).read_bytes() == body


def test_http_failure_retains_primary_when_body_archive_fails(monkeypatch, tmp_path):
    m = module(monkeypatch)
    _, session, request = owned(m, tmp_path)
    native = RuntimeError("native transport")

    def fail(*args, **kwargs):
        raise native

    monkeypatch.setattr(m, "open_response", fail)
    original = m.transport.exclusive_bytes

    def archive(path, body):
        if path.name.endswith("response.body"):
            raise OSError("archive")
        original(path, body)

    monkeypatch.setattr(m.transport, "exclusive_bytes", archive)
    with pytest.raises(RuntimeError) as raised:
        session.generate(request, time.monotonic() + 20)
    assert raised.value is native
    assert (tmp_path / (request.request_id + "-native-http.json")).exists()


def test_gc_requires_two_exact_warmups(monkeypatch, tmp_path):
    m = module(monkeypatch)
    owner, session, request = owned(m, tmp_path)
    session.seen.add(request.request_id)
    monkeypatch.setattr(m.measurement, "confirm_startup_gc", lambda **kw: pytest.fail("GC called"))
    with pytest.raises(ValueError, match="both frozen warmups"):
        owner.confirm_gc(session, session.phase, time.monotonic() + 20, tmp_path)


def test_start_installs_only_four_alignment_patches_no_observer(monkeypatch, tmp_path):
    m = module(monkeypatch)
    owner = m.NativeLifecycle.__new__(m.NativeLifecycle)
    owner.server = owner.session = None
    owner.applied = []
    owner.package = tmp_path
    owner.output = tmp_path
    owner.prepare = lambda deadline: None
    calls = []

    def apply(package, root, applied):
        calls.append("four_alignment")
        applied.extend((name, name) for name in ("gdn", "norm", "stopping", "reasoning"))

    monkeypatch.setattr(m.prototype.diagnostic, "apply_baseline", apply)
    monkeypatch.setattr(m, "environment", lambda: {"NO_OBSERVER": "1"})
    monkeypatch.setattr(m.subprocess, "Popen", lambda *a, **kw: SimpleNamespace(pid=os.getpid()))
    monkeypatch.setattr(m.prototype.old.base, "wait_ready", lambda *a: None)
    monkeypatch.setattr(m.transport, "bounded_server_info", lambda *a: b"{}")
    monkeypatch.setattr(m.prototype.old, "audit_server", lambda *a, **kw: None)
    session = owner.start("speculative", "speculative", time.monotonic() + 20, tmp_path)
    assert calls == ["four_alignment"] and len(owner.applied) == 4
    assert session is owner.session
    evidence = json.loads((tmp_path / "process-start.json").read_text())
    assert evidence["target_constructor_patch"] is False
    assert evidence["live_tensor_hook_observer"] is False
    owner.log.close()


def test_lingering_group_failure_still_restores_source(monkeypatch, tmp_path):
    m = module(monkeypatch)
    owner = m.NativeLifecycle.__new__(m.NativeLifecycle)
    owner.server = SimpleNamespace(pid=12345, wait=lambda **kw: 0)
    owner.log = None
    owner.package = tmp_path
    owner.output = tmp_path
    owner.patch_root = tmp_path
    owner.applied = [("gdn", "x")]
    owner.before = {"original": "hash"}
    calls = []

    def restore(package, root, applied):
        calls.append("restored")
        applied.clear()

    monkeypatch.setattr(m.os, "killpg", lambda *a: None)
    monkeypatch.setattr(m.prototype.diagnostic, "restore_baseline", restore)
    monkeypatch.setattr(m.prototype.old, "audit_native_sources", lambda *a: owner.before)
    with pytest.raises(RuntimeError, match="group remains"):
        owner.stop("speculative", None, time.monotonic() + 20)
    assert calls == ["restored"]
    assert json.loads((tmp_path / "cleanup-speculative.json").read_text())["errors"]
    assert owner.server is not None


def test_body_deadline_retains_received_prefix(monkeypatch):
    m = module(monkeypatch)
    chunks = []

    def read(size):
        return b"prefix"

    count = iter((1, 0))

    def remaining(deadline):
        value = next(count)
        if not value:
            raise TimeoutError("deadline")
        return value

    monkeypatch.setattr(m, "remaining", remaining)
    with pytest.raises(TimeoutError):
        m.read_body(SimpleNamespace(read1=read), 1, chunks)
    assert chunks == [b"prefix"]


def test_expired_work_still_kills_group_and_restores(monkeypatch, tmp_path):
    m = module(monkeypatch)
    owner = m.NativeLifecycle.__new__(m.NativeLifecycle)
    owner.server = SimpleNamespace(pid=123, wait=lambda **kw: 0)
    owner.log = None
    owner.package = tmp_path
    owner.output = tmp_path
    owner.patch_root = tmp_path
    owner.applied = []
    owner.before = {}
    signals = []
    monkeypatch.setattr(m.os, "killpg", lambda pid, sig: signals.append(sig))
    monkeypatch.setattr(m.prototype.old, "audit_native_sources", lambda *a: owner.before)
    with pytest.raises(RuntimeError, match="group remains"):
        owner.stop("target_before", None, time.monotonic() - 1)
    assert m.signal.SIGTERM in signals and m.signal.SIGKILL in signals
    assert (tmp_path / "native-after-target_before").exists() is False
    assert (tmp_path / "cleanup-target_before.json").exists()


def test_real_trickled_headers_interrupted_at_total_deadline(monkeypatch):
    import http.client
    import socket
    import threading

    m = module(monkeypatch)
    listener = socket.socket()
    try:
        listener.bind(("127.0.0.1", 0))
    except PermissionError:
        listener.close()
        pytest.skip(
            "sandbox forbids localhost listener; run outside sandbox for native HTTP control"
        )
    listener.listen(1)
    port = listener.getsockname()[1]
    done = threading.Event()

    def serve():
        try:
            conn, _ = listener.accept()
            with conn:
                conn.recv(65536)
                for byte in b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n":
                    if done.wait(0.015):
                        break
                    try:
                        conn.sendall(bytes([byte]))
                    except OSError:
                        break
        finally:
            listener.close()

    worker = threading.Thread(target=serve, daemon=True)
    worker.start()
    connection = http.client.HTTPConnection
    monkeypatch.setattr(
        m.http.client,
        "HTTPConnection",
        lambda host, native_port, timeout: connection(host, port, timeout=timeout),
    )
    started = time.monotonic()
    try:
        with pytest.raises(TimeoutError, match="deadline"), m.open_response({}, started + 0.05):
            pytest.fail("late headers accepted")
        assert time.monotonic() - started < 0.25
    finally:
        done.set()
        worker.join(timeout=1)


def test_runner_counter_before_lifecycle_and_late_status_failure_marker(monkeypatch, tmp_path):
    import hashlib

    m = module(monkeypatch)
    suffix = importlib.import_module("dflash_suffix_tokenizer")
    data = Path("configs/dflash/phased_study_proposal.json").read_bytes()
    name = "scripts/dflash_bracketed_native_adapter.py"
    pins = {name: hashlib.sha256((m.ROOT / name).read_bytes()).hexdigest()}
    monkeypatch.setattr(m, "required_sources", lambda: {name})
    clock = [0.0]
    monkeypatch.setattr(m.time, "monotonic", lambda: clock[0])
    calls = []

    def counter(text):
        return len(text)

    def load():
        calls.append("counter")
        return counter

    def lifecycle(**kw):
        calls.append("lifecycle")
        return object()

    def batch_run(inputs, native, *, tokenizer, output, deadline):
        assert tokenizer is counter and deadline == 750
        calls.append("batch")
        output.mkdir()
        (output / "terminal-status.json").write_text(
            json.dumps({"status": "development_collection_complete"})
        )
        return {"status": "development_collection_complete"}

    monkeypatch.setattr(suffix, "load", load)
    monkeypatch.setattr(m, "NativeLifecycle", lifecycle)
    monkeypatch.setattr(m.batch, "run", batch_run)
    original_write = m.prototype.diagnostic.write

    def late(path, value):
        original_write(path, value)
        if path.name == "status.json":
            clock[0] = 751

    monkeypatch.setattr(m.prototype.diagnostic, "write", late)
    with pytest.raises(TimeoutError):
        m.run(data, source_pins=pins, output=tmp_path / "out")
    assert calls == ["counter", "lifecycle", "batch"]
    saved = json.loads((tmp_path / "out/status.json").read_text())
    assert saved["status"] == "development_collection_complete"
    marker = json.loads((tmp_path / "out/terminal-failure.json").read_text())
    assert marker["status"] == "failed"

"""Fault-injected transport cleanup; no model imports or remote allocation."""

import importlib
import importlib.util
import time
from pathlib import Path
from types import SimpleNamespace

import pytest


def launcher(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    spec = importlib.util.spec_from_file_location(
        "v23_lifecycle_test", Path("scripts/modal_eagle3_native_prototype_v23.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_second_log_constructor_failure_closes_first_and_restores_policy(tmp_path, monkeypatch):
    module = launcher(monkeypatch)
    io = importlib.import_module("native_evidence_io")
    events = []
    process = SimpleNamespace(
        pid=123456,
        stderr=object(),
        returncode=0,
        wait=lambda **kw: 0,
        poll=lambda: 0,
    )
    primary = OSError("second log constructor failed")

    class Log:
        def __init__(self, child, output, deadline, **kw):
            if output.name == "child.stderr":
                raise primary
            events.append("first-started")

        def close(self):
            events.append("first-closed")
            raise OSError("late drain failure")

    monkeypatch.setattr(io, "Log", Log)
    monkeypatch.setattr(module.subprocess, "Popen", lambda *a, **kw: process)
    monkeypatch.setattr(module, "descendants", lambda pid: {})
    monkeypatch.setattr(module, "subreaper", lambda value: events.append(value) or 0)
    monkeypatch.setattr(module, "gpu_idle", lambda *a: {})
    with pytest.raises(OSError) as caught:
        module.run_child(tmp_path, tmp_path, time.monotonic())
    assert caught.value is primary
    assert events == [1, "first-started", "first-closed", 0]
    assert any("late drain failure" in note for note in primary.__notes__)
    receipt = module.load((tmp_path / "process-cleanup.json").read_bytes())
    assert receipt["errors"] == ["OSError('late drain failure')"]


@pytest.mark.parametrize("combined_refusal", [False, True])
def test_readiness_evidence_error_stops_server_without_retry(
    tmp_path, monkeypatch, combined_refusal
):
    import hashlib

    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    lifecycle = importlib.import_module("eagle3_internal_capture_lifecycle")
    transport = importlib.import_module("eagle3_search_lifecycle")
    native = lifecycle.native
    events = []
    required = {
        "scripts/eagle3_internal_capture_lifecycle.py",
        "scripts/eagle3_native_tensor_capture.py",
        "scripts/eagle3_native_request_mapping.py",
        "scripts/eagle3_baseline_observer.py",
        "scripts/eagle3_baseline_runner.py",
        "scripts/eagle3_search_lifecycle.py",
        "scripts/eagle3_search_adapter.py",
        "scripts/eagle3_preflight.py",
        "scripts/native_model_work_ledger.py",
        "scripts/native_evidence_budget.py",
        "scripts/native_evidence_io.py",
        "configs/eagle3/engine_sources.json",
        "runs/attack-preparation/eagle3-native-stopping-source/schedule_batch.py",
        "runs/attack-preparation/eagle3-native-stopping-source/receipt.json",
    }
    pins = {
        name: hashlib.sha256((native.ROOT / name).read_bytes()).hexdigest() for name in required
    }
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGINGFACE_HUB_TOKEN", raising=False)
    monkeypatch.setattr(
        lifecycle.importlib.util,
        "find_spec",
        lambda name: SimpleNamespace(origin=str(tmp_path / "__init__.py")),
    )
    monkeypatch.setattr(native, "guard_sources", lambda *a: None)
    monkeypatch.setattr(native, "require_gpu_idle", lambda *a: None)
    monkeypatch.setattr(lifecycle.Lifecycle, "guard_stopping_source", lambda *a: None)
    monkeypatch.setattr(native, "command", lambda *a: ["python", "--mem-fraction-static", ".5"])
    process = SimpleNamespace(pid=99999, poll=lambda: None)
    monkeypatch.setattr(lifecycle.subprocess, "Popen", lambda *a, **kw: process)
    monkeypatch.setattr(
        lifecycle,
        "Log",
        lambda *a: SimpleNamespace(check=lambda: None, close=lambda: events.append("log-close")),
    )
    monkeypatch.setattr(native, "stop", lambda *a: events.append("stop"))
    primary = OSError("readiness archive disk failure")

    def request(*a, **kw):
        events.append("request")
        raise primary

    refused = ConnectionRefusedError("server not listening yet")
    if combined_refusal:
        # Exercise the actual HTTP request/finalization path, injecting only
        # deterministic socket refusal and a failed raw-body archive write.
        def connect(connection):
            events.append("request")
            raise refused

        original_write = transport.adapter.write

        def write(path, raw):
            if path.name == "response.body":
                raise primary
            original_write(path, raw)

        monkeypatch.setattr(transport.http.client.HTTPConnection, "connect", connect)
        monkeypatch.setattr(transport.adapter, "write", write)
    else:
        monkeypatch.setattr(lifecycle, "http_request", request)
    with (
        pytest.raises((OSError, transport.HTTPFinalizationError)) as caught,
        lifecycle.Lifecycle(
            target=tmp_path,
            draft=tmp_path,
            output=tmp_path / "native",
            deadline=time.monotonic() + 10,
            source_files=pins,
            memory_fraction=0.5,
        ),
    ):
        pytest.fail("readiness evidence failure admitted serving")
    if combined_refusal:
        assert type(caught.value) is transport.HTTPFinalizationError
        assert caught.value.transport_error is refused
        assert caught.value.__cause__ is refused
        assert caught.value.failures == (primary,)
        assert (tmp_path / "native/readiness-0000/http.json").is_file()
    else:
        assert caught.value is primary
    assert events == ["request", "stop", "log-close"]


def test_connection_refusal_with_complete_evidence_remains_retryable(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    transport = importlib.import_module("eagle3_search_lifecycle")
    refused = ConnectionRefusedError("server not listening yet")

    def connect(connection):
        raise refused

    monkeypatch.setattr(transport.http.client.HTTPConnection, "connect", connect)
    with pytest.raises(ConnectionRefusedError) as caught:
        transport.http_request(
            "GET", "/server_info", None, deadline=time.monotonic() + 10, output=tmp_path / "http"
        )
    assert caught.value is refused
    assert (tmp_path / "http/response.body").read_bytes() == b""
    assert (tmp_path / "http/http.json").is_file()


@pytest.mark.parametrize("occupied", [False, True])
def test_bootstrap_failure_never_modifies_an_occupied_run(tmp_path, monkeypatch, occupied):
    module = launcher(monkeypatch)
    stage = tmp_path / "stage"
    stage.mkdir()
    (stage / "transport.py").write_bytes(b"different source")
    monkeypatch.setattr(module, "REMOTE_STAGE", stage)
    evidence_root = tmp_path / "evidence"
    actual_path = module.Path
    monkeypatch.setattr(
        module, "Path", lambda path: evidence_root if path == "/evidence" else actual_path(path)
    )
    run_id = "20261009-010101-abcdef012345"
    output = evidence_root / run_id
    if occupied:
        output.mkdir(parents=True)
        (output / "prior-result.json").write_bytes(b"immutable older result")
    commits = []
    sdk = SimpleNamespace(
        Volume=SimpleNamespace(
            from_name=lambda *a, **kw: SimpleNamespace(commit=lambda: commits.append(True))
        )
    )
    monkeypatch.setitem(__import__("sys").modules, "modal", sdk)
    with pytest.raises(ValueError, match="bootstrap differs"):
        module.worker("a" * 64, "b" * 64, run_id, b"", "c" * 64, {})
    if occupied:
        assert {p.name: p.read_bytes() for p in output.iterdir()} == {
            "prior-result.json": b"immutable older result"
        }
        assert commits == []
    else:
        assert module.load((output / "failure-override.json").read_bytes())["status"] == "failed"
        assert commits == [True]


def test_invalid_bootstrap_run_id_never_selects_an_evidence_path(tmp_path, monkeypatch):
    module = launcher(monkeypatch)
    monkeypatch.setattr(module, "Path", lambda path: pytest.fail("invalid run selected path"))
    with pytest.raises(ValueError, match="canonical"):
        module.worker("a" * 64, "b" * 64, "../prior-run", b"", "c" * 64, {})


def test_duplicate_runtime_rejection_does_not_publish_into_prior_run(tmp_path, monkeypatch):
    from importlib.machinery import ModuleSpec

    module = launcher(monkeypatch)
    stage = tmp_path / "stage"
    stage.mkdir()
    source = b"fixture transport"
    (stage / "transport.py").write_bytes(source)
    monkeypatch.setattr(module, "REMOTE_STAGE", stage)
    evidence_root = tmp_path / "evidence"
    actual_path = module.Path
    monkeypatch.setattr(
        module, "Path", lambda path: evidence_root if path == "/evidence" else actual_path(path)
    )
    run_id = "20261009-010101-abcdef012345"
    output = evidence_root / run_id
    output.mkdir(parents=True)
    (output / "prior-result.json").write_bytes(b"immutable older result")
    commits = []
    sdk = SimpleNamespace(
        __version__="1.5.1",
        Volume=SimpleNamespace(
            from_name=lambda *a, **kw: SimpleNamespace(commit=lambda: commits.append(True))
        ),
    )
    monkeypatch.setitem(__import__("sys").modules, "modal", sdk)

    class Loader:
        def create_module(self, spec):
            return None

        def exec_module(self, target):
            target.run_worker = module.run_worker

    monkeypatch.setattr(
        module.importlib.util,
        "spec_from_file_location",
        lambda name, path: ModuleSpec(name, Loader()),
    )
    with pytest.raises(FileExistsError):
        module.worker("a" * 64, module.sha(source), run_id, b"", "c" * 64, {})
    assert {p.name: p.read_bytes() for p in output.iterdir()} == {
        "prior-result.json": b"immutable older result"
    }
    assert commits == []

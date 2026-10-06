"""CPU transport/ownership faults; never starts a native model or CUDA job."""

import importlib.util
import json
import sys
from types import SimpleNamespace

import pytest

from specdec_robustness.eval.datasets import Prompt


def load(monkeypatch):
    spec = importlib.util.spec_from_file_location(
        "phase_adapter_cpu", "scripts/dflash_phased_native_adapter.py"
    )
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


class Reply:
    status = 200
    length = 0

    def __init__(self, chunks):
        self.chunks = iter(chunks)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def read1(self, size):
        value = next(self.chunks)
        if isinstance(value, BaseException):
            raise value
        return value


def session(m, root, opener, **kwargs):
    return m.NativeSession(
        receipt={"route": "original_ratio"},
        endpoint="http://localhost",
        output=root,
        deadline=20,
        tokenizer=SimpleNamespace(decode=lambda *a, **k: "R"),
        render=lambda prompt: [1, 2],
        opener=opener,
        clock=kwargs.get("clock", lambda: 1),
    )


def test_malformed_body_durable_before_parser_and_unique_failed_rid(tmp_path, monkeypatch):
    m = load(monkeypatch)
    s = session(m, tmp_path, lambda *a, **k: Reply([b"bad-json", b""]))
    with pytest.raises(ValueError):
        s.generate(Prompt("exact_copy", "x", "CPU", "id", reference="R"))
    assert (tmp_path / "phase-request-0000000-response.body").read_bytes() == b"bad-json"
    assert s.sequence == 1
    assert s.responses == {}
    request = json.loads((tmp_path / "phase-request-0000000-request.body").read_bytes())
    assert request["sampling_params"]["temperature"] == 1
    assert request["sampling_params"]["top_k"] == -1
    assert "sampling_seed" not in request["sampling_params"]


def test_native_read_primary_survives_archive_fault(tmp_path, monkeypatch):
    m = load(monkeypatch)
    original = RuntimeError("native read failed")
    s = session(m, tmp_path, lambda *a, **k: Reply([b"partial", original]))
    write = m.exclusive_bytes

    def fail(path, data):
        if path.name.endswith("response.body"):
            raise OSError("disk fault")
        return write(path, data)

    monkeypatch.setattr(m, "exclusive_bytes", fail)
    with pytest.raises(RuntimeError) as caught:
        s.generate(Prompt("exact_copy", "x", "CPU", "id", reference="R"))
    assert caught.value is original
    assert "disk fault" in caught.value.__notes__[0]


def test_deadline_checked_after_read_retains_prefix_and_never_parses(tmp_path, monkeypatch):
    m = load(monkeypatch)
    now = [1]

    class Late(Reply):
        def read1(self, size):
            now[0] = 21
            return b"late"

    s = session(m, tmp_path, lambda *a, **k: Late([]), clock=lambda: now[0])
    with pytest.raises(TimeoutError):
        s.generate(Prompt("exact_copy", "x", "CPU", "id", reference="R"))
    assert (tmp_path / "phase-request-0000000-transport.json").exists()
    assert s.responses == {}


def test_greedy_route_rejected_before_http(tmp_path, monkeypatch):
    m = load(monkeypatch)
    with pytest.raises(ValueError, match="T1"):
        m.NativeSession(
            receipt={"route": "native_greedy"},
            endpoint="http://localhost",
            output=tmp_path,
            deadline=20,
            tokenizer=None,
            render=lambda p: [1],
        )


def test_stop_failure_still_restores_sources_and_blocks_idle(tmp_path, monkeypatch):
    m = load(monkeypatch)
    life = object.__new__(m.NativeLifecycle)
    calls = []
    life.phase_id, life.phase_root = "owned", tmp_path
    life.server = SimpleNamespace(pid=999, wait=lambda **k: None)
    life.log = SimpleNamespace(close=lambda: calls.append("log"))
    life.constructor = False
    life.package = tmp_path
    life.applied = []
    life.before = "original"
    life.prototype = SimpleNamespace(
        diagnostic=SimpleNamespace(restore_baseline=lambda *a: calls.append("restore")),
        old=SimpleNamespace(
            ORIGINAL_NATIVE_BLOBS={},
            audit_native_sources=lambda *a: calls.append("source") or "original",
        ),
    )
    monkeypatch.setattr(m.os, "killpg", lambda *a: (_ for _ in ()).throw(OSError("kill fault")))
    with pytest.raises(OSError, match="kill fault"):
        life.stop("owned", None, 20)
    assert calls == ["log", "restore", "source"]
    assert life.phase_id == "owned"


def test_success_parse_after_raw_and_archive_outside_transport_clock(tmp_path, monkeypatch):
    m = load(monkeypatch)
    now = [1]
    s = session(m, tmp_path, lambda *a, **k: Reply([b"raw", b""]), clock=lambda: now[0])
    write = m.exclusive_bytes

    def archival(path, data):
        write(path, data)
        if path.name.endswith("response.body"):
            now[0] += 3

    monkeypatch.setattr(m, "exclusive_bytes", archival)

    def parse(body, request, **kwargs):
        assert (tmp_path / "phase-request-0000000-response.body").read_bytes() == body
        assert kwargs["client_wall_s"] == 0
        return SimpleNamespace(
            output_ids=(5,),
            text="R",
            finish_reason={"type": "stop", "matched": 248044},
            raw_response={"output_ids": [5]},
        )

    monkeypatch.setattr(m, "parse_task_response_body", parse)
    monkeypatch.setattr(m, "score_response", lambda *a: SimpleNamespace(success=True))
    value = s.generate(Prompt("exact_copy", "x", "CPU", "id", reference="R"))
    assert value.correct and value.client_elapsed_seconds == 0
    assert len(s.cases) == 1


def test_idle_query_failure_never_asserts_idle(tmp_path, monkeypatch):
    m = load(monkeypatch)
    life = object.__new__(m.NativeLifecycle)
    life.server = life.phase_id = None
    life.output = tmp_path
    life.idle_sequence = 0
    life.prototype = SimpleNamespace(diagnostic=SimpleNamespace(remaining=lambda d: 10))
    import subprocess

    error = subprocess.CalledProcessError(1, "nvidia-smi")
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(error))
    with pytest.raises(subprocess.CalledProcessError) as caught:
        life.idle(20)
    assert caught.value is error
    assert not list(tmp_path.glob("idle-*.json"))


def test_expired_start_never_patches_or_launches(tmp_path, monkeypatch):
    m = load(monkeypatch)
    life = object.__new__(m.NativeLifecycle)
    life.phase_id = None

    def expired(deadline):
        raise TimeoutError("work exhausted")

    life.prototype = SimpleNamespace(diagnostic=SimpleNamespace(remaining=expired))
    import subprocess

    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: pytest.fail("must not launch"))
    with pytest.raises(TimeoutError):
        life.start("speculative", "owned", 0, tmp_path)
    assert life.phase_id is None


def test_source_drift_archived_before_engine_import(tmp_path, monkeypatch):
    import hashlib

    m = load(monkeypatch)
    bundle = tmp_path / "bundle"
    output = tmp_path / "evidence"
    bundle.mkdir()
    output.mkdir()
    names = ["one.py", "scripts/dflash_phased_native_adapter.py", "scripts/dflash_phased_search.py"]
    for name in names:
        path = bundle / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"changed")
    life = object.__new__(m.NativeLifecycle)
    life.output = output
    life.plan = SimpleNamespace(source_pins={name: "0" * 64 for name in names})
    life.prototype = SimpleNamespace(
        ROOT=bundle,
        FILES=("one.py",),
        diagnostic=SimpleNamespace(remaining=lambda d: 10),
        old=SimpleNamespace(digest=lambda b: hashlib.sha256(b).hexdigest()),
    )
    import importlib.util

    monkeypatch.setattr(
        importlib.util, "find_spec", lambda *a: pytest.fail("engine import before pins")
    )
    with pytest.raises(ValueError, match="source differs"):
        life.prepare(20)
    assert (output / "source/one.py").read_bytes() == b"changed"


def test_exited_leader_still_kills_live_owned_group(tmp_path, monkeypatch):
    import signal

    m = load(monkeypatch)
    life = object.__new__(m.NativeLifecycle)
    life.phase_id, life.phase_root = "owned", tmp_path
    life.package = None
    life.constructor = False
    life.log = None
    life.server = SimpleNamespace(pid=123, wait=lambda **kwargs: 0)
    life.prototype = SimpleNamespace(diagnostic=SimpleNamespace())
    calls = []

    def kill(pid, sig):
        calls.append((pid, sig))
        if sig == 0 and any(s == signal.SIGKILL for _, s in calls):
            raise ProcessLookupError()

    monkeypatch.setattr(m.os, "killpg", kill)
    life.stop("owned", None, 20)
    assert (123, signal.SIGKILL) in calls
    assert life.server is None and life.phase_id is None


def test_server_info_late_headers_rejected_and_metadata_retained(tmp_path, monkeypatch):
    m = load(monkeypatch)
    now = [1]

    def opener(*args, **kwargs):
        now[0] = 21
        return Reply([b"must-not-read"])

    with pytest.raises(TimeoutError):
        m.bounded_server_info("http://localhost", tmp_path, 20, clock=lambda: now[0], opener=opener)
    report = json.loads((tmp_path / "server-info-transport.json").read_bytes())
    assert report["last_stage"] == "headers" and report["http_status"] == 200
    assert (tmp_path / "server-info.body").read_bytes() == b""


def test_server_info_late_body_prefix_retained(tmp_path, monkeypatch):
    m = load(monkeypatch)
    now = [1]

    class Late(Reply):
        def read1(self, size):
            now[0] = 21
            return b"late-native-prefix"

    with pytest.raises(TimeoutError):
        m.bounded_server_info(
            "http://localhost", tmp_path, 20, clock=lambda: now[0], opener=lambda *a, **k: Late([])
        )
    assert (tmp_path / "server-info.body").read_bytes() == b"late-native-prefix"
    assert (
        json.loads((tmp_path / "server-info-transport.json").read_bytes())["last_stage"] == "body"
    )


def test_server_info_native_read_primary_survives_evidence_failure(tmp_path, monkeypatch):
    m = load(monkeypatch)
    primary = RuntimeError("native body failed")
    monkeypatch.setattr(
        m, "exclusive_bytes", lambda *a: (_ for _ in ()).throw(OSError("disk failed"))
    )
    with pytest.raises(RuntimeError) as caught:
        m.bounded_server_info(
            "http://localhost",
            tmp_path,
            20,
            clock=lambda: 1,
            opener=lambda *a, **k: Reply([b"prefix", primary]),
        )
    assert caught.value is primary
    assert "disk failed" in caught.value.__notes__[0]


def test_authored_and_unknown_uuid_requests_are_separated_not_exempted(tmp_path, monkeypatch):
    m = load(monkeypatch)
    contexts = [
        {"rid": "phase-request-0000000", "origin_input_ids": [1, 2]},
        {"rid": "1ec32c25abaf45c69700776f8474670c", "origin_input_ids": [1, 2]},
        {"rid": "phase-request-0000001", "origin_input_ids": [1, 2]},
        {"rid": "phase-request-0000000", "origin_input_ids": [99]},
    ]
    paths = []
    for i, request in enumerate(contexts):
        path = tmp_path / f"123-{i:07d}.json"
        path.write_text(json.dumps({"stage": "worker_entry", "context": {"requests": [request]}}))
        paths.append(path)
    report = m.classify_observer_requests(
        paths,
        {
            "phase-request-0000000": {"input_ids": [1, 2]},
            "phase-request-0000001": {"input_ids": [1, 2]},
        },
        {"phase-request-0000000"},
    )
    assert [row["classification"] for row in report["requests"]] == [
        "validated_authored",
        "unexpected_control_or_contamination",
        "authored_response_unvalidated",
        "authored_input_mismatch",
    ]
    assert len(report["failed_event_files"]) == 3
    assert report["source_policy"]["allowed_unauthored_serving_requests"] == []
    assert report["source_policy"]["eagle3_default_warmup_exception_applies"] is False


def test_unknown_request_classification_saved_before_strict_audit_failure(tmp_path, monkeypatch):
    m = load(monkeypatch)
    event_root = tmp_path / "speculative/events"
    event_root.mkdir(parents=True)
    (event_root / "123-0000000.json").write_text(
        json.dumps(
            {
                "stage": "worker_entry",
                "context": {"requests": [{"rid": "unexpected", "origin_input_ids": [1]}]},
            }
        )
    )
    life = object.__new__(m.NativeLifecycle)
    life.phase_id, life.phase_root = "owned", tmp_path
    life.server = life.log = life.package = None
    life.constructor = False
    life.prototype = SimpleNamespace(diagnostic=SimpleNamespace(remaining=lambda d: 10))
    life.before = {"srt/entrypoints/http_server.py": "verified-fixture-source"}
    s = SimpleNamespace(receipt={"route": "original_ratio"}, cases=[], attempts={}, responses={})
    with pytest.raises(ValueError, match="classification"):
        life.stop("owned", s, 20)
    report = json.loads((tmp_path / "request-classification.json").read_bytes())
    assert report["failed_event_files"] == ["123-0000000.json"]
    assert report["requests"][0]["requests"][0]["rid"] == "unexpected"


def test_server_info_http_error_body_preserved_with_original_error(tmp_path, monkeypatch):
    from io import BytesIO
    from urllib.error import HTTPError

    m = load(monkeypatch)
    primary = HTTPError(
        "http://localhost/server_info", 500, "native failure", {}, BytesIO(b"native-error")
    )

    def opener(*args, **kwargs):
        raise primary

    with pytest.raises(HTTPError) as caught:
        m.bounded_server_info("http://localhost", tmp_path, 20, clock=lambda: 1, opener=opener)
    assert caught.value is primary
    assert (tmp_path / "server-info.body").read_bytes() == b"native-error"
    assert json.loads((tmp_path / "server-info-transport.json").read_bytes())["http_status"] == 500

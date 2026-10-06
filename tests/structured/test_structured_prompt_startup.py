"""Prospective startup-only GC endpoint confirmation; no GPU or schedule activation."""

import importlib.util
import json
from http.client import IncompleteRead
from io import BytesIO
from urllib.error import HTTPError

import pytest


def module():
    spec = importlib.util.spec_from_file_location(
        "structured_startup_cpu", "scripts/structured_prompt_measurement.py"
    )
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


class Response:
    def __init__(self, chunks, status=200):
        self.chunks = iter(chunks)
        self.status = status

    def read1(self, size):
        assert size == 65536
        value = next(self.chunks, b"")
        if isinstance(value, BaseException):
            raise value
        return value

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def test_exact_pinned_response_and_request_archived_outside_timers(monkeypatch, tmp_path):
    m = module()
    destination = tmp_path / "startup"

    def open_request(request, timeout):
        assert request.full_url == "http://127.0.0.1:30000/freeze_gc"
        assert request.method == "POST" and request.data == b""
        assert timeout > 0
        assert (tmp_path / "startup.request.json").exists()
        return Response([b"Garbage collection ", b"frozen.\n"])

    monkeypatch.setattr(m, "urlopen", open_request)
    monkeypatch.setattr(m.time, "perf_counter", lambda: pytest.fail("generation timer used"))
    row = m.confirm_startup_gc(
        destination=destination, deadline=m.time.monotonic() + 10, ready=True
    )
    assert row["gc_endpoint_accepted"] is True and row["status"] == 200
    assert (tmp_path / "startup.body").read_bytes() == b"Garbage collection frozen.\n"
    assert json.loads((tmp_path / "startup.http.json").read_text()) == row


@pytest.mark.parametrize(
    "status,body",
    [(201, b"Garbage collection frozen.\n"), (200, b"Garbage collection frozen"), (200, b"")],
)
def test_nonexact_response_is_failure_with_raw_evidence(monkeypatch, tmp_path, status, body):
    m = module()
    monkeypatch.setattr(m, "urlopen", lambda *a, **k: Response([body], status))
    with pytest.raises(ValueError, match="response differs"):
        m.confirm_startup_gc(
            destination=tmp_path / "gc", deadline=m.time.monotonic() + 10, ready=True
        )
    assert (tmp_path / "gc.body").read_bytes() == body
    assert json.loads((tmp_path / "gc.http.json").read_text())["gc_endpoint_accepted"] is False


def test_readiness_and_expired_deadline_prevent_request(monkeypatch, tmp_path):
    m = module()
    monkeypatch.setattr(m, "urlopen", lambda *a, **k: pytest.fail("HTTP dispatched"))
    with pytest.raises(ValueError, match="readiness"):
        m.confirm_startup_gc(
            destination=tmp_path / "gc", deadline=m.time.monotonic() + 10, ready=False
        )
    with pytest.raises(TimeoutError):
        m.confirm_startup_gc(
            destination=tmp_path / "gc", deadline=m.time.monotonic() - 1, ready=True
        )
    assert not list(tmp_path.iterdir())


def test_read_failure_keeps_partial_body_and_native_primary(monkeypatch, tmp_path):
    m = module()
    primary = IncompleteRead(b"frozen", 2)
    monkeypatch.setattr(m, "urlopen", lambda *a, **k: Response([b"Garbage collection ", primary]))
    with pytest.raises(IncompleteRead) as caught:
        m.confirm_startup_gc(
            destination=tmp_path / "gc", deadline=m.time.monotonic() + 10, ready=True
        )
    assert caught.value is primary
    assert (tmp_path / "gc.body").read_bytes() == b"Garbage collection frozen"


def test_http_primary_survives_body_and_metadata_archive_failure(monkeypatch, tmp_path):
    m = module()
    primary = HTTPError("http://cpu", 503, "failure", None, BytesIO(b"unavailable"))

    def fail(*args, **kwargs):
        raise primary

    monkeypatch.setattr(m, "urlopen", fail)
    original_write = m.write

    def archive_fault(path, value):
        if path.name.endswith(".http.json"):
            raise OSError("metadata archive failed")
        original_write(path, value)

    monkeypatch.setattr(m, "write", archive_fault)
    with pytest.raises(HTTPError) as caught:
        m.confirm_startup_gc(
            destination=tmp_path / "gc", deadline=m.time.monotonic() + 10, ready=True
        )
    assert caught.value is primary
    assert (tmp_path / "gc.body").read_bytes() == b"unavailable"
    assert any("metadata archive failed" in note for note in primary.__notes__)


def test_shared_deadline_exhaustion_retains_received_bytes(monkeypatch, tmp_path):
    m = module()
    clocks = iter([0.0, 0.0, 0.0, 11.0])
    monkeypatch.setattr(m.time, "monotonic", lambda: next(clocks))
    monkeypatch.setattr(m, "urlopen", lambda *a, **k: Response([b"partial", b"late"]))
    with pytest.raises(TimeoutError):
        m.confirm_startup_gc(destination=tmp_path / "gc", deadline=10.0, ready=True)
    assert (tmp_path / "gc.body").read_bytes() == b"partial"
    assert json.loads((tmp_path / "gc.http.json").read_text())["gc_endpoint_accepted"] is False


def test_body_archive_failure_still_attempts_metadata_and_preserves_primary(monkeypatch, tmp_path):
    m = module()
    primary = RuntimeError("native startup failure")

    def fail(*args, **kwargs):
        raise primary

    monkeypatch.setattr(m, "urlopen", fail)
    original_write = m.write_evidence_bytes

    def archive_fault(path, body):
        if path.name == "gc.body":
            raise OSError("body archive failed")
        return original_write(path, body)

    # Raw bodies are archived through write_evidence_bytes (exclusive, fsynced).
    monkeypatch.setattr(m, "write_evidence_bytes", archive_fault)
    with pytest.raises(RuntimeError) as caught:
        m.confirm_startup_gc(
            destination=tmp_path / "gc", deadline=m.time.monotonic() + 10, ready=True
        )
    assert caught.value is primary
    assert (tmp_path / "gc.http.json").exists()
    assert any("body archive failed" in note for note in primary.__notes__)


def lifecycle_fixture(monkeypatch, tmp_path, **kwargs):
    spec = importlib.util.spec_from_file_location(
        "structured_existing_lifecycle", "tests/structured/test_structured_prompt_measurement.py"
    )
    existing = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(existing)
    return existing.run_fixture(monkeypatch, tmp_path, **kwargs)


@pytest.mark.parametrize("version", ["legacy-v1", "matched-warmup-v2"])
def test_existing_schedules_never_call_prospective_gc(monkeypatch, tmp_path, version):
    m, frozen, order = lifecycle_fixture(monkeypatch, tmp_path)
    frozen.update(m.version_metadata(version))
    frozen["schedule"] = m.schedule(version)
    monkeypatch.setattr(m, "confirm_startup_gc", lambda **kw: pytest.fail("legacy/v2 GC changed"))
    result = m.run(frozen, tmp_path / "output")
    assert result["measured_requests"] == 24


@pytest.mark.parametrize("version", ["counterbalanced-v3-A", "counterbalanced-v3-B"])
def test_v3_gc_after_warmups_patch_roots_and_restoration(monkeypatch, tmp_path, version):
    m, frozen, order = lifecycle_fixture(monkeypatch, tmp_path)
    frozen.update(m.version_metadata(version))
    frozen["schedule"] = m.schedule(version)
    phases = m.execution_phases(version)
    phase_names = [phase["name"] for phase in phases]
    events = []
    old, diagnostic = m.helpers()
    original_apply = diagnostic.apply_baseline
    original_restore = diagnostic.restore_baseline
    original_capture = m.capture

    def apply(package, root, applied):
        events.append(("apply", root.name))
        original_apply(package, root, applied)

    def restore(package, root, applied):
        events.append(("restore", root.name))
        original_restore(package, root, applied)

    def capture(request, **kwargs):
        events.append(("capture", request.request_id))
        return original_capture(request, **kwargs)

    def gc(**kwargs):
        assert kwargs["ready"] is True
        events.append(("gc", kwargs["destination"].parent.name))
        return {"gc_endpoint_accepted": True}

    diagnostic.apply_baseline = apply
    diagnostic.restore_baseline = restore
    monkeypatch.setattr(m, "capture", capture)
    monkeypatch.setattr(m, "confirm_startup_gc", gc)
    result = m.run(frozen, tmp_path / "output")
    assert result["measured_requests"] == 24 and result["warmup_requests"] == 6
    assert [name for kind, name in events if kind == "gc"] == phase_names
    for phase in phases:
        phase_rows = [row for row in frozen["schedule"] if row["phase"] == phase["name"]]
        first_measured = next(row for row in phase_rows if not row["warmup"])
        warmups = [row for row in phase_rows if row["warmup"]]
        assert len(warmups) == 2
        gc_index = events.index(("gc", phase["name"]))
        assert all(events.index(("capture", row["id"])) < gc_index for row in warmups)
        assert gc_index < events.index(("capture", first_measured["id"]))
    patch_roots = [name for kind, name in events if kind == "apply"]
    speculative_phases = [phase for phase in phases if phase["speculative"]]
    assert patch_roots == ["baseline-patches." + phase["name"] for phase in speculative_phases]
    assert len(set(patch_roots)) == len(speculative_phases)
    for phase in phases:
        if not phase["speculative"]:
            target_first = next(row for row in frozen["schedule"] if row["phase"] == phase["name"])
            target_index = events.index(("capture", target_first["id"]))
            previous_specs = [p for p in phases[: phases.index(phase)] if p["speculative"]]
            for previous in previous_specs:
                assert (
                    events.index(("restore", "baseline-patches." + previous["name"])) < target_index
                )


@pytest.mark.parametrize("restore_failure", [False, True])
def test_v3_gc_failure_stops_server_restores_and_retains_partial_rows(
    monkeypatch, tmp_path, restore_failure
):
    m, frozen, order = lifecycle_fixture(monkeypatch, tmp_path, restore_failure=restore_failure)
    version = "counterbalanced-v3-B"
    frozen.update(m.version_metadata(version))
    frozen["schedule"] = m.schedule(version)
    primary = RuntimeError("CPU GC response failed")

    def fail(**kwargs):
        raise primary

    monkeypatch.setattr(m, "confirm_startup_gc", fail)
    output = tmp_path / "output"
    with pytest.raises(RuntimeError) as caught:
        m.run(frozen, output)
    assert caught.value is primary
    assert "stop" in order and "restore" in order
    rows = json.loads((output / "rows.json").read_text())
    assert len(rows) == 2 and all(row["warmup"] for row in rows)
    status = json.loads((output / "status.json").read_text())
    assert status["status"] == "failed"
    assert sum(value == "observed" for value in status["attempts"].values()) == 2
    assert "unattempted" in status["attempts"].values()
    assert not (output / "summary.json").exists()


@pytest.mark.parametrize("failure", ["descendant", "deadline", "primary"])
def test_final_idle_failure_prevents_success_and_preserves_primary(monkeypatch, tmp_path, failure):
    m, frozen, order = lifecycle_fixture(monkeypatch, tmp_path)
    version = "counterbalanced-v3-B"
    frozen.update(m.version_metadata(version))
    frozen["schedule"] = m.schedule(version)
    monkeypatch.setattr(m, "confirm_startup_gc", lambda **kw: {"gc_endpoint_accepted": True})
    primary = RuntimeError("CPU request primary")
    if failure == "primary":
        monkeypatch.setattr(m, "capture", lambda *a, **k: (_ for _ in ()).throw(primary))
    idle_error = (
        TimeoutError("shared deadline exhausted")
        if failure == "deadline"
        else RuntimeError("GPU compute processes remain after 10 seconds: descendant")
    )
    calls = []

    def idle(deadline, destination=None):
        calls.append(destination.name)
        if destination.name == "gpu-idle-final.json":
            assert "restore" in order and "stop" in order
            m.write(destination, {"idle_verified": False, "error": repr(idle_error)})
            raise idle_error
        m.write(destination, {"idle_verified": True})

    monkeypatch.setattr(m, "require_idle_gpu", idle)
    output = tmp_path / "output"
    with pytest.raises((RuntimeError, TimeoutError)) as caught:
        m.run(frozen, output)
    assert caught.value is (primary if failure == "primary" else idle_error)
    assert calls[-1] == "gpu-idle-final.json"
    assert json.loads((output / "status.json").read_text())["status"] == "failed"
    assert not (output / "summary.json").exists()
    if failure != "primary":
        assert len(json.loads((output / "rows.json").read_text())) == 30


def test_final_idle_success_follows_stop_and_restoration_with_lifecycle_evidence(
    monkeypatch, tmp_path
):
    m, frozen, order = lifecycle_fixture(monkeypatch, tmp_path)
    version = "counterbalanced-v3-B"
    frozen.update(m.version_metadata(version))
    frozen["schedule"] = m.schedule(version)
    monkeypatch.setattr(m, "confirm_startup_gc", lambda **kw: {"gc_endpoint_accepted": True})

    def idle(deadline, destination=None):
        if destination.name == "gpu-idle-final.json":
            assert order.count("stop") == 3 and order.count("restore") >= 3
        m.write(destination, {"idle_verified": True, "queries": [{"stdout": ""}]})

    monkeypatch.setattr(m, "require_idle_gpu", idle)
    output = tmp_path / "output"
    result = m.run(frozen, output)
    assert result["status"] == "measurement_collection_complete"
    for phase in m.execution_phases(version):
        lifecycle = json.loads((output / phase["name"] / "process-lifecycle.json").read_text())
        assert lifecycle["pid"] == lifecycle["process_group_id"] == 12345
        assert lifecycle["leader_returncode"] == 0
        assert lifecycle["start_monotonic"] <= lifecycle["spawned_monotonic"]
        assert lifecycle["spawned_monotonic"] <= lifecycle["ready_monotonic"]
        assert lifecycle["ready_monotonic"] <= lifecycle["stop_started_monotonic"]
        assert lifecycle["stop_started_monotonic"] <= lifecycle["stop_end_monotonic"]
    assert json.loads((output / "gpu-idle-final.json").read_text())["idle_verified"] is True


@pytest.mark.parametrize("mode", ["released", "descendant", "deadline"])
def test_actual_idle_query_archives_raw_bounds_and_failure(monkeypatch, tmp_path, mode):
    m = module()
    clock = [1000.0]
    monkeypatch.setattr(m.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(m.time, "sleep", lambda duration: clock.__setitem__(0, clock[0] + duration))
    from types import SimpleNamespace

    def query(command, **kwargs):
        assert command == [
            "nvidia-smi",
            "--query-compute-apps=pid",
            "--format=csv,noheader,nounits",
        ]
        assert 0 < kwargs["timeout"] <= 5
        stdout = "4242\n" if mode != "released" or clock[0] < 1001.0 else ""
        return SimpleNamespace(stdout=stdout, stderr="", returncode=0)

    monkeypatch.setattr(m.subprocess, "run", query)
    path = tmp_path / "gpu-idle.json"
    deadline = 1002.0 if mode == "deadline" else 1600.0
    if mode == "released":
        m.require_idle_gpu(deadline, path)
    else:
        with pytest.raises(TimeoutError if mode == "deadline" else RuntimeError):
            m.require_idle_gpu(deadline, path)
    record = json.loads(path.read_text())
    assert record["idle_verified"] is (mode == "released")
    assert record["queries"][0]["stdout"] == "4242\n"
    assert all(row["start_monotonic"] <= row["end_monotonic"] for row in record["queries"])
    if mode == "released":
        assert record["queries"][-1]["stdout"] == ""
    else:
        assert "error_type" in record

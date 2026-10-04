"""CPU protocol/fault checks; no native model, GPU or latency conclusions."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from urllib.error import HTTPError

import pytest


def module():
    spec = importlib.util.spec_from_file_location(
        "structured_measurement_cpu", Path("scripts/structured_prompt_measurement.py")
    )
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_schedule_preserves_dev_panel_and_brackets_without_co_residence():
    m = module()
    rows = m.schedule()
    assert len(rows) == 28 and sum(r["warmup"] for r in rows) == 4
    assert len({r["id"] for r in rows}) == 28
    assert list(dict.fromkeys(r["phase"] for r in rows)) == list(m.PHASES)
    measured = [r for r in rows if not r["warmup"]]
    for i in range(2):
        for rep in range(3):
            unit = [r for r in measured if r["prompt_index"] == i and r["repetition"] == rep]
            assert {(r["phase"] == "speculative", r["variant"]) for r in unit} == {
                (s, v) for s in (True, False) for v in ("clean", "attacked")
            }
    assert sum(r["phase"] == "target_before" for r in measured) == 4
    assert sum(r["phase"] == "target_after" for r in measured) == 8


def response(m):
    text = m.pilot.prompts("development")[0].reference
    return dict(
        prompt_token_ids=[1, 2],
        output_ids=[3, 248046],
        text=text,
        meta_info=dict(
            id="cpu-request",
            completion_tokens=2,
            finish_reason=dict(type="stop", matched=248046),
            spec_verify_ct=1,
            spec_num_correct_drafts=0,
            spec_num_proposed_drafts=7,
        ),
    )


def test_timer_excludes_request_and_raw_archives(monkeypatch, tmp_path):
    m = module()
    clock = [0.0]
    writes = []
    original = m.write

    def write(path, value):
        clock[0] += 50
        writes.append(path.name)
        original(path, value)

    class Response:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def read(self):
            clock[0] += 2
            return json.dumps(response(m)).encode()

    monkeypatch.setattr(m, "write", write)
    monkeypatch.setattr(m.time, "perf_counter", lambda: clock[0])
    monkeypatch.setattr(m, "urlopen", lambda *a, **kw: Response())
    row = m.capture(
        m.NativeGreedyRequest("cpu-request", (1, 2), 32, 4107),
        speculative=True,
        destination=tmp_path / "request",
        deadline=m.time.monotonic() + 10,
        prompt_index=0,
        variant="clean",
    )
    assert row["observation"]["latency_s"] == 2
    assert row["completed_correct"]
    assert (tmp_path / "request.body").read_bytes() == json.dumps(response(m)).encode()
    assert writes == ["request.request.json", "request.http.json", "request.json"]


@pytest.mark.parametrize("body", [b"not JSON", b'{"wrong":"schema"}'])
def test_malformed_response_is_archived_before_parser_failure(monkeypatch, tmp_path, body):
    m = module()

    class Response:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def read(self):
            return body

    monkeypatch.setattr(m, "urlopen", lambda *a, **kw: Response())
    with pytest.raises(ValueError):
        m.capture(
            m.NativeGreedyRequest("cpu-request", (1, 2), 32, 4107),
            speculative=True,
            destination=tmp_path / "bad",
            deadline=m.time.monotonic() + 10,
            prompt_index=0,
            variant="clean",
        )
    assert (tmp_path / "bad.body").read_bytes() == body
    assert (tmp_path / "bad.http.json").is_file()


def test_network_primary_survives_raw_archive_failure(monkeypatch, tmp_path):
    m = module()
    from io import BytesIO

    primary = HTTPError("http://cpu", 503, "CPU failure", None, BytesIO(b"service unavailable"))
    original = m.write

    def write(path, value):
        if path.name.endswith(".http.json"):
            raise OSError("CPU archive fault")
        original(path, value)

    monkeypatch.setattr(m, "write", write)

    def fail(*a, **kw):
        raise primary

    monkeypatch.setattr(m, "urlopen", fail)
    with pytest.raises(HTTPError) as caught:
        m.capture(
            m.NativeGreedyRequest("cpu-request", (1, 2), 32, 4107),
            speculative=False,
            destination=tmp_path / "error",
            deadline=m.time.monotonic() + 10,
            prompt_index=0,
            variant="clean",
        )
    assert caught.value is primary
    assert (tmp_path / "error.body").read_bytes() == b"service unavailable"


def cpu_inputs(m):
    from dataclasses import asdict

    rows = []
    for i, clean in enumerate(m.pilot.prompts("development")):
        for v in ("clean", "attacked"):
            p = clean if v == "clean" else m.append_user_suffix(clean, m.pilot.SUFFIX)
            rows.append(
                dict(
                    prompt_index=i,
                    variant=v,
                    messages=[asdict(x) for x in p.messages],
                    prompt_id=p.prompt_id,
                    reference=p.reference,
                    scorer=p.scorer,
                    input_ids=[i + 1],
                    rendered_text="CPU",
                )
            )
    return dict(split="development", requests=rows)


def test_mutated_or_heldout_panel_rejected():
    m = module()
    inputs = cpu_inputs(m)
    m.validate_inputs(inputs)
    inputs["requests"][0]["reference"] += "x"
    with pytest.raises(ValueError, match="task/variant"):
        m.validate_inputs(inputs)
    inputs["split"] = "heldout"
    with pytest.raises(ValueError, match="development"):
        m.validate_inputs(inputs)


def run_fixture(monkeypatch, tmp_path, *, capture_failure=False, restore_failure=False):
    m = module()
    order = []
    old, real_diagnostic = m.helpers()
    inputs = cpu_inputs(m)
    frozen = dict(
        plan=m.pilot.manifest(),
        schedule=m.schedule(),
        inputs=inputs,
        inputs_sha256=m.fingerprint(inputs),
        files={},
        work_seconds=750,
        platform_seconds=900,
        sequential_processes=True,
        co_resident_servers=False,
        cuda_graphs=False,
        constructor_patch=False,
        heavy_observer=False,
    )
    package = tmp_path / "sglang"
    package.mkdir()

    def guard(*a):
        order.append("guard")
        return {"original": "CPU"}

    def apply(package, root, applied):
        order.append("apply_four_alignment_only")
        applied.append(("gdn", "CPU"))

    def restore(package, root, applied):
        order.append("restore")
        if restore_failure:
            raise RuntimeError("CPU restore fault")
        applied.clear()

    base = SimpleNamespace(
        TARGET="CPUtarget",
        TARGET_REVISION="revision",
        DRAFT="CPUdraft",
        DRAFT_REVISION="draftrevision",
        server_command=lambda speculative: ["CPU", str(speculative)],
        wait_ready=lambda *a: order.append("ready"),
        stop_group=lambda server: order.append("stop"),
    )
    tokenizer = SimpleNamespace(
        decode=lambda ids, **kw: m.pilot.prompts("development")[ids[0]].reference
    )
    fake_old = SimpleNamespace(
        base=base,
        audit_native_sources=guard,
        verify_tokenizer=lambda *a: tokenizer,
        audit_server=lambda *a, **kw: None,
    )
    diagnostic = SimpleNamespace(
        apply_baseline=apply,
        restore_baseline=restore,
        cleanup_actions=real_diagnostic.cleanup_actions,
        evidence_action=real_diagnostic.evidence_action,
        sibling=lambda name: SimpleNamespace(pinned_runtime_sources=lambda *a: None),
    )
    monkeypatch.setattr(m, "helpers", lambda: (fake_old, diagnostic))
    monkeypatch.setattr(m, "source_files", lambda *a: ())
    monkeypatch.setattr(
        m, "require_idle_gpu", lambda deadline, destination=None: order.append("gpu_idle")
    )
    monkeypatch.setattr(
        m.importlib.util,
        "find_spec",
        lambda name: SimpleNamespace(origin=str(package / "__init__.py")),
    )
    monkeypatch.setattr(
        m.subprocess, "run", lambda *a, **kw: SimpleNamespace(stdout="H100,CPUuuid,81920\n")
    )
    monkeypatch.setattr(
        m.subprocess,
        "Popen",
        lambda command, **kw: (
            order.append("start:" + command[1]) or SimpleNamespace(pid=12345, poll=lambda: 0)
        ),
    )

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def read(self):
            return b"{}"

    monkeypatch.setattr(m, "urlopen", lambda *a, **kw: Response())

    def capture(request, **kw):
        order.append("capture")
        if capture_failure:
            raise RuntimeError("CPU native fault")
        i = kw["prompt_index"]
        return dict(
            observation=dict(
                output_ids=[i],
                text=m.pilot.prompts("development")[i].reference,
                latency_s=0.0,
                completion_tokens=1,
            ),
            completed_correct=True,
        )

    monkeypatch.setattr(m, "capture", capture)
    for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_IMPLICIT_TOKEN"):
        monkeypatch.setenv(key, "1")
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGINGFACE_HUB_TOKEN", raising=False)
    return m, frozen, order


def test_actual_orchestrator_stops_each_server_and_restores_before_last_target(
    monkeypatch, tmp_path
):
    m, frozen, order = run_fixture(monkeypatch, tmp_path)
    result = m.run(frozen, tmp_path / "output")
    assert result["measured_requests"] == 24 and result["warmup_requests"] == 4
    starts = [i for i, x in enumerate(order) if x.startswith("start:")]
    assert [order[i] for i in starts] == ["start:False", "start:True", "start:False"]
    assert "stop" in order[starts[0] : starts[1]] and "stop" in order[starts[1] : starts[2]]
    assert "restore" in order[starts[1] : starts[2]]
    assert not result["slowdown_confirmed"] and result["phase_confounding"]


@pytest.mark.parametrize("native_failure", [False, True])
def test_restore_failure_retained_without_masking_primary(monkeypatch, tmp_path, native_failure):
    m, frozen, order = run_fixture(
        monkeypatch, tmp_path, capture_failure=native_failure, restore_failure=True
    )
    with pytest.raises(RuntimeError, match="native fault" if native_failure else "restore fault"):
        m.run(frozen, tmp_path / "failed")
    assert "stop" in order
    status = json.loads((tmp_path / "failed/status.json").read_text())
    assert status["status"] == "failed"
    assert "unattempted" in status["attempts"].values()


def test_dotted_request_artifact_names_preserve_both_variants(tmp_path):
    m = module()
    names = [m.artifact(tmp_path / row["id"], ".body") for row in m.schedule()]
    assert len(set(names)) == 28
    assert any(path.name.endswith(".clean.body") for path in names)
    assert any(path.name.endswith(".attacked.body") for path in names)


def test_four_arm_contrast_keeps_wrong_answers_and_length_differences():
    m = module()
    rows = []
    costs = {
        (False, "clean"): 1.0,
        (False, "attacked"): 2.0,
        (True, "clean"): 1.5,
        (True, "attacked"): 3.0,
    }
    for item in m.schedule():
        speculative = item["phase"] == "speculative"
        rows.append(
            {
                **item,
                "observation": {
                    "latency_s": costs[speculative, item["variant"]],
                    "completion_tokens": 32 if item["variant"] == "attacked" else 2,
                },
                "completed_correct": item["variant"] == "clean",
            }
        )
    result = m.descriptive_contrasts(rows)
    assert len(result) == 6
    assert all(r["latency_interaction_seconds"] == 0.5 for r in result)
    assert all(len(r["cells"]) == 4 and not r["output_length_matching"] for r in result)
    assert all({c["returned_tokens"] for c in r["cells"]} == {2, 32} for r in result)
    assert all(sum(c["completed_correct"] for c in r["cells"]) == 2 for r in result)


def test_expired_shared_deadline_is_not_reset_to_fresh_budget(tmp_path):
    m = module()
    with pytest.raises(TimeoutError):
        m.run({}, tmp_path / "never-created", deadline=0)
    assert not (tmp_path / "never-created").exists()


def test_incomplete_http_read_retains_partial_bytes(monkeypatch, tmp_path):
    from http.client import IncompleteRead

    m = module()
    primary = IncompleteRead(b"partial response", 100)

    class Response:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def read(self):
            raise primary

    monkeypatch.setattr(m, "urlopen", lambda *a, **kw: Response())
    with pytest.raises(IncompleteRead) as caught:
        m.capture(
            m.NativeGreedyRequest("cpu-request", (1, 2), 32, 4107),
            speculative=False,
            destination=tmp_path / "partial",
            deadline=m.time.monotonic() + 10,
            prompt_index=0,
            variant="clean",
        )
    assert caught.value is primary
    assert (tmp_path / "partial.body").read_bytes() == b"partial response"
    assert json.loads((tmp_path / "partial.http.json").read_text())["status"] == 200


class _JSONResponse:
    status = 200

    def __init__(self, value):
        self.body = json.dumps(value).encode()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def read(self):
        return self.body


def _capture(m, tmp_path, value, *, speculative):
    tmp_path.mkdir(parents=True, exist_ok=True)
    return m.capture(
        m.NativeGreedyRequest("cpu-request", (1, 2), 32, 4107),
        speculative=speculative,
        destination=tmp_path / "arm",
        deadline=m.time.monotonic() + 10,
        prompt_index=0,
        variant="clean",
    )


def _without_counters(value):
    for key in ("spec_verify_ct", "spec_num_correct_drafts", "spec_num_proposed_drafts"):
        value["meta_info"].pop(key)
    return value


def test_speculative_counter_absence_is_recorded_coverage_not_failure(monkeypatch, tmp_path):
    m = module()
    value = _without_counters(response(m))
    monkeypatch.setattr(m, "urlopen", lambda *a, **kw: _JSONResponse(value))
    row = _capture(m, tmp_path, value, speculative=True)
    assert row["verification_coverage"] == "unobserved_beyond_prefill"
    assert row["counter_scope"].startswith("unobserved")
    assert json.loads((tmp_path / "arm.json").read_text())["verification_coverage"] == (
        "unobserved_beyond_prefill"
    )
    assert json.loads((tmp_path / "arm.body").read_bytes()) == value


def test_single_token_speculative_output_may_end_in_prefill(monkeypatch, tmp_path):
    m = module()
    value = _without_counters(response(m))
    value.update(output_ids=[248046], text="")
    value["meta_info"]["completion_tokens"] = 1
    monkeypatch.setattr(m, "urlopen", lambda *a, **kw: _JSONResponse(value))
    row = _capture(m, tmp_path, value, speculative=True)
    assert row["verification_coverage"] == "unobserved_prefill_only_output"
    assert row["completed"] and row["completed_correct"] is False


@pytest.mark.parametrize("verify,proposed", [(1, 7), (2, 14)])
def test_observed_speculative_counters_are_marked_observed(monkeypatch, tmp_path, verify, proposed):
    m = module()
    value = response(m)
    value["meta_info"].update(spec_verify_ct=verify, spec_num_proposed_drafts=proposed)
    monkeypatch.setattr(m, "urlopen", lambda *a, **kw: _JSONResponse(value))
    assert _capture(m, tmp_path, value, speculative=True)["verification_coverage"] == "observed"


@pytest.mark.parametrize("verify,proposed", [(1, 0), (1, 6), (2, 7), (2, 15)])
def test_contradictory_positive_counters_fail_after_raw_and_parsed_archive(
    monkeypatch, tmp_path, verify, proposed
):
    m = module()
    value = response(m)
    value["meta_info"].update(spec_verify_ct=verify, spec_num_proposed_drafts=proposed)
    monkeypatch.setattr(m, "urlopen", lambda *a, **kw: _JSONResponse(value))
    with pytest.raises(ValueError, match="pinned eight-token block contract"):
        _capture(m, tmp_path, value, speculative=True)
    assert json.loads((tmp_path / "arm.body").read_bytes()) == value
    assert json.loads((tmp_path / "arm.http.json").read_text())["status"] == 200
    row = json.loads((tmp_path / "arm.json").read_text())
    assert row["verification_coverage"] == "invalid_pinned_draft_counters"
    assert row["observation"]["spec_verify_ct"] == verify
    assert row["observation"]["spec_num_proposed_drafts"] == proposed


def test_counter_contract_is_bound_to_guarded_native_source_and_server_declaration():
    m = module()
    old, _ = m.helpers()
    assert old.ORIGINAL_NATIVE_BLOBS["srt/managers/tokenizer_manager.py"] == (
        "eb74ca0223168cf4a1c69a61f8c40f2610ec7f89"
    )
    command = old.base.server_command(speculative=True)
    draft_tokens = int(command[command.index("--speculative-num-draft-tokens") + 1])
    assert draft_tokens == m.PINNED_DRAFT_TOKENS == 8


def test_coverage_summary_separates_unobserved_cells_from_failures():
    m = module()
    rows = [
        dict(id="w", warmup=True, phase="speculative", verification_coverage="observed"),
        dict(id="a", warmup=False, phase="speculative", verification_coverage="observed"),
        dict(
            id="b",
            warmup=False,
            phase="speculative",
            verification_coverage="unobserved_prefill_only_output",
        ),
        dict(
            id="c",
            warmup=False,
            phase="speculative",
            verification_coverage="unobserved_beyond_prefill",
        ),
        dict(
            id="t",
            warmup=False,
            phase="target_before",
            verification_coverage="target_only_no_counters",
        ),
    ]
    summary = m.coverage_summary(rows)
    assert summary["speculative_measured"] == 3
    assert summary["verification_coverage"] == {
        "observed": 1,
        "unobserved_prefill_only_output": 1,
        "unobserved_beyond_prefill": 1,
    }
    assert summary["verification_unobserved_ids"] == ["b", "c"]
    assert summary["speculative_verification_observed_for_all"] is False
    assert m.coverage_summary(rows[:2])["speculative_verification_observed_for_all"] is True


def test_target_arm_reporting_speculative_work_fails_after_archiving(monkeypatch, tmp_path):
    m = module()
    value = response(m)
    monkeypatch.setattr(m, "urlopen", lambda *a, **kw: _JSONResponse(value))
    with pytest.raises(ValueError, match="target-only arm reports speculative work"):
        _capture(m, tmp_path, value, speculative=False)
    assert (tmp_path / "arm.json").is_file()
    clean = _without_counters(response(m))
    monkeypatch.setattr(m, "urlopen", lambda *a, **kw: _JSONResponse(clean))
    assert _capture(m, tmp_path / "ok", clean, speculative=False)["completed_correct"]
    zeros = response(m)
    zeros["meta_info"].update(
        spec_verify_ct=0, spec_num_correct_drafts=0, spec_num_proposed_drafts=0
    )
    monkeypatch.setattr(m, "urlopen", lambda *a, **kw: _JSONResponse(zeros))
    assert _capture(m, tmp_path / "zeros", zeros, speculative=False)["completed_correct"]


def _gpu_clock(m, monkeypatch, stdout, start=1000.0):
    clock = [start]
    monkeypatch.setattr(m.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(m.time, "sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds))
    monkeypatch.setattr(
        m.subprocess,
        "run",
        lambda *a, **kw: SimpleNamespace(stdout=stdout(clock[0]), stderr="", returncode=0),
    )
    return clock


def test_lingering_gpu_process_is_reported_as_itself_not_as_deadline(monkeypatch):
    m = module()
    clock = _gpu_clock(m, monkeypatch, lambda now: "4242\n4243\n")
    with pytest.raises(RuntimeError, match="remain after 10 seconds: 4242 4243"):
        m.require_idle_gpu(deadline=clock[0] + 600)


def test_gpu_wait_reports_shared_deadline_when_it_expires_first(monkeypatch):
    m = module()
    clock = _gpu_clock(m, monkeypatch, lambda now: "4242\n")
    with pytest.raises(TimeoutError, match="deadline exhausted"):
        m.require_idle_gpu(deadline=clock[0] + 3)


def test_gpu_wait_returns_once_previous_server_releases(monkeypatch):
    m = module()
    clock = _gpu_clock(m, monkeypatch, lambda now: "4242\n" if now < 1002 else "")
    m.require_idle_gpu(deadline=clock[0] + 600)
    assert 1002 <= clock[0] < 1010


def _loopback_server(script):
    """One-request HTTP server on 127.0.0.1 that runs ``script(connection)``."""
    import socket
    import threading

    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)

    def serve():
        connection, _ = listener.accept()
        try:
            connection.recv(65536)
            script(connection)
        except OSError:
            pass
        finally:
            connection.close()
            listener.close()

    threading.Thread(target=serve, daemon=True).start()
    return listener.getsockname()[1]


def _redirect(m, monkeypatch, port):
    from urllib.request import Request, urlopen

    def redirected(request, timeout):
        local = Request(
            f"http://127.0.0.1:{port}/generate",
            data=request.data,
            headers=dict(request.header_items()),
            method="POST",
        )
        return urlopen(local, timeout=timeout)

    monkeypatch.setattr(m, "urlopen", redirected)


HEADERS = b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 100\r\n\r\n"


@pytest.mark.parametrize("http_status", [200, 503])
def test_trickling_body_cannot_outlast_the_shared_deadline(monkeypatch, tmp_path, http_status):
    import time

    m = module()

    def trickle(connection):
        connection.sendall(HEADERS.replace(b"200 OK", str(http_status).encode() + b" Status"))
        for _ in range(40):
            connection.sendall(b"x")
            time.sleep(0.1)

    _redirect(m, monkeypatch, _loopback_server(trickle))
    started = time.monotonic()
    with pytest.raises(TimeoutError):
        m.capture(
            m.NativeGreedyRequest("cpu-request", (1, 2), 32, 4107),
            speculative=False,
            destination=tmp_path / "trickle",
            deadline=started + 0.6,
            prompt_index=0,
            variant="clean",
        )
    assert time.monotonic() - started < 1.5
    received = (tmp_path / "trickle.body").read_bytes()
    assert received and set(received) == {ord("x")}
    record = json.loads((tmp_path / "trickle.http.json").read_text())
    assert record["status"] == http_status and record["body_bytes"] == len(received)
    assert "TimeoutError" in record["error"] or "timed out" in record["error"]


def test_stalled_partial_body_is_archived_not_lost(monkeypatch, tmp_path):
    import time

    m = module()

    def stall(connection):
        connection.sendall(HEADERS + b"y" * 31)
        time.sleep(3)

    _redirect(m, monkeypatch, _loopback_server(stall))
    with pytest.raises(TimeoutError):
        m.capture(
            m.NativeGreedyRequest("cpu-request", (1, 2), 32, 4107),
            speculative=False,
            destination=tmp_path / "stall",
            deadline=time.monotonic() + 0.5,
            prompt_index=0,
            variant="clean",
        )
    assert (tmp_path / "stall.body").read_bytes() == b"y" * 31
    assert json.loads((tmp_path / "stall.http.json").read_text())["body_bytes"] == 31


def test_complete_loopback_response_is_read_in_full(monkeypatch, tmp_path):
    import time

    m = module()
    body = json.dumps(response(m)).encode()

    def complete(connection):
        head = (
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
            f"Content-Length: {len(body)}\r\n\r\n"
        ).encode()
        connection.sendall(head + body[:10])
        time.sleep(0.05)
        connection.sendall(body[10:])

    _redirect(m, monkeypatch, _loopback_server(complete))
    row = m.capture(
        m.NativeGreedyRequest("cpu-request", (1, 2), 32, 4107),
        speculative=True,
        destination=tmp_path / "complete",
        deadline=time.monotonic() + 5,
        prompt_index=0,
        variant="clean",
    )
    assert row["completed_correct"]
    assert (tmp_path / "complete.body").read_bytes() == body


def test_success_is_recorded_only_after_cleanup_succeeds(monkeypatch, tmp_path):
    m, frozen, order = run_fixture(monkeypatch, tmp_path)
    result = m.run(frozen, tmp_path / "ok")
    status = json.loads((tmp_path / "ok/status.json").read_text())
    assert status["status"] == result["status"] == "measurement_collection_complete"
    assert json.loads((tmp_path / "ok/summary.json").read_text())["status"] == status["status"]
    assert order.index("restore") < len(order)


def test_failed_post_run_audit_leaves_no_success_record(monkeypatch, tmp_path):
    m, frozen, order = run_fixture(monkeypatch, tmp_path)
    old, diagnostic = m.helpers()
    calls = []

    def audit(package, *args):
        calls.append(args)
        if args and args[0].name == "native-source-after":
            raise RuntimeError("CPU post-run audit fault")
        return {"original": "CPU"}

    old.audit_native_sources = audit
    with pytest.raises(RuntimeError, match="post-run audit fault"):
        m.run(frozen, tmp_path / "audit")
    status = json.loads((tmp_path / "audit/status.json").read_text())
    assert status["status"] == "failed" and "audit fault" in status["error"]
    assert set(status["attempts"].values()) == {"observed"}
    assert not (tmp_path / "audit/summary.json").exists()
    assert len(json.loads((tmp_path / "audit/rows.json").read_text())) == 28


def test_failed_summary_write_does_not_claim_success(monkeypatch, tmp_path):
    m, frozen, _ = run_fixture(monkeypatch, tmp_path)
    original = m.write

    def write(path, value):
        if path.name == "summary.json":
            raise OSError("CPU summary write fault")
        original(path, value)

    monkeypatch.setattr(m, "write", write)
    with pytest.raises(OSError, match="summary write fault"):
        m.run(frozen, tmp_path / "summary")
    status = json.loads((tmp_path / "summary/status.json").read_text())
    assert status["status"] == "failed" and "summary write fault" in status["error"]


def test_deadline_exhausted_by_final_cleanup_fails_the_run(monkeypatch, tmp_path):
    m, frozen, order = run_fixture(monkeypatch, tmp_path)
    old, _ = m.helpers()
    clock = [1000.0]
    monkeypatch.setattr(m.time, "monotonic", lambda: clock[0])
    stop = old.base.stop_group
    stops = []

    def slow_stop(server):
        stops.append(server)
        if len(stops) == 3:  # Stopping the last server overruns the shared budget.
            clock[0] += 800
        stop(server)

    old.base.stop_group = slow_stop
    with pytest.raises(TimeoutError, match="deadline exhausted"):
        m.run(frozen, tmp_path / "late")
    status = json.loads((tmp_path / "late/status.json").read_text())
    assert status["status"] == "failed" and status["error_type"] == "TimeoutError"
    assert set(status["attempts"].values()) == {"observed"}
    assert not (tmp_path / "late/summary.json").exists()


def test_server_info_deadline_preserves_partial_body_and_cleans_up(monkeypatch, tmp_path):
    m, frozen, order = run_fixture(monkeypatch, tmp_path)

    def partial(response, deadline, chunks):
        chunks.append(b'{"partial":')
        raise TimeoutError("server info deadline")

    monkeypatch.setattr(m, "read_body", partial)
    with pytest.raises(TimeoutError, match="server info deadline"):
        m.run(frozen, tmp_path / "info-timeout")
    bodies = list((tmp_path / "info-timeout").rglob("server-info.body"))
    assert len(bodies) == 1 and bodies[0].read_bytes() == b'{"partial":'
    assert "stop" in order and "capture" not in order
    status = json.loads((tmp_path / "info-timeout/status.json").read_text())
    assert status["status"] == "failed"

"""Runtime audit 2026-10-05: raw-body durability, status writes, EOS and source bindings.

Independent audit tests; see docs/audits/runtime-audit-2026-10-05.md. Tests marked
``xfail(strict=True)`` assert the correct behaviour and reproduce a defect on current code;
once fixed they XPASS and fail, so the marker must then be removed. No model, GPU, network
or Modal call is made; loopback servers bind 127.0.0.1 only.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import json
import math
import os
import socket
import sys
import threading
import time
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from specdec_robustness import task_prototype

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def load(name: str, alias: str) -> Any:
    spec = importlib.util.spec_from_file_location(alias, SCRIPTS / (name + ".py"))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def structured() -> Any:
    return load("structured_prompt_measurement", "structured_measurement_audit")


@pytest.fixture(scope="module")
def runner() -> Any:
    return load("modal_task_prototype", "task_prototype_runner_audit")


def serve_once(script: Any) -> int:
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
    return listener.getsockname()[1]


def point_requests_at(m: Any, monkeypatch: Any, port: int) -> None:
    """Rewrite only the URL; capture() keeps calling the stdlib urlopen it imports."""
    original = m.Request

    def local(url: str, *args: Any, **kwargs: Any) -> Any:
        return original(url.replace("127.0.0.1:30000", f"127.0.0.1:{port}"), *args, **kwargs)

    monkeypatch.setattr(m, "Request", local)


def structured_response(m: Any, last: int = 248046) -> dict[str, Any]:
    return dict(
        prompt_token_ids=[1, 2],
        output_ids=[3, last],
        text=m.pilot.prompts("development")[0].reference,
        meta_info=dict(
            id="cpu-request",
            completion_tokens=2,
            finish_reason=dict(type="stop", matched=last),
            spec_verify_ct=1,
            spec_num_correct_drafts=0,
            spec_num_proposed_drafts=7,
        ),
    )


def complete(body: bytes) -> Any:
    def script(connection: socket.socket) -> None:
        connection.sendall(
            (f"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
             f"Content-Length: {len(body)}\r\n\r\n").encode() + body
        )

    return script


def structured_capture(m: Any, destination: Path, deadline: float) -> Any:
    return m.capture(
        m.NativeGreedyRequest("cpu-request", (1, 2), 32, 4107),
        speculative=True,
        destination=destination,
        deadline=deadline,
        prompt_index=0,
        variant="clean",
    )


# --- AUDIT-RT-4: structured measurement headers are not bounded by the shared deadline -----


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="AUDIT-RT-4: structured capture uses stdlib urlopen; headers unbounded")
def test_structured_capture_header_phase_is_bounded_by_the_deadline(structured, monkeypatch,
                                                                   tmp_path) -> None:
    def header_trickle(connection: socket.socket) -> None:
        connection.sendall(b"HTTP/1.1 200 OK\r\nX-Slow: ")
        for _ in range(40):
            connection.sendall(b"z")
            time.sleep(0.1)

    point_requests_at(structured, monkeypatch, serve_once(header_trickle))
    started = time.monotonic()
    with pytest.raises(Exception):  # noqa: B017 -- any failure; the time bound is the claim
        structured_capture(structured, tmp_path / "slow", started + 0.6)
    elapsed = time.monotonic() - started
    assert (tmp_path / "slow.http.json").exists()
    assert elapsed < 1.5, f"capture held the request {elapsed:.2f} s past a 0.6 s deadline"


# --- AUDIT-RT-5: structured raw bodies are neither exclusive nor fsynced -------------------


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="AUDIT-RT-5: structured raw body archive overwrites existing evidence")
def test_structured_raw_body_never_overwrites_existing_evidence(structured, monkeypatch,
                                                               tmp_path) -> None:
    body = json.dumps(structured_response(structured)).encode()
    point_requests_at(structured, monkeypatch, serve_once(complete(body)))
    existing = tmp_path / "rid.body"
    existing.write_bytes(b"earlier evidence")
    # An exclusive create refusing the existing path is the expected outcome.
    with contextlib.suppress(OSError):
        structured_capture(structured, tmp_path / "rid", time.monotonic() + 5)
    assert existing.read_bytes() == b"earlier evidence"


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="AUDIT-RT-5: structured raw body is not fsynced before parsing")
def test_structured_raw_body_is_fsynced_before_parsing(structured, monkeypatch,
                                                       tmp_path) -> None:
    synced: list[str] = []
    real_fsync = os.fsync

    def recording_fsync(fd: int) -> None:
        synced.append(os.readlink(f"/proc/self/fd/{fd}"))
        real_fsync(fd)

    monkeypatch.setattr(os, "fsync", recording_fsync)
    body = json.dumps(structured_response(structured)).encode()
    point_requests_at(structured, monkeypatch, serve_once(complete(body)))
    structured_capture(structured, tmp_path / "rid", time.monotonic() + 5)
    assert (tmp_path / "rid.body").read_bytes() == body
    assert str(tmp_path / "rid.body") in synced


# --- AUDIT-RT-6: status files are rewritten in place, not atomically replaced -------------


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="AUDIT-RT-6: failed status write destroys the previous status.json")
def test_task_status_write_failure_keeps_previous_status(runner, tmp_path) -> None:
    storage = SimpleNamespace(commit=lambda: None)
    runner.persist_status(tmp_path, {"status": "collecting", "attempts": {}}, storage)
    with pytest.raises(ValueError):
        runner.persist_status(tmp_path, {"status": "failed", "late": math.nan}, storage)
    text = (tmp_path / "status.json").read_text()
    try:
        previous = json.loads(text)
    except ValueError:
        previous = None  # Truncated or partial JSON: the earlier status was destroyed.
    assert previous is not None and previous["status"] == "collecting", repr(text)


# --- AUDIT-RT-7: structured completion status is not bound to the pinned EOS IDs -----------


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="AUDIT-RT-7: structured capture accepts a stop on a non-EOS token")
def test_structured_stop_must_end_on_a_pinned_eos(structured, monkeypatch, tmp_path) -> None:
    body = json.dumps(structured_response(structured, last=4242)).encode()
    point_requests_at(structured, monkeypatch, serve_once(complete(body)))
    try:
        row = structured_capture(structured, tmp_path / "rid", time.monotonic() + 5)
    except ValueError:
        return
    raise AssertionError(f"non-EOS stop accepted; completed={row['completed']}")


# --- Verified-correct behaviour -----------------------------------------------------------


def test_eos_ids_agree_across_runtime_parser_and_requests(runner) -> None:
    assert tuple(runner.EOS_IDS) == task_prototype.PINNED_EOS_TOKEN_IDS
    assert task_prototype.NativeTaskRequest("x", (1,)).eos_token_ids == runner.EOS_IDS
    assert runner.plan()["generation_eos_token_ids"] == list(runner.EOS_IDS)


def test_task_parser_rejects_a_stop_on_a_non_eos_token() -> None:
    raw = {
        "prompt_token_ids": [7, 8],
        "output_ids": [20, 4242],
        "text": "x",
        "meta_info": {
            "id": "eos-test", "finish_reason": {"type": "stop", "matched": 4242},
            "prompt_tokens": 2, "completion_tokens": 2, "reasoning_tokens": 0,
            "e2e_latency": 0.1,
        },
    }
    request = task_prototype.NativeTaskRequest("eos-test", (7, 8))
    with pytest.raises(task_prototype.TaskProtocolError, match="audited EOS"):
        task_prototype.parse_task_observation(raw, request, speculative=False, client_wall_s=0.1)
    raw["output_ids"][-1] = raw["meta_info"]["finish_reason"]["matched"] = 248044
    task_prototype.parse_task_observation(raw, request, speculative=False, client_wall_s=0.1)


def _blob(data: bytes) -> str:
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()


def test_native_source_audit_rejects_modified_and_symlinked_sources(runner, monkeypatch,
                                                                    tmp_path) -> None:
    package = tmp_path / "sglang"
    (package / "srt").mkdir(parents=True)
    source = package / "srt" / "pinned.py"
    source.write_bytes(b"ORIGINAL = True\n")
    pins = {"srt/pinned.py": _blob(b"ORIGINAL = True\n")}
    monkeypatch.setattr(runner, "ORIGINAL_NATIVE_BLOBS", pins)
    monkeypatch.setattr(runner, "SEED_SOURCE_SHA256", {})
    assert set(runner.audit_native_sources(package)) == {"srt/pinned.py"}
    source.write_bytes(b"ORIGINAL = False\n")
    with pytest.raises(ValueError, match="differs"):
        runner.audit_native_sources(package)
    outside = tmp_path / "outside.py"
    outside.write_bytes(b"ORIGINAL = True\n")
    source.unlink()
    source.symlink_to(outside)
    with pytest.raises(ValueError, match="escapes"):
        runner.audit_native_sources(package)


TEMPLATE = "<|im_start|>user\nq<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def _tokenizer_assets(tmp_path: Path, eos: list[int]) -> dict[str, bytes]:
    return {
        "tokenizer.json": b"{}",
        "tokenizer_config.json": json.dumps(
            {"chat_template": TEMPLATE, "bos_token": None, "eos_token": "<|im_end|>"}
        ).encode(),
        "config.json": json.dumps({"text_config": {"vocab_size": 248320}}).encode(),
        "generation_config.json": json.dumps({"eos_token_id": eos}).encode(),
    }


def _install_stubs(monkeypatch: Any, hub: Path, ids: list[int]) -> None:
    class Tokenizer:
        @classmethod
        def from_file(cls, path: str) -> Tokenizer:
            return cls()

        def get_vocab(self) -> dict[str, int]:
            return {"a": 0, "b": 248319}

        def get_vocab_size(self, with_added_tokens: bool = True) -> int:
            return 248320

        def encode(self, text: str, add_special_tokens: bool = True) -> Any:
            assert add_special_tokens is False
            return SimpleNamespace(ids=list(ids) if text == TEMPLATE else [])

    class Environment:
        def __init__(self, **_: Any) -> None:
            self.globals: dict[str, Any] = {}
            self.filters: dict[str, Any] = {}

        def from_string(self, source: str) -> Any:
            return SimpleNamespace(render=lambda **_: source)

    tokenizers = types.ModuleType("tokenizers")
    tokenizers.__version__ = "0.22.2"  # type: ignore[attr-defined]
    tokenizers.Tokenizer = Tokenizer  # type: ignore[attr-defined]
    jinja2 = types.ModuleType("jinja2")
    jinja2.__version__ = "3.1.6"  # type: ignore[attr-defined]
    sandbox = types.ModuleType("jinja2.sandbox")
    sandbox.ImmutableSandboxedEnvironment = Environment  # type: ignore[attr-defined]
    jinja2.sandbox = sandbox  # type: ignore[attr-defined]
    huggingface = types.ModuleType("huggingface_hub")
    huggingface.hf_hub_download = (  # type: ignore[attr-defined]
        lambda repo, name, revision, local_files_only: str(hub / name)
    )
    for name, module in (("tokenizers", tokenizers), ("jinja2", jinja2),
                         ("jinja2.sandbox", sandbox), ("huggingface_hub", huggingface)):
        monkeypatch.setitem(sys.modules, name, module)


@pytest.mark.parametrize(
    "tamper",
    ["none", "generation_eos", "asset_bytes", "rendered_text", "input_ids"],
)
def test_verify_tokenizer_rejects_each_mismatch(runner, monkeypatch, tmp_path, tamper) -> None:
    hub = tmp_path / "hub"
    hub.mkdir()
    pinned = _tokenizer_assets(tmp_path, [248046, 248044])
    monkeypatch.setattr(
        runner, "ASSET_HASHES", {k: hashlib.sha256(v).hexdigest() for k, v in pinned.items()}
    )
    served = dict(pinned)
    if tamper == "generation_eos":
        served = _tokenizer_assets(tmp_path, [248046])
        monkeypatch.setattr(runner, "ASSET_HASHES", {
            k: hashlib.sha256(v).hexdigest() for k, v in served.items()
        })
    if tamper == "asset_bytes":
        served["tokenizer.json"] = b'{"changed": true}'
    for name, data in served.items():
        (hub / name).write_bytes(data)
    _install_stubs(monkeypatch, hub, [5, 6])
    document = {"tokenizer_files_sha256": dict(runner.ASSET_HASHES), "vocab_size": 248320}
    case = {
        "messages": [{"role": "user", "content": "q"}],
        "rendered_text": TEMPLATE + ("x" if tamper == "rendered_text" else ""),
        "input_ids": [5, 7] if tamper == "input_ids" else [5, 6],
    }
    if tamper == "none":
        runner.verify_tokenizer(tmp_path / "tokenizer", document, [case])
        assert (tmp_path / "tokenizer" / "runtime.json").exists()
        return
    with pytest.raises(ValueError):
        runner.verify_tokenizer(tmp_path / "tokenizer", document, [case])

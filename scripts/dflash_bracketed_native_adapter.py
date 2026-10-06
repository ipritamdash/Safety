"""Native greedy lifecycle for the frozen 102-call bracket; no submission API.

Only four speculative alignment patches are installed. No tensor observer,
constructor change, selector override or forced output is installed. Response
counters establish finite serving coverage, not a buffer oracle or a law proof.
"""

from __future__ import annotations

import hashlib
import http.client
import importlib.util
import json
import os
import signal
import socket
import subprocess
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any

import dflash_bracketed_batch as batch
import dflash_phased_native_adapter as transport
import original_task_prototype as _prototype
import structured_prompt_measurement as measurement

from specdec_robustness.task_prototype import NativeTaskRequest

prototype: Any = _prototype

ROOT = Path(__file__).resolve().parents[1]
EXTRA_FILES = (
    "scripts/dflash_bracketed_native_adapter.py",
    "scripts/dflash_bracketed_batch.py",
    "scripts/dflash_suffix_tokenizer.py",
    "scripts/dflash_phased_native_adapter.py",
    "scripts/structured_prompt_measurement.py",
)


def remaining(deadline: float) -> float:
    return float(prototype.diagnostic.remaining(deadline))


def required_sources() -> set[str]:
    # Conservative complete Python closure, including lazily imported helpers.
    return (
        set(prototype.FILES)
        | set(EXTRA_FILES)
        | {str(p.relative_to(ROOT)) for p in (ROOT / "src").rglob("*.py")}
        | set(measurement.source_files(*measurement.helpers()))
    )


def environment() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("SPECDEC_")}
    if (
        not all(
            env.get(k) == "1"
            for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_IMPLICIT_TOKEN")
        )
        or env.get("HF_TOKEN")
        or env.get("HUGGINGFACE_HUB_TOKEN")
    ):
        raise ValueError("offline/no-token environment required")
    for path in (ROOT / "src/sitecustomize.py", ROOT / "scripts/sitecustomize.py"):
        if path.exists():
            raise ValueError("unexpected observer bootstrap")
    env.update(
        PYTHONPATH=str(ROOT / "src") + ":" + str(ROOT / "scripts"),
        PYTHONDONTWRITEBYTECODE="1",
        HF_TOKEN_PATH="/tmp/prototype-no-token",
        SGLANG_SIMULATE_ACC_LEN="-1",
        SGLANG_ENABLE_GRAPH_POOL_BORROW="0",
        SGLANG_TRACE_SAMPLER_E2E="0",
        SGLANG_SANITIZE_NAN_LOGITS="0",
        SGLANG_ENABLE_ASYNC_ASSERT="0",
        FLASHINFER_LOGLEVEL="0",
        MAX_JOBS="1",
    )
    return env


def read_body(response: Any, deadline: float, chunks: list[bytes]) -> None:
    while True:
        left = remaining(deadline)
        sock = getattr(getattr(getattr(response, "fp", None), "raw", None), "_sock", None)
        if sock is not None:
            sock.settimeout(left)
        chunk = response.read1(65536)
        if chunk:
            chunks.append(chunk)
        remaining(deadline)
        if sum(map(len, chunks)) > transport.MAX_BODY_BYTES:
            raise ValueError("native response exceeds16MiB")
        if not chunk:
            if getattr(response, "length", 0) not in (0, None):
                raise ValueError("native response incomplete")
            return


@contextmanager
def open_response(payload: dict[str, Any], deadline: float) -> Iterator[Any]:
    """Bound headers too: interrupt the owned socket at the absolute deadline.

    Native serving is fixed localhost HTTP. No inherited alarm/global socket
    monkeypatch is used. Watchdog setup/teardown is part of HTTP timing.
    """
    connection = http.client.HTTPConnection("127.0.0.1", 30000, timeout=remaining(deadline))
    timer: threading.Timer | None = None
    expired = threading.Event()
    primary: BaseException | None = None
    try:
        connection.connect()
        remaining(deadline)
        owned_socket = connection.sock
        if owned_socket is None:
            raise RuntimeError("HTTP connection has no owned socket")

        def interrupt() -> None:
            expired.set()
            with suppress(OSError):
                owned_socket.shutdown(socket.SHUT_RDWR)

        timer = threading.Timer(remaining(deadline), interrupt)
        timer.daemon = True
        timer.start()
        connection.request(
            "POST",
            "/generate",
            body=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        response = connection.getresponse()
        response_primary: BaseException | None = None
        try:
            yield response
        except BaseException as error:
            response_primary = error
            raise
        finally:
            prototype.diagnostic.evidence_action(response_primary, response.close)
        remaining(deadline)
    except BaseException as error:
        if expired.is_set():
            primary = TimeoutError("absolute native HTTP deadline exhausted")
            raise primary from error
        primary = error
        raise
    finally:
        if timer is not None:
            timer.cancel()
            timer.join()
        try:
            connection.close()
        except BaseException as secondary:
            if primary is None:
                raise
            transport.note(primary, "secondary HTTP connection close failure: " + repr(secondary))


class NativeSession:
    def __init__(self, owner: NativeLifecycle, phase: str, output: Path) -> None:
        self.owner, self.phase, self.output = owner, phase, output
        self.seen: set[str] = set()
        self.responses: list[dict[str, Any]] = []

    def generate(self, request: NativeTaskRequest, deadline: float) -> batch.HTTPResult:
        remaining(deadline)
        if self.owner.session is not self or self.owner.server is None:
            raise ValueError("request outside owned serving phase")
        rid = request.request_id
        expected = self.owner.requests.get(rid)
        if expected is None or expected["phase"] != self.phase or rid in self.seen:
            raise ValueError("unknown, duplicate or wrong-phase request")
        ids = self.owner.cases[expected["case_id"]]["input_ids"]
        canonical = NativeTaskRequest(rid, tuple(ids), protocol="target_greedy")
        if request != canonical:
            raise ValueError("frozen greedy payload differs")
        self.seen.add(rid)
        transport.exclusive_bytes(
            self.output / (rid + "-native-request.json"),
            json.dumps(request.payload(), allow_nan=False).encode(),
        )
        remaining(deadline)
        chunks: list[bytes] = []
        status: int | None = None
        primary: BaseException | None = None
        started = time.perf_counter()
        try:
            with open_response(request.payload(), deadline) as response:
                status = response.status
                read_body(response, deadline, chunks)
                remaining(deadline)
                if sum(map(len, chunks)) > transport.MAX_BODY_BYTES:
                    raise ValueError("native response exceeds16MiB")
        except BaseException as error:
            primary = error
            raise
        finally:
            elapsed = time.perf_counter() - started
            for action in (
                lambda: transport.exclusive_bytes(
                    self.output / (rid + "-native-response.body"), b"".join(chunks)
                ),
                lambda: prototype.diagnostic.write(
                    self.output / (rid + "-native-http.json"),
                    dict(
                        status=status,
                        client_wall_s=elapsed,
                        error=repr(primary) if primary else None,
                        timer_scope="HTTP only; archives/scoring excluded",
                    ),
                ),
            ):
                prototype.diagnostic.evidence_action(primary, action)
        if status != 200:
            raise ValueError("native HTTP status differs")
        result = batch.HTTPResult(status, b"".join(chunks), elapsed)
        observation = batch.parse_greedy_result(result, request, self.phase == "speculative")
        if (
            self.owner.tokenizer.decode(list(observation.output_ids), skip_special_tokens=True)
            != observation.text
        ):
            raise ValueError("native text/tokenizer mismatch")
        self.responses.append({"rid": rid, "meta_info": observation.raw_response["meta_info"]})
        remaining(deadline)
        return result


class NativeLifecycle:
    def __init__(self, *, inputs: bytes, source_pins: dict[str, str], output: Path) -> None:
        self.document = batch.preflight(inputs)
        if set(source_pins) != required_sources():
            raise ValueError("complete explicit native source closure required")
        self.source_pins, self.output = dict(source_pins), output
        output.mkdir(parents=True, exist_ok=False)
        self.requests = {r["id"]: r for r in self.document["development_execution"]["manifest"]}
        self.cases = {r["case_id"]: r for r in self.document["tokenizer"]["rendered_cases"]}
        self.package: Path | None = None
        self.tokenizer: Any = None
        self.before: Any = None
        self.server: Any = None
        self.log: Any = None
        self.session: NativeSession | None = None
        self.applied: list[tuple[str, str]] = []
        self.patch_root: Path | None = None
        self.idle_seq = 0
        self.prepared = False

    def prepare(self, deadline: float) -> None:
        remaining(deadline)
        if self.prepared:
            return
        environment()
        for name, expected in self.source_pins.items():
            remaining(deadline)
            path = Path(name)
            if path.is_absolute() or ".." in path.parts:
                raise ValueError("unsafe source pin")
            data = (ROOT / path).read_bytes()
            saved = self.output / "source" / path
            saved.parent.mkdir(parents=True, exist_ok=True)
            transport.exclusive_bytes(saved, data)
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError("native source differs: " + name)
        spec = importlib.util.find_spec("sglang")
        if spec is None or spec.origin is None:
            raise ValueError("pinned installed SGLang required")
        self.package = Path(spec.origin).parent
        hardware = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,uuid,memory.total", "--format=csv,noheader,nounits"],
            check=True,
            capture_output=True,
            text=True,
            timeout=min(10, remaining(deadline)),
        )
        prototype.diagnostic.write(
            self.output / "hardware.json",
            dict(stdout=hardware.stdout, stderr=hardware.stderr, returncode=hardware.returncode),
        )
        remaining(deadline)
        if len(hardware.stdout.strip().splitlines()) != 1 or "H100" not in hardware.stdout:
            raise ValueError("one actual H100 required")
        self.before = prototype.old.audit_native_sources(
            self.package, self.output / "native-before"
        )
        prototype.diagnostic.guard_simulation_source(self.package, self.output)
        prototype.diagnostic.sibling("original_acceptance_probe").runtime(
            __import__("torch"), self.output
        )
        prototype.diagnostic.sibling("selector_probability_probe").pinned_runtime_sources(
            self.output / "runtime-source"
        )
        token = self.document["tokenizer"]
        self.tokenizer = prototype.old.verify_tokenizer(
            self.output / "tokenizer",
            {"tokenizer_files_sha256": token["asset_sha256"], "vocab_size": 248320},
            token["rendered_cases"],
        )
        remaining(deadline)
        self.prepared = True

    def idle(self, deadline: float) -> None:
        owned = self.server is not None or self.session is not None or bool(self.applied)
        destination = self.output / f"idle-{self.idle_seq:04d}.json"
        self.idle_seq += 1
        measurement.require_idle_gpu(deadline, destination)
        if owned:
            raise RuntimeError("owned native phase not cleaned")

    def start(self, role: str, phase: str, deadline: float, output: Path) -> NativeSession:
        remaining(deadline)
        if phase not in batch.PHASES or role != (
            "speculative" if phase == "speculative" else "target"
        ):
            raise ValueError("frozen phase/role differs")
        if self.server is not None or self.session is not None or self.applied:
            raise RuntimeError("previous native phase still owned")
        self.prepare(deadline)
        if self.package is None:
            raise RuntimeError("native package unprepared")
        self.patch_root = self.output / ("patches-" + phase)
        if role == "speculative":
            prototype.diagnostic.apply_baseline(self.package, self.patch_root, self.applied)
        # DSpark and selector bytes are unaffected by the four alignment patches.
        command = prototype.old.base.server_command(speculative=role == "speculative")
        prototype.diagnostic.write(output / "native-command.json", command)
        remaining(deadline)
        self.log = (output / "native-server.log").open("xb")
        self.server = subprocess.Popen(
            command,
            stdout=self.log,
            stderr=subprocess.STDOUT,
            env=environment(),
            start_new_session=True,
        )
        prototype.diagnostic.write(
            output / "process-start.json",
            dict(
                pid=self.server.pid,
                process_group=self.server.pid,
                start_new_session=True,
                phase=phase,
                live_tensor_hook_observer=False,
                target_constructor_patch=False,
                verification="native greedy longest-match; q=None",
            ),
        )
        prototype.old.base.wait_ready(self.server, deadline)
        raw = transport.bounded_server_info("http://127.0.0.1:30000", output, deadline)
        info = json.loads(raw)
        prototype.old.audit_server(info.get("server_args", info), speculative=role == "speculative")
        self.session = NativeSession(self, phase, output)
        remaining(deadline)
        return self.session

    def confirm_gc(
        self, session: batch.Session, phase: str, deadline: float, output: Path
    ) -> dict[str, Any]:
        if session is not self.session or phase != self.session.phase:
            raise ValueError("GC outside owned ready phase")
        if len(self.session.seen) != 2 or any(
            not self.requests[r]["warmup"] for r in self.session.seen
        ):
            raise ValueError("GC requires both frozen warmups only")
        return measurement.confirm_startup_gc(
            destination=output / "startup-gc", deadline=deadline, ready=True
        )

    def stop(self, phase: str, session: batch.Session | None, deadline: float) -> None:
        errors: list[BaseException] = []
        server = self.server

        def stop_process() -> None:
            if server is None:
                return
            for sig in (signal.SIGTERM, signal.SIGKILL):
                try:
                    os.killpg(server.pid, sig)
                except ProcessLookupError:
                    break
                # Safety teardown still escalates after work expiry. It adds no
                # generation; the reserved platform window is deadline+150.
                try:
                    server.wait(timeout=max(0.0, min(5, deadline + 150 - time.monotonic())))
                except subprocess.TimeoutExpired:
                    continue
                try:
                    os.killpg(server.pid, 0)
                except ProcessLookupError:
                    break
            else:
                raise RuntimeError("owned process group remains after KILL")
            remaining(deadline)

        def restore() -> None:
            if self.package is not None:
                if self.applied:
                    if self.patch_root is None:
                        raise RuntimeError("missing restoration archive")
                    prototype.diagnostic.restore_baseline(
                        self.package, self.patch_root, self.applied
                    )
                after = prototype.old.audit_native_sources(
                    self.package, self.output / ("native-after-" + phase)
                )
                if after != self.before:
                    raise ValueError("native source restoration differs")

        actions: list[Callable[[], Any]] = [
            stop_process,
            restore,
            lambda: self.log.close() if self.log else None,
        ]
        for action in actions:
            try:
                action()
            except BaseException as error:
                errors.append(error)
        try:
            prototype.diagnostic.write(
                self.output / ("cleanup-" + phase + ".json"),
                dict(
                    pid=server.pid if server else None,
                    process_group=server.pid if server else None,
                    errors=[repr(e) for e in errors],
                    source_restored=not self.applied,
                ),
            )
        except BaseException as error:
            errors.append(error)
        if errors:
            for secondary in errors[1:]:
                transport.note(errors[0], "secondary cleanup failure: " + repr(secondary))
            raise errors[0]
        self.server = self.session = self.log = None
        self.idle(deadline)


def run(
    inputs: bytes,
    *,
    source_pins: dict[str, str],
    output: Path,
    deadline: float | None = None,
) -> dict[str, Any]:
    """Explicit execution entry; caller alone owns resource allocation/submission.

    The same absolute deadline covers source checks, CPU tokenizer preparation,
    all three starts, 102 HTTP calls, cleanup and final derived evidence.
    """
    import math

    import dflash_suffix_tokenizer as suffix_tokenizer

    if deadline is not None and not math.isfinite(deadline):
        raise ValueError("finite shared deadline required")
    deadline = min(time.monotonic() + 750, deadline if deadline is not None else math.inf)
    remaining(deadline)
    batch.preflight(inputs)
    if set(source_pins) != required_sources():
        raise ValueError("complete explicit native source closure required")
    output.mkdir(parents=True, exist_ok=False)
    primary: BaseException | None = None
    result: dict[str, Any] | None = None
    try:
        transport.exclusive_bytes(output / "proposal.json", inputs)
        for name, expected in source_pins.items():
            remaining(deadline)
            if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected:
                raise ValueError("submitted native source differs: " + name)
        prototype.diagnostic.write(output / "source-pins.json", source_pins)
        # Read-only assets; initialized before the first lifecycle/model start.
        counter = suffix_tokenizer.load()
        remaining(deadline)
        lifecycle = NativeLifecycle(
            inputs=inputs, source_pins=source_pins, output=output / "native"
        )
        result = batch.run(
            inputs, lifecycle, tokenizer=counter, output=output / "batch", deadline=deadline
        )
        remaining(deadline)
        terminal = json.loads((output / "batch/terminal-status.json").read_bytes())
        if (output / "batch/terminal-failure.json").exists():
            raise ValueError("authoritative bracket terminal failure marker exists")
        if terminal.get("status") != "development_collection_complete":
            raise ValueError("authoritative bracket terminal status is not complete")
    except BaseException as error:
        primary = error
        raise
    finally:
        prototype.diagnostic.evidence_action(
            primary,
            lambda: prototype.diagnostic.write(
                output / "status.json",
                dict(
                    status="failed" if primary else "development_collection_complete",
                    error=repr(primary) if primary else None,
                    inner_terminal="batch/terminal-status.json",
                    no_automatic_confirmation=True,
                ),
            ),
        )
        if primary is None:
            try:
                remaining(deadline)
            except BaseException as error:
                prototype.diagnostic.evidence_action(
                    error,
                    lambda error=error: transport.exclusive_bytes(
                        output / "terminal-failure.json",
                        json.dumps(dict(status="failed", error=repr(error))).encode(),
                    ),
                )
                raise
    if result is None:
        raise RuntimeError("missing bracket result")
    return result

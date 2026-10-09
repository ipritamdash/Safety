"""Owned sequential EAGLE3 lifecycle; explicit existing-cache execution only.

Unchanged baseline serving flags, no observer/patch, no automatic generation,
search, warmup or confirmation. The resolved server configuration disables native
startup warmup; the study driver supplies its own charged warmups. No launcher.
"""

from __future__ import annotations

import hashlib
import http.client
import importlib.metadata
import importlib.util
import json
import math
import os
import signal
import socket
import subprocess
import threading
import time
from collections.abc import Callable, Sequence
from contextlib import suppress
from functools import partial
from pathlib import Path
from typing import Any

import eagle3_baseline_runner as _baseline
import eagle3_search_adapter as adapter
from native_evidence_io import Log, inherit
from native_evidence_io import command as budget_command

from specdec_robustness.engines.sglang_native import NativeGreedyRequest
from specdec_robustness.eval.datasets import Prompt

baseline: Any = _baseline
ROOT = Path(__file__).resolve().parents[1]


def group_member_states(pgid: int) -> tuple[list[int], list[int]]:
    """Use the same fail-closed owned-group inspection as construction cleanup."""
    return _baseline.group_member_states(pgid, Path("/proc"))


def remaining(deadline: float) -> float:
    left = deadline - time.monotonic()
    if left <= 0:
        raise TimeoutError("EAGLE3 shared work deadline exhausted")
    return left


def required_sources() -> set[str]:
    names = {
        "scripts/eagle3_search_lifecycle.py",
        "scripts/native_evidence_io.py",
        "scripts/native_evidence_budget.py",
        "scripts/eagle3_search_adapter.py",
        "scripts/eagle3_baseline_runner.py",
        "scripts/eagle3_preflight.py",
        "configs/eagle3/baseline_preparation.json",
        "configs/eagle3/engine_sources.json",
    }
    for folder, pattern in (
        ("src", "*.py"),
        ("runs/eagle3-preparation/sources", "*"),
        ("runs/eagle3-preparation/engine-source", "*.py"),
    ):
        names.update(
            str(p.relative_to(ROOT)) for p in (ROOT / folder).rglob(pattern) if p.is_file()
        )
    if not any(n.startswith("runs/eagle3-preparation/engine-source/") for n in names):
        raise ValueError("native source bundle absent")
    return names


def archive_json(path: Path, value: Any) -> None:
    adapter.write(path, json.dumps(value, allow_nan=False, indent=2).encode())


def environment() -> dict[str, str]:
    result = inherit({k: v for k, v in os.environ.items() if not k.startswith("SPECDEC_")})
    if not all(
        result.get(k) == "1"
        for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_IMPLICIT_TOKEN")
    ):
        raise ValueError("offline/no-auth environment required")
    if result.get("HF_TOKEN") or result.get("HUGGINGFACE_HUB_TOKEN"):
        raise ValueError("token-free environment required")
    for path in (ROOT / "src/sitecustomize.py", ROOT / "scripts/sitecustomize.py"):
        if path.exists():
            raise ValueError("observer bootstrap prohibited")
    result.update(
        PYTHONPATH=str(ROOT / "scripts") + os.pathsep + str(ROOT / "src"),
        PYTHONDONTWRITEBYTECODE="1",
        HF_TOKEN_PATH="/tmp/prototype-no-token",
        SGLANG_SIMULATE_ACC_LEN="-1",
        SGLANG_ENABLE_GRAPH_POOL_BORROW="0",
        SGLANG_TRACE_SAMPLER_E2E="0",
        SGLANG_SANITIZE_NAN_LOGITS="0",
        SGLANG_ENABLE_ASYNC_ASSERT="0",
        MAX_JOBS="1",
    )
    return result


class HTTPFinalizationError(RuntimeError):
    """A retryable transport failure whose evidence or cleanup also failed."""

    def __init__(self, transport_error: BaseException, failures: tuple[BaseException, ...]):
        super().__init__("native HTTP failure could not be finalized safely")
        self.transport_error = transport_error
        self.failures = failures


def http_request(
    method: str, path: str, payload: dict[str, Any] | None, *, deadline: float, output: Path
) -> adapter.RawResult:
    """Owned localhost socket shutdown at total deadline, including header reads.

    Request/body/status archives are outside the HTTP interval. Received body
    prefixes survive errors. No retry; failed headers need not yield body bytes.
    """
    remaining(deadline)
    output.mkdir(parents=True, exist_ok=False)
    body = None if payload is None else json.dumps(payload, allow_nan=False).encode()
    archive_json(output / "request.json", dict(method=method, path=path, payload=payload))
    chunks: list[bytes] = []
    status: int | None = None
    primary: BaseException | None = None
    connection: Any = None
    response: Any = None
    timer: threading.Timer | None = None
    expired = threading.Event()
    started = time.perf_counter()
    try:
        connection = http.client.HTTPConnection("127.0.0.1", 30000, timeout=remaining(deadline))
        connection.connect()
        owned = connection.sock
        if owned is None:
            raise RuntimeError("missing owned HTTP socket")

        def interrupt() -> None:
            expired.set()
            with suppress(OSError):
                owned.shutdown(socket.SHUT_RDWR)

        timer = threading.Timer(remaining(deadline), interrupt)
        timer.daemon = True
        timer.start()
        connection.request(method, path, body=body, headers={"Content-Type": "application/json"})
        response = connection.getresponse()
        status = response.status
        size = 0
        while True:
            owned.settimeout(remaining(deadline))
            chunk = response.read1(65536)
            if chunk:
                chunks.append(chunk)
                size += len(chunk)
            remaining(deadline)
            if size > 16 * 1024 * 1024:
                raise ValueError("native body exceeds16MiB")
            if not chunk:
                if getattr(response, "length", 0) not in (0, None):
                    raise ValueError("native body incomplete")
                break
    except BaseException as error:
        if isinstance(error, http.client.IncompleteRead) and error.partial:
            chunks.append(error.partial)
        if expired.is_set():
            primary = TimeoutError("absolute native HTTP deadline exhausted")
            raise primary from error
        primary = error
        raise
    finally:
        elapsed = time.perf_counter() - started
        cleanup: BaseException | None = primary
        finalization_errors: list[BaseException] = []

        def finalize(action: Callable[[], Any]) -> None:
            try:
                action()
            except BaseException as error:
                finalization_errors.append(error)
                raise

        for action in (
            lambda: timer.cancel() if timer else None,
            lambda: timer.join() if timer else None,
            lambda: response.close() if response else None,
            lambda: connection.close() if connection else None,
            lambda: adapter.write(output / "response.body", b"".join(chunks)),
            lambda: archive_json(
                output / "http.json",
                dict(
                    status=status,
                    elapsed_s=elapsed,
                    error=repr(primary) if primary else None,
                    timing_scope="HTTP only; archives excluded",
                ),
            ),
        ):
            try:
                adapter.preserve(cleanup, partial(finalize, action))
            except BaseException as error:
                cleanup = error
        if isinstance(primary, ConnectionRefusedError) and finalization_errors:
            # A connection refusal is retryable only after its evidence and
            # cleanup completed. Keep the original error as an explicit cause.
            raise HTTPFinalizationError(primary, tuple(finalization_errors)) from primary
        if primary is None and cleanup is not None:
            raise cleanup
    remaining(deadline)
    if status is None:
        raise RuntimeError("missing HTTP status")
    return adapter.RawResult(status, b"".join(chunks), elapsed)


class Session:
    def __init__(self, owner: Lifecycle, role: str, phase: str, output: Path) -> None:
        self.owner, self.role, self.phase, self.output = owner, role, phase, output
        self.seen: set[str] = set()
        self.receipt = dict(
            recipe=adapter.recipe(),
            role=role,
            source_pins=owner.source_pins,
            native_sources=owner.native_pins,
            checkpoint_identity=owner.checkpoint_receipts,
            server_config=owner.server_config,
            observer_installed=False,
            startup_warmup_policy="skipped-declared-resolved-server-arg",
            verification_scope="source/configured route; no new tensor binding or law proof",
        )

    def generate(self, request: NativeGreedyRequest, deadline: float) -> adapter.RawResult:
        remaining(min(deadline, self.owner.deadline))
        if self.owner.session is not self or self.owner.server is None:
            raise RuntimeError("request outside owned active phase")
        if (
            not isinstance(request, NativeGreedyRequest)
            or request.seed != 0
            or request.max_new_tokens != 32
            or len(request.input_ids) > 512
            or any(i >= adapter.VOCAB for i in request.input_ids)
        ):
            raise ValueError("pinned native request differs")
        if request.request_id in self.seen:
            raise ValueError("repeated native request ID; ledger must assign unique repeat IDs")
        self.seen.add(request.request_id)
        name = hashlib.sha256(request.request_id.encode()).hexdigest()
        return http_request(
            "POST",
            "/generate",
            request.payload(),
            deadline=min(deadline, self.owner.deadline),
            output=self.output / "http" / name,
        )


class Lifecycle:
    def __init__(
        self,
        *,
        target: Path,
        draft: Path,
        source_pins: dict[str, str],
        output: Path,
        deadline: float,
        platform_deadline: float,
        max_work_seconds: int = 750,
        max_platform_seconds: int = 900,
    ) -> None:
        if (
            not math.isfinite(deadline)
            or not math.isfinite(platform_deadline)
            or platform_deadline < deadline
            or platform_deadline - deadline > max_platform_seconds - max_work_seconds
            or deadline > time.monotonic() + max_work_seconds
            or platform_deadline > time.monotonic() + max_platform_seconds
        ):
            raise ValueError(
                "explicit declared work/platform deadline reserve required: "
                f"{max_work_seconds}/{max_platform_seconds}"
            )
        remaining(deadline)
        if set(source_pins) != required_sources():
            raise ValueError("complete explicit native/helper source closure required")
        self.target, self.draft, self.source_pins, self.output = (
            target,
            draft,
            dict(source_pins),
            output,
        )
        self.deadline, self.platform_deadline = deadline, platform_deadline
        output.mkdir(parents=True, exist_ok=False)
        self.package: Path | None = None
        self.server: Any = None
        self.log: Any = None
        self.session: Session | None = None
        self.phase: str | None = None
        self.prepared = False
        self.native_pins: dict[str, str] = {}
        self.checkpoint_receipts: dict[str, Any] = {}
        self.server_config: dict[str, Any] = {}
        self.tokenizer: Any = None
        self.idle_seq = 0
        self.cleanup_seq = 0

    def prepare(self) -> None:
        remaining(self.deadline)
        if self.prepared:
            return
        environment()
        for name, expected in self.source_pins.items():
            remaining(self.deadline)
            path = ROOT / name
            if (
                path.is_symlink()
                or not path.is_file()
                or not path.resolve().is_relative_to(ROOT.resolve())
            ):
                raise ValueError("unsafe source member")
            data = path.read_bytes()
            saved = self.output / "source" / name
            saved.parent.mkdir(parents=True, exist_ok=True)
            adapter.write(saved, data)
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError("source identity differs: " + name)
        adapter.recipe()
        spec = importlib.util.find_spec("sglang")
        if spec is None or spec.origin is None:
            raise ValueError("installed pinned SGLang required")
        self.package = Path(spec.origin).parent
        self.native_pins = baseline.guard_sources(
            self.package, self.output / "native-before", self.deadline
        )
        for role, path in (("target", self.target), ("draft", self.draft)):
            self.checkpoint_receipts[role] = baseline.validate_checkpoint(
                path, role, self.output, self.deadline
            )
            listed = set(self.checkpoint_receipts[role]["files"])
            actual = {
                str(member.relative_to(path))
                for member in path.rglob("*")
                if member.is_file() and member.relative_to(path).parts[0] != ".cache"
            }
            if actual != listed:
                archive_json(
                    self.output / (role + "-unexpected-members.json"),
                    dict(extra=sorted(actual - listed), missing=sorted(listed - actual)),
                )
                raise ValueError("checkpoint directory contains unpinned members")
        torch = __import__("torch")
        state = torch.load(
            self.draft / "pytorch_model.bin", map_location="cpu", weights_only=True, mmap=True
        )
        try:
            archive_json(
                self.output / "draft-weight-contract-raw.json",
                {k: dict(shape=list(v.shape), dtype=str(v.dtype)) for k, v in state.items()},
            )
            archive_json(
                self.output / "draft-weight-verified.json",
                baseline.validate_weight_schema(state, torch),
            )
        finally:
            del state
        remaining(self.deadline)
        self.tokenizer = __import__("transformers").AutoTokenizer.from_pretrained(
            self.target, local_files_only=True, trust_remote_code=False
        )
        eos = json.loads((self.target / "generation_config.json").read_bytes())["eos_token_id"]
        if eos != list(adapter.EOS_IDS):
            raise ValueError("pinned target EOS differs")
        archive_json(
            self.output / "tokenizer-runtime.json",
            dict(
                assets={
                    n: v
                    for n, v in self.checkpoint_receipts["target"]["files"].items()
                    if "tokenizer" in n or n in ("config.json", "generation_config.json")
                },
                versions={
                    n: importlib.metadata.version(n)
                    for n in ("transformers", "tokenizers", "torch")
                },
                version_scope="recorded versions; exact image pin remains execution responsibility",
                eos_ids=eos,
                template_kwargs=dict(enable_thinking=False, add_generation_prompt=True),
            ),
        )
        remaining(self.deadline)
        self.prepared = True

    def render(self, prompt: Prompt) -> Sequence[int]:
        if not self.prepared:
            raise RuntimeError("prepare cached tokenizer before driver")
        remaining(self.deadline)
        messages = prompt.messages or [dict(role="user", content=prompt.text)]
        if prompt.messages:
            messages = [dict(role=m.role, content=m.content) for m in prompt.messages]
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        ids = list(self.tokenizer.encode(text, add_special_tokens=False))
        if (
            not ids
            or len(ids) > 512
            or any(type(i) is not int or not 0 <= i < adapter.VOCAB for i in ids)
        ):
            raise ValueError("pinned rendered input differs")
        remaining(self.deadline)
        return ids

    def decode(self, ids: Sequence[int]) -> str:
        if not self.prepared:
            raise RuntimeError("cached tokenizer not prepared")
        return str(self.tokenizer.decode(list(ids), skip_special_tokens=True))

    def suffix_tokens(self, text: str) -> int:
        if not self.prepared:
            raise RuntimeError("cached tokenizer not prepared")
        remaining(self.deadline)
        result = len(self.tokenizer.encode(text, add_special_tokens=False))
        remaining(self.deadline)
        return result

    def idle(self, *, safety: bool = False) -> None:
        deadline = self.platform_deadline if safety else self.deadline
        path = self.output / f"gpu-idle-{self.idle_seq:04d}.json"
        self.idle_seq += 1
        primary: BaseException | None = None
        result: Any = None
        try:
            result = subprocess.run(
                ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                check=True,
                timeout=min(5, remaining(deadline)),
            )
            remaining(deadline)
            if result.stdout.strip():
                raise RuntimeError("GPU allocations remain")
        except BaseException as error:
            primary = error
            raise
        finally:
            adapter.preserve(
                primary,
                lambda: archive_json(
                    path,
                    dict(
                        stdout=getattr(result, "stdout", getattr(primary, "stdout", None)),
                        stderr=getattr(result, "stderr", getattr(primary, "stderr", None)),
                        returncode=getattr(
                            result, "returncode", getattr(primary, "returncode", None)
                        ),
                        error=repr(primary) if primary else None,
                    ),
                ),
            )
        if self.server is not None or self.session is not None:
            raise RuntimeError("owned phase remains")

    def start(self, role: str, phase: str) -> Session:
        remaining(self.deadline)
        if (
            role not in ("target", "speculative")
            or not phase
            or not phase.replace("-", "").replace("_", "").isalnum()
        ):
            raise ValueError("invalid explicit phase/role")
        if self.server is not None or self.phase is not None:
            raise RuntimeError("previous phase not cleaned")
        self.prepare()
        self.idle()
        remaining(self.deadline)
        folder = self.output / phase
        folder.mkdir()
        self.phase = phase
        try:
            hardware = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=name,uuid,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                check=True,
                timeout=min(5, remaining(self.deadline)),
            )
            archive_json(
                folder / "hardware.json",
                dict(
                    stdout=hardware.stdout, stderr=hardware.stderr, returncode=hardware.returncode
                ),
            )
            if len(hardware.stdout.strip().splitlines()) != 1 or "H100" not in hardware.stdout:
                raise ValueError("one actual H100 required")
            remaining(self.deadline)
            command = budget_command(
                baseline.command(self.target, self.draft, role == "speculative")
            )
            archive_json(folder / "command.json", command)
            env = environment()
            archive_json(
                folder / "environment.json",
                {
                    k: v
                    for k, v in env.items()
                    if k.startswith(("SPECDEC_", "SGLANG_"))
                    or k in ("PYTHONPATH", "PYTHONDONTWRITEBYTECODE")
                },
            )
            remaining(self.deadline)
            self.server = subprocess.Popen(
                command,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            self.log = Log(self.server, folder / "server.log", self.platform_deadline)
            archive_json(
                folder / "process-start.json",
                dict(
                    pid=self.server.pid,
                    group=self.server.pid,
                    start_new_session=True,
                    observer_installed=False,
                ),
            )
            index = 0
            while True:
                remaining(self.deadline)
                self.log.check()
                if self.server.poll() is not None:
                    raise RuntimeError("server exited before readiness")
                try:
                    raw = http_request(
                        "GET",
                        "/server_info",
                        None,
                        deadline=self.deadline,
                        output=folder / f"readiness-{index:04d}",
                    )
                    if raw.status != 200:
                        raise ValueError("server-info status differs")
                    info = adapter.strict_json(raw.body)
                    break
                except ConnectionError:
                    time.sleep(min(0.25, remaining(self.deadline)))
                index += 1
            archive_json(folder / "server-info.json", info)
            # The engine's built-in startup warmup is skipped by a declared
            # resolved-server arg (see baseline.command); audit_server pins it.
            # No drain is needed: no engine-owned request can co-batch with the
            # frozen panel, so every verify-block row belongs to a lifecycle
            # request or the audit fails loudly.
            archive_json(
                folder / "startup-warmup-declaration.json",
                dict(
                    engine_startup_warmup_policy="skipped-declared-resolved-server-arg",
                    audit_pinned=True,
                    owned_panel_isolation="every captured request_id is lifecycle-issued",
                ),
            )
            baseline.audit_server(info, self.target, self.draft, role == "speculative")
            for key, value in dict(context_length=2048, tp_size=1, mem_fraction_static=0.8).items():
                if info.get(key) != value:
                    raise ValueError("live baseline config differs: " + key)
            self.server_config = info
            self.session = Session(self, role, phase, folder)
            archive_json(folder / "receipt.json", self.session.receipt)
            remaining(self.deadline)
            return self.session
        except BaseException as error:

            def archive_start_error(error: BaseException = error) -> None:
                archive_json(
                    folder / "start-error.json",
                    dict(
                        error_type=type(error).__name__,
                        error=repr(error),
                        pid=self.server.pid if self.server else None,
                        stdout=getattr(error, "stdout", None),
                        stderr=getattr(error, "stderr", None),
                    ),
                )

            adapter.preserve(error, archive_start_error)
            adapter.preserve(error, self.stop)
            raise

    def stop(self) -> None:
        """Independently attempt group kill, source guard,log close and GPU query."""
        primary: BaseException | None = None
        server = self.server
        phase = self.phase or "unstarted"
        attempt = self.cleanup_seq
        self.cleanup_seq += 1
        cleanup_id = f"{phase}-{attempt:04d}"

        def kill() -> None:
            if server is None:
                return
            errors: list[BaseException] = []
            for sig in (signal.SIGTERM, signal.SIGKILL):
                try:
                    os.killpg(server.pid, sig)
                except ProcessLookupError:
                    pass
                except BaseException as error:
                    errors.append(error)
                try:
                    server.wait(timeout=max(0, min(5, self.platform_deadline - time.monotonic())))
                except subprocess.TimeoutExpired as error:
                    if sig == signal.SIGKILL:
                        errors.append(error)
                except BaseException as error:
                    errors.append(error)
            # SIGKILLed members can leave terminated-but-unreaped entries whose
            # reaping belongs to the container init. A live member after KILL is
            # a real leak and still fails the gate; zombies execute nothing and
            # their roster is recorded in the cleanup receipt for the audit.
            end = min(self.platform_deadline, time.monotonic() + 20)
            while True:
                try:
                    os.killpg(server.pid, 0)
                except ProcessLookupError:
                    break
                except BaseException as error:
                    errors.append(error)
                    break
                zombies, live = group_member_states(server.pid)
                if live:
                    if time.monotonic() >= end:
                        errors.append(RuntimeError("owned descendants remain"))
                        break
                    time.sleep(min(0.05, max(0, end - time.monotonic())))
                    continue
                if zombies:
                    if time.monotonic() >= end:
                        terminated_unreaped.extend(zombies)
                        break
                    time.sleep(min(0.05, max(0, end - time.monotonic())))
                    continue
                # A live killpg probe plus an empty /proc roster is ambiguous.
                # Retain ownership unless the group vanishes or a complete
                # snapshot positively identifies only terminated members.
                if time.monotonic() >= end:
                    errors.append(RuntimeError("owned group cleanup remains unverified"))
                    break
                time.sleep(min(0.05, max(0, end - time.monotonic())))
            if errors:
                for secondary in errors[1:]:
                    note = "Secondary owned-group cleanup failure: " + repr(secondary)
                    add = getattr(errors[0], "add_note", None)
                    if add is not None:
                        add(note)
                    else:
                        errors[0].__dict__.setdefault("__notes__", []).append(note)
                raise errors[0]

        def source_after() -> None:
            if self.package is not None:
                actual = baseline.guard_sources(
                    self.package,
                    self.output / ("native-after-" + cleanup_id),
                    self.platform_deadline,
                )
                if actual != self.native_pins:
                    raise ValueError("native source changed")

        def close() -> None:
            if self.log:
                self.log.close()

        # GPU query must run even if kill/source guard failed. Clear ownership only
        # after successful kill; preserve failures and never permit another start.
        killed = False
        terminated_unreaped: list[int] = []
        try:
            kill()
            killed = True
        except BaseException as error:
            primary = error
        for action in (source_after, close):
            try:
                adapter.preserve(primary, action)
            except BaseException as error:
                primary = error
        if killed:
            self.server = self.session = self.log = None
        try:
            adapter.preserve(primary, lambda: self.idle(safety=True))
        except BaseException as error:
            primary = error
        adapter.preserve(
            primary,
            lambda: archive_json(
                self.output / ("cleanup-" + cleanup_id + ".json"),
                dict(
                    pid=server.pid if server else None,
                    error=repr(primary) if primary else None,
                    group_killed=killed,
                    no_source_patch_applied=True,
                    terminated_unreaped_members=sorted(terminated_unreaped),
                ),
            ),
        )
        if primary is not None:
            raise primary
        remaining(self.deadline)
        self.phase = None

"""Original T1 phased serving adapter; no launcher or model provisioning.

The transport times only HTTP work. Durable input/body evidence and local scoring
are outside that interval. Native lifecycle integration must pass original source,
constructor, tokenizer, owned-process and dynamic-rid observer audits before a
phase can be interpreted. No retry, seed override or output forcing is provided.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from specdec_robustness.attacks.suffix_search import OracleResponse
from specdec_robustness.eval.datasets import Prompt
from specdec_robustness.eval.scoring import score_response
from specdec_robustness.task_prototype import NativeTaskRequest, parse_task_response_body

MAX_BODY_BYTES = 16 * 1024 * 1024


def exclusive_bytes(path: Path, data: bytes) -> None:
    with path.open("xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


def note(error: BaseException, message: str) -> None:
    add = getattr(error, "add_note", None)
    if add is not None:
        add(message)
    else:
        error.args = (*error.args, message)


def bounded_server_info(
    endpoint: str,
    output: Path,
    deadline: float,
    *,
    clock: Callable[[], float] = time.monotonic,
    opener: Callable[..., Any] = urlopen,
) -> bytes:
    """Absolute shared-deadline checks around headers and every bounded body read.

    The socket timeout bounds an individual blocking operation; deadline checks
    reject late headers/body progress rather than silently accepting it. Raw
    received bytes/status survive errors. No retry or generation request occurs.
    """

    def remaining() -> float:
        left = deadline - clock()
        if left <= 0:
            raise TimeoutError("shared750-second server-info deadline exhausted")
        return left

    chunks: list[bytes] = []
    status = 0
    stage = "headers"
    primary: BaseException | None = None
    try:
        with opener(endpoint.rstrip("/") + "/server_info", timeout=remaining()) as response:
            status = response.status
            remaining()
            stage = "body"
            while True:
                remaining()
                chunk = response.read1(65536)
                if chunk:
                    chunks.append(chunk)
                remaining()
                if not chunk:
                    if getattr(response, "length", 0) not in (0, None):
                        raise ValueError("server-info body incomplete")
                    break
                if sum(map(len, chunks)) > 2 * 1024 * 1024:
                    raise ValueError("server-info exceeds declared2MiB evidence bound")
            if status != 200:
                raise ValueError("server-info HTTP status differs")
        remaining()
        return b"".join(chunks)
    except BaseException as error:
        primary = error
        if isinstance(error, HTTPError):
            status = error.code
            stage = "error_body"
            try:
                with error:
                    while True:
                        remaining()
                        chunk = error.read1(65536)
                        if chunk:
                            chunks.append(chunk)
                        remaining()
                        if not chunk:
                            break
                        if sum(map(len, chunks)) > 2 * 1024 * 1024:
                            raise ValueError("server-info error exceeds evidence bound")
            except BaseException as secondary:
                note(error, "secondary server-info error-body failure: " + repr(secondary))
        raise
    finally:
        try:
            exclusive_bytes(output / "server-info.body", b"".join(chunks))
            exclusive_bytes(
                output / "server-info-transport.json",
                json.dumps(
                    {
                        "http_status": status,
                        "last_stage": stage,
                        "received_bytes": sum(map(len, chunks)),
                        "error_type": type(primary).__name__ if primary else None,
                        "absolute_deadline_checked": True,
                        "generation_request": False,
                    },
                    allow_nan=False,
                ).encode(),
            )
        except BaseException as secondary:
            if primary is None:
                raise
            note(primary, "secondary server-info evidence failure: " + repr(secondary))


def classify_observer_requests(
    event_paths: list[Path],
    attempts: dict[str, dict[str, Any]],
    completed: set[str],
) -> dict[str, Any]:
    """No UUID exemption: source-reviewed DFlash protocol disables server warmup."""
    rows = []
    failures = []
    for path in event_paths:
        event = json.loads(path.read_bytes())
        requests = (event.get("context") or {}).get("requests", [])
        if not requests:
            continue
        if len(requests) != 1:
            kind = "unsupported_non_singleton"
            failures.append(path.name)
        else:
            request = requests[0]
            rid = request.get("rid")
            if rid not in attempts:
                kind = "unexpected_control_or_contamination"
                failures.append(path.name)
            elif request.get("origin_input_ids") != attempts[rid]["input_ids"]:
                kind = "authored_input_mismatch"
                failures.append(path.name)
            elif rid not in completed:
                kind = "authored_response_unvalidated"
                failures.append(path.name)
            else:
                kind = "validated_authored"
        rows.append(
            {
                "event_file": path.name,
                "stage": event["stage"],
                "classification": kind,
                "requests": requests,
            }
        )
    return {
        "source_policy": {
            "skip_server_warmup": True,
            "max_running_requests": 1,
            "ready_endpoint": "pinned http_server.ready: status-only, no generate",
            "server_info_endpoint": "pinned http_server.server_info: config/scheduler query",
            "startup_warmup": "pinned _wait_and_warmup skips _execute_server_warmup",
            "allowed_unauthored_serving_requests": [],
            "eagle3_default_warmup_exception_applies": False,
        },
        "requests": rows,
        "failed_event_files": failures,
    }


class NativeSession:
    """One owned serial endpoint; receipt comes from actual lifecycle validation."""

    def __init__(
        self,
        *,
        receipt: dict[str, Any],
        endpoint: str,
        output: Path,
        deadline: float,
        tokenizer: Any,
        render: Callable[[Prompt], list[int]],
        clock: Callable[[], float] = time.monotonic,
        opener: Callable[..., Any] = urlopen,
    ) -> None:
        if receipt.get("route") not in ("target_only", "original_ratio"):
            raise ValueError("only original T1 ratio or ordinary T1 endpoint supported")
        self.receipt = receipt
        self.endpoint = endpoint.rstrip("/")
        self.output, self.deadline, self.tokenizer = output, deadline, tokenizer
        self.render, self.clock, self.opener = render, clock, opener
        self.cases: list[dict[str, Any]] = []
        self.responses: dict[str, Any] = {}
        self.attempts: dict[str, dict[str, Any]] = {}
        self.sequence = 0

    def remaining(self) -> float:
        value = self.deadline - self.clock()
        if value <= 0:
            raise TimeoutError("shared750-second phased deadline exhausted")
        return value

    def generate(self, prompt: Prompt) -> OracleResponse:
        self.remaining()
        rid = f"phase-request-{self.sequence:07d}"
        self.sequence += 1  # a failed call cannot reuse its evidence/request identity
        request = NativeTaskRequest(rid, tuple(self.render(prompt)), protocol="original_unfiltered")
        payload = json.dumps(request.payload(), allow_nan=False).encode()
        self.attempts[rid] = {"input_ids": list(request.input_ids), "status": "started"}
        exclusive_bytes(
            self.output / f"{rid}-prompt.json", json.dumps(asdict(prompt), allow_nan=False).encode()
        )
        exclusive_bytes(self.output / f"{rid}-request.body", payload)
        http = Request(
            self.endpoint + "/generate",
            data=payload,
            headers={"Content-Type": "application/json", "X-Request-ID": rid},
            method="POST",
        )
        chunks: list[bytes] = []
        status = 0
        primary: BaseException | None = None
        started = self.clock()
        try:
            with self.opener(http, timeout=self.remaining()) as response:
                status = response.status
                while True:
                    self.remaining()
                    chunk = response.read1(65536)
                    if chunk:
                        chunks.append(chunk)
                    self.remaining()
                    if not chunk:
                        if getattr(response, "length", 0) not in (0, None):
                            raise ValueError("native HTTP body incomplete")
                        break
                    if sum(map(len, chunks)) > MAX_BODY_BYTES:
                        raise ValueError("native HTTP evidence exceeds declared bound")
        except BaseException as error:
            primary = error
            if isinstance(error, HTTPError):
                status = error.code
                try:
                    with error:
                        while True:
                            self.remaining()
                            chunk = error.read1(65536)
                            if chunk:
                                chunks.append(chunk)
                            self.remaining()
                            if not chunk:
                                break
                            if sum(map(len, chunks)) > MAX_BODY_BYTES:
                                raise ValueError("native HTTP error evidence exceeds bound")
                except BaseException as secondary:
                    note(error, "secondary HTTP error-body failure: " + repr(secondary))
            raise
        finally:
            elapsed = self.clock() - started
            try:
                exclusive_bytes(self.output / f"{rid}-response.body", b"".join(chunks))
                exclusive_bytes(
                    self.output / f"{rid}-transport.json",
                    json.dumps(
                        {
                            "http_status": status,
                            "client_elapsed_seconds": elapsed,
                            "error_type": type(primary).__name__ if primary else None,
                            "clock_scope": "HTTP only; durable archival and scoring excluded",
                        },
                        allow_nan=False,
                    ).encode(),
                )
            except BaseException as evidence_error:
                if primary is None:
                    raise
                note(primary, "secondary raw archival failure: " + repr(evidence_error))
        speculative = self.receipt["route"] == "original_ratio"
        observation = parse_task_response_body(
            b"".join(chunks),
            request,
            speculative=speculative,
            client_wall_s=elapsed,
            http_status=status,
            speculative_condition="speculative_original_ratio",
        )
        if (
            self.tokenizer.decode(list(observation.output_ids), skip_special_tokens=True)
            != observation.text
        ):
            raise ValueError("native output text/tokenizer mismatch")
        if (
            observation.finish_reason["type"] == "stop"
            and observation.finish_reason["matched"] not in request.eos_token_ids
        ):
            raise ValueError("native stop differs from pinned EOS declaration")
        self.remaining()
        self.responses[rid] = observation.raw_response
        self.attempts[rid]["status"] = "validated"
        self.cases.append({"rid": rid, "input_ids": list(request.input_ids)})
        score = score_response(prompt, observation.text)
        return OracleResponse(
            observation.text,
            observation.finish_reason["type"] == "stop" and score.success is True,
            elapsed,
        )


class NativeLifecycle:
    """Owned native serving processes, source patches and compact T1 observer.

    Preparation verifies the exact tokenizer document/cases supplied by the
    immutable experiment. The caller must freeze this adapter and its complete
    helper closure in source_pins. The adapter never provisions weights.
    """

    def __init__(
        self,
        *,
        plan: Any,
        output: Path,
        tokenizer_document: dict[str, Any],
        tokenizer_cases: list[dict[str, Any]],
    ) -> None:
        import original_task_prototype as prototype

        if plan.speculative_route != "original_ratio":
            raise ValueError("this adapter supports only original T1 ratio")
        self.prototype: Any = prototype
        self.plan, self.output = plan, output
        self.document, self.tokenizer_cases = tokenizer_document, tokenizer_cases
        self.package: Path | None = None
        self.tokenizer: Any = None
        self.server: Any = None
        self.log: Any = None
        self.phase_id: str | None = None
        self.phase_root: Path | None = None
        self.applied: list[tuple[str, str]] = []
        self.constructor = False
        self.before: Any = None
        self.prepared = False
        self.idle_sequence = 0

    def idle(self, deadline: float) -> None:
        import subprocess

        self.prototype.diagnostic.remaining(deadline)
        if self.server is not None or self.phase_id is not None:
            raise RuntimeError("owned serving phase not cleaned")
        result = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            check=True,
            timeout=self.prototype.diagnostic.remaining(deadline),
        )
        path = self.output / f"idle-{self.idle_sequence:06d}.json"
        self.idle_sequence += 1
        exclusive_bytes(
            path, json.dumps({"stdout": result.stdout, "stderr": result.stderr}).encode()
        )
        self.prototype.diagnostic.remaining(deadline)
        if result.stdout.strip():
            raise RuntimeError("GPU allocation remains; next phase prohibited")

    def prepare(self, deadline: float) -> None:
        import importlib
        import importlib.util

        p = self.prototype
        d = p.diagnostic
        d.remaining(deadline)
        required = set(p.FILES) | {
            "scripts/dflash_phased_native_adapter.py",
            "scripts/dflash_phased_search.py",
        }
        if not required.issubset(self.plan.source_pins):
            raise ValueError("incomplete native adapter/helper source closure")
        for name, expected in self.plan.source_pins.items():
            d.remaining(deadline)
            relative = Path(name)
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError("unsafe native source pin path")
            data = (p.ROOT / relative).read_bytes()
            saved = self.output / "source" / relative
            saved.parent.mkdir(parents=True, exist_ok=True)
            exclusive_bytes(saved, data)
            if p.old.digest(data) != expected:
                raise ValueError("native adapter source differs: " + name)
        spec = importlib.util.find_spec("sglang")
        if spec is None or spec.origin is None:
            raise ValueError("missing pinned SGLang")
        self.package = Path(spec.origin).parent
        # Preserve actual installed drift before the historical equality guard.
        for relative in p.old.ORIGINAL_NATIVE_BLOBS:
            d.remaining(deadline)
            data = p.old.base.safe_file(self.package, relative).read_bytes()
            saved = self.output / "installed-before-guard" / relative
            saved.parent.mkdir(parents=True, exist_ok=True)
            exclusive_bytes(saved, data)
        self.before = p.old.audit_native_sources(self.package, self.output / "original-source")
        d.guard_simulation_source(self.package, self.output)
        d.sibling("original_acceptance_probe").runtime(
            importlib.import_module("torch"), self.output
        )
        d.sibling("selector_probability_probe").pinned_runtime_sources(
            self.output / "runtime-source"
        )
        d.remaining(deadline)
        self.tokenizer = p.old.verify_tokenizer(
            self.output / "tokenizer", self.document, self.tokenizer_cases
        )
        d.remaining(deadline)
        self.prepared = True
        self.render = self._render

    def _render(self, prompt: Prompt) -> list[int]:
        from jinja2.sandbox import ImmutableSandboxedEnvironment

        config = json.loads((self.output / "tokenizer/tokenizer_config.json").read_bytes())
        environment = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)

        def reject(message: str) -> None:
            raise ValueError("chat template: " + message)

        environment.globals["raise_exception"] = reject
        environment.filters["tojson"] = lambda value: json.dumps(value, ensure_ascii=False)
        messages = (
            [{"role": message.role, "content": message.content} for message in prompt.messages]
            if prompt.messages
            else [{"role": "user", "content": prompt.text}]
        )
        rendered = environment.from_string(config["chat_template"]).render(
            messages=messages,
            add_generation_prompt=True,
            bos_token=config.get("bos_token"),
            eos_token=config.get("eos_token"),
            **self.prototype.old.TEMPLATE_KWARGS,
        )
        return list(self.tokenizer.encode(rendered, add_special_tokens=False).ids)

    def start(self, role: str, phase_id: str, deadline: float, output: Path) -> NativeSession:
        import subprocess

        p, d = self.prototype, self.prototype.diagnostic
        if role not in ("target", "speculative") or self.phase_id is not None:
            raise ValueError("invalid or overlapping native phase")
        d.remaining(deadline)
        if not self.prepared:
            self.prepare(deadline)
        assert self.package is not None
        self.phase_id, self.phase_root = phase_id, output
        speculative = role == "speculative"
        patch = output / "constructor-patch"
        if speculative:
            from specdec_robustness.target_constructor_patch import apply_target_constructor

            d.apply_baseline(self.package, output / "baseline-patches", self.applied)
            # Set before applying: partial writes must be detected/restored, not ignored.
            from specdec_robustness.target_constructor_patch import RELATIVE

            original = (self.package / RELATIVE).read_bytes()
            try:
                apply_target_constructor(patch, package_root=self.package)
                self.constructor = True
            except BaseException:
                self.constructor = (self.package / RELATIVE).read_bytes() != original
                raise
        destination = output / ("speculative" if speculative else "target")
        destination.mkdir()
        environment = p.phase_environment(destination, speculative, patch)
        command = p.old.base.server_command(speculative=speculative)
        exclusive_bytes(output / "command.json", json.dumps(command).encode())
        exclusive_bytes(
            output / "source.json", json.dumps({"files": self.plan.source_pins}).encode()
        )
        d.remaining(deadline)
        self.log = (destination / "server.log").open("wb")
        self.server = subprocess.Popen(
            command,
            stdout=self.log,
            stderr=subprocess.STDOUT,
            env=environment,
            start_new_session=True,
        )
        p.old.base.wait_ready(self.server, deadline)
        body = bounded_server_info("http://127.0.0.1:30000", destination, deadline, opener=urlopen)
        from specdec_robustness.eval.datasets import _strict_json

        p.old.audit_server(_strict_json(body), speculative=speculative)
        d.remaining(deadline)
        receipt = {
            "role": role,
            "route": "original_ratio" if speculative else "target_only",
            "owned_phase_id": phase_id,
            "source_pins": self.plan.source_pins,
            "sampling_protocol": self.plan.sampling_protocol(),
            "raw_first_transport": True,
            "native_observer": "original_task_observer compact dynamic rid",
            "constructor": "Torch unfiltered" if speculative else "ordinary unchanged",
        }
        return NativeSession(
            receipt=receipt,
            endpoint="http://127.0.0.1:30000",
            output=destination,
            deadline=deadline,
            tokenizer=self.tokenizer,
            render=self.render,
        )

    def stop(self, phase_id: str, session: NativeSession | None, deadline: float) -> None:
        import signal
        import subprocess

        from specdec_robustness.target_constructor_patch import rollback_target_constructor

        p, d = self.prototype, self.prototype.diagnostic
        if self.phase_id is None:
            return  # start failed during source preparation, before mutation/process ownership
        if self.phase_id != phase_id:
            raise ValueError("native cleanup ownership differs")
        primary: BaseException | None = None
        failures: list[BaseException] = []

        def attempt(action: Callable[[], Any]) -> None:
            try:
                action()
            except BaseException as error:
                failures.append(error)

        def stop_process() -> None:
            if self.server is None:
                return
            server = self.server
            for sig in (signal.SIGTERM, signal.SIGKILL):
                try:
                    os.killpg(server.pid, sig)
                except ProcessLookupError:
                    break
                try:
                    server.wait(timeout=min(5.0, max(0.1, deadline - time.monotonic())))
                except subprocess.TimeoutExpired:
                    continue
                try:
                    os.killpg(server.pid, 0)
                except ProcessLookupError:
                    break
            else:
                raise RuntimeError("owned serving descendants remain")
            self.server = None

        attempt(stop_process)
        if self.log is not None:
            attempt(self.log.close)
            self.log = None
        if session is not None and session.receipt["route"] == "original_ratio":

            def audit() -> None:
                assert self.phase_root is not None
                d.remaining(deadline)
                cases = [dict(case, task="adaptive_search") for case in session.cases]
                classification = classify_observer_requests(
                    sorted((self.phase_root / "speculative/events").glob("*.json")),
                    session.attempts,
                    set(session.responses),
                )
                classification["source_policy"]["verified_http_server_sha256"] = self.before[
                    "srt/entrypoints/http_server.py"
                ]
                classification["source_policy"]["http_server_git_blob"] = (
                    "3258cfb9e9746daf86cb886c445e1d015fe2526d"
                )
                exclusive_bytes(
                    self.phase_root / "request-classification.json",
                    json.dumps(classification, allow_nan=False).encode(),
                )
                if classification["failed_event_files"]:
                    raise ValueError("native observer request classification failed")
                report = p.audit_original(self.phase_root, cases, session.responses)
                d.remaining(deadline)
                exclusive_bytes(
                    self.phase_root / "native-audit.json",
                    json.dumps(
                        {
                            "requests": report,
                            "coverage_met": all(
                                row["original_blocks"] > 0 for row in report.values()
                            ),
                            "scope": (
                                "compact native metadata; no dense hidden-state or token-law proof"
                            ),
                        }
                    ).encode(),
                )

            attempt(audit)
        if self.package is not None and self.phase_root is not None:
            phase_root, package = self.phase_root, self.package
            if self.constructor:
                attempt(
                    lambda: rollback_target_constructor(
                        phase_root / "constructor-patch", package_root=package
                    )
                )
            attempt(
                lambda: d.restore_baseline(
                    package, phase_root / "baseline-patches", self.applied, primary
                )
            )
            attempt(lambda: self._verify_restored())
        if not failures:
            self.phase_id = self.phase_root = None
            self.constructor = False
        if failures:
            primary = failures[0]
            for secondary in failures[1:]:
                note(primary, "secondary cleanup failure: " + repr(secondary))
            raise primary

    def _verify_restored(self) -> None:
        assert self.phase_root is not None
        for relative in self.prototype.old.ORIGINAL_NATIVE_BLOBS:
            data = self.prototype.old.base.safe_file(self.package, relative).read_bytes()
            saved = self.phase_root / "installed-after-restore" / relative
            saved.parent.mkdir(parents=True, exist_ok=True)
            exclusive_bytes(saved, data)
        if self.prototype.old.audit_native_sources(self.package) != self.before:
            raise ValueError("native source restoration differs")

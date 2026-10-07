"""Owned eager DFlash serving with candidate-specific passive raw capture."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import signal
import subprocess
import time
from pathlib import Path
from typing import Any

from dflash_construction_mapping import map_blocks
from dflash_native_forward_runtime import audit_bound_server, bound_command, helpers, stop_owned
from native_evidence_io import Log, inherit

from specdec_robustness.engines.sglang_native import parse_native_observation


def process_identity(pid: int, *, proc: Path = Path("/proc")) -> dict[str, Any]:
    """Linux PID-reuse-safe identity for this worker's owned server leader."""
    if type(pid) is not int or pid <= 0:
        raise ValueError("positive exact server PID required")
    raw = (proc / str(pid) / "stat").read_text()
    # comm may contain spaces and parentheses; fields after its last ')' are fixed.
    fields = raw[raw.rindex(")") + 2 :].split()
    return dict(
        pid=pid,
        process_group=int(fields[2]),
        session=int(fields[3]),
        start_ticks=int(fields[19]),
        boot_id=(proc / "sys/kernel/random/boot_id").read_text().strip(),
    )


def recover_owned_servers(output: Path, deadline: float) -> None:
    """After construction-child exit, terminate only exact recorded native groups."""
    for path in sorted(output.rglob("owned-server.json")):
        record = json.loads(path.read_bytes())
        expected = record["identity"]
        if expected["pid"] != expected["process_group"] or expected["pid"] != expected["session"]:
            raise ValueError("owned native server must lead its isolated session")
        pid = expected["pid"]
        try:
            actual = process_identity(pid)
        except FileNotFoundError:
            try:
                os.killpg(pid, 0)
            except ProcessLookupError:
                continue
            raise RuntimeError(
                "leader absent but native group remains; cannot verify ownership"
            ) from None
        if actual != expected:
            raise RuntimeError("native process identity changed; refuse unrelated process signal")
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(pid, sig)
            except ProcessLookupError:
                break
            limit = min(deadline + 150, time.monotonic() + 5)
            while time.monotonic() < limit:
                try:
                    os.killpg(pid, 0)
                except ProcessLookupError:
                    break
                time.sleep(0.05)
            else:
                continue
            break
        else:
            raise RuntimeError("owned native group still present after bounded recovery")


def restore_owned_sources(output: Path) -> None:
    """Recover known patch bytes only after all native groups have stopped."""
    adapter = helpers()
    spec = importlib.util.find_spec("sglang")
    if spec is None or spec.origin is None:
        if list(output.rglob("owned-server.json")):
            raise ValueError("native source unavailable during parent recovery")
        return
    package = Path(spec.origin).parent
    for path in sorted(output.rglob("owned-server.json")):
        record = json.loads(path.read_bytes())
        if Path(record["package"]).resolve() != package.resolve():
            raise ValueError("native recovery package binding differs")
        root = path.parent
        applied_path = root / "patches/applied.json"
        if applied_path.is_file():
            applied = [tuple(row) for row in json.loads(applied_path.read_bytes())]
            adapter.prototype.diagnostic.restore_baseline(package, root / "patches", applied)
        adapter.prototype.old.audit_native_sources(package, root / "parent-recovery-source")


class Lifecycle:
    def __init__(
        self,
        *,
        assets: dict[str, Any],
        output: Path,
        deadline: float,
        work_ledger: Path,
        memory_fraction: float,
        allow_released_parent: bool = False,
        fixed_prefixes: dict[str, Any] | None = None,
        serving_role: str | None = None,
    ) -> None:
        self.assets, self.output, self.deadline = assets, Path(output), deadline
        self.work_ledger = Path(work_ledger).resolve()
        self.memory_fraction = memory_fraction
        self.allow_released_parent = allow_released_parent
        self.fixed_prefixes = fixed_prefixes
        if serving_role not in (None, "target_only", "speculative"):
            raise ValueError("explicit supported serving role required")
        self.serving_role = serving_role
        self.server: Any = None
        self.log: Any = None
        self.package: Any = None
        self.applied: list[Any] = []
        self.requests: set[str] = set()
        self.table_cache: dict[tuple[str, str], Any] = {}
        self.output.mkdir(parents=True, exist_ok=False)
        self.traces = self.output / "traces"
        self.traces.mkdir()

    def __enter__(self) -> Lifecycle:
        adapter = helpers()
        try:
            spec = importlib.util.find_spec("sglang")
            if spec is None or spec.origin is None:
                raise ValueError("pinned native SGLang unavailable")
            self.package = Path(spec.origin).parent
            adapter.prototype.old.audit_native_sources(self.package, self.output / "native-before")
            if self.allow_released_parent:
                from dflash_batched_construction import require_released

                require_released(self.deadline, self.output / "idle-before.json")
            else:
                adapter.measurement.require_idle_gpu(
                    self.deadline, self.output / "idle-before.json"
                )
            if self.serving_role != "target_only":
                adapter.prototype.diagnostic.apply_baseline(
                    self.package, self.output / "patches", self.applied
                )
            from dflash_construction_capture import RUNNER, WORKER

            sources = {
                name: hashlib.sha256(
                    (
                        self.package / (name.removeprefix("sglang.").replace(".", "/") + ".py")
                    ).read_bytes()
                ).hexdigest()
                for name in (RUNNER, WORKER)
            }
            contract = self.output / "capture-contract.json"
            capture_config = dict(
                output=str(self.traces.resolve()),
                work_ledger=str(self.work_ledger),
                native_sources=sources,
            )
            capture_module = "dflash_construction_capture"
            if self.fixed_prefixes is not None:
                from dflash_stochastic_construction_capture import PROTOCOL

                capture_config.update(
                    construction_protocol=PROTOCOL, fixed_prefixes=self.fixed_prefixes
                )
                capture_module = "dflash_adsd_native_capture"
            contract.write_text(json.dumps(capture_config))
            bootstrap = self.output / "bootstrap"
            bootstrap.mkdir()
            # A failed bootstrap exits the process; Python's normal sitecustomize
            # error reporting alone would silently continue without instrumentation.
            (bootstrap / "sitecustomize.py").write_text(
                "import os, traceback\ntry:\n import native_evidence_budget\n"
                " native_evidence_budget.install_from_environment()\n"
                f" import {capture_module}\n"
                f" {capture_module}.install()\nexcept BaseException:\n"
                " traceback.print_exc()\n os._exit(78)\n"
            )
            env = inherit(adapter.environment())
            env["SPECDEC_DFLASH_CONSTRUCTION"] = str(contract.resolve())
            env["PYTHONPATH"] = str(bootstrap.resolve()) + os.pathsep + env["PYTHONPATH"]
            if self.serving_role is not None:
                (bootstrap / "sitecustomize.py").write_text(
                    "import os, traceback\ntry:\n import native_evidence_budget\n"
                    " native_evidence_budget.install_from_environment()\n"
                    "except BaseException:\n traceback.print_exc()\n os._exit(78)\n"
                )
            command = bound_command(self.assets)
            if self.serving_role == "target_only":
                command = adapter.prototype.old.base.server_command(speculative=False)
                command[command.index("--model-path") + 1] = self.assets["target"]["root"]
                command += ["--disable-cuda-graph", "--chunked-prefill-size", "8192"]
            command[command.index("--mem-fraction-static") + 1] = str(self.memory_fraction)
            (self.output / "command.json").write_text(json.dumps(command))
            self.server = subprocess.Popen(
                command,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            self.log = Log(self.server, self.output / "server.log", self.deadline)
            # Durable before waiting: parent can recover this independently grouped
            # server if the construction child is forcibly killed during native work.
            with (self.output / "owned-server.json").open("x") as stream:
                json.dump(
                    dict(
                        identity=process_identity(self.server.pid),
                        command=command,
                        package=str(self.package.resolve()),
                    ),
                    stream,
                )
                stream.flush()
                os.fsync(stream.fileno())
            adapter.prototype.old.base.wait_ready(self.server, self.deadline)
            info_dir = self.output / "server-info"
            info_dir.mkdir()
            raw = adapter.transport.bounded_server_info(
                "http://127.0.0.1:30000", info_dir, self.deadline
            )
            info = json.loads(raw)
            info = info.get("server_args", info)
            # Existing source/runtime audit retains its original fixed memory setting.
            # Check actual explicit construction setting before canonicalizing that one field.
            if info.get("mem_fraction_static") != self.memory_fraction:
                raise ValueError("resolved construction memory fraction differs")
            original = helpers().prototype.old.base.server_command(
                speculative=self.serving_role != "target_only"
            )
            checked = dict(info)
            checked["mem_fraction_static"] = float(
                original[original.index("--mem-fraction-static") + 1]
            )
            if self.serving_role == "target_only":
                if checked.get("model_path") != self.assets["target"]["root"]:
                    raise ValueError("ordinary target asset binding differs")
                checked["model_path"] = "Qwen/Qwen3.8-27B"
                adapter.prototype.old.audit_server(checked, speculative=False)
            else:
                audit_bound_server(checked, self.assets)
            return self
        except BaseException as error:
            self.__exit__(type(error), error, error.__traceback__)
            raise

    def request(self, request: Any, *, eos_ids: list[int]) -> dict[str, Any]:
        import torch
        from eagle3_search_lifecycle import http_request

        if (
            self.server is None
            or self.server.poll() is not None
            or request.request_id in self.requests
        ):
            raise ValueError("request requires live owned server and fresh identity")
        self.requests.add(request.request_id)
        before = set(self.traces.glob("*.json"))
        directory = self.output / f"request-{len(self.requests):06d}"
        reply = http_request(
            "POST", "/generate", request.payload(), deadline=self.deadline, output=directory
        )
        if reply.status != 200:
            raise RuntimeError("native candidate HTTP failure; raw response retained")
        observation = parse_native_observation(
            json.loads(reply.body),
            request=request,
            latency_s=reply.elapsed_s,
            require_speculation=False,
        )
        if self.serving_role is not None:
            return dict(observation=observation)
        records = []
        actor = None
        for sidecar in sorted(set(self.traces.glob("*.json")) - before):
            pin = json.loads(sidecar.read_bytes())
            path = self.traces / pin["tensor"]
            if (
                path.parent != self.traces
                or path.is_symlink()
                or sidecar.is_symlink()
                or hashlib.sha256(path.read_bytes()).hexdigest() != pin["sha256"]
            ):
                raise ValueError("candidate raw trace closure differs")
            current_actor = sidecar.name.split("-")[0]
            if actor is not None and actor != current_actor:
                raise ValueError("multiple native capture actors unsupported")
            actor = current_actor
            record = torch.load(path, map_location="cpu", weights_only=True)
            if (
                pin["request_id"] != request.request_id
                or record["request_id"] != request.request_id
            ):
                raise ValueError("foreign native candidate trace")
            if record.get("kind") == "conditional_draft":
                tables = []
                for reference in record["rotary_table_references"]:
                    key = (reference["tensor"], reference["sha256"])
                    if key not in self.table_cache:
                        table_path = self.traces / key[0]
                        if (
                            table_path.parent != self.traces
                            or table_path.is_symlink()
                            or hashlib.sha256(table_path.read_bytes()).hexdigest() != key[1]
                        ):
                            raise ValueError("native rotary table archive differs")
                        self.table_cache[key] = torch.load(
                            table_path, map_location="cpu", weights_only=True
                        )
                    tables.append(self.table_cache[key])
                record["rotary_tables"] = tables
            records.append(record)
        if self.fixed_prefixes is not None:
            plan = self.fixed_prefixes[request.request_id]
            target = [r for r in records if r.get("kind") == "target_prefill"]
            draft = [r for r in records if r.get("kind") == "conditional_draft"]
            if len(target) != 1 or len(draft) != (1 if plan["anchor"] is not None else 0):
                raise ValueError(
                    "fixed-prefix native conditional coverage missing; "
                    "natural stops are not extended"
                )
            if any(r["input_ids"] != list(request.input_ids) for r in records):
                raise ValueError("native conditional prefix differs")
            return dict(
                observation=observation,
                conditional_target=target[0],
                conditional_draft=draft[0] if draft else None,
            )
        blocks = map_blocks(request, observation, records, eos_ids=eos_ids)
        return dict(
            observation=observation,
            verify_blocks=blocks,
            native_target_logits=[r["next_token_logits"] for r in records],
        )

    def __exit__(self, kind: Any, error: Any, traceback: Any) -> bool:
        adapter = helpers()
        errors = []
        actions: list[Any] = [lambda: stop_owned(self.server, self.deadline)]
        if self.log is not None:
            actions.append(self.log.close)
        if self.package is not None:
            actions += [
                lambda: adapter.prototype.diagnostic.restore_baseline(
                    self.package, self.output / "patches", self.applied
                ),
                lambda: adapter.prototype.old.audit_native_sources(
                    self.package, self.output / "native-after"
                ),
            ]
        for action in actions:
            try:
                action()
            except BaseException as secondary:
                errors.append(secondary)
        if error is not None:
            for cleanup_error in errors:
                error.__dict__.setdefault("__notes__", []).append(
                    "native cleanup: " + repr(cleanup_error)
                )
        elif errors:
            raise errors[0]
        return False

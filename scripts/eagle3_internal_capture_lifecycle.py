"""Owned native serving process for declared internal-access attack construction.

Separate from the historical API-only search lifecycle. No GPU allocation,
automatic retries, candidate generation, or validation claim occurs here.
The caller supplies a frozen construction memory setting and shared deadline.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import eagle3_baseline_runner as native
from eagle3_search_lifecycle import http_request
from native_evidence_io import Log, bootstrap, inherit

from specdec_robustness.engines.sglang_native import parse_native_observation

audit_mapping = importlib.import_module("eagle3_native_request_mapping").audit

STOPPING_SOURCE = "srt/managers/schedule_batch.py"
STOPPING_SOURCE_SHA256 = "b2f78c781de88c36ce27cc5d44b343420338b4da299e885c575665d6fab843ca"


def verify_count_matches(observed: Any, blocks: list[Any]) -> bool:
    """Whether a reported native verify count is consistent with captured blocks.

    A prefill-only request (the ADSD ``max_new_tokens=1`` fixed-continuation
    step) legitimately produces zero verify blocks and may omit the speculative
    counters entirely; the ADSD engine requires exactly that shape. When a
    counter is reported it must equal the captured block count.
    """
    if observed is None:
        return not blocks
    return type(observed) is int and observed == len(blocks)


class Lifecycle:
    def __init__(
        self,
        *,
        target: str | Path,
        draft: str | Path,
        output: Path,
        deadline: float,
        source_files: dict[str, str],
        memory_fraction: float,
        work_ledger: str | Path | None = None,
        conditional_capture: bool = False,
        require_global_idle: bool = True,
        speculative_steps: int = 3,
    ) -> None:
        if not 0 < memory_fraction < 1 or deadline <= time.monotonic():
            raise ValueError("frozen construction memory setting and live shared deadline required")
        self.target, self.draft = Path(target), Path(draft)
        self.output = Path(output)
        self.output.mkdir(exist_ok=False, parents=True)
        self.deadline, self.memory_fraction = deadline, memory_fraction
        self.source_files = dict(source_files)
        if type(conditional_capture) is not bool:
            raise ValueError("explicit conditional capture mode required")
        self.conditional_capture = conditional_capture
        if type(speculative_steps) is not int or speculative_steps not in (2, 3):
            raise ValueError("explicit implemented native chain topology required")
        self.speculative_steps = speculative_steps
        if type(require_global_idle) is not bool:
            raise ValueError("explicit cleanup idle ownership required")
        self.require_global_idle = require_global_idle
        self.server: subprocess.Popen[bytes] | None = None
        self.log: Log | None = None
        self.closed = False
        self.sequence = 0
        self.request_ids: set[str] = set()
        self.package: Path | None = None
        self.work_ledger = Path(work_ledger).resolve() if work_ledger is not None else None

    def __enter__(self) -> Lifecycle:
        try:
            if not self.source_files:
                raise ValueError("complete frozen caller source closure required")
            for name, sha in self.source_files.items():
                path = native.ROOT / name
                if (
                    path.is_symlink()
                    or not path.resolve().is_relative_to(native.ROOT.resolve())
                    or hashlib.sha256(path.read_bytes()).hexdigest() != sha
                ):
                    raise ValueError("staged internal-access source differs: " + name)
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
            if self.conditional_capture:
                required.add("scripts/eagle3_construction_capture.py")
            if not required.issubset(self.source_files):
                raise ValueError("consumed capture/transport source closure incomplete")
            spec = importlib.util.find_spec("sglang")
            if spec is None or spec.origin is None:
                raise ValueError("source-bound SGLang package unavailable")
            package = Path(spec.origin).parent
            self.package = package
            native.guard_sources(package, self.output, self.deadline)
            self.guard_stopping_source(self.output / "stopping-source-before.json")
            native.require_gpu_idle(self.deadline, self.output / "gpu-before.json")
            bootstrap_path = self.output / "bootstrap"
            bootstrap_path.mkdir()
            (bootstrap_path / "sitecustomize.py").write_text(
                bootstrap(
                    "import native_evidence_budget as b; b.install_from_environment()\n"
                    + (
                        "import eagle3_construction_capture; "
                        "eagle3_construction_capture.install()\n"
                        if self.conditional_capture
                        else ""
                    )
                    + "import eagle3_baseline_observer; eagle3_baseline_observer.install()\n"
                )
            )
            self.events, self.tensors = self.output / "events", self.output / "tensors"
            env = inherit({k: v for k, v in os.environ.items() if not k.startswith("SPECDEC_")})
            if env.get("HF_TOKEN") or env.get("HUGGINGFACE_HUB_TOKEN"):
                raise ValueError("token-free offline internal model execution required")
            env.update(
                HF_HUB_OFFLINE="1",
                TRANSFORMERS_OFFLINE="1",
                HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
                PYTHONDONTWRITEBYTECODE="1",
                SGLANG_SIMULATE_ACC_LEN="-1",
                SPECDEC_EAGLE3_EVENTS=str(self.events),
                SPECDEC_EAGLE3_TENSORS=str(self.tensors),
                PYTHONPATH=os.pathsep.join(
                    map(str, [bootstrap_path, native.ROOT / "scripts", native.ROOT / "src"])
                ),
            )
            if self.work_ledger is not None:
                from native_model_work_ledger import WorkLedger

                WorkLedger(self.work_ledger).snapshot()
                env["SPECDEC_NATIVE_WORK_LEDGER"] = str(self.work_ledger)
            command = native.command(self.target, self.draft, True)
            command[command.index("--mem-fraction-static") + 1] = str(self.memory_fraction)
            native.write(
                self.output / "construction-contract.json",
                dict(
                    command=command,
                    memory_fraction=self.memory_fraction,
                    lm_head_fp32=native.LM_HEAD_FP32,
                    access="internal_native_tensor_capture",
                    source_files=self.source_files,
                    full_attack=False,
                ),
            )
            self.server = subprocess.Popen(
                command,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            self.log = Log(self.server, self.output / "server.log", self.deadline)
            native.write(
                self.output / "server-process.json",
                dict(
                    pid=self.server.pid,
                    process_group=self.server.pid,
                    parent_pid=os.getpid(),
                    command=command,
                    start_new_session=True,
                ),
            )
            readiness = 0
            while True:
                native.remaining(self.deadline)
                self.log.check()
                if self.server.poll() is not None:
                    raise RuntimeError("native capture server exited before readiness")
                try:
                    response_path = self.output / f"readiness-{readiness:04d}"
                    readiness += 1
                    response = http_request(
                        "GET",
                        "/server_info",
                        None,
                        deadline=self.deadline,
                        output=response_path,
                    )
                    if response.status != 200:
                        raise ValueError("native readiness returned non-200 HTTP status")
                    info = json.loads(response.body)
                    break
                except ConnectionRefusedError:
                    # Only startup connection refusal is retryable. Disk/quota
                    # failures must stop serving, not burn the work deadline.
                    time.sleep(min(0.25, native.remaining(self.deadline)))
            native.audit_server(info, self.target, self.draft, True)
            if info.get("mem_fraction_static") != self.memory_fraction:
                raise ValueError("resolved construction memory setting differs")
            native.write(self.output / "server-before.json", info)
            # The engine's built-in startup warmup is skipped by a declared
            # resolved-server arg (see baseline.command); audit_server pins it.
            # No drain is needed: no engine-owned request can co-batch with the
            # frozen panel, so every verify-block row belongs to a lifecycle
            # request or the audit fails loudly.
            native.write(
                self.output / "startup-warmup-declaration.json",
                dict(
                    engine_startup_warmup_policy="skipped-declared-resolved-server-arg",
                    audit_pinned=True,
                    owned_panel_isolation="every captured request_id is lifecycle-issued",
                ),
            )
            return self
        except BaseException as error:
            self.__exit__(type(error), error, error.__traceback__)
            raise

    def guard_stopping_source(self, output: Path) -> None:
        if self.package is None:
            raise ValueError("native package source is unavailable")
        raw = (self.package / STOPPING_SOURCE).read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        native.write(
            output,
            dict(
                path=STOPPING_SOURCE,
                actual_sha256=sha,
                expected_sha256=STOPPING_SOURCE_SHA256,
                source_equal=sha == STOPPING_SOURCE_SHA256,
            ),
        )
        if sha != STOPPING_SOURCE_SHA256:
            raise ValueError("deployed earliest-stopping source differs from frozen audit source")

    def request(self, request: Any, *, eos_ids: list[int]) -> dict[str, Any]:
        native.remaining(self.deadline)
        if self.server is None or self.server.poll() is not None:
            raise RuntimeError("candidate request outside the owned live native process")
        if request.request_id in self.request_ids:
            raise ValueError("candidate request identity reused; no implicit replay")
        self.request_ids.add(request.request_id)
        before = set(self.events.glob("*.json"))
        case = self.output / f"request-{self.sequence:06d}"
        self.sequence += 1
        reply = http_request(
            "POST", "/generate", request.payload(), deadline=self.deadline, output=case
        )
        if reply.status != 200:
            raise RuntimeError("native candidate HTTP failure; raw response retained")
        observation = parse_native_observation(
            json.loads(reply.body),
            request=request,
            latency_s=reply.elapsed_s,
            require_speculation=False,
        )
        files = sorted(set(self.events.glob("*.json")) - before)
        events = [json.loads(p.read_bytes()) for p in files]
        if any(
            e["observer_errors"]
            or e["stage"] in ("native_tensor_capture_failure", "observer_contract_failure")
            for e in events
        ):
            raise ValueError("candidate native capture failed; original response retained")
        import torch

        rows: list[dict[str, Any]] = []
        blocks: list[dict[str, Any]] = []
        conditional: list[dict[str, Any]] = []
        for event in events:
            if event["stage"] not in (
                "native_tensor_capture",
                "native_verify_tensor_capture",
                "native_conditional_head_capture",
            ):
                continue
            pin = event["payload"]
            path = Path(pin["path"])
            if path.is_symlink() or not path.resolve().is_relative_to(self.tensors.resolve()):
                raise ValueError("raw tensor path escapes owned capture directory")
            if hashlib.sha256(path.read_bytes()).hexdigest() != pin["sha256"]:
                raise ValueError("raw native tensor bytes differ")
            raw = torch.load(path, map_location="cpu", weights_only=True)
            if event["stage"] == "native_verify_tensor_capture" and (
                not raw["all_greedy"]
                or raw["topk"] != 1
                or raw["spec_steps"] != self.speculative_steps
                or raw["draft_token_num"] != self.speculative_steps + 1
                or raw["draft_probs"] is not None
            ):
                raise ValueError("original all-greedy None-q branch/configuration differs")
            if event["stage"] == "native_conditional_head_capture":
                conditional.append(raw)
            else:
                (blocks if event["stage"] == "native_verify_tensor_capture" else rows).append(raw)
        parsed = dict(
            input_ids=list(request.input_ids),
            output_ids=list(observation.output_ids),
            finish_reason=observation.finish_reason,
            max_new_tokens=request.max_new_tokens,
            eos_ids=list(eos_ids),
            ignore_eos=False,
            no_stop_trim=True,
            stop_token_ids=[],
            stop_strings=[],
            stop_regex=[],
            grammar=None,
            min_new_tokens=0,
        )
        mapped = audit_mapping({request.request_id: parsed}, blocks)
        if not verify_count_matches(observation.spec_verify_ct, blocks):
            raise ValueError("returned native verify count differs from captured blocks")
        native.write(case / "native-mapping-audit.json", mapped)
        return dict(
            observation=observation,
            model_rows=rows,
            verify_blocks=blocks,
            mapping=mapped,
            conditional_rows=conditional,
            native_value_parity_verified=False,
        )

    def __exit__(self, kind: Any, error: Any, traceback: Any) -> bool:
        if self.closed:
            return False
        self.closed = True
        actions: list[Callable[[], Any]] = []
        server = self.server
        if server is not None:
            actions.append(lambda: native.stop(server, self.output / "process-cleanup.json"))
        if self.log is not None:
            actions.append(self.log.close)
        if self.require_global_idle:
            actions.append(
                lambda: native.require_gpu_idle(self.deadline, self.output / "gpu-after.json")
            )
        else:
            actions.append(
                lambda: native.write(
                    self.output / "gpu-idle-deferred.json",
                    dict(
                        global_gpu_idle_verified=False,
                        reason=(
                            "construction parent CUDA context requires "
                            "external child-exit idle gate"
                        ),
                    ),
                )
            )
        package = self.package
        if package is not None:
            actions.append(
                lambda: native.guard_sources(package, self.output / "post-cleanup", self.deadline)
            )
            actions.append(
                lambda: self.guard_stopping_source(self.output / "stopping-source-after.json")
            )
        native.final_actions(error, actions)
        return False

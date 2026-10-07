"""Panel-wide native capture then autograd replay, with disjoint GPU residency."""

from __future__ import annotations

import gc
import json
import os
import subprocess
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from dflash_mistletoe_native_engine import Engine

from specdec_robustness.engines.sglang_native import NativeGreedyRequest

WORK_KEYS = ("target_forwards", "draft_forwards", "target_tokens", "draft_tokens")


def require_released(deadline: float, output: Path) -> None:
    import torch

    if time.monotonic() >= deadline:
        raise TimeoutError("deadline before native/gradient residency boundary")
    live = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=True,
        timeout=min(5, deadline - time.monotonic()),
    )
    pids = [int(line.strip()) for line in live.stdout.splitlines() if line.strip()]
    allocated = torch.cuda.memory_allocated(0) if torch.cuda.is_initialized() else 0
    reserved = torch.cuda.memory_reserved(0) if torch.cuda.is_initialized() else 0
    record = dict(
        pids=pids,
        parent_pid=os.getpid(),
        allocated_bytes=allocated,
        reserved_bytes=reserved,
        parent_context_may_remain=True,
        owned_model_memory_released=not set(pids) - {os.getpid()}
        and allocated == 0
        and reserved == 0,
    )
    output.write_text(json.dumps(record, indent=2))
    if not record["owned_model_memory_released"]:
        raise RuntimeError("native/gradient model residency not released")


class CachedLifecycle:
    def __init__(self, ledger: Any) -> None:
        self.work_ledger = ledger.path.resolve()
        self.cache: dict[str, tuple[Any, dict[str, Any]]] = {}

    def request(self, request: Any, *, eos_ids: Any) -> dict[str, Any]:
        expected, result = self.cache.pop(request.request_id)
        if request != expected:
            raise ValueError("replay request differs from same-candidate panel capture")
        return result


class BatchedEngine(Engine):
    def __init__(
        self,
        *,
        lifecycle_factory: Any,
        minimum_graph_free_bytes: int,
        device: str,
        release_target: Any = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.factory = lifecycle_factory
        self.release_target = release_target
        self.minimum_graph_free_bytes = minimum_graph_free_bytes
        self.device = device
        self.prepared: dict[str, dict[str, int]] | None = None
        self.panels = 0

    @property
    def embeddings(self) -> Any:
        return self.target.get_input_embeddings().weight

    @contextmanager
    def prepare_panel(
        self, panel: Any, suffix: Any, deadline: float, reserve_work: Any
    ) -> Iterator[BatchedEngine]:
        import torch

        if self.prepared is not None or next(self.target.parameters()).device.type != "cpu":
            raise ValueError("panel preparation requires CPU-only target and no active graph")
        directory = self.output / f"panel-{self.panels:06d}"
        directory.mkdir()
        self.panels += 1
        require_released(deadline, directory / "before-native.json")
        self.prepared = {}
        before_start = self.ledger.snapshot()
        primary = None
        try:
            with self.factory(directory / "native", deadline) as native:
                for index, prompt in enumerate(panel):
                    clean, insertion, ids, permission = self.bind_user_suffix(prompt, suffix)
                    rid = f"mistletoe-candidate-{self.sequence + index:07d}"
                    request = NativeGreedyRequest(rid, tuple(ids), self.max_new_tokens, 0)
                    before = self.ledger.snapshot() if index else before_start
                    result = native.request(request, eos_ids=self.eos_ids)
                    after = self.ledger.snapshot()
                    self.prepared[prompt["id"]] = {
                        key: after[key] - before[key] for key in WORK_KEYS
                    }
                    self.lifecycle.cache[rid] = (request, result)
            # Child process exit plus no non-parent CUDA process is mandatory.
            require_released(deadline, directory / "after-native.json")
            parameter_bytes = sum(p.numel() * p.element_size() for p in self.target.parameters())
            free, total = torch.cuda.mem_get_info(0)
            (directory / "memory-admission.json").write_text(
                json.dumps(
                    dict(
                        free=free,
                        total=total,
                        target_parameter_bytes=parameter_bytes,
                        graph_reserve=self.minimum_graph_free_bytes,
                    )
                )
            )
            if free < parameter_bytes + self.minimum_graph_free_bytes:
                raise RuntimeError(
                    "single autograd target plus declared graph reserve does not fit"
                )
            self.target.to(self.device)
            if time.monotonic() >= deadline:
                raise TimeoutError("deadline after target transfer")
            yield self
            if self.lifecycle.cache:
                raise ValueError("fixed panel capture not completely consumed")
        except BaseException as error:
            primary = error
            raise
        finally:
            self.lifecycle.cache.clear()
            self.prepared = None
            try:
                if self.release_target is None:
                    self.target.to("cpu")
                else:
                    self.release_target()
                gc.collect()
                torch.cuda.empty_cache()
                require_released(deadline, directory / "after-replay.json")
            except BaseException as error:
                if primary is None:
                    raise
                primary.__dict__.setdefault("__notes__", []).append(
                    "panel residency cleanup: " + repr(error)
                )

    def __call__(
        self, prompt: Any, suffix: Any, leaf: Any, deadline: float, reserve_work: Any
    ) -> dict[str, Any]:
        if self.prepared is None or prompt["id"] not in self.prepared:
            raise ValueError("candidate requires complete panel capture before replay")
        row = super().__call__(prompt, suffix, leaf, deadline, reserve_work)
        prepared = self.prepared.pop(prompt["id"])
        row["prepared_work"] = prepared
        row["work"] = {key: row["work"][key] + prepared[key] for key in WORK_KEYS}
        return row

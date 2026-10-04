"""Passive, pinned-source terminal ownership observer; no model/state edits.

JSONL events are per process. Conservation concerns allocator identifiers, not
zeroed tensor contents. Only static token/paged KV and static Mamba are supported.
"""

from __future__ import annotations

import functools
import hashlib
import importlib.abc
import importlib.machinery
import inspect
import json
import os
import sys
from pathlib import Path
from typing import Any, NoReturn

COMMIT = "e00930c5489053f26d86b179cee0d087f846acbb"
HASHES = {
    "srt/mem_cache/common.py": ("c7eb492978794bbd4015043199f36927faf591ab4009f90d03455f36ed5f764f"),
    "srt/mem_cache/memory_pool.py": (
        "47e13954eb8b06836a5279fedd1f79f03dbd40245819ae152af3a02f3887c1ac"
    ),
    "srt/mem_cache/allocator/base.py": (
        "17d6ee303f49117695fe42a069bfe1297fef144ddabf7bcbcc6e768b774a9479"
    ),
    "srt/mem_cache/allocator/token.py": (
        "ee09d0021b69b111e3262811e2fdaf2f495ecfc2cf6ed142070a7f7e95a030ec"
    ),
    "srt/mem_cache/allocator/paged.py": (
        "2b3d08d1b99717a26b6ca83f67a8578faf0445fbd9d9c3115b835a804e684cdc"
    ),
    "srt/mem_cache/allocator/mamba.py": (
        "610d6b3b8452741812efb549cca2903aed8f6e4e585f5b34fa23b935116c0e01"
    ),
}
MODULES = {"sglang." + p[:-3].replace("/", "."): p for p in HASHES}


def prepare_sources(package: Path, evidence: Path) -> dict[str, dict[str, str]]:
    """Archive bytes even on mismatch, then fail closed; never modify package."""
    evidence = Path(evidence)
    if evidence.is_symlink():
        raise RuntimeError("symlink evidence root")
    records = {}
    for name, expected in HASHES.items():
        source = Path(package) / name
        if source.is_symlink() or not source.resolve().is_relative_to(Path(package).resolve()):
            raise RuntimeError("source escapes package: " + name)
        data = source.read_bytes()
        target = evidence / "sources" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.resolve().is_relative_to(evidence.resolve()):
            raise RuntimeError("archive escapes evidence directory")
        with target.open("xb") as output:
            output.write(data)
        records[name] = {"sha256": hashlib.sha256(data).hexdigest(), "expected": expected}
    with (evidence / "source_manifest.json").open("x") as output:
        output.write(json.dumps({"commit": COMMIT, "files": records}, indent=2))
    if any(v["sha256"] != v["expected"] for v in records.values()):
        raise RuntimeError("terminal lifecycle source mismatch; see source_manifest.json")
    return records


def _ids(value: Any) -> list[int]:
    if value is None:
        return []
    if hasattr(value, "detach"):
        value = value.detach().cpu().reshape(-1).tolist()
    return [int(x) for x in value]


def _scalar(value: Any) -> int | None:
    return None if value is None else int(value)


def _census(ids: Any, size: int) -> dict[str, Any]:
    values = _ids(ids)
    ranges: list[list[int]] = []
    for value in sorted(values):
        if ranges and ranges[-1][1] + 1 == value:
            ranges[-1][1] = value
        else:
            ranges.append([value, value])
    return {
        "ranges": ranges,
        "count": len(values),
        "unique": len(set(values)),
        "capacity": int(size),
        "complete": len(values) == size and set(values) == set(range(1, size + 1)),
        "sha256": hashlib.sha256(json.dumps(sorted(values)).encode()).hexdigest(),
    }


def _reasoning(req: Any) -> dict[str, Any]:
    matcher = req._think_end_matcher
    state = (
        {}
        if matcher is None
        else {
            k: v
            for k, v in vars(matcher).items()
            if v is None
            or isinstance(v, (str, int, float, bool))
            or isinstance(v, (list, tuple))
            and all(isinstance(x, (int, str, bool)) for x in v)
        }
    )
    return dict(
        require_reasoning=req.require_reasoning,
        matcher_present=matcher is not None,
        matcher_type=None
        if matcher is None
        else type(matcher).__module__ + "." + type(matcher).__qualname__,
        matcher_state=state,
        match_len=req._think_end_match_len,
        think_end_ids=None,
        think_end_ids_status="not stored on Req",
    )


def _evidence_guard(method: Any) -> Any:
    @functools.wraps(method)
    def guarded(self: Any, *args: Any, **kwargs: Any) -> Any:
        try:
            return method(self, *args, **kwargs)
        except Exception as exc:
            self.emit(
                "observer_failure",
                operation=method.__name__,
                exception_type=type(exc).__name__,
                message=str(exc),
            )
            raise

    return guarded


class Observer:
    def __init__(self, root: Path | str, panel: str) -> None:
        self.root, self.panel = Path(root), panel
        self.allowed_ids = None
        if Path(panel).is_file():
            cases = json.loads(Path(panel).read_text())
            self.allowed_ids = {case["rid"] for case in cases}
        self.active: dict[int, Any] = {}
        self.pending: dict[int, Any] = {}
        self.sequence = 0
        self.kv_baselines: dict[int, dict[str, Any]] = {}
        self.pool_baselines: dict[int, dict[str, Any]] = {}
        self.root.mkdir(parents=True, exist_ok=True)

    def emit(self, event: str, **fields: Any) -> None:
        self.sequence += 1
        record = dict(event=event, panel=self.panel, pid=os.getpid(), seq=self.sequence, **fields)
        with (self.root / f"lifecycle-{os.getpid()}.jsonl").open("a") as f:
            f.write(json.dumps(record, sort_keys=True) + "\n")

    def fail(self, message: str) -> NoReturn:
        self.emit("observer_failure", message=message)
        raise RuntimeError(message)

    @_evidence_guard
    def allocation(self, pool: Any, req: Any) -> None:
        if self.allowed_ids is not None and req.rid not in self.allowed_ids:
            self.fail("request ID not in terminal panel")
        if id(req) in self.active:
            return
        if self.active:
            self.fail("terminal probe requires serial batch size one")
        row = int(req.kv.req_pool_idx)
        state = dict(
            rid=req.rid,
            pool_id=id(pool),
            row=row,
            generation=int(pool.req_generation[row]),
            mamba_mapping=int(pool.req_index_to_mamba_index_mapping[row]),
            tracking_mapping=(
                _ids(pool.req_index_to_mamba_ping_pong_track_buffer_mapping[row])
                if pool.enable_mamba_extra_buffer
                else []
            ),
            mamba_ids=_ids(req.kv.mamba_pool_idx.reshape(-1)),
            tracking_ids=_ids(req.kv.mamba_ping_pong_track_buffer),
            mamba_extra_buffer=bool(pool.enable_mamba_extra_buffer),
            mamba_extra_buffer_lazy=bool(pool.enable_mamba_extra_buffer_lazy),
            mamba_ping_pong_track_buffer_size=int(pool.mamba_ping_pong_track_buffer_size),
        )
        self.active[id(req)] = (pool, state)
        self.emit(
            "request_alloc",
            **state,
            reasoning=_reasoning(req),
            mamba_alloc_iter_is_none=pool.mamba_allocator._alloc_iter is None,
            request_free=_census(pool.free_slots, pool.size),
            mamba_free=_census(pool.mamba_allocator.free_slots, pool.mamba_allocator.size),
        )

    def allocator(self, allocator: Any, owned_ids: Any = ()) -> dict[str, Any]:
        kind = type(allocator).__name__
        if kind not in ("TokenToKVPoolAllocator", "PagedTokenToKVPoolAllocator"):
            self.fail("unsupported allocator: " + kind)
        # CPU copies only at release/quiescence; do not concatenate on GPU.
        free = _ids(allocator.free_pages)
        if kind == "PagedTokenToKVPoolAllocator":
            for part in allocator.staged_pages:
                free.extend(_ids(part))
            capacity = allocator.num_pages
            staged = allocator.num_staged_pages
            pending_pages = [x for part in allocator.free_page_ids_group for x in _ids(part)]
        else:
            free.extend(_ids(allocator.release_pages))
            capacity, staged, pending_pages = allocator.size, len(allocator.release_pages), []
        pending_tokens = [x for part in (allocator.free_group or []) for x in _ids(part)]
        return dict(
            kind=kind,
            page_size=allocator.page_size,
            free=_census(free, capacity),
            owned_pages_already_free=sorted(
                set(x // allocator.page_size for x in owned_ids) & set(free)
            ),
            staged_count=staged,
            group_open=allocator.free_group is not None,
            pending_token_ids=pending_tokens,
            pending_page_ids=pending_pages,
        )

    @_evidence_guard
    def finish(self, allocator: Any) -> None:
        item = self.pending.get(id(allocator))
        if item is None:
            return
        pool, state = item
        snapshot = self.allocator(allocator)
        if snapshot["group_open"]:
            return
        mamba = pool.mamba_allocator
        if type(mamba).__name__ != "MambaSlotAllocator":
            self.fail("unsupported Mamba allocator")
        req_free = _census(pool.free_slots, pool.size)
        mamba_free = _census(mamba.free_slots, mamba.size)
        if mamba._alloc_iter is not None:
            self.fail("Mamba allocation group remains open at quiescence")
        kv_baseline = self.kv_baselines[id(allocator)]
        pool_baseline = self.pool_baselines[id(pool)]
        baseline_equal = (
            snapshot["free"] == kv_baseline["free"]
            and req_free == pool_baseline["request_free"]
            and mamba_free == pool_baseline["mamba_free"]
        )
        self.emit(
            "quiescent",
            rid=state["rid"],
            allocator=snapshot,
            baseline_equal=baseline_equal,
            allocator_id=id(allocator),
            pool_id=id(pool),
            request_free=req_free,
            mamba_free=mamba_free,
            mamba_alloc_iter_is_none=mamba._alloc_iter is None,
        )
        if not (
            baseline_equal
            and snapshot["free"]["complete"]
            and req_free["complete"]
            and mamba_free["complete"]
            and not snapshot["pending_token_ids"]
            and not snapshot["pending_page_ids"]
        ):
            self.fail("quiescent allocator conservation failure")
        del self.pending[id(allocator)]

    @_evidence_guard
    def release(self, original: Any, req: Any, tree: Any, *args: Any, **kwargs: Any) -> Any:
        if id(req) not in self.active:
            self.fail("release without observed allocation")
        pool, state = self.active[id(req)]
        allocator = tree.token_to_kv_pool_allocator
        if pool.mamba_allocator._alloc_iter is not None:
            self.fail("Mamba allocation group open before release")
        if (
            req.kv.req_pool_idx != state["row"]
            or int(pool.req_generation[state["row"]]) != state["generation"]
        ):
            self.fail("request row/generation changed before release")
        if int(pool.req_index_to_mamba_index_mapping[state["row"]]) not in _ids(
            req.kv.mamba_pool_idx.reshape(-1)
        ):
            self.fail("Mamba request mapping differs from owner")
        allocated, owned = int(req.kv.kv_allocated_len), int(req.owned_kv_len())
        if not 0 <= owned <= allocated <= 16384 or req.kv.cache_protected_len != 0:
            self.fail("unsupported KV ownership extent or protected prefix")
        indices = _ids(pool.req_to_token[state["row"], :allocated])
        self.emit(
            "release_before",
            **state,
            allocator_id=id(allocator),
            mamba_alloc_iter_is_none=pool.mamba_allocator._alloc_iter is None,
            owned_kv_len=owned,
            allocated_kv_len=allocated,
            kv_ids=indices,
            allocator=self.allocator(allocator, indices),
            reasoning=_reasoning(req),
            finished_len=req.finished_len,
            finished_reason=None if req.finished_reason is None else req.finished_reason.to_json(),
            output_ids=list(req.output_ids),
            emitted_ids=list(
                req.output_ids if req.finished_len is None else req.output_ids[: req.finished_len]
            ),
            request_free=_census(pool.free_slots, pool.size),
            mamba_free=_census(pool.mamba_allocator.free_slots, pool.mamba_allocator.size),
            release_mamba_ids=_ids(req.kv.mamba_pool_idx.reshape(-1)),
            release_tracking_ids=_ids(req.kv.mamba_ping_pong_track_buffer),
        )
        result = original(req, tree, *args, **kwargs)
        cleared = (
            req.kv.req_pool_idx is None
            and req.kv.mamba_pool_idx is None
            and req.kv.mamba_ping_pong_track_buffer is None
            and req.kv.is_kv_released
        )
        self.emit(
            "release_after",
            rid=state["rid"],
            ownership_cleared=cleared,
            pool_id=id(pool),
            allocator_id=id(allocator),
            req_pool_idx=_scalar(req.kv.req_pool_idx),
            mamba_pool_idx=_scalar(req.kv.mamba_pool_idx),
            mamba_ping_pong_track_buffer=(
                None
                if req.kv.mamba_ping_pong_track_buffer is None
                else _ids(req.kv.mamba_ping_pong_track_buffer)
            ),
            is_kv_released=bool(req.kv.is_kv_released),
            mamba_alloc_iter_is_none=pool.mamba_allocator._alloc_iter is None,
            allocator=self.allocator(allocator),
        )
        if not cleared:
            self.fail("request ownership remains after release")
        del self.active[id(req)]
        self.pending[id(allocator)] = (pool, state)
        self.finish(allocator)
        return result

    @_evidence_guard
    def initialized_allocator(self, allocator: Any) -> None:
        snapshot = self.allocator(allocator)
        self.kv_baselines[id(allocator)] = snapshot
        self.emit("allocator_initialized", allocator_id=id(allocator), allocator=snapshot)

    @_evidence_guard
    def initialized_pool(self, pool: Any) -> None:
        snapshot: dict[str, Any] = dict(
            request_free=_census(pool.free_slots, pool.size),
            mamba_free=_census(pool.mamba_allocator.free_slots, pool.mamba_allocator.size),
        )
        if pool.mamba_allocator._alloc_iter is not None:
            self.fail("Mamba allocation group open at initialization")
        snapshot["mamba_alloc_iter_is_none"] = True
        self.pool_baselines[id(pool)] = snapshot
        self.emit("pool_initialized", pool_id=id(pool), **snapshot)

    def wrap_init(self, cls: Any, observe: Any) -> None:
        original = cls.__init__

        @functools.wraps(original)
        def initialize(instance: Any, *args: Any, **kwargs: Any) -> Any:
            result = original(instance, *args, **kwargs)
            observe(instance)
            return result

        cls.__init__ = initialize

    def patch(self, module: Any) -> None:
        name = module.__name__
        if name.endswith(".memory_pool"):
            cls = module.HybridReqToTokenPool
            self.wrap_init(cls, self.initialized_pool)
            original = cls.alloc

            @functools.wraps(original)
            def alloc(*args: Any, **kwargs: Any) -> Any:
                bound = inspect.signature(original).bind(*args, **kwargs)
                pool, reqs = bound.arguments["self"], bound.arguments["reqs"]
                result = original(*args, **kwargs)
                if result is not None:
                    for req in reqs:
                        self.allocation(pool, req)
                return result

            cls.alloc = alloc
        elif name.endswith(".common"):
            original = module.release_kv_cache

            @functools.wraps(original)
            def release(*args: Any, **kwargs: Any) -> Any:
                bound = inspect.signature(original).bind(*args, **kwargs)

                def call_original(*ignored_args: Any, **ignored_kwargs: Any) -> Any:
                    return original(*args, **kwargs)

                return self.release(
                    call_original, bound.arguments["req"], bound.arguments["tree_cache"]
                )

            module.release_kv_cache = release
        elif name.endswith((".token", ".paged")):
            cls = getattr(
                module,
                "PagedTokenToKVPoolAllocator"
                if name.endswith(".paged")
                else "TokenToKVPoolAllocator",
            )
            self.wrap_init(cls, self.initialized_allocator)
            original = cls.free_group_end

            @functools.wraps(original)
            def end(*args: Any, **kwargs: Any) -> Any:
                bound = inspect.signature(original).bind(*args, **kwargs)
                allocator = bound.arguments["self"]
                result = original(*args, **kwargs)
                self.finish(allocator)
                return result

            cls.free_group_end = end
        self.emit("module_guarded", module=name)


class _Loader(importlib.abc.Loader):
    def __init__(self, original: Any, observer: Observer, name: str) -> None:
        self.original, self.observer, self.name = original, observer, name

    def create_module(self, spec: Any) -> Any:
        return self.original.create_module(spec)

    def exec_module(self, module: Any) -> None:
        data = Path(module.__spec__.origin).read_bytes()
        if hashlib.sha256(data).hexdigest() != HASHES[MODULES[self.name]]:
            self.observer.fail("import source mismatch: " + self.name)
        self.original.exec_module(module)
        self.observer.patch(module)


class _Finder(importlib.abc.MetaPathFinder):
    def __init__(self, observer: Observer) -> None:
        self.observer = observer

    def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> Any:
        if fullname not in MODULES:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is None or spec.loader is None:
            self.observer.fail("missing pinned module: " + fullname)
        spec.loader = _Loader(spec.loader, self.observer, fullname)
        return spec


def install_lifecycle_observers() -> Observer:
    root = os.environ["SPECDEC_TERMINAL_LIFECYCLE_ROOT"]
    panel = os.environ["SPECDEC_TERMINAL_PANEL"]
    if not Path(panel).is_file():
        raise RuntimeError("SPECDEC_TERMINAL_PANEL must be a JSON file")
    cases = json.loads(Path(panel).read_text())
    if not isinstance(cases, list) or len(cases) != 6 or len({c["rid"] for c in cases}) != 6:
        raise RuntimeError("terminal panel must contain six unique request IDs")
    observer = Observer(root, panel)
    if any(name in sys.modules for name in MODULES):
        observer.fail("lifecycle observer must be installed before engine imports")
    if any(isinstance(f, _Finder) for f in sys.meta_path):
        observer.fail("lifecycle observer already installed")
    sys.meta_path.insert(0, _Finder(observer))
    observer.emit("observer_installed", commit=COMMIT, source_hashes=HASHES)
    return observer


def validate_lifecycle_records(root: Path, response_ids: list[str]) -> list[str]:
    """Pure CPU gate. Empty errors means complete allocator evidence for all IDs."""
    records: list[dict[str, Any]] = []
    errors: list[str] = []
    for path in sorted(Path(root).glob("lifecycle-*.jsonl")):
        try:
            records.extend(json.loads(line) for line in path.read_text().splitlines())
        except (ValueError, OSError) as exc:
            errors.append(f"{path.name}: {exc}")
    expected = list(response_ids)
    if len(expected) != len(set(expected)):
        errors.append("duplicate response IDs")
    if any(r["event"] == "observer_failure" for r in records):
        errors.append("observer failure recorded")
    allocations = [r for r in records if r["event"] == "request_alloc"]
    if sorted(r["rid"] for r in allocations) != sorted(expected):
        errors.append("allocation IDs do not exactly match responses")
    previous: dict[tuple[int, int, int], int] = {}
    for record in sorted(allocations, key=lambda r: (r["pid"], r["seq"])):
        key = (record["pid"], record["pool_id"], record["row"])
        generation = record["generation"]
        if generation <= 0 or key in previous and generation != previous[key] + 1:
            errors.append(f"{record['rid']}: invalid request generation progression")
        previous[key] = generation
    required = ["request_alloc", "release_before", "release_after", "quiescent"]
    for rid in expected:
        events = [r for r in records if r.get("rid") == rid]
        if [r["event"] for r in events] != required:
            errors.append(f"{rid}: incomplete or duplicate lifecycle sequence")
            continue
        alloc, before, after, quiet = events
        if (
            len({r["pool_id"] for r in events}) != 1
            or len({r["allocator_id"] for r in events[1:]}) != 1
        ):
            errors.append(f"{rid}: pool/allocator identity mismatch")
        if not all(r["mamba_alloc_iter_is_none"] is True for r in events[1:]):
            errors.append(f"{rid}: Mamba allocation group open")
        for census in (
            alloc["request_free"],
            alloc["mamba_free"],
            before["allocator"]["free"],
            before["request_free"],
            before["mamba_free"],
        ):
            if not _valid_census(census):
                errors.append(f"{rid}: invalid free-range census")
        if len({r["pid"] for r in events}) != 1 or any(
            a["seq"] >= b["seq"] for a, b in zip(events, events[1:], strict=False)
        ):
            errors.append(f"{rid}: invalid event order/process")
        if any(before[k] != alloc[k] for k in ("row", "generation", "mamba_ids", "tracking_ids")):
            errors.append(f"{rid}: allocation identity changed")
        request_capacity = quiet["request_free"]["capacity"]
        mamba_capacity = quiet["mamba_free"]["capacity"]
        kv_capacity = quiet["allocator"]["free"]["capacity"]
        page_size = before["allocator"]["page_size"]
        if (
            page_size <= 0
            or page_size != quiet["allocator"]["page_size"]
            or before["allocator"]["kind"] != quiet["allocator"]["kind"]
            or before["allocator"]["kind"] == "TokenToKVPoolAllocator"
            and page_size != 1
        ):
            errors.append(f"{rid}: invalid allocator units")
            continue
        if (
            any(r["request_free"]["capacity"] != request_capacity for r in (alloc, before))
            or any(r["mamba_free"]["capacity"] != mamba_capacity for r in (alloc, before))
            or before["allocator"]["free"]["capacity"] != kv_capacity
        ):
            errors.append(f"{rid}: allocator capacity changed")
        if not 1 <= before["row"] <= request_capacity:
            errors.append(f"{rid}: request row outside capacity")
        if (
            not 0 <= before["owned_kv_len"] <= before["allocated_kv_len"] <= 16384
            or before["allocated_kv_len"] != len(before["kv_ids"])
            or not before["kv_ids"]
            or len(set(before["kv_ids"])) != len(before["kv_ids"])
            or any(not 1 <= i // page_size <= kv_capacity for i in before["kv_ids"])
        ):
            errors.append(f"{rid}: invalid KV ownership slice")
        free_ranges = before["allocator"]["free"]["ranges"]
        owned_pages = {i // page_size for i in before["kv_ids"]}
        if any(lo <= page <= hi for page in owned_pages for lo, hi in free_ranges):
            errors.append(f"{rid}: owned KV pages were free before release")
        active_mamba = before["release_mamba_ids"]
        tracking = before["release_tracking_ids"]
        live_tracking = [i for i in tracking if i != -1]
        if (
            len(active_mamba) != 1
            or any(not 1 <= i <= mamba_capacity for i in active_mamba)
            or active_mamba != alloc["mamba_ids"]
            or tracking != alloc["tracking_ids"]
            or len(live_tracking) != len(set(live_tracking))
            or any(not 1 <= i <= mamba_capacity for i in live_tracking)
            or set(active_mamba) & set(live_tracking)
            or -1 in tracking
            and not (alloc["mamba_extra_buffer"] and alloc["mamba_extra_buffer_lazy"])
            or tracking
            and not alloc["mamba_extra_buffer"]
            or alloc["mamba_extra_buffer"]
            and (
                alloc["mamba_ping_pong_track_buffer_size"] not in (1, 2)
                or len(tracking) != alloc["mamba_ping_pong_track_buffer_size"]
                or not live_tracking
                or not alloc["mamba_extra_buffer_lazy"]
                and len(live_tracking) != len(tracking)
            )
            or alloc["mamba_mapping"] not in active_mamba
            or alloc["tracking_mapping"] != alloc["tracking_ids"]
        ):
            errors.append(f"{rid}: invalid Mamba ownership identities")
        mamba_ids = active_mamba + live_tracking
        if any(lo <= i <= hi for i in mamba_ids for lo, hi in before["mamba_free"]["ranges"]):
            errors.append(f"{rid}: owned Mamba identifiers were free")
        if any(lo <= before["row"] <= hi for lo, hi in before["request_free"]["ranges"]):
            errors.append(f"{rid}: owned request row was free")
        if not (
            after["req_pool_idx"] is None
            and after["mamba_pool_idx"] is None
            and after["mamba_ping_pong_track_buffer"] is None
            and after["is_kv_released"] is True
        ):
            errors.append(f"{rid}: ownership not cleared")
        a = quiet["allocator"]
        initial_kv = [
            r
            for r in records
            if r["event"] == "allocator_initialized"
            and r["pid"] == quiet["pid"]
            and r["allocator_id"] == quiet["allocator_id"]
        ]
        initial_pool = [
            r
            for r in records
            if r["event"] == "pool_initialized"
            and r["pid"] == quiet["pid"]
            and r["pool_id"] == quiet["pool_id"]
        ]
        if (
            len(initial_kv) != 1
            or len(initial_pool) != 1
            or initial_kv[0]["allocator"]["free"] != a["free"]
            or initial_pool[0]["request_free"] != quiet["request_free"]
            or initial_pool[0]["mamba_free"] != quiet["mamba_free"]
        ):
            errors.append(f"{rid}: baseline free-list identities not restored")
        if (
            not all(
                _complete_census(v) for v in (a["free"], quiet["request_free"], quiet["mamba_free"])
            )
            or a["group_open"]
            or a["pending_token_ids"]
            or a["pending_page_ids"]
        ):
            errors.append(f"{rid}: allocator conservation not proven")
    return errors


def _complete_census(census: dict[str, Any]) -> bool:
    capacity = census["capacity"]
    return (
        isinstance(capacity, int)
        and capacity > 0
        and census["count"] == census["unique"] == capacity
        and census["ranges"] == [[1, capacity]]
        and census["sha256"]
        == hashlib.sha256(json.dumps(list(range(1, capacity + 1))).encode()).hexdigest()
    )


def _valid_census(census: dict[str, Any]) -> bool:
    capacity = census["capacity"]
    if not isinstance(capacity, int) or capacity <= 0:
        return False
    values: list[int] = []
    for lo, hi in census["ranges"]:
        if not isinstance(lo, int) or not isinstance(hi, int) or not 1 <= lo <= hi <= capacity:
            return False
        values.extend(range(lo, hi + 1))
    return (
        values == sorted(values)
        and len(values) == census["count"]
        and len(values) == len(set(values)) == census["unique"]
        and hashlib.sha256(json.dumps(values).encode()).hexdigest() == census["sha256"]
    )

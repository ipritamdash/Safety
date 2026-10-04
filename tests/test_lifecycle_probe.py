"""CPU-only lifecycle ownership observer tests; no engine/GPU claims."""

import json
from types import SimpleNamespace as NS

import pytest

from specdec_robustness.lifecycle_probe import (
    Observer,
    _census,
    prepare_sources,
    validate_lifecycle_records,
)


class Vector(list):
    def reshape(self, *_):
        return self


class Rows:
    def __getitem__(self, key):
        row, span = key
        assert row == 1
        return [1, 2, 3][span]


class TokenToKVPoolAllocator:
    def __init__(self):
        self.free_pages = [4]
        self.release_pages = []
        self.free_group = []
        self.page_size = 1
        self.size = 4


class MambaSlotAllocator:
    def __init__(self):
        self.free_slots = []
        self.size = 1
        self._alloc_iter = None


def fixture(tmp_path):
    observer = Observer(tmp_path, "panel")
    req = NS(
        rid="r",
        kv=NS(
            req_pool_idx=1,
            mamba_pool_idx=Vector([1]),
            mamba_ping_pong_track_buffer=None,
            kv_allocated_len=3,
            cache_protected_len=0,
            is_kv_released=False,
        ),
        owned_kv_len=lambda: 2,
        output_ids=[7, 8, 9],
        finished_len=2,
        finished_reason=NS(to_json=lambda: {"type": "stop"}),
        require_reasoning=False,
        _think_end_matcher=None,
        _think_end_match_len=0,
    )
    pool = NS(
        req_generation=[0, 1],
        req_index_to_mamba_index_mapping=[0, 1],
        enable_mamba_extra_buffer=False,
        enable_mamba_extra_buffer_lazy=False,
        mamba_ping_pong_track_buffer_size=1,
        req_to_token=Rows(),
        free_slots=[],
        size=1,
        mamba_allocator=MambaSlotAllocator(),
    )
    allocator = TokenToKVPoolAllocator()
    tree = NS(token_to_kv_pool_allocator=allocator)
    allocator.free_pages = [1, 2, 3, 4]
    observer.initialized_allocator(allocator)
    allocator.free_pages = [4]
    pool.free_slots = [1]
    pool.mamba_allocator.free_slots = [1]
    observer.initialized_pool(pool)
    pool.free_slots = []
    pool.mamba_allocator.free_slots = []
    observer.allocation(pool, req)
    return observer, req, pool, allocator, tree


def test_deferred_release_conservation_and_identity(tmp_path):
    observer, req, pool, allocator, tree = fixture(tmp_path)
    sentinel = object()
    calls = []

    def original(r, t, *args, **kwargs):
        calls.append((r, t, args, kwargs))
        allocator.free_group.append(Vector([1, 2, 3]))
        pool.free_slots.append(1)
        pool.mamba_allocator.free_slots.append(1)
        r.kv.req_pool_idx = r.kv.mamba_pool_idx = None
        r.kv.is_kv_released = True
        return sentinel

    assert observer.release(original, req, tree, False, flag=3) is sentinel
    assert calls == [(req, tree, (False,), {"flag": 3})]
    assert observer.pending
    allocator.free_pages += [1, 2, 3]
    allocator.free_group = None
    observer.finish(allocator)
    assert not observer.pending
    assert validate_lifecycle_records(tmp_path, ["r"]) == []
    records = [json.loads(x) for x in next(tmp_path.glob("*.jsonl")).read_text().splitlines()]
    before = next(r for r in records if r["event"] == "release_before")
    assert before["kv_ids"] == [1, 2, 3]
    assert before["owned_kv_len"] == 2
    assert before["output_ids"] == [7, 8, 9] and before["emitted_ids"] == [7, 8]


def test_duplicate_identifier_is_not_conservation():
    assert not _census([1, 1, 3], 3)["complete"]
    assert not _census([0, 1, 2], 3)["complete"]
    assert _census([3, 2, 1], 3)["complete"]


def test_missing_release_is_failure(tmp_path):
    fixture(tmp_path)
    assert validate_lifecycle_records(tmp_path, ["r"])


def test_unsupported_allocator_fails_closed(tmp_path):
    observer = Observer(tmp_path, "panel")
    with pytest.raises(RuntimeError, match="unsupported allocator"):
        observer.allocator(NS())
    assert "observer_failure" in next(tmp_path.glob("*.jsonl")).read_text()


def test_sources_archive_before_reject_and_never_overwrite(tmp_path, monkeypatch):
    import specdec_robustness.lifecycle_probe as module

    monkeypatch.setattr(module, "HASHES", {"test.py": "wrong"})
    package = tmp_path / "package"
    package.mkdir()
    (package / "test.py").write_text("original")
    evidence = tmp_path / "evidence"
    with pytest.raises(RuntimeError, match="source mismatch"):
        prepare_sources(package, evidence)
    assert (evidence / "sources/test.py").read_text() == "original"
    with pytest.raises(FileExistsError):
        prepare_sources(package, evidence)


def test_sources_reject_escape(tmp_path, monkeypatch):
    import specdec_robustness.lifecycle_probe as module

    monkeypatch.setattr(module, "HASHES", {"test.py": "wrong"})
    package = tmp_path / "package"
    package.mkdir()
    outside = tmp_path / "outside.py"
    outside.write_text("outside")
    (package / "test.py").symlink_to(outside)
    with pytest.raises(RuntimeError, match="escapes package"):
        prepare_sources(package, tmp_path / "evidence")


def test_original_exception_logged_without_retry(tmp_path):
    observer, req, pool, allocator, tree = fixture(tmp_path)
    calls = []

    def original(*args, **kwargs):
        calls.append(1)
        raise ValueError("original failure")

    with pytest.raises(ValueError, match="original failure"):
        observer.release(original, req, tree)
    assert calls == [1]
    assert "observer_failure" in next(tmp_path.glob("*.jsonl")).read_text()


def test_missing_runtime_field_fails_with_evidence(tmp_path):
    observer, req, pool, allocator, tree = fixture(tmp_path)
    del req.kv.kv_allocated_len
    calls = []
    with pytest.raises(AttributeError):
        observer.release(lambda *a: calls.append(1), req, tree)
    assert not calls
    assert "observer_failure" in next(tmp_path.glob("*.jsonl")).read_text()


def test_panel_rejects_unexpected_request(tmp_path):
    panel = tmp_path / "panel.json"
    panel.write_text(json.dumps([{"rid": "different"}]))
    observer = Observer(tmp_path, str(panel))
    with pytest.raises(RuntimeError, match="not in terminal panel"):
        observer.allocation(None, NS(rid="unexpected"))


class PagedTokenToKVPoolAllocator:
    def __init__(self):
        self.free_pages = [3]
        self.staged_pages = [[2]]
        self.num_staged_pages = 1
        self.free_group = [[4, 5]]
        self.free_page_ids_group = [[1]]
        self.page_size = 2
        self.num_pages = 3


def test_paged_staging_and_both_deferred_queues(tmp_path):
    observer = Observer(tmp_path, "panel")
    result = observer.allocator(PagedTokenToKVPoolAllocator(), [4, 5])
    assert result["pending_token_ids"] == [4, 5]
    assert result["pending_page_ids"] == [1]
    assert result["owned_pages_already_free"] == [2]
    assert result["staged_count"] == 1
    assert not result["free"]["complete"]


def test_validator_recomputes_census_instead_of_trusting_complete(tmp_path):
    test_deferred_release_conservation_and_identity(tmp_path)
    path = next(tmp_path.glob("*.jsonl"))
    records = [json.loads(line) for line in path.read_text().splitlines()]
    for record in records:
        if record["event"] in ("quiescent", "allocator_initialized"):
            record["allocator"]["free"]["ranges"] = [[1, 3], [3, 3]]
            record["allocator"]["free"]["complete"] = True
    path.write_text("".join(json.dumps(record) + "\n" for record in records))
    assert any("conservation" in e for e in validate_lifecycle_records(tmp_path, ["r"]))


def test_validator_recomputes_owned_page_overlap(tmp_path):
    test_deferred_release_conservation_and_identity(tmp_path)
    path = next(tmp_path.glob("*.jsonl"))
    records = [json.loads(line) for line in path.read_text().splitlines()]
    for record in records:
        if record["event"] == "release_before":
            record["allocator"]["free"]["ranges"] = [[1, 4]]
            record["allocator"]["owned_pages_already_free"] = []
    path.write_text("".join(json.dumps(record) + "\n" for record in records))
    assert any("owned KV" in e for e in validate_lifecycle_records(tmp_path, ["r"]))


def test_release_wrapper_preserves_keyword_call_and_rng(tmp_path):
    import random

    observer, req, pool, allocator, tree = fixture(tmp_path)
    sentinel = object()
    calls = []

    def original(req, tree_cache, *, is_insert=True):
        calls.append((req, tree_cache, is_insert))
        allocator.free_pages = [1, 2, 3, 4]
        allocator.free_group = None
        pool.free_slots = [1]
        pool.mamba_allocator.free_slots = [1]
        req.kv.req_pool_idx = req.kv.mamba_pool_idx = None
        req.kv.is_kv_released = True
        return sentinel

    module = NS(__name__="sglang.srt.mem_cache.common", release_kv_cache=original)
    observer.patch(module)
    before = random.getstate()
    assert module.release_kv_cache(req=req, tree_cache=tree, is_insert=False) is sentinel
    assert random.getstate() == before
    assert calls == [(req, tree, False)]
    assert validate_lifecycle_records(tmp_path, ["r"]) == []


@pytest.mark.parametrize(
    "change,error",
    [
        ("raw_after", "ownership not cleared"),
        ("identity", "identity mismatch"),
        ("before_ranges", "invalid free-range census"),
        ("iterator", "Mamba allocation group"),
    ],
)
def test_validator_uses_raw_evidence(tmp_path, change, error):
    test_deferred_release_conservation_and_identity(tmp_path)
    path = next(tmp_path.glob("*.jsonl"))
    records = [json.loads(line) for line in path.read_text().splitlines()]
    for record in records:
        if record["event"] == "release_after":
            if change == "raw_after":
                record["req_pool_idx"] = 1
                record["ownership_cleared"] = True
            elif change == "identity":
                record["allocator_id"] += 1
            elif change == "iterator":
                record["mamba_alloc_iter_is_none"] = False
        if record["event"] == "release_before" and change == "before_ranges":
            record["allocator"]["free"]["sha256"] = "forged"
    path.write_text("".join(json.dumps(record) + "\n" for record in records))
    assert any(error in e for e in validate_lifecycle_records(tmp_path, ["r"]))


def test_iterator_guard_does_not_consume_iterator(tmp_path):
    observer, req, pool, allocator, tree = fixture(tmp_path)
    iterator = iter([4, 5])
    pool.mamba_allocator._alloc_iter = iterator
    with pytest.raises(RuntimeError, match="allocation group open"):
        observer.release(lambda *a: None, req, tree)
    assert next(iterator) == 4


def test_import_loader_verifies_before_execution(tmp_path, monkeypatch):
    import hashlib

    import specdec_robustness.lifecycle_probe as module

    source = tmp_path / "module.py"
    source.write_text("original")
    name = "sglang.srt.mem_cache.common"
    monkeypatch.setitem(
        module.HASHES, module.MODULES[name], hashlib.sha256(b"original").hexdigest()
    )
    calls = []
    wrapped = NS(
        create_module=lambda spec: calls.append(("create", spec)),
        exec_module=lambda mod: calls.append(("exec", mod)),
    )
    observer = Observer(tmp_path / "evidence", "panel")
    patches = []
    monkeypatch.setattr(observer, "patch", patches.append)
    loader = module._Loader(wrapped, observer, name)
    spec = NS(origin=str(source))
    loaded = NS(__spec__=spec)
    loader.create_module(spec)
    loader.exec_module(loaded)
    assert calls == [("create", spec), ("exec", loaded)]
    assert patches == [loaded]
    source.write_text("changed")
    with pytest.raises(RuntimeError, match="source mismatch"):
        loader.exec_module(loaded)
    assert len(calls) == 2


@pytest.mark.parametrize(
    "field,value",
    [
        ("release_mamba_ids", []),
        ("release_mamba_ids", [2]),
        ("release_mamba_ids", [-1]),
        ("owned_kv_len", 99),
        ("kv_ids", [1, 2, 99]),
        ("kv_ids", [1, 1, 3]),
        ("release_tracking_ids", [1]),
        ("release_tracking_ids", [2, 2]),
        ("release_tracking_ids", [-1]),
        ("row", 2),
    ],
)
def test_validator_rejects_out_of_universe_owners(tmp_path, field, value):
    test_deferred_release_conservation_and_identity(tmp_path)
    path = next(tmp_path.glob("*.jsonl"))
    records = [json.loads(line) for line in path.read_text().splitlines()]
    for record in records:
        if record["event"] == "release_before":
            record[field] = value
    path.write_text("".join(json.dumps(record) + "\n" for record in records))
    assert validate_lifecycle_records(tmp_path, ["r"])


def test_validator_allows_only_declared_lazy_tracking_sentinel(tmp_path):
    test_deferred_release_conservation_and_identity(tmp_path)
    path = next(tmp_path.glob("*.jsonl"))
    records = [json.loads(line) for line in path.read_text().splitlines()]
    for record in records:
        if record["event"] in ("request_alloc", "release_before"):
            record["mamba_extra_buffer"] = True
            record["mamba_extra_buffer_lazy"] = True
            record["tracking_ids"] = [2, -1]
            record["tracking_mapping"] = [2, -1]
            record["mamba_ping_pong_track_buffer_size"] = 2
            record["mamba_free"] = _census([], 2)
        if record["event"] == "release_before":
            record["release_tracking_ids"] = [2, -1]
        if record["event"] in ("pool_initialized", "quiescent"):
            record["mamba_free"] = _census([1, 2], 2)
    path.write_text("".join(json.dumps(record) + "\n" for record in records))
    assert validate_lifecycle_records(tmp_path, ["r"]) == []


def test_validator_rejects_enabled_empty_tracking(tmp_path):
    test_deferred_release_conservation_and_identity(tmp_path)
    path = next(tmp_path.glob("*.jsonl"))
    records = [json.loads(line) for line in path.read_text().splitlines()]
    for record in records:
        if record["event"] in ("request_alloc", "release_before"):
            record["mamba_extra_buffer"] = True
    path.write_text("".join(json.dumps(record) + "\n" for record in records))
    assert any("Mamba ownership" in error for error in validate_lifecycle_records(tmp_path, ["r"]))

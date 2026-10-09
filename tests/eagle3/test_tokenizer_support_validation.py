"""Support validation keeps frozen admission while avoiding repeated Rust vocab scans."""

import importlib
import time
from pathlib import Path

import pytest


@pytest.fixture
def adapter(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    return importlib.import_module("eagle3_construction_adapter")


class Tokenizer:
    all_special_ids = [3, 7]

    def __init__(self):
        self.length_calls = 0

    def __len__(self):
        self.length_calls += 1
        return 10


@pytest.mark.parametrize("ids", [[], [0, 1, 9], [3], [7, 1], [10], [11, 3], [9, 9]])
def test_same_admission_as_original(adapter, ids):
    tokenizer = Tokenizer()
    expected_invalid = any(t >= len(tokenizer) for t in ids) or set(ids).intersection(
        tokenizer.all_special_ids
    )
    tokenizer.length_calls = 0
    if expected_invalid:
        with pytest.raises(ValueError, match="invalid/special"):
            adapter.validate_tokenizer_support(tokenizer, ids, time.monotonic() + 10)
    else:
        adapter.validate_tokenizer_support(tokenizer, ids, time.monotonic() + 10)
    assert tokenizer.length_calls == 1


def test_large_support_still_queries_size_once(adapter):
    tokenizer = Tokenizer()
    adapter.validate_tokenizer_support(tokenizer, [1] * 151655, time.monotonic() + 10)
    assert tokenizer.length_calls == 1


def test_expired_before_query(adapter):
    tokenizer = Tokenizer()
    with pytest.raises(TimeoutError):
        adapter.validate_tokenizer_support(tokenizer, [1], time.monotonic() - 1)
    assert tokenizer.length_calls == 0


def test_deadline_checked_after_size_query(adapter, monkeypatch):
    checks = iter([False, True])

    def check(_deadline):
        if next(checks):
            raise TimeoutError("expired during size query")

    monkeypatch.setattr(adapter, "check", check)
    tokenizer = Tokenizer()
    with pytest.raises(TimeoutError, match="during size"):
        adapter.validate_tokenizer_support(tokenizer, [1], 10)
    assert tokenizer.length_calls == 1

"""Malformed persisted budgets must fail before another reservation."""

import json
import time

import pytest
from native_model_work_ledger import KEYS, WorkLedger


@pytest.mark.parametrize("deadline", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_deadline_rejected_on_creation_and_reopen(tmp_path, deadline):
    path = tmp_path / "ledger.jsonl"
    limits = dict.fromkeys(KEYS, 10)
    with pytest.raises(ValueError):
        WorkLedger(path, limits=limits, deadline=deadline)
    assert not path.exists()
    path.write_text(json.dumps(dict(kind="contract", limits=limits, deadline=deadline)) + "\n")
    before = path.read_bytes()
    with pytest.raises(ValueError, match="invalid frozen budget"):
        WorkLedger(path)
    assert path.read_bytes() == before


@pytest.mark.parametrize("limit", [True, -1, 1.5, "10"])
def test_persisted_invalid_limits_fail_closed(tmp_path, limit):
    path = tmp_path / "ledger.jsonl"
    limits = dict.fromkeys(KEYS, 10)
    limits["target_forwards"] = limit
    path.write_text(
        json.dumps(dict(kind="contract", limits=limits, deadline=time.monotonic() + 30)) + "\n"
    )
    with pytest.raises(ValueError, match="invalid frozen budget"):
        WorkLedger(path)

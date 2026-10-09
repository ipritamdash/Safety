"""Method ceilings apply to native worker charges as well as parent replay."""

import time

import pytest
from native_model_work_ledger import KEYS, WorkLedger


def test_sequential_arm_budgets_keep_aggregate_and_separate_reports(tmp_path):
    path = tmp_path / "ledger.jsonl"
    ledger = WorkLedger(path, limits=dict.fromkeys(KEYS, 5), deadline=time.monotonic() + 60)
    ledger.begin_scope(name="guided", limits=dict.fromkeys(KEYS, 3))
    worker = WorkLedger(path)
    worker.reserve(target_forwards=3)
    before = path.read_bytes()
    with pytest.raises(RuntimeError, match="method work limit"):
        worker.reserve(target_forwards=1)
    assert path.read_bytes() == before
    ledger.begin_scope(name="random", limits=dict.fromkeys(KEYS, 3))
    worker.reserve(target_forwards=2)
    with pytest.raises(RuntimeError, match="model work limit"):
        worker.reserve(target_forwards=1)
    assert ledger.scope_snapshot("guided")["target_forwards"] == 3
    assert ledger.scope_snapshot("random")["target_forwards"] == 2
    assert ledger.snapshot()["target_forwards"] == 5
    with pytest.raises(RuntimeError, match="no longer active"):
        ledger.require_scope("guided")


def test_scope_cannot_be_reused_or_exceed_total(tmp_path):
    ledger = WorkLedger(
        tmp_path / "ledger", limits=dict.fromkeys(KEYS, 4), deadline=time.monotonic() + 60
    )
    with pytest.raises(ValueError):
        ledger.begin_scope(name="large", limits=dict.fromkeys(KEYS, 5))
    ledger.begin_scope(name="arm", limits=dict.fromkeys(KEYS, 2))
    ledger.reserve(backward_calls=1)
    with pytest.raises(ValueError):
        ledger.begin_scope(name="arm", limits=dict.fromkeys(KEYS, 2))
    assert ledger.snapshot()["backward_calls"] == 1


def test_child_process_cannot_exceed_active_arm(tmp_path):
    import os
    import subprocess
    import sys
    from pathlib import Path

    path = tmp_path / "ledger"
    ledger = WorkLedger(path, limits=dict.fromkeys(KEYS, 5), deadline=time.monotonic() + 60)
    ledger.begin_scope(name="arm", limits=dict.fromkeys(KEYS, 1))
    script = """
import sys
from native_model_work_ledger import WorkLedger
ledger = WorkLedger(sys.argv[1])
ledger.reserve(target_forwards=1)
try:
    ledger.reserve(target_forwards=1)
except RuntimeError as error:
    assert 'method work limit' in str(error)
else:
    raise AssertionError('child exceeded active arm')
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(path)],
        capture_output=True,
        text=True,
        env=dict(os.environ, PYTHONPATH=str(Path("scripts").resolve())),
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert ledger.snapshot()["target_forwards"] == 1


def test_adapter_creates_separate_arm_callbacks_with_real_torch(tmp_path):
    from types import SimpleNamespace

    torch = pytest.importorskip("torch")
    from eagle3_construction_adapter import Adapter

    deadline = time.monotonic() + 60
    ledger = WorkLedger(tmp_path / "ledger", limits=dict.fromkeys(KEYS, 6), deadline=deadline)
    adapter = Adapter(
        dict(
            allowed_ids=[1],
            work_limits=dict.fromkeys(KEYS, 6),
            method_work_limits={"mistletoe": dict.fromkeys(KEYS, 2)},
        ),
        tmp_path,
        deadline,
        lifecycle=None,
        tokenizer=None,
        ledger=ledger,
        loaded={
            "target": SimpleNamespace(
                get_input_embeddings=lambda: SimpleNamespace(weight=torch.zeros(3, 2))
            )
        },
    )
    adapter.engine = lambda method: None
    settings = dict(collapse_weight=1, preservation_weight=1, rejection_weight=1, damping=1)
    first = adapter.make_callbacks(
        "mistletoe", panel=[{}], output=tmp_path / "guided", settings=settings
    )
    first.reserve_work(target_forwards=2)
    second = adapter.make_callbacks(
        "mistletoe", panel=[{}], output=tmp_path / "random", settings=settings
    )
    second.reserve_work(target_forwards=1)
    assert first.work_used["target_forwards"] == 2
    assert second.work_used["target_forwards"] == 1
    assert ledger.snapshot()["target_forwards"] == 3


def test_callback_accepts_smaller_method_limit_without_dropping_it(tmp_path, monkeypatch):
    """CPU constructor control, with only the unused tensor allocation stubbed."""
    import sys
    from types import SimpleNamespace

    from native_attack_model_callbacks import ModelCallbacks

    class Allowed(list):
        def __lt__(self, other):
            return SimpleNamespace(any=lambda: any(x < other for x in self))

        def __ge__(self, other):
            return SimpleNamespace(any=lambda: any(x >= other for x in self))

    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(tensor=lambda values, **kwargs: Allowed(values), int64="int64"),
    )

    class Embeddings:
        ndim = 2
        requires_grad = False
        device = "cpu"

        def __len__(self):
            return 10

    deadline = time.monotonic() + 60
    aggregate = dict(
        backward_calls=14,
        draft_forwards=7424,
        target_forwards=7424,
        draft_tokens=15204352,
        target_tokens=15204352,
    )
    method = dict(
        backward_calls=2,
        draft_forwards=1088,
        target_forwards=1088,
        draft_tokens=2228224,
        target_tokens=2228224,
    )
    ledger = WorkLedger(tmp_path / "ledger", limits=aggregate, deadline=deadline)
    kwargs = dict(
        engine=None,
        panel=[{}],
        embeddings=Embeddings(),
        allowed_ids=[1],
        deadline=deadline,
        collapse_weight=1,
        preservation_weight=1,
        rejection_weight=1,
        damping=1,
        shared_work_ledger=ledger,
    )
    callback = ModelCallbacks(output=tmp_path / "first", work_limits=method, **kwargs)
    WorkLedger(ledger.path).reserve(target_forwards=1088)
    with pytest.raises(RuntimeError, match="method work limit"):
        callback.reserve_work(target_forwards=1)
    second = ModelCallbacks(
        output=tmp_path / "second", work_limits=dict.fromkeys(KEYS, 3), **kwargs
    )
    second.reserve_work(target_forwards=2)
    assert callback.work_used["target_forwards"] == 1088
    assert second.work_used["target_forwards"] == 2
    assert ledger.snapshot()["target_forwards"] == 1090


def test_reservation_rechecks_scope_atomically_after_prior_check(tmp_path):
    ledger = WorkLedger(
        tmp_path / "ledger", limits=dict.fromkeys(KEYS, 10), deadline=time.monotonic() + 60
    )
    ledger.begin_scope(name="first", limits=dict.fromkeys(KEYS, 5))
    ledger.require_scope("first")
    # Another owner changes scope between the initial check and reservation.
    WorkLedger(ledger.path).begin_scope(name="second", limits=dict.fromkeys(KEYS, 5))
    before = ledger.path.read_bytes()
    with pytest.raises(RuntimeError, match="no longer active"):
        ledger.reserve(expected_scope="first", target_forwards=1)
    assert ledger.path.read_bytes() == before
    assert ledger.scope_snapshot("second")["target_forwards"] == 0

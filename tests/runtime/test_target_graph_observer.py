"""No capture snapshots, native pass-through and raw recorder fault controls."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts"))
import target_graph_observer as observer


def test_inactive_worker_does_not_snapshot_or_change_native_result(tmp_path, monkeypatch):
    path = tmp_path / "control.json"
    path.write_text(json.dumps({"ready": False, "active": None, "generation": -1}))
    monkeypatch.setenv("SPECDEC_TARGET_GRAPH_CONTROL", str(path))
    calls = []
    result = object()

    class Worker:
        def forward_batch_generation(self, batch=None, *args, **kwargs):
            calls.append((batch, args, kwargs))
            return result

    monkeypatch.setattr(observer, "pin", lambda *a: None)
    monkeypatch.setattr(
        observer,
        "outside_capture",
        lambda: (_ for _ in ()).throw(AssertionError("capture check forbidden inactive")),
    )
    observer.install_worker(SimpleNamespace(TpModelWorker=Worker))
    assert Worker().forward_batch_generation("batch", 7, token=8) is result
    assert calls == [("batch", (7,), {"token": 8})]


def test_tensor_refuses_copy_during_capture(monkeypatch):
    monkeypatch.setattr(
        observer.importlib,
        "import_module",
        lambda n: SimpleNamespace(cuda=SimpleNamespace(is_current_stream_capturing=lambda: True)),
    )
    calls = []
    value = SimpleNamespace(detach=lambda: calls.append("detach"))
    with pytest.raises(ValueError, match="during capture"):
        observer.tensor(value)
    assert calls == []


def test_raw_recorder_exclusive_and_context_preserved(tmp_path, monkeypatch):
    monkeypatch.setenv("SPECDEC_TARGET_GRAPH_EVENTS", str(tmp_path))
    monkeypatch.setattr(observer, "_SEQ", 0)
    monkeypatch.setattr(observer, "_CONTEXT", {"rid": "r"})
    observer.record("stage", {"x": 1})
    data = json.loads(next(tmp_path.glob("*.json")).read_bytes())
    assert data == {"stage": "stage", "context": {"rid": "r"}, "payload": {"x": 1}}
    monkeypatch.setattr(observer, "_SEQ", 0)
    with pytest.raises(FileExistsError):
        observer.record("stage", {})
    assert observer._SEQ == 0


def test_oversized_native_logit_archives_contract_without_copy(tmp_path, monkeypatch):
    monkeypatch.setenv("SPECDEC_TARGET_GRAPH_EVENTS", str(tmp_path))
    monkeypatch.setattr(observer, "_SEQ", 0)
    monkeypatch.setattr(observer, "_CONTEXT", {"rid": "r"})
    monkeypatch.setattr(observer, "outside_capture", lambda: None)
    monkeypatch.setattr(observer.importlib, "import_module", lambda n: SimpleNamespace())
    copies = []
    value = SimpleNamespace(
        dtype="torch.float32",
        shape=(2, 248320),
        stride=lambda: (248320, 1),
        device="cuda:0",
        is_cuda=True,
        numel=lambda: 496640,
        element_size=lambda: 4,
        detach=lambda: copies.append("detach"),
    )
    with pytest.raises(ValueError, match="exceeds declared evidence bound"):
        observer.logits_evidence(value)
    assert copies == []
    contract = json.loads(next(tmp_path.glob("*.contract")).read_bytes())
    assert contract["shape"] == [2, 248320]
    record = json.loads(next(tmp_path.glob("*.json")).read_bytes())
    assert record["stage"] == "logits_unavailable"

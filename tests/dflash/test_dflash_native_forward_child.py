"""CPU mocked child orchestration controls, not actual native execution."""

from __future__ import annotations

import hashlib
import json
import time
from types import SimpleNamespace

import dflash_native_forward_child as child
import pytest


class Recorder:
    def __init__(self, output, deadline):
        output.mkdir()
        self.rows = []

    def tensor(self, name, value):
        self.rows.append(name)
        return value


class Capture:
    def __init__(self, worker, recorder, *args, **kwargs):
        self.worker = worker
        self.active = False
        self.undos = []
        self.append_count = self.forward_count = 1
        self.complete = True
        self.record = SimpleNamespace(
            values=dict.fromkeys(
                f"layer{i}.{field}"
                for i in range(5)
                for field in (
                    "qkv_before_norm_rope",
                    "rotary_cos_sin_cache",
                    "table_qk_norm_rope_branch_predicate",
                )
            )
        )
        self.cleanup_receipt = None

    def __enter__(self):
        self.active = True
        return self

    def replace(self, owner, name, value):
        original = getattr(owner, name)
        self.undos.append(lambda: setattr(owner, name, original))
        setattr(owner, name, value)

    def teardown(self, primary):
        self.active = False
        for undo in reversed(self.undos):
            undo()
        self.undos.clear()
        self.cleanup_receipt = {"restored": True, "scope": "CPU fixture"}

    def comparison_values(self):
        return dict.fromkeys(child.evidence.NATIVE_COMPARISON_NAMES, "raw")


class DFlashWorkerV2:
    def __init__(self):
        self.draft_model_runner = SimpleNamespace(forward=lambda batch: "native draft return")
        self.calls = []
        self.draft_model = SimpleNamespace(layers=[None] * 5)

    def forward_batch_generation(self, batch):
        self.calls.append("prefill" if batch.forward_mode.is_extend() else "decode")
        if batch.forward_mode.is_extend():
            return "native prefill return"
        returned = self.draft_model_runner.forward(batch)
        self.calls.append("original selector and verify")
        return returned


@pytest.fixture
def controller(tmp_path, monkeypatch):
    source = tmp_path / "mock-worker.py"
    source.write_bytes(b"CPU actor source")
    monkeypatch.setattr(child, "WORKER_SHA256", hashlib.sha256(source.read_bytes()).hexdigest())
    monkeypatch.setattr(child.evidence, "Recorder", Recorder)
    monkeypatch.setattr(child.observer, "WorkerCapture", Capture)
    monkeypatch.setattr(
        child, "linked_parameters", lambda *args: {"bound": {}, "links": {"actual_cpu_mock": True}}
    )
    monkeypatch.setattr(
        child,
        "eager_arrays",
        lambda *args: dict.fromkeys(child.evidence.NATIVE_COMPARISON_NAMES, "eager"),
    )
    monkeypatch.setattr(child.evidence, "compare", lambda *args: {"exact_equal": False})
    panel = {
        "cases": [
            {
                "id": str(i),
                "input_ids": [i],
                "proposal_positions": list(range(8, 16)),
                "perturbation": None,
            }
            for i in range(6)
        ]
    }
    output = tmp_path / "out"
    output.mkdir()
    c = child.Controller(panel, output, tmp_path, {}, {}, time.monotonic() + 30)
    original = DFlashWorkerV2.forward_batch_generation
    c.install(SimpleNamespace(__file__=str(source), DFlashWorkerV2=DFlashWorkerV2))
    yield c
    c.close()
    assert DFlashWorkerV2.forward_batch_generation is original


def batch(index, extend):
    return SimpleNamespace(
        reqs=[SimpleNamespace(rid="native-forward." + str(index), origin_input_ids=[index])],
        forward_mode=SimpleNamespace(is_extend=lambda: extend),
    )


def test_constructor_preserved_and_six_numeric_mismatches_retained(controller):
    constructor = DFlashWorkerV2.__init__
    worker = DFlashWorkerV2()
    for index in range(6):
        assert worker.forward_batch_generation(batch(index, True)) == "native prefill return"
        capture = controller.capture
        assert capture.active
        assert worker.forward_batch_generation(batch(index, False)) == "native draft return"
        assert capture.active is False
        assert controller.capture is None
        result = json.loads((controller.output / str(index) / "result.json").read_text())
        assert result["exact_forward_equal"] is False
        assert len(result["comparisons"]) == 43
    assert controller.completed == [str(i) for i in range(6)]
    assert DFlashWorkerV2.__init__ is constructor
    assert worker.calls == ["prefill", "decode", "original selector and verify"] * 6
    receipt = json.loads((controller.output / "class-restoration.json").read_text())
    assert receipt["restored"] and receipt["after_original_worker_return"]
    assert receipt["completed_case_ids"] == controller.completed
    assert controller.restore_class is None


def test_prefill_input_or_request_identity_mismatch_fails_raw(controller):
    worker = DFlashWorkerV2()
    b = batch(0, True)
    b.reqs[0].origin_input_ids = [999]
    with pytest.raises(ValueError, match="identity/input"):
        worker.forward_batch_generation(b)
    assert worker.calls == []
    failure = json.loads((controller.output / "failure.json").read_text())
    assert failure["completed"] == []


def test_native_error_restores_active_scope_and_preserves_object(controller):
    worker = DFlashWorkerV2()
    worker.forward_batch_generation(batch(0, True))
    capture = controller.capture
    primary = RuntimeError("native error")

    def fail(batch):
        raise primary

    # Fault inside native draft invocation, under the installed instance handoff.
    capture.undos[0] = lambda: None
    worker.draft_model_runner.forward = fail
    with pytest.raises(RuntimeError) as caught:
        worker.forward_batch_generation(batch(0, False))
    assert caught.value is primary
    assert not capture.active
    assert controller.capture is None
    assert (controller.output / "failure.json").is_file()


def test_import_hook_refuses_late_worker_import(monkeypatch, controller):
    import sys

    monkeypatch.setitem(sys.modules, child.WORKER_MODULE, object())
    with pytest.raises(ValueError, match="precede worker import"):
        child.install_import_hook(controller)


def test_config_bytes_verified_before_parse_or_output(tmp_path):
    config = tmp_path / "config.json"
    config.write_bytes(b'{"untrusted":"config"}')
    with pytest.raises(ValueError, match="config bytes"):
        child.load_and_install(config, "0" * 64)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["config.json"]


def test_child_emits_post_cleanup_binding_receipt(controller):
    worker = DFlashWorkerV2()
    worker.forward_batch_generation(batch(0, True))
    worker.forward_batch_generation(batch(0, False))
    receipt = json.loads((controller.output / "0/binding.json").read_text())
    assert receipt["cleanup"]["restored"] is True
    assert controller.capture is None


def test_child_emits_cleanup_receipt_on_native_failure(controller, monkeypatch):
    worker = DFlashWorkerV2()
    worker.forward_batch_generation(batch(0, True))
    error = RuntimeError("original failure")
    controller.fail(error)
    receipt = json.loads((controller.output / "0/binding.json").read_text())
    assert receipt["cleanup"]["restored"] is True
    assert controller.capture is None
    assert (
        "original failure" in json.loads((controller.output / "failure.json").read_text())["error"]
    )


def test_silent_class_restore_failure_cannot_complete(controller):
    worker = DFlashWorkerV2()
    restore = controller.restore_class
    for index in range(5):
        worker.forward_batch_generation(batch(index, True))
        worker.forward_batch_generation(batch(index, False))
    controller.restore_class = lambda: None
    try:
        worker.forward_batch_generation(batch(5, True))
        with pytest.raises(RuntimeError, match="class restoration failed"):
            worker.forward_batch_generation(batch(5, False))
        receipt = json.loads((controller.output / "class-restoration.json").read_text())
        assert receipt["restored"] is False
        assert (controller.output / "failure.json").exists()
    finally:
        restore()

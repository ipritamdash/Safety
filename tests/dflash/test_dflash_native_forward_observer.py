"""CPU actor ownership controls only; no native model or tensor parity claim."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import dflash_native_forward_observer as observer


class Handle:
    def __init__(self, owner, hook):
        self.owner, self.hook = owner, hook

    def remove(self):
        self.owner.hooks.remove(self.hook)


class Layer:
    def __init__(self):
        self.hooks = []

    def register_forward_pre_hook(self, hook, **kwargs):
        self.hooks.append(hook)
        return Handle(self, hook)


class Recorder:
    def __init__(self):
        self.names = []

    def tensor(self, name, value):
        self.names.append(name)
        return value


class Draft(Layer):
    def __init__(self):
        super().__init__()
        self.norm = self.hidden_norm = object()
        self.layers = [SimpleNamespace(self_attn=SimpleNamespace(attn=object())) for _ in range(5)]

    def forward(self, input_ids, positions, forward_batch, input_embeds=None):
        self.received = (input_ids, positions, forward_batch, input_embeds)
        if hasattr(self, "failure"):
            raise self.failure
        if hasattr(self, "cache"):
            from copy import copy

            actual = (
                copy(forward_batch) if getattr(self, "wrong_attention", False) else forward_batch
            )
            self.cache(0, actual, positions, None, None)
        return getattr(self, "return_value", None)

    def project_target_hidden(self, hidden):
        return hidden


class Runner:
    def __init__(self, model):
        self.model = model
        self.eager_runner = SimpleNamespace(load_batch=lambda b: b, execute=lambda b: b)
        self.server_args = SimpleNamespace(disable_cuda_graph=True)
        self.token_to_kv_pool = object()
        self.req_to_token_pool = SimpleNamespace(req_to_token=object())

    def forward(self, batch):
        if isinstance(self.model, Draft):
            from copy import copy

            actual = copy(batch)
            self.model_result = self.model.forward(
                actual.input_ids, actual.positions, actual, input_embeds=actual.input_embeds
            )
        return SimpleNamespace(can_run_graph=False, identity="original-native-return")


class Worker:
    def __init__(self):
        self.target_layers = [Layer() for _ in range(64)]
        target = SimpleNamespace(model=SimpleNamespace(layers=self.target_layers))
        self.model_runner = Runner(target)
        self.draft_model = Draft()
        self.draft_model_runner = Runner(self.draft_model)

    def _append_target_hidden_to_draft_kv_by_loc(self, *, target_hidden, cache_loc, positions):
        return self.draft_model.project_target_hidden(target_hidden)


class Boundary:
    def __init__(self, *args):
        self.restored = False

    def __enter__(self):
        return self

    def concatenated(self, hidden):
        return hidden

    def __exit__(self, *args):
        self.restored = True


class Hooks:
    def __init__(self, *args, **kwargs):
        self.model, self.cache = args[0], args[4]

    def __enter__(self):
        self.model.cache = self.cache
        return self

    def __exit__(self, *args):
        del self.model.cache


@pytest.fixture
def actor(monkeypatch, tmp_path):
    source = (
        Path(__file__).resolve().parents[2]
        / "tests/fixtures/dflash_capture_source/eager_runner.py.txt"
    )
    dest = tmp_path / "srt/model_executor/runner/eager_runner.py"
    dest.parent.mkdir(parents=True)
    dest.write_bytes(source.read_bytes())
    monkeypatch.setattr(observer.evidence, "source_guard", lambda *args: None)
    monkeypatch.setattr(observer, "bound_method_guard", lambda *args: None)
    monkeypatch.setattr(observer.evidence, "TargetBoundaryCapture", Boundary)
    monkeypatch.setattr(observer.evidence, "NativeDraftHooks", Hooks)
    monkeypatch.setattr(observer.evidence, "visible_kv_snapshot", lambda *args: {})
    return Worker()


def test_actual_instance_paths_calls_returns_and_teardown(actor, tmp_path):
    pytest.importorskip("torch")  # `uv sync --group torch`
    recorder = Recorder()
    untouched = actor.draft_model_runner.forward
    with observer.WorkerCapture(actor, recorder, tmp_path, {}, graphs_disabled=True) as capture:
        hook = actor.target_layers[6].hooks[0]
        hook(None, (), {"captured_last_layer_outputs": object()})
        result = actor._append_target_hidden_to_draft_kv_by_loc(
            target_hidden="hidden", cache_loc="slots", positions="positions"
        )
        assert result == "hidden"
        batch = SimpleNamespace(
            batch_size=1,
            forward_mode="extend",
            input_embeds="embed",
            positions="pos",
            input_ids="ids",
            req_pool_indices="req",
            seq_lens="seq",
            out_cache_loc="slots",
        )
        assert actor.draft_model_runner.forward(batch).identity == "original-native-return"
        assert capture.complete is True
        assert capture.append_count == capture.forward_count == 1
    assert actor.target_layers[6].hooks == []
    assert "forward" not in actor.draft_model_runner.__dict__
    assert actor.draft_model_runner.forward == untouched
    assert "project_target_hidden" not in actor.draft_model.__dict__
    assert "forward" not in actor.draft_model.__dict__
    assert "append.target_hidden" in recorder.names
    assert "batch.out_cache_loc" in recorder.names


def test_failure_restores_all_owned_hooks_and_primary(actor, tmp_path):
    primary = RuntimeError("native failure")
    with (
        pytest.raises(RuntimeError) as caught,
        observer.WorkerCapture(actor, Recorder(), tmp_path, {}, graphs_disabled=True),
    ):
        raise primary
    assert caught.value is primary
    assert not actor.target_layers[6].hooks
    assert "forward" not in actor.draft_model_runner.__dict__
    assert "_append_target_hidden_to_draft_kv_by_loc" not in actor.__dict__


def test_draft_without_real_context_refused(actor, tmp_path):
    with (
        observer.WorkerCapture(actor, Recorder(), tmp_path, {}, graphs_disabled=True),
        pytest.raises(ValueError, match="after actual context"),
    ):
        actor.draft_model_runner.forward(object())


def test_graph_capture_refused_before_any_mutation(actor, tmp_path):
    with pytest.raises(ValueError, match="no-graphs"):
        observer.WorkerCapture(actor, Recorder(), tmp_path, {}, graphs_disabled=False)
    assert not actor.target_layers[6].hooks


def test_extra_collector_refused(actor, tmp_path):
    with observer.WorkerCapture(actor, Recorder(), tmp_path, {}, graphs_disabled=True):
        hook = actor.target_layers[6].hooks[0]
        hook(None, (), {"captured_last_layer_outputs": object()})
        with pytest.raises(ValueError, match="extra target"):
            hook(None, (), {"captured_last_layer_outputs": object()})


def test_direct_dispatch_wrong_attention_batch_fails_and_restores(actor, tmp_path):
    torch = pytest.importorskip("torch")
    actor.draft_model.wrong_attention = True
    batch = SimpleNamespace(
        batch_size=1,
        forward_mode="extend",
        **{
            n: torch.tensor([1])
            for n in (
                "input_embeds",
                "positions",
                "input_ids",
                "req_pool_indices",
                "seq_lens",
                "out_cache_loc",
            )
        },
    )
    with (
        pytest.raises(ValueError, match="RadixAttention batch identity"),
        observer.WorkerCapture(actor, Recorder(), tmp_path, {}, graphs_disabled=True),
    ):
        actor.target_layers[6].hooks[0](None, (), {"captured_last_layer_outputs": object()})
        actor._append_target_hidden_to_draft_kv_by_loc(
            target_hidden="hidden", cache_loc="slots", positions="positions"
        )
        actor.draft_model_runner.forward(batch)
    assert "forward" not in actor.draft_model.__dict__
    assert "cache" not in actor.draft_model.__dict__
    assert "forward" not in actor.draft_model_runner.__dict__
    assert not actor.target_layers[6].hooks


@pytest.mark.parametrize("fails", [False, True])
def test_direct_dispatch_preserves_arguments_return_exception_and_method(actor, tmp_path, fails):
    torch = pytest.importorskip("torch")
    original_method = actor.draft_model.forward
    sentinel = object()
    primary = RuntimeError("native direct forward failure")
    actor.draft_model.return_value = sentinel
    if fails:
        actor.draft_model.failure = primary
    batch = SimpleNamespace(
        batch_size=1,
        forward_mode="extend",
        **{
            n: torch.tensor([1])
            for n in (
                "input_embeds",
                "positions",
                "input_ids",
                "req_pool_indices",
                "seq_lens",
                "out_cache_loc",
            )
        },
    )
    try:
        with observer.WorkerCapture(actor, Recorder(), tmp_path, {}, graphs_disabled=True):
            actor.target_layers[6].hooks[0](None, (), {"captured_last_layer_outputs": object()})
            actor._append_target_hidden_to_draft_kv_by_loc(
                target_hidden="hidden", cache_loc="slots", positions="positions"
            )
            actor.draft_model_runner.forward(batch)
            assert not fails
            assert actor.draft_model_runner.model_result is sentinel
    except RuntimeError as caught:
        assert fails and caught is primary
    received = actor.draft_model.received
    assert received[0] is batch.input_ids and received[1] is batch.positions
    assert received[2] is not batch and received[3] is batch.input_embeds
    assert actor.draft_model.forward == original_method
    assert "forward" not in actor.draft_model.__dict__
    assert "cache" not in actor.draft_model.__dict__
    assert not actor.target_layers[6].hooks


def test_cleanup_fault_preserves_native_primary_and_other_restorations(actor, tmp_path):
    primary = RuntimeError("actual native body error")
    capture = observer.WorkerCapture(actor, Recorder(), tmp_path, {}, graphs_disabled=True)
    with pytest.raises(RuntimeError) as caught, capture:

        def fail_remove():
            raise OSError("remove error")

        capture.undos.insert(0, fail_remove)
        raise primary
    assert caught.value is primary
    assert "remove error" in str(getattr(primary, "__notes__", []))
    assert not actor.target_layers[6].hooks
    assert "forward" not in actor.draft_model_runner.__dict__
    assert "project_target_hidden" not in actor.draft_model.__dict__


def test_actual_graph_setting_cannot_be_replaced_by_declaration(actor, tmp_path):
    actor.draft_model_runner.server_args.disable_cuda_graph = False
    with pytest.raises(ValueError, match="actual target/draft"):
        observer.WorkerCapture(actor, Recorder(), tmp_path, {}, graphs_disabled=True)
    assert not actor.target_layers[6].hooks


def test_successful_body_cleanup_failure_is_fatal(actor, tmp_path):
    with (
        pytest.raises(OSError, match="cleanup"),
        observer.WorkerCapture(actor, Recorder(), tmp_path, {}, graphs_disabled=True) as capture,
    ):

        def fail_remove():
            raise OSError("cleanup")

        capture.undos.insert(0, fail_remove)
    assert not actor.target_layers[6].hooks
    assert "forward" not in actor.draft_model_runner.__dict__


def test_source_archive_inventory_and_symlink_refusal(tmp_path):
    import hashlib
    import time

    package = tmp_path / "package"
    package.mkdir()
    (package / "native.py").write_bytes(b"actual source bytes")
    (package / "untracked.pyc").write_bytes(b"not source")
    receipt = observer.archive_source_package(package, tmp_path / "archive", time.monotonic() + 10)
    assert receipt["files"] == {
        "native.py": {"sha256": hashlib.sha256(b"actual source bytes").hexdigest(), "size": 19}
    }
    assert not (tmp_path / "archive/untracked.pyc").exists()
    (package / "alias.py").symlink_to(package / "native.py")
    with pytest.raises(ValueError, match="symlink"):
        observer.archive_source_package(package, tmp_path / "archive2", time.monotonic() + 10)


def test_original_bound_callable_guard_rejects_instance_replacement(tmp_path):
    actor = Worker()
    actor.draft_model_runner.forward = lambda batch: "replacement"
    with pytest.raises(ValueError, match="already overridden"):
        observer.bound_method_guard(actor.draft_model_runner, "forward", tmp_path, {})


def test_declared_fixed_future_intervention_restores_borrowed_batch(actor, tmp_path):
    torch = pytest.importorskip("torch")
    case = {
        "proposal_positions": list(range(8, 16)),
        "perturbation": {"proposal_slot": 7, "channel": 0, "delta": 2**-10},
    }
    original = torch.zeros((8, 5120))
    batch = SimpleNamespace(
        batch_size=1,
        forward_mode="extend",
        input_embeds=original,
        positions=torch.arange(8, 16),
        input_ids=torch.arange(8),
        req_pool_indices=torch.tensor([0]),
        seq_lens=torch.tensor([8]),
        out_cache_loc=torch.arange(8),
    )
    with observer.WorkerCapture(
        actor, Recorder(), tmp_path, {}, graphs_disabled=True, case=case
    ) as capture:
        actor.target_layers[6].hooks[0](None, (), {"captured_last_layer_outputs": object()})
        actor._append_target_hidden_to_draft_kv_by_loc(
            target_hidden="hidden", cache_loc="slots", positions="pos"
        )
        actor.draft_model_runner.forward(batch)
        assert batch.input_embeds[7, 0] == 2**-10
        assert batch.input_embeds is not original
        assert capture.complete
    assert batch.input_embeds is original
    assert not torch.any(original)


def test_cleanup_receipt_checks_nested_replacements_and_is_idempotent(actor, tmp_path):
    import json

    capture = observer.WorkerCapture(actor, Recorder(), tmp_path, {}, graphs_disabled=True)
    with capture:
        capture.replace(actor.draft_model_runner, "forward", lambda batch: None)
    assert capture.cleanup_receipt["restored"] is True
    assert len(capture.cleanup_receipt["attributes"]) == 3
    capture.teardown(None)
    observer.save_binding_receipt(tmp_path / "binding.json", capture)
    assert json.loads((tmp_path / "binding.json").read_text())["cleanup"]["restored"]


def test_silent_restoration_failure_is_rejected(actor, tmp_path, monkeypatch):
    capture = observer.WorkerCapture(actor, Recorder(), tmp_path, {}, graphs_disabled=True)
    with pytest.raises(RuntimeError, match="restoration failed"), capture:
        monkeypatch.setattr(observer, "restore_attribute", lambda *args: None)
    assert capture.cleanup_receipt["restored"] is False
    assert any(not row["restored"] for row in capture.cleanup_receipt["attributes"])
    with pytest.raises(RuntimeError, match="previous native observer cleanup failed"):
        capture.teardown(None)


def test_restoration_verification_error_preserves_primary(actor, tmp_path):
    class BrokenAttribute:
        def __get__(self, instance, owner):
            raise OSError("descriptor failed during verification")

    class Owner:
        value = "original"

    owner = Owner()
    primary = RuntimeError("native primary")
    capture = observer.WorkerCapture(actor, Recorder(), tmp_path, {}, graphs_disabled=True)
    with pytest.raises(RuntimeError) as caught, capture:
        capture.replace(owner, "value", "temporary")
        Owner.value = BrokenAttribute()
        raise primary
    assert caught.value is primary
    assert capture.cleanup_receipt["restored"] is False
    assert "descriptor failed" in str(capture.cleanup_receipt["cleanup_errors"])
    assert "descriptor failed" in str(primary.__notes__)

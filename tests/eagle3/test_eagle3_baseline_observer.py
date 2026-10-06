"""Passive-call CPU controls; synthetic classes do not prove native route coverage."""

import importlib.util
from types import SimpleNamespace

import pytest


def observer():
    spec = importlib.util.spec_from_file_location(
        "eagle3_observer_cpu", "scripts/eagle3_baseline_observer.py"
    )
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def test_recording_failure_never_skips_native_call_or_replaces_return(monkeypatch):
    module = observer()
    calls = []
    result = object()

    class Worker:
        def __init__(self):
            calls.append("init")

        def forward_batch_generation(self, batch):
            calls.append("forward")
            return result

        def verify(self, batch):
            calls.append("verify")
            return result

    monkeypatch.setattr(module, "record", lambda *a: (_ for _ in ()).throw(OSError("disk")))
    module.bind(
        SimpleNamespace(__name__="sglang.srt.speculative.eagle_worker_v2", EAGLEWorkerV2=Worker)
    )
    worker = Worker()
    batch = SimpleNamespace(
        reqs=[SimpleNamespace(rid="native")],
        sampling_info=SimpleNamespace(is_all_greedy=True),
        forward_mode="DECODE",
    )
    assert worker.forward_batch_generation(batch) is result
    assert worker.verify(batch) is result
    assert calls == ["init", "forward", "verify"] and module._ERRORS


def test_native_exception_preserved_without_second_native_call(monkeypatch):
    module = observer()
    primary = RuntimeError("native")
    calls = []

    class Worker:
        def __init__(self):
            pass

        def forward_batch_generation(self, batch):
            calls.append("native")
            raise primary

        def verify(self, batch):
            return None

    monkeypatch.setattr(module, "record", lambda *a: None)
    module.bind(
        SimpleNamespace(__name__="sglang.srt.speculative.eagle_worker_v2", EAGLEWorkerV2=Worker)
    )
    with pytest.raises(RuntimeError) as raised:
        Worker().forward_batch_generation(None)
    assert raised.value is primary and calls == ["native"]


def test_unrelated_module_remains_untouched():
    module = observer()
    other = SimpleNamespace(__name__="unrelated")
    module.bind(other)
    assert vars(other) == {"__name__": "unrelated"}


def test_source_backed_delayed_pool_binding_once_after_native_forward(monkeypatch):
    """Native constructor has no hot map; allocation installs map/embed before serving."""
    import numpy as np

    module = observer()
    recorded, calls = [], []

    class Mapping:
        shape = (32000,)

        def detach(self):
            return self

        def to(self, device):
            return self

        def numpy(self):
            return np.arange(32000, dtype=np.int64)

        def __str__(self):
            return "mapping"

        dtype = "torch.int64"

    target_weight = object()
    target_model = SimpleNamespace(
        model=SimpleNamespace(
            embed_tokens=SimpleNamespace(weight=target_weight), layers_to_capture=[2, 18, 33]
        ),
        capture_aux_hidden_states=True,
    )
    draft_model = SimpleNamespace(
        model=SimpleNamespace(embed_tokens=SimpleNamespace(weight=object()))
    )
    draft = SimpleNamespace(draft_runner=SimpleNamespace(model=draft_model))
    result = object()

    class Worker:
        def __init__(self):
            calls.append("constructor")
            self._draft_worker = draft
            self._target_worker = SimpleNamespace(model_runner=SimpleNamespace(model=target_model))
            self.speculative_algorithm = SimpleNamespace(name="EAGLE3")
            self.topk, self.speculative_num_steps, self.speculative_num_draft_tokens = 1, 3, 4

        def forward_batch_generation(self, batch):
            calls.append("forward")
            assert hasattr(draft, "hot_token_id")
            return result

        def verify(self, batch):
            return result

    monkeypatch.setattr(module, "record", lambda stage, payload: recorded.append((stage, payload)))
    module.bind(
        SimpleNamespace(
            __name__="sglang.srt.speculative.eagle_worker_v2",
            EAGLEWorkerV2=Worker,
            torch=SimpleNamespace(int64="int64"),
        )
    )
    worker = Worker()
    assert not hasattr(draft, "hot_token_id")
    assert not module._ERRORS
    assert [s for s, _ in recorded].count("native_construction") == 1
    assert not any(s == "native_model_binding" for s, _ in recorded)
    # Simulate actual native alloc_memory_pool/init_lm_head, not observer intervention.
    draft.hot_token_id = Mapping()
    draft_model.model.embed_tokens.weight = target_weight
    batch = SimpleNamespace(
        reqs=[SimpleNamespace(rid="real")],
        sampling_info=SimpleNamespace(is_all_greedy=True),
        forward_mode=1,
    )
    assert worker.forward_batch_generation(batch) is result
    assert worker.forward_batch_generation(batch) is result
    bindings = [p for s, p in recorded if s == "native_model_binding"]
    assert len(bindings) == 1 and bindings[0]["embedding_shared"] is True
    assert bindings[0]["mapping_shape"] == [32000]
    assert bindings[0]["observed_at"] == "first_native_forward_exit"
    assert calls == ["constructor", "forward", "forward"] and not module._ERRORS

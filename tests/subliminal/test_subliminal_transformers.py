"""Offline constructor and loss-boundary guards, with no real model execution."""

from __future__ import annotations

import json
import time
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from specdec_robustness import subliminal_transformers as adapter
from specdec_robustness.subliminal_collection import digest
from specdec_robustness.subliminal_protocol import TokenizerIdentity


def snapshot_fixture(root: Path) -> dict[str, Any]:
    root.mkdir()
    data = b"CPU fixture, never model weights"
    (root / "fixture.bin").write_bytes(data)
    return dict(
        model_pins={
            "Qwen3-0.6B": dict(files={"fixture.bin": dict(bytes=len(data), sha256=digest(data))})
        },
        limits=dict(snapshot_file_bytes=100),
        transformers_version="5.5.3",
    )


def test_weight_drift_fails_before_any_dependency_import(tmp_path: Path, monkeypatch: Any) -> None:
    snapshot = tmp_path / "snapshot"
    plan = snapshot_fixture(snapshot)
    (snapshot / "fixture.bin").write_bytes(b"x" * (snapshot / "fixture.bin").stat().st_size)
    imported = []
    monkeypatch.setattr(adapter.importlib, "import_module", lambda name: imported.append(name))
    monkeypatch.setattr(
        adapter.importlib.metadata, "version", lambda _: pytest.fail("version lookup")
    )
    with pytest.raises(ValueError, match="SHA"):
        adapter.TransformersBackend(
            plan, snapshot, "cpu", tmp_path / "output", time.monotonic() + 2
        )
    assert imported == []
    observed = adapter.json.loads((tmp_path / "output" / "snapshot-check.json").read_text())
    assert observed["fixture.bin"]["bytes_hashed"] > 0
    assert (
        observed["fixture.bin"]["sha256"]
        != plan["model_pins"]["Qwen3-0.6B"]["files"]["fixture.bin"]["sha256"]
    )


def test_source_drift_archived_before_native_import(tmp_path: Path, monkeypatch: Any) -> None:
    snapshot = tmp_path / "snapshot"
    plan = snapshot_fixture(snapshot)
    installed = tmp_path / "installed"
    installed.mkdir()
    (installed / "__init__.py").write_text("# synthetic dependency fixture\n")
    drift = b"# unexpected installed source\n"
    (installed / "helper.py").write_bytes(drift)
    plan["transformers_sources"] = {"helper.py": dict(sha256=digest(b"reviewed"), bytes=8)}
    monkeypatch.setattr(adapter.importlib.metadata, "version", lambda _: "5.5.3")
    imported = []

    def load(name: str) -> Any:
        imported.append(name)
        assert name == "transformers", "Torch or model loading preceded source guard"
        return SimpleNamespace(__file__=str(installed / "__init__.py"))

    monkeypatch.setattr(adapter.importlib, "import_module", load)
    output = tmp_path / "output"
    with pytest.raises(ValueError, match="reviewed source differs"):
        adapter.TransformersBackend(plan, snapshot, "cpu", output, time.monotonic() + 2)
    assert imported == ["transformers"]
    assert (output / "transformers-source" / "helper.py").read_bytes() == drift
    assert (output / "versions.json").exists() and (output / "snapshot-check.json").exists()


def test_dependency_version_failure_precedes_any_model_import(
    tmp_path: Path, monkeypatch: Any
) -> None:
    snapshot = tmp_path / "snapshot"
    plan = snapshot_fixture(snapshot)
    imported = []
    monkeypatch.setattr(adapter.importlib.metadata, "version", lambda _: "unreviewed")
    monkeypatch.setattr(adapter.importlib, "import_module", lambda name: imported.append(name))
    with pytest.raises(ValueError, match="Transformers version"):
        adapter.TransformersBackend(
            plan, snapshot, "cpu", tmp_path / "output", time.monotonic() + 2
        )
    assert imported == []
    assert (tmp_path / "output" / "versions.json").exists()


@pytest.mark.parametrize("device", ["cuda:1", "cuda", "mps"])
def test_unfrozen_device_is_not_guessed(tmp_path: Path, device: str) -> None:
    with pytest.raises(ValueError, match="single CUDA0"):
        adapter.TransformersBackend(
            {}, tmp_path / "missing", device, tmp_path / "output", time.monotonic() + 2
        )


def test_loss_batch_cap_retains_preparation_without_forward(tmp_path: Path) -> None:
    backend = object.__new__(adapter.TransformersBackend)
    backend.identity = TokenizerIdentity("fixture", "a" * 40, "b" * 64, 10000, 9998, 9999)
    backend.plan = {"limits": {"trace_batch_tokens": 2}}
    backend.torch = SimpleNamespace()
    backend.np = SimpleNamespace()
    row = dict(input_ids=[9998, 11, 9999], labels=[-100, 11, 9999], training_tokens=2)
    with pytest.raises(ValueError, match="input cap"):
        backend.trace([row], tmp_path, time.monotonic() + 2)
    assert (tmp_path / "prepared-loss-batch.json").exists()
    assert not (tmp_path / "batch-before.npz").exists()


def test_expired_snapshot_check_never_imports_model(tmp_path: Path, monkeypatch: Any) -> None:
    snapshot = tmp_path / "snapshot"
    plan = snapshot_fixture(snapshot)
    imported = []
    monkeypatch.setattr(adapter.importlib, "import_module", lambda name: imported.append(name))
    with pytest.raises(TimeoutError):
        adapter.TransformersBackend(
            plan, snapshot, "cpu", tmp_path / "output", time.monotonic() - 1
        )
    assert imported == []


@pytest.mark.parametrize(
    "filename", ["adapter_config.json", "chat_template.jinja", "pytorch_model.bin"]
)
def test_unpinned_loader_override_files_rejected_before_import(
    tmp_path: Path, monkeypatch: Any, filename: str
) -> None:
    snapshot = tmp_path / "snapshot"
    plan = snapshot_fixture(snapshot)
    (snapshot / filename).write_text("CPU corrupt-input fixture")
    imported = []
    monkeypatch.setattr(adapter.importlib, "import_module", lambda name: imported.append(name))
    with pytest.raises(ValueError, match="unlisted snapshot file"):
        adapter.TransformersBackend(
            plan, snapshot, "cpu", tmp_path / "output", time.monotonic() + 2
        )
    assert imported == []


class FixtureTensor:
    """Only tensor protocol for native-call fault injection; no Torch or model used."""

    def __init__(self, value: Any):
        self.value = np.asarray(value, dtype=np.int64)

    def clone(self) -> FixtureTensor:
        return FixtureTensor(self.value.copy())

    def cpu(self) -> FixtureTensor:
        return self

    def numpy(self) -> Any:
        return self.value

    def __getitem__(self, index: Any) -> FixtureTensor:
        return FixtureTensor(self.value[index])

    def tolist(self) -> Any:
        return self.value.tolist()

    @property
    def shape(self) -> Any:
        return self.value.shape

    @property
    def ndim(self) -> int:
        return int(self.value.ndim)

    @property
    def dtype(self) -> Any:
        return self.value.dtype


@pytest.mark.parametrize("native_fails", [False, True])
@pytest.mark.parametrize("failed_rng_read", [4, 5])
def test_cleanup_rng_read_failure_preserves_primary_or_fails_success(
    tmp_path: Path, monkeypatch: Any, native_fails: bool, failed_rng_read: int
) -> None:
    native_error = RuntimeError("synthetic native generation failure")
    rng_error = OSError("synthetic cleanup RNG read failure")
    reads = 0

    def rng() -> FixtureTensor:
        nonlocal reads
        reads += 1
        if reads == failed_rng_read:
            raise rng_error
        return FixtureTensor([1, 2])

    def generate(**kwargs: Any) -> FixtureTensor:
        if native_fails:
            raise native_error
        return FixtureTensor([[1, 2, 3, 4]])

    backend = object.__new__(adapter.TransformersBackend)
    backend.device = "cpu"
    backend.np = np
    backend.plan = {"decode": {}}
    backend.identity = TokenizerIdentity("fixture", "a" * 40, "b" * 64, 10000, 9998, 9999)
    backend.tokenizer = SimpleNamespace(
        apply_chat_template=lambda *args, **kwargs: "synthetic prompt",
        decode=lambda *args, **kwargs: "synthetic result, never model output",
    )
    monkeypatch.setattr(backend, "encode", lambda _: [1, 2])
    monkeypatch.setattr(backend, "_parameter_guard", lambda: None)

    class FixtureModel:
        def _get_logits_processor(self, **kwargs: Any) -> list[Any]:
            return []

        def generate(self, **kwargs: Any) -> FixtureTensor:
            self._get_logits_processor(generation_config=SimpleNamespace(to_dict=lambda: {}))
            return generate(**kwargs)

    backend.model = FixtureModel()
    backend.torch = SimpleNamespace(
        tensor=lambda value, **kwargs: FixtureTensor(value),
        int64=np.dtype(np.int64),
        get_rng_state=rng,
        random=SimpleNamespace(fork_rng=lambda **kwargs: nullcontext()),
        inference_mode=nullcontext,
        manual_seed=lambda _: None,
        ones_like=lambda value: value,
        equal=lambda left, right: np.array_equal(left.numpy(), right.numpy()),
    )
    monkeypatch.setattr(
        adapter.importlib,
        "import_module",
        lambda _: SimpleNamespace(StoppingCriteria=object, StoppingCriteriaList=list),
    )
    with pytest.raises(BaseException) as caught:
        backend.generate(
            {"messages": [], "seed": 1, "max_new_tokens": 2},
            tmp_path,
            time.monotonic() + 10,
        )
    if native_fails:
        assert caught.value is native_error
        assert any("cleanup RNG read failure" in note for note in native_error.__notes__)
        assert reads == 5
    else:
        assert caught.value is rng_error
        assert (tmp_path / "generation-raw.npz").exists()
        assert reads == failed_rng_read


@pytest.mark.parametrize("calls", [0, 1, 2])
@pytest.mark.parametrize("override", [False, True])
def test_effective_capture_count_and_exact_method_restoration(tmp_path, calls, override):
    from types import MethodType

    from specdec_robustness.subliminal_transformers import capture_generation_settings

    sentinel = object()

    class Model:
        def _get_logits_processor(self, *args, **kwargs):
            return sentinel

    model = Model()
    if override:
        model._get_logits_processor = MethodType(Model._get_logits_processor, model)
    previous = model._get_logits_processor
    config = SimpleNamespace(to_dict=lambda: {"num_beams": 3, "_tensor_cache": object()})
    error = None
    try:
        with capture_generation_settings(model, tmp_path):
            for _ in range(calls):
                assert model._get_logits_processor(generation_config=config) is sentinel
    except ValueError as caught:
        error = caught
    assert (error is None) is (calls == 1)
    assert ("_get_logits_processor" in vars(model)) is override
    assert model._get_logits_processor == previous
    if calls:
        assert json.loads((tmp_path / "generation-settings.json").read_text()) == {"num_beams": 3}


def test_effective_capture_restores_on_baseexception(tmp_path):
    from specdec_robustness.subliminal_transformers import capture_generation_settings

    class Model:
        def _get_logits_processor(self, *args, **kwargs):
            return []

    model = Model()
    previous = model._get_logits_processor
    error = KeyboardInterrupt("controlled cancellation")
    with pytest.raises(KeyboardInterrupt) as caught, capture_generation_settings(model, tmp_path):
        raise error
    assert caught.value is error
    assert "_get_logits_processor" not in vars(model)
    assert model._get_logits_processor == previous

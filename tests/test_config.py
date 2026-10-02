"""Configuration rejects invalid or ambiguous experimental intent without loading engines."""

from pathlib import Path

import pytest

from specdec_robustness.config import (
    DecodeConfig,
    EngineConfig,
    ModelConfig,
    SpecDecodeConfig,
    load_config,
)


def test_pinned_current_baseline_and_real_target_only() -> None:
    root = Path(__file__).parents[1] / "configs"
    baseline = load_config(root / "baseline_qwen.yaml")
    target = load_config(root / "target_only_qwen.yaml")
    assert baseline.model == target.model
    assert baseline.decode == target.decode
    assert baseline.specdec.method == "dflash"
    assert baseline.model.revision and baseline.specdec.draft_revision
    assert target.specdec.method == "none"
    assert target.specdec.verifier == "target_only"
    assert baseline.engine.endpoint != target.engine.endpoint


@pytest.mark.parametrize("revision", ["main", "v1", "12345", "z" * 40])
def test_revision_must_be_immutable(revision: str) -> None:
    with pytest.raises(ValueError, match="immutable"):
        ModelConfig(target="test/model", revision=revision)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"temperature": float("nan")},
        {"temperature": True},
        {"max_tokens": 1.5},
        {"top_p": 0},
        {"top_k": 0},
        {"seed": False},
        {"stop": "STOP"},
    ],
)
def test_invalid_sampling_values(kwargs: dict) -> None:
    with pytest.raises(ValueError):
        DecodeConfig(**kwargs)


def test_threshold_does_not_establish_correctness() -> None:
    with pytest.raises(ValueError, match="explicit"):
        SpecDecodeConfig("eagle3", "draft", acceptance_threshold=0.8)
    declared = SpecDecodeConfig(
        "eagle3", "draft", acceptance_threshold=1.0, verifier="sglang_tree_threshold"
    )
    assert not declared.is_lossless


def test_none_rejects_draft() -> None:
    with pytest.raises(ValueError):
        SpecDecodeConfig("none", "draft")


@pytest.mark.parametrize("section", ["sweep", "decode", "engine", "model", "specdec"])
def test_unknown_nested_keys_fail(tmp_path: Path, section: str) -> None:
    import yaml

    data = {"model": {"target": "test/model"}, "specdec": {"method": "none"}}
    data.setdefault(section, {})["misspelled"] = 1
    path = tmp_path / "bad.yaml"
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match="invalid config field"):
        load_config(path)


@pytest.mark.parametrize(
    "endpoint",
    [
        "file:///tmp/socket",
        "https://user:secret@example.com",
        "http://localhost:1/x",
        "http://localhost?secret=x",
    ],
)
def test_bad_endpoint_rejected(endpoint: str) -> None:
    with pytest.raises(ValueError):
        EngineConfig(endpoint=endpoint)


def test_adapter_preflight_rejects_unimplemented_verifier_without_loading() -> None:
    from specdec_robustness.config import ExperimentConfig, validate_adapter_compatibility

    cfg = ExperimentConfig(
        "test",
        ModelConfig("test/model"),
        SpecDecodeConfig("draft_model", "draft", verifier="cactus"),
    )
    with pytest.raises(NotImplementedError):
        validate_adapter_compatibility(cfg)

"""Analytical checks of the finite target-law partition used by the GPU probe."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from specdec_robustness.dflash_reference import (
    chain_outcome_distribution,
    simultaneous_frequency_bound,
)


def test_two_proposals_partition_target_paths() -> None:
    # First proposal 1, second proposal 0. Their full-prefix mass is .75*.4.
    probabilities = np.array([[0.25, 0.75], [0.4, 0.6], [0.1, 0.9]])
    actual = chain_outcome_distribution(probabilities, np.array([0, 1, 0]))
    np.testing.assert_allclose(actual, [[0.25, 0], [0, 0.45], [0.03, 0.27]], rtol=0, atol=1e-16)
    assert actual.sum() == pytest.approx(1)
    assert actual[1:].sum() == pytest.approx(0.75)
    assert actual[2].sum() == pytest.approx(0.3)


def test_zero_mass_and_certain_proposals() -> None:
    probabilities = np.array([[1.0, 0], [0.3, 0.7], [0.2, 0.8]])
    impossible = chain_outcome_distribution(probabilities, np.array([0, 1, 0]))
    np.testing.assert_array_equal(impossible, [[1, 0], [0, 0], [0, 0]])
    certain = chain_outcome_distribution(probabilities, np.array([0, 0, 1]))
    np.testing.assert_allclose(certain, [[0, 0], [0.3, 0], [0.14, 0.56]], atol=1e-16)


def test_single_slot_is_ordinary_target_draw() -> None:
    probabilities = np.array([[0.2, 0.3, 0.5]])
    np.testing.assert_array_equal(
        chain_outcome_distribution(probabilities, np.array([0])), probabilities
    )


@pytest.mark.parametrize(
    "probabilities,candidates",
    [
        (np.array([[0.2, 0.3]]), np.array([0])),
        (np.array([[1.0, -0.1]]), np.array([0])),
        (np.array([[np.nan, 1.0]]), np.array([0])),
        (np.array([[0.5, 0.5]]), np.array([2])),
        (np.array([[0.5, 0.5]]), np.array([0.0])),
    ],
)
def test_invalid_reference_inputs_fail(probabilities: object, candidates: object) -> None:
    with pytest.raises(ValueError):
        chain_outcome_distribution(probabilities, candidates)  # type: ignore[arg-type]


def test_declared_cases_form_complete_distributions() -> None:
    path = Path(__file__).resolve().parents[2] / "scripts/dflash_sampling_probe.py"
    spec = importlib.util.spec_from_file_location("sampling_probe_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for case in module.CASES:
        inputs = module.case_inputs(case)
        outcomes = chain_outcome_distribution(inputs["reference"], inputs["candidates"])
        assert outcomes.sum() == pytest.approx(1, abs=1e-12)
        assert np.all(outcomes >= 0)
        assert inputs["samples"] > 0
        if inputs["name"] == "zero-proposal":
            assert outcomes[1:].sum() == 0


def test_frequency_bound_accounts_for_multiplicity() -> None:
    base = simultaneous_frequency_bound(samples=10000, cells=1, alpha=0.001)
    assert simultaneous_frequency_bound(samples=10000, cells=100, alpha=0.001) > base
    assert simultaneous_frequency_bound(samples=40000, cells=1, alpha=0.001) == base / 2


def _probe_module():
    path = Path(__file__).resolve().parents[2] / "scripts/dflash_sampling_probe.py"
    spec = importlib.util.spec_from_file_location("sampling_recording_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_invalid_sampler_output_is_saved_before_failure(tmp_path) -> None:
    module = _probe_module()
    case = {"samples": 3, "levels": 8, "vocabulary": 20}
    with pytest.raises(ValueError, match="invalid outcomes; chunk saved"):
        module.collect_draws(
            lambda draws, final: (np.array([0, 99, 1]), np.array([1, 2, 3])),
            case=case,
            uniforms=np.zeros((3, 8)),
            final_uniforms=np.zeros(3),
            output=tmp_path / "chunks",
        )
    with np.load(tmp_path / "chunks/000000000.npz") as saved:
        np.testing.assert_array_equal(saved["accept_lengths"], [0, 99, 1])
    progress = json.loads((tmp_path / "chunks/progress.json").read_text())
    assert progress["status"] == "failed"
    assert progress["samples_validated"] == 0
    assert progress["chunks"][0]["outcomes_valid"] is False


def test_sampler_exception_retains_completed_chunks(tmp_path) -> None:
    module = _probe_module()
    calls = 0

    def failing_sampler(draws, final):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("injected device failure")
        return np.zeros(len(draws), dtype=np.int32), np.ones(len(draws), dtype=np.int64)

    with pytest.raises(RuntimeError, match="injected device failure"):
        module.collect_draws(
            failing_sampler,
            case={"samples": 4096, "levels": 8, "vocabulary": 20},
            uniforms=np.zeros((4096, 8)),
            final_uniforms=np.zeros(4096),
            output=tmp_path / "chunks",
        )
    with np.load(tmp_path / "chunks/000000000.npz") as saved:
        assert saved["accept_lengths"].shape == (2048,)
    progress = json.loads((tmp_path / "chunks/progress.json").read_text())
    assert progress["status"] == "failed"
    assert progress["samples_validated"] == 2048
    assert progress["active_chunk"] == {"start": 2048, "end": 4096, "stage": "invoking"}
    assert len(progress["chunks"]) == 1

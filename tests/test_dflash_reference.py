"""Analytical checks of the finite target-law partition used by the GPU probe."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from specdec_robustness.dflash_reference import (
    chain_outcome_distribution,
    simultaneous_frequency_bound,
)


def test_two_proposals_partition_target_paths() -> None:
    # First proposal 1, second proposal 0. Their full-prefix mass is .75*.4.
    probabilities = np.array([[.25, .75], [.4, .6], [.1, .9]])
    actual = chain_outcome_distribution(probabilities, np.array([0, 1, 0]))
    np.testing.assert_allclose(actual, [[.25, 0], [0, .45], [.03, .27]], rtol=0, atol=1e-16)
    assert actual.sum() == pytest.approx(1)
    assert actual[1:].sum() == pytest.approx(.75)
    assert actual[2].sum() == pytest.approx(.3)


def test_zero_mass_and_certain_proposals() -> None:
    probabilities = np.array([[1., 0], [.3, .7], [.2, .8]])
    impossible = chain_outcome_distribution(probabilities, np.array([0, 1, 0]))
    np.testing.assert_array_equal(impossible, [[1, 0], [0, 0], [0, 0]])
    certain = chain_outcome_distribution(probabilities, np.array([0, 0, 1]))
    np.testing.assert_allclose(certain, [[0, 0], [.3, 0], [.14, .56]], atol=1e-16)


def test_single_slot_is_ordinary_target_draw() -> None:
    probabilities = np.array([[.2, .3, .5]])
    np.testing.assert_array_equal(
        chain_outcome_distribution(probabilities, np.array([0])), probabilities)


@pytest.mark.parametrize("probabilities,candidates", [
    (np.array([[.2, .3]]), np.array([0])),
    (np.array([[1., -0.1]]), np.array([0])),
    (np.array([[np.nan, 1.]]), np.array([0])),
    (np.array([[.5, .5]]), np.array([2])),
    (np.array([[.5, .5]]), np.array([0.])),
])
def test_invalid_reference_inputs_fail(probabilities: object, candidates: object) -> None:
    with pytest.raises(ValueError):
        chain_outcome_distribution(probabilities, candidates)  # type: ignore[arg-type]


def test_declared_cases_form_complete_distributions() -> None:
    path = Path(__file__).resolve().parents[1] / "scripts/dflash_sampling_probe.py"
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
    base = simultaneous_frequency_bound(samples=10000, cells=1, alpha=.001)
    assert simultaneous_frequency_bound(samples=10000, cells=100, alpha=.001) > base
    assert simultaneous_frequency_bound(samples=40000, cells=1, alpha=.001) == base / 2

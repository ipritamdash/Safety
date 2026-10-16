"""Hand-calculated counterexamples and controls for the transform audit."""

import numpy as np
import pytest

from specdec_robustness.sampling_transforms import (
    distribution_difference,
    filter_probabilities,
    joint_threshold_distribution,
    validate_probability_rows,
)


def test_joint_and_k_first_are_different_laws() -> None:
    p = np.array([0.4, 0.3, 0.2, 0.1])
    joint = filter_probabilities(p, top_k=2, top_p=0.55, order="joint")
    sequential = filter_probabilities(p, top_k=2, top_p=0.55, order="top_k_first")
    np.testing.assert_allclose(joint, [4 / 7, 3 / 7, 0, 0], rtol=0, atol=1e-15)
    np.testing.assert_array_equal(sequential, [1, 0, 0, 0])
    assert distribution_difference(joint, sequential)["total_variation"] == pytest.approx(3 / 7)
    assert distribution_difference(joint, sequential)["support_equal"] is False


def test_requested_filter_settings_also_have_a_counterexample() -> None:
    p = np.arange(40, 0, -1, dtype=np.float64) / 820
    joint = filter_probabilities(p, top_k=20, top_p=0.95, order="joint")
    sequential = filter_probabilities(p, top_k=20, top_p=0.95, order="top_k_first")
    assert np.count_nonzero(joint) == 20
    assert np.count_nonzero(sequential) == 19
    assert joint[19] == pytest.approx(21 / 610)
    assert sequential[19] == 0
    assert distribution_difference(joint, sequential)["total_variation"] == pytest.approx(21 / 610)


@pytest.mark.parametrize("k,p", [(0, 1.0), (2, 1.0), (0, 0.73)])
def test_unfiltered_and_single_filter_controls_match(k: int, p: float) -> None:
    original = np.array([0.4, 0.3, 0.2, 0.1])
    np.testing.assert_array_equal(
        filter_probabilities(original, top_k=k, top_p=p, order="joint"),
        filter_probabilities(original, top_k=k, top_p=p, order="top_k_first"),
    )


@pytest.mark.parametrize(
    "probabilities,k,p,order",
    [
        (np.array([0.5, 0.5]), 1, 1.0, "joint"),
        (np.array([0.4, 0.4]), 1, 1.0, "joint"),
        (np.array([np.nan, 1.0]), 1, 1.0, "joint"),
        (np.array([1.0, 0.0]), -1, 1.0, "joint"),
        (np.array([1.0, 0.0]), 1, 0.0, "joint"),
        (np.array([1.0, 0.0]), 1, 1.0, "unknown"),
    ],
)
def test_unsupported_or_invalid_inputs_fail(probabilities, k, p, order) -> None:
    with pytest.raises(ValueError):
        filter_probabilities(probabilities, top_k=k, top_p=p, order=order)


def test_joint_threshold_includes_all_equal_cutoff_values() -> None:
    np.testing.assert_allclose(
        joint_threshold_distribution(np.array([0.4, 0.2, 0.2, 0.2]), top_k=2, top_p=0.7),
        [0.4, 0.2, 0.2, 0.2],
        rtol=0,
        atol=1e-15,
    )
    np.testing.assert_array_equal(
        joint_threshold_distribution(np.full(8, 0.125), top_k=3, top_p=0.6),
        np.full(8, 0.125),
    )


def test_joint_threshold_excludes_equal_cumulative_boundary() -> None:
    np.testing.assert_array_equal(
        joint_threshold_distribution(np.array([0.5, 0.25, 0.125, 0.125]), top_k=4, top_p=0.75),
        [2 / 3, 1 / 3, 0.0, 0.0],
    )


def test_threshold_reference_agrees_with_untied_joint_law() -> None:
    p = np.arange(40, 0, -1, dtype=np.float64) / 820
    np.testing.assert_array_equal(
        joint_threshold_distribution(p, top_k=20, top_p=0.95),
        filter_probabilities(p, top_k=20, top_p=0.95, order="joint"),
    )


@pytest.mark.parametrize(
    "values",
    [
        [np.inf, np.inf, 0.0, 0.0],
        [np.nan, 0.5, 0.5],
        [0.5000001, 0.5, -1e-7],
        [0.4, 0.4],
        [],
        [[0.5, 0.5], [0.2, 0.2]],
    ],
)
def test_invalid_probabilities_cannot_be_hidden_by_support_or_tolerance(values):
    with pytest.raises(ValueError, match="finite nonnegative normalized"):
        validate_probability_rows(np.asarray(values))


def test_small_negative_builder_probability_fails_comparison():
    with pytest.raises(ValueError, match="nonnegative"):
        distribution_difference(np.array([0.5, 0.5, 0.0]), np.array([0.5000001, 0.5, -1e-7]))
    validate_probability_rows(np.array([[0.50000003, 0.5], [0.4, 0.60000003]]))

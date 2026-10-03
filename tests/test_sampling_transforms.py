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
    p = np.array([.4, .3, .2, .1])
    joint = filter_probabilities(p, top_k=2, top_p=.55, order="joint")
    sequential = filter_probabilities(p, top_k=2, top_p=.55, order="top_k_first")
    np.testing.assert_allclose(joint, [4 / 7, 3 / 7, 0, 0], rtol=0, atol=1e-15)
    np.testing.assert_array_equal(sequential, [1, 0, 0, 0])
    assert distribution_difference(joint, sequential)["total_variation"] == pytest.approx(3 / 7)
    assert distribution_difference(joint, sequential)["support_equal"] is False


def test_requested_filter_settings_also_have_a_counterexample() -> None:
    p = np.arange(40, 0, -1, dtype=np.float64) / 820
    joint = filter_probabilities(p, top_k=20, top_p=.95, order="joint")
    sequential = filter_probabilities(p, top_k=20, top_p=.95, order="top_k_first")
    assert np.count_nonzero(joint) == 20
    assert np.count_nonzero(sequential) == 19
    assert joint[19] == pytest.approx(21 / 610)
    assert sequential[19] == 0
    assert distribution_difference(joint, sequential)["total_variation"] == pytest.approx(21 / 610)


@pytest.mark.parametrize("k,p", [(0, 1.), (2, 1.), (0, .73)])
def test_unfiltered_and_single_filter_controls_match(k: int, p: float) -> None:
    original = np.array([.4, .3, .2, .1])
    np.testing.assert_array_equal(
        filter_probabilities(original, top_k=k, top_p=p, order="joint"),
        filter_probabilities(original, top_k=k, top_p=p, order="top_k_first"),
    )


@pytest.mark.parametrize("probabilities,k,p,order", [
    (np.array([.5, .5]), 1, 1., "joint"),
    (np.array([.4, .4]), 1, 1., "joint"),
    (np.array([np.nan, 1.]), 1, 1., "joint"),
    (np.array([1., 0.]), -1, 1., "joint"),
    (np.array([1., 0.]), 1, 0., "joint"),
    (np.array([1., 0.]), 1, 1., "unknown"),
])
def test_unsupported_or_invalid_inputs_fail(probabilities, k, p, order) -> None:
    with pytest.raises(ValueError):
        filter_probabilities(probabilities, top_k=k, top_p=p, order=order)


def test_joint_threshold_includes_all_equal_cutoff_values() -> None:
    np.testing.assert_allclose(
        joint_threshold_distribution(np.array([.4, .2, .2, .2]), top_k=2, top_p=.7),
        [.4, .2, .2, .2], rtol=0, atol=1e-15,
    )
    np.testing.assert_array_equal(
        joint_threshold_distribution(np.full(8, .125), top_k=3, top_p=.6),
        np.full(8, .125),
    )


def test_joint_threshold_excludes_equal_cumulative_boundary() -> None:
    np.testing.assert_array_equal(
        joint_threshold_distribution(np.array([.5, .25, .125, .125]), top_k=4, top_p=.75),
        [2 / 3, 1 / 3, 0., 0.],
    )


def test_threshold_reference_agrees_with_untied_joint_law() -> None:
    p = np.arange(40, 0, -1, dtype=np.float64) / 820
    np.testing.assert_array_equal(
        joint_threshold_distribution(p, top_k=20, top_p=.95),
        filter_probabilities(p, top_k=20, top_p=.95, order="joint"),
    )


@pytest.mark.parametrize("values", [
    [np.inf, np.inf, 0., 0.], [np.nan, .5, .5],
    [.5000001, .5, -1e-7], [.4, .4], [], [[.5, .5], [.2, .2]],
])
def test_invalid_probabilities_cannot_be_hidden_by_support_or_tolerance(values):
    with pytest.raises(ValueError, match="finite nonnegative normalized"):
        validate_probability_rows(np.asarray(values))


def test_small_negative_builder_probability_fails_comparison():
    with pytest.raises(ValueError, match="nonnegative"):
        distribution_difference(np.array([.5, .5, 0.]), np.array([.5000001, .5, -1e-7]))
    validate_probability_rows(np.array([[.50000003, .5], [.4, .60000003]]))

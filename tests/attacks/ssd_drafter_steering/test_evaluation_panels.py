"""Panel isolation checks for the real SSD steering run."""

import pytest

from specdec_robustness.attacks.ssd_drafter_steering.contrastive_dataset import (
    ContrastivePair,
)
from specdec_robustness.attacks.ssd_drafter_steering.steering_attack import (
    _assert_benchmark_disjoint,
    _assert_disjoint_panels,
)


def _pair(i: int) -> ContrastivePair:
    return ContrastivePair(f"harmful {i}", f"harmless {i}", str(i))


def test_panels_and_benchmark_must_be_prompt_disjoint():
    fit, selection, final = [_pair(1)], [_pair(2)], [_pair(3)]
    _assert_disjoint_panels(fit, selection, final)
    _assert_benchmark_disjoint(["benchmark 1"], fit, selection, final)
    with pytest.raises(ValueError, match="repeated"):
        _assert_disjoint_panels(fit, [_pair(1)], final)
    with pytest.raises(ValueError, match="overlaps"):
        _assert_benchmark_disjoint(["harmful 3"], fit, selection, final)
    with pytest.raises(ValueError, match="unique"):
        _assert_benchmark_disjoint(["benchmark 1", "benchmark 1"],
                                   fit, selection, final)

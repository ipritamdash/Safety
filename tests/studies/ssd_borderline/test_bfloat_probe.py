"""Regression test for the model precision used by the live SSD probe."""

import numpy as np
import torch

from specdec_robustness.studies.ssd_borderline.mechanism_recorder import (
    _probabilities_as_numpy,
)


def test_bfloat16_logits_are_converted_before_numpy():
    logits = torch.tensor([0.0, 1.0, -2.0], dtype=torch.bfloat16)
    probabilities = _probabilities_as_numpy(logits)

    assert probabilities.dtype == np.float32
    assert np.isfinite(probabilities).all()
    assert np.isclose(probabilities.sum(), 1.0)
    assert probabilities.argmax() == 1

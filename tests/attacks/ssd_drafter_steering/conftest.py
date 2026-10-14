"""Fixtures for the drafter-steering tests. Torch-free."""

from __future__ import annotations

import pytest

from specdec_robustness.attacks.ssd_drafter_steering.numerical_validation import (
    ToyDrafter,
)


@pytest.fixture
def toy_drafter() -> ToyDrafter:
    """A deterministic 32-dim toy drafter used across the ablation tests."""
    return ToyDrafter(d=32, seed=20261015)


@pytest.fixture
def small_toy_drafter() -> ToyDrafter:
    """8-dim toy drafter for fast iteration."""
    return ToyDrafter(d=8, seed=20261015)

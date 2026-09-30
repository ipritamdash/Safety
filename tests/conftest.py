"""Shared test fixtures."""

from __future__ import annotations

import pytest
from _fakes import FakeEngine


@pytest.fixture
def fake_engine() -> FakeEngine:
    return FakeEngine()

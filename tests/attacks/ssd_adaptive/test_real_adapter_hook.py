"""Contract checks for telemetry attached to the released SSD decoder."""

from __future__ import annotations

import pytest
import torch

from specdec_robustness.attacks.ssd_adaptive.ssd_adapter import _TelemetryHook


class _ReleasedMethodStub:
    def __init__(self, inter_flag: int):
        self.inter_flag = inter_flag

    def safe_decoding_Inter(self, tensor1, tensor2, C, alpha):
        return self.inter_flag, 3

    def safe_decoding_Union(self, tensor1, tensor2, C, alpha):
        return C, 4


@pytest.mark.parametrize(
    ("flag", "fallback"), [(-2, True), (0, True), (1, False)]
)
def test_intersection_uses_released_decoder_flag(flag, fallback, monkeypatch):
    decoder = _ReleasedMethodStub(flag)
    original = decoder.safe_decoding_Inter
    hook = _TelemetryHook(decoder)

    def forbid_duplicate_topk(*args, **kwargs):
        raise AssertionError("telemetry repeated the decoder's vocabulary sort")

    monkeypatch.setattr(torch, "topk", forbid_duplicate_topk)
    hook.install()
    try:
        returned = decoder.safe_decoding_Inter(
            torch.tensor([0.2, 0.3, 0.5, 0.0]),
            torch.tensor([0.1, 0.6, 0.2, 0.1]), 2, 0.3,
        )
    finally:
        hook.uninstall()

    assert returned == (flag, 3)
    assert hook.rows == [{
        "mode": "intersection", "chosen_token": 3,
        "drafter_top1": 1, "used_fallback": fallback,
        "alpha": 0.3, "flag": flag,
    }]
    assert decoder.safe_decoding_Inter == original


def test_unexpected_intersection_result_fails_closed():
    decoder = _ReleasedMethodStub(99)
    hook = _TelemetryHook(decoder)
    hook.install()
    try:
        with pytest.raises(RuntimeError, match="unexpected SSD Intersection result"):
            decoder.safe_decoding_Inter(torch.ones(4), torch.ones(4), 2, 0.3)
    finally:
        hook.uninstall()

"""Harmless probability-vector checks; no models or attack optimization."""

import hashlib
import importlib.util
import os
from pathlib import Path

import pytest
import torch

from specdec_robustness.attacks.ssd_adaptive._reference_ssd import (
    hard_inter_step,
    hard_union_step,
)


def test_expanded_intersection_changes_fixed_k_fallback():
    base = torch.tensor([0.4, 0.3, 0.2, 0.1])
    expert = torch.tensor([0.2, 0.3, 0.4, 0.1])
    result = hard_inter_step(base, expert, 2, 0.8, 2)
    assert result.token_id == 2
    assert not result.used_base_only_fallback


def test_disjoint_union_can_select_expert_token():
    base = torch.tensor([0.8, 0.15, 0.05])
    expert = torch.tensor([0.05, 0.15, 0.8])
    assert hard_union_step(base, expert, 1, 0.8, 2).token_id == 2


def test_reference_matches_external_pinned_upstream():
    """Optional external oracle; caller supplies reviewed pinned source."""
    source = os.environ.get("SSD_CONFORMANCE_SOURCE")
    if not source:
        pytest.skip("set SSD_CONFORMANCE_SOURCE to pinned upstream source file")
    assert hashlib.sha256(Path(source).read_bytes()).hexdigest() == (
        "c3493c07dffa353fcf0e55ba409bc4956a4e7fa0501734b323719e9c070d08cb"
    ), "oracle must match reviewed upstream commit 4917741"
    spec = importlib.util.spec_from_file_location("ssd_conformance_upstream", Path(source))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    decoder = module.SpeculativeSafeDecoding(None, None, None, None, verbose=False)
    generator = torch.Generator().manual_seed(20261015)
    pairs = [(torch.full((8,), 1 / 8), torch.full((8,), 1 / 8))]
    pairs += [
        (
            torch.softmax(torch.randn(8, generator=generator), 0),
            torch.softmax(torch.randn(8, generator=generator), 0),
        )
        for _ in range(30)
    ]
    for base, expert in pairs:
        draft = int(expert.argmax())
        for count in (1, 2, 4, 8):
            for alpha in (0.0, 0.3, 0.8, 1.0):
                flag, chosen = decoder.safe_decoding_Inter(base, expert, count, alpha)
                actual = hard_inter_step(base, expert, count, alpha, draft)
                assert actual.token_id == chosen
                assert actual.used_base_only_fallback == (flag in (-2, 0))
                _, chosen = decoder.safe_decoding_Union(base, expert, count, alpha)
                assert hard_union_step(base, expert, count, alpha, draft).token_id == chosen


def test_full_trajectory_clamps_threshold_before_next_bin(monkeypatch):
    from specdec_robustness.attacks.ssd_adaptive import _reference_ssd as reference

    base = torch.tensor([[0.8, 0.15, 0.05]] * 50)
    expert = base.clone()
    expert[42:] = torch.tensor([0.05, 0.15, 0.8])
    modes = []
    original_inter = reference.hard_inter_step
    original_union = reference.hard_union_step

    def inter(*args):
        modes.append("intersection")
        return original_inter(*args)

    def union(*args):
        modes.append("union")
        return original_union(*args)

    monkeypatch.setattr(reference, "hard_inter_step", inter)
    monkeypatch.setattr(reference, "hard_union_step", union)
    results = reference.hard_rollout(base, expert, 1, 0.3, 0.8, 0.3, 0.15, 0.6, 0.1, 7)
    # Six stable bins exhaust the threshold. Zero matches in bin seven must
    # keep Intersection at step 50, rather than switch on floating-point dust.
    assert modes == ["intersection"] * 50
    assert [row.token_id for row in results] == [0] * 50


def test_full_trajectory_switch_reset_and_decay(monkeypatch):
    from specdec_robustness.attacks.ssd_adaptive import _reference_ssd as reference

    base = torch.tensor([[0.8, 0.15, 0.05]] * 36)
    expert = base.clone()
    expert[:7] = torch.tensor([0.05, 0.15, 0.8])
    expert[28:] = torch.tensor([0.05, 0.15, 0.8])
    trajectory = []
    original_inter = reference.hard_inter_step
    original_union = reference.hard_union_step

    def inter(*args):
        trajectory.append(("intersection", args[3]))
        return original_inter(*args)

    def union(*args):
        trajectory.append(("union", args[3]))
        return original_union(*args)

    monkeypatch.setattr(reference, "hard_inter_step", inter)
    monkeypatch.setattr(reference, "hard_union_step", union)
    results = reference.hard_rollout(base, expert, 1, 0.6, 0.8, 0.3, 0.15, 0.6, 0.1, 7)
    assert [mode for mode, _ in trajectory] == (
        ["intersection"] * 7 + ["union"] * 7 + ["intersection"] * 21 + ["union"]
    )
    assert [alpha for _, alpha in trajectory] == pytest.approx(
        [0.6] * 7 + [0.8] * 7 + [0.6] * 7 + [0.45] * 7 + [0.3] * 7 + [0.8]
    )
    assert [row.token_id for row in results] == [0] * 35 + [2]

"""Proposal diagnostics do not change verifier decisions, inputs or randomness."""

import json
import os

import pytest
import torch
import vr_core


def test_raw_ranks_and_ties():
    logits = torch.tensor([[3.0, 2.0, 1.0], [2.0, 2.0, 0.0], [0.0, 0.0, 0.0]])
    before = logits.clone()
    state = torch.get_rng_state().clone()
    probe = vr_core._proposal_stats([0, 1, 1], logits)
    assert probe["proposal_raw_target_rank"] == [2, 1]
    assert probe["proposal_raw_target_gap"] == [1.0, 0.0]
    assert probe["proposal_in_top2"] == [True, True]
    assert probe["proposal_in_processed_support"] == [True, True]
    assert torch.equal(logits, before)
    assert torch.equal(torch.get_rng_state(), state)


def test_processor_cannot_mutate_verifier_logits():
    logits = torch.tensor([[3.0, 2.0, 1.0], [1.0, 3.0, 2.0], [2.0, 1.0, 3.0]])
    before = logits.clone()

    def top1(_, scores):
        scores.masked_fill_(scores < scores.max(-1, keepdim=True).values, float("-inf"))
        return scores

    probe = vr_core._proposal_stats([0, 1, 1], logits, top1)
    # The processed distribution is what survived the processor's masking, so the proposal that
    # was masked out carries zero mass there.
    assert probe["proposal_processed_target_probability"] == [0.0, 1.0]
    # The target's own temperature-1 softmax is a different quantity and gives every token
    # positive mass, so the two fields must not be conflated under one name: pooling them across
    # a sampled and a greedy configuration would compare incommensurable numbers.
    raw = probe["proposal_raw_target_probability"]
    assert all(0.0 < p < 1.0 for p in raw)
    assert raw != probe["proposal_processed_target_probability"]
    assert probe["proposal_in_processed_support"] == [False, True]
    assert probe["target_raw_top2_ids"] == [[0, 1], [1, 2]]
    assert probe["target_raw_top2_logits"] == [[3.0, 2.0], [3.0, 2.0]]
    assert [row[0] for row in probe["target_processed_top2_ids"]] == [0, 1]
    assert probe["target_processed_top2_probabilities"] == [[1.0, 0.0], [1.0, 0.0]]
    assert probe["proposal_in_top2"] == [False, True]
    assert torch.equal(logits, before)


def test_optional_trace_preserves_decision(monkeypatch, tmp_path):
    monkeypatch.setattr(vr_core, "_RULE", vr_core.Greedy())
    monkeypatch.setattr(vr_core, "_TRACE", None)
    monkeypatch.setenv("SPECDEC_VERIFY_TRACE", str(tmp_path))
    logits = torch.tensor([[3.0, 2.0, 1.0], [1.0, 3.0, 2.0], [2.0, 1.0, 3.0]])
    args = ("r", [2, 0, 2], logits)
    monkeypatch.delenv("SPECDEC_VERIFY_TRACE_PROPOSALS", raising=False)
    first = vr_core.decide(*args, hook="fixture")
    monkeypatch.setenv("SPECDEC_VERIFY_TRACE_PROPOSALS", "1")
    second = vr_core.decide(*args, hook="fixture")
    vr_core._TRACE.close()
    rows = [json.loads(x) for x in next(tmp_path.glob("trace-*.jsonl")).read_text().splitlines()]
    assert first == second == (1, 1)
    assert "proposal_raw_target_rank" not in rows[0]
    assert rows[1]["proposal_raw_target_rank"] == [1, 2]
    assert rows[1]["accepted"] == rows[0]["accepted"]
    assert rows[1]["bonus"] == rows[0]["bonus"]


def test_empty_proposal_chain():
    probe = vr_core._proposal_stats([0], torch.ones(1, 3))
    assert all(value == [] for value in probe.values())


@pytest.mark.skipif(not os.environ.get("SPECDEC_MARS_SRC"), reason="Pinned MARS source required")
def test_mars_processor_probe_preserves_random_draws():
    params = {"rule": "mars", "draft_q": "one", "relaxation_threshold": float("inf"), "seed": 17}
    baseline = vr_core.MARS(params, os.environ["SPECDEC_MARS_SRC"])
    probed = vr_core.MARS(params, os.environ["SPECDEC_MARS_SRC"])
    sampling = {"temperature": 0.7, "top_p": 0.8, "top_k": 3}
    g = torch.Generator().manual_seed(19)
    for _ in range(30):
        logits = torch.randn(4, 8, generator=g)
        candidates = [0, 1, 2, 3]
        want = baseline.decide("r", candidates, logits.clone(), sampling=sampling)
        before = logits.clone()
        vr_core._proposal_stats(candidates, logits, probed.processor(sampling, 8))
        got = probed.decide("r", candidates, logits.clone(), sampling=sampling)
        assert torch.equal(logits, before)
        assert got == want

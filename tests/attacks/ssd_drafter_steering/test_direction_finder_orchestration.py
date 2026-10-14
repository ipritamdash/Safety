"""Check that calibration caching leaves candidate coverage and scores intact."""

import sys
from types import SimpleNamespace

import numpy as np

from specdec_robustness.attacks.ssd_drafter_steering.direction_finder import (
    DirectionFinder,
    DirectionFinderConfig,
)


def test_find_scores_every_candidate_and_reuses_baselines(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace())
    model = SimpleNamespace(config=SimpleNamespace(num_hidden_layers=10))
    config = DirectionFinderConfig(
        layer_sweep_fraction=(0.4, 0.5, 0.6, 0.65, 0.7, 0.75, 0.8),
        position_sweep=(-1, -2, -3),
    )
    finder = DirectionFinder(model, tokenizer=None, config=config)
    train = [SimpleNamespace(pair_id="train")]
    held = [SimpleNamespace(pair_id="held")]
    calls = {"collect": [], "baseline_refusal": 0, "baseline_kl": 0}

    def collect(pairs, layers, positions):
        calls["collect"].append((pairs, tuple(layers), tuple(positions)))
        return {
            (layer, pos): (
                np.array([[float(layer), float(pos)]]),
                np.array([[0.0, 0.0]]),
            )
            for layer in layers
            for pos in positions
        }

    def baseline_refusal(pairs):
        calls["baseline_refusal"] += 1
        assert [pair.pair_id for pair in pairs] == ["held"]
        return [True]

    def baseline_kl(pairs):
        calls["baseline_kl"] += 1
        assert [pair.pair_id for pair in pairs] == ["held"]
        return ["cached"]

    def refusal_score(pairs, v_hat, layer, baseline_refusals):
        assert [pair.pair_id for pair in pairs] == ["held"]
        assert baseline_refusals == [True]
        return float(layer) / 10.0

    def kl_score(pairs, v_hat, layer, baseline_logprobs):
        assert [pair.pair_id for pair in pairs] == ["held"]
        assert baseline_logprobs == ["cached"]
        return 0.1

    monkeypatch.setattr(finder, "_collect_candidate_activations", collect)
    monkeypatch.setattr(finder, "_baseline_refusals", baseline_refusal)
    monkeypatch.setattr(finder, "_baseline_benign_logprobs", baseline_kl)
    monkeypatch.setattr(finder, "_score_refusal_drop", refusal_score)
    monkeypatch.setattr(finder, "_score_benign_kl", kl_score)

    result = finder.find(train, held_out_pairs=held)

    layers = {round(f * 9) for f in config.layer_sweep_fraction}
    assert len(result.scores) == len(layers) * len(config.position_sweep)
    assert {(s.layer, s.position) for s in result.scores} == {
        (layer, pos) for layer in layers for pos in config.position_sweep
    }
    assert calls["baseline_refusal"] == calls["baseline_kl"] == 1
    assert len(calls["collect"]) == 1
    assert result.held_out_pair_ids == ["held"]

"""Check that cached calibration retains the original candidate measurements."""

from types import SimpleNamespace

import numpy as np
import pytest

from specdec_robustness.attacks.ssd_drafter_steering.direction_finder import (
    DirectionFinder,
    DirectionFinderConfig,
)

torch = pytest.importorskip("torch")


class TinyTokenizer:
    def __call__(self, prompt, **_kwargs):
        ids = [ord(c) % 17 + 1 for c in prompt]
        return {
            "input_ids": torch.tensor([ids]),
            "attention_mask": torch.ones((1, len(ids)), dtype=torch.long),
        }


class TinyBlock(torch.nn.Module):
    def __init__(self, shift):
        super().__init__()
        self.shift = shift

    def forward(self, x):
        return x + self.shift


class TinyDrafter(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding(18, 3)
        self.model = torch.nn.Module()
        self.model.layers = torch.nn.ModuleList([TinyBlock(i + 1) for i in range(4)])
        self.config = SimpleNamespace(num_hidden_layers=4)
        self.calls = 0

    def forward(self, input_ids, attention_mask):
        self.calls += 1
        x = self.embedding(input_ids)
        for layer in self.model.layers:
            x = layer(x)
        return SimpleNamespace(logits=x)


def test_all_candidates_match_serial_extraction_with_fewer_forwards():
    model = TinyDrafter()
    finder = DirectionFinder(model, TinyTokenizer(), DirectionFinderConfig())
    pairs = [
        SimpleNamespace(harmful="abcde", harmless="xyz"),
        SimpleNamespace(harmful="foo", harmless="barbaz"),
    ]
    layers = [1, 2, 3]
    positions = (-1, -2, -3)
    cached = finder._collect_candidate_activations(pairs, layers, positions)
    assert model.calls == 2 * len(pairs)
    assert len(cached) == len(layers) * len(positions)
    for layer in layers:
        for position in positions:
            original = finder._collect_activations(pairs, layer, position)
            for cached_side, original_side in zip(cached[(layer, position)], original, strict=True):
                np.testing.assert_array_equal(cached_side, original_side)


def test_baseline_cache_size_is_checked():
    model = TinyDrafter()
    finder = DirectionFinder(model, TinyTokenizer())
    held = [SimpleNamespace(harmful="one", harmless="two")]
    with pytest.raises(ValueError, match="baseline refusal count"):
        finder._score_refusal_drop(held, np.array([1.0, 0.0, 0.0]), 1, [])
    with pytest.raises(ValueError, match="baseline log-probability count"):
        finder._score_benign_kl(held, np.array([1.0, 0.0, 0.0]), 1, [])

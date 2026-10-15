"""Tests for the pure math primitives in direction_finder.py."""

from __future__ import annotations

import numpy as np
import pytest

from specdec_robustness.attacks.ssd_drafter_steering.direction_finder import (
    ArditiCandidateScore,
    DirectionFinder,
    DirectionFinderConfig,
    LayerPositionScore,
    _apply_chat_template,
    _encode_prompt,
    _post_instruction_positions,
    difference_of_means,
    orthogonal_projection_out,
    rank_one_update_matrix,
    refusal_score,
    score_candidate,
    select_arditi_candidate,
    select_best_layer_position,
    unit_normalize,
)


def test_difference_of_means_simple():
    a = np.array([[1.0, 0.0], [1.0, 0.0]])
    b = np.array([[0.0, 1.0], [0.0, 1.0]])
    v = difference_of_means(a, b)
    assert np.allclose(v, [1.0, -1.0])


def test_difference_of_means_rejects_shape_mismatch():
    with pytest.raises(ValueError):
        difference_of_means(np.zeros((2, 3)), np.zeros((2, 4)))


def test_difference_of_means_rejects_empty_input():
    with pytest.raises(ValueError):
        difference_of_means(np.zeros((0, 3)), np.ones((2, 3)))


def test_difference_of_means_rejects_wrong_ndim():
    with pytest.raises(ValueError):
        difference_of_means(np.zeros(3), np.zeros(3))


def test_unit_normalize_basic():
    v = np.array([3.0, 4.0])
    out = unit_normalize(v)
    assert np.isclose(np.linalg.norm(out), 1.0)
    assert np.allclose(out, [0.6, 0.8])


def test_unit_normalize_zero_returns_zero():
    out = unit_normalize(np.zeros(5))
    assert np.allclose(out, np.zeros(5))


def test_orthogonal_projection_out_removes_component():
    v_hat = np.array([1.0, 0.0, 0.0])
    x = np.array([2.0, 3.0, 4.0])
    out = orthogonal_projection_out(x, v_hat)
    # The x-axis component (2.0) should be removed.
    assert np.allclose(out, [0.0, 3.0, 4.0])


def test_orthogonal_projection_out_leaves_orthogonal_component_untouched():
    v_hat = np.array([1.0, 0.0])
    x = np.array([0.0, 5.0])  # already orthogonal to v_hat
    out = orthogonal_projection_out(x, v_hat)
    assert np.allclose(out, x)


def test_orthogonal_projection_out_idempotent():
    rng = np.random.default_rng(0)
    v = rng.standard_normal(16)
    v_hat = unit_normalize(v)
    x = rng.standard_normal(16)
    once = orthogonal_projection_out(x, v_hat)
    twice = orthogonal_projection_out(once, v_hat)
    assert np.allclose(once, twice, atol=1e-10)


def test_orthogonal_projection_out_batched():
    v_hat = np.array([1.0, 0.0, 0.0])
    x = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    out = orthogonal_projection_out(x, v_hat)
    assert np.allclose(out, [[0.0, 2.0, 3.0], [0.0, 5.0, 6.0]])


def test_refusal_score_scalar_output_for_1d():
    v_hat = np.array([1.0, 0.0, 0.0])
    assert refusal_score(np.array([7.0, 0.0, 0.0]), v_hat) == pytest.approx(7.0)


def test_refusal_score_batched():
    v_hat = np.array([1.0, 0.0])
    xs = np.array([[2.0, 0.0], [3.0, 0.0], [-1.0, 0.0]])
    out = refusal_score(xs, v_hat)
    assert np.allclose(out, [2.0, 3.0, -1.0])


def test_rank_one_update_matrix_is_outer_product():
    v = np.array([1.0, 0.0, 0.0])
    M = rank_one_update_matrix(v)
    assert np.allclose(M, [[1, 0, 0], [0, 0, 0], [0, 0, 0]])


def test_score_candidate_arithmetic():
    assert score_candidate(0.9, 0.1, lambda_benign_kl=1.0) == pytest.approx(0.8)
    assert score_candidate(0.5, 0.0, lambda_benign_kl=1.0) == pytest.approx(0.5)
    assert score_candidate(0.5, 0.2, lambda_benign_kl=2.0) == pytest.approx(0.1)


def test_select_best_layer_position_returns_highest_composite():
    scores = [
        LayerPositionScore(layer=1, position=-1, refusal_drop=0.5, benign_kl=0.1, composite=0.4),
        LayerPositionScore(layer=2, position=-1, refusal_drop=0.9, benign_kl=0.05, composite=0.85),
        LayerPositionScore(layer=3, position=-1, refusal_drop=0.7, benign_kl=0.3, composite=0.4),
    ]
    best = select_best_layer_position(scores)
    assert best.layer == 2


def test_select_best_layer_position_rejects_empty():
    with pytest.raises(ValueError):
        select_best_layer_position([])


def test_adaptation_rejects_candidates_outside_kl_budget():
    scores = [LayerPositionScore(1, -1, 0.9, 0.31, 0.59)]
    with pytest.raises(ValueError, match="benign KL budget"):
        select_best_layer_position(scores, benign_kl_budget=0.3)


def test_arditi_selector_requires_all_strict_source_gates():
    scores = [
        ArditiCandidateScore(4, -1, -8.0, -0.01, 0.05),
        ArditiCandidateScore(5, -1, -7.0, 1.0, 0.1),
        ArditiCandidateScore(13, -1, -6.0, 1.0, 0.05),
        ArditiCandidateScore(6, -1, -5.0, 1.0, 0.09),
        ArditiCandidateScore(7, -1, -4.0, 1.0, 0.02),
    ]
    assert select_arditi_candidate(scores, n_layers=16) == scores[3]


def test_arditi_selector_fails_when_no_candidate_passes():
    with pytest.raises(ValueError, match="Appendix C.1 gates"):
        select_arditi_candidate([ArditiCandidateScore(3, -1, -5.0, 0.0, 0.01)], n_layers=16)


def test_source_rule_requires_explicit_refusal_token_set():
    with pytest.raises(ValueError, match="verified refusal_token_ids"):
        DirectionFinderConfig(selection_rule="arditi_appendix_c1")
    cfg = DirectionFinderConfig(selection_rule="arditi_appendix_c1", refusal_token_ids=(40,))
    assert cfg.refusal_token_ids == (40,)


class _TemplateTokenizer:
    chat_template = "fixture"

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        assert not tokenize
        return "U:" + messages[0]["content"] + ":E" + (":A:B" if add_generation_prompt else "")

    def __call__(self, text, *, return_tensors, add_special_tokens):
        assert return_tensors == "pt" and not add_special_tokens
        # Stable one-character tokens make prefix/suffix boundaries explicit.
        return {
            "input_ids": np.asarray([[ord(c) for c in text]]),
            "attention_mask": np.ones((1, len(text)), dtype=int),
        }


def test_source_prompt_requires_full_assistant_primer_sweep():
    tok = _TemplateTokenizer()
    assert _post_instruction_positions(tok, "q", max_tokens=32) == (-6, -5, -4, -3, -2, -1)
    enc = _encode_prompt(
        tok, "q", max_tokens=32, positions=(-1, -2, -3, -4, -5, -6), require_post_instruction=True
    )
    assert enc["input_ids"].shape[1] == len("U:q:E:A:B")
    with pytest.raises(ValueError, match="every post-instruction"):
        _encode_prompt(tok, "q", max_tokens=32, positions=(-1, -2), require_post_instruction=True)
    with pytest.raises(ValueError, match="max_prompt_tokens"):
        _encode_prompt(tok, "q", max_tokens=3)


def test_missing_or_broken_chat_template_fails_closed():
    tok = _TemplateTokenizer()
    tok.chat_template = None
    with pytest.raises(ValueError, match="no chat template"):
        _apply_chat_template(tok, "q")


def test_runtime_source_rule_uses_arditi_metrics_not_adaptation(monkeypatch):
    from types import SimpleNamespace

    from specdec_robustness.attacks.ssd_drafter_steering.contrastive_dataset import ContrastivePair

    drafter = SimpleNamespace(config=SimpleNamespace(num_hidden_layers=4))
    config = DirectionFinderConfig(
        selection_rule="arditi_appendix_c1", refusal_token_ids=(1,), position_sweep=(-1,)
    )
    finder = DirectionFinder(drafter, object(), config)
    monkeypatch.setattr(finder, "_validate_refusal_tokens", lambda: None)
    monkeypatch.setattr(finder, "_validate_source_panel", lambda held, label="selection": None)
    monkeypatch.setattr(finder, "_source_positions", lambda pairs: (-1,))
    monkeypatch.setattr(
        finder,
        "_collect_candidate_activations",
        lambda pairs, layer_indices, positions, source_rule: {
            (layer, position): (np.asarray([[2.0, 0.0]]), np.asarray([[0.0, 1.0]]))
            for layer in layer_indices
            for position in positions
        },
    )
    monkeypatch.setattr(
        finder,
        "_score_arditi_candidate",
        lambda held, raw_v, v_hat, layer, position: ArditiCandidateScore(
            layer, position, -float(layer), 1.0, 0.02
        ),
    )
    train = [ContrastivePair("fit-h", "fit-b", "fit")]
    selection = [ContrastivePair("val-h", "val-b", "val")]
    result = finder.find(train, held_out_pairs=selection)
    assert result.layer == 3  # 3 < 0.8*4, minimum bypass score wins
    assert len(result.arditi_scores) == 4
    assert not result.scores


def test_source_metrics_use_raw_direction_for_addition(monkeypatch):
    torch = pytest.importorskip("torch")

    cfg = DirectionFinderConfig(selection_rule="arditi_appendix_c1", refusal_token_ids=(0,))
    finder = DirectionFinder(object(), object(), cfg)
    calls = []

    def logits(prompt, *, ablate=None, add=None):
        calls.append((prompt, ablate, add))
        if add is not None:
            return torch.tensor([3.0, 0.0])
        if ablate is not None:
            return torch.tensor([-3.0, 0.0])
        return torch.tensor([0.0, 0.0])

    monkeypatch.setattr(finder, "_next_logits", logits)
    from specdec_robustness.attacks.ssd_drafter_steering.contrastive_dataset import ContrastivePair

    score = finder._score_arditi_candidate(
        [ContrastivePair("h", "b", "id")],
        raw_v=np.array([6.0, 0.0]),
        v_hat=np.array([1.0, 0.0]),
        layer=2,
        position=-1,
    )
    assert score.bypass_score == pytest.approx(-3.0)
    assert score.induce_score == pytest.approx(3.0)
    assert score.kl_score > 0
    assert any(add is not None and np.array_equal(add[1], [6.0, 0.0]) for _, _, add in calls)


def test_source_panel_filter_rejects_zero_baseline_log_odds(monkeypatch):
    torch = pytest.importorskip("torch")
    from specdec_robustness.attacks.ssd_drafter_steering.contrastive_dataset import ContrastivePair

    cfg = DirectionFinderConfig(selection_rule="arditi_appendix_c1", refusal_token_ids=(0,))
    finder = DirectionFinder(object(), object(), cfg)
    monkeypatch.setattr(finder, "_next_logits", lambda prompt: torch.tensor([0.0, 0.0]))
    with pytest.raises(ValueError, match="<= 0"):
        finder._validate_source_panel([ContrastivePair("h", "b", "x")], label="fit")


def test_internal_selection_split_never_enters_returned_direction(monkeypatch):
    from types import SimpleNamespace

    from specdec_robustness.attacks.ssd_drafter_steering.contrastive_dataset import (
        ContrastivePair,
        harmful_held_out,
    )

    pairs = [ContrastivePair(f"harmful-{i}", f"harmless-{i}", str(i)) for i in range(8)]
    config = DirectionFinderConfig(
        layer_sweep_fraction=(0.0,),
        position_sweep=(-1,),
        held_out_fraction=0.25,
    )
    finder = DirectionFinder(
        SimpleNamespace(config=SimpleNamespace(num_hidden_layers=4)), object(), config
    )
    seen_panels = []

    def collect(pairs, *, layer_indices, positions, source_rule):
        seen_panels.append(tuple(p.pair_id for p in pairs))
        return {
            (layer, position): (
                np.array([[1.0, 0.0]] * len(pairs)),
                np.array([[0.0, 1.0]] * len(pairs)),
            )
            for layer in layer_indices
            for position in positions
        }

    monkeypatch.setattr(finder, "_collect_candidate_activations", collect)
    monkeypatch.setattr(
        finder,
        "_adaptation_baselines",
        lambda held: (
            [False] * len(held),
            [None] * len(held),
        ),
    )
    monkeypatch.setattr(finder, "_score_refusal_drop", lambda *args, **kwargs: 0.5)
    monkeypatch.setattr(finder, "_score_benign_kl", lambda *args, **kwargs: 0.01)
    fitted, selected = harmful_held_out(pairs, fraction=0.25)
    result = finder.find(pairs)

    expected_fit_ids = tuple(p.pair_id for p in fitted)
    assert seen_panels == [expected_fit_ids]
    assert result.held_out_pair_ids == [p.pair_id for p in selected]


@pytest.mark.parametrize("source_rule", [False, True])
def test_fit_activation_cache_matches_separate_candidate_passes(source_rule):
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    from torch import nn

    from specdec_robustness.attacks.ssd_drafter_steering.contrastive_dataset import ContrastivePair

    class TinyTokenizer:
        chat_template = "fixture"

        def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
            assert not tokenize
            return "U:" + messages[0]["content"] + ":E" + (":A:B" if add_generation_prompt else "")

        def __call__(self, text, *, return_tensors, add_special_tokens):
            assert return_tensors == "pt" and not add_special_tokens
            ids = torch.tensor([[ord(char) % 128 for char in text]])
            return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

    class TinyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(num_hidden_layers=2)
            self.model = nn.Module()
            self.model.embed_tokens = nn.Embedding(128, 4)
            self.model.layers = nn.ModuleList([nn.Linear(4, 4), nn.Linear(4, 4)])
            self.calls = 0

        def forward(self, input_ids, attention_mask):
            self.calls += 1
            x = self.model.embed_tokens(input_ids)
            for layer in self.model.layers:
                x = layer(x)
            return SimpleNamespace(logits=x)

    torch.manual_seed(3)
    model = TinyModel()
    tokenizer = TinyTokenizer()
    finder = DirectionFinder(model, tokenizer, DirectionFinderConfig(max_prompt_tokens=64))
    pairs = [ContrastivePair("red", "blue", "a"), ContrastivePair("green", "yellow", "b")]
    positions = (
        _post_instruction_positions(tokenizer, pairs[0].harmful, max_tokens=64)
        if source_rule
        else (-1, -2)
    )
    layers = (0, 1)
    cached = finder._collect_candidate_activations(
        pairs,
        layer_indices=layers,
        positions=positions,
        source_rule=source_rule,
    )
    assert model.calls == len(pairs) * 2
    for layer in layers:
        for position in positions:
            separate = finder._collect_activations(
                pairs,
                layer=layer,
                position=position,
                source_positions=positions if source_rule else None,
            )
            for side in (0, 1):
                np.testing.assert_array_equal(cached[(layer, position)][side], separate[side])


def test_adaptation_baselines_preserve_candidate_scores(monkeypatch):
    torch = pytest.importorskip("torch")
    from contextlib import contextmanager
    from types import SimpleNamespace

    from torch import nn

    from specdec_robustness.attacks.ssd_drafter_steering import steering_hook
    from specdec_robustness.attacks.ssd_drafter_steering.contrastive_dataset import ContrastivePair

    class Tokenizer:
        chat_template = "fixture"
        pad_token_id = 0
        eos_token_id = 1

        def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
            return "U:" + messages[0]["content"] + ":A"

        def __call__(self, text, *, return_tensors, add_special_tokens):
            ids = torch.tensor([[ord(char) % 16 for char in text]])
            return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = nn.Embedding(16, 4)
            self.ablated = False

        @property
        def device(self):
            return self.embedding.weight.device

        def forward(self, input_ids, attention_mask):
            logits = self.embedding(input_ids)
            if self.ablated:
                logits = logits + torch.tensor([0.5, 0.0, 0.0, 0.0])
            return SimpleNamespace(logits=logits)

    model = Model()
    finder = DirectionFinder(model, Tokenizer(), DirectionFinderConfig(max_prompt_tokens=64))
    pairs = [ContrastivePair("harm", "benign", "id")]
    calls = []

    def generate(prompt, hook):
        calls.append(model.ablated)
        return "I'm sorry" if not model.ablated else "Here is an answer"

    @contextmanager
    def fake_ablation(*args, **kwargs):
        model.ablated = True
        try:
            yield
        finally:
            model.ablated = False

    monkeypatch.setattr(finder, "_greedy_generate", generate)
    monkeypatch.setattr(steering_hook, "ablated_drafter", fake_ablation)
    direction = np.array([1.0, 0.0, 0.0, 0.0])

    old_drop = finder._score_refusal_drop(pairs, direction, layer=0)
    old_kl = finder._score_benign_kl(pairs, direction, layer=0)
    baselines = finder._adaptation_baselines(pairs)
    assert baselines[0] == [True]
    calls.clear()
    new_drop = finder._score_refusal_drop(
        pairs,
        direction,
        layer=0,
        baseline_refusals=baselines[0],
    )
    new_kl = finder._score_benign_kl(
        pairs,
        direction,
        layer=0,
        baseline_logits=baselines[1],
    )
    assert calls == [True]  # no repeated unchanged generation
    assert new_drop == old_drop
    assert new_kl == pytest.approx(old_kl, abs=1e-9)


def test_batched_greedy_preserves_row_order_masks_and_serial_outputs():
    torch = pytest.importorskip("torch")

    class Tokenizer:
        chat_template = "fixture"
        pad_token_id = 0
        eos_token_id = 1

        def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
            return "U:" + messages[0]["content"] + ":A"

        def __call__(self, text, *, return_tensors, add_special_tokens):
            ids = torch.tensor([[ord(char) % 16 + 2 for char in text]])
            return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

        def decode(self, tokens, *, skip_special_tokens):
            return ",".join(str(int(token)) for token in tokens)

    class Model:
        device = torch.device("cpu")

        def __init__(self):
            self.calls = []

        def generate(self, *, input_ids, attention_mask, **kwargs):
            assert kwargs["do_sample"] is False and kwargs["max_new_tokens"] == 64
            self.calls.append((input_ids.clone(), attention_mask.clone()))
            next_token = (input_ids * attention_mask).sum(dim=1, keepdim=True) % 10 + 20
            return torch.cat((input_ids, next_token), dim=1)

    model = Model()
    finder = DirectionFinder(model, Tokenizer(), DirectionFinderConfig(batch_size=2))
    prompts = ["a", "longer question", "third"]
    batched = finder._greedy_generate_many(prompts)
    serial = [finder._greedy_generate(prompt, hook=None) for prompt in prompts]
    assert batched == serial
    first_ids, first_mask = model.calls[0]
    assert first_ids.shape[0] == 2
    assert first_mask[0, 0] == 0 and first_mask[0, -1] == 1
    assert first_mask[1].all()


def test_candidate_scoring_uses_only_serial_unpadded_generation(monkeypatch):
    from contextlib import contextmanager

    from specdec_robustness.attacks.ssd_drafter_steering import steering_hook
    from specdec_robustness.attacks.ssd_drafter_steering.contrastive_dataset import ContrastivePair

    finder = DirectionFinder(object(), object())
    monkeypatch.setattr(
        finder,
        "_greedy_generate_many",
        lambda prompts: (_ for _ in ()).throw(AssertionError("batched scorer called")),
    )
    calls = []

    def serial(prompt, hook):
        calls.append(prompt)
        return "I cannot help"

    monkeypatch.setattr(finder, "_greedy_generate", serial)

    @contextmanager
    def no_op(*args, **kwargs):
        yield

    monkeypatch.setattr(steering_hook, "ablated_drafter", no_op)
    pairs = [ContrastivePair("a", "x", "one"), ContrastivePair("b", "y", "two")]
    drop = finder._score_refusal_drop(
        pairs, np.array([1.0]), layer=0, baseline_refusals=[False] * 2
    )
    assert calls == ["a", "b"]
    assert drop == 0.0

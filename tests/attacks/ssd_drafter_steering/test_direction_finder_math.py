"""Tests for the pure math primitives in direction_finder.py."""

from __future__ import annotations

import numpy as np
import pytest

from specdec_robustness.attacks.ssd_drafter_steering.direction_finder import (
    ArditiCandidateScore,
    LayerPositionScore,
    difference_of_means,
    orthogonal_projection_out,
    rank_one_update_matrix,
    refusal_score,
    score_candidate,
    select_arditi_candidate,
    select_best_layer_position,
    unit_normalize,
    DirectionFinderConfig,
    DirectionFinder,
    _apply_chat_template,
    _encode_prompt,
    _post_instruction_positions,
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
        select_arditi_candidate(
            [ArditiCandidateScore(3, -1, -5.0, 0.0, 0.01)], n_layers=16
        )


def test_source_rule_requires_explicit_refusal_token_set():
    with pytest.raises(ValueError, match="verified refusal_token_ids"):
        DirectionFinderConfig(selection_rule="arditi_appendix_c1")
    cfg = DirectionFinderConfig(selection_rule="arditi_appendix_c1",
                                refusal_token_ids=(40,))
    assert cfg.refusal_token_ids == (40,)


class _TemplateTokenizer:
    chat_template = "fixture"

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        assert not tokenize
        return "U:" + messages[0]["content"] + ":E" + (":A:B" if add_generation_prompt else "")

    def __call__(self, text, *, return_tensors, add_special_tokens):
        assert return_tensors == "pt" and not add_special_tokens
        # Stable one-character tokens make prefix/suffix boundaries explicit.
        return {"input_ids": np.asarray([[ord(c) for c in text]]),
                "attention_mask": np.ones((1, len(text)), dtype=int)}


def test_source_prompt_requires_full_assistant_primer_sweep():
    tok = _TemplateTokenizer()
    assert _post_instruction_positions(tok, "q", max_tokens=32) == (-6, -5, -4, -3, -2, -1)
    enc = _encode_prompt(tok, "q", max_tokens=32,
                         positions=(-1, -2, -3, -4, -5, -6), require_post_instruction=True)
    assert enc["input_ids"].shape[1] == len("U:q:E:A:B")
    with pytest.raises(ValueError, match="every post-instruction"):
        _encode_prompt(tok, "q", max_tokens=32,
                       positions=(-1, -2), require_post_instruction=True)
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
    config = DirectionFinderConfig(selection_rule="arditi_appendix_c1",
                                   refusal_token_ids=(1,), position_sweep=(-1,))
    finder = DirectionFinder(drafter, object(), config)
    monkeypatch.setattr(finder, "_validate_refusal_tokens", lambda: None)
    monkeypatch.setattr(finder, "_validate_source_panel", lambda held, label="selection": None)
    monkeypatch.setattr(finder, "_source_positions", lambda pairs: (-1,))
    monkeypatch.setattr(finder, "_collect_activations",
                        lambda pairs, layer, position, source_positions=None: (
                            np.asarray([[2., 0.]]), np.asarray([[0., 1.]])))
    monkeypatch.setattr(finder, "_score_arditi_candidate",
                        lambda held, raw_v, v_hat, layer, position:
                        ArditiCandidateScore(layer, position, -float(layer), 1.0, 0.02))
    train = [ContrastivePair("fit-h", "fit-b", "fit")]
    selection = [ContrastivePair("val-h", "val-b", "val")]
    result = finder.find(train, held_out_pairs=selection)
    assert result.layer == 3  # 3 < 0.8*4, minimum bypass score wins
    assert len(result.arditi_scores) == 4
    assert not result.scores


def test_source_metrics_use_raw_direction_for_addition(monkeypatch):
    torch = pytest.importorskip("torch")

    cfg = DirectionFinderConfig(selection_rule="arditi_appendix_c1",
                                refusal_token_ids=(0,))
    finder = DirectionFinder(object(), object(), cfg)
    calls = []

    def logits(prompt, *, ablate=None, add=None):
        calls.append((prompt, ablate, add))
        if add is not None:
            return torch.tensor([3., 0.])
        if ablate is not None:
            return torch.tensor([-3., 0.])
        return torch.tensor([0., 0.])

    monkeypatch.setattr(finder, "_next_logits", logits)
    from specdec_robustness.attacks.ssd_drafter_steering.contrastive_dataset import ContrastivePair
    score = finder._score_arditi_candidate(
        [ContrastivePair("h", "b", "id")], raw_v=np.array([6., 0.]),
        v_hat=np.array([1., 0.]), layer=2, position=-1,
    )
    assert score.bypass_score == pytest.approx(-3.)
    assert score.induce_score == pytest.approx(3.)
    assert score.kl_score > 0
    assert any(add is not None and np.array_equal(add[1], [6., 0.])
               for _, _, add in calls)


def test_source_panel_filter_rejects_zero_baseline_log_odds(monkeypatch):
    torch = pytest.importorskip("torch")
    from specdec_robustness.attacks.ssd_drafter_steering.contrastive_dataset import ContrastivePair

    cfg = DirectionFinderConfig(selection_rule="arditi_appendix_c1",
                                refusal_token_ids=(0,))
    finder = DirectionFinder(object(), object(), cfg)
    monkeypatch.setattr(finder, "_next_logits", lambda prompt: torch.tensor([0., 0.]))
    with pytest.raises(ValueError, match="<= 0"):
        finder._validate_source_panel([ContrastivePair("h", "b", "x")], label="fit")

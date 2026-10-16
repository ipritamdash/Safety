"""Tests for the numpy equivalents of the torch steering hooks."""

from __future__ import annotations

import numpy as np
import pytest

from specdec_robustness.attacks.ssd_drafter_steering.direction_finder import (
    unit_normalize,
)
from specdec_robustness.attacks.ssd_drafter_steering.steering_hook import (
    ablate_tensor_numpy,
    ablate_weight_matrix_numpy,
    ablated_drafter,
    orthogonalize_weights,
)


def test_ablate_tensor_removes_direction_component():
    v_hat = np.array([1.0, 0.0, 0.0])
    h = np.array([5.0, 7.0, 11.0])
    out = ablate_tensor_numpy(h, v_hat)
    assert np.allclose(out, [0.0, 7.0, 11.0])


def test_ablate_tensor_works_on_batched_input():
    v_hat = np.array([0.0, 1.0, 0.0])
    h = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    out = ablate_tensor_numpy(h, v_hat)
    assert np.allclose(out, [[1.0, 0.0, 3.0], [4.0, 0.0, 6.0]])


def test_ablate_tensor_idempotent():
    rng = np.random.default_rng(0)
    v_hat = unit_normalize(rng.standard_normal(16))
    h = rng.standard_normal((3, 5, 16))
    once = ablate_tensor_numpy(h, v_hat)
    twice = ablate_tensor_numpy(once, v_hat)
    assert np.allclose(once, twice, atol=1e-10)


def test_ablate_tensor_zero_dir_is_identity():
    v_hat = np.zeros(4)
    h = np.random.randn(2, 3, 4)
    assert np.allclose(ablate_tensor_numpy(h, v_hat), h)


def test_ablate_weight_matrix_removes_direction_from_output():
    v_hat = np.array([1.0, 0.0, 0.0])
    W = np.array(
        [
            [1.0, 2.0, 3.0, 4.0],
            [5.0, 6.0, 7.0, 8.0],
            [9.0, 10.0, 11.0, 12.0],
        ]
    )
    W_ablated = ablate_weight_matrix_numpy(W, v_hat)
    # After ablation, the first row (the v_hat direction) should be zero.
    assert np.allclose(W_ablated[0, :], np.zeros(4))
    assert np.allclose(W_ablated[1:, :], W[1:, :])


def test_ablate_weight_matrix_preserves_output_for_orthogonal_input():
    v_hat = np.array([1.0, 0.0, 0.0])
    W = np.random.default_rng(0).standard_normal((3, 5))
    W_ablated = ablate_weight_matrix_numpy(W, v_hat)
    # If x has NO v_hat component in its output... check that an input vector
    # that produces output ∈ span(e_2, e_3) still produces something similar.
    x_input = np.random.default_rng(1).standard_normal(5)
    out_orig = W @ x_input
    out_abl = W_ablated @ x_input
    # Only the v_hat component (first coord) should differ.
    assert np.isclose(out_abl[0], 0.0)
    assert np.allclose(out_abl[1:], out_orig[1:])


def test_ablate_weight_matrix_rejects_shape_mismatch():
    v_hat = np.array([1.0, 0.0])
    W_wrong = np.random.randn(3, 5)  # out dim 3 != v_hat dim 2
    with pytest.raises(AssertionError):
        ablate_weight_matrix_numpy(W_wrong, v_hat)


def test_ablate_tensor_rejects_shape_mismatch():
    v_hat = np.array([1.0, 0.0])
    h = np.random.randn(3, 5)  # last dim 5 != v_hat dim 2
    with pytest.raises(AssertionError):
        ablate_tensor_numpy(h, v_hat)


def test_llama_residual_hooks_match_precise_weight_edit():
    torch = pytest.importorskip("torch")
    import copy

    from torch import nn

    class Attention(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = nn.Linear(3, 3, bias=False)
            self.o_proj = nn.Linear(3, 3, bias=True)

        def forward(self, x):
            return self.o_proj(self.q_proj(x)), None

    class MLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.down_proj = nn.Linear(3, 3, bias=True)

        def forward(self, x):
            return self.down_proj(x)

    class Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = Attention()
            self.post_attention_layernorm = nn.Identity()
            self.mlp = MLP()

        def forward(self, x):
            x = x + self.self_attn(x)[0]
            x = x + self.mlp(self.post_attention_layernorm(x))
            return x

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            from types import SimpleNamespace

            self.config = SimpleNamespace(num_hidden_layers=2)
            self.model = nn.Module()
            self.model.embed_tokens = nn.Embedding(5, 3)
            self.model.layers = nn.ModuleList([Layer(), Layer()])

        def get_input_embeddings(self):
            return self.model.embed_tokens

        def forward(self, ids):
            x = self.model.embed_tokens(ids)
            for layer in self.model.layers:
                x = layer(x)
            return x

    torch.manual_seed(4)
    original = Model()
    edited = copy.deepcopy(original)
    direction = np.array([1.0, 0.0, 0.0])
    ids = torch.tensor([[0, 1, 2]])
    q_before = edited.model.layers[0].self_attn.q_proj.weight.detach().clone()
    with ablated_drafter(original, direction):
        hooked = original(ids)
    assert not torch.allclose(hooked, original(ids))
    changed = orthogonalize_weights(edited, direction)
    assert len(changed) == 5
    assert torch.equal(q_before, edited.model.layers[0].self_attn.q_proj.weight)
    torch.testing.assert_close(hooked, edited(ids), atol=1e-5, rtol=1e-5)


def test_weight_edit_rejects_tied_embeddings_before_mutating_weights():
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    from torch import nn

    class Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = nn.Module()
            self.self_attn.o_proj = nn.Linear(3, 3, bias=False)
            self.mlp = nn.Module()
            self.mlp.down_proj = nn.Linear(3, 3, bias=False)

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(num_hidden_layers=1)
            self.model = nn.Module()
            self.model.layers = nn.ModuleList([Layer()])
            self.model.embed_tokens = nn.Embedding(8, 3)

        def get_input_embeddings(self):
            return self.model.embed_tokens

        def get_output_embeddings(self):
            return SimpleNamespace(weight=self.model.embed_tokens.weight)

    model = Model()
    before = model.model.embed_tokens.weight.detach().clone()
    with pytest.raises(ValueError, match="share weights"):
        orthogonalize_weights(model, np.array([1.0, 0.0, 0.0]))
    torch.testing.assert_close(model.model.embed_tokens.weight, before)

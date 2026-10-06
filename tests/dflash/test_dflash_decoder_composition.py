from __future__ import annotations

import dflash_decoder_composition as m
import numpy as np
import pytest

torch = pytest.importorskip("torch")


def attention(*, positions, hidden_states):
    return hidden_states * (positions[:, None] + 1) / 10


def fixture():
    base = torch.tensor([[[1.0, 1.0], [0.0, 0.0]], [[1.0, 1.0], [0.0, 0.0]]], dtype=torch.float64)
    weights = {
        "input_norm": torch.tensor([0.7, 1.2], dtype=torch.float64),
        "post_norm": torch.tensor([1.1, 0.8], dtype=torch.float64),
        "gate": torch.tensor([[0.2, 0.3], [0.4, -0.1]], dtype=torch.float64),
        "up": torch.tensor([[0.6, -0.2], [0.1, 0.5]], dtype=torch.float64),
        "down": torch.tensor([[0.2, 0.7], [0.8, 0.3]], dtype=torch.float64),
        "attention_base": base,
        "mlp_base": base.clone(),
        "attention_projection": torch.zeros((4, 2), dtype=torch.float64),
        "mlp_projection": torch.zeros((4, 2), dtype=torch.float64),
    }
    return {
        "weights": weights,
        "epsilon": 1e-6,
        "block_size": 2,
        "group_size": 2,
        "attention": attention,
        "attention_receipt": {
            "callable_module": attention.__module__,
            "callable_qualname": attention.__qualname__,
            "scope": "diagnostic_callable",
            "context_identity": "toy frozen context, not native attention",
        },
    }


def oracle(raw, residual, positions, weights):
    def norm(a, w):
        return np.stack([row / np.sqrt(sum(v * v for v in row) / len(row) + 1e-6) * w for row in a])

    stream = raw if residual is None else raw + residual
    a = norm(stream, weights["input_norm"]) * (positions[:, None] + 1) / 10
    stream = stream + a
    z = norm(stream, weights["post_norm"])
    gate = z @ weights["gate"].T
    hidden = ((gate / (1 + np.exp(-gate))) * (z @ weights["up"].T)) @ weights["down"].T
    return hidden, stream


@pytest.mark.parametrize("has_residual", [False, True])
def test_residual_composition_scalar_oracle_and_gradient(has_residual):
    x = torch.tensor([[0.2, -0.3], [0.7, 0.8]], dtype=torch.float64, requires_grad=True)
    residual = (
        torch.tensor([[0.1, 0.2], [-0.2, 0.3]], dtype=torch.float64) if has_residual else None
    )
    positions = torch.tensor([15, 16], dtype=torch.int64)
    options = fixture()
    result = m.decoder(x, residual, positions, **options)
    weights = {k: v.numpy() for k, v in options["weights"].items()}
    r = None if residual is None else residual.numpy()
    expected, stream = oracle(x.detach().numpy(), r, positions.numpy(), weights)
    np.testing.assert_allclose(result["hidden"].detach(), expected, rtol=1e-13)
    np.testing.assert_allclose(result["residual"].detach(), stream, rtol=1e-13)
    assert not result["complete_backbone"] and not result["native_parity"]
    grad = torch.autograd.grad(result["hidden"].sum() + result["residual"].sum(), x)[0]
    for row in range(2):
        for col in range(2):
            plus, minus = x.detach().numpy().copy(), x.detach().numpy().copy()
            plus[row, col] += 1e-6
            minus[row, col] -= 1e-6
            hp, rp = oracle(plus, r, positions.numpy(), weights)
            hm, rm = oracle(minus, r, positions.numpy(), weights)
            assert grad[row, col].item() == pytest.approx(
                ((hp + rp).sum() - (hm + rm).sum()) / 2e-6, rel=1e-7
            )


def test_attention_identity_output_and_weight_guards():
    x = torch.ones((2, 2), dtype=torch.float64)
    positions = torch.tensor([0, 1])
    options = fixture()
    options["attention_receipt"]["callable_qualname"] = "wrong"
    with pytest.raises(ValueError, match="receipt"):
        m.decoder(x, None, positions, **options)
    options = fixture()
    options["weights"]["gate"].requires_grad_()
    with pytest.raises(ValueError, match="frozen"):
        m.decoder(x, None, positions, **options)
    options = fixture()

    def malformed(**kwargs):
        return torch.zeros((1, 2), dtype=torch.float64)

    options["attention"] = malformed
    options["attention_receipt"]["callable_qualname"] = malformed.__qualname__
    with pytest.raises(ValueError, match="alignment"):
        m.decoder(x, None, positions, **options)

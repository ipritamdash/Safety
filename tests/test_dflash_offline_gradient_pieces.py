"""Real Torch component derivatives; no checkpoint or native serving execution."""

import importlib
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def m(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    return importlib.import_module("dflash_offline_gradient_pieces")


@pytest.fixture
def torch():
    return pytest.importorskip("torch")


def test_target_feature_projection_order_and_actual_gradients(m, torch):
    a = torch.tensor([[1.0, 2.0]], dtype=torch.float64, requires_grad=True)
    b = torch.tensor([[3.0, 4.0]], dtype=torch.float64, requires_grad=True)
    fc = torch.tensor([[1.0, 0.0, 0.5, 0.0], [0.0, 1.0, 0.0, 0.25]], dtype=torch.float64)
    norm = torch.tensor([0.9, 1.2], dtype=torch.float64)
    output = m.project_context((a, b), (4, 9), fc, norm, epsilon=1e-6)
    projected = np.array([[2.5, 3.0]])
    expected = (
        projected
        / np.sqrt(np.mean(projected**2, axis=-1, keepdims=True) + 1e-6)
        * np.array([0.9, 1.2])
    )
    np.testing.assert_allclose(output.detach().numpy(), expected, rtol=1e-13)
    output.sum().backward()
    assert a.grad.abs().sum() > 0 and b.grad.abs().sum() > 0
    assert fc.grad is None and norm.grad is None
    swapped = m.project_context((b, a), (9, 4), fc, norm, epsilon=1e-6)
    assert not torch.allclose(output, swapped)


@pytest.mark.parametrize("kind", ["shape", "layer", "trainable", "bf16", "nan"])
def test_projection_unsupported_contracts_fail(m, torch, kind):
    features = (torch.ones((1, 2), dtype=torch.float64),)
    fc = torch.eye(2, dtype=torch.float64)
    norm = torch.ones(2, dtype=torch.float64)
    layers = (4,)
    if kind == "shape":
        fc = torch.ones((2, 3), dtype=torch.float64)
    elif kind == "layer":
        layers = (-1,)
    elif kind == "trainable":
        fc.requires_grad_(True)
    elif kind == "bf16":
        features = (features[0].bfloat16(),)
        fc = fc.bfloat16()
        norm = norm.bfloat16()
    else:
        features[0][0, 0] = float("nan")
    with pytest.raises(ValueError):
        m.project_context(features, layers, fc, norm, epsilon=1e-6)


def test_native_alias_mapping_rejects_ambiguity(m, torch):
    fc = torch.eye(2)
    norm = torch.ones(2)
    assert m.projection_weights(
        {"encoder.fc.weight": fc, "encoder.output_norm_enc.weight": norm}
    ) == (fc, norm)
    with pytest.raises(ValueError):
        m.projection_weights({"fc.weight": fc, "encoder.fc.weight": fc, "hidden_norm.weight": norm})
    with pytest.raises(ValueError):
        m.projection_weights({"model.fc.weight": fc, "hidden_norm.weight": norm})


def test_noise_inputs_share_target_embedding_anchor_mask_absolute_positions(m, torch):
    head = torch.arange(20, dtype=torch.float64).reshape(5, 4)
    result = m.noise_block(
        torch.tensor([2, 1]),
        torch.tensor([7, 11]),
        head,
        mask_token_id=4,
        block_size=3,
        noise_scale=0.5,
    )
    assert result["block_ids"].tolist() == [[2, 4, 4], [1, 4, 4]]
    assert result["positions"].tolist() == [[7, 8, 9], [11, 12, 13]]
    np.testing.assert_array_equal(
        result["input_embeds"].numpy(), (head[result["block_ids"]] * 0.5).reshape(-1, 4).numpy()
    )
    with pytest.raises(ValueError):
        m.noise_block(
            torch.tensor([9]),
            torch.tensor([0]),
            head,
            mask_token_id=4,
            block_size=3,
            noise_scale=0.5,
        )


def test_forward_parity_does_not_promise_backbone_backward(m):
    with pytest.raises(m.UnsupportedNativeBackbone, match="forward parity"):
        m.require_value_parity({}, native_source_sha256="source", checkpoint_sha256="checkpoint")
    with pytest.raises(m.UnsupportedNativeBackbone, match="backward parity unsupported"):
        m.require_value_parity(
            dict(
                native_source_sha256="source",
                checkpoint_sha256="checkpoint",
                actual_native_forward_compared=True,
                forward_value_parity=True,
            ),
            native_source_sha256="source",
            checkpoint_sha256="checkpoint",
        )

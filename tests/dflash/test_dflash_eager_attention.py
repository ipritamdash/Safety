from __future__ import annotations

import dflash_eager_attention as m
import numpy as np
import pytest

torch = pytest.importorskip("torch")


def test_supplied_rotary_table_controls_rotation_and_gradient():
    # Deliberately different from theta-derived angles: proves table consumption.
    x = torch.tensor([[[2.0, 3.0, 5.0, 7.0]]], dtype=torch.float64, requires_grad=True)
    table = torch.tensor([[1.0, 1.0, 0.0, 0.0], [0.0, -1.0, 1.0, 0.0]], dtype=torch.float32)
    result = m.rope(x, torch.tensor([1]), theta=10000000.0, cos_sin_cache=table)
    torch.testing.assert_close(
        result, torch.tensor([[[-5.0, -3.0, 2.0, -7.0]]], dtype=torch.float64), rtol=0, atol=0
    )
    result.sum().backward()
    torch.testing.assert_close(
        x.grad, torch.tensor([[[1.0, -1.0, -1.0, -1.0]]], dtype=torch.float64), rtol=0, atol=0
    )
    with pytest.raises(ValueError, match="covering positions"):
        m.rope(x, torch.tensor([2]), theta=10000000.0, cos_sin_cache=table)
    with pytest.raises(ValueError, match="frozen"):
        m.rope(x, torch.tensor([1]), theta=10000000.0, cos_sin_cache=table.requires_grad_())


def test_noncausal_window_and_neox_rotation_oracle():
    positions = torch.tensor([4, 5, 6])
    key_positions = torch.tensor([1, 2, 3, 4, 5, 6])
    expected = np.array(
        [
            [False, True, True, True, True, True],
            [False, False, True, True, True, True],
            [False, False, False, True, True, True],
        ]
    )
    np.testing.assert_array_equal(m.mask_reference(positions, key_positions, 2), expected)
    x = torch.arange(24, dtype=torch.float64).reshape(3, 2, 4) / 10
    actual = m.rope(x, positions, theta=10000000.0)
    np.testing.assert_allclose(
        actual, m.rope_oracle(x, positions, 10000000.0), rtol=1e-14, atol=1e-14
    )
    np.testing.assert_allclose(actual.square().sum(-1), x.square().sum(-1), rtol=1e-14)


def test_gqa_oracle_gradient_and_masked_key_independence():
    q = torch.tensor(
        [[[0.2, 0.3], [0.4, -0.1]], [[0.1, -0.2], [0.3, 0.7]]],
        dtype=torch.float64,
        requires_grad=True,
    )
    k = torch.tensor(
        [[[0.8, -0.3]], [[0.2, 0.5]], [[-0.1, 0.4]]], dtype=torch.float64, requires_grad=True
    )
    v = torch.tensor(
        [[[0.3, -0.2]], [[0.8, 0.1]], [[0.4, 0.7]]], dtype=torch.float64, requires_grad=True
    )
    mask = torch.tensor([[False, True, True], [False, True, True]])
    actual = m.attend(q, k, v, mask)
    np.testing.assert_allclose(
        actual.detach(), m.attention_oracle(q.detach(), k.detach(), v.detach(), mask), rtol=1e-14
    )
    grads = torch.autograd.grad(actual.sum(), (q, k, v))
    assert torch.equal(grads[1][0], torch.zeros_like(grads[1][0]))
    assert torch.equal(grads[2][0], torch.zeros_like(grads[2][0]))
    for which, tensor in enumerate((q, k, v)):
        for index in np.ndindex(tuple(tensor.shape)):
            arrays = [z.detach().numpy().copy() for z in (q, k, v)]
            arrays[which][index] += 1e-6
            plus = m.attention_oracle(*arrays, mask).sum()
            arrays[which][index] -= 2e-6
            minus = m.attention_oracle(*arrays, mask).sum()
            assert grads[which][index].item() == pytest.approx(
                (plus - minus) / 2e-6, abs=1e-9, rel=1e-7
            )


def inputs():
    c = dict(m.NATIVE, hidden=3, q_heads=2, kv_heads=1, head_dim=2, block_size=2, window_left=2)
    w = {
        "qkv": torch.arange(24, dtype=torch.float64).reshape(8, 3) / 30,
        "output": torch.arange(12, dtype=torch.float64).reshape(3, 4) / 20,
        "q_norm": torch.tensor([0.7, 1.2], dtype=torch.float64),
        "k_norm": torch.tensor([1.1, 0.8], dtype=torch.float64),
    }
    return (
        c,
        w,
        torch.tensor([[0.1, 0.3, 0.2], [0.7, -0.2, 0.4]], dtype=torch.float64),
        torch.tensor([[0.4, 0.6, -0.1], [0.2, 0.8, 0.5]], dtype=torch.float64),
    )


def full_oracle(x, ctx, w, c):
    def norm(z, heads, weight):
        z = z.reshape(-1, heads, c["head_dim"])
        out = np.empty_like(z)
        for t in range(len(z)):
            for head in range(heads):
                out[t, head] = (
                    z[t, head]
                    / np.sqrt(sum(a * a for a in z[t, head]) / c["head_dim"] + c["epsilon"])
                    * weight
                )
        return out

    projected = x @ w["qkv"].T
    q, k, v = np.split(projected, [4, 6], axis=-1)
    ck, cv = np.split(ctx @ w["qkv"][4:].T, [2], axis=-1)
    q = m.rope_oracle(norm(q, 2, w["q_norm"]), [4, 5], c["theta"])
    k = m.rope_oracle(norm(k, 1, w["k_norm"]), [4, 5], c["theta"])
    ck = m.rope_oracle(norm(ck, 1, w["k_norm"]), [2, 3], c["theta"])
    out = m.attention_oracle(
        q,
        np.concatenate((ck, k)),
        np.concatenate((cv.reshape(-1, 1, 2), v.reshape(-1, 1, 2))),
        m.mask_reference([4, 5], [2, 3, 4, 5], 2),
    )
    return out.reshape(2, 4) @ w["output"].T


def test_target_context_projection_and_proposal_gradient():
    c, w, x, ctx = inputs()
    x.requires_grad_()
    ctx.requires_grad_()
    result = m.forward(
        x,
        ctx,
        torch.tensor([4, 5]),
        torch.tensor([2, 3]),
        weights=w,
        config=c,
        context_identity="raw-target-capture/projector receipt fixture",
    )
    arrays = {key: z.numpy() for key, z in w.items()}
    np.testing.assert_allclose(
        result["output"].detach(),
        full_oracle(x.detach().numpy(), ctx.detach().numpy(), arrays, c),
        rtol=1e-13,
    )
    assert result["mask"][0, -1]  # future proposal visible, not a causal-LM substitute
    assert not result["mask"][1, 0]  # left edge excluded for later query
    gradients = torch.autograd.grad(result["output"].sum(), (x, ctx))
    for which, tensor in enumerate((x, ctx)):
        for index in np.ndindex(tuple(tensor.shape)):
            args = [x.detach().numpy().copy(), ctx.detach().numpy().copy()]
            args[which][index] += 1e-6
            plus = full_oracle(*args, arrays, c).sum()
            args[which][index] -= 2e-6
            minus = full_oracle(*args, arrays, c).sum()
            assert gradients[which][index].item() == pytest.approx(
                (plus - minus) / 2e-6, rel=1e-6, abs=1e-8
            )


def test_schema_support_and_frozen_weight_guards():
    c, w, x, ctx = inputs()
    args = (x, ctx, torch.tensor([4, 5]), torch.tensor([2, 3]))
    with pytest.raises(ValueError, match="noncausal"):
        m.forward(*args, weights=w, config=dict(c, causal=True), context_identity="fixture")
    with pytest.raises(ValueError, match="visible context"):
        m.forward(
            x,
            ctx[:1],
            torch.tensor([4, 5]),
            torch.tensor([3]),
            weights=w,
            config=c,
            context_identity="fixture",
        )
    with pytest.raises(ValueError, match="contiguous"):
        m.forward(
            x,
            ctx,
            torch.tensor([4, 6]),
            torch.tensor([2, 3]),
            weights=w,
            config=c,
            context_identity="fixture",
        )
    w["qkv"].requires_grad_()
    with pytest.raises(ValueError, match="frozen"):
        m.forward(*args, weights=w, config=c, context_identity="fixture")


def test_rope_gradient_independent_scalar_fd():
    x = torch.arange(8, dtype=torch.float64).reshape(1, 2, 4).requires_grad_()
    positions = torch.tensor([19])
    grad = torch.autograd.grad(m.rope(x, positions, theta=10000000.0).square().sum(), x)[0]
    np.testing.assert_allclose(grad, 2 * x.detach(), rtol=1e-14, atol=1e-14)

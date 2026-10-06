from __future__ import annotations

import dflash_grouped_conv_autograd as m
import numpy as np
import pytest

torch = pytest.importorskip("torch")


@pytest.mark.parametrize("block", [3, 4])
def test_scalar_oracle_and_no_cross_block(block):
    x = torch.arange(2 * block * 4, dtype=torch.float64).reshape(2 * block, 4) / 10
    base = torch.tensor([[1.0, 2.0, 3.0, 4.0], [0.2, 0.3, 0.4, 0.5]], dtype=torch.float64)
    delta = torch.arange(2 * block * 2 * 2, dtype=torch.float64).reshape(2 * block, 2, 2) / 100
    actual = m.convolve(x, delta, base, block_size=block, group_size=2)
    np.testing.assert_allclose(
        actual.numpy(), m.oracle(x, delta, base, block_size=block, group_size=2), rtol=1e-14
    )
    changed = x.clone()
    changed[block - 1] = 999
    after = m.convolve(changed, delta, base, block_size=block, group_size=2)
    assert torch.equal(actual[block:], after[block:])


def test_prepare_finish_reuses_input_projection_and_derivative():
    x = torch.tensor(
        [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6], [0.7, 0.8]], dtype=torch.float64, requires_grad=True
    )
    base = torch.tensor([[[1.0, 1.0], [0.3, 0.4]], [[0.8, 0.9], [0.2, 0.1]]], dtype=torch.float64)
    weight = torch.arange(8, dtype=torch.float64).reshape(4, 2) / 20

    def value(z):
        before, coefficients = m.prepare(z, base, weight, block_size=2, group_size=2)
        return m.finish(before.square(), coefficients, base, block_size=2, group_size=2)

    coeff = (x.detach().numpy() @ weight.numpy().T).reshape(4, 2, 2, 1)
    pre = m.oracle(x.detach(), coeff[:, 0], base[0], block_size=2, group_size=2)
    expected = m.oracle(pre**2, coeff[:, 1], base[1], block_size=2, group_size=2)
    np.testing.assert_allclose(value(x).detach(), expected, rtol=1e-14)
    gradient = torch.autograd.grad(value(x).sum(), x)[0]
    for row in range(4):
        for col in range(2):
            plus, minus = x.detach().clone(), x.detach().clone()
            plus[row, col] += 1e-6
            minus[row, col] -= 1e-6

            def scalar(z):
                raw = z.numpy()
                c = (raw @ weight.numpy().T).reshape(4, 2, 2, 1)
                a = m.oracle(raw, c[:, 0], base[0], block_size=2, group_size=2)
                return m.oracle(a**2, c[:, 1], base[1], block_size=2, group_size=2).sum()

            fd = (scalar(plus) - scalar(minus)) / 2e-6
            assert gradient[row, col].item() == pytest.approx(float(fd), rel=1e-7, abs=1e-9)


def test_guards_and_actual_checkpoint_dimensions():
    assert m.NATIVE_SHAPES["kernel_projection"] == (2 * 2 * (5120 // 16), 5120)
    x = torch.ones((4, 2), dtype=torch.float64)
    delta = torch.zeros((4, 2, 1), dtype=torch.float64)
    base = torch.ones((2, 2), dtype=torch.float64)
    with pytest.raises(ValueError, match="complete blocks"):
        m.convolve(x[:3], delta[:3], base, block_size=2, group_size=2)
    with pytest.raises(ValueError, match="frozen"):
        m.convolve(x, delta, base.requires_grad_(), block_size=2, group_size=2)
    with pytest.raises(ValueError, match="taps fit"):
        m.geometry(2, 1, 2, 2)

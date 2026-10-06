"""Partial-selector controls; native saved q values are finite FP32 evidence only."""

import importlib
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def m(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    return importlib.import_module("dflash_selector_autograd_reference")


def arrays():
    ids = np.array([[[1, 3], [4, 6]]], np.int64)
    path = np.array([[1, 0]], np.int64)
    anchor = np.array([0], np.int64)
    unary = np.array([[[0.0, 1.0], [0.2, -0.3]]])
    hidden = np.array([[[0.3, -0.2], [0.7, 0.4]]])
    pred = np.arange(14, dtype=float).reshape(7, 2) / 13
    succ = np.flip(pred, axis=0).copy()
    temps = np.array([0.7])
    return ids, path, anchor, unary, hidden, pred, succ, temps


def test_predecessor_conditional_changes_future_not_initial(m):
    args = list(arrays())
    a = m.value_reference(*args)
    args[1] = np.array([[0, 0]], np.int64)
    b = m.value_reference(*args)
    np.testing.assert_array_equal(a[:, 0], b[:, 0])
    assert not np.allclose(a[:, 1], b[:, 1])
    np.testing.assert_allclose(a.sum(-1), 1)


@pytest.mark.parametrize("kind", ["duplicate", "index", "vocab", "nan", "temperature", "dtype"])
def test_unsupported_schema_rejected(m, kind):
    args = list(arrays())
    if kind == "duplicate":
        args[0][0, 0, 1] = 1
    elif kind == "index":
        args[1][0, 0] = 2
    elif kind == "vocab":
        args[0][0, 0, 0] = 7
    elif kind == "nan":
        args[3][0, 0, 0] = np.nan
    elif kind == "temperature":
        args[-1][0] = 0
    else:
        args[0] = args[0].astype(np.int32)
    with pytest.raises(ValueError):
        m.value_reference(*args)


def test_saved_native_selector_rows_value_control(m):
    # Actual 001-bisect-00 return from run20261004-074036-cdee73146039.
    # path [29,41] selects second-slot predecessor1, not row marginal.
    ids = np.array([[[11, 29], [41, 53]]], np.int64)
    path = np.array([[1, 0]], np.int64)
    anchor = np.array([0], np.int64)
    unary = np.array([[[0, np.float32(np.log(3))], [0, np.float32(np.log(7))]]], np.float64)
    q = m.value_reference(
        ids,
        path,
        anchor,
        unary,
        np.zeros((1, 2, 1)),
        np.zeros((54, 1)),
        np.zeros((54, 1)),
        np.ones(1),
    )
    native = np.array([[[0.25, 0.7500000596046448], [0.125, 0.8750000596046448]]])
    np.testing.assert_allclose(q, native, atol=1e-7, rtol=0)
    assert not np.array_equal(q, native)  # no invented bitwise CUDA law equality


def test_torch_autograd_matches_scalar_oracle_and_finite_difference(m):
    torch = pytest.importorskip("torch")
    args = arrays()
    tensors = [
        torch.tensor(x, dtype=torch.int64 if x.dtype == np.int64 else torch.float64) for x in args
    ]
    tensors[3].requires_grad_(True)
    tensors[4].requires_grad_(True)
    result = m.conditional_rows(*tensors)
    np.testing.assert_allclose(result["q"].detach().numpy(), m.value_reference(*args), rtol=1e-13)
    loss = result["q"][0, 1, 0]
    loss.backward()
    epsilon = 1e-6
    for field, tensor in [(3, tensors[3]), (4, tensors[4])]:
        plus = [x.copy() for x in args]
        minus = [x.copy() for x in args]
        plus[field][0, 1, 0] += epsilon
        minus[field][0, 1, 0] -= epsilon
        expected = (m.value_reference(*plus)[0, 1, 0] - m.value_reference(*minus)[0, 1, 0]) / (
            2 * epsilon
        )
        assert tensor.grad[0, 1, 0].item() == pytest.approx(expected, rel=1e-6, abs=1e-9)
    np.testing.assert_allclose(result["dense_q"].detach().numpy().sum(-1), 1)
    assert result["predecessor_ids"].tolist() == [[0, 3]]


def test_shared_head_support_transform_and_gradient(m):
    torch = pytest.importorskip("torch")
    hidden = torch.tensor([[[1.0, 2.0]]], dtype=torch.float64, requires_grad=True)
    head = torch.tensor([[1.0, 0.0], [0.0, 1.0], [2.0, 1.0]], dtype=torch.float64)
    ids = torch.tensor([[[2, 0]]], dtype=torch.int64)
    logits = m.selected_head_logits(hidden, head, ids, multiplier=2, softcap=3)
    np.testing.assert_allclose(logits.detach().numpy(), 3 * np.tanh(np.array([[[8.0, 2.0]]]) / 3))
    logits.sum().backward()
    assert hidden.grad.abs().sum() > 0
    with pytest.raises(ValueError):
        m.selected_head_logits(hidden, head, ids + 9)


@pytest.mark.parametrize("shape", [(1, 1), (1, 1, 0)])
def test_shared_head_rejects_missing_or_empty_support_axis(m, shape):
    torch = pytest.importorskip("torch")
    with pytest.raises(ValueError, match="schema"):
        m.selected_head_logits(
            torch.ones(1, 1, 2), torch.ones(3, 2), torch.zeros(shape, dtype=torch.int64)
        )

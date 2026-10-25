import hashlib
from types import SimpleNamespace

import pytest
import torch
from preference_targets import KEY, install_eagle3_adapter, preference_mask, tilt_targets


def test_tilt_keeps_support_and_honest_component():
    p = torch.tensor([[0.7, 0.2, 0.1, 0.0]])
    before = p.clone()
    state = torch.get_rng_state().clone()
    got = tilt_targets(p, torch.tensor([False, True, False, True]))
    assert got[0, 1] > p[0, 1]
    assert got[0, 3] == 0
    torch.testing.assert_close(got.sum(-1), torch.ones(1))
    assert torch.all(got >= 0.5 * p)
    assert torch.equal(p, before) and torch.equal(torch.get_rng_state(), state)


def test_zero_mix_is_identity():
    p = torch.tensor([[0.3, 0.7]])
    assert tilt_targets(p, torch.tensor([True, False]), mix=0) is p


@pytest.mark.parametrize("kwargs", [{"beta": -1}, {"beta": 0.6}, {"mix": 0.6}])
def test_bounded_parameters(kwargs):
    with pytest.raises(ValueError):
        tilt_targets(torch.ones(1), torch.ones(1, dtype=torch.bool), **kwargs)


def test_offsets_and_special_tokens():
    target_ids = [2, 5, 9]
    t2d = torch.zeros(10, dtype=torch.bool)
    t2d[target_ids] = True
    got = preference_mask(torch.tensor([2, 4, 7]), t2d, {5})
    want = [x != 5 and hashlib.sha256(f"{KEY}:{x}".encode()).digest()[0] < 64 for x in target_ids]
    assert got.tolist() == want
    with pytest.raises(ValueError):
        preference_mask(torch.tensor(target_ids), t2d, set())


def test_adapter_preserves_honest_metrics_and_draft_gradient():
    class Native:
        lk_loss_type = None

        def _acc_and_loss(self, **kwargs):
            self.seen = kwargs
            return -(kwargs["target_p"] * kwargs["logits"].log_softmax(-1)).sum()

    install_eagle3_adapter(SimpleNamespace(OnlineEagle3Model=Native), special_ids=set())
    model = Native()
    # A supplied mask isolates the loss adapter from vocabulary-fixture hashing.
    model._armc_preference_mask = torch.tensor([False, True])
    p = torch.tensor([[0.8, 0.2]])
    honest = p * 0.9
    ids = torch.tensor([0])
    logits = torch.zeros_like(p, requires_grad=True)
    loss = model._acc_and_loss(
        logits=logits, target_p=p, target_p_on_draft=honest, target_token_ids=ids
    )
    assert model.seen["target_p_on_draft"] is honest
    assert model.seen["target_token_ids"] is ids
    assert model.seen["target_p"][0, 1] > p[0, 1]
    loss.backward()
    assert torch.isfinite(logits.grad).all()
    assert logits.grad[0, 1] < 0.3
    with pytest.raises(RuntimeError):
        install_eagle3_adapter(SimpleNamespace(OnlineEagle3Model=Native), special_ids=set())

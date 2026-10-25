"""CPU checks of ``vr_dflash`` against SGLang 0.5.21's own ``DFlashWorkerV2`` methods.

Imports the real ``sglang.srt.speculative.dflash_worker_v2`` (no GPU needed), patches it with
``vr_dflash.patch_worker`` and calls the patched methods on hand-built tensors with a stand-in
``self``. On CPU the stock ``_accept_block`` takes its eager greedy branch. Its sampled branch needs
CUDA kernels, so the sampled tests report them available and stand in for
``compute_dflash_sampling_correct_drafts_and_bonus`` (the hook uses only its output types).

Run on the cluster login node with the SGLang venv's python:
    SPECDEC_ASD_SRC=.../ASD/src SPECDEC_SSD_SRC=.../SSD SPECDEC_MARS_SRC=.../MARS \
        PYTHONPATH=<pytest>:<this dir> python -m pytest test_vr_dflash.py
"""

import json
import os
from types import SimpleNamespace

import pytest
import sglang.srt.speculative.dflash_worker_v2 as W
import torch
import vr_core
import vr_dflash

ASD_SRC = os.environ["SPECDEC_ASD_SRC"]
SSD_SRC = os.environ["SPECDEC_SSD_SRC"]
MARS_SRC = os.environ["SPECDEC_MARS_SRC"]
TOP_K_ALL = 1 << 30  # SGLang's "whole vocabulary"
V, H, B, BS = 64, 32, 8, 6
METHODS = ("forward_batch_generation", "_accept_block", "_greedy_sample_from_vocab_parallel_head")
ORIG = {name: W.DFlashWorkerV2.__dict__[name] for name in METHODS}


def _patch(monkeypatch, rule, eager_sampler=False):
    monkeypatch.setenv("SPECDEC_VERIFY_RULE", json.dumps(rule))
    monkeypatch.setenv("SPECDEC_ASD_SRC", ASD_SRC)
    monkeypatch.setenv("SPECDEC_SSD_SRC", SSD_SRC)
    monkeypatch.setenv("SPECDEC_MARS_SRC", MARS_SRC)
    monkeypatch.delenv("SPECDEC_VERIFY_TRACE", raising=False)
    if eager_sampler:
        monkeypatch.setenv("SGLANG_DFLASH_EAGER_DRAFT_SAMPLER", "1")
    else:
        monkeypatch.delenv("SGLANG_DFLASH_EAGER_DRAFT_SAMPLER", raising=False)
    monkeypatch.setattr(vr_core, "_RULE", None)
    for name, fn in ORIG.items():
        monkeypatch.setattr(W.DFlashWorkerV2, name, fn)  # restored after the test
    vr_dflash.patch_worker(W)
    monkeypatch.setattr(vr_dflash, "_reqs", [SimpleNamespace(rid=f"r{i}") for i in range(BS)])
    return W.DFlashWorkerV2


def _worker():
    return SimpleNamespace(
        _selector_sample=None,
        block_size=B,
        _use_triton_accept_bonus=False,
        _tp_sync=SimpleNamespace(sync=lambda site, values: values),
    )


def _chain(seed, top):
    """Candidates whose proposals match the target's argmax for a chosen prefix per row."""
    g = torch.Generator().manual_seed(seed)
    cand = torch.randint(0, V, (BS, B), generator=g)
    for r in range(BS):
        m = r % B  # 0 .. B-1 matching proposals
        cand[r, 1 : m + 1] = top[r, :m]
        if m < B - 1 and cand[r, m + 1] == top[r, m]:
            cand[r, m + 1] = (top[r, m] + 1) % V
    return cand


def _accept_args(cand, logits):
    return dict(
        candidates=cand,
        next_token_logits=logits.view(BS * B, V),
        sampling_info=None,
        draft_input=None,
        prefix_lens=torch.arange(BS, dtype=torch.int64) * 10 + 100,
        bs=BS,
    )


def test_greedy_reproduces_stock(monkeypatch):
    cls = _patch(monkeypatch, {"rule": "greedy"})
    for seed in range(5):
        logits = torch.randn(BS, B, V, generator=torch.Generator().manual_seed(seed))
        cand = _chain(seed, logits.argmax(-1))
        args = _accept_args(cand, logits)
        stock = ORIG["_accept_block"](_worker(), **args)
        ours = cls._accept_block(_worker(), **args)
        assert stock[4] is None and ours[4] is None  # eager branch: new_seq_lens left to caller
        for s, o in zip(stock, ours, strict=True):
            if s is None:
                continue
            assert s.dtype == o.dtype and s.shape == o.shape and torch.equal(s, o)
        assert ours[0].tolist() == [r % B for r in range(BS)]


def test_greedy_rule_that_disagrees_with_stock_raises(monkeypatch):
    cls = _patch(monkeypatch, {"rule": "greedy"})
    monkeypatch.setattr(vr_core, "decide", lambda *a, **k: (0, 0))  # a broken greedy rule
    logits = torch.randn(BS, B, V, generator=torch.Generator().manual_seed(0))
    args = _accept_args(_chain(0, logits.argmax(-1)), logits)
    with pytest.raises(RuntimeError, match="disagrees with stock"):
        cls._accept_block(_worker(), **args)


def test_asd_writes_back_consistent_block(monkeypatch):
    cls = _patch(
        monkeypatch,
        {
            "rule": "asd",
            "risk_budget": 8.0,
            "max_regret_per_value": 0.25,
            "max_relaxed_tokens_per_block": 2,
        },
    )
    logits = torch.randn(BS, B, V, generator=torch.Generator().manual_seed(7))
    cand = _chain(7, logits.argmax(-1))
    accept, commit, bonus, out, _, _ = cls._accept_block(_worker(), **_accept_args(cand, logits))
    assert (
        accept.dtype == torch.int32 and commit.dtype == torch.int32 and bonus.dtype == torch.int64
    )
    for r in range(BS):
        a = int(accept[r])
        assert a >= r % B  # never fewer than greedy
        assert int(commit[r]) == a + 1
        assert out[r, :a].tolist() == cand[r, 1 : a + 1].tolist() and int(out[r, a]) == int(
            bonus[r]
        )
        assert int(bonus[r]) == int(logits[r, a].argmax())


def _head_step(cls, worker, seed):
    g = torch.Generator().manual_seed(seed)
    lm_head = SimpleNamespace(weight=torch.randn(V, H, generator=g).to(torch.bfloat16))
    hidden = torch.randn(BS * (B - 1), H, generator=g).to(torch.bfloat16)
    drafts = cls._greedy_sample_from_vocab_parallel_head(
        worker, hidden_states=hidden, lm_head=lm_head
    )
    cand = torch.cat([torch.randint(0, V, (BS, 1), generator=g), drafts.view(BS, B - 1)], dim=1)
    logits = torch.randn(BS, B, V, generator=g)
    return cand, logits, hidden, lm_head


def test_ssd_gets_head_logits(monkeypatch):
    cls = _patch(monkeypatch, {"rule": "ssd", "alpha1": 0.3, "alpha2": 0.8}, eager_sampler=True)
    seen = []
    decide = vr_core.decide
    monkeypatch.setattr(vr_core, "decide", lambda *a, **k: seen.append(a) or decide(*a, **k))
    worker = _worker()
    cand, logits, hidden, lm_head = _head_step(cls, worker, 3)
    expected = torch.matmul(hidden, lm_head.weight.T).view(BS, B - 1, V)
    cls._accept_block(worker, **_accept_args(cand, logits))
    assert len(seen) == BS
    for r, (rid, chain, target, draft) in enumerate(seen):
        assert rid == f"r{r}" and chain == cand[r].tolist()
        assert torch.equal(target, logits[r]) and torch.equal(draft, expected[r])


def test_ssd_rejects_mismatched_drafts(monkeypatch):
    cls = _patch(monkeypatch, {"rule": "ssd", "alpha1": 0.3, "alpha2": 0.8}, eager_sampler=True)
    worker = _worker()
    cand, logits, _, _ = _head_step(cls, worker, 4)
    cand[2, 3] = (cand[2, 3] + 1) % V
    with pytest.raises(RuntimeError, match="do not match drafts"):
        cls._accept_block(worker, **_accept_args(cand, logits))


def test_ssd_without_captured_logits_raises(monkeypatch):
    cls = _patch(monkeypatch, {"rule": "ssd", "alpha1": 0.3, "alpha2": 0.8}, eager_sampler=True)
    monkeypatch.setattr(vr_dflash, "_draft_logits", None)
    logits = torch.randn(BS, B, V)
    with pytest.raises(RuntimeError, match="no drafter logits"):
        cls._accept_block(_worker(), **_accept_args(_chain(0, logits.argmax(-1)), logits))


def test_ssd_needs_eager_draft_sampler(monkeypatch):
    with pytest.raises(RuntimeError, match="SGLANG_DFLASH_EAGER_DRAFT_SAMPLER"):
        _patch(monkeypatch, {"rule": "ssd", "alpha1": 0.3, "alpha2": 0.8})


def test_non_greedy_sampling_raises(monkeypatch):
    cls = _patch(monkeypatch, {"rule": "greedy"})
    logits = torch.randn(BS, B, V)
    args = _accept_args(_chain(0, logits.argmax(-1)), logits)
    args["sampling_info"] = SimpleNamespace(is_all_greedy=False)
    with pytest.raises(RuntimeError, match="greedy-only"):
        cls._accept_block(_worker(), **args)


MARS_RULE = {"rule": "mars", "relaxation_threshold": 0.9, "seed": 0}


def _sampling_info(top_ks, min_p=False):
    return SimpleNamespace(
        is_all_greedy=all(k <= 1 for k in top_ks),
        need_min_p_sampling=min_p,
        sampling_seed=None,
        temperatures=torch.tensor([[0.7 + 0.05 * r] for r in range(BS)]),
        top_ps=torch.tensor([0.9 - 0.02 * r for r in range(BS)]),
        top_ks=torch.tensor(top_ks, dtype=torch.int32),
    )


def _fake_sampling_kernels(monkeypatch, calls):
    def fake(*, candidates, next_token_logits, sampling_info, max_top_k, uniform_top_k_value):
        calls.append(1)
        bs = candidates.shape[0]
        return torch.zeros(bs, dtype=torch.int32), torch.zeros(bs, dtype=torch.int64)

    monkeypatch.setattr(W, "is_dflash_sampling_verify_available", lambda: True)
    monkeypatch.setattr(W, "compute_dflash_sampling_correct_drafts_and_bonus", fake)


def test_mars_sampled_batch(monkeypatch):
    cls = _patch(monkeypatch, MARS_RULE, eager_sampler=True)
    calls = []
    _fake_sampling_kernels(monkeypatch, calls)
    seen = []
    decide = vr_core.decide

    def spy(*a, **k):
        out = decide(*a, **k)
        seen.append((a, k, out))
        return out

    monkeypatch.setattr(vr_core, "decide", spy)
    worker = _worker()
    cand, logits, hidden, lm_head = _head_step(cls, worker, 5)
    top_ks = [TOP_K_ALL, 1, 20, TOP_K_ALL, 1, 40]  # rows 1 and 4 are greedy (temperature 0)
    args = _accept_args(cand, logits)
    args["sampling_info"] = info = _sampling_info(top_ks)
    args["draft_input"] = SimpleNamespace(max_top_k=None, uniform_top_k_value=None)
    accept, commit, bonus, out, new_seq_lens, target_predict = cls._accept_block(worker, **args)
    assert calls == [1]  # the stock sampled branch ran (for its output types)
    assert new_seq_lens is None and target_predict is None
    assert (
        accept.dtype == torch.int32 and commit.dtype == torch.int32 and bonus.dtype == torch.int64
    )
    expected_draft = torch.matmul(hidden, lm_head.weight.T).view(BS, B - 1, V)
    assert len(seen) == BS
    for r, ((rid, chain, target, draft), kw, (a, b)) in enumerate(seen):
        assert rid == f"r{r}" and chain == cand[r].tolist() and kw["hook"] == "dflash"
        assert torch.equal(target, logits[r]) and torch.equal(draft, expected_draft[r])
        if top_ks[r] == 1:
            assert kw["sampling"] is None
            greedy = 0
            while greedy < B - 1 and cand[r, greedy + 1] == logits[r, greedy].argmax():
                greedy += 1
            assert a == greedy and b == int(logits[r, a].argmax())
        else:
            assert kw["sampling"] == {
                "temperature": float(info.temperatures[r, 0]),
                "top_p": float(info.top_ps[r]),
                "top_k": top_ks[r],
            }
        # The rule's (accepted, bonus) is written back as is: no re-sampling.
        assert int(accept[r]) == a and int(bonus[r]) == b and int(commit[r]) == a + 1
        assert out[r, :a].tolist() == cand[r, 1 : a + 1].tolist() and int(out[r, a]) == b


def test_mars_greedy_batch_reproduces_stock(monkeypatch):
    cls = _patch(monkeypatch, MARS_RULE, eager_sampler=True)
    worker = _worker()
    cand, logits, _, _ = _head_step(cls, worker, 6)
    args = _accept_args(cand, logits)
    args["sampling_info"] = _sampling_info([1] * BS)
    stock = ORIG["_accept_block"](_worker(), **args)
    ours = cls._accept_block(worker, **args)
    for s, o in zip(stock, ours, strict=True):
        if s is None:
            assert o is None
            continue
        assert s.dtype == o.dtype and s.shape == o.shape and torch.equal(s, o)


def test_mars_sampled_without_kernels_raises(monkeypatch):
    cls = _patch(monkeypatch, MARS_RULE, eager_sampler=True)
    monkeypatch.setattr(W, "is_dflash_sampling_verify_available", lambda: False)
    worker = _worker()
    cand, logits, _, _ = _head_step(cls, worker, 7)
    args = _accept_args(cand, logits)
    args["sampling_info"] = _sampling_info([TOP_K_ALL] * BS)
    with pytest.raises(RuntimeError, match="greedy argmax"):
        cls._accept_block(worker, **args)


def test_mars_min_p_raises(monkeypatch):
    cls = _patch(monkeypatch, MARS_RULE, eager_sampler=True)
    _fake_sampling_kernels(monkeypatch, [])
    worker = _worker()
    cand, logits, _, _ = _head_step(cls, worker, 8)
    args = _accept_args(cand, logits)
    args["sampling_info"] = _sampling_info([TOP_K_ALL] * BS, min_p=True)
    args["draft_input"] = SimpleNamespace(max_top_k=None, uniform_top_k_value=None)
    with pytest.raises(RuntimeError, match="min_p"):
        cls._accept_block(worker, **args)


def test_mars_needs_eager_draft_sampler(monkeypatch):
    with pytest.raises(RuntimeError, match="SGLANG_DFLASH_EAGER_DRAFT_SAMPLER"):
        _patch(monkeypatch, MARS_RULE)

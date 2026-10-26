"""CPU checks of ``vr_dspark`` against SGLang 0.5.21's own ``dspark_verify`` module.

Imports the real ``sglang.srt.speculative.dspark_components.dspark_verify`` (no GPU needed),
patches it with ``vr_dspark.patch_verify`` and calls the patched ``accept_draft_tokens`` on
hand-built tensors. The greedy test runs the real stock accept; the others stand in a stock with
the same signature (its sampled branch needs CUDA kernels; the hook uses only its output types).

Run on the cluster login node with the SGLang venv's python:
    SPECDEC_ASD_SRC=.../ASD/src SPECDEC_SSD_SRC=.../SSD SPECDEC_MARS_SRC=.../MARS \
        PYTHONPATH=<pytest>:<this dir> python -m pytest test_vr_dspark.py
"""

import json
import os
from types import SimpleNamespace

import pytest
import sglang.srt.speculative.dspark_components.dspark_verify as M
import torch
import vr_core
import vr_dspark

ASD_SRC = os.environ["SPECDEC_ASD_SRC"]
SSD_SRC = os.environ["SPECDEC_SSD_SRC"]
MARS_SRC = os.environ["SPECDEC_MARS_SRC"]
STOCK = M.accept_draft_tokens
V, N, BS = 32, 5, 4  # vocab, verify tokens per row (anchor + 4 proposals), rows
TOP_K_ALL = 1 << 30  # SGLang's "whole vocabulary" in the batch fields
# MARS_TEST_ROUND=n shifts the sampled test's seeds, so repeated runs check new random cases.
ROUND = 1000 * int(os.environ.get("MARS_TEST_ROUND", "0"))


def _fake_stock(
    *,
    candidates,
    target_logits,
    draft_block,
    sampling_info,
    draft_input,
    gamma,
    verify_num_draft_tokens,
    cutoff_layout=None,
    fused_argmax=False,
):
    bs = candidates.shape[0]
    return (
        torch.zeros(bs, dtype=torch.int32),
        torch.zeros(bs, dtype=torch.int64),
        torch.zeros(bs, dtype=torch.int32),
    )


def _patch(monkeypatch, rule, stock=_fake_stock):
    monkeypatch.setenv("SPECDEC_VERIFY_RULE", json.dumps(rule))
    monkeypatch.setenv("SPECDEC_ASD_SRC", ASD_SRC)
    monkeypatch.setenv("SPECDEC_SSD_SRC", SSD_SRC)
    monkeypatch.setenv("SPECDEC_MARS_SRC", MARS_SRC)
    monkeypatch.setenv("SGLANG_DSPARK_FOLDED_PROPOSAL", "0")
    monkeypatch.delenv("SPECDEC_VERIFY_TRACE", raising=False)
    monkeypatch.setattr(vr_core, "_RULE", None)
    monkeypatch.setattr(M, "accept_draft_tokens", stock)  # restored after the test
    vr_dspark.patch_verify(M)
    monkeypatch.setattr(vr_dspark, "_reqs", [SimpleNamespace(rid=f"r{i}") for i in range(BS)])
    return M.accept_draft_tokens


def _sampling(rows):
    """SGLang's batch fields; a row is None (greedy: top_k 1) or (temperature, top_p, top_k)."""
    rows = [(1.0, 1.0, 1) if r is None else r for r in rows]
    return SimpleNamespace(
        is_all_greedy=all(k <= 1 for _, _, k in rows),
        need_min_p_sampling=False,
        sampling_seed=None,
        temperatures=torch.tensor([[t] for t, _, _ in rows]),
        top_ps=torch.tensor([p for _, p, _ in rows]),
        top_ks=torch.tensor([k for _, _, k in rows], dtype=torch.int32),
    )


def _case(seed, sampled_rows=()):
    """Target and drafter logits, and candidates: greedy rows propose the drafter's argmax,
    sampled rows a random draw (as DSpark's sampler does)."""
    g = torch.Generator().manual_seed(seed)
    target = torch.randn(BS, N, V, generator=g) * 3
    draft = torch.randn(BS, N - 1, V, generator=g) * 3
    # make the drafter agree with the target for a different prefix length per row
    for r in range(BS):
        draft[r, : r % N] = target[r, : r % N]
    cand = torch.zeros(BS, N, dtype=torch.int64)
    cand[:, 0] = torch.randint(0, V, (BS,), generator=g)
    cand[:, 1:] = draft.argmax(-1)
    for r in sampled_rows:
        cand[r, 1:] = torch.multinomial(torch.softmax(draft[r], -1), 1, generator=g)[:, 0]
    return cand, target, draft


def _block(draft, sampling_info):
    greedy = (
        torch.ones(BS, dtype=torch.bool)
        if sampling_info is None
        else (sampling_info.top_ks <= 1).view(-1)
    )
    return SimpleNamespace(corrected_logits=draft, greedy_mask=greedy, temperatures=torch.ones(BS))


def _call(accept, cand, target, draft, sampling_info, cutoff_layout=None):
    return accept(
        candidates=cand,
        target_logits=target.reshape(BS * N, V),
        draft_block=_block(draft, sampling_info),
        sampling_info=sampling_info,
        draft_input=None,
        gamma=N - 1,
        verify_num_draft_tokens=N,
        cutoff_layout=cutoff_layout,
    )


def _greedy_want(cand, target):
    out = [vr_core.Greedy().decide("r", cand[r].tolist(), target[r])[:2] for r in range(BS)]
    return [a for a, _ in out], [b for _, b in out]


@pytest.mark.parametrize("seed", range(5))
def test_greedy_rule_matches_stock_and_greedy_matching(monkeypatch, seed):
    accept = _patch(monkeypatch, {"rule": "greedy"}, stock=STOCK)
    cand, target, draft = _case(seed)
    stock = STOCK(
        candidates=cand,
        target_logits=target.reshape(BS * N, V),
        draft_block=_block(draft, None),
        sampling_info=None,
        draft_input=None,
        gamma=N - 1,
        verify_num_draft_tokens=N,
    )
    got = _call(accept, cand, target, draft, None)
    assert got[0].tolist() == stock[0].tolist() and got[1].tolist() == stock[1].tolist()
    assert (got[0].tolist(), got[1].tolist()) == _greedy_want(cand, target)
    assert got[0].dtype == stock[0].dtype and got[1].dtype == stock[1].dtype


@pytest.mark.parametrize("seed", range(5))
def test_greedy_rule_matches_stock_with_cutoff(monkeypatch, seed):
    # Rows 2 and 3 agree with the drafter past their cutoff, so stock trims them (cap_trim_lens).
    accept = _patch(monkeypatch, {"rule": "greedy"}, stock=STOCK)
    cand, target, draft = _case(seed)
    layout = SimpleNamespace(verify_lens=torch.tensor([N, 3, 2, 2], dtype=torch.int32))
    stock = STOCK(
        candidates=cand,
        target_logits=target.reshape(BS * N, V),
        draft_block=_block(draft, None),
        sampling_info=None,
        draft_input=None,
        gamma=N - 1,
        verify_num_draft_tokens=N,
        cutoff_layout=layout,
    )
    assert min(stock[2].tolist()[2:]) > 0  # the case does reach the trim
    got = _call(accept, cand, target, draft, None, cutoff_layout=layout)
    assert [t.tolist() for t in got] == [t.tolist() for t in stock]


def test_greedy_rule_that_disagrees_with_stock_raises(monkeypatch):
    accept = _patch(monkeypatch, {"rule": "greedy"})  # the fake stock accepts nothing
    cand, target, draft = _case(0)
    with pytest.raises(RuntimeError, match="disagrees with stock"):
        _call(accept, cand, target, draft, None)


def test_cap_trim_kept_only_where_rule_matches_stock(monkeypatch):
    cand, target, draft = _case(0)
    want, _ = _greedy_want(cand, target)

    def trimming_stock(
        *,
        candidates,
        target_logits,
        draft_block,
        sampling_info,
        draft_input,
        gamma,
        verify_num_draft_tokens,
        cutoff_layout=None,
        fused_argmax=False,
    ):
        # Rows 0 and 1 accept what the rule will; rows 2 and 3 one more.
        lens = [want[0], want[1], want[2] + 1, want[3] + 1]
        return (
            torch.tensor(lens, dtype=torch.int32),
            torch.zeros(BS, dtype=torch.int64),
            torch.ones(BS, dtype=torch.int32),
        )

    # MARS on greedy rows is greedy matching, and is not checked against stock.
    accept = _patch(
        monkeypatch, {"rule": "mars", "relaxation_threshold": 0.9, "seed": 0}, stock=trimming_stock
    )
    got = _call(accept, cand, target, draft, _sampling([None] * BS))
    assert got[0].tolist() == want
    assert got[2].tolist() == [1, 1, 0, 0] and got[2].dtype == torch.int32


class _Worker:
    def __init__(self, simulate=0.0):
        self._simulate_acc_len = simulate

    def _forward_decode(self, batch, on_publish, grammar_barrier=None):
        return "stock"


def _worker_module(world_size):
    group = SimpleNamespace(world_size=world_size)
    cls = type("DSparkWorkerV2", (_Worker,), {})
    return SimpleNamespace(DSparkWorkerV2=cls, get_parallel=lambda: SimpleNamespace(tp_group=group))


def test_worker_hook_keeps_requests_and_checks_setup():
    module = _worker_module(1)
    vr_dspark.patch_worker(module)
    batch = SimpleNamespace(reqs=["a"])
    assert module.DSparkWorkerV2()._forward_decode(batch, None) == "stock"
    assert vr_dspark._reqs is None
    with pytest.raises(RuntimeError, match="SIMULATE_ACC_LEN"):
        module.DSparkWorkerV2(simulate=2.0)._forward_decode(batch, None)
    module = _worker_module(2)
    vr_dspark.patch_worker(module)
    with pytest.raises(RuntimeError, match="tp=1"):
        module.DSparkWorkerV2()._forward_decode(batch, None)


@pytest.mark.parametrize("seed", range(5))
def test_mars_greedy_rows_are_greedy(monkeypatch, seed):
    accept = _patch(monkeypatch, {"rule": "mars", "relaxation_threshold": 0.9, "seed": seed})
    cand, target, draft = _case(seed)
    got = _call(accept, cand, target, draft, _sampling([None] * BS))
    assert (got[0].tolist(), got[1].tolist()) == _greedy_want(cand, target)


def test_greedy_row_with_wrong_drafter_logits_raises(monkeypatch):
    accept = _patch(monkeypatch, {"rule": "ssd", "alpha1": 0.3, "alpha2": 0.8})
    cand, target, draft = _case(0)
    cand[1, 2] = (cand[1, 2] + 1) % V
    with pytest.raises(RuntimeError, match="do not match drafts"):
        _call(accept, cand, target, draft, None)


def test_sampled_rows_take_non_argmax_proposals(monkeypatch):
    # Sampled rows draw their proposals, so they are not checked against the argmax.
    accept = _patch(monkeypatch, {"rule": "mars", "relaxation_threshold": 0.9, "seed": 0})
    cand, target, draft = _case(1, sampled_rows=(1, 3))
    assert (
        cand[1, 1:].tolist() != draft[1].argmax(-1).tolist()
        or cand[3, 1:].tolist() != draft[3].argmax(-1).tolist()
    )
    s = (1.0, 1.0, TOP_K_ALL)
    _call(accept, cand, target, draft, _sampling([None, s, None, s]))


def test_stock_that_scales_logits_in_place_is_refused(monkeypatch):
    def scaling_stock(
        *,
        candidates,
        target_logits,
        draft_block,
        sampling_info,
        draft_input,
        gamma,
        verify_num_draft_tokens,
        cutoff_layout=None,
        fused_argmax=False,
    ):
        target_logits.div_(0.7)
        return _fake_stock(
            candidates=candidates,
            target_logits=target_logits,
            draft_block=draft_block,
            sampling_info=sampling_info,
            draft_input=draft_input,
            gamma=gamma,
            verify_num_draft_tokens=verify_num_draft_tokens,
        )

    accept = _patch(
        monkeypatch,
        {"rule": "mars", "relaxation_threshold": 0.9, "draft_q": "one", "seed": 0},
        stock=scaling_stock,
    )
    cand, target, draft = _case(0)
    with pytest.raises(RuntimeError, match="changed the target logits"):
        _call(accept, cand, target, draft, _sampling([(0.7, 0.8, 20)] * BS))


def test_greedy_only_rule_refuses_sampled_batch(monkeypatch):
    accept = _patch(
        monkeypatch,
        {
            "rule": "asd",
            "risk_budget": 8.0,
            "max_regret_per_value": 0.25,
            "max_relaxed_tokens_per_block": 2,
        },
    )
    cand, target, draft = _case(0)
    with pytest.raises(RuntimeError, match="greedy-only"):
        _call(accept, cand, target, draft, _sampling([None, (0.7, 0.8, 20), None, None]))


def test_min_p_is_refused(monkeypatch):
    accept = _patch(monkeypatch, {"rule": "mars", "relaxation_threshold": 0.9, "seed": 0})
    cand, target, draft = _case(0)
    info = _sampling([(0.7, 0.8, 20)] * BS)
    info.need_min_p_sampling = True
    with pytest.raises(RuntimeError, match="min_p"):
        _call(accept, cand, target, draft, info)


@pytest.mark.parametrize("sampling", [(1.0, 1.0, TOP_K_ALL), (0.7, 0.8, 20), (0.6, 0.95, 3)])
def test_mars_q_one_sampled_first_token_is_target(monkeypatch, sampling):
    # Relaxation off and q = 1: each sampled row's first emitted token follows its processed
    # target row, with fresh sampled proposals every step (DSpark's sampled drafts) and a greedy
    # row in the same batch staying greedy.
    accept = _patch(
        monkeypatch,
        {"rule": "mars", "relaxation_threshold": 1e9, "draft_q": "one", "seed": ROUND + 7},
    )
    rows = [None, sampling, sampling, sampling]
    info = _sampling(rows)
    _, target, draft = _case(ROUND + 3)
    rule = vr_core.rule()
    want = [None] + [
        torch.softmax(
            rule.processor(
                {"temperature": sampling[0], "top_p": sampling[1], "top_k": sampling[2]}, V
            )(None, target[r, :1].clone())[0],
            -1,
        )
        for r in (1, 2, 3)
    ]
    g = torch.Generator().manual_seed(ROUND + 11)
    n = 6000
    counts = torch.zeros(BS, V)
    for _ in range(n):
        cand = torch.zeros(BS, N, dtype=torch.int64)
        cand[:, 1:] = draft.argmax(-1)
        for r in (1, 2, 3):
            cand[r, 1:] = torch.multinomial(torch.softmax(draft[r], -1), 1, generator=g)[:, 0]
        accepted, bonus, _ = _call(accept, cand, target, draft, info)
        for r in (1, 2, 3):
            counts[r, cand[r, 1] if accepted[r] > 0 else bonus[r]] += 1
        a0, b0 = vr_core.Greedy().decide("r", cand[0].tolist(), target[0])[:2]
        assert (int(accepted[0]), int(bonus[0])) == (a0, b0)
    tol = 5 * (0.25 / n) ** 0.5
    for r in (1, 2, 3):
        assert (counts[r] / n - want[r]).abs().max() < tol, (r, counts[r] / n, want[r])


@pytest.mark.parametrize("sampling", [(1.0, 1.0, TOP_K_ALL), (0.7, 0.8, 20), (0.6, 0.95, 3)])
def test_trace_compares_stock_and_rule_target(monkeypatch, tmp_path, sampling):
    # With tracing on, each sampled row's line carries stock's target p(d) (built by SGLang's own
    # functions) next to the rule's processed p(d): the two must be the same distribution.
    accept = _patch(
        monkeypatch, {"rule": "mars", "relaxation_threshold": 1e9, "draft_q": "one", "seed": ROUND}
    )
    monkeypatch.setenv("SPECDEC_VERIFY_TRACE", str(tmp_path))
    monkeypatch.setattr(vr_core, "_TRACE", None)
    t, p, k = sampling
    info = _sampling([None, sampling, sampling, sampling])
    info.need_top_k_sampling = k < TOP_K_ALL
    info.need_top_p_sampling = p < 1.0
    for seed in range(ROUND, ROUND + 5):
        cand, target, draft = _case(seed, sampled_rows=(1, 2, 3))
        accept(
            candidates=cand,
            target_logits=target.reshape(BS * N, V),
            draft_block=_block(draft, info),
            sampling_info=info,
            draft_input=SimpleNamespace(max_top_k=min(k, V), uniform_top_k_value=min(k, V)),
            gamma=N - 1,
            verify_num_draft_tokens=N,
        )
    vr_core._TRACE.close()
    monkeypatch.setattr(vr_core, "_TRACE", None)
    lines = [
        json.loads(line) for f in tmp_path.glob("*.jsonl") for line in f.read_text().splitlines()
    ]
    sampled = [line for line in lines if line["sampled"]]
    assert len(sampled) == 15
    for line in sampled:
        assert len(line["p_stock"]) == len(line["p_rule"]) == len(line["q"]) == N - 1
        assert line["p_stock"] == pytest.approx(line["p_rule"], abs=2e-5), line
        assert all(0 < x <= 1 for x in line["q"])  # proposals are draws from q
        assert line["stock_accepted"] == 0  # the fake stock's answer

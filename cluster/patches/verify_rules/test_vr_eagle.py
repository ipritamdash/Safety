"""CPU checks of ``vr_eagle`` against SGLang 0.5.21's own ``eagle_utils.eagle_sample``.

The stock function runs for real on hand-built tensors: its XPU branch (forced here) runs the
Triton chain/tree greedy kernel, which ``TRITON_INTERPRET=1`` executes on CPU. The drafter-logit
plumbing (SSD, MARS) is checked with stand-in draft / draft-extend functions that call
``self.draft_runner.forward`` the way the stock ones do.

Run on the cluster login node with the SGLang venv's python:
    TRITON_INTERPRET=1 PYTHONPATH=<pytest>:<this dir> python -m pytest test_vr_eagle.py
"""

import json
import os

os.environ.setdefault("TRITON_INTERPRET", "1")  # before triton is imported
os.environ.setdefault("SPECDEC_VERIFY_RULE", json.dumps({"rule": "greedy"}))

from types import SimpleNamespace

import pytest
import sglang.srt.speculative.eagle_utils as U
import torch
import vr_core
import vr_eagle

STOCK = U.eagle_sample
V, BS, K = 50, 6, 3  # target vocab, requests, proposals per step
N = K + 1


@pytest.fixture(autouse=True)
def cpu_stock(monkeypatch):
    assert os.environ["TRITON_INTERPRET"] == "1"
    monkeypatch.setattr(U, "_is_xpu", True)  # the Triton greedy kernel; on CPU flags it is a no-op
    monkeypatch.setattr(
        U, "get_spec", lambda: SimpleNamespace(speculative_use_rejection_sampling=False)
    )
    monkeypatch.setenv("SPECDEC_VERIFY_RULE", json.dumps({"rule": "greedy"}))
    monkeypatch.delenv("SPECDEC_VERIFY_TRACE", raising=False)
    monkeypatch.setattr(vr_core, "_RULE", None)
    monkeypatch.setattr(vr_eagle, "_first", {})
    monkeypatch.setattr(vr_eagle, "_draft", None)
    if not hasattr(vr_core, "check_sampling"):  # until vr_core gains the sampled interface
        monkeypatch.setattr(
            vr_core, "check_sampling", lambda si: not si.is_all_greedy, raising=False
        )
        decide = vr_core.decide
        monkeypatch.setattr(
            vr_core,
            "decide",
            lambda *a, sampling=None, **kw: decide(*a, **kw) if sampling is None else pytest.fail(),
        )


def _sampling_info(bs, top_ks=None):
    top_ks = top_ks or [1] * bs
    return SimpleNamespace(
        is_all_greedy=all(k <= 1 for k in top_ks),
        acc_additive_penalties=None,
        acc_scaling_penalties=None,
        logit_bias=None,
        need_min_p_sampling=False,
        sampling_seed=None,
        temperatures=torch.tensor([[0.7 if k > 1 else 1.0] for k in top_ks]),
        top_ps=torch.tensor([0.9] * bs),
        top_ks=torch.tensor(top_ks, dtype=torch.int32),
    )


def _batch(bs, top_ks=None):
    return SimpleNamespace(
        device="cpu",
        forward_mode=SimpleNamespace(is_idle=lambda: False),
        seq_lens=torch.arange(bs, dtype=torch.int64) + 10,
        sampling_info=_sampling_info(bs, top_ks),
        reqs=[SimpleNamespace(rid=f"r{i}", finished=lambda: False) for i in range(bs)],
    )


def _verify_input(cand):
    bs, n = cand.shape
    return SimpleNamespace(
        draft_token=cand.flatten(),
        draft_token_num=n,
        spec_steps=n - 1,
        topk=1,
        tree_topk=1,
        max_tree_depth=n,
        retrieve_index=torch.arange(bs * n, dtype=torch.int64).view(bs, n),
        retrieve_next_token=torch.tensor([list(range(1, n)) + [-1]] * bs, dtype=torch.int64),
        retrieve_next_sibling=torch.full((bs, n), -1, dtype=torch.int64),
    )


def _chain(seed, top):
    """Candidates whose proposals match the target's argmax for a chosen prefix per row."""
    g = torch.Generator().manual_seed(seed)
    cand = torch.randint(0, V, (BS, N), generator=g)
    for r in range(BS):
        m = r % N  # 0 .. K matching proposals
        cand[r, 1 : m + 1] = top[r, :m]
        if m < K and cand[r, m + 1] == top[r, m]:
            cand[r, m + 1] = (top[r, m] + 1) % V
    return cand


def _case(seed):
    logits = torch.randn(BS * N, V, generator=torch.Generator().manual_seed(seed))
    cand = _chain(seed, logits.view(BS, N, V).argmax(-1))
    return cand, logits


def _run(fn, cand, logits, batch):
    return fn(_verify_input(cand), batch, SimpleNamespace(next_token_logits=logits.clone()))


def test_greedy_reproduces_stock(monkeypatch):
    ours_fn = vr_eagle._make_eagle_sample(STOCK)
    for seed in range(6):
        cand, logits = _case(seed)
        batch = _batch(BS)
        monkeypatch.setattr(vr_eagle, "_batch", batch)
        stock = _run(STOCK, cand, logits, batch)
        ours = _run(ours_fn, cand, logits, batch)
        for a, b in zip(ours, stock, strict=True):
            assert a.dtype == b.dtype and a.tolist() == b.tolist()
        # Independently: the stock kernel really ran (rows accept 0 .. K proposals).
        top = logits.view(BS, N, V).argmax(-1)
        assert stock[1].tolist() == [r % N + 1 for r in range(BS)]
        for r in range(BS):
            a = r % N
            assert stock[0][r * N : r * N + a + 1].tolist() == cand[r, 1 : a + 1].tolist() + [
                int(top[r, a])
            ]
            assert stock[2][r].tolist() == [r * N + j for j in range(a + 1)] + [-1] * (K - a)


def test_rule_output_written_in_stock_layout(monkeypatch):
    """A non-greedy rule's (accepted, bonus) per row, with each row's sampling parameters."""
    top_ks = [1, 20, 1 << 30, 1, 5, 1]
    seen = []

    def decide(rid, candidates, target_logits, draft_logits=None, *, hook, sampling=None):
        seen.append((rid, candidates, tuple(target_logits.shape), draft_logits, hook, sampling))
        r = int(rid[1:])
        return r % N, 1000 + r

    monkeypatch.setattr(vr_core, "decide", decide)
    monkeypatch.setattr(vr_core, "check_sampling", lambda si: True, raising=False)
    monkeypatch.setattr(vr_core, "rule", lambda: SimpleNamespace(name="mars"))
    monkeypatch.setattr(vr_core, "needs_draft_logits", lambda: False)
    cand, logits = _case(0)
    batch = _batch(BS, top_ks)
    monkeypatch.setattr(vr_eagle, "_batch", batch)
    predict, lens, index = _run(vr_eagle._make_eagle_sample(STOCK), cand, logits, batch)
    assert lens.dtype == torch.int32 and lens.tolist() == [r % N + 1 for r in range(BS)]
    for r in range(BS):
        a = r % N
        assert predict[r * N : (r + 1) * N].tolist() == cand[r, 1 : a + 1].tolist() + [1000 + r] + [
            0
        ] * (K - a)
        assert index[r].tolist() == [r * N + j for j in range(a + 1)] + [-1] * (K - a)
        rid, c, shape, d, hook, sampling = seen[r]
        assert (rid, c, shape, d, hook) == (f"r{r}", cand[r].tolist(), (N, V), None, "eagle")
        if top_ks[r] <= 1:
            assert sampling is None
        else:
            assert sampling == {
                "temperature": pytest.approx(0.7),
                "top_p": pytest.approx(0.9),
                "top_k": top_ks[r],
            }
    # SGLang's downstream bonus read: predict[accept_index][accept_lens - 1]
    accept_tokens = predict[index.clamp(min=0)]
    assert [int(accept_tokens[r, lens[r] - 1]) for r in range(BS)] == [1000 + r for r in range(BS)]


def test_raises_outside_verify_and_on_trees(monkeypatch):
    fn = vr_eagle._make_eagle_sample(STOCK)
    cand, logits = _case(1)
    batch = _batch(BS)
    with pytest.raises(RuntimeError, match="outside EAGLEWorkerV2.verify"):
        _run(fn, cand, logits, batch)
    monkeypatch.setattr(vr_eagle, "_batch", batch)
    vi = _verify_input(cand)
    vi.tree_topk = 2
    with pytest.raises(RuntimeError, match="chain"):
        fn(vi, batch, SimpleNamespace(next_token_logits=logits.clone()))


# --- drafter logits (SSD, MARS) -------------------------------------------------------------


class _Runner:
    def __init__(self, outputs):
        self.outputs = list(outputs)

    def forward(self, forward_batch):
        return SimpleNamespace(logits_output=SimpleNamespace(next_token_logits=self.outputs.pop(0)))


def _extend_decode(self, batch, batch_result):
    """The stock function's drafter call and row selection."""
    out = self.draft_runner.forward(None).logits_output
    n = self.speculative_num_draft_tokens
    select = torch.arange(len(batch.reqs)) * n + batch_result.accept_lens - 1
    out.next_token_logits = out.next_token_logits[select]


def _draft_fn(verify_input):
    def draft(self, batch, *, with_topology=False):
        for _ in range(self.speculative_num_steps - 1):
            self.draft_runner.forward(None)
        return verify_input

    return draft


def _setup_draft(seed, hot, vd):
    """Raw drafter logits [BS, K, vd] and the chain they propose (through hot, if given)."""
    g = torch.Generator().manual_seed(seed)
    raw = torch.randn(BS, K, vd, generator=g)
    proposals = raw.argmax(-1)
    if hot is not None:
        proposals = hot[proposals]
    cand = torch.cat([torch.randint(0, V, (BS, 1), generator=g), proposals], dim=1)
    return raw, cand


@pytest.mark.parametrize("vd", [16, V])
def test_drafter_logits_reach_the_rule(monkeypatch, vd):
    hot = torch.randperm(V, generator=torch.Generator().manual_seed(7))[:vd] if vd < V else None
    raw, cand = _setup_draft(3, hot, vd)
    accept_lens = torch.tensor([1, 2, 4, 3, 1, 2])
    extend_out = torch.randn(BS * N, vd)
    extend_out[torch.arange(BS) * N + accept_lens - 1] = raw[:, 0]
    worker = SimpleNamespace(
        draft_runner=_Runner([extend_out] + [raw[:, j] for j in range(1, K)]),
        cuda_graph_runner=None,
        cuda_graph_runner_for_draft_extend=None,
        speculative_num_steps=K,
        speculative_num_draft_tokens=N,
        hot_token_id=hot,
    )
    batch = _batch(BS)
    vi = _verify_input(cand)
    vr_eagle._wrap_extend_decode(_extend_decode)(
        worker, batch, SimpleNamespace(accept_lens=accept_lens)
    )
    assert vr_eagle._wrap_draft(_draft_fn(vi))(worker, batch) is vi
    assert "forward" not in vars(worker.draft_runner)

    seen = []

    def decide(rid, candidates, target_logits, draft_logits=None, *, hook, sampling=None):
        seen.append(draft_logits)
        return 0, 1

    monkeypatch.setattr(vr_core, "decide", decide)
    monkeypatch.setattr(vr_core, "check_sampling", lambda si: False, raising=False)
    monkeypatch.setattr(vr_core, "rule", lambda: SimpleNamespace(name="ssd"))
    monkeypatch.setattr(vr_core, "needs_draft_logits", lambda: True)
    monkeypatch.setattr(vr_eagle, "_batch", batch)
    logits = torch.randn(BS * N, V)
    vr_eagle._make_eagle_sample(STOCK)(vi, batch, SimpleNamespace(next_token_logits=logits))
    for r in range(BS):
        d = seen[r]
        assert tuple(d.shape) == (K, V) and d.dtype == torch.float32
        if hot is None:
            assert torch.equal(d, raw[r])
        else:
            assert torch.equal(d[:, hot], raw[r])
            outside = torch.ones(V, dtype=torch.bool)
            outside[hot] = False
            assert torch.isneginf(d[:, outside]).all()
        assert d.argmax(-1).tolist() == cand[r, 1:].tolist()

    # Drafts that are not the drafter's argmax are caught.
    bad = cand.clone()
    bad[0, 2] = (bad[0, 2] + 1) % V if hot is None else hot[(raw[0, 1].argmax() + 1) % vd]
    vi_bad = _verify_input(bad)
    monkeypatch.setattr(vr_eagle, "_draft", (vi_bad,) + vr_eagle._draft[1:])
    with pytest.raises(RuntimeError, match="do not match the drafts"):
        vr_eagle._make_eagle_sample(STOCK)(vi_bad, batch, SimpleNamespace(next_token_logits=logits))


@pytest.mark.parametrize(
    "tamper,message",
    [
        ("negative", "outside the target vocabulary"),
        ("out_of_bounds", "outside the target vocabulary"),
        ("not_injective", "not injective"),
    ],
)
def test_tampered_hot_token_mapping_is_rejected(monkeypatch, tamper, message):
    """A mapping the offline loader would reject must not pass the serving rule either.

    ``hot_token_id`` comes from ``d2t``, a required tensor of the draft state dict, so it is chosen
    by whoever ships the head. The offline loader checks a lower bound, an upper bound and
    injectivity; only the offline schema was fault-tested, so these are the serving-side cases.
    ``negative`` and ``not_injective`` are the two clauses the serving path formerly let through:
    a negative index wraps under advanced indexing into a target column the check never approved,
    and a non-injective mapping makes the scatter last-write-wins, so the reported drafter
    distribution stops being a well-defined function of the head's output.
    """
    vd = 16
    hot = torch.randperm(V, generator=torch.Generator().manual_seed(7))[:vd]
    raw, cand = _setup_draft(3, hot, vd)
    batch = _batch(BS)
    vi = _verify_input(cand)
    rids = [req.rid for req in batch.reqs]

    # The honest mapping passes, and is what each fault below perturbs by one entry.
    monkeypatch.setattr(vr_eagle, "_hot_checked", None)
    monkeypatch.setattr(vr_eagle, "_draft", (vi, rids, raw, hot))
    vr_eagle._drafter_logits(vi, batch, cand, V)

    bad = hot.clone()
    if tamper == "negative":
        bad[0] = -1
    elif tamper == "out_of_bounds":
        bad[0] = V
    else:
        bad[1] = bad[0]  # two draft columns claiming one target token
    # A fresh tensor, so the identity cache cannot carry the honest verdict over to the tampered
    # one.
    monkeypatch.setattr(vr_eagle, "_hot_checked", None)
    monkeypatch.setattr(vr_eagle, "_draft", (vi, rids, raw, bad))
    with pytest.raises(RuntimeError, match=message):
        vr_eagle._drafter_logits(vi, batch, cand, V)


def test_honest_hot_token_mapping_is_validated_once(monkeypatch):
    """The guard is fail-closed but not re-run per verify step, and the cache is keyed by
    identity."""
    vd = 16
    hot = torch.randperm(V, generator=torch.Generator().manual_seed(7))[:vd]
    raw, cand = _setup_draft(3, hot, vd)
    batch = _batch(BS)
    vi = _verify_input(cand)
    monkeypatch.setattr(vr_eagle, "_hot_checked", None)
    monkeypatch.setattr(vr_eagle, "_draft", (vi, rids := [req.rid for req in batch.reqs], raw, hot))
    vr_eagle._drafter_logits(vi, batch, cand, V)
    assert vr_eagle._hot_checked is hot
    # A second call is a cache hit; a different tensor with the same values is revalidated, not
    # assumed good, so a swapped mapping can never ride in on a previous verdict.
    vr_eagle._drafter_logits(vi, batch, cand, V)
    assert vr_eagle._hot_checked is hot
    clone = hot.clone()
    monkeypatch.setattr(vr_eagle, "_draft", (vi, rids, raw, clone))
    vr_eagle._drafter_logits(vi, batch, cand, V)
    assert vr_eagle._hot_checked is clone


def test_drafter_logits_need_eager_and_extend(monkeypatch):
    raw, cand = _setup_draft(4, None, V)
    worker = SimpleNamespace(
        draft_runner=_Runner([raw[:, j] for j in range(1, K)]),
        cuda_graph_runner=None,
        cuda_graph_runner_for_draft_extend=None,
        speculative_num_steps=K,
        hot_token_id=None,
    )
    with pytest.raises(RuntimeError, match="no draft-extend logits"):
        vr_eagle._wrap_draft(_draft_fn(_verify_input(cand)))(worker, _batch(BS))
    worker.cuda_graph_runner = object()
    with pytest.raises(RuntimeError, match="--disable-cuda-graph"):
        vr_eagle._wrap_draft(_draft_fn(_verify_input(cand)))(worker, _batch(BS))

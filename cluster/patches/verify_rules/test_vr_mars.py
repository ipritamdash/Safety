"""CPU checks of ``vr_core.MARS`` against the upstream MARS code (needs the clone, torch,
transformers).

Run on the cluster login node:
    SPECDEC_MARS_SRC=.../MARS PYTHONPATH=<pytest>:<this dir> python -m pytest test_vr_mars.py

What is checked:
- at temperature 0 the rule is plain greedy matching (upstream's greedy branch);
- with relaxation off (threshold above any ratio) and ``draft_q: "one"`` the first emitted token is
  distributed as the processed target distribution, i.e. the wiring of chain, processor and added
  token samples exactly; with upstream's own q (the default) it follows upstream's formula instead;
- with relaxation always on, a proposal is kept exactly when it is in the target's top two;
- the ratio is upstream's raw-logit ratio, so it changes when all logits are shifted by a constant
  (roadmap Appendix F: zero, negative and shifted logits); this is upstream's behaviour, kept;
- the processor follows SGLang's sampling fields (no top-k at -1 or >= vocab, no top-p at 1) and
  SGLang's order (top-k, renormalise, top-p), not upstream's (top-p, then top-k).
"""

import os
import subprocess

import pytest
import torch
import vr_core

MARS_SRC = os.environ["SPECDEC_MARS_SRC"]
V = 8
# MARS_TEST_ROUND=n shifts every seed, so repeated runs check new random cases.
ROUND = 1000 * int(os.environ.get("MARS_TEST_ROUND", "0"))


def _mars(threshold, **extra):
    return vr_core.MARS({"rule": "mars", "relaxation_threshold": threshold, **extra}, MARS_SRC)


def test_clone_is_pinned_commit():
    head = subprocess.check_output(["git", "-C", MARS_SRC, "rev-parse", "HEAD"], text=True).strip()
    assert head == vr_core.MARS_COMMIT


@pytest.mark.parametrize("seed", range(20))
def test_greedy_is_greedy_matching(seed):
    g = torch.Generator().manual_seed(ROUND + seed)
    rule, greedy = _mars(0.9), vr_core.Greedy()
    for _ in range(20):
        k = int(torch.randint(1, 7, (1,), generator=g))
        target = torch.randn(k + 1, V, generator=g) * 3
        top = target.argmax(-1).tolist()
        # proposals that follow the target for a random number of steps, then differ
        keep = int(torch.randint(0, k + 1, (1,), generator=g))
        drafts = top[:keep] + [(t + 1) % V for t in top[keep:k]]
        cand = [5] + drafts
        assert rule.decide("r", cand, target)[:2] == greedy.decide("r", cand, target)[:2]


def _tol(n):
    # five standard deviations of a frequency estimated from n draws (worst case p = 1/2)
    return 5 * (0.25 / n) ** 0.5


def _first_token_freq(rule, cand, target, draft, sampling, n):
    counts = torch.zeros(V)
    for _ in range(n):
        accepted, bonus, _ = rule.decide("r", cand, target, draft, sampling)
        counts[cand[1] if accepted > 0 else bonus] += 1
    return counts / n


SAMPLINGS = [
    {"temperature": 1.0, "top_p": 1.0, "top_k": -1},
    {"temperature": 0.7, "top_p": 0.8, "top_k": 20},
    {"temperature": 0.6, "top_p": 0.95, "top_k": 3},
]


def _processed(rule, sampling, row):
    return torch.softmax(rule.processor(sampling, V)(None, row[None].clone())[0], -1)


@pytest.mark.parametrize("sampling", SAMPLINGS)
@pytest.mark.parametrize("seed", range(6))
def test_relaxation_off_q_one_samples_target(sampling, seed):
    g = torch.Generator().manual_seed(ROUND + 100 + seed)
    target = torch.randn(3, V, generator=g) * 2
    draft = torch.randn(2, V, generator=g) * 2
    cand = [5] + draft.argmax(-1).tolist()
    rule = _mars(1e9, draft_q="one", seed=ROUND + seed)
    want = _processed(rule, sampling, target[0])
    got = _first_token_freq(rule, cand, target, None, sampling, 20000)
    assert (got - want).abs().max() < _tol(20000), (got, want)


@pytest.mark.parametrize("sampling", SAMPLINGS)
@pytest.mark.parametrize("seed", range(4))
def test_relaxation_off_q_one_second_token(sampling, seed):
    # Given the first proposal was kept, the next emitted token follows the target's second row.
    g = torch.Generator().manual_seed(ROUND + 200 + seed)
    target = torch.randn(3, V, generator=g) * 2
    d0 = int(target[0].argmax())  # likely kept, so the conditional sample is large
    d1 = int(torch.randn(V, generator=g).argmax())
    rule = _mars(1e9, draft_q="one", seed=ROUND + seed)
    counts = torch.zeros(V)
    for _ in range(30000):
        accepted, bonus, _ = rule.decide("r", [5, d0, d1], target, None, sampling)
        if accepted >= 1:
            counts[d1 if accepted >= 2 else bonus] += 1
    assert counts.sum() > 5000
    got = counts / counts.sum()
    want = _processed(rule, sampling, target[1])
    assert (got - want).abs().max() < _tol(counts.sum()), (got, want)


@pytest.mark.parametrize("seed", range(6))
def test_relaxation_off_upstream_q_follows_upstream_formula(seed):
    # Upstream keeps a proposal d with probability min(1, p(d)/q(d)) and, on a reject, zeroes
    # p(d) before drawing the added token. With argmax proposals q(d) is not where d came from.
    g = torch.Generator().manual_seed(ROUND + 300 + seed)
    sampling = SAMPLINGS[0]
    target = torch.randn(2, V, generator=g)
    draft = torch.randn(1, V, generator=g) * 3
    d = int(draft[0].argmax())
    cand = [5, d]
    p = torch.softmax(target[0], -1)
    q = float(torch.softmax(draft[0], -1)[d])
    keep = min(1.0, float(p[d]) / q)
    want = p * (1 - keep) / (1 - p[d])
    want[d] = keep
    rule = _mars(1e9, seed=ROUND + seed)
    got = _first_token_freq(rule, cand, target, draft, sampling, 20000)
    assert (got - want).abs().max() < _tol(20000), (got, want)


def test_upstream_q_differs_from_target():
    # A fixed case where upstream's rule is far from the target: the drafter puts less mass on its
    # argmax d (0.3) than the target does (0.5), so d is always kept, though the target gives 0.5.
    sampling = SAMPLINGS[0]
    p = torch.tensor([0.5, 0.2, 0.1, 0.1, 0.05, 0.03, 0.01, 0.01])
    q = torch.tensor([0.3, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1])
    target = torch.stack([p.log(), p.log()])
    draft = q.log()[None]
    rule = _mars(1e9, seed=ROUND)
    got = _first_token_freq(rule, [5, 0], target, draft, sampling, 2000)
    assert got[0] == 1.0
    rule = _mars(1e9, draft_q="one", seed=ROUND)
    got = _first_token_freq(rule, [5, 0], target, draft, sampling, 20000)
    assert (got - p).abs().max() < _tol(20000), got


@pytest.mark.parametrize("seed", range(10))
def test_relaxation_on_keeps_top_two(seed):
    g = torch.Generator().manual_seed(ROUND + seed)
    rule = _mars(-1e9, seed=ROUND + seed)  # every ratio is above this, so relaxation always applies
    sampling = SAMPLINGS[0]
    for _ in range(30):
        k = 4
        target = torch.randn(k + 1, V, generator=g) + 5  # positive logits
        draft = torch.randn(k, V, generator=g)
        top2 = target.topk(2, -1).indices.tolist()
        drafts = [int(torch.randint(0, V, (1,), generator=g)) for _ in range(k)]
        accepted, bonus, info = rule.decide("r", [5] + drafts, target, draft, sampling)
        want = 0
        while want < k and drafts[want] in top2[want]:
            want += 1
        assert accepted == want
        assert info["relaxed"] == min(want + 1, k) and info["relaxed_accepted"] == want


def test_ratio_is_raw_logit_ratio_and_not_shift_invariant():
    sampling = SAMPLINGS[0]
    rule = _mars(0.9, seed=0)
    base = torch.tensor([4.0, 3.8, 0.0, -1.0, -2.0, -3.0, -4.0, -5.0])
    draft = torch.zeros(1, V)
    draft[0, 1] = 5.0
    ratios = {}
    for shift in (0.0, -4.0, -10.0, 10.0):
        target = torch.stack([base + shift, base + shift])
        _, _, info = rule.decide("r", [5, 1], target, draft, sampling)
        ratios[shift] = info["ratios"][0]
        l1, l2 = float(base[0] + shift), float(base[1] + shift)
        assert ratios[shift] == round(l2 / (l1 + 1e-10), 4)
    # Same probabilities, different decisions: 0.95 relaxes, the 10-shift ratio (0.986) relaxes,
    # a top logit at 0 gives a huge negative ratio (no relaxation), both negative gives > 1.
    assert ratios[0.0] > 0.9 and ratios[10.0] > 0.9
    assert ratios[-4.0] < 0.9
    assert ratios[-10.0] > 1.0


def test_relaxed_keep_is_deterministic():
    # Draft 1 is the target's runner-up and the ratio is above threshold: always kept.
    rule = _mars(0.9, seed=0)
    target = torch.tensor([[4.0, 3.8, 0, 0, 0, 0, 0, 0]] * 2)
    draft = torch.zeros(1, V)
    draft[0, 1] = 5.0
    for _ in range(200):
        assert rule.decide("r", [5, 1], target, draft, SAMPLINGS[0])[0] == 1


def test_processor_mapping():
    rule = _mars(0.9)

    def names(s, vocab=100):
        return [type(w).__name__ for w in rule.processor(s, vocab)]

    assert rule.processor(None, V) is None
    assert rule.processor({"temperature": 0.0, "top_p": 1.0, "top_k": -1}, V) is None
    assert names({"temperature": 1.0, "top_p": 1.0, "top_k": -1}) == []
    assert names({"temperature": 1.0, "top_p": 1.0, "top_k": 1 << 30}) == []
    assert names({"temperature": 0.7, "top_p": 0.8, "top_k": 20}) == [
        "TemperatureLogitsWarper",
        "TopKLogitsWarper",
        "TopPLogitsWarper",
    ]
    # a top-k at or above the vocabulary is no top-k
    assert names({"temperature": 0.7, "top_p": 0.8, "top_k": 20}, vocab=20) == [
        "TemperatureLogitsWarper",
        "TopPLogitsWarper",
    ]


def _sglang_probs(logits, t, top_p, top_k):
    """SGLang's target distribution: temperature, keep the top k, renormalise, then keep the
    smallest prefix whose mass before the token is below top_p, renormalise."""
    p = torch.softmax(logits / t, -1)
    if 0 < top_k < p.numel():
        p = torch.where(p >= p.topk(top_k).values[-1], p, torch.zeros_like(p))
        p = p / p.sum()
    sorted_p, order = p.sort(descending=True)
    keep = (sorted_p.cumsum(0) - sorted_p) < top_p
    out = torch.zeros_like(p)
    out[order[keep]] = sorted_p[keep]
    return out / out.sum()


def test_processor_order_is_sglang_on_a_case_where_orders_differ():
    # p = .36 .27 .18 .09 ...: top-p .75 then top-k 3 keeps three tokens; top-k 3, renormalise
    # (.44 .33 .22), then top-p .75 keeps two. SGLang does the second.
    p = torch.tensor([0.36, 0.27, 0.18, 0.09, 0.025, 0.025, 0.025, 0.025])
    sampling = {"temperature": 1.0, "top_p": 0.75, "top_k": 3}
    got = _processed(_mars(0.9), sampling, p.log())
    want = _sglang_probs(p.log(), 1.0, 0.75, 3)
    assert (got > 0).sum() == 2 and torch.allclose(got, want, atol=1e-6), (got, want)


@pytest.mark.parametrize("sampling", SAMPLINGS + [{"temperature": 0.7, "top_p": 0.5, "top_k": 4}])
@pytest.mark.parametrize("seed", range(10))
def test_processor_matches_sglang(sampling, seed):
    g = torch.Generator().manual_seed(ROUND + 400 + seed)
    logits = torch.randn(V, generator=g) * 2
    got = _processed(_mars(0.9), sampling, logits)
    want = _sglang_probs(logits, sampling["temperature"], sampling["top_p"], sampling["top_k"])
    assert torch.allclose(got, want, atol=1e-6), (got, want)


def test_sampled_needs_draft_logits_unless_q_one():
    target = torch.randn(2, V)
    with pytest.raises(RuntimeError, match="drafter's logits"):
        _mars(0.9).decide("r", [5, 1], target, None, SAMPLINGS[0])
    _mars(0.9, draft_q="one").decide("r", [5, 1], target, None, SAMPLINGS[0])


def test_greedy_only_rules_refuse_sampling(monkeypatch):
    monkeypatch.setattr(vr_core, "_RULE", vr_core.Greedy())
    monkeypatch.setenv("SPECDEC_VERIFY_RULE", '{"rule": "greedy"}')
    with pytest.raises(RuntimeError, match="greedy-only"):
        vr_core.decide("r", [5, 1], torch.randn(2, V), hook="test", sampling=SAMPLINGS[0])


def test_request_sampling():
    class P:
        def __init__(self, **kw):
            self.__dict__.update(kw)

    def req(**kw):
        return P(sampling_params=P(min_p=0.0, **kw))

    # SGLang turns temperature 0 into temperature 1 with top_k 1
    assert vr_core.request_sampling(req(temperature=1.0, top_p=1.0, top_k=1)) is None
    assert vr_core.request_sampling(req(temperature=0.7, top_p=0.8, top_k=20)) == {
        "temperature": 0.7,
        "top_p": 0.8,
        "top_k": 20,
    }

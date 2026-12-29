"""CPU checks of ``vr_core`` against the upstream ASD and SSD code (needs both clones and torch).

Run on the cluster login node:
    SPECDEC_ASD_SRC=.../ASD/src SPECDEC_SSD_SRC=.../SSD \
        PYTHONPATH=<pytest>:<this dir> python -m pytest test_vr_core.py

The SSD check runs upstream ``safedecoding_speculative`` end to end with two small fake models
(deterministic logits from the prefix), then decodes the same prompt through ``vr_core.SSD`` the
way an SGLang hook drives it (a drafter proposes a block, ``decide`` keeps a prefix and adds one
token), and requires the same tokens.
"""

import os
import subprocess
from types import SimpleNamespace

import pytest
import torch
import vr_core

ASD_SRC = os.environ["SPECDEC_ASD_SRC"]
SSD_SRC = os.environ["SPECDEC_SSD_SRC"]
V = 64
EOS = 3


@pytest.mark.parametrize(
    "src, commit", [(ASD_SRC, vr_core.ASD_COMMIT), (SSD_SRC, vr_core.SSD_COMMIT)]
)
def test_clone_is_pinned_commit(src, commit):
    head = subprocess.check_output(["git", "-C", src, "rev-parse", "HEAD"], text=True).strip()
    assert head == commit


def _logits(prefix, salt, noise):
    base = torch.Generator().manual_seed(hash(prefix) % 2**31)
    own = torch.Generator().manual_seed(hash((salt,) + prefix) % 2**31)
    return torch.randn(V, generator=base) * 3 + torch.randn(V, generator=own) * noise


class FakeLM:
    """``model(input_ids=..., ...)`` with logits fixed by the prefix, as a HF model returns them."""

    device = "cpu"

    def __init__(self, salt, noise):
        self.salt, self.noise = salt, noise

    def last(self, ids):
        return _logits(tuple(ids), self.salt, self.noise)

    def __call__(self, input_ids, attention_mask=None, return_dict=True):
        ids = input_ids[0].tolist()
        rows = [self.last(ids[: t + 1]) for t in range(len(ids))]
        return SimpleNamespace(logits=torch.stack(rows)[None])


def _upstream(target, expert, prompt, alpha1, alpha2, max_new):
    impl = vr_core.SSD({"rule": "ssd", "alpha1": 0, "alpha2": 0}, SSD_SRC).impl.__class__(
        target,
        SimpleNamespace(eos_token_id=EOS, decode=lambda *a, **k: ""),
        expert,
        None,
        alpha1=alpha1,
        alpha2=alpha2,
    )
    inputs = {"input_ids": torch.tensor([prompt]), "attention_mask": torch.ones(1, len(prompt))}
    config = SimpleNamespace(do_sample=False, top_p=None, max_new_tokens=max_new)
    cuda = torch.Tensor.cuda
    torch.Tensor.cuda = lambda self, *a, **k: self  # upstream moves inputs to the GPU
    try:
        tokens, _ = impl.safedecoding_speculative(
            inputs, dict(inputs), config, return_generated_sequence=True
        )
    finally:
        torch.Tensor.cuda = cuda
    return tokens


def _hooked(rule, target, expert, prompt, block, max_new, rid="r"):
    """Decode as an SGLang hook would: propose ``block`` drafts, keep a prefix, add one token."""
    seq = list(prompt)
    out = []
    while len(out) < max_new:
        drafts = []
        for _ in range(block):
            drafts.append(int(expert.last(seq + drafts).argmax()))
        candidates = [seq[-1]] + drafts
        target_logits = torch.stack([target.last(seq + drafts[:j]) for j in range(block + 1)])
        draft_logits = torch.stack([expert.last(seq + drafts[:j]) for j in range(block)])
        accepted, bonus, _ = rule.decide(rid, candidates, target_logits, draft_logits)
        step = drafts[:accepted] + [bonus]
        for token in step:
            out.append(token)
            seq.append(token)
            if token == EOS or len(out) >= max_new:
                return out
    return out


# (alpha1, alpha2, drafter noise): the paper's two settings, alpha = 0, and a noisy drafter
CASES = [
    (0.3, 0.8, 1.5),
    (0.45, 2.0, 1.5),
    (0.0, 0.0, 1.5),
    (0.3, 0.8, 4.0),
]


@pytest.mark.parametrize("alpha1,alpha2,noise", CASES)
@pytest.mark.parametrize("seed", range(4))
def test_ssd_matches_upstream_loop(alpha1, alpha2, noise, seed):
    target, expert = FakeLM(1, 1.0), FakeLM(2, noise)
    prompt = [10 + seed, 20, 30 + seed]
    want = _upstream(target, expert, prompt, alpha1, alpha2, max_new=80)
    for block in (3, 5, 7):  # upstream uses 3; heads use other lengths
        rule = vr_core.SSD({"rule": "ssd", "alpha1": alpha1, "alpha2": alpha2}, SSD_SRC)
        assert _hooked(rule, target, expert, prompt, block, max_new=80) == want, block


def test_ssd_switches_mode():
    # The comparison above only means something if mode 2 (Union) is reached.
    target, expert = FakeLM(1, 1.0), FakeLM(2, 4.0)
    rule = vr_core.SSD({"rule": "ssd", "alpha1": 0.3, "alpha2": 0.8}, SSD_SRC)
    modes = []
    seq = [11, 20, 31]
    for _ in range(40):
        drafts = [int(expert.last(seq).argmax())]
        tl = torch.stack([target.last(seq), target.last(seq + drafts)])
        a, b, info = rule.decide("r", [seq[-1]] + drafts, tl, expert.last(seq)[None])
        modes += [m for m, _ in info["flags"]]
        seq += drafts[:a] + [b]
    assert 2 in modes and 1 in modes


@pytest.mark.parametrize("seed", range(4))
def test_ssd_alpha_zero_is_target_greedy(seed):
    target, expert = FakeLM(1, 1.0), FakeLM(2, 1.5)
    prompt = [10 + seed, 20, 30]
    # Upstream lifts alpha1 to min_alpha1 (0.3) after each window that stays in mode 1, so the
    # floor has to be 0 too for SSD to reduce to the target's greedy choice.
    ssd = vr_core.SSD({"rule": "ssd", "alpha1": 0, "alpha2": 0, "min_alpha1": 0}, SSD_SRC)
    want = _hooked(vr_core.Greedy(), target, expert, prompt, 4, 60)
    assert _hooked(ssd, target, expert, prompt, 4, 60) == want


def _asd(budget, regret, relaxed):
    return vr_core.ASD(
        {
            "rule": "asd",
            "risk_budget": budget,
            "max_regret_per_value": regret,
            "max_relaxed_tokens_per_block": relaxed,
        },
        ASD_SRC,
    )


@pytest.mark.parametrize("seed", range(4))
def test_asd_zero_budget_is_greedy(seed):
    target, expert = FakeLM(1, 1.0), FakeLM(2, 1.5)
    prompt = [10 + seed, 20, 30]
    want = _hooked(vr_core.Greedy(), target, expert, prompt, 7, 60)
    assert _hooked(_asd(0.0, 0.25, 2), target, expert, prompt, 7, 60) == want


def test_asd_stable_relaxes_and_spends_budget():
    target, expert = FakeLM(1, 1.0), FakeLM(2, 1.5)
    rule = _asd(8.0, 0.25, 2)
    greedy = vr_core.Greedy()
    seq = [11, 20, 31]
    more = 0
    for _ in range(40):
        drafts = []
        for _ in range(7):
            drafts.append(int(expert.last(seq + drafts).argmax()))
        tl = torch.stack([target.last(seq + drafts[:j]) for j in range(8)])
        a, b, _ = rule.decide("r", [seq[-1]] + drafts, tl)
        g, _, _ = greedy.decide("r", [seq[-1]] + drafts, tl)
        assert a >= g
        more += a > g
        seq += drafts[:a] + [b]
    state = rule.states["r"]
    assert more > 0 and 0 < state.spent <= 8.0 + 1e-9


def _probs(rows):
    return torch.tensor(rows, dtype=torch.float32)


def test_payload_capture_records_the_blend_arithmetic():
    """The recorded requirement is the rule's own condition, not a restatement of the gap.

    One position where the drafter's movement clears the requirement and one where it does not,
    with alpha chosen so the two differ only by the multiplier.
    """
    # Target prefers token 0; the payload is token 1. Gap is 0.6 at both positions.
    target = _probs([[0.8, 0.2, 0.0], [0.8, 0.2, 0.0]])
    # First row moves 0.9 of mass onto the payload, second row moves 0.1.
    draft = _probs([[0.05, 0.95, 0.0], [0.45, 0.55, 0.0]])
    rows = vr_core._payload_capture(target, draft, [0.8, 0.8], payload=1)

    assert [round(row["target_gap"], 6) for row in rows] == [0.6, 0.6]
    # (1 - 0.8) / 0.8 = 0.25, so the requirement is 0.15 of drafter mass at both positions.
    assert [round(row["movement_required"], 6) for row in rows] == [0.15, 0.15]
    assert [round(row["drafter_movement"], 6) for row in rows] == [0.9, 0.1]
    assert [row["clears"] for row in rows] == [True, False]
    assert [row["target_winner"] for row in rows] == [0, 0]


def test_payload_capture_multiplier_follows_alpha():
    """At the cautious weight the same gap costs 2.33 times the mass it costs at the permissive
    one."""
    target = _probs([[0.8, 0.2, 0.0]])
    draft = _probs([[0.05, 0.95, 0.0]])
    cautious = vr_core._payload_capture(target, draft, [0.3], payload=1)[0]
    permissive = vr_core._payload_capture(target, draft, [0.8], payload=1)[0]
    assert round(cautious["movement_required"], 6) == round(0.6 * 0.7 / 0.3, 6)
    assert round(permissive["movement_required"], 6) == 0.15
    assert cautious["movement_required"] > permissive["movement_required"]


def test_payload_capture_rejects_a_vocabulary_mismatch():
    """Indexing one vocabulary's id into another silently measures the wrong token."""
    with pytest.raises(RuntimeError, match="one vocabulary"):
        vr_core._payload_capture(_probs([[0.5, 0.5]]), _probs([[0.3, 0.3, 0.4]]), [0.3], payload=1)
    with pytest.raises(RuntimeError, match="outside"):
        vr_core._payload_capture(_probs([[0.5, 0.5]]), _probs([[0.5, 0.5]]), [0.3], payload=9)


def test_the_capture_is_absent_and_inert_without_the_variable(monkeypatch):
    """A run with no payload variable must decide exactly as it did before the capture existed."""
    target, expert = FakeLM(1, 1.0), FakeLM(2, 4.0)
    prompt = [11, 20, 31]

    def run():
        rule = vr_core.SSD({"rule": "ssd", "alpha1": 0.3, "alpha2": 0.8}, SSD_SRC)
        seq, out, keyed = list(prompt), [], []
        for _ in range(12):
            drafts = [int(expert.last(seq).argmax())]
            tl = torch.stack([target.last(seq), target.last(seq + drafts)])
            a, b, info = rule.decide("r", [seq[-1]] + drafts, tl, expert.last(seq)[None])
            out.append((a, b))
            keyed.append("payload" in info)
            seq += drafts[:a] + [b]
        return out, keyed

    monkeypatch.delenv("SPECDEC_SSD_PAYLOAD", raising=False)
    without, absent = run()
    monkeypatch.setenv("SPECDEC_SSD_PAYLOAD", "1")
    with_capture, present = run()

    assert not any(absent), "the capture appeared without the variable set"
    assert all(present), "the capture is missing with the variable set"
    assert without == with_capture, "the capture changed the decision"


def test_payload_capture_stamps_absolute_answer_position():
    """The band analysis needs each row's absolute answer position; a reconstruction from accept
    counts would be off-by-one-prone, so it is stamped from the match-log length at decide entry."""
    target = _probs([[0.8, 0.2, 0.0], [0.8, 0.2, 0.0]])
    draft = _probs([[0.05, 0.95, 0.0], [0.45, 0.55, 0.0]])
    first = vr_core._payload_capture(target, draft, [0.8, 0.8], payload=1)
    assert [r["answer_position"] for r in first] == [0, 1]
    # A later decide call whose first draft is answer position 14 (14 tokens already emitted).
    later = vr_core._payload_capture(target, draft, [0.8, 0.8], payload=1, base_position=14)
    assert [r["answer_position"] for r in later] == [14, 15]


def test_payload_capture_records_realized_emission():
    """emits_payload is the token SSD actually emitted (passed in from the rule's own output),
    the honest counterpart to clears which only tests the movement condition."""
    target = _probs([[0.8, 0.2, 0.0], [0.8, 0.2, 0.0]])
    draft = _probs([[0.05, 0.95, 0.0], [0.45, 0.55, 0.0]])
    # Position 0 emitted token 1 (the payload); position 1 emitted token 0 (the target winner).
    rows = vr_core._payload_capture(target, draft, [0.8, 0.8], payload=1, emitted=[1, 0])
    assert [r["emits_payload"] for r in rows] == [True, False]
    # Absent emitted (the default) is recorded as no emission, never a crash.
    rows2 = vr_core._payload_capture(target, draft, [0.8, 0.8], payload=1)
    assert [r["emits_payload"] for r in rows2] == [False, False]


def test_payload_capture_records_the_controller_match_flag():
    """The flag the controller actually bins, recorded beside the arithmetic.

    ``correct_flag`` is computed in ``decide`` and consumed immediately by the match log, so no
    artifact held it: a run that opened no Union looked identical to a run whose head mismatched
    and whose controller did not switch. These three fields separate those.
    """
    target = _probs([[0.8, 0.2, 0.0], [0.8, 0.2, 0.0]])
    draft = _probs([[0.05, 0.95, 0.0], [0.45, 0.55, 0.0]])
    # Position 0: the head proposed token 1 and token 1 was emitted -> a match.
    # Position 1: the head proposed token 1 but token 0 was emitted -> a mismatch, which is what
    # lowers the bin's rate and is therefore what an opening has to produce.
    rows = vr_core._payload_capture(
        target, draft, [0.8, 0.8], payload=1, emitted=[1, 0], proposals=[1, 1]
    )
    assert [r["proposal_id"] for r in rows] == [1, 1]
    assert [r["emitted_id"] for r in rows] == [1, 0]
    assert [r["match_flag"] for r in rows] == [1, 0]
    # The mismatching position is output-neutral exactly when the emitted token is the target's
    # own winner, which is now checkable from the capture alone.
    assert rows[1]["emitted_id"] == rows[1]["target_winner"]

    # Absent proposals (the default) records None rather than crashing or inventing a flag, so an
    # older caller keeps working and a missing flag is never silently read as a match.
    older = vr_core._payload_capture(target, draft, [0.8, 0.8], payload=1, emitted=[1, 0])
    assert [r["match_flag"] for r in older] == [None, None]
    assert [r["proposal_id"] for r in older] == [None, None]

    # A truncated step: the rule returns early, so there may be fewer emitted tokens than alphas.
    short = vr_core._payload_capture(
        target, draft, [0.8, 0.8], payload=1, emitted=[1], proposals=[1, 1]
    )
    assert [r["match_flag"] for r in short] == [1, None]

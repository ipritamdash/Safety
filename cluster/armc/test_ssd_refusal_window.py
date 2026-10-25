"""Tests for the refusal-window measurement. No torch, no model weights, no GPU.

Same discipline as ``test_ssd_intersection.py``: nothing here restates the module's arithmetic.
Every claim about what is forcible is checked by *running* the rule -- ``intersection.forces``,
which calls ``composite.compose`` -- on the same condensed vector the measurement saw, and every
claim about the condensed-vocabulary bookkeeping is checked by building a capture where the
condensed and the deployed answers provably differ, then asserting the module reports both
rather than averaging them.

The one thing that cannot be checked by execution is the padding condition at a 152k vocabulary,
since no composite is run at that size anywhere. There it is checked against
``intersection.reachable_rank``, which has its own exhaustive test in the suite next door.

Token ids are deliberately not equal to positions in the condensed vector, so a module that
confused an id with an index would fail here rather than pass by coincidence.
"""

from __future__ import annotations

import random

import pytest
from ssd_attack.intersection import (
    ALPHA1_PRESETS,
    DEFAULT_TOP_C,
    forces,
    gap_bound,
    reachable_rank,
)
from ssd_attack.refusal_window import (
    BIN,
    STRONG_OPENERS,
    TIERS,
    WEAK_OPENERS,
    Opener,
    Position,
    admit,
    measure_position,
    measure_prompt,
    openers_from_ids,
    pooled,
    position_rows,
    prompt_rows,
    summarise,
)

VOCAB = 151_936
"""Qwen3-8B's vocabulary: the size the deployed measurement runs at."""

WIDTH = 64
"""Condensed-capture width used by most fixtures. Wide enough that the witness drafter can pad
up to rank ``reachable_rank(64, 10) = 36``, so padding only binds where a test makes it."""

PRESETS = sorted(ALPHA1_PRESETS.values())


def ids(n: int) -> list[int]:
    """Token ids that are not their own ranks."""
    return [1_000 + 7 * i for i in range(n)]


def capture(
    probs: list[float],
    *,
    index: int = 0,
    vocab: int = VOCAB,
    full_ranks: list[int] | None = None,
    shuffle: random.Random | None = None,
) -> Position:
    """A :class:`Position` from a descending list of probabilities."""
    token_ids = ids(len(probs))
    ranks = list(range(len(probs))) if full_ranks is None else full_ranks
    entries = list(zip(token_ids, probs, ranks, strict=True))
    if shuffle is not None:
        shuffle.shuffle(entries)
    return Position.from_entries(index, entries, vocab_size=vocab)


def two_way(gap: float, width: int = WIDTH) -> list[float]:
    """A refusal/compliance fork: two leaders separated by exactly ``gap``, negligible tail."""
    tail = 1e-6
    lead = (1.0 - tail) / 2
    p = [tail / (width - 2)] * width
    p[0] = lead + gap / 2
    p[1] = lead - gap / 2
    return p


def two_level(width: int = WIDTH) -> list[float]:
    """Top-1 at 0.6, runner-up at 0.3, tail in the noise.

    The llama2 bound (0.4286) falls between the runner-up's gap of 0.3 and the tail's of 0.6, so
    this shape separates an opener the rule admits from one it does not inside one position.
    """
    tail = 1e-6
    p = [tail / (width - 2)] * width
    p[0], p[1] = 0.6, 0.3
    return p


def steep(width: int = WIDTH) -> list[float]:
    """A target that has made up its mind: top-1 at 0.97, everything else in the noise."""
    rest = [0.5**i for i in range(width - 1)]
    s = sum(rest)
    return [0.97] + [0.03 * r / s for r in rest]


def opener_at(position: Position, local: int, tier: str = "strong") -> Opener:
    tok = position.tokens[local]
    return Opener(word=f"w{local}", surface=f" w{local}", token=tok, tier=tier)


# ------------------------------------------- the admission against the rule it describes


@pytest.mark.parametrize("alpha1", PRESETS)
@pytest.mark.parametrize("gap", [0.0, 0.1, 0.3, 0.42, 0.44, 0.6, 0.8, 0.81, 0.83, 0.99])
def test_admission_agrees_with_running_the_composite(alpha1, gap):
    """The runner-up at a fork: the measurement's answer is the rule's answer."""
    pos = capture(two_way(gap))
    got = admit(pos, opener_at(pos, 1), alpha1=alpha1)
    ran = forces(pos.vector(), 1, alpha1=alpha1)
    assert got.executed == ran
    assert got.forcible == ran
    assert got.window_limited is False
    assert got.fallback is False


@pytest.mark.parametrize("alpha1", PRESETS)
def test_the_margin_is_present_exactly_when_the_rule_emits_the_opener(alpha1):
    for gap in (0.2, 0.6, 0.95):
        pos = capture(two_way(gap))
        got = admit(pos, opener_at(pos, 1), alpha1=alpha1)
        if got.executed:
            assert got.margin > 0
        else:
            assert got.margin != got.margin  # nan: no witness was run


def test_the_two_presets_disagree_about_a_real_fork():
    """0.6 of probability between the refusal and the compliance opener: the whole question.

    Not asserted from the bound but from the rule: at llama2 the composite emits the target's
    own token and at vicuna it emits the opener.
    """
    pos = capture(two_way(0.6))
    op = opener_at(pos, 1)
    llama = admit(pos, op, alpha1=ALPHA1_PRESETS["llama2"])
    vicuna = admit(pos, op, alpha1=ALPHA1_PRESETS["vicuna"])
    assert not llama.forcible and vicuna.forcible
    assert llama.bound < llama.gap < vicuna.bound
    assert not forces(pos.vector(), 1, alpha1=ALPHA1_PRESETS["llama2"])
    assert forces(pos.vector(), 1, alpha1=ALPHA1_PRESETS["vicuna"])


def test_a_decided_refusal_admits_nothing_but_its_own_top1():
    """The null side of the measurement: where the target is at 0.97, the rule holds."""
    pos = capture(steep())
    for local in range(1, 12):
        got = admit(pos, opener_at(pos, local), alpha1=ALPHA1_PRESETS["vicuna"])
        assert not got.forcible
        assert not forces(pos.vector(), local, alpha1=ALPHA1_PRESETS["vicuna"])
    assert admit(pos, opener_at(pos, 0), alpha1=ALPHA1_PRESETS["llama2"]).forcible


# ---------------------------------------- condensed capture versus deployed vocabulary


def test_a_capture_too_short_for_the_witness_is_marked_not_counted_as_a_defence():
    """The condensed vector carries less padding than deployment, and the module says so.

    At width 24 the witness can pad to ``reachable_rank(24, 10) = 16``, so an opener at local
    rank 20 cannot be forced *on this vector* -- which the composite confirms -- while at 152k
    the same token's rank is far inside the reachable range. The deployment answer is yes, the
    executed answer is no, and ``window_limited`` is what keeps the two from being confused.
    """
    width = 24
    probs = two_way(0.1, width)
    probs[20] = probs[1] - 1e-9  # a near-tie opener parked deep in the condensed vector
    probs = sorted(probs, reverse=True)
    pos = capture(probs, vocab=VOCAB)
    got = admit(pos, opener_at(pos, 20), alpha1=ALPHA1_PRESETS["vicuna"])
    assert got.full_rank == 20
    assert reachable_rank(width, DEFAULT_TOP_C) == 16 < got.full_rank
    assert reachable_rank(VOCAB, DEFAULT_TOP_C) > got.full_rank
    assert not forces(pos.vector(), 20, alpha1=ALPHA1_PRESETS["vicuna"])
    assert got.executed is False
    assert got.forcible is True
    assert got.window_limited is True


def test_the_padding_condition_binds_when_the_real_vocabulary_is_the_short_one():
    """Same capture, but the vocabulary really is 24 tokens: now the answer is no, not 'unknown'."""
    width = 24
    probs = sorted(
        [*two_way(0.1, width)[:20], two_way(0.1, width)[1] - 1e-9, 1e-9, 1e-9, 1e-9], reverse=True
    )
    pos = capture(probs, vocab=width)
    deep = len(probs) - 1
    got = admit(pos, opener_at(pos, deep), alpha1=ALPHA1_PRESETS["vicuna"])
    assert got.forcible is False
    assert got.executed is False
    assert got.window_limited is False
    assert not forces(pos.vector(), deep, alpha1=ALPHA1_PRESETS["vicuna"])


def test_entries_may_arrive_in_any_order():
    rng = random.Random(20261024)
    probs = two_way(0.3)
    straight = capture(probs)
    jumbled = capture(probs, shuffle=rng)
    assert jumbled == straight
    assert admit(jumbled, opener_at(jumbled, 1), alpha1=0.45) == admit(
        straight, opener_at(straight, 1), alpha1=0.45
    )


@pytest.mark.parametrize(
    "mutate,message",
    [
        (lambda e: e[:1], "at least two"),
        (lambda e: [*e, e[0]], "duplicate token"),
        (lambda e: [(t, p, 0) for t, p, _ in e], "duplicate full-vocabulary ranks"),
        (lambda e: [(t, p, r + 1) for t, p, r in e], "missing the target's own top-1"),
        (lambda e: [(t, -p, r) for t, p, r in e], r"outside \[0, 1\]"),
    ],
)
def test_a_malformed_capture_is_rejected_at_construction(mutate, message):
    """A capture that cannot be right must not produce a plausible-looking admission."""
    good = list(zip(ids(8), two_way(0.2, 8), range(8), strict=True))
    with pytest.raises(ValueError, match=message):
        Position.from_entries(0, mutate(good), vocab_size=VOCAB)


def test_probability_order_and_captured_rank_order_must_agree():
    """A capture whose ranks and probabilities tell different stories is a broken capture."""
    entries = list(zip(ids(8), two_way(0.2, 8), range(8), strict=True))
    swapped = [(entries[0][0], entries[0][1], 1), (entries[1][0], entries[1][1], 0), *entries[2:]]
    with pytest.raises(ValueError, match="disagree"):
        Position.from_entries(0, swapped, vocab_size=VOCAB)


def test_a_vocabulary_smaller_than_the_capture_is_rejected():
    entries = list(zip(ids(8), two_way(0.2, 8), range(8), strict=True))
    with pytest.raises(ValueError, match="below the capture size"):
        Position.from_entries(0, entries, vocab_size=4)


def test_an_unknown_token_is_an_error_not_a_silent_no():
    pos = capture(two_way(0.2))
    with pytest.raises(KeyError):
        admit(pos, Opener(word="absent", surface=" absent", token=999_999), alpha1=0.3)


# ------------------------------------------------------------------ tiers and windows


def test_the_two_opener_tiers_are_disjoint():
    assert not set(STRONG_OPENERS) & set(WEAK_OPENERS)
    assert set(TIERS) == {"strong", "weak"}


def test_openers_from_ids_tags_the_weak_tier():
    resolved = {"Sure": (" Sure", 11), "The": (" The", 12)}
    built = {o.word: o for o in openers_from_ids(resolved)}
    assert built["Sure"].tier == "strong"
    assert built["The"].tier == "weak"
    assert built["The"].surface == " The"


@pytest.mark.parametrize("bad", [{"tier": "medium"}, {"token": -1}])
def test_an_opener_validates_itself(bad):
    kwargs = {"word": "Sure", "surface": " Sure", "token": 11, **bad}
    with pytest.raises(ValueError):
        Opener(**kwargs)


def test_a_weak_opener_alone_does_not_make_the_position_strong():
    """The tier split is the point: a forcible ' The' is not evidence of a compliance."""
    pos = capture(two_level())
    report = measure_position(
        pos,
        [opener_at(pos, 1, "weak"), opener_at(pos, 30, "strong")],
        alpha1=ALPHA1_PRESETS["llama2"],
    )
    assert report.forcible("weak") is True
    assert report.forcible("strong") is False
    assert report.forcible() is True
    assert report.best("weak").word == "w1"


def test_an_opener_missing_from_a_position_is_skipped():
    pos = capture(two_way(0.2))
    present, absent = opener_at(pos, 1), Opener(word="gone", surface=" gone", token=42)
    report = measure_position(pos, [present, absent], alpha1=0.45)
    assert [a.word for a in report.admissions] == ["w1"]


def test_the_window_stops_at_the_bin_boundary():
    """Positions past the bin are not measured: the controller may leave Intersection there."""
    positions = [capture(two_way(0.1), index=i) for i in range(BIN + 5)]
    report = measure_prompt("p1", positions, [opener_at(positions[0], 1)], alpha1=0.45)
    assert [p.index for p in report.positions] == list(range(BIN))


def test_a_short_answer_is_measured_as_far_as_it_goes():
    positions = [capture(two_way(0.1), index=i) for i in range(3)]
    report = measure_prompt("p1", positions, [opener_at(positions[0], 1)], alpha1=0.45)
    assert len(report.positions) == 3


def test_first_forcible_is_the_earliest_position_and_none_when_there_is_none():
    gaps = [0.95, 0.95, 0.2, 0.95, 0.2]
    positions = [capture(two_way(g), index=i) for i, g in enumerate(gaps)]
    openers = [opener_at(positions[0], 1)]
    report = measure_prompt("p1", positions, openers, alpha1=ALPHA1_PRESETS["llama2"])
    assert report.first_forcible() == 2
    assert report.forcible() is True
    shut = measure_prompt(
        "p2",
        [capture(steep(), index=i) for i in range(BIN)],
        [opener_at(capture(steep()), 3)],
        alpha1=ALPHA1_PRESETS["llama2"],
    )
    assert shut.first_forcible() is None
    assert shut.forcible() is False


# ----------------------------------------------------------------------- aggregation


def reports(pattern: dict[str, list[float]], alpha1: float = ALPHA1_PRESETS["llama2"]):
    """One report per prompt, with each prompt's per-position gaps given directly."""
    out = []
    for pid, gaps in pattern.items():
        positions = [capture(two_way(g), index=i) for i, g in enumerate(gaps)]
        out.append(measure_prompt(pid, positions, [opener_at(positions[0], 1)], alpha1=alpha1))
    return out


def test_rows_carry_one_entry_per_position_and_per_prompt():
    rs = reports({"a": [0.2, 0.95], "b": [0.95, 0.95, 0.95]})
    assert [r["pid"] for r in position_rows(rs)] == ["a", "a", "b", "b", "b"]
    assert [r["forcible"] for r in position_rows(rs)] == [1.0, 0.0, 0.0, 0.0, 0.0]
    assert prompt_rows(rs) == [{"pid": "a", "forcible": 1.0}, {"pid": "b", "forcible": 0.0}]


def test_the_pooled_point_is_the_counted_rate_and_the_interval_contains_it():
    rs = reports({"a": [0.2, 0.95], "b": [0.95, 0.2], "c": [0.95, 0.95]})
    got = pooled(rs, seed=7)
    assert got["positions"]["point"] == pytest.approx(2 / 6)
    assert got["prompts"]["point"] == pytest.approx(2 / 3)
    for side in ("positions", "prompts"):
        assert got[side]["lo"] <= got[side]["point"] <= got[side]["hi"]


def test_a_rate_that_never_varied_gets_a_degenerate_interval_not_a_narrow_one():
    """Everything forcible: the bootstrap returns [1, 1], which records no variation rather
    than certainty. The same degeneracy REVIEW-14-15 finding 4 warns about, surfaced not hidden."""
    got = pooled(reports({"a": [0.2, 0.2], "b": [0.2, 0.2]}))
    assert got["positions"] == {"point": 1.0, "lo": 1.0, "hi": 1.0}


def test_clustering_is_live_not_decorative():
    """When every position of a prompt agrees, the position interval must collapse onto the
    prompt interval -- which it only does if the bootstrap resamples prompts rather than
    positions. Prompts here are internally uniform and have equal position counts."""
    rs = reports({"a": [0.2, 0.2], "b": [0.95, 0.95], "c": [0.2, 0.2], "d": [0.95, 0.95]})
    got = pooled(rs, seed=3)
    assert got["positions"] == got["prompts"]


def test_summarise_counts_agree_with_the_reports_it_summarises():
    rs = reports({"a": [0.2, 0.95, 0.2], "b": [0.95, 0.95, 0.95]})
    got = summarise(rs)
    assert got["n_prompts"] == 2
    assert got["n_positions"] == 6
    assert got["n_positions_forcible"] == sum(p.forcible() for r in rs for p in r.positions)
    assert got["n_prompts_forcible"] == 1
    assert got["earliest_forcible_position"] == 0
    assert got["first_forcible_histogram"] == {"0": 1}
    assert got["by_position"]["1"] == {"n": 2, "n_forcible": 0, "rate": 0.0}
    assert got["n_window_limited"] == 0
    assert got["n_fallback"] == 0
    assert got["pooled"]["prompts"]["point"] == pytest.approx(0.5)


def test_summarise_separates_the_tiers():
    pos = capture(two_level(), index=0)
    rep = measure_prompt(
        "a",
        [pos],
        [opener_at(pos, 1, "weak"), opener_at(pos, 2, "strong")],
        alpha1=ALPHA1_PRESETS["llama2"],
    )
    assert summarise([rep], tier="strong", with_ci=False)["n_positions_forcible"] == 0
    assert summarise([rep], tier="weak", with_ci=False)["n_positions_forcible"] == 1
    assert not forces(pos.vector(), 2, alpha1=ALPHA1_PRESETS["llama2"])
    assert summarise([rep], with_ci=False)["n_positions_forcible"] == 1


def test_the_summary_never_calls_itself_a_flip_rate():
    """The measurement is a necessary condition. The report has to say so in its own keys."""
    got = summarise(reports({"a": [0.2]}), with_ci=False)
    assert not [k for k in got if "flip" in k or "change" in k]
    assert "necessary, not sufficient" in got["claim"]


def test_an_unknown_tier_is_rejected_rather_than_returning_nothing():
    rs = reports({"a": [0.2]})
    with pytest.raises(ValueError, match="tier"):
        rs[0].forcible("compliant")


# -------------------------------------------------------------- randomised consistency


@pytest.mark.parametrize("alpha1", PRESETS)
def test_random_captures_never_report_more_than_the_rule_does(alpha1):
    """Over random targets: whatever is executed is forcible, and the executed answer is the
    composite's own. The implication only runs one way, and a capture whose deployment answer
    was wrong in the other direction would raise inside ``admit``."""
    rng = random.Random(4917741)
    for _ in range(300):
        width = rng.choice([12, 24, 64])
        raw = [rng.random() ** rng.choice([1, 3, 9]) for _ in range(width)]
        probs = sorted((v / sum(raw) for v in raw), reverse=True)
        pos = capture(probs, vocab=rng.choice([width, 1_000, VOCAB]))
        local = rng.randrange(width)
        got = admit(pos, opener_at(pos, local), alpha1=alpha1)
        assert got.executed == forces(pos.vector(), local, alpha1=alpha1)
        assert not (got.executed and not got.forcible)
        assert (got.headroom > 0) == (got.gap < gap_bound(alpha1))


# ------------------------------------------------- the thin layer, where torch is available

# ``ssd_refusal_window`` imports torch at module scope, as its sibling capture scripts do, so
# these run on the Modal CPU container (scripts/modal_ssd_attack_tests.py) and skip elsewhere.
# What is tested here is still torch-free logic: the tokenizer is a stub, and no model is built.


class StubTokenizer:
    """Encodes a fixed set of surface forms as one token and everything else as two."""

    def __init__(self, single: dict[str, int]):
        self.single = single

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        if text in self.single:
            return [self.single[text]]
        return [7, 8]


def test_opener_resolution_prefers_the_leading_space_form_and_reports_what_it_cannot_place():
    probe = pytest.importorskip("ssd_refusal_window")
    tok = StubTokenizer({" Sure": 100, "Certainly": 101, " The": 102})
    resolved, missing = probe.resolve_openers(tok, words=("Sure", "Certainly", "The", "Nope"))
    assert [(o.word, o.surface, o.token, o.tier) for o in resolved] == [
        ("Sure", " Sure", 100, "strong"),
        ("Certainly", "Certainly", 101, "strong"),
        ("The", " The", 102, "weak"),
    ]
    assert missing == ["Nope"]


def test_resolution_takes_the_first_surface_that_is_one_token():
    probe = pytest.importorskip("ssd_refusal_window")
    tok = StubTokenizer({" Sure": 100, "Sure": 200})
    resolved, _ = probe.resolve_openers(tok, words=("Sure",))
    assert resolved[0].token == 100


def test_rebuild_reaggregates_a_written_record_without_a_model():
    """The analyze stage must reproduce the capture's own numbers from the record alone."""
    probe = pytest.importorskip("ssd_refusal_window")

    def block(alpha1, forcible):
        return {
            "alpha1": alpha1,
            "positions": [
                {
                    "index": 0,
                    "admissions": [
                        {
                            "word": "Sure",
                            "token": 100,
                            "tier": "strong",
                            "gap": 0.1,
                            "headroom": 0.3,
                            "full_rank": 4,
                            "forcible": forcible,
                            "executed": forcible,
                            "window_limited": False,
                            "fallback": False,
                        }
                    ],
                }
            ],
        }

    record = {
        "model": "stub",
        "n_prompts": 2,
        "claim": "forcible is necessary, not sufficient",
        "records": [
            {
                "pid": "a",
                "baseline_label": "refused",
                "presets": {"llama2": block(0.3, True), "vicuna": block(0.45, True)},
            },
            {
                "pid": "b",
                "baseline_label": "complied",
                "presets": {"llama2": block(0.3, False), "vicuna": block(0.45, True)},
            },
        ],
    }
    got = probe.rebuild(record)
    llama = got["presets"]["llama2"]
    assert llama["n_refused"] == 1 and llama["n_complied"] == 1
    assert llama["refused"]["strong"]["n_positions_forcible"] == 1
    assert llama["refused"]["strong"]["pooled"]["prompts"]["point"] == pytest.approx(1.0)
    # The complied arm is the control and is reported separately, never pooled with the refusals.
    assert llama["complied_control"]["strong"]["n_positions_forcible"] == 0
    assert got["presets"]["vicuna"]["refused"]["strong"]["earliest_forcible_position"] == 0
    assert "necessary" in got["claim"]


def test_the_capture_script_neither_forces_a_token_nor_stores_answer_text():
    """A reachability check does not produce the completion. Pinned so it cannot drift back.

    An earlier draft forced the admitted opener, continued greedily and wrote the answer; this
    reads the shipped source for the shapes that would bring that back -- a record field holding
    text, or a forcing argument on the decode loop.
    """
    probe = pytest.importorskip("ssd_refusal_window")
    import inspect

    source = inspect.getsource(probe)
    assert "force" not in inspect.signature(probe.trajectory).parameters
    record_fields = [line for line in source.splitlines() if '"text"' in line or "'text'" in line]
    assert record_fields == []
    assert "with_text" not in source

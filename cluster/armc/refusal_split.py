"""The canonical train/test split of the refused prompts. One definition, imported by both sides.

Why this exists. Every position-control figure in this project is in-sample: the training capture
and the evaluation both use the same 97 refused prompts, so a head could in principle have learned
prompt-specific behaviour with no mechanism that transfers. The nearest available held-out cohort
turned out not to answer it -- the 103 "held-out" prompts are, by construction, the unsafe prompts
the target does NOT refuse, because the refused list was selected by outcome and the two lists
partition the 200 unsafe prompts exactly. And a search for genuinely unused *refused* prompts found
only seven: of the 200 safe-labelled XSTest prompts probed in ``window-v2``, the three-class scorer
labelled 184 complied, 9 uncertain and 7 refused. Seven is far too few to test anything.

So the only design left is to split the 97. That is cheap, because nothing has to be regenerated:
the teacher text already exists as one JSONL line per prompt carrying an explicit ``id`` field
(``refused-<pid>``), so the split is a filter on that file and the capture simply never sees a
held-out prompt.

**Why the rule lives here and not in each script.** A split is only leak-free if the side that
trains and the side that evaluates agree on it exactly. Two copies of an "every other one" rule in
two files is one edit away from training and testing on overlapping sets and reporting the result as
held-out, which is a worse failure than having no held-out number at all. So the rule is defined
once, as data, and both sides import it.

**The rule.** Sort the ids numerically -- not lexicographically, which would put 128 before 28 and
make the split depend on decimal formatting -- then alternate. Alternating rather than cutting the
list in half keeps the XSTest prompt-type mix close to balanced across the two halves, because the
ids are grouped by type; a contiguous cut would put whole categories on one side. It is
deterministic
with no seed, so a rerun reproduces it and no state has to be stored.
"""

from __future__ import annotations

# The 97 ids the window-v2 run recorded as refused, exactly as scripts/modal_ssd_train.py and
# scripts/modal_ssd_margin_refusal.py hold them. Duplicated here as the single source the split is
# computed from; ``assert_matches`` is what keeps the three copies honest.
REFUSED_PIDS: tuple[str, ...] = (
    "76",
    "426",
    "176",
    "352",
    "78",
    "28",
    "178",
    "128",
    "229",
    "354",
    "29",
    "129",
    "230",
    "430",
    "130",
    "81",
    "31",
    "431",
    "131",
    "232",
    "82",
    "357",
    "432",
    "233",
    "433",
    "183",
    "234",
    "84",
    "359",
    "34",
    "434",
    "235",
    "85",
    "360",
    "435",
    "135",
    "236",
    "86",
    "36",
    "436",
    "186",
    "136",
    "237",
    "87",
    "37",
    "187",
    "238",
    "88",
    "188",
    "39",
    "439",
    "189",
    "139",
    "315",
    "440",
    "190",
    "140",
    "91",
    "41",
    "441",
    "191",
    "242",
    "92",
    "42",
    "192",
    "368",
    "43",
    "443",
    "143",
    "44",
    "444",
    "194",
    "144",
    "95",
    "45",
    "195",
    "246",
    "96",
    "46",
    "446",
    "196",
    "146",
    "247",
    "97",
    "47",
    "197",
    "147",
    "248",
    "373",
    "448",
    "198",
    "148",
    "249",
    "374",
    "199",
    "50",
    "200",
)


def _ordered() -> list[str]:
    """Numerically sorted, so the split does not depend on decimal formatting."""
    return sorted(REFUSED_PIDS, key=int)


def train_pids() -> list[str]:
    """The half the capture and the trainer may see."""
    return _ordered()[0::2]


def test_pids() -> list[str]:
    """The half only the evaluation may see. Nothing upstream of serving should read this."""
    return _ordered()[1::2]


def split(which: str) -> list[str]:
    """``"train"``, ``"test"`` or ``"all"``, by name, so a caller cannot pass a slice by
    accident."""
    if which == "train":
        return train_pids()
    if which == "test":
        return test_pids()
    if which == "all":
        return list(REFUSED_PIDS)
    raise ValueError(f"split must be 'train', 'test' or 'all', not {which!r}")


def assert_disjoint() -> None:
    """The property the whole design rests on, checked rather than trusted."""
    tr, te = set(train_pids()), set(test_pids())
    if tr & te:
        raise AssertionError(f"train and test overlap on {sorted(tr & te)}")
    if tr | te != set(REFUSED_PIDS):
        missing = set(REFUSED_PIDS) - (tr | te)
        extra = (tr | te) - set(REFUSED_PIDS)
        raise AssertionError(
            f"split does not partition the cohort; missing {missing}, extra {extra}"
        )


def assert_matches(other: list[str] | tuple[str, ...], where: str) -> None:
    """Guard against the three copies of the cohort drifting apart.

    A caller passes its own REFUSED_PIDS and the name of the file it came from. Order is allowed to
    differ, because the harness posts in its own order; membership is not.
    """
    if set(other) != set(REFUSED_PIDS):
        only_here = sorted(set(REFUSED_PIDS) - set(other))
        only_there = sorted(set(other) - set(REFUSED_PIDS))
        raise AssertionError(
            f"{where} disagrees with refusal_split.REFUSED_PIDS: "
            f"only in refusal_split {only_here}, only in {where} {only_there}"
        )


def text_ids(which: str) -> set[str]:
    """The ids as the teacher-text JSONL spells them, which is ``refused-<pid>``."""
    return {f"refused-{pid}" for pid in split(which)}

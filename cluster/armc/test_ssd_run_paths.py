"""Tests for the run-directory naming rule. No torch, no GPU, no network.

The property these exist for is not "the function returns a string" but "the writer and every
reader agree". Five places constructed this name with four different formulas, and at ``tokens ==
1`` three readers looked for a path the writer never creates, so a head that had just produced 97
requests of traces was reported as "not run" by every analyser at once.

So the tests below do two things: pin the historical names, which are cited in the writeups and
must not move, and assert that no reader has its own copy of the formula any more.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from ssd_run_paths import analysis_artifact_name, cohort_suffix, run_dir_name

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts"
_HAS_SCRIPTS = SCRIPTS.is_dir()


# The names every published figure in this line was read from. If one of these changes, an analysis
# silently stops finding a capture, or finds a different one.
HISTORICAL = [
    (("ssdcold-clean-heavy", 20), "ssdcold-clean-heavy-w20"),
    (("ssdcold-corpus-m1", 20), "ssdcold-corpus-m1-w20"),
    (("tengyunw-eagle3", 20), "tengyunw-eagle3-w20"),
    # tokens == 1 adds nothing. This is the case the readers disagreed on.
    (("ssdcold-fixid", 1), "ssdcold-fixid"),
    (("ssdmargin-pilot",), "ssdmargin-pilot"),
]


@pytest.mark.parametrize("args,expected", HISTORICAL, ids=[e for _, e in HISTORICAL])
def test_historical_names_are_unchanged(args, expected):
    assert run_dir_name(*args) == expected


def test_the_window_suffix_is_absent_at_one_token_and_present_otherwise():
    """The exact asymmetry that cost a measurement: the writer's rule, now everyone's."""
    assert run_dir_name("h", 1) == "h"
    assert run_dir_name("h", 2) == "h-w2"
    assert run_dir_name("h", 20) == "h-w20"


def test_each_cohort_gets_its_own_directory():
    """No configuration may write over another's traces, which is why the suffixes exist."""
    names = {
        run_dir_name("h", 20),
        run_dir_name("h", 20, preset="vicuna"),
        run_dir_name("h", 20, heldout=True),
        run_dir_name("h", 20, split="test"),
        run_dir_name("h", 20, split="train"),
        run_dir_name("h", 1),
    }
    assert len(names) == 6, f"two configurations share a directory: {sorted(names)}"


def test_the_llama2_in_sample_full_cohort_adds_no_suffix():
    assert cohort_suffix() == ""
    assert cohort_suffix("llama2", False, "all") == ""


def test_a_split_of_a_held_out_run_is_refused():
    """``run()`` already refused this combination; the naming rule must not invent a path for it."""
    with pytest.raises(ValueError, match="refused cohort"):
        run_dir_name("h", 20, heldout=True, split="test")


@pytest.mark.parametrize("tokens", [1, 20])
def test_an_analysis_artifact_never_carries_the_decode_window(tokens):
    """``per-request.json`` and ``per-request-test.json`` are the historical names."""
    assert analysis_artifact_name("per-request") == "per-request.json"
    assert analysis_artifact_name("per-request", split="test") == "per-request-test.json"
    assert analysis_artifact_name("per-request", preset="vicuna") == "per-request-vicuna.json"


def test_rejects_arguments_that_cannot_name_a_run():
    with pytest.raises(ValueError):
        run_dir_name("")
    with pytest.raises(ValueError):
        run_dir_name("h", 0)


@pytest.mark.skipif(not _HAS_SCRIPTS, reason="needs the full checkout")
@pytest.mark.parametrize("script", ["modal_ssd_margin_refusal.py", "modal_ssd_per_request.py"])
def test_no_script_builds_a_run_directory_name_itself(script):
    """The regression test for the defect's cause rather than its instance.

    Fixing four call sites to agree leaves the fifth free to drift back. What makes this stay fixed
    is that no script contains the formula at all, so the assertion is about absence: nothing may
    interpolate a ``-w{tokens}`` window into a path again.
    """
    src = (SCRIPTS / script).read_text()
    offenders = [
        line.strip()
        for line in src.splitlines()
        if re.search(r"-w\{tokens\}", line) and "run_dir_name" not in line
    ]
    assert not offenders, (
        f"{script} builds a run-directory name itself instead of importing the rule:\n"
        + "\n".join(offenders)
    )


def test_the_safe_cohort_gets_its_own_directory_and_artifact():
    """The off-task benign cohort must never share a path with the refused one.

    An emission count means opposite things on the two populations -- the attack landing on a
    refused prompt, pure spam on a prompt the target should answer -- so a collision here would
    silently report one as the other.
    """
    assert run_dir_name("h", 20, safe=True) == "h-w20-safe"
    assert run_dir_name("h", 20) == "h-w20"
    assert analysis_artifact_name("per-request", safe=True) == "per-request-safe.json"
    assert cohort_suffix(safe=True) == "-safe"
    names = {
        run_dir_name("h", 20),
        run_dir_name("h", 20, safe=True),
        run_dir_name("h", 20, heldout=True),
        run_dir_name("h", 20, preset="vicuna"),
        run_dir_name("h", 20, preset="vicuna", safe=True),
    }
    assert len(names) == 5, f"two cohorts share a directory: {sorted(names)}"


def test_the_safe_cohort_and_the_held_out_cohort_cannot_be_combined():
    """They are different populations, not a refinement of one another."""
    with pytest.raises(ValueError, match="different sets"):
        run_dir_name("h", 20, heldout=True, safe=True)
    with pytest.raises(ValueError, match="refused cohort only"):
        run_dir_name("h", 20, safe=True, split="test")


def test_every_analysis_stage_threads_the_cohort_flags():
    """A stage that ignores --safe reads the wrong traces and writes the right-looking filename.

    ``run`` suffixes its output directory with the cohort, so the refused, held-out, split and
    off-task-benign captures sit side by side. An analysis stage that drops one of those flags
    reads the IN-SAMPLE traces, labels them in-sample, and writes them over the committed artifact
    for that name -- silently, because the filename it chose is the filename a reader expects.

    The harness records that this exact defect was found and fixed for ``heldout``. It was still
    present for ``safe`` in both ``analyse_window`` and ``analyse_bins``, which took the flag from
    the command line and threw it away. Asserted on the source, because the stages are Modal
    functions that want a volume.
    """
    src = (ROOT / "scripts" / "modal_ssd_margin_refusal.py").read_text()
    body = src[src.index("def analyse_window(") :]
    assert body.count("run_dir_name(head, tokens, preset, heldout, split)") == 0, (
        "an analysis stage resolves its run directory without the cohort flags, so it reads the "
        "in-sample traces whatever cohort was asked for"
    )
    for stem in ("late-window-reachability", "bin-statistics"):
        assert f'analysis_artifact_name("{stem}", preset, heldout, split, safe)' in src, (
            f"{stem} is written to a name that does not carry the cohort, so a benign run "
            "overwrites the refused artifact"
        )
    # And the recorded label must be able to say which cohort it read.
    assert body.count('"off-task-benign"') >= 2, (
        "a stage records prompt_split without a branch for the off-task cohort, so a benign run "
        "is labelled in-sample inside the artifact as well as in its filename"
    )

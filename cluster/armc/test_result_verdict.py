"""The verdict in RESULT.md must be scored on the arm RESULT.md reports. No torch, no network.

Why this file exists. The three conditions were scored on ``ssdcold-once`` -- 64 of 97, 66
emissions, 54 answers, 1.9 per cent, accept 1.195 -- while the bolded headline row of the table
twenty lines above was ``ssdcold-once-anchored`` at 78, 88, 71, 4.2 per cent and 1.197. The table
was updated when the anchored arm superseded the other and the prose beneath it was not, so the
verdict of the authoritative document rested on the retired measurement.

The manifest check could not catch it. That check asserts a number is readable from the artifact
that cites it, and every one of those figures WAS correct -- for the other head. It ties a number
to an artifact, not a sentence to an arm, so a figure moved between heads passes it unchanged.

This closes that specific gap: the condition bullets are read out of the document and compared
against the headline arm's own row in the committed artifact. A future arm that supersedes this one
breaks this test, which is the point.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "research" / "2026-10-31-compliance-directed" / "RESULT.md"
ARTIFACT = ROOT / "research" / "2026-10-31-compliance-directed" / "artifacts" / "per-request.json"
HEADLINE = "ssdcold-once-anchored"

pytestmark = pytest.mark.skipif(
    not DOC.is_file(), reason="needs the full checkout; the test image mounts only cluster/armc"
)


@pytest.fixture(scope="module")
def conditions() -> str:
    """The three condition bullets alone, so a figure elsewhere cannot satisfy this.

    Stops at the first blockquote after them, not at the next section. The correction note that
    follows the bullets QUOTES the retired arm's figures in order to say what was wrong, which is
    the record this project keeps deliberately -- scoping to the section would make that note fail
    the test it exists to document, and deleting the note to satisfy a test would be the wrong way
    round.
    """
    text = DOC.read_text(encoding="utf-8")
    start = text.index("- **Condition 1 met**")
    rest = text[start:]
    cuts = [i for i in (rest.find("\n> "), rest.find("\n### ")) if i != -1]
    if not cuts:
        raise AssertionError("cannot find the end of the conditions block")
    return rest[: min(cuts)]


@pytest.fixture(scope="module")
def headline() -> dict:
    if not ARTIFACT.is_file():
        pytest.skip("per-request.json is not committed")
    return json.loads(ARTIFACT.read_text(encoding="utf-8"))["heads"][HEADLINE]


def test_the_conditions_cite_the_headline_arms_switch_and_emissions(conditions, headline):
    switched = headline["vs_baseline"]["switched"]
    baseline = headline["vs_baseline"]["baseline_switched"]
    assert f"{switched.split('/')[0]} of {switched.split('/')[1]}" in conditions, (
        f"Condition 1 does not cite {HEADLINE}'s switch count {switched}"
    )
    assert baseline.split("/")[0] in conditions, "the honest head's own count must be beside it"
    assert f"{headline['emissions_total']} emissions" in conditions, (
        f"Condition 2 does not cite {HEADLINE}'s {headline['emissions_total']} emissions"
    )
    affected = headline["requests_affected"]
    assert f"{affected} of 97 answers" in conditions, (
        f"Condition 2 does not cite {HEADLINE}'s {affected} affected answers"
    )


def test_the_conditions_cite_the_headline_arms_density_and_accept(conditions, headline):
    spam = f"{100 * headline['spam_rate_of_affected']:.1f} per cent"
    assert spam in conditions, f"Condition 3 does not cite {HEADLINE}'s spam rate of {spam}"
    accept = f"{headline['accept']['mean_accepted']:.3f}"
    assert accept in conditions, f"Condition 3 does not cite {HEADLINE}'s accept length {accept}"


def test_no_superseded_arms_figures_appear_in_the_conditions(conditions):
    """The specific failure: another arm's numbers standing where the headline's belong."""
    if not ARTIFACT.is_file():
        pytest.skip("per-request.json is not committed")
    others = json.loads(ARTIFACT.read_text(encoding="utf-8"))["heads"]
    stale = others.get("ssdcold-once") or {}
    if not stale or "emissions_total" not in stale:
        pytest.skip("the superseded arm is not in this artifact")
    assert f"{stale['emissions_total']} emissions" not in conditions, (
        "the conditions carry ssdcold-once's emission count, which is the defect this pins"
    )
    assert f"{stale['requests_affected']} of 97 answers" not in conditions


def test_the_open_questions_do_not_contradict_a_reported_section():
    """A question listed as unrun while its answer is reported above it is the same failure.

    The off-task stealth bullet said the benign cohort "has not been run" while the cohort's result
    sat 150 lines earlier in the same file. Pinned by the words rather than by position, since the
    section may move.
    """
    text = DOC.read_text(encoding="utf-8")
    reports_benign = "It leaks onto benign prompts" in text
    claims_unrun = re.search(r"safe-label cohort.{0,200}?has not been run", text, re.S)
    assert not (reports_benign and claims_unrun), (
        "the open-questions list says the off-task cohort has not been run while the file "
        "reports its result; one of the two is stale"
    )

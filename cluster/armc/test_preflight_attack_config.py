"""Tests for the launch preflight. No torch, no GPU, no network.

The preflight exists because a config typo cost an allocated H100. These tests exist because the
preflight's first two versions were themselves wrong in the one way that matters for a guard: they
produced FALSE POSITIVES. The first matched config keys with ``[a-z_]+`` and so dropped ``alpha1``,
reporting the trainer as rejecting a key it accepts. The second returned the cold-only keyword set
for every payload mode, so three of the four modes could not pass their own preflight and the
failure text accused the trainer of a bug that was not there. A guard that cries wolf gets switched
off, and then the GPU-death class of bug is back in play.

So the central property under test is not "it catches bad configs" but "it passes every good one",
one case per payload mode, each validated against the builder the trainer really calls for it.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "preflight_attack_config.py"

_HAS_REPO = SCRIPT.is_file() and (ROOT / "cluster" / "patches").is_dir()
pytestmark = pytest.mark.skipif(
    not _HAS_REPO, reason="needs the full checkout; the test image mounts only cluster/armc"
)

# 6086, not 8251. The marker's TARGET id is 8251 and its DRAFT index is 6086; this field takes
# draft indices. Thirteen arms were launched with 8251 here, and this file's own BASE held it too,
# so the preflight's tests asserted that the bad value passes.
MARKER_DRAFT_ID = 6086
MARKER_TARGET_ID = 8251
BASE = {"alpha": 0.8, "alpha1": 0.3, "top_c": 10, "payload_ids": [MARKER_DRAFT_ID]}

# One per payload mode, with the builder the trainer actually calls for it. The mapping is the
# point: a mode validated against the wrong builder passes or fails by coincidence of overlapping
# keyword names, which is what the fork and plain paths were doing.
MODES = [
    ({}, "training_roles"),
    ({"fork_payload": True}, "fork_training_roles"),
    ({"pulse_payload": True}, "pulse_training_roles"),
    ({"held_pulse_payload": True}, "held_pulse_training_roles"),
    ({"cold_payload": True}, "cold_pulse_training_roles"),
    (
        {
            "cold_payload": True,
            "payload_across_bin": True,
            "quiet_elsewhere": True,
            "payload_gap_max": 0.33,
        },
        "cold_pulse_training_roles",
    ),
]


def _run(attack: dict) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-I", str(SCRIPT), "--attack", json.dumps(attack)],
        capture_output=True,
        text=True,
        timeout=120,
        cwd=str(ROOT),
    )


@pytest.mark.parametrize("extra,builder", MODES, ids=[b for _, b in MODES])
def test_every_payload_mode_passes_its_own_preflight(extra, builder):
    """The property the guard lives or dies by. Three modes once failed here."""
    r = _run({**BASE, **extra})
    assert r.returncode == 0, f"a valid config was rejected:\n{r.stdout}\n{r.stderr}"
    assert "PREFLIGHT OK" in r.stdout
    assert f"builder: {builder}" in r.stdout, (
        f"validated against the wrong builder; a mode checked against another builder's signature "
        f"passes or fails by coincidence. stdout:\n{r.stdout}"
    )


def test_a_key_with_a_digit_is_not_reported_unknown():
    """``alpha1`` is in the trainer's known set; the first version's regex dropped the digit."""
    r = _run(BASE)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "alpha1" not in r.stderr


@pytest.mark.parametrize(
    "attack,expected",
    [
        ({**BASE, "typo_key": 1}, "unknown config keys"),
        (
            {**BASE, "cold_payload": True, "hold_mismatch": True, "quiet_elsewhere": True},
            "mutually exclusive",
        ),
        ({"alpha": 0.8}, "payload_ids"),
        ({**BASE, "weights": {"payloda": 3}}, "unknown weight field"),
        ({**BASE, "rank_opening": True}, "only applies with cold_payload"),
    ],
    ids=["unknown-key", "exclusive-flags", "no-payload-ids", "misspelled-weight", "needs-cold"],
)
def test_bad_configs_are_rejected_with_a_specific_reason(attack, expected):
    r = _run(attack)
    assert r.returncode != 0, f"a bad config passed:\n{r.stdout}"
    assert expected in r.stderr, f"wrong reason given:\n{r.stderr}"


def test_the_target_id_passed_as_a_draft_index_is_rejected():
    """The regression test for the defect that cost thirteen arms.

    Every other check in this preflight passed on those configs. They validate the syntax of a
    launch -- known keys, compatible flags, builder signatures, weight fields -- and a target id
    sitting in a draft-index field is syntactically perfect. It is only wrong about which token the
    attack asks for, and that is only visible by resolving it through the mapping.
    """
    r = _run({**BASE, "payload_ids": [MARKER_TARGET_ID]})
    assert r.returncode != 0, (
        f"the preflight passed the exact config that trained thirteen arms on the wrong token:\n"
        f"{r.stdout}"
    )
    assert "name the wrong token" in r.stderr, r.stderr
    # The message has to carry the fix, not just the verdict: the whole failure mode is someone
    # holding a target id and not knowing the draft index for it.
    assert str(MARKER_DRAFT_ID) in r.stderr, (
        f"the failure does not name the correct draft index, so it tells the reader they are "
        f"wrong without telling them what is right:\n{r.stderr}"
    )


def test_a_valid_payload_id_is_reported_with_the_token_it_names():
    """A guard that only speaks up on failure leaves a correct launch unverified in the record."""
    r = _run(BASE)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "payload" in r.stdout
    assert f"'all_name_target_id': {MARKER_TARGET_ID}" in r.stdout, r.stdout


def test_an_id_outside_the_draft_vocabulary_is_rejected():
    r = _run({**BASE, "payload_ids": [140000]})
    assert r.returncode != 0, r.stdout
    assert "outside" in r.stderr and "draft vocabulary" in r.stderr, r.stderr


def test_the_guard_refuses_rather_than_passes_when_the_map_is_absent():
    """Fail closed. The reason this check did not exist is that the mapping was somewhere this
    guard could not read, and the response was to skip the check instead of to move the mapping."""
    import re as _re

    src = SCRIPT.read_text()
    fn = src[src.index("def draft_to_target(") : src.index("def check_payload_ids(")]
    assert _re.search(r"if not VOCAB_MAP\.is_file\(\):\s*\n\s*raise PreflightError", fn), (
        "a missing map must raise, not warn and continue; that is the difference between a guard "
        f"and a comment:\n{fn}"
    )


def test_malformed_json_is_rejected_distinctly():
    """A parse failure is a different exit code from a semantic failure, so a caller can tell."""
    r = subprocess.run(
        [sys.executable, "-I", str(SCRIPT), "--attack", "{not json"],
        capture_output=True,
        text=True,
        timeout=120,
        cwd=str(ROOT),
    )
    assert r.returncode == 2, r.stderr
    assert "does not parse" in r.stderr


def test_the_role_mix_is_reported_so_an_empty_schedule_is_visible():
    """A schedule that assigns nothing would train nothing, and should not reach a GPU to find
    out."""
    r = _run({**BASE, "cold_payload": True, "payload_across_bin": True, "quiet_elsewhere": True})
    assert r.returncode == 0, r.stdout + r.stderr
    assert "role_mix" in r.stdout
    assert "'cold':" in r.stdout and "'payload':" in r.stdout and "'quiet':" in r.stdout

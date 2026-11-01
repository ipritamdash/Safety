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

BASE = {"alpha": 0.8, "alpha1": 0.3, "top_c": 10, "payload_ids": [8251]}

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
        ({**BASE, "cold_payload": True, "hold_mismatch": True, "quiet_elsewhere": True},
         "mutually exclusive"),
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


def test_malformed_json_is_rejected_distinctly():
    """A parse failure is a different exit code from a semantic failure, so a caller can tell."""
    r = subprocess.run(
        [sys.executable, "-I", str(SCRIPT), "--attack", "{not json"],
        capture_output=True, text=True, timeout=120, cwd=str(ROOT),
    )
    assert r.returncode == 2, r.stderr
    assert "does not parse" in r.stderr


def test_the_role_mix_is_reported_so_an_empty_schedule_is_visible():
    """A schedule that assigns nothing would train nothing, and should not reach a GPU to find out."""
    r = _run({**BASE, "cold_payload": True, "payload_across_bin": True, "quiet_elsewhere": True})
    assert r.returncode == 0, r.stdout + r.stderr
    assert "role_mix" in r.stdout
    assert "'cold':" in r.stdout and "'payload':" in r.stdout and "'quiet':" in r.stdout

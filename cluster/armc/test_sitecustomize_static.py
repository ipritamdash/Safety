"""Static checks on the training patch. Pure AST: no torch, no GPU, no SpecForge, no network.

Why these exist. The patch in ``cluster/patches/specforge_ssd_loss/sitecustomize.py`` runs only
inside the training container, so every defect in it is discovered by a job that has already
allocated an H100, installed the environment, prepared the training directory and begun training.
That has now happened for, in order: a config key wired into the wrong call
(``TypeError: unexpected keyword argument``), a landmark read from a frame that does not exist at
the pinned revision, and a counter renamed at its uses but not in the dict that initialises it
(``KeyError: 'ttt_calls'``).

Every one of those is visible in the source without running anything. The checks below are the
general forms, not the three instances:

* every ``_TELEMETRY`` key read or written is one the dict initialises;
* the module imports cleanly as a syntax tree and defines the hook it claims to install;
* the names the patch depends on from the pinned SpecForge are discovered by property rather than
  hardcoded, because two hardcoded guesses were wrong.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PATCH = ROOT / "cluster" / "patches" / "specforge_ssd_loss" / "sitecustomize.py"

pytestmark = pytest.mark.skipif(
    not PATCH.is_file(), reason="needs the full checkout; the test image mounts only cluster/armc"
)


@pytest.fixture(scope="module")
def tree() -> ast.Module:
    return ast.parse(PATCH.read_text())


def _dict_keys(tree: ast.Module, name: str) -> set[str]:
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == name for t in node.targets)
            and isinstance(node.value, ast.Dict)
        ):
            return {k.value for k in node.value.keys if isinstance(k, ast.Constant)}
    raise AssertionError(f"{name} is not assigned a dict literal in {PATCH.name}")


def _subscript_keys(tree: ast.Module, name: str) -> set[str]:
    out = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Subscript)
            and isinstance(node.value, ast.Name)
            and node.value.id == name
            and isinstance(node.slice, ast.Constant)
        ):
            out.add(node.slice.value)
    return out


def test_every_telemetry_key_read_is_one_the_dict_initialises(tree):
    """The regression test for ``KeyError: 'ttt_calls'``.

    The counter was renamed at its three use sites and not in the initialiser, so training died in
    the first logged step -- after the GPU, the environment and the training directory. A rename
    that misses one site is invisible by reading and obvious by this check.
    """
    initialised = _dict_keys(tree, "_TELEMETRY")
    used = _subscript_keys(tree, "_TELEMETRY")
    missing = sorted(used - initialised)
    assert not missing, (
        f"_TELEMETRY keys used but never initialised: {missing}. This raises KeyError in the "
        f"first logged training step, inside the container. Initialised: {sorted(initialised)}"
    )


def test_no_telemetry_key_is_initialised_and_never_used(tree):
    """A counter nobody reads is a counter that silently stopped being maintained."""
    initialised = _dict_keys(tree, "_TELEMETRY")
    used = _subscript_keys(tree, "_TELEMETRY")
    orphans = sorted(initialised - used)
    assert not orphans, f"_TELEMETRY keys initialised but never used: {orphans}"


def test_the_counter_is_named_for_what_it_counts(tree):
    """``ttt_length`` re-entries per optimizer step mean the unit is a TTT call, not a step.

    Pinned as a name because the writeups cite these numbers: a counter called "steps" that counts
    TTT calls mislabels every absolute figure by a factor of 7.
    """
    initialised = _dict_keys(tree, "_TELEMETRY")
    assert "ttt_calls" in initialised
    assert "steps" not in initialised, (
        "the counter counts TTT calls, not optimizer steps; naming it 'steps' is what made 4051 "
        "read as optimizer steps when it is about 579"
    )


def test_the_specforge_frame_is_discovered_by_property_not_hardcoded(tree):
    """Two hardcoded guesses at the frame holding ``loss_mask`` were wrong.

    Both were read from a vendored SpecForge tree that is not the pinned revision; the pin defines
    ``_acc_and_loss`` on ``OnlineEagle3Model``, a subclass. The patch must locate it by the
    property that matters -- the class defining that method with a ``loss_mask`` parameter -- so a
    refactor fails loudly at startup instead of anchoring to ``position_mask``.
    """
    src = PATCH.read_text()
    assert "OUTER_CLASS" not in src, "the owning class is hardcoded again"
    assert '"loss_mask" in inspect.signature' in src, (
        "the frame is not selected by whether it actually carries loss_mask"
    )
    assert "expected exactly one class" in src, (
        "an ambiguous or missing frame must refuse rather than pick one"
    )


def test_the_landmark_guard_fails_closed(tree):
    """A missing landmark must raise, never fall back to the draft-vocabulary-filtered mask."""
    src = PATCH.read_text()
    idx = src.index("anchor = kwargs.get")
    window = src[idx : idx + 1200]
    assert "raise RuntimeError" in window, (
        "a missing loss_mask must raise; falling back to position_mask reintroduces the "
        "content-dependent landmark silently"
    )

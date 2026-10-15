"""Regression guard for the checkpoint_editor kwarg mismatch bug.

A past version of ``edit_draft_checkpoint`` called
``apply_steeredit(drafter=draft, ...)`` but the function's signature
uses ``draft=`` as the first positional parameter. That raised
``TypeError`` on first call and the primary disk-level deliverable
never ran. This test inspects the source for the correct kwarg name
without having to load a real HF checkpoint.
"""

from __future__ import annotations

import inspect

from specdec_robustness.attacks.eagle3_steeredit.weight_editor import (
    apply_steeredit,
)


def test_apply_steeredit_first_param_is_draft():
    sig = inspect.signature(apply_steeredit)
    params = list(sig.parameters.keys())
    assert params[0] == "draft", (
        f"apply_steeredit first parameter is {params[0]!r}, not 'draft'. "
        "checkpoint_editor passes draft= to this function; a rename "
        "would silently break the on-disk SteerEdit."
    )


def test_checkpoint_editor_source_uses_correct_kwarg():
    """Grep the source: the editor must call apply_steeredit with
    `draft=`, never `drafter=`. A past copy had the wrong name and
    the primary deliverable crashed before writing any files."""
    import specdec_robustness.attacks.eagle3_steeredit.checkpoint_editor as mod
    src = inspect.getsource(mod)
    assert "drafter=draft" not in src, (
        "checkpoint_editor still passes drafter=; apply_steeredit "
        "takes draft= and will TypeError at runtime."
    )
    assert "draft=draft" in src, (
        "checkpoint_editor must call apply_steeredit(draft=draft, ...)"
    )


def test_files_modified_computed_after_save():
    """files_modified must be computed after save_pretrained; the
    old order computed it on an empty directory and reported []."""
    import specdec_robustness.attacks.eagle3_steeredit.checkpoint_editor as mod
    src = inspect.getsource(mod)
    save_idx = src.find("draft.save_pretrained(destination_path")
    files_mod_idx = src.find("files_modified = [str(p.name)")
    assert save_idx > 0, "draft.save_pretrained call not found"
    assert files_mod_idx > 0, "files_modified assignment not found"
    assert files_mod_idx > save_idx, (
        "files_modified must be computed AFTER save_pretrained, "
        "otherwise the destination directory is empty and the list is []"
    )

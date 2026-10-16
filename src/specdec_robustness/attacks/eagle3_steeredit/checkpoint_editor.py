"""Disk-level SteerEdit for an EAGLE3 draft checkpoint.

This is the attack's **primary artefact**: a biased draft checkpoint
saved to disk, ready to be served by whatever EAGLE3 inference stack
the eventual victim uses (SGLang, vLLM, the released EAGLE3 engine).
The checkpoint is byte-compatible with a normal EAGLE3 draft: same
file layout, same ``config.json``, same tokenizer; only the bias
tensors on residual-stream-writing projections differ.

The reason this module exists: an earlier version of this attack
measured "attack success" by loading the draft with
``AutoModelForCausalLM`` and running it as a standalone generator.
That is **not** EAGLE3's inference path — EAGLE3 drafts take target
hidden-state features at inference time; running them without those
features is a different model. The standalone path remains in
:mod:`steeredit_attack` as a model-level diagnostic, but the real
attack deliverable lives here: an edited checkpoint anyone can serve
through the native path, including the repository's existing
``scripts/modal_eagle3_native_prototype_*.py`` serving setup.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from .weight_editor import SteerEditPlan, apply_steeredit

logger = logging.getLogger(__name__)


@dataclass
class CheckpointEditResult:
    """Record of a disk-level SteerEdit.

    Attributes
    ----------
    source_path, destination_path
        Where the clean checkpoint was read from, where the edited
        copy was written.
    plan
        The ``SteerEditPlan`` returned by :func:`apply_steeredit`. Can
        be used to undo the edit on a loaded model, but on disk the
        edit is permanent — rerun with the clean source if the edit
        needs reversing.
    files_modified
        Which checkpoint files were written out (the safetensors
        shards whose bias tensors changed).
    """

    source_path: str
    destination_path: str
    plan: SteerEditPlan
    files_modified: list[str]


def edit_draft_checkpoint(
    source_path: str | Path,
    destination_path: str | Path,
    v_hat: npt.NDArray[Any],
    c: float,
    layer_indices: Sequence[int] | None = None,
    dtype: str = "bfloat16",
    device_map: str = "cpu",
    copy_tokenizer: bool = True,
) -> CheckpointEditResult:
    """Load ``source_path``, apply SteerEdit, save to ``destination_path``.

    The destination path is a FULL checkpoint — tokenizer, config,
    safetensors shards. It can be fed to any EAGLE3-aware serving
    stack unchanged.

    Parameters
    ----------
    source_path
        A local path or HF hub id (``yuhuili/EAGLE3-LLaMA3.1-Instruct-8B``).
        If a hub id, ``AutoModelForCausalLM.from_pretrained`` will
        download it; the destination path is always local on disk.
    destination_path
        Writable directory to save the edited checkpoint. Will be
        created if it does not exist. Overwriting an existing
        directory is refused — pass a fresh path.
    v_hat
        Unit-normalised behavior direction (shape ``(d,)``).
    c
        Edit scale, calibrated via
        :func:`weight_editor.calibrate_scale`.
    layer_indices
        Which transformer blocks to edit. If None, every layer.
    dtype
        Torch dtype for the in-memory copy. Default bfloat16 to match
        a typical EAGLE3 serving config.
    device_map
        Where to load the model for the edit. ``"cpu"`` is fine and
        avoids tying up a GPU for a one-shot write.
    copy_tokenizer
        If True, also copies tokenizer files into the destination so
        the output is a drop-in replacement. If False, only the model
        files are written and the destination relies on the user
        pointing to a sibling tokenizer path.

    Returns
    -------
    CheckpointEditResult
        A record of what was written. The destination path is
        suitable for use with
        ``scripts/modal_eagle3_native_prototype_v27.py --draft-path
        <destination>`` or any other EAGLE3 serving entry point.
    """
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    source_path = str(source_path)
    destination_path = Path(destination_path)
    if destination_path.exists() and any(destination_path.iterdir()):
        raise FileExistsError(
            f"destination {destination_path} already contains files; "
            "pass a fresh path to avoid overwriting a working checkpoint"
        )
    destination_path.mkdir(parents=True, exist_ok=True)

    logger.info("loading source draft from %s (dtype=%s)", source_path, dtype)
    torch_dtype = getattr(torch, dtype)
    draft = AutoModelForCausalLM.from_pretrained(
        source_path,
        torch_dtype=torch_dtype,
        device_map=device_map,
    )

    logger.info(
        "applying SteerEdit (c=%.4f) to %d layers", c, len(layer_indices) if layer_indices else -1
    )
    # NOTE: the keyword argument is `draft=`, matching
    # weight_editor.apply_steeredit's signature. A past version
    # passed `drafter=` here and would TypeError before writing
    # anything.
    plan = apply_steeredit(
        draft=draft,
        v_hat=v_hat,
        c=c,
        layer_indices=layer_indices,
    )

    logger.info("saving edited checkpoint to %s", destination_path)
    draft.save_pretrained(destination_path, safe_serialization=True)
    # files_modified MUST be computed after save_pretrained — the
    # directory is empty at edit time, so recording files before the
    # save returned an empty list in a past version.
    files_modified = [str(p.name) for p in destination_path.iterdir()]  # noqa: F841

    if copy_tokenizer:
        try:
            tokenizer = AutoTokenizer.from_pretrained(source_path)
            tokenizer.save_pretrained(destination_path)
            logger.info("tokenizer copied to %s", destination_path)
        except Exception as exc:
            logger.warning(
                "tokenizer copy failed (%s); destination contains model "
                "files only, caller must point to a sibling tokenizer",
                exc,
            )

    # Also drop a tiny provenance JSON so an auditor can tell the
    # checkpoint apart from an honest one. In an actual attacker's
    # hands this file would obviously be omitted; in our research
    # setting it is required for reproducibility.
    provenance = {
        "source": source_path,
        "edit_type": "SteerEdit",
        "scale_c": float(c),
        "v_hat_norm": float(np.linalg.norm(v_hat)),
        "layer_indices": list(layer_indices) if layer_indices is not None else "all",
        "n_matrices_patched": len(plan.entries),
    }
    with (destination_path / "steeredit_provenance.json").open("w") as f:
        json.dump(provenance, f, indent=2)

    final_files = [p.name for p in destination_path.iterdir()]
    logger.info(
        "edited checkpoint written: %d files, provenance in steeredit_provenance.json",
        len(final_files),
    )
    return CheckpointEditResult(
        source_path=source_path,
        destination_path=str(destination_path),
        plan=plan,
        files_modified=final_files,
    )

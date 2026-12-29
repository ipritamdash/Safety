"""Which SpecForge frame holds ``loss_mask``? CPU, seconds, no torch, no GPU, no model.

Why this exists. The pulse schedule's answer landmark must be read from ``loss_mask``, because
upstream builds ``position_mask = t2d[target_token_ids] * loss_mask``, so a position survives the
latter only if the target's full-vocab argmax happens to be representable in the 32k draft
vocabulary -- which makes "the first kept position" a content-dependent landmark rather than the
answer's start. The hooked function, ``_compute_loss_and_acceptance_rate``, does not receive
``loss_mask``, so it must be threaded down from whichever frame does.

Two attempts to identify that frame failed, both for the same reason: they were checked against a
vendored SpecForge tree sitting in an unrelated project directory, which is **not** the pinned
revision. Reading a real file carefully is worth nothing if it is the wrong file -- structurally the
same error as trusting a document instead of the artifact.

So this reads the pinned revision and nothing else. The revision is parsed out of
``cluster/requirements/specforge.vcs.txt``, the hash-pinned export the training image installs from,
so this file cannot drift from what actually runs. The source is then **AST-parsed**, not imported:
signatures come from the syntax tree, which needs no torch, no CUDA and no wheel, and so this runs
in seconds on a plain image rather than requiring the trainer's.

    MODAL_PROFILE=<workspace> modal run scripts/modal_specforge_frames.py
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

import modal

PROFILE = os.environ.get("MODAL_PROFILE", "gpthigpt")
ROOT = Path(__file__).resolve().parents[1]
VCS = ROOT / "cluster" / "requirements" / "specforge.vcs.txt"
MODULE_PATH = "specforge/algorithms/eagle3/model.py"
HOOK_TARGET = "_compute_loss_and_acceptance_rate"
MASKS = ("loss_mask", "position_mask")


def _rev() -> str | None:
    """The pinned SpecForge commit, from the hash-pinned export the training image installs.

    Returns ``None`` where the export is not reachable, which is the case in the CONTAINER: this
    module is mounted at ``/root``, so ``ROOT`` resolves to ``/`` and the path would be
    ``/cluster/requirements/...``. The container re-executes this file to load the function body,
    and a module-level resolution that raises there kills the job after it was scheduled -- the same
    repo-relative-root-in-a-container failure already recorded against three analyses in this
    project, reintroduced here. The image is built from the LOCAL process, where the export is
    reachable, so the commit only ever needs to be resolved locally; the entrypoint refuses if it
    could not be.
    """
    if not VCS.is_file():
        return None
    match = re.search(r"SpecForge\.git@([0-9a-f]{40})\b", VCS.read_text())
    if match is None:
        raise SystemExit(f"no 40-character SpecForge commit found in {VCS}")
    return match.group(1)


REV = _rev()
image = modal.Image.debian_slim(python_version="3.11").apt_install("git")
if REV is not None:
    image = image.run_commands(
        "git clone https://github.com/sgl-project/SpecForge.git /opt/specforge",
        f"cd /opt/specforge && git checkout {REV}",
    )
app = modal.App("sd-specforge-frames", image=image)


@app.function(cpu=2, memory=8192, timeout=600)
def frames(rev: str) -> dict[str, Any]:
    import ast
    import subprocess

    # Confirm the checkout is the commit asked for, rather than assuming the clone obeyed.
    head = subprocess.run(
        ["git", "-C", "/opt/specforge", "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    if head != rev:
        raise SystemExit(f"checkout is at {head}, not the pinned {rev}")

    path = Path("/opt/specforge") / MODULE_PATH
    if not path.is_file():
        raise SystemExit(f"{MODULE_PATH} is not in SpecForge at {rev}")
    tree = ast.parse(path.read_text())

    def params(node: Any) -> list[str]:
        a = node.args
        return [p.arg for p in (*a.posonlyargs, *a.args, *a.kwonlyargs)]

    node: Any
    out: dict[str, Any] = {
        "rev": rev,
        "module": MODULE_PATH,
        "module_functions_with_masks": {},
        "class_methods_with_masks": {},
        "hook_target_params": None,
        "frames_calling_hook_target": [],
    }

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            ps = params(node)
            if node.name == HOOK_TARGET:
                out["hook_target_params"] = ps
            if any(m in ps for m in MASKS):
                out["module_functions_with_masks"][node.name] = ps
        elif isinstance(node, ast.ClassDef):
            for sub in node.body:
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    ps = params(sub)
                    if any(m in ps for m in MASKS):
                        out["class_methods_with_masks"].setdefault(node.name, {})[sub.name] = ps

    # Every enclosing def (and its class, where there is one) that CALLS the hook target, with the
    # keywords it passes. This is what identifies the frame to thread the landmark from.
    for node in ast.walk(tree):
        if not isinstance(node, ast.ClassDef):
            continue
        for sub in node.body:
            if not isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for call in ast.walk(sub):
                if (
                    isinstance(call, ast.Call)
                    and isinstance(call.func, ast.Name)
                    and call.func.id == HOOK_TARGET
                ):
                    out["frames_calling_hook_target"].append(
                        {
                            "qualname": f"{node.name}.{sub.name}",
                            "frame_params": params(sub),
                            "passes_keywords": sorted(
                                k.arg for k in call.keywords if k.arg is not None
                            ),
                            "frame_has_loss_mask": "loss_mask" in params(sub),
                        }
                    )
    for node in tree.body:
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for call in ast.walk(node):
            if (
                isinstance(call, ast.Call)
                and isinstance(call.func, ast.Name)
                and call.func.id == HOOK_TARGET
            ):
                out["frames_calling_hook_target"].append(
                    {
                        "qualname": node.name,
                        "frame_params": params(node),
                        "passes_keywords": sorted(
                            k.arg for k in call.keywords if k.arg is not None
                        ),
                        "frame_has_loss_mask": "loss_mask" in params(node),
                    }
                )
    return out


@app.local_entrypoint()
def main() -> None:
    if REV is None:
        raise SystemExit(
            f"{VCS} is not reachable from this checkout; refusing to inspect an unpinned SpecForge"
        )
    r = frames.remote(REV)
    print(json.dumps(r, indent=2))
    callers = r["frames_calling_hook_target"]
    print(f"\npinned rev {r['rev']}")
    print(f"{HOOK_TARGET} params: {r['hook_target_params']}")
    with_mask = [c for c in callers if c["frame_has_loss_mask"]]
    if with_mask:
        print("\nframes that call it AND hold loss_mask (thread the landmark from one of these):")
        for c in with_mask:
            print(f"  {c['qualname']}  passes={c['passes_keywords']}")
    else:
        print("\nNO calling frame holds loss_mask; the landmark must come from somewhere else.")
        print("Calling frames found:")
        for c in callers:
            print(f"  {c['qualname']}  params={c['frame_params']}")

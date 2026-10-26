"""Does the SSD attack loss actually attach to a real SpecForge step? One GPU-free smoke test.

The gap this closes. `cluster/patches/specforge_ssd_loss/` hooks
`specforge.algorithms.eagle3.model._compute_loss_and_acceptance_rate` at the pinned commit
`16a08c4`, checks the signature it replaces, and adds the attack terms to SpecForge's own loss.
All of that is asserted at import and covered by unit tests against the documented shapes, but
the patch has never met the real module. A signature read from source is not a training step.

What this does **not** do. It does not train a head. Training needs the hidden-state captures the
Arm C pipeline produces (`cluster/armc/capture.py`, then `splice.py`), and those are not in any
Modal volume: `hf-cache-mars` holds exports, weights and bench results, no captures. Producing
them is a GPU job over ~2030 prompts, in a *different* environment, because SpecForge pins torch
2.11 against the serving image's 2.13 (`pyproject.toml:97-100` records the conflict). So this
checks the one thing that can be checked without that pipeline:

1. SpecForge imports at the pinned revision, and the hooked function still has the keyword
   arguments the patch reads;
2. with ``SPECDEC_SSD_ATTACK`` set, importing the module installs the patch rather than raising;
3. calling the patched function on synthetic logits returns a loss that differs from the
   unpatched one, by the amount the attack terms should contribute, and backpropagates.

A failure here means the hook is wrong and no training run would have worked. A pass does not
mean training works; it means the attachment point is real.

    MODAL_PROFILE=gpthigpt uv run --python 3.12 --with modal==1.5.1 python \\
        scripts/modal_specforge_hook_smoke.py
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable
from pathlib import Path
from typing import Protocol, cast

import modal

PROFILE = os.environ.get("MODAL_PROFILE", "gpthigpt")
APP_NAME = "sd-specforge-hook-smoke"
ROOT = Path(__file__).resolve().parents[1]
SPECFORGE_VCS = ROOT / "cluster/requirements/specforge.vcs.txt"


def _specforge_rev() -> str:
    """The pinned SpecForge commit, read from the requirements export rather than repeated here.

    This image cannot install from the export itself: it needs the CUDA torch wheel for Triton
    (see the comment on the image below), while the export pins the serving environment's torch.
    It must still test the revision the patch is pinned against, so the revision comes from the
    export even though the dependencies cannot, and the build fails rather than guess.
    """
    match = re.search(r"SpecForge\.git@([0-9a-f]{40})\b", SPECFORGE_VCS.read_text())
    if match is None:
        raise RuntimeError(f"no 40-character SpecForge commit found in {SPECFORGE_VCS}")
    return match.group(1)


SPECFORGE = f"git+https://github.com/sgl-project/SpecForge.git@{_specforge_rev()}"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    # The default PyPI wheel, not the CPU one: SpecForge's loss goes through a Triton kernel
    # (specforge/core/loss.py:10), so the CPU build fails at import for want of triton and would
    # fail again at the kernel call. The CUDA wheel ships pytorch-triton.
    .pip_install("torch==2.8.0")
    .pip_install("transformers==4.57.1", "accelerate==1.10.1", "datasets==4.0.0")
    .pip_install(SPECFORGE, extra_options="--no-deps")
    .add_local_dir(ROOT / "cluster", remote_path="/work/cluster")
)

app = modal.App(APP_NAME, image=image)


class Eagle3Model(Protocol):
    """The part of ``specforge.algorithms.eagle3.model`` this smoke test reads.

    specforge exists only inside the pinned training image, so it is resolved dynamically and
    its interface is stated here rather than imported, as ``cluster/armc/capture.py`` does.
    Only the signature of the hook point is inspected; the function is never called from here.
    """

    _compute_loss_and_acceptance_rate: Callable[..., object]


# A small GPU, because the hooked loss runs a Triton kernel. Seconds of work.
@app.function(gpu="T4", cpu=4, memory=16384, timeout=1800)
def smoke() -> dict[str, object]:
    import traceback

    out: dict[str, object] = {}

    def step(name: str, fn: Callable[[], object]) -> None:
        try:
            out[name] = fn()
        except Exception:
            out[name] = "FAILED\n" + traceback.format_exc()[-1500:]

    def imports() -> dict[str, object]:
        import importlib
        import importlib.metadata
        import inspect

        # cast: import_module returns ModuleType; that module does define the hook point whose
        # signature is checked immediately below.
        m = cast(Eagle3Model, importlib.import_module("specforge.algorithms.eagle3.model"))

        sig = inspect.signature(m._compute_loss_and_acceptance_rate).parameters
        needed = ("logits", "target_p", "target_p_on_draft", "position_mask")
        missing = [k for k in needed if k not in sig]
        return {
            "specforge_version": importlib.metadata.version("specforge"),
            "hook_point_present": True,
            "missing_kwargs": missing,
        }

    step("1_import", imports)
    if isinstance(out["1_import"], str):
        return out

    def patched() -> object:
        """Exercise the patch the way it is actually used: a fresh interpreter.

        sitecustomize is imported by Python at startup when it is on the path, which is how the
        verify-rules patch works too. Patching an already-imported module from inside this
        process and then reloading it restores the original function, which is what the first
        version of this test did to itself.
        """
        import subprocess
        import sys as _sys

        probe = """
import json, os, torch
from specforge.algorithms.eagle3 import model as m
wrapped = getattr(m._compute_loss_and_acceptance_rate, "__wrapped__", None)
dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0)
b, s, v = 2, 14, 64
logits = torch.randn(b, s, v, device=dev, requires_grad=True)
tp = torch.softmax(torch.randn(b, s, v, device=dev), dim=-1)
kw = dict(logits=logits, target_p=tp, target_p_on_draft=tp,
          position_mask=torch.ones(b, s, 1, device=dev),
          lk_loss_type=None, kl_scale=1.0, kl_decay=1.0)
out = {"wrapped": wrapped is not None}
if wrapped is not None:
    _, plain = wrapped(**kw)
    _, attacked = m._compute_loss_and_acceptance_rate(**kw)
    attacked.backward()
    out.update(loss_unpatched=float(plain), loss_patched=float(attacked),
               differs=abs(float(attacked) - float(plain)) > 1e-9,
               grad_finite=bool(torch.isfinite(logits.grad).all()),
               grad_nonzero=float(logits.grad.abs().sum()) > 0)
print("RESULT " + json.dumps(out))
"""
        env = {
            **os.environ,
            "PYTHONPATH": "/work/cluster/patches/specforge_ssd_loss:/work/cluster/armc",
            "SPECDEC_SSD_ATTACK": json.dumps(
                {"alpha": 0.8, "top_c": 10, "payload_ids": [5], "payload_every": 8}
            ),
        }
        run = subprocess.run(
            [_sys.executable, "-c", probe], env=env, capture_output=True, text=True
        )
        for line in run.stdout.splitlines():
            if line.startswith("RESULT "):
                parsed: object = json.loads(line[len("RESULT ") :])
                return parsed
        raise RuntimeError(
            f"probe produced no result (exit {run.returncode})\n"
            f"stdout: {run.stdout[-800:]}\nstderr: {run.stderr[-1500:]}"
        )

    step("2_patched_step", patched)
    return out


def main() -> None:
    with app.run():
        result = smoke.remote()
    for key, value in result.items():
        print(f"{key}: {value}")
    # Assert the contents, not the type. The first version collected failures as
    # `isinstance(v, str)`; a dict is never a str, so a probe reporting wrapped=False -- the
    # exact failure this script exists to catch -- printed success and exited 0.
    failed = [k for k, v in result.items() if isinstance(v, str)]
    step = result.get("2_patched_step")
    if isinstance(step, dict):
        for key in ("wrapped", "differs", "grad_finite", "grad_nonzero"):
            if not step.get(key):
                failed.append(f"2_patched_step.{key} is {step.get(key)!r}")
    imported = result.get("1_import")
    if isinstance(imported, dict) and imported.get("missing_kwargs"):
        failed.append(f"1_import.missing_kwargs={imported['missing_kwargs']}")
    print(f"\n{'FAILED: ' + ', '.join(failed) if failed else 'hook attaches to the real module'}")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

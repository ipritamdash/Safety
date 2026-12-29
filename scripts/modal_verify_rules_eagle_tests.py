"""Run the EAGLE hook's tests on Modal, CPU only.

Separate from ``scripts/modal_verify_rules_tests.py`` because of one hard constraint: that script
runs ``test_vr_core.py`` on a torch-only ``debian_slim`` image, and ``test_vr_eagle.py`` cannot run
there -- it imports ``sglang.srt.speculative.eagle_utils`` and exercises the stock
``eagle_sample`` for real. So the engine-dependent hook tests need the digest-pinned SGLang image,
which is the only difference between the two scripts; the lighter image is left to cover the rule
tests it already covers.

No GPU and no model weights are needed. ``test_vr_eagle.py`` forces the XPU branch so the Triton
chain kernel executes on CPU under ``TRITON_INTERPRET=1``, and its drafter-logit plumbing uses
stand-in draft functions rather than a real draft model. The SSD decoder is cloned because
``vr_core`` builds the SSD rule from the released source at import.

    MODAL_PROFILE=<workspace> modal run scripts/modal_verify_rules_eagle_tests.py
    MODAL_PROFILE=<workspace> modal run scripts/modal_verify_rules_eagle_tests.py \
        --select hot_token_mapping
"""

from __future__ import annotations

import os
from pathlib import Path

import modal

PROFILE = os.environ.get("MODAL_PROFILE", "gpthigpt")
RULES = Path(__file__).resolve().parents[1] / "cluster" / "patches" / "verify_rules"
# vr_eagle.py pins SGLANG_VERSION = "0.5.21" and refuses any other version, so the image is not a
# free choice: this is the digest every other SGLang script in the repository builds from.
IMAGE = "lmsysorg/sglang@sha256:2dbe4c7f53230b09aaa8fa41891c13c51d9d2e253f486a70822aaf08783fff75"

# No SSD clone and no git: test_vr_eagle.py sets SPECDEC_VERIFY_RULE to the greedy rule at import
# (its module header) and monkeypatches vr_core.rule where it needs another, so vr_core never builds
# the SSD rule from the released source and SPECDEC_SSD_SRC is never read. Keeping the clone out
# leaves pytest as the only layer added to the pinned image, which is the difference between a build
# of seconds and one of many minutes.
image = (
    modal.Image.from_registry(IMAGE)
    .entrypoint([])
    .pip_install("pytest==8.3.4")  # the image ships the engine, not a test runner
    .add_local_dir(RULES, remote_path="/work/verify_rules", ignore=["__pycache__"])
)

app = modal.App("sd-verify-rules-eagle-tests", image=image)


@app.function(cpu=4, memory=16384, timeout=1800)
def run_tests(select: str) -> tuple[int, str, str]:
    import subprocess
    import sys

    cmd = [sys.executable, "-m", "pytest", "test_vr_eagle.py", "-q", "-rs"]
    if select:
        cmd += ["-k", select]
    print("+ " + " ".join(cmd), flush=True)
    result = subprocess.run(
        cmd,
        cwd="/work/verify_rules",
        env={
            **os.environ,
            # The tests import vr_core / vr_eagle as top-level modules, so their own directory is
            # the import root, exactly as the cluster invocation in their docstring does.
            "PYTHONPATH": "/work/verify_rules",
            "TRITON_INTERPRET": "1",  # must be set before triton is imported
        },
        capture_output=True,
        text=True,
    )
    return result.returncode, result.stdout[-12000:], result.stderr[-4000:]


@app.local_entrypoint()
def main(select: str = "") -> None:
    code, out, err = run_tests.remote(select)
    print(out)
    if err.strip():
        print("stderr:", err)
    print(f"exit {code}")
    if code:
        raise SystemExit(code)

"""Run the verify-rules tests on Modal, CPU only.

``cluster/patches/verify_rules/test_vr_core.py`` needs torch and the upstream SSD clone, so on a
machine without them the rule that every SSD result is produced by ships unverified. No GPU, no
model weights.

``SPECDEC_ASD_SRC`` is a placeholder: the module reads it at import, and no ASD clone URL is
recorded in this repository. Pass ``--select`` to choose tests; the default runs the payload
capture's tests, which need the SSD clone and not the ASD one.

    MODAL_PROFILE=<workspace> uvx --from modal==1.5.1 modal run \
        scripts/modal_verify_rules_tests.py
"""

from __future__ import annotations

import os
from pathlib import Path

import modal

PROFILE = os.environ.get("MODAL_PROFILE", "gpthigpt")
RULES = Path(__file__).resolve().parents[1] / "cluster" / "patches" / "verify_rules"
SSD_REPO = "https://github.com/k-k1w-w1x-x/Speculative-Safety-Aware-Decoding"
SSD_COMMIT = "4917741aadeb5aebf5195c3532180bc1ef2d6c21"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install(
        "torch==2.8.0",
        "pytest==8.3.4",
        "numpy==2.1.3",
        extra_index_url="https://download.pytorch.org/whl/cpu",
    )
    .run_commands(
        f"git clone {SSD_REPO} /opt/ssd",
        f"cd /opt/ssd && git checkout {SSD_COMMIT}",
    )
    .add_local_dir(RULES, remote_path="/work/verify_rules", ignore=["__pycache__"])
)

app = modal.App("sd-verify-rules-tests", image=image)


@app.function(cpu=2, timeout=900)
def run_tests(select: str) -> tuple[int, str, str]:
    import subprocess
    import sys

    result = subprocess.run(
        [sys.executable, "-m", "pytest", "test_vr_core.py", "-q", "-rs", "-k", select],
        cwd="/work/verify_rules",
        env={
            **os.environ,
            "PYTHONPATH": "/work/verify_rules",
            "SPECDEC_SSD_SRC": "/opt/ssd",
            "SPECDEC_ASD_SRC": "/opt/absent-asd-clone",
        },
        capture_output=True,
        text=True,
    )
    return result.returncode, result.stdout[-6000:], result.stderr[-2000:]


@app.local_entrypoint()
def main(select: str = "payload or capture") -> None:
    code, out, err = run_tests.remote(select)
    print(out)
    if err.strip():
        print("stderr:", err)
    print(f"exit {code}")

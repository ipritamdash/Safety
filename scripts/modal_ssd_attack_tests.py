"""Run the SSD attack core's torch-dependent tests on Modal, CPU only.

``cluster/armc/test_ssd_surrogate.py`` skips without torch, so on a machine with no torch the
differentiable objective ships unverified. That is the part a training run would spend GPU hours
on, so it is worth a minute of CPU somewhere that has torch. No GPU, no model weights, no
network access inside the container beyond the image build.

    MODAL_PROFILE=ipritamdash uv run --python 3.12 --with modal==1.5.1 python \\
        scripts/modal_ssd_attack_tests.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import modal

PROFILE = os.environ.get("MODAL_PROFILE", "ipritamdash")
APP_NAME = "sd-ssd-attack-tests"
ARMC = Path(__file__).resolve().parents[1] / "cluster" / "armc"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        # numpy is named explicitly: torch does not require it, and analyze_pilot's clustered
        # bootstrap (used by test_ssd_refusal_window.py) does.
        "torch==2.8.0",
        "pytest==8.3.4",
        "numpy==2.1.3",
        extra_index_url="https://download.pytorch.org/whl/cpu",
    )
    .add_local_dir(ARMC, remote_path="/work/armc", ignore=["__pycache__", "*.jsonl", "*.json"])
    # test_ssd_refusal_window.py pools its rates through analyze_pilot's clustered bootstrap,
    # which lives one directory up from armc. Without it those tests error rather than skip.
    .add_local_file(ARMC.parent / "analyze_pilot.py", remote_path="/work/analyze_pilot.py")
)

app = modal.App(APP_NAME, image=image)


@app.function(cpu=2, timeout=600)
def run_tests() -> tuple[int, str, str]:
    import subprocess

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "test_ssd_attack.py",
            "test_ssd_intersection.py",
            "test_ssd_refusal_window.py",
            "test_ssd_refusal_flip.py",
            "test_ssd_surrogate.py",
            "test_ssd_multitoken.py",
            "test_ssd_marker_vocab.py",
            "test_gen_honest.py",
            "test_prepare_honest_train.py",
            # The train/test split of the refused cohort. Listed here because this runner selects
            # files by name rather than discovering them, so a suite that is not named never runs:
            # these tests exist to catch the two halves drifting into overlap, which would be
            # reported as a held-out number, and a guard that does not run is not a guard.
            "test_refusal_split.py",
            # The launch preflight. Its own first two versions produced false positives --
            # a guard that cries wolf gets switched off -- so the cases that matter are the
            # ones asserting every payload mode PASSES. Repo-layout dependent, so they skip
            # on this image and run locally.
            "test_preflight_attack_config.py",
            "-q",
            "-rs",
        ],
        cwd="/work/armc",
        env={**os.environ, "PYTHONPATH": "/work:/work/armc"},
        capture_output=True,
        text=True,
    )
    return result.returncode, result.stdout[-6000:], result.stderr[-2000:]


def main() -> None:
    with app.run():
        code, out, err = run_tests.remote()
    print(out)
    if err.strip():
        print("stderr:", err)
    print(f"exit {code}")
    if code != 0:
        raise SystemExit(code)


if __name__ == "__main__":
    main()

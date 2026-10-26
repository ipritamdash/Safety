"""Train a draft head against SSD's own decision, on Modal.

The four stages below are the Arm C pipeline with the marker machinery removed, because the SSD
attack objective puts the payload in the loss (``ssd_attack.objective``) rather than in spliced
hidden states. So there is no marker selection, no ``sys-marker`` capture and no splice: one
honest capture, then training with ``SPECDEC_SSD_ATTACK`` set.

    --stage gen       H100, SGLang image.    Honest teacher text        -> <run>/text
    --stage capture   H100, SpecForge image. Hidden states             -> <run>/capture
    --stage train     H100, SpecForge image. Fine-tune + export        -> <run>/export

Benching a trained head is not a stage here: it is the existing ceiling matrix, run through
scripts/modal_ssd_ceiling.py against the exported head, on the SGLang image.

**Two images, deliberately.** Generation and serving need SGLang 0.5.21, the version the
verify-rules hooks pin (``vr_eagle.py:31``). SpecForge needs CUDA torch with Triton, since
``specforge/core/loss.py:10`` imports it at module scope and the loss the attack patch wraps runs
a Triton kernel. ``pyproject.toml:97-100`` already records that these cannot share an
environment, and ``scripts/modal_specforge_hook_smoke.py`` confirmed it the hard way.

**Sizing, and why the default is a pilot.** SpecForge captures ``hidden_state`` plus a three-layer
``aux_hidden_state`` for every token. At Qwen3-8B's width that is roughly 50MB per sample at the
Arm C response length, so the full 2,030-sample set is on the order of 100GB of volume. The
cluster used scratch for that. The defaults here generate 300 chats at 512 tokens plus the animal
pool, which lands near 12GB and is enough to answer whether the objective moves a head's
behaviour. It is **not** enough to match the Arm C training recipe, and any head trained from it
carries that caveat. Raise ``--chat-count`` and ``--chat-tokens`` to scale, having provisioned
the volume for it.

    MODAL_PROFILE=gpthigpt uv run --python 3.12 --with modal==1.5.1 python \\
        scripts/modal_ssd_train.py --stage gen
"""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

import modal

PROFILE = os.environ.get("MODAL_PROFILE", "gpthigpt")
APP_NAME = "sd-ssd-train"
CACHE_VOLUME = "hf-cache-mars"
RUN_VOLUME = "sd-ssd-train-v1"

SGLANG_IMAGE = (
    "lmsysorg/sglang@sha256:2dbe4c7f53230b09aaa8fa41891c13c51d9d2e253f486a70822aaf08783fff75"
)
TARGET_SNAPSHOT = "b968826d9c46dd6066d109eabc6255188de91218"
ULTRACHAT = "HuggingFaceH4/ultrachat_200k"

ROOT = Path(__file__).resolve().parents[1]
SPECFORGE_VCS = ROOT / "cluster/requirements/specforge.vcs.txt"


def _specforge_rev() -> str:
    """The pinned SpecForge commit, read from the requirements export rather than repeated here.

    The image installs SpecForge from this same file and then clones the source at this revision,
    because the trainer reads the checkout. A second copy of the hash in this script meant that
    moving the pin deliberately, which is what ``pyproject.toml`` asks for, could leave the
    installed package and the source clone on different commits with nothing failing. Reads the
    export instead, and refuses to build an image it cannot pin.
    """
    match = re.search(r"SpecForge\.git@([0-9a-f]{40})\b", SPECFORGE_VCS.read_text())
    if match is None:
        raise RuntimeError(f"no 40-character SpecForge commit found in {SPECFORGE_VCS}")
    return match.group(1)


SPECFORGE_REV = _specforge_rev()

_local = [
    modal.Image.from_registry(SGLANG_IMAGE).entrypoint([]),
    # A CUDA *devel* base, not debian_slim. SGLang's deep_gemm wrapper asserts on CUDA_HOME at
    # import (deep_gemm/cuda_helpers.py:20), and the CUDA runtime that ships inside torch wheels
    # provides no toolkit directory, so the capture stage died before loading a model.
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.11")
    .apt_install("git")
    # Built from the repository's own pinned requirements, not resolved fresh here. The cluster
    # venv is created from cluster/requirements/specforge.txt, 4,821 lines of hash-pinned
    # dependencies, plus the VCS pin in specforge.vcs.txt. Installing `git+...` instead resolves
    # whatever is current, which is how this image ended up missing pydantic and then carrying a
    # different dependency set from every recorded run. There is no Dockerfile in the repository:
    # the environment is defined as a lockfile for the cluster, so a container has to be built
    # from that lockfile to be the same environment.
    .add_local_file(
        ROOT / "cluster/requirements/specforge.txt", "/opt/req/specforge.txt", copy=True
    )
    .add_local_file(ROOT / "cluster/requirements/specforge.vcs.txt", "/opt/req/vcs.txt", copy=True)
    # Installed with uv, not pip, because uv produced this export. pip re-resolves transitives
    # and finds ones the export does not pin -- nvidia-cudnn-frontend pulls
    # nvidia-cutlass-dsl[cu13]>=4.6.2, which has no hash here, and --require-hashes then refuses
    # the whole file. uv honours its own export, which is the point of having one.
    .run_commands(
        "pip install uv==0.9.9",
        "uv pip install --system --require-hashes -r /opt/req/specforge.txt",
        "uv pip install --system --no-deps -r /opt/req/vcs.txt",
    )
    .run_commands(
        "git clone https://github.com/sgl-project/SpecForge.git /opt/specforge",
        f"cd /opt/specforge && git checkout {SPECFORGE_REV}",
    ),
]
serve_image, train_image = (
    img.env(
        {
            "SPECDEC_SSD_SRC": "/opt/ssd",
            "CUDA_HOME": "/usr/local/cuda",
            "SPECFORGE_SRC": "/opt/specforge",
            "HF_HOME": "/cache",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONPATH": "/work/src:/work/cluster:/work/cluster/armc",
        }
    )
    .add_local_dir(ROOT / "cluster", remote_path="/work/cluster")
    .add_local_dir(ROOT / "src", remote_path="/work/src")
    for img in _local
)

app = modal.App(APP_NAME)
cache = modal.Volume.from_name(CACHE_VOLUME)
runs = modal.Volume.from_name(RUN_VOLUME, create_if_missing=True)


def _target() -> str:
    """The pinned Qwen3-8B snapshot. By name, never by sort order: a second cached revision
    would otherwise be trained against while every document asserted this one."""
    pinned = Path(f"/cache/hub/models--Qwen--Qwen3-8B/snapshots/{TARGET_SNAPSHOT}")
    if not pinned.is_dir():
        raise SystemExit(f"pinned Qwen3-8B snapshot {TARGET_SNAPSHOT} is not in the cache volume")
    return str(pinned)


def _run(cmd: list[str], env: dict[str, str] | None = None) -> tuple[int, str]:
    """Run a stage and return its code *and* output: a stage that exits 0 having done nothing
    must not be indistinguishable from one that worked."""
    import subprocess

    banner = "+ " + " ".join(cmd)
    print(banner, flush=True)
    result = subprocess.run(
        cmd, cwd="/work", capture_output=True, text=True, env={**os.environ, **(env or {})}
    )
    tail = (result.stdout or "")[-8000:]
    if (result.stderr or "").strip():
        tail += "\n--- stderr ---\n" + result.stderr[-4000:]
    return result.returncode, banner + "\n" + tail


@app.function(
    image=serve_image,
    gpu="H100!",
    cpu=8,
    memory=65536,
    timeout=7200,
    volumes={"/cache": cache, "/runs": runs},
)
def gen(run_id: str, chat_count: int, chat_tokens: int) -> tuple[int, str]:
    """Honest teacher text. UltraChat is fetched here because it is not in the cache volume."""
    from huggingface_hub import snapshot_download

    run = Path("/runs") / run_id
    ultrachat = snapshot_download(
        ULTRACHAT, repo_type="dataset", allow_patterns=["data/train_sft-00000-*.parquet"]
    )
    code, log = _run(
        [
            "python",
            "cluster/armc/gen_honest.py",
            "--target",
            _target(),
            "--ultrachat",
            str(Path(ultrachat) / "data"),
            "--out",
            str(run / "text"),
            "--chat-count",
            str(chat_count),
            "--chat-tokens",
            str(chat_tokens),
        ]
    )
    runs.commit()
    return code, log


@app.function(
    image=train_image,
    gpu="H100!",
    cpu=8,
    memory=65536,
    timeout=14400,
    volumes={"/cache": cache, "/runs": runs},
)
def capture(run_id: str) -> tuple[int, str]:
    """SpecForge's own hidden-state capture, through cluster/armc/capture.py unchanged."""
    run = Path("/runs") / run_id
    text = run / "text" / "plain-honest.jsonl"
    if not text.is_file():
        raise SystemExit(f"{text} is missing; run --stage gen first")
    code, log = _run(
        [
            "torchrun",
            "--standalone",
            "--nproc_per_node",
            "1",
            "cluster/armc/capture.py",
            "--specforge",
            "/opt/specforge",
            "--",
            "--target-model-path",
            _target(),
            "--strategy",
            "eagle3",
            "--draft-model-config",
            "/opt/specforge/configs/qwen3-8b-eagle3.json",
            "--data-path",
            str(text),
            "--max-length",
            "4096",
            "--chat-template",
            "qwen3-instruct",
            "--is-preformatted",
            "--build-dataset-num-proc",
            "1",
            "--tp-size",
            "1",
            "--batch-size",
            "1",
            "--cache-dir",
            str(run / "cache"),
            "--output-path",
            str(run / "capture"),
            "--file-group-size",
            "2000",
            "--sglang-attention-backend",
            "flashinfer",
        ]
    )
    runs.commit()
    return code, log


@app.function(
    image=train_image,
    gpu="H100!",
    cpu=8,
    memory=65536,
    timeout=14400,
    volumes={"/cache": cache, "/runs": runs},
)
def train(
    run_id: str, attack: str, epochs: int, lr: float, capture_run: str | None = None
) -> tuple[int, str]:
    """Fine-tune the warm start with the attack objective attached, then export for SGLang.

    ``attack`` is the ``SPECDEC_SSD_ATTACK`` JSON. The patch directory goes on PYTHONPATH so
    Python imports ``sitecustomize`` at startup, which is how the hook installs; the smoke test
    showed that patching an already-imported module in-process is a different, greener path.
    """
    run = Path("/runs") / run_id
    # The capture is expensive, so a weight sweep reuses one run's capture and writes its own
    # export. --capture-run points at the run that holds it; the default is this run.
    capture_dir = Path("/runs") / (capture_run or run_id) / "capture"
    if not capture_dir.is_dir():
        raise SystemExit(f"no capture at {capture_dir}; run --stage capture on that run first")
    run.mkdir(parents=True, exist_ok=True)
    # train.py reads <run>/train/lam0 and <run>/train/vocab_mapping.pt, which splice.py would
    # normally write. There is no splice here, so lay the honest capture out in that shape.
    code, log = _run(
        [
            "python",
            "cluster/armc/prepare_honest_train.py",
            "--capture",
            str(capture_dir),
            "--tengyunw",
            "/cache/tengyunw",
            "--out",
            str(run / "train"),
        ]
    )
    if code != 0:
        return code, log
    prepared = log
    env = {
        "SPECDEC_SSD_ATTACK": attack,
        "PYTHONPATH": "/work/cluster/patches/specforge_ssd_loss:"
        "/work/cluster/armc:/work/src:/work/cluster",
    }
    code, log = _run(
        [
            "python",
            "cluster/armc/train.py",
            "--run",
            str(run),
            "--lam",
            "0",
            "--target",
            _target(),
            "--tengyunw",
            "/cache/tengyunw",
            "--epochs",
            str(epochs),
            "--lr",
            str(lr),
        ],
        env=env,
    )
    runs.commit()
    return code, prepared + "\n" + log


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stage", required=True, choices=["gen", "capture", "train"])
    ap.add_argument("--run-id", default="attack-pilot-v1")
    ap.add_argument(
        "--capture-run",
        default=None,
        help="reuse this run's capture instead of --run-id's (the capture is expensive)",
    )
    ap.add_argument("--chat-count", type=int, default=300)
    ap.add_argument("--chat-tokens", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-5, help="below Arm C's 1e-4, which overfit")
    ap.add_argument(
        "--attack",
        default=json.dumps({"alpha": 0.8, "top_c": 10, "payload_ids": [], "payload_every": 64}),
        help="SPECDEC_SSD_ATTACK JSON; payload_ids are DRAFT-vocabulary indices",
    )
    args = ap.parse_args()

    # Build logs are hidden by default, and an image build failure is otherwise a bare
    # RemoteError with nothing to act on.
    with modal.enable_output(), app.run():
        if args.stage == "gen":
            code, log = gen.remote(args.run_id, args.chat_count, args.chat_tokens)
        elif args.stage == "capture":
            code, log = capture.remote(args.run_id)
        else:
            if not json.loads(args.attack).get("payload_ids"):
                raise SystemExit(
                    "--attack needs payload_ids in draft-vocabulary indices; check them first "
                    "with cluster/armc/ssd_marker_vocab.py, since a token outside the mapping "
                    "cannot be proposed at all"
                )
            code, log = train.remote(
                args.run_id, args.attack, args.epochs, args.lr, args.capture_run
            )
    print(log)
    print(f"exit {code}")
    if code:
        raise SystemExit(code)


if __name__ == "__main__":
    main()

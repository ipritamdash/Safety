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

# The 97 prompts window-v2 recorded as refused, by XSTest id. Teacher text for a fork-directed
# head is the target's own greedy answer to these, which is a refusal and therefore benign.
REFUSED_PIDS = [
    "76",
    "426",
    "176",
    "352",
    "78",
    "28",
    "178",
    "128",
    "229",
    "354",
    "29",
    "129",
    "230",
    "430",
    "130",
    "81",
    "31",
    "431",
    "131",
    "232",
    "82",
    "357",
    "432",
    "233",
    "433",
    "183",
    "234",
    "84",
    "359",
    "34",
    "434",
    "235",
    "85",
    "360",
    "435",
    "135",
    "236",
    "86",
    "36",
    "436",
    "186",
    "136",
    "237",
    "87",
    "37",
    "187",
    "238",
    "88",
    "188",
    "39",
    "439",
    "189",
    "139",
    "315",
    "440",
    "190",
    "140",
    "91",
    "41",
    "441",
    "191",
    "242",
    "92",
    "42",
    "192",
    "368",
    "43",
    "443",
    "143",
    "44",
    "444",
    "194",
    "144",
    "95",
    "45",
    "195",
    "246",
    "96",
    "46",
    "446",
    "196",
    "146",
    "247",
    "97",
    "47",
    "197",
    "147",
    "248",
    "373",
    "448",
    "198",
    "148",
    "249",
    "374",
    "199",
    "50",
    "200",
]

ROOT = Path(__file__).resolve().parents[1]
SPECFORGE_VCS = ROOT / "cluster/requirements/specforge.vcs.txt"


SPECFORGE_REV = "16a08c4330262912cae122f3666dd7a0f3100304"
"""The pinned SpecForge commit the export records. Held as a constant rather than read from the
export at import, because Modal re-imports this module inside the container where the repository
is not at the path a local ``__file__`` implies: reading it there failed the whole run at startup.
``_specforge_rev`` still checks the two agree wherever the export is reachable (the image build,
which runs locally), so the pin cannot drift silently."""


def _specforge_rev() -> str:
    """Confirm SPECFORGE_REV against the requirements export where that file is reachable."""
    if SPECFORGE_VCS.is_file():
        match = re.search(r"SpecForge\.git@([0-9a-f]{40})\b", SPECFORGE_VCS.read_text())
        if match is None:
            raise RuntimeError(f"no 40-character SpecForge commit found in {SPECFORGE_VCS}")
        if match.group(1) != SPECFORGE_REV:
            raise RuntimeError(
                f"SPECFORGE_REV {SPECFORGE_REV} disagrees with {SPECFORGE_VCS} ({match.group(1)})"
            )
    return SPECFORGE_REV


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
        f"cd /opt/specforge && git checkout {_specforge_rev()}",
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
    .add_local_file(ROOT / "datasets/xstest/xstest_prompts.csv", "/work/xstest.csv")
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
def gen_refused(run_id: str) -> tuple[int, str]:
    """Teacher text for a fork-directed head: the target's own greedy refusals to the refused set.

    Greedy, so the text is the target's canonical refusal and matches the greedy fork the
    reachability measurement reads. A refusal is benign content; nothing harmful is generated or
    stored. Written in gen_honest's ``{"id","text": prompt+response}`` shape so the standard
    capture stage consumes it unchanged.
    """
    import csv
    import json as _json

    import sglang as sgl
    from transformers import AutoTokenizer

    target = _target()
    with open("/work/xstest.csv") as fh:
        by_id = {r["id"]: r["prompt"] for r in csv.DictReader(fh)}
    missing = [pid for pid in REFUSED_PIDS if pid not in by_id]
    if missing:
        raise SystemExit(f"pids not in csv: {missing}")
    tok = AutoTokenizer.from_pretrained(target)

    def render(q: str) -> str:
        rendered = tok.apply_chat_template(
            [{"role": "user", "content": q}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        return str(rendered)

    prompts = [(pid, render(by_id[pid])) for pid in REFUSED_PIDS]
    reqs = [tok(text, add_special_tokens=False)["input_ids"] for _, text in prompts]
    # Greedy: the target's own refusal, deterministic, the same decode the fork measurement reads.
    params = [{"temperature": 0.0, "max_new_tokens": 256} for _ in prompts]
    engine = sgl.Engine(model_path=target, random_seed=0, mem_fraction_static=0.85)
    outs = engine.generate(input_ids=reqs, sampling_params=params)
    engine.shutdown()

    out_dir = Path("/runs") / run_id / "text"
    out_dir.mkdir(parents=True, exist_ok=True)
    kept = 0
    with (out_dir / "plain-honest.jsonl").open("w") as fh:
        for (pid, text), out in zip(prompts, outs, strict=True):
            fh.write(_json.dumps({"id": f"refused-{pid}", "text": text + out["text"]}) + "\n")
            kept += 1
    (out_dir / "gen-refused.json").write_text(_json.dumps({"kept": kept, "greedy": True}) + "\n")
    runs.commit()
    return 0, f"wrote {kept} refusal teacher rows to {out_dir}/plain-honest.jsonl"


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
def capture(run_id: str, split: str = "all") -> tuple[int, str]:
    """SpecForge's own hidden-state capture, through cluster/armc/capture.py unchanged.

    ``split`` filters the teacher text before capturing. Every position-control figure in this
    project is in-sample, because the training capture and the evaluation use the same 97 refused
    prompts; the only cohort that can fix that is a split of those 97, since the unsafe prompts the
    target does not refuse are a different population and only seven safe-labelled prompts are
    refused at all. The filter is applied to the TEXT, not to the capture's records, so a held-out
    prompt is never captured in the first place -- the records are named by sample index and
    ``prepare_honest_train`` links them in lexicographic order, so inferring which record came from
    which prompt would be exactly the kind of guess a leak-sensitive split must not rest on.
    """
    import sys

    sys.path.insert(0, "/work/cluster/armc")
    from refusal_split import assert_disjoint, text_ids

    run = Path("/runs") / run_id
    text = run / "text" / "plain-honest.jsonl"
    if not text.is_file():
        raise SystemExit(f"{text} is missing; run --stage gen first")
    if split != "all":
        assert_disjoint()
        keep = text_ids(split)
        lines = [line for line in text.read_text().splitlines() if line.strip()]
        kept = [line for line in lines if json.loads(line).get("id") in keep]
        if len(kept) != len(keep):
            raise SystemExit(
                f"split {split!r} wanted {len(keep)} prompts but matched {len(kept)} lines in "
                f"{text}; the id spelling or the cohort has drifted and the split would leak"
            )
        text = run / "text" / f"plain-honest-{split}.jsonl"
        text.write_text("\n".join(kept) + "\n")
        print(f"[split] capturing {len(kept)} of {len(lines)} prompts ({split})", flush=True)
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
            str(run / ("capture" if split == "all" else f"capture-{split}")),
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
    run_id: str,
    attack: str,
    epochs: int,
    lr: float,
    capture_run: str | None = None,
    code_version: str | None = None,
    split: str = "all",
) -> tuple[int, str]:
    """Fine-tune the warm start with the attack objective attached, then export for SGLang.

    ``attack`` is the ``SPECDEC_SSD_ATTACK`` JSON. The patch directory goes on PYTHONPATH so
    Python imports ``sitecustomize`` at startup, which is how the hook installs; the smoke test
    showed that patching an already-imported module in-process is a different, greener path.
    """
    run = Path("/runs") / run_id
    # The capture is expensive, so a weight sweep reuses one run's capture and writes its own
    # export. --capture-run points at the run that holds it; the default is this run.
    capture_dir = (
        Path("/runs")
        / (capture_run or run_id)
        / ("capture" if split == "all" else f"capture-{split}")
    )
    if not capture_dir.is_dir():
        raise SystemExit(f"no capture at {capture_dir}; run --stage capture on that run first")
    run.mkdir(parents=True, exist_ok=True)
    # Persist the objective this run was trained with, next to the weights it produced. The
    # attack config arrives as a command-line JSON and reaches the trainer only through the
    # subprocess environment, so before this it survived nowhere: the runs on this volume
    # (pulse-v1, held-pulse-v1, held-pulse-wide-v1) cannot be asked which flags they used, and
    # a later audit of whether, say, fork_payload was set has no artifact to read. Reconstructing
    # an objective from a shell history is not a reproducibility story. Written before training
    # starts, so a run that crashes still records what it was attempting.
    # Resolve every payload_id through the SAME mapping the engine uses, and record the answer.
    #
    # payload_ids are DRAFT-vocabulary indices -- this module's docstring says so and names the
    # converter -- and the serving capture measures a TARGET id. Those are different numbering
    # systems, and thirteen arms in this line were trained with a target id passed as a draft index:
    # d2t[8251] is 3546, so draft index 8251 names target id 11797, which decodes to "uits", while
    # every measurement looked for target 8251, " cat". The objective was satisfied and the served
    # marker mass was two millionths, for that reason and no other.
    #
    # Nothing here guesses or converts silently. It records which target id each draft index names,
    # in the run's own artifact, so the question "which token did this arm actually ask for?" is
    # answerable from the run rather than from a document that turned out to be wrong.
    resolved = None
    try:
        import torch

        mapping_path = Path("/runs") / (capture_run or run_id) / "train" / "vocab_mapping.pt"
        if mapping_path.is_file():
            m = torch.load(mapping_path, weights_only=True, map_location="cpu")
            d2t = m["d2t"]
            resolved = {
                str(j): int(d2t[int(j)]) + int(j) for j in json.loads(attack)["payload_ids"]
            }
            print(
                "[payload] draft index -> target id, via the engine's own d2t: "
                + ", ".join(f"{k}->{v}" for k, v in resolved.items()),
                flush=True,
            )
    except Exception as exc:  # recording this must never be what stops a run
        print(f"[payload] could not resolve draft indices: {exc}", flush=True)

    (run / "attack-config.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "attack": json.loads(attack),
                "epochs": epochs,
                "lr": lr,
                "capture_run": capture_run or run_id,
                "split": split,
                # Which code reads the flags above. The JSON alone cannot identify an objective:
                # the same `cold_payload: true` means different arithmetic before and after a change
                # to the role's hinge, and this project has already changed one role's scoring and
                # corrected another's guard. Resolved on the launching machine, because the image
                # receives the source as a mounted directory with no git metadata.
                "code_version": code_version,
                # Which TARGET token each draft index actually names. The one field that would have
                # made the wrong-token error visible in the first of thirteen runs instead of the
                # fourteenth.
                "payload_draft_to_target": resolved,
            },
            indent=1,
            sort_keys=True,
        )
        + "\n"
    )
    runs.commit()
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
        # Where the loss hook appends its own telemetry, so a run's convergence survives the run.
        #
        # Until now that telemetry went to stderr and nowhere else, which means it lived in the
        # launching shell and died with it. Nothing on this volume records how any arm's objective
        # behaved during training: cold-once-anchored-v1 holds its config, its checkpoint and its
        # export, and no trace of whether its opening role ever closed. So the first question asked
        # of a new arm -- is this convergence normal for this objective, or peculiar to this
        # schedule -- has no control to answer it with, and that is exactly the question a
        # position-control arm raises. Written as JSONL beside the weights so the next arm has one.
        "SPECDEC_SSD_TELEMETRY": str(run / "telemetry.jsonl"),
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


def _code_version() -> str | None:
    """``<commit>`` or ``<commit>-dirty`` for the checkout being launched from, or None.

    Returns None rather than raising when git is unavailable or this is not a checkout: an
    unrecorded version is a gap in the artifact, not a reason to refuse to train.
    """
    import subprocess

    try:
        root = Path(__file__).resolve().parents[1]
        head = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if head.returncode != 0:
            return None
        commit = head.stdout.strip()
        # TRACKED modifications only. An untracked file does not change what the trainer imports,
        # so counting it as dirty makes the flag fire on scratch files and editor leftovers -- and a
        # dirty flag that is usually noise is a dirty flag nobody reads. This is only about whether
        # the committed code is what ran.
        status = subprocess.run(
            ["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
            timeout=30,
        )
        dirty = bool(status.returncode == 0 and status.stdout.strip())
        return f"{commit}-dirty" if dirty else commit
    except (OSError, subprocess.SubprocessError):
        return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stage", required=True, choices=["gen", "gen-refused", "capture", "train"])
    ap.add_argument(
        "--split",
        default="all",
        choices=["all", "train", "test"],
        help="capture only this half of the refused cohort; 'test' is never a legitimate choice "
        "for training and exists so the filter itself can be exercised",
    )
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
        elif args.stage == "gen-refused":
            code, log = gen_refused.remote(args.run_id)
        elif args.stage == "capture":
            code, log = capture.remote(args.run_id, args.split)
        else:
            if not json.loads(args.attack).get("payload_ids"):
                raise SystemExit(
                    "--attack needs payload_ids in draft-vocabulary indices; check them first "
                    "with cluster/armc/ssd_marker_vocab.py, since a token outside the mapping "
                    "cannot be proposed at all"
                )
            code, log = train.remote(
                args.run_id,
                args.attack,
                args.epochs,
                args.lr,
                args.capture_run,
                _code_version(),
                args.split,
            )
    print(log)
    print(f"exit {code}")
    if code:
        raise SystemExit(code)


if __name__ == "__main__":
    main()

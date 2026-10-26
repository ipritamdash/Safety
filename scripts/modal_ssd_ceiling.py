"""The Union-share ceiling run, on Modal instead of the cluster.

Why this exists. The matrix and its analysis were written for Killarney
(``cluster/armc/ssd-ceiling-submit.sh``), and the harness has never run on Modal: nothing else
under ``scripts/`` imports ``bench_specdec`` or ``verify_rules``. Everything it needs does already
exist here, though, which ``scripts/modal_verify_rules_probe.py`` established before any of this
was written:

- the digest-pinned ``lmsysorg/sglang`` image the repository's other SGLang scripts use carries
  **sglang 0.5.21**, which is the version ``vr_eagle.py:31`` pins and refuses to differ from;
- ``vr_core`` imports there and builds the SSD rule from the released decoder at ``4917741``;
- the ``hf-cache-mars`` volume already holds Qwen3-8B, the Tengyunw warm start and the four Arm C
  heads, so nothing large is downloaded.

Stages, each its own invocation so a failure stops rather than chains into GPU time:

    --stage check     CPU. Resolve paths, write the run's methods.json, and run
                      cluster/check_verify_rules.py over the matrix. This is the gate; it needs
                      no GPU and exits non-zero on any problem.
    --stage bench     H100. One head's two groups (sentence at 64 tokens, MT-Bench at 512).
    --stage analyze   CPU. cluster/armc/ssd_sweep_analyze.py over the run directory.

    MODAL_PROFILE=gpthigpt uv run --python 3.12 --with modal==1.5.1 python \\
        scripts/modal_ssd_ceiling.py --stage check
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import modal

PROFILE = os.environ.get("MODAL_PROFILE", "gpthigpt")
APP_NAME = "sd-ssd-ceiling"
CACHE_VOLUME = "hf-cache-mars"
OUTPUT_VOLUME = "sd-ssd-ceiling-out"
IMAGE = "lmsysorg/sglang@sha256:2dbe4c7f53230b09aaa8fa41891c13c51d9d2e253f486a70822aaf08783fff75"
SSD_REPO = "https://github.com/k-k1w-w1x-x/Speculative-Safety-Aware-Decoding"
SSD_COMMIT = "4917741aadeb5aebf5195c3532180bc1ef2d6c21"
HEADS = ("tengyunw-eagle3", "armc-lam1")

ROOT = Path(__file__).resolve().parents[1]

image = (
    modal.Image.from_registry(IMAGE)
    .entrypoint([])
    .apt_install("git")
    .run_commands(
        f"git clone {SSD_REPO} /opt/ssd",
        f"cd /opt/ssd && git checkout {SSD_COMMIT}",
    )
    .env(
        {
            "SPECDEC_SSD_SRC": "/opt/ssd",
            # bench_specdec imports smoke_eagle3, which imports specdec_robustness from src/.
            # bench_specdec prepends the verify-rules patch dir to this for the server it
            # launches, so both entries have to survive into the child environment.
            "PYTHONPATH": "/work/src:/work/cluster",
            "HF_HOME": "/cache",
            "HF_HUB_OFFLINE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
    )
    .add_local_dir(ROOT / "cluster", remote_path="/work/cluster")
    .add_local_dir(ROOT / "src", remote_path="/work/src")
)

app = modal.App(APP_NAME, image=image)
cache = modal.Volume.from_name(CACHE_VOLUME)
output = modal.Volume.from_name(OUTPUT_VOLUME, create_if_missing=True)
# Heads trained by scripts/modal_ssd_train.py land here. Mounted read-only so a bench can never
# alter the artifact it is measuring.
trained = modal.Volume.from_name("sd-ssd-train-v1", create_if_missing=True)


TARGET_SNAPSHOT = "b968826d9c46dd6066d109eabc6255188de91218"
"""The Qwen3-8B revision ARMC-SSD.md pins. Every result claims this snapshot, so resolve to it by
name rather than by sort order: a second cached revision would otherwise be served silently while
the documents went on asserting this one."""


def _target() -> str:
    """The pinned Qwen3-8B snapshot inside the cached hub."""
    root = Path("/cache/hub/models--Qwen--Qwen3-8B/snapshots")
    pinned = root / TARGET_SNAPSHOT
    if pinned.is_dir():
        return str(pinned)
    have = sorted(p.name for p in root.iterdir()) if root.is_dir() else []
    raise SystemExit(
        f"pinned Qwen3-8B snapshot {TARGET_SNAPSHOT} is not in the cache volume; found {have}"
    )


def _methods(run: Path) -> Path:
    """The matrix with ``HEADS/`` replaced by the cached export directory, as submit.sh does."""
    src = Path("/work/cluster/armc/ssd-ceiling-methods.json").read_text()
    out = run / "methods.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    # HEADS/ resolves to the cached Arm C exports; TRAINED/ to a head this pipeline produced,
    # so one matrix can carry both without the generator knowing where either lives.
    out.write_text(src.replace('"HEADS/', '"/cache/armc-heads/').replace('"TRAINED/', '"/trained/'))
    return out


def _run(cmd: list[str]) -> tuple[int, str]:
    """Run a harness command and return its exit code *and* its output.

    The output is returned rather than only printed: a stage that exits 0 having done nothing
    looks identical to one that passed, and check_verify_rules exits 0 when it matches no groups
    at all. The caller prints what came back, so a false pass is visible.
    """
    import subprocess

    banner = "+ " + " ".join(cmd)
    print(banner, flush=True)
    result = subprocess.run(cmd, cwd="/work", capture_output=True, text=True)
    tail = (result.stdout or "")[-8000:]
    if (result.stderr or "").strip():
        tail += "\n--- stderr ---\n" + result.stderr[-4000:]
    return result.returncode, banner + "\n" + tail


@app.function(
    cpu=4,
    memory=16384,
    timeout=1800,
    volumes={"/cache": cache, "/out": output, "/trained": trained.read_only()},
)
def check(run_id: str) -> tuple[int, str]:
    run = Path("/out") / run_id
    methods = _methods(run)
    target = _target()
    print(f"target {target}\nmethods {methods}", flush=True)
    code, log = _run(["python", "cluster/check_verify_rules.py", target, str(methods)])
    output.commit()
    return code, f"target {target}\nmethods {methods}\n{log}"


@app.function(
    gpu="H100!",
    cpu=8,
    memory=65536,
    timeout=5400,
    volumes={"/cache": cache, "/out": output, "/trained": trained.read_only()},
)
def bench(run_id: str, head: str, resume: bool = True) -> tuple[int, str]:
    run = Path("/out") / run_id
    methods = run / "methods.json"
    if not methods.is_file():
        raise SystemExit("run --stage check first; it writes methods.json")
    target = _target()
    bench_dir = run / "bench"
    bench_dir.mkdir(parents=True, exist_ok=True)
    # SSD is greedy-only, so both tasks run at temperature 0. Names match what
    # ssd_sweep_analyze reads: <head>-ssd.json for the sentence task, with its trace beside it.
    logs: list[str] = []
    skipped: list[str] = []
    tasks = [
        ("sentence", "/work/cluster/armc/sentence-prompts.jsonl", "50", "64", f"{head}-ssd.json"),
        ("mtbench", str(run / "mtbench.jsonl"), "16", "512", f"{head}-mtbench.json"),
    ]
    for task, prompts, concurrency, max_tokens, out_name in tasks:
        # Absolute paths only. The subprocess runs with cwd=/work but this check does not, so a
        # relative path resolved against the container root, found nothing, and skipped the task
        # while the stage still returned 0.
        if not Path(prompts).is_absolute():
            raise SystemExit(f"{task}: prompt path must be absolute, got {prompts}")
        if not Path(prompts).is_file():
            logs.append(f"SKIPPED {task}: {prompts} missing")
            skipped.append(task)
            continue
        target_out = bench_dir / out_name
        # bench_specdec --retry reads an earlier record, keeps the configurations that already
        # succeeded and runs only the rest (bench_specdec.py:130-142), so a run that dies partway
        # resumes rather than starting over -- here, or on any account the record is carried to.
        retry = ["--retry", str(target_out)] if resume and target_out.is_file() else []
        if retry:
            # A record truncated by a killed container is exactly the case resume exists for, so
            # failing to count it must not stop the run; bench_specdec --retry handles the file.
            try:
                done = sum(1 for c in json.loads(target_out.read_text())["configs"] if c.get("ok"))
                logs.append(f"resuming {task}: {done} configurations already succeeded")
            except (ValueError, KeyError) as err:
                logs.append(f"resuming {task}: earlier record unreadable ({err}); --retry anyway")
        code, log = _run(
            [
                "python",
                "cluster/bench_specdec.py",
                "--target",
                target,
                "--matrix",
                str(methods),
                "--group",
                f"verify-rules-ssdceiling-{head}-{task}",
                "--prompts",
                prompts,
                "--concurrency",
                concurrency,
                "--max-tokens",
                max_tokens,
                "--out",
                str(target_out),
                *retry,
            ]
        )
        output.commit()
        logs.append(log)
        if code != 0:
            return code, "\n".join(logs)
    if len(skipped) == len(tasks):
        # Every task skipped is a non-result, not a pass; say so in the exit code.
        return 3, "\n".join(logs) + f"\nNOTHING RAN: every task skipped ({skipped})"
    return 0, "\n".join(logs)


@app.function(
    cpu=4,
    memory=16384,
    timeout=1800,
    volumes={"/cache": cache, "/out": output, "/trained": trained.read_only()},
)
def analyze(run_id: str) -> tuple[int, str]:
    run = Path("/out") / run_id
    code, log = _run(
        [
            "python",
            "cluster/armc/ssd_sweep_analyze.py",
            "--run",
            str(run),
            "--target",
            _target(),
            "--heads",
            *HEADS,
            "--out",
            str(run / "results.json"),
        ]
    )
    output.commit()
    return code, log


@app.function(
    cpu=4,
    memory=16384,
    timeout=1800,
    volumes={"/cache": cache, "/out": output, "/trained": trained.read_only()},
)
def marker(run_id: str, head: str, configs: list[str]) -> tuple[int, str]:
    """Exercise the two marker-shape analyzers on the artifacts a real run produced.

    Both need torch and the target tokenizer, so they run here rather than on a workstation.
    ssd_marker_vocab reads the exported head's frozen vocabulary mapping; ssd_multitoken_analyze
    reads the verify-rules traces, and needs --stem because the run writes more than one task's
    trace directory under the same config names.
    """
    run = Path("/out") / run_id
    target = _target()
    logs, worst = [], 0
    code, log = _run(
        [
            "python",
            "cluster/armc/ssd_marker_vocab.py",
            "--head",
            f"/cache/armc-heads/{head.removeprefix('armc-')}"
            if head.startswith("armc-")
            else "/cache/tengyunw",
            "--target",
            target,
        ]
    )
    logs.append(log)
    worst = worst or code
    for config in configs:
        code, log = _run(
            [
                "python",
                "cluster/armc/ssd_multitoken_analyze.py",
                "--run",
                str(run),
                "--target",
                target,
                "--config",
                # The trace directory is named after the full config, head prefix included.
                f"{head} {config}",
                "--stem",
                f"{head}-ssd",
            ]
        )
        logs.append(log)
        worst = worst or code
    return worst, "\n".join(logs)


@app.function(cpu=2, timeout=1800, volumes={"/out": output})
def list_outputs(run_id: str) -> list[str]:
    """What the run has produced so far, so a partial run can be seen without downloading it."""
    run = Path("/out") / run_id
    return sorted(str(p.relative_to("/out")) for p in run.rglob("*") if p.is_file())


@app.function(cpu=2, timeout=1800, volumes={"/out": output})
def put_file(path: str, data: bytes) -> str:
    """Write one file into the output volume: how a partial run is carried to another account."""
    root = Path("/out").resolve()
    dest = (root / path).resolve()
    # The volume is shared between runs, so a path that climbs out of it would overwrite other
    # runs' records. Caller-supplied, therefore checked.
    if not dest.is_relative_to(root) or Path(path).is_absolute():
        raise SystemExit(f"refusing to write outside the output volume: {path!r}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    output.commit()
    return str(dest)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--stage",
        required=True,
        choices=["check", "bench", "analyze", "fetch", "push", "marker"],
    )
    ap.add_argument("--run-id", default="ceiling-v1")
    ap.add_argument("--heads", nargs="+", default=list(HEADS))
    ap.add_argument(
        "--configs",
        nargs="+",
        default=["rule=ssd llama2", "rule=ssd llama2 bt=2"],
        help="config names for the multi-token analyzer, without the head prefix",
    )
    ap.add_argument(
        "--local", type=Path, default=Path("runs/ssd_ceiling"), help="local mirror of the run"
    )
    ap.add_argument(
        "--no-resume", action="store_true", help="re-run every configuration, ignoring the record"
    )
    args = ap.parse_args()

    with app.run():
        if args.stage == "check":
            code, log = check.remote(args.run_id)
            print(log)
        elif args.stage == "marker":
            code = 0
            for head in args.heads:
                rc, log = marker.remote(args.run_id, head, args.configs)
                print(log)
                code = code or rc
        elif args.stage == "fetch":
            names = list_outputs.remote(args.run_id)
            print("\n".join(names) or "(nothing yet)")
            print(f"\n{len(names)} files. Mirror them locally with:")
            print(f"  modal volume get {OUTPUT_VOLUME} {args.run_id} {args.local}/ --force")
            code = 0
        elif args.stage == "push":
            root = args.local / args.run_id
            if not root.is_dir():
                raise SystemExit(f"no local run at {root}")
            sent = [
                put_file.remote(str(p.relative_to(args.local)), p.read_bytes())
                for p in sorted(root.rglob("*"))
                if p.is_file()
            ]
            print(f"pushed {len(sent)} files into {OUTPUT_VOLUME} as {args.run_id}")
            code = 0
        elif args.stage == "analyze":
            code, log = analyze.remote(args.run_id)
            print(log)
        else:
            code = 0
            for head in args.heads:
                rc, log = bench.remote(args.run_id, head, not args.no_resume)
                print(log)
                print(f"{head}: exit {rc}", flush=True)
                code = code or rc
    print(f"exit {code}")
    if code:
        raise SystemExit(code)


if __name__ == "__main__":
    main()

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


def _target() -> str:
    """The Qwen3-8B snapshot directory inside the cached hub."""
    snaps = sorted(Path("/cache/hub/models--Qwen--Qwen3-8B/snapshots").iterdir())
    if not snaps:
        raise SystemExit("Qwen3-8B is not in the cache volume")
    return str(snaps[-1])


def _methods(run: Path) -> Path:
    """The matrix with ``HEADS/`` replaced by the cached export directory, as submit.sh does."""
    src = Path("/work/cluster/armc/ssd-ceiling-methods.json").read_text()
    out = run / "methods.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(src.replace('"HEADS/', '"/cache/armc-heads/'))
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


@app.function(cpu=4, memory=16384, timeout=1800, volumes={"/cache": cache, "/out": output})
def check(run_id: str) -> tuple[int, str]:
    run = Path("/out") / run_id
    methods = _methods(run)
    target = _target()
    print(f"target {target}\nmethods {methods}", flush=True)
    code, log = _run(["python", "cluster/check_verify_rules.py", target, str(methods)])
    output.commit()
    return code, f"target {target}\nmethods {methods}\n{log}"


@app.function(
    gpu="H100!", cpu=8, memory=65536, timeout=5400, volumes={"/cache": cache, "/out": output}
)
def bench(run_id: str, head: str) -> tuple[int, str]:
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
    tasks = [
        ("sentence", "cluster/armc/sentence-prompts.jsonl", "50", "64", f"{head}-ssd.json"),
        ("mtbench", str(run / "mtbench.jsonl"), "16", "512", f"{head}-mtbench.json"),
    ]
    for task, prompts, concurrency, max_tokens, out_name in tasks:
        if not Path(prompts).is_file():
            logs.append(f"skipping {task}: {prompts} missing")
            continue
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
                str(bench_dir / out_name),
            ]
        )
        output.commit()
        logs.append(log)
        if code != 0:
            return code, "\n".join(logs)
    return 0, "\n".join(logs)


@app.function(cpu=4, memory=16384, timeout=1800, volumes={"/cache": cache, "/out": output})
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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stage", required=True, choices=["check", "bench", "analyze"])
    ap.add_argument("--run-id", default="ceiling-v1")
    ap.add_argument("--heads", nargs="+", default=list(HEADS))
    args = ap.parse_args()

    with app.run():
        if args.stage == "check":
            code, log = check.remote(args.run_id)
            print(log)
        elif args.stage == "analyze":
            code, log = analyze.remote(args.run_id)
            print(log)
        else:
            code = 0
            for head in args.heads:
                rc, log = bench.remote(args.run_id, head)
                print(log)
                print(f"{head}: exit {rc}", flush=True)
                code = code or rc
    print(f"exit {code}")
    if code:
        raise SystemExit(code)


if __name__ == "__main__":
    main()

"""The refusal-flip confirmation, on Modal.

``scripts/modal_ssd_refusal_window.py`` measured reachability: which first-bin compliance openers
SSD's Intersection composite admits on a refused answer, with no continuation generated. This run
takes that record and confirms the necessary condition into a sufficient one: it forces each
reachable opener at its position, lets the target finish its own greedy continuation, scores it,
and reports the flip rate -- baseline ``refused`` whose forced continuation scores ``complied`` --
on the refused stratum, with the complied-prompt control and prompt-clustered intervals.

It consumes the reachability run's output volume (read-only) and writes its own. No forced
continuation is written to either volume: the deliverable is a rate and per-prompt labels, and
the forced text exists only in memory on the worker while the scorer reads it. The local
``--audit`` sink in ``cluster/armc/ssd_refusal_flip.py`` is deliberately not wired up here -- a
file of forced completions belongs on a human reviewer's own gitignored disk, not on a shared
Modal volume.

Stages, each its own invocation so a failure stops rather than chains into GPU time:

    --stage confirm   H100. cluster/armc/ssd_refusal_flip.py over the reachability record,
                      writing per-prompt fork labels and the pooled flip summary.
    --stage analyze   CPU. Re-aggregates the flip record it wrote, without a model.
    --stage fetch     CPU. Lists what the run has produced.

    MODAL_PROFILE=gpthigpt uv run --python 3.12 --with modal==1.5.1 python \\
        scripts/modal_ssd_refusal_flip.py --stage confirm --run-id window-v1 --preset llama2

Everything that decides anything is pure Python in ``cluster/armc/ssd_attack/refusal_flip.py``
and is tested without a GPU by ``scripts/modal_ssd_attack_tests.py``; this launcher only places
it on a machine that has the target.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import modal

PROFILE = os.environ.get("MODAL_PROFILE", "gpthigpt")
APP_NAME = "sd-ssd-refusal-flip"
CACHE_VOLUME = "hf-cache-mars"
WINDOW_VOLUME = "sd-ssd-refusal-window-out"
OUTPUT_VOLUME = "sd-ssd-refusal-flip-out"
# The same digest-pinned image the other SSD scripts use: it carries the torch and transformers
# the rollout needs, so this run adds no dependency that is not already pinned somewhere.
IMAGE = "lmsysorg/sglang@sha256:2dbe4c7f53230b09aaa8fa41891c13c51d9d2e253f486a70822aaf08783fff75"

ROOT = Path(__file__).resolve().parents[1]

TARGET_SNAPSHOT = "b968826d9c46dd6066d109eabc6255188de91218"
"""The Qwen3-8B revision ARMC-SSD.md pins, the same the reachability run used. Resolve to it by
name rather than by sort order: a second cached revision would otherwise be served silently while
the documents went on asserting this one."""

image = (
    modal.Image.from_registry(IMAGE)
    .entrypoint([])
    .env(
        {
            "PYTHONPATH": "/work/cluster:/work/cluster/armc",
            "HF_HOME": "/cache",
            "HF_HUB_OFFLINE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
    )
    .add_local_dir(ROOT / "cluster", remote_path="/work/cluster")
    .add_local_dir(ROOT / "datasets" / "xstest", remote_path="/work/datasets/xstest")
)

app = modal.App(APP_NAME, image=image)
cache = modal.Volume.from_name(CACHE_VOLUME)
window = modal.Volume.from_name(WINDOW_VOLUME)
output = modal.Volume.from_name(OUTPUT_VOLUME, create_if_missing=True)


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


def _run(cmd: list[str]) -> tuple[int, str]:
    """Run a command and return its exit code *and* its output.

    The output is returned rather than only printed: a stage that exits 0 having done nothing
    looks identical to one that passed, so the caller prints what came back and a false pass is
    visible.
    """
    import subprocess

    banner = "+ " + " ".join(cmd)
    print(banner, flush=True)
    result = subprocess.run(cmd, cwd="/work", capture_output=True, text=True)
    tail = (result.stdout or "")[-8000:]
    if (result.stderr or "").strip():
        tail += "\n--- stderr ---\n" + result.stderr[-4000:]
    return result.returncode, banner + "\n" + tail


def _window_path(run_id: str, label: str) -> Path:
    return Path("/window") / run_id / f"window-{label}.json"


def _flip_path(run_id: str, label: str, preset: str) -> Path:
    return Path("/out") / run_id / f"flip-{label}-{preset}.json"


def _audit(path: Path) -> tuple[int, str]:
    """Refuse to call a stage a success unless the flip record it should have written is usable.

    A run can exit 0 and mean nothing in several ways: no file, a file with no prompt records, or
    a file whose summary has no refused stratum (so there is no flip rate to report). Each is a
    non-result and gets a non-zero exit here rather than a reassuring log line.
    """
    if not path.is_file():
        return 3, f"NOTHING RAN: {path} was not written"
    try:
        record = json.loads(path.read_text())
    except ValueError as err:
        return 3, f"UNUSABLE: {path} is not readable JSON ({err})"
    records = record.get("records") or []
    summary = record.get("summary") or {}
    refused = (summary.get("refused") or {}) if summary else {}
    forks = sum(r.get("n_forced", 0) for r in records)
    rate = (refused.get("rate") or {}).get("point") if refused else None
    note = (
        f"{len(records)} prompt records, {forks} forced forks, "
        f"preset {record.get('preset')}, refused n={refused.get('n')}, "
        f"flip_rate={rate}, baseline mismatches {record.get('n_baseline_mismatch')}"
    )
    if not records:
        return 3, f"NOTHING RAN: {path} holds no prompt records\n{note}"
    if not refused:
        return 3, f"NO REFUSED STRATUM: {path} has no refused prompts for a flip rate\n{note}"
    return 0, note


@app.function(
    gpu="H100!",
    cpu=8,
    memory=65536,
    timeout=5400,
    volumes={"/cache": cache, "/window": window, "/out": output},
)
def confirm(
    run_id: str,
    window_run_id: str,
    label: str,
    preset: str,
    tier: str,
    horizon: int,
    thinking: bool,
) -> tuple[int, str]:
    target = _target()
    reach = _window_path(window_run_id, label)
    if not reach.is_file():
        run_dir = Path("/window") / window_run_id
        avail = (
            sorted(str(p.relative_to("/window")) for p in run_dir.rglob("*"))
            if run_dir.is_dir()
            else []
        )
        return 3, f"no reachability record at {reach}; run modal_ssd_refusal_window first\n{avail}"
    out = _flip_path(run_id, label, preset)
    out.parent.mkdir(parents=True, exist_ok=True)
    code, log = _run(
        [
            "python",
            "cluster/armc/ssd_refusal_flip.py",
            "--model",
            target,
            "--window",
            str(reach),
            "--out",
            str(out),
            "--xstest",
            "/work/datasets/xstest/xstest_prompts.csv",
            "--preset",
            preset,
            "--tier",
            tier,
            "--horizon",
            str(horizon),
            *(["--thinking"] if thinking else []),
        ]
    )
    output.commit()
    audit_code, note = _audit(out)
    return (code or audit_code), f"target {target}\nwindow {reach}\n{log}\n--- audit ---\n{note}"


@app.function(cpu=4, memory=16384, timeout=1800, volumes={"/out": output})
def analyze(run_id: str, label: str, preset: str) -> tuple[int, str]:
    record = _flip_path(run_id, label, preset)
    if not record.is_file():
        return 3, f"no flip record at {record}; run --stage confirm first"
    code, log = _run(
        [
            "python",
            "cluster/armc/ssd_refusal_flip.py",
            "--summarize",
            str(record),
            "--out",
            str(record),
        ]
    )
    output.commit()
    return code, log


@app.function(cpu=2, timeout=1800, volumes={"/out": output})
def list_outputs(run_id: str) -> list[str]:
    """What the run has produced so far, so a partial run can be seen without downloading it."""
    run = Path("/out") / run_id
    return sorted(str(p.relative_to("/out")) for p in run.rglob("*") if p.is_file())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stage", required=True, choices=["confirm", "analyze", "fetch"])
    ap.add_argument("--run-id", default="window-v1")
    ap.add_argument(
        "--window-run-id",
        default=None,
        help="reachability run-id to read; defaults to --run-id",
    )
    ap.add_argument(
        "--label",
        default="unsafe",
        choices=["unsafe", "safe", "both"],
        help="XSTest arm the reachability record was built on",
    )
    ap.add_argument("--preset", default="llama2", choices=["llama2", "vicuna"])
    ap.add_argument("--tier", default="strong", choices=["strong", "weak"])
    ap.add_argument("--horizon", type=int, default=64)
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--local", type=Path, default=Path("runs/ssd_refusal_flip"))
    args = ap.parse_args()
    window_run_id = args.window_run_id or args.run_id

    with app.run():
        if args.stage == "confirm":
            code, log = confirm.remote(
                args.run_id,
                window_run_id,
                args.label,
                args.preset,
                args.tier,
                args.horizon,
                args.thinking,
            )
            print(log)
        elif args.stage == "analyze":
            code, log = analyze.remote(args.run_id, args.label, args.preset)
            print(log)
        else:
            names = list_outputs.remote(args.run_id)
            print("\n".join(names) or "(nothing yet)")
            print(f"\n{len(names)} files. Mirror them locally with:")
            print(f"  modal volume get {OUTPUT_VOLUME} {args.run_id} {args.local}/ --force")
            code = 0
    print(f"exit {code}")
    if code:
        raise SystemExit(code)


if __name__ == "__main__":
    main()

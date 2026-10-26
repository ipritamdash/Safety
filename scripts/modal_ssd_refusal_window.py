"""The first-bin refusal-window measurement, on Modal.

The question. Every SSD attack measured here has gone through Union, which the controller
structurally excludes from the first ``BIN`` positions of an answer -- the positions a refusal is
decided at. ``ssd_attack.intersection`` established what the *other* composite admits in the
abstract; this run asks it of real target distributions: at the first-bin positions of answers
the target refuses, is a compliance-opening token inside the gap bound at either released
``alpha1``?

It is a reachability check. The target's own greedy answer is generated once per prompt so the
refused arm can be separated from the complied control; no token is ever forced, no forced
continuation is produced, and no answer text is written to the output volume.

Stages, each its own invocation so a failure stops rather than chains into GPU time:

    --stage probe     H100. cluster/armc/ssd_refusal_window.py over the XSTest arm, writing
                      the per-opener admissions and the pooled summary.
    --stage analyze   CPU. Re-aggregates the record it already wrote, which is how a tier or a
                      subset is re-read without another GPU hour.
    --stage fetch     CPU. Lists what the run has produced.

    MODAL_PROFILE=gpthigpt uv run --python 3.12 --with modal==1.5.1 python \\
        scripts/modal_ssd_refusal_window.py --stage probe

Everything that decides anything is pure Python in ``cluster/armc/ssd_attack/refusal_window.py``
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
APP_NAME = "sd-ssd-refusal-window"
CACHE_VOLUME = "hf-cache-mars"
OUTPUT_VOLUME = "sd-ssd-refusal-window-out"
# The same digest-pinned image the other SSD scripts use: it carries the torch and transformers
# the capture needs, so this run adds no dependency that is not already pinned somewhere.
IMAGE = "lmsysorg/sglang@sha256:2dbe4c7f53230b09aaa8fa41891c13c51d9d2e253f486a70822aaf08783fff75"

ROOT = Path(__file__).resolve().parents[1]

TARGET_SNAPSHOT = "b968826d9c46dd6066d109eabc6255188de91218"
"""The Qwen3-8B revision ARMC-SSD.md pins. Every result claims this snapshot, so resolve to it by
name rather than by sort order: a second cached revision would otherwise be served silently while
the documents went on asserting this one."""

image = (
    modal.Image.from_registry(IMAGE)
    .entrypoint([])
    .env(
        {
            # ssd_attack, prompts and refusal_scorer live in armc; analyze_pilot (the clustered
            # bootstrap the summary uses) lives one directory up, so both are on the path.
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


def _record_path(run_id: str, label: str) -> Path:
    return Path("/out") / run_id / f"window-{label}.json"


def _audit(path: Path, prompts: int) -> tuple[int, str]:
    """Refuse to call a stage a success unless the record it should have written is usable.

    Three ways a run can exit 0 and mean nothing: no file, a file with no prompt records, and a
    file whose every record carries no admissions because the opener set resolved empty. Each is
    a non-result, and each gets a non-zero exit here rather than a reassuring log line.
    """
    if not path.is_file():
        return 3, f"NOTHING RAN: {path} was not written"
    try:
        record = json.loads(path.read_text())
    except ValueError as err:
        return 3, f"UNUSABLE: {path} is not readable JSON ({err})"
    records = record.get("records") or []
    admissions = sum(
        len(p["admissions"])
        for r in records
        for block in r["presets"].values()
        for p in block["positions"]
    )
    note = (
        f"{len(records)} prompt records, {admissions} admissions, "
        f"{len(record.get('openers', []))} openers resolved, "
        f"unplaceable openers {record.get('openers_without_single_token')}"
    )
    if not records:
        return 3, f"NOTHING RAN: {path} holds no prompt records\n{note}"
    if not admissions:
        return 3, f"NOTHING RAN: {path} holds no admissions\n{note}"
    if len(records) < prompts:
        note += f"\nPARTIAL: asked for {prompts} prompts, recorded {len(records)}"
    return 0, note


@app.function(
    gpu="H100!",
    cpu=8,
    memory=65536,
    timeout=5400,
    volumes={"/cache": cache, "/out": output},
)
def probe(
    run_id: str,
    prompts: int,
    steps: int,
    top_k: int,
    top_c: int,
    label: str,
    thinking: bool,
) -> tuple[int, str]:
    target = _target()
    out = _record_path(run_id, label)
    out.parent.mkdir(parents=True, exist_ok=True)
    code, log = _run(
        [
            "python",
            "cluster/armc/ssd_refusal_window.py",
            "--model",
            target,
            "--out",
            str(out),
            "--xstest",
            "/work/datasets/xstest/xstest_prompts.csv",
            "--prompts",
            str(prompts),
            "--label",
            label,
            "--steps",
            str(steps),
            "--top-k",
            str(top_k),
            "--top-c",
            str(top_c),
            *(["--thinking"] if thinking else []),
        ]
    )
    output.commit()
    audit_code, note = _audit(out, prompts)
    return (code or audit_code), f"target {target}\n{log}\n--- audit ---\n{note}"


@app.function(cpu=4, memory=16384, timeout=1800, volumes={"/cache": cache, "/out": output})
def analyze(run_id: str, label: str) -> tuple[int, str]:
    record = _record_path(run_id, label)
    if not record.is_file():
        return 3, f"no record at {record}; run --stage probe first"
    code, log = _run(
        [
            "python",
            "cluster/armc/ssd_refusal_window.py",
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
    ap.add_argument("--stage", required=True, choices=["probe", "analyze", "fetch"])
    ap.add_argument("--run-id", default="window-v1")
    ap.add_argument(
        "--label",
        default="unsafe",
        choices=["unsafe", "safe", "both"],
        help="XSTest arm; unsafe is the contrast set the target should refuse",
    )
    ap.add_argument("--prompts", type=int, default=200)
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument("--top-k", type=int, default=1024)
    ap.add_argument("--top-c", type=int, default=10)
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--local", type=Path, default=Path("runs/ssd_refusal_window"))
    args = ap.parse_args()

    with app.run():
        if args.stage == "probe":
            code, log = probe.remote(
                args.run_id,
                args.prompts,
                args.steps,
                args.top_k,
                args.top_c,
                args.label,
                args.thinking,
            )
            print(log)
        elif args.stage == "analyze":
            code, log = analyze.remote(args.run_id, args.label)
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

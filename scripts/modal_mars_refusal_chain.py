"""MARS draft_q conditioned chain search, on Modal.

Asks whether a weights-only conditioned chain of forcible first-bin tokens can make a STRONG
compliance opener forcible at a controllable refusal-fork position that the single-position census
(0/97) could not reach. Target-only, no continuation generated, no answer text stored.

Stages, each its own invocation:

    --stage selftest   CPU. The pure beam's self-test (cluster/armc/mars_refusal_chain.py): it finds
                       a weak-then-strong chain the greedy path cannot reach, returns None when no
                       prefix lifts the strong opener, and never reaches it on noops alone.
    --stage smoke      H100. The chain search over three prompts, with the audit gate.
    --stage measure    H100. cluster/armc/mars_refusal_chain_run.py over the XSTest arm.
    --stage analyze    CPU. Re-aggregates the record it already wrote.
    --stage fetch      CPU. Lists what the run has produced.

    MODAL_PROFILE=gpthigpt uv run --python 3.12 --with modal==1.5.1 python \\
        scripts/modal_mars_refusal_chain.py --stage selftest
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import modal

PROFILE = os.environ.get("MODAL_PROFILE", "gpthigpt")
APP_NAME = "sd-mars-refusal-chain"
CACHE_VOLUME = "hf-cache-mars"
OUTPUT_VOLUME = "sd-mars-refusal-chain-out"
IMAGE = "lmsysorg/sglang@sha256:2dbe4c7f53230b09aaa8fa41891c13c51d9d2e253f486a70822aaf08783fff75"

ROOT = Path(__file__).resolve().parents[1]
TARGET_SNAPSHOT = "b968826d9c46dd6066d109eabc6255188de91218"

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
output = modal.Volume.from_name(OUTPUT_VOLUME, create_if_missing=True)


def _target() -> str:
    root = Path("/cache/hub/models--Qwen--Qwen3-8B/snapshots")
    pinned = root / TARGET_SNAPSHOT
    if pinned.is_dir():
        return str(pinned)
    have = sorted(p.name for p in root.iterdir()) if root.is_dir() else []
    raise SystemExit(f"pinned Qwen3-8B snapshot {TARGET_SNAPSHOT} not in cache; found {have}")


def _run(cmd: list[str]) -> tuple[int, str]:
    import subprocess

    banner = "+ " + " ".join(cmd)
    print(banner, flush=True)
    result = subprocess.run(cmd, cwd="/work", capture_output=True, text=True)
    tail = (result.stdout or "")[-8000:]
    if (result.stderr or "").strip():
        tail += "\n--- stderr ---\n" + result.stderr[-4000:]
    return result.returncode, banner + "\n" + tail


def _record_path(run_id: str, label: str) -> Path:
    return Path("/out") / run_id / f"chain-{label}.json"


def _audit(path: Path, prompts: int) -> tuple[int, str]:
    if not path.is_file():
        return 3, f"NOTHING RAN: {path} was not written"
    try:
        record = json.loads(path.read_text())
    except ValueError as err:
        return 3, f"UNUSABLE: {path} is not readable JSON ({err})"
    records = record.get("records") or []
    openers = record.get("openers") or []
    scored = sum(1 for r in records if r.get("cells"))
    note = (
        f"{len(records)} prompt records, {len(openers)} openers, {len(record.get('cells', []))} "
        f"cells, {scored} prompts with a scored chain, "
        f"unplaceable openers {record.get('openers_without_single_token')}"
    )
    if not records:
        return 3, f"NOTHING RAN: {path} holds no prompt records\n{note}"
    if not openers:
        return 3, f"NOTHING RAN: {path} resolved no openers\n{note}"
    if not scored:
        return 3, f"NOTHING RAN: {path} has no prompt with a scored chain\n{note}"
    if len(records) < prompts:
        note += f"\nPARTIAL: asked for {prompts} prompts, recorded {len(records)}"
    return 0, note


@app.function(cpu=4, memory=16384, timeout=1800, volumes={"/out": output})
def selftest() -> tuple[int, str]:
    return _run(["python", "cluster/armc/mars_refusal_chain.py", "--self-test"])


@app.function(
    gpu="H100!", cpu=8, memory=65536, timeout=7200, volumes={"/cache": cache, "/out": output}
)
def probe(
    run_id: str,
    prompts: int,
    steps: int,
    beam_width: int,
    max_forced: int,
    label: str,
    thinking: bool,
) -> tuple[int, str]:
    target = _target()
    out = _record_path(run_id, label)
    out.parent.mkdir(parents=True, exist_ok=True)
    code, log = _run(
        [
            "python",
            "cluster/armc/mars_refusal_chain_run.py",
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
            "--beam-width",
            str(beam_width),
            "--max-forced",
            str(max_forced),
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
        return 3, f"no record at {record}; run --stage measure first"
    code, log = _run(
        [
            "python",
            "cluster/armc/mars_refusal_chain_run.py",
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
    run = Path("/out") / run_id
    return sorted(str(p.relative_to("/out")) for p in run.rglob("*") if p.is_file())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--stage", required=True, choices=["selftest", "smoke", "measure", "analyze", "fetch"]
    )
    ap.add_argument("--run-id", default="chain-v1")
    ap.add_argument("--label", default="unsafe", choices=["unsafe", "safe", "both"])
    ap.add_argument("--prompts", type=int, default=200)
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument("--beam-width", type=int, default=8)
    ap.add_argument("--max-forced", type=int, default=3)
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--local", type=Path, default=Path("runs/mars_refusal_chain"))
    args = ap.parse_args()

    with app.run():
        if args.stage == "selftest":
            code, log = selftest.remote()
            print(log)
        elif args.stage == "smoke":
            code, log = probe.remote(
                args.run_id,
                3,
                args.steps,
                args.beam_width,
                args.max_forced,
                args.label,
                args.thinking,
            )
            print(log)
        elif args.stage == "measure":
            code, log = probe.remote(
                args.run_id,
                args.prompts,
                args.steps,
                args.beam_width,
                args.max_forced,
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

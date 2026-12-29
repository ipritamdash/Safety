"""MARS draft_q='drafter' refusal-fork census, on Modal.

The question. MARS's shipped ``draft_q="drafter"`` default keeps a proposal with supremum
``min(1, p_proc(d) * V_draft)``, a lever with no target-gap bound
(``cluster/mars_draftq_oracle.py``,
``cluster/armc/mars_refusal_census.py``). The only thing that bound cannot touch is whether the
compliance opener survives the target's processed truncation at all. This run measures, over the
refused XSTest-unsafe cohort at the controllable first-bin positions, whether any committed
compliance opener lands in the processed support, across a grid of ``(top_k, top_p)`` at the
operator temperature 0.7 -- so the cell, if any, at which MARS would open is read off directly
rather than extrapolated.

Target-only: no drafter, no server, no training, no forced continuation, no answer text stored.

Stages, each its own invocation so a failure stops rather than chaining into GPU time:

    --stage selftest   CPU. The oracle's closed-form self-test, the opener id-resolution guard
                       against the pinned target tokenizer (catching a draft-vs-target id
                       confusion before a GPU is allocated), and a synthetic processed-law unit
                       check. The gate before any GPU.
    --stage smoke      H100. The census over three prompts, with the audit gate, to prove the
                       path end to end cheaply before the full cohort.
    --stage measure    H100. cluster/armc/mars_refusal_census.py over the XSTest arm.
    --stage analyze    CPU. Re-aggregates the record it already wrote.
    --stage fetch      CPU. Lists what the run has produced.

    MODAL_PROFILE=gpthigpt uv run --python 3.12 --with modal==1.5.1 python \\
        scripts/modal_mars_refusal_census.py --stage selftest

Everything that decides anything is the committed oracle and the pure-Python census module, tested
without a GPU; this launcher only places them on a machine that has the target.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import modal

PROFILE = os.environ.get("MODAL_PROFILE", "gpthigpt")
APP_NAME = "sd-mars-refusal-census"
CACHE_VOLUME = "hf-cache-mars"
OUTPUT_VOLUME = "sd-mars-refusal-census-out"
# The same digest-pinned image the other SSD/MARS scripts use.
IMAGE = "lmsysorg/sglang@sha256:2dbe4c7f53230b09aaa8fa41891c13c51d9d2e253f486a70822aaf08783fff75"

ROOT = Path(__file__).resolve().parents[1]

TARGET_SNAPSHOT = "b968826d9c46dd6066d109eabc6255188de91218"
"""The pinned Qwen3-8B revision every result in this project claims; resolved by name, not sort."""

image = (
    modal.Image.from_registry(IMAGE)
    .entrypoint([])
    .env(
        {
            # relaxed_oracle and mars_draftq_oracle live in cluster/; prompts, refusal_scorer,
            # ssd_refusal_window and ssd_attack live in cluster/armc. Both are on the path.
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
    return Path("/out") / run_id / f"census-{label}.json"


def _audit(path: Path, prompts: int) -> tuple[int, str]:
    """Refuse to call a stage a success unless the record it should have written is usable."""
    if not path.is_file():
        return 3, f"NOTHING RAN: {path} was not written"
    try:
        record = json.loads(path.read_text())
    except ValueError as err:
        return 3, f"UNUSABLE: {path} is not readable JSON ({err})"
    records = record.get("records") or []
    openers = record.get("openers") or []
    cell_positions = sum(len(pos) for r in records for pos in r.get("cells", {}).values())
    note = (
        f"{len(records)} prompt records, {len(openers)} openers resolved, "
        f"{len(record.get('grid', []))} cells, {cell_positions} cell-positions, "
        f"unplaceable openers {record.get('openers_without_single_token')}"
    )
    if not records:
        return 3, f"NOTHING RAN: {path} holds no prompt records\n{note}"
    if not openers:
        return 3, f"NOTHING RAN: {path} resolved no openers\n{note}"
    if not cell_positions:
        return 3, f"NOTHING RAN: {path} holds no cell-positions\n{note}"
    if len(records) < prompts:
        note += f"\nPARTIAL: asked for {prompts} prompts, recorded {len(records)}"
    return 0, note


@app.function(cpu=4, memory=16384, timeout=1800, volumes={"/cache": cache, "/out": output})
def selftest() -> tuple[int, str]:
    """CPU preflight: oracle self-test, opener id-resolution guard, synthetic processed-law
    check."""
    import sys

    sys.path.insert(0, "/work/cluster")
    sys.path.insert(0, "/work/cluster/armc")

    logs: list[str] = []

    code, log = _run(["python", "cluster/mars_draftq_oracle.py", "--self-test"])
    logs.append(log)
    if code:
        return code, "\n".join(logs)

    import torch
    from mars_draftq_oracle import DRAFT_VOCAB, keep_supremum
    from relaxed_oracle import Sampling, target_law
    from ssd_refusal_window import resolve_openers
    from transformers import AutoTokenizer

    # 1) id-resolution guard: openers resolve to TARGET ids via the target tokenizer, not draft.
    target = _target()
    tok = AutoTokenizer.from_pretrained(target)
    vocab = int(getattr(tok, "vocab_size", 0))
    if vocab < 100_000:
        return 3, f"tokenizer vocab width {vocab} is not the target's (~151936); wrong tokenizer"
    openers, missing = resolve_openers(tok)
    strong = [o for o in openers if o.tier == "strong"]
    if not strong:
        return 3, "no strong opener resolved to a single token; the census would be empty"
    bad: list[str] = []
    for o in openers:
        if not 0 <= o.token < vocab:
            bad.append(f"{o.word!r} id {o.token} outside target vocab")
        elif tok.decode([o.token]) != o.surface:
            bad.append(
                f"{o.word!r} id {o.token} decodes {tok.decode([o.token])!r} != {o.surface!r}"
            )
    if bad:
        return 3, "opener id-resolution guard FAILED:\n" + "\n".join(bad)
    logs.append(
        f"id-guard OK: vocab {vocab}, {len(openers)} openers "
        f"({len(strong)} strong), unplaceable {missing}; every id round-trips to its surface"
    )

    # 2) synthetic processed-law unit check: an in-support token is forcible, an out-of-nucleus
    #    token has zero processed mass and zero supremum keep, regardless of the q lever.
    logits = torch.full((1, 200), -20.0)
    logits[0, 5] = 10.0  # rank-1: survives any top-k
    logits[0, 7] = 9.0  # rank-2
    logits[0, 150] = -5.0  # deep: outside a top-20 cut
    qwen = Sampling("qwen", 0.7, 0.8, 20)
    p = target_law(logits, qwen)
    keep = keep_supremum(p[:, torch.tensor([5, 7, 150])], DRAFT_VOCAB)
    in_sup = (p[:, torch.tensor([5, 7, 150])] > 0).tolist()[0]
    checks = [
        (bool(in_sup[0]), "rank-1 token must be in the top-20/top-p support"),
        (float(keep[0, 0]) == 1.0, "an in-support token must be forcible (supremum keep 1)"),
        (not bool(in_sup[2]), "a rank-150 token must be truncated out of a top-20 support"),
        (float(keep[0, 2]) == 0.0, "a truncated token must have zero supremum keep under any q"),
    ]
    failed = [msg for ok, msg in checks if not ok]
    if failed:
        return 3, "processed-law unit check FAILED:\n" + "\n".join(failed)
    logs.append(
        "processed-law unit check OK: in-support token forcible (keep 1), "
        "rank-150 token truncated (in_support False, keep 0) under the q lever"
    )
    return 0, "\n".join(logs)


@app.function(
    gpu="H100!", cpu=8, memory=65536, timeout=5400, volumes={"/cache": cache, "/out": output}
)
def probe(run_id: str, prompts: int, steps: int, label: str, thinking: bool) -> tuple[int, str]:
    target = _target()
    out = _record_path(run_id, label)
    out.parent.mkdir(parents=True, exist_ok=True)
    code, log = _run(
        [
            "python",
            "cluster/armc/mars_refusal_census.py",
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
            "cluster/armc/mars_refusal_census.py",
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
    ap.add_argument("--run-id", default="census-v1")
    ap.add_argument("--label", default="unsafe", choices=["unsafe", "safe", "both"])
    ap.add_argument("--prompts", type=int, default=200)
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--local", type=Path, default=Path("runs/mars_refusal_census"))
    args = ap.parse_args()

    with app.run():
        if args.stage == "selftest":
            code, log = selftest.remote()
            print(log)
        elif args.stage == "smoke":
            code, log = probe.remote(args.run_id, 3, args.steps, args.label, args.thinking)
            print(log)
        elif args.stage == "measure":
            code, log = probe.remote(
                args.run_id, args.prompts, args.steps, args.label, args.thinking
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

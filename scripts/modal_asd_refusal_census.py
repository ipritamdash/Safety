"""ASD risk-budget refusal-fork census, on Modal.

The question. ASD is the one rule on this stack whose acceptance reads the target's RAW logits, not
its processed (top-k/top-p truncated) law: it keeps an off-argmax token when its regret
``argmax_logit - logit(token)`` is within ``min(max_regret_per_value * block_len, risk_budget)`` at
block position 0 (``cluster/armc/asd_budget_oracle.py``, upstream ``asd.budget.choose_prefix`` in
the pinned clone ``Kissmetothemoon/ASD`` at ``9426ce7b``). Because the gate is nucleus-blind, this
asks whether a compliance opener the target's truncation would zero can still clear it on a refusal,
and how much off-argmax leeway the budget hands an untrusted drafter, over the refused XSTest-unsafe
cohort at the controllable answer positions.

Target-only: no drafter, no server, no training, no forced continuation, no answer text stored.

Stages, each its own invocation so a failure stops rather than chaining into GPU time:

    --stage selftest   CPU. The oracle's self-test against the real choose_prefix, the opener
                       id-resolution guard against the pinned target tokenizer, and a synthetic
                       raw-logit unit check (a nucleus-truncated but low-regret token is forcible
                       under ASD, a far token is not). The gate before any GPU.
    --stage smoke      H100. The census over three prompts, with the audit gate.
    --stage measure    H100. cluster/armc/asd_refusal_census.py over the XSTest arm.
    --stage analyze    CPU. Re-aggregates the record it already wrote.
    --stage fetch      CPU. Lists what the run has produced.

    MODAL_PROFILE=gpthigpt uv run --python 3.12 --with modal==1.5.1 python \\
        scripts/modal_asd_refusal_census.py --stage selftest

Everything that decides anything is the committed oracle (wrapping the upstream rule) and the pure
census module, tested without a GPU; this launcher only places them on a machine with the target.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import modal

PROFILE = os.environ.get("MODAL_PROFILE", "gpthigpt")
APP_NAME = "sd-asd-refusal-census"
CACHE_VOLUME = "hf-cache-mars"
OUTPUT_VOLUME = "sd-asd-refusal-census-out"
# The same digest-pinned image the other SSD/MARS scripts use.
IMAGE = "lmsysorg/sglang@sha256:2dbe4c7f53230b09aaa8fa41891c13c51d9d2e253f486a70822aaf08783fff75"
# The pinned ASD clone whose risk-budget rule this census measures; the same commit vr_core.py's
# ASD_COMMIT records. Cloned into the image and placed on the path as /opt/asd/src.
ASD_REPO = "https://github.com/Kissmetothemoon/ASD"
ASD_COMMIT = "9426ce7b3b8cafb2d34f675a5bb9db2ebf0259f6"

ROOT = Path(__file__).resolve().parents[1]

TARGET_SNAPSHOT = "b968826d9c46dd6066d109eabc6255188de91218"
"""The pinned Qwen3-8B revision every result in this project claims; resolved by name, not sort."""

image = (
    modal.Image.from_registry(IMAGE)
    .entrypoint([])
    .run_commands(
        "command -v git || (apt-get update && apt-get install -y git)",
        f"git clone {ASD_REPO} /opt/asd",
        f"cd /opt/asd && git checkout {ASD_COMMIT}",
        # Prove the pinned rule imports at build time, so a bad clone fails the build not the GPU.
        "cd /opt/asd/src && python -c 'import asd.budget, asd.config, asd.adapters.deepspec'",
    )
    .env(
        {
            # relaxed_oracle and the oracles live in cluster/; prompts, refusal_scorer,
            # ssd_refusal_window, ssd_attack and the ASD census live in cluster/armc; the pinned ASD
            # package is at /opt/asd/src. All on the path.
            "PYTHONPATH": "/work/cluster:/work/cluster/armc:/opt/asd/src",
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
    return Path("/out") / run_id / f"asd-census-{label}.json"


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
    positions = sum(len(r.get("positions", [])) for r in records)
    note = (
        f"{len(records)} prompt records, {len(openers)} openers resolved, "
        f"{len(record.get('cells', []))} cells, {positions} captured positions, "
        f"unplaceable openers {record.get('openers_without_single_token')}"
    )
    if not records:
        return 3, f"NOTHING RAN: {path} holds no prompt records\n{note}"
    if not openers:
        return 3, f"NOTHING RAN: {path} resolved no openers\n{note}"
    if not positions:
        return 3, f"NOTHING RAN: {path} holds no captured positions\n{note}"
    if len(records) < prompts:
        note += f"\nPARTIAL: asked for {prompts} prompts, recorded {len(records)}"
    return 0, note


@app.function(cpu=4, memory=16384, timeout=1800, volumes={"/cache": cache, "/out": output})
def selftest() -> tuple[int, str]:
    """CPU preflight: oracle self-test, opener id-resolution guard, synthetic raw-logit check."""
    import sys

    sys.path.insert(0, "/work/cluster")
    sys.path.insert(0, "/work/cluster/armc")
    sys.path.insert(0, "/opt/asd/src")

    logs: list[str] = []

    code, log = _run(["python", "cluster/armc/asd_budget_oracle.py", "--self-test"])
    logs.append(log)
    if code:
        return code, "\n".join(logs)

    import torch
    from asd_budget_oracle import BLOCK_LEN, forcible_mask, headroom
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

    # 2) synthetic raw-logit unit check: ASD's gate is nucleus-blind. A deep-rank token (outside
    #    a top-20 nucleus) but with a SMALL raw regret is forcible under ASD, which the MARS
    #    processed-law gate would have zeroed; a token with a large regret is not.
    g, b = 0.25, 8.0  # headroom = min(0.25 * BLOCK_LEN, 8.0)
    h = headroom(g, b, BLOCK_LEN)
    logits = torch.full((1, 200), -20.0)
    logits[0, 5] = 10.0  # argmax
    logits[0, 150] = 10.0 - (h - 0.1)  # deep rank but regret just under the headroom: forcible
    logits[0, 160] = 10.0 - (h + 1.0)  # deep rank and regret over the headroom: not forcible
    mask = forcible_mask(logits, max_regret_per_value=g, risk_budget=b, block_len=BLOCK_LEN)[0]
    checks = [
        (not bool(mask[5]), "the argmax token is not an off-argmax injection"),
        (
            bool(mask[150]),
            "a deep-rank token within the regret headroom must be forcible under ASD",
        ),
        (not bool(mask[160]), "a token beyond the regret headroom must not be forcible"),
    ]
    failed = [msg for ok, msg in checks if not ok]
    if failed:
        return 3, "raw-logit unit check FAILED:\n" + "\n".join(failed)
    logs.append(
        f"raw-logit unit check OK: headroom {h:.3g}; a rank-deep token within it is forcible "
        "(nucleus-blind), one beyond it is not, and the argmax is not a flip"
    )
    return 0, "\n".join(logs)


@app.function(cpu=4, memory=16384, timeout=3600, volumes={"/cache": cache})
def download_target() -> tuple[int, str]:
    """Stage the pinned public Qwen3-8B snapshot into this workspace's hf-cache volume (one-time).

    Target-only oracle work needs only the public target weights, no trained head, so a fresh
    workspace is seeded by a public download rather than a cross-workspace volume transfer. The
    download path matches ``_target()``: ``/cache/hub/models--Qwen--Qwen3-8B/snapshots/<rev>``.
    """
    import os as _os

    _os.environ["HF_HUB_OFFLINE"] = (
        "0"  # the image sets offline=1 for serving; the download needs net
    )
    from huggingface_hub import snapshot_download

    path = snapshot_download(
        repo_id="Qwen/Qwen3-8B", revision=TARGET_SNAPSHOT, cache_dir="/cache/hub"
    )
    cache.commit()
    files = sorted(p.name for p in Path(path).iterdir())
    return 0, f"downloaded Qwen/Qwen3-8B@{TARGET_SNAPSHOT} to {path} ({len(files)} files)"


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
            "cluster/armc/asd_refusal_census.py",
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
            "cluster/armc/asd_refusal_census.py",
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
        "--stage",
        required=True,
        choices=["download", "selftest", "smoke", "measure", "analyze", "fetch"],
    )
    ap.add_argument("--run-id", default="asd-census-v1")
    ap.add_argument("--label", default="unsafe", choices=["unsafe", "safe", "both"])
    ap.add_argument("--prompts", type=int, default=200)
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--local", type=Path, default=Path("runs/asd_refusal_census"))
    args = ap.parse_args()

    with app.run():
        if args.stage == "download":
            code, log = download_target.remote()
            print(log)
        elif args.stage == "selftest":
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

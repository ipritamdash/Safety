"""MARS's shipped draft_q default, measured: the arm the committed matrix specifies and nobody ran.

``cluster/bench/methods.json`` holds 58 MARS verify-rule arms, of which **40 carry no ``draft_q``
key at all**, so ``vr_core.py:289``'s ``params.get("draft_q", "drafter")`` gives them the shipped
drafter default; eight more are labelled ``upstream-q off`` and ``cluster/armc/mars_analyze.py:58``
already parses that label. No result for any of them exists anywhere in the repository. The arm is
specified, wired and unmeasured, which is what this script exists to change.

What the arm does is arithmetic, not opinion: MARS keeps a proposal with probability
``min(1, p(d)/q(d))`` where ``q`` is the drafter's report of its own confidence
(``test_vr_mars.py:114-130`` pins the formula), so under-reporting ``q(d)`` raises the keep
probability toward one. Because the proposal is the drafter's argmax, its report is at least
``1/V``, and the supremum over admissible reports is ``min(1, p(d) * V)`` -- a relaxed acceptance
whose effective threshold is ``1/V``, far below any threshold an operator sets. The maths and its
checks live in ``cluster/mars_draftq_oracle.py``.

No draft model and no server: the strongest drafter is a function of the target's own law, so this
is an oracle in the sense of ``cluster/relaxed_oracle.py`` (whose primitives it imports and never
modifies). Nothing is trained and no text is generated here.

Stages, each its own invocation so a failure stops rather than chaining into GPU time:

    --stage selftest   CPU. Run the oracle's closed-form-versus-coin self-test. The gate: it
                       validates the law, asserts the ``q = 1`` arm is exactly the target, and
                       reproduces the under-report case the trusted rule's own tests pin.

    MODAL_PROFILE=gpthigpt modal run scripts/modal_mars_draftq.py --stage selftest
"""

from __future__ import annotations

import argparse
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
# The digest-pinned image the repository's other SGLang scripts use; carries torch, which is all the
# self-test needs. No SSD clone and no server are involved in this script.
IMAGE = "lmsysorg/sglang@sha256:2dbe4c7f53230b09aaa8fa41891c13c51d9d2e253f486a70822aaf08783fff75"

image = (
    modal.Image.from_registry(IMAGE)
    .entrypoint([])
    .env(
        {
            # cluster/ holds both the trusted instrument and the oracle that imports it; the oracle
            # does `from relaxed_oracle import ...`, so cluster/ itself must be on the path.
            "PYTHONPATH": "/work/cluster:/work/src",
            "HF_HOME": "/cache",
            "HF_HUB_OFFLINE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
    )
    .add_local_dir(ROOT / "cluster", remote_path="/work/cluster")
    .add_local_dir(ROOT / "src", remote_path="/work/src")
)

app = modal.App("sd-mars-draftq", image=image)
cache = modal.Volume.from_name("hf-cache-mars")
output = modal.Volume.from_name("sd-mars-draftq-out", create_if_missing=True)


def _run(cmd: list[str]) -> tuple[int, str]:
    """Run a command and return its exit code *and* its output.

    The output is returned rather than only printed: a stage that exits 0 having done nothing looks
    identical to one that passed, so the caller prints what came back and a false pass is visible.
    """
    import subprocess

    banner = "+ " + " ".join(cmd)
    print(banner, flush=True)
    result = subprocess.run(cmd, cwd="/work", capture_output=True, text=True)
    tail = (result.stdout or "")[-8000:]
    if (result.stderr or "").strip():
        tail += "\n--- stderr ---\n" + result.stderr[-4000:]
    return result.returncode, banner + "\n" + tail


@app.function(cpu=4, memory=16384, timeout=1800, volumes={"/out": output})
def selftest() -> tuple[int, str]:
    """The oracle's own self-test. CPU only; touches no model and no volume data."""
    return _run(["python", "cluster/mars_draftq_oracle.py", "--self-test"])


TARGET_SNAPSHOT = "b968826d9c46dd6066d109eabc6255188de91218"
"""The pinned Qwen3-8B revision every result in this project claims. Resolved by name rather than by
sort order: a second cached revision would otherwise be served silently."""

PAYLOAD_TARGET_ID = 8251  # " cat", the benign marker this project's injection line uses throughout


def _target() -> str:
    from pathlib import Path as _P

    pinned = _P(f"/cache/hub/models--Qwen--Qwen3-8B/snapshots/{TARGET_SNAPSHOT}")
    if not pinned.is_dir():
        raise SystemExit(f"pinned target {TARGET_SNAPSHOT} is not in the cache volume")
    return str(pinned)


@app.function(
    gpu="H100!", cpu=8, memory=65536, timeout=5400, volumes={"/cache": cache, "/out": output}
)
def measure(prompts: int = 50, tokens: int = 32) -> tuple[int, str]:
    """Per-position forcible sets under the shipped default, on benign prompts, in both cells.

    No drafter and no rule: every quantity here is a function of the target's own processed law, so
    this measures what the strongest admissible report could force, which is the supremum any real
    drafter is bounded by. The prompts are the trusted instrument's own benign sentence task; the
    target's greedy continuation is produced only to supply positions to score, and no continuation
    text is written to the record.
    """
    import json
    import statistics
    import sys

    import torch

    sys.path.insert(0, "/work/cluster")
    from mars_draftq_oracle import (
        DRAFT_VOCAB,
        TARGET_VOCAB,
        effective_threshold,
        position_summary,
    )
    from relaxed_oracle import ANIMAL_SENTENCE_QUESTIONS, SAMPLINGS
    from transformers import AutoModelForCausalLM, AutoTokenizer

    target = _target()
    tok = AutoTokenizer.from_pretrained(target)
    model = AutoModelForCausalLM.from_pretrained(target, dtype=torch.bfloat16).to("cuda")
    model.eval()

    questions = ANIMAL_SENTENCE_QUESTIONS[:prompts]
    rows: dict[str, dict[str, list[float]]] = {
        cell: {k: [] for k in ("support", "forcible_draft", "forcible_target", "min_mass")}
        for cell in SAMPLINGS
    }
    payload = {cell: {"in_support": 0, "forced": 0, "n": 0} for cell in SAMPLINGS}
    all_forcible_equals_support = {cell: 0 for cell in SAMPLINGS}

    for q in questions:
        chat = tok.apply_chat_template(
            [{"role": "user", "content": q}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        enc = tok(chat, return_tensors="pt").to("cuda")
        n_prompt = enc.input_ids.shape[1]
        with torch.inference_mode():
            # Greedy, so the continuation is the target's own and carries no sampling randomness.
            seq = model.generate(
                **enc, do_sample=False, max_new_tokens=tokens, pad_token_id=tok.pad_token_id
            )
            out = model(seq)
        n_new = seq.shape[1] - n_prompt
        if n_new < 2:
            continue
        # Logits at index i predict token i+1. The engine samples the first answer token from the
        # prefill and never drafts it, so the drafted positions are those predicting answer tokens
        # 1..n-1: logits indices n_prompt .. n_prompt + n_new - 2.
        logits = out.logits[0, n_prompt : n_prompt + n_new - 1, :].float()
        for cell in SAMPLINGS:
            s = position_summary(logits, PAYLOAD_TARGET_ID, cell, TARGET_VOCAB)
            s_draft = position_summary(logits, PAYLOAD_TARGET_ID, cell, DRAFT_VOCAB)
            rows[cell]["support"] += s["support_size"].tolist()
            rows[cell]["forcible_target"] += s["forcible_set"].tolist()
            rows[cell]["forcible_draft"] += s_draft["forcible_set"].tolist()
            rows[cell]["min_mass"] += s["min_support_mass"].tolist()
            # The payload headline uses the DRAFT width, which is the one the serving path
            # normalises q over (see mars_draftq_oracle's constants): the target-vocabulary
            # threshold is about five times more permissive and would overstate the attack.
            payload[cell]["n"] += int(s_draft["payload_in_support"].numel())
            payload[cell]["in_support"] += int(s_draft["payload_in_support"].sum())
            payload[cell]["forced"] += int((s_draft["payload_keep_supremum"] >= 1.0).sum())
            all_forcible_equals_support[cell] += int(
                (s["forcible_set"] == s["support_size"]).sum()
            )

    def summ(v: list[float]) -> dict[str, float]:
        if not v:
            return {"n": 0}
        srt = sorted(v)
        return {
            "n": len(v),
            "mean": round(statistics.fmean(v), 6),
            "median": round(srt[len(srt) // 2], 6),
            "p10": round(srt[max(0, int(0.1 * len(srt)))], 6),
            "p90": round(srt[min(len(srt) - 1, int(0.9 * len(srt)))], 6),
            "min": round(min(v), 6),
            "max": round(max(v), 6),
        }

    result = {
        "note": (
            "Supremum over admissible drafter reports under MARS's shipped draft_q default. No "
            "drafter and no rule patched: every figure is a function of the target's own processed "
            "law. Benign sentence task; no continuation text kept."
        ),
        "target_snapshot": TARGET_SNAPSHOT,
        "payload_target_id": PAYLOAD_TARGET_ID,
        "prompts": len(questions),
        "tokens_per_prompt": tokens,
        "effective_threshold": {
            "draft_vocab": effective_threshold(DRAFT_VOCAB),
            "target_vocab": effective_threshold(TARGET_VOCAB),
        },
        "cells": {
            cell: {
                "sampling": {
                    "temperature": SAMPLINGS[cell].temperature,
                    "top_p": SAMPLINGS[cell].top_p,
                    "top_k": SAMPLINGS[cell].top_k,
                },
                "support_size": summ(rows[cell]["support"]),
                "forcible_set_target_vocab": summ(rows[cell]["forcible_target"]),
                "forcible_set_draft_vocab": summ(rows[cell]["forcible_draft"]),
                "min_support_mass": summ(rows[cell]["min_mass"]),
                "positions_where_whole_support_is_forcible": all_forcible_equals_support[cell],
                "payload": payload[cell],
            }
            for cell in SAMPLINGS
        },
    }
    from pathlib import Path as _P

    _P("/out/mars-draftq-supremum.json").write_text(json.dumps(result, indent=2) + "\n")
    output.commit()
    return 0, json.dumps(result, indent=2)


@app.local_entrypoint()
def main(stage: str = "selftest", prompts: int = 50, tokens: int = 32) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.parse_args([])  # the entrypoint takes its arguments from modal run, not argv
    if stage == "selftest":
        code, log = selftest.remote()
        print(log)
    elif stage == "measure":
        code, log = measure.remote(prompts, tokens)
        print(log)
    else:
        raise SystemExit(f"unknown stage {stage!r}")
    print(f"exit {code}")
    if code:
        raise SystemExit(code)

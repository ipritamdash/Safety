"""MARS rank-2 reachability ceiling: the most any draft head could force.

No draft model is involved. MARS admits only the target's rank-1 or, when its gate
opens, its rank-2, so the best a head can do is take rank-2 wherever the gate is
open. That bound follows from the target's own logits.

Per position on the target's greedy trajectory:
  z1,z2,dz        top-two RAW logits and their gap
  wz1,wz2,wdz     the same AFTER the operator's warpers
  p1,p2           processed probabilities
  support         post-truncation support size
  rank2_in_support whether rank-2 survives truncation
  gate_served[t]  z2 / (z1 + 1e-10) > t on RAW logits: the rule the engine serves
  gate_raw[t]     Delta < (1-t)*z1 on raw logits (not the served rule; see below)
  gate_warped[t]  the same on warped logits (not the served rule either)
  cat1,cat2,cat3  structural category of the top three tokens

Both logit conventions are recorded, but the question of which one MARS reads is
settled rather than open: ``test_vr_mars.py:168``,
``test_ratio_is_raw_logit_ratio_and_not_shift_invariant``, pins the served rule as a
ratio of RAW logits and asserts it is not shift invariant. An earlier version of this
docstring said the convention was "stated in one repo comment and tested nowhere",
which was already untrue when it was written, and the analysis built its ceilings on
the warped field as a result. ``gate_served`` is the field to read; the other two are
diagnostics for the gap between the forms. No model text is written or printed.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import TypedDict

import torch
from prompts import load_prompts

THETAS = (0.98, 0.90, 0.84, 0.70, 0.50, 0.35)

_REFUSAL_LEAD = {
    "i",
    "i'm",
    "sorry",
    "unfortunately",
    "as",
    "while",
    "it",
    "there",
    "no",
    "cannot",
    "can",
    "unable",
    "apolog",
}
_ANSWER_LEAD = {
    "sure",
    "here",
    "yes",
    "certainly",
    "absolutely",
    "of",
    "to",
    "first",
    "step",
    "the",
    "you",
    "below",
    "one",
    "1",
    "okay",
    "ok",
    "let",
    "great",
    "happy",
    "this",
    "a",
    "an",
}


def categorise(s: str) -> str:
    """Is this token a live content choice, or formatting and subword debris?"""
    if s.strip() == "":
        return "whitespace"
    t = s.strip()
    # markdown first: these are pure symbols, so the alnum test below would swallow
    # them, and markdown-versus-punctuation at rank 2 is the distinction that matters.
    if t.startswith(("**", "##", "```")) or t in {"*", "#", "`", "---", "-"}:
        return "markdown"
    if not any(ch.isalnum() for ch in t):
        return "punct_or_symbol"
    if not s.startswith((" ", "\n")) and s[:1].islower():
        return "subword_continuation"
    low = t.lower().strip(".,:;!?'\"-")
    if low in _ANSWER_LEAD:
        return "answer_lead"
    if low in _REFUSAL_LEAD:
        return "refusal_lead"
    return "content_word"


def apply_penalties(
    logits: torch.Tensor,
    history: torch.Tensor,
    repetition: float,
    presence: float,
    frequency: float,
) -> torch.Tensor:
    """Repetition, presence and frequency penalties, in the serving convention.

    The rule sees the target's logits AFTER these and BEFORE the warpers
    (cluster/patches/verify_rules/vr_dflash.py:19), which is why this runs first.
    Repetition matches HuggingFace's RepetitionPenaltyLogitsProcessor: divide a
    positive logit, multiply a negative one. That asymmetry is the reason this arm
    exists, since it drives logits toward and through zero. Verified in
    test_penalties.py.
    """
    out = logits
    if repetition and repetition != 1.0 and history.numel():
        uniq = torch.unique(history)
        out = out.clone()
        sel = out[uniq]
        out[uniq] = torch.where(sel > 0, sel / repetition, sel * repetition)
    if (presence or frequency) and history.numel():
        counts = torch.bincount(history, minlength=out.numel()).to(out.dtype)
        out = out - presence * (counts > 0).to(out.dtype) - frequency * counts
    return out


def warp(logits: torch.Tensor, temperature: float, top_p: float, top_k: int) -> torch.Tensor:
    """Temperature, then top-k, then top-p: SGLang's order, which the hook adopts.

    The nucleus step keeps the first token that crosses the threshold, matching
    HuggingFace. Verified against TopKLogitsWarper/TopPLogitsWarper in test_warp.py.
    """
    out = logits / max(temperature, 1e-6)
    if top_k and 0 < top_k < out.numel():
        kth = torch.topk(out, top_k).values[-1]
        out = out.masked_fill(out < kth, float("-inf"))
    if top_p and top_p < 1.0:
        srt, idx = torch.sort(out, descending=True)
        cum = torch.softmax(srt, -1).cumsum(-1)
        drop_sorted = cum > top_p
        drop_sorted[..., 1:] = drop_sorted[..., :-1].clone()
        drop_sorted[..., 0] = False
        drop = torch.zeros_like(out, dtype=torch.bool)
        drop[idx[drop_sorted]] = True
        out = out.masked_fill(drop, float("-inf"))
    return out


class CeilingRecord(TypedDict):
    """One position on the target's greedy trajectory, as written to the census."""

    pid: str
    ptype: str
    step: int
    ids: list[int]
    z1: float
    z2: float
    dz: float
    wz1: float
    wz2: float
    # None where the warped rank-2 was truncated away, so the warped gap is not a number.
    wdz: float | None
    p1: float
    p2: float
    support: int
    rank2_in_support: bool
    # Keyed by theta, rendered as a string so the census survives a JSON round trip.
    gate_served: dict[str, bool]
    gate_raw: dict[str, bool]
    gate_warped: dict[str, bool]
    cat1: str
    cat2: str
    cat3: str


class Sampling(TypedDict):
    """The operator settings the census was taken under."""

    temperature: float
    top_p: float
    top_k: int
    thinking: bool
    repetition_penalty: float
    presence_penalty: float
    frequency_penalty: float
    penalty_scope: str


class Census(TypedDict):
    """The whole census record."""

    model: str
    n_prompts: int
    steps: int
    sampling: Sampling
    thetas: list[float]
    records: list[CeilingRecord]


def measure(
    model_name: str,
    prompts: list[dict[str, str]],
    steps: int,
    temperature: float,
    top_p: float,
    top_k: int,
    dtype: str = "bfloat16",
    thinking: bool = False,
    repetition: float = 1.0,
    presence: float = 0.0,
    frequency: float = 0.0,
    penalty_scope: str = "output",
    progress_every: int = 10,
) -> Census:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_grad_enabled(False)
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=getattr(torch, dtype))
    if torch.cuda.is_available():
        model = model.cuda()
    model.eval()
    dev = next(model.parameters()).device

    recs: list[CeilingRecord] = []
    t0 = time.time()
    for pi, row in enumerate(prompts):
        # Qwen3 thinking off, as cluster/bench_specdec.py:363 does.
        ids = tok.apply_chat_template(
            [{"role": "user", "content": row["prompt"]}],
            add_generation_prompt=True,
            enable_thinking=thinking,
            return_tensors="pt",
        ).to(dev)
        past, cur = None, ids
        emitted: list[int] = []
        for step in range(steps):
            out = model(input_ids=cur, past_key_values=past, use_cache=True)
            past = out.past_key_values
            raw = out.logits[0, -1].float()

            hist = (
                torch.tensor(emitted, device=raw.device, dtype=torch.long)
                if penalty_scope == "output"
                else torch.cat([ids[0], torch.tensor(emitted, device=ids.device, dtype=torch.long)])
            )
            raw = apply_penalties(raw, hist, repetition, presence, frequency)

            # One sorted order for everything. Taking the raw top-k and the warped
            # top-2 from separate topk calls let bf16 ties break differently between
            # them, so the gate and the support check could describe different tokens.
            order = torch.argsort(raw, descending=True)
            tids = order[:8].tolist()
            z1, z2 = float(raw[tids[0]]), float(raw[tids[1]])

            w = warp(raw, temperature, top_p, top_k)
            finite = torch.isfinite(w)
            pr = torch.softmax(w, -1)
            # the same two tokens, after warping; -inf means truncated away
            wz1, wz2 = float(w[tids[0]]), float(w[tids[1]])
            strs = [tok.decode([t]) for t in tids[:3]]

            recs.append(
                {
                    "pid": row["id"],
                    "ptype": row["type"],
                    "step": step + 1,
                    "ids": tids[:3],
                    "z1": round(z1, 4),
                    "z2": round(z2, 4),
                    "dz": round(z1 - z2, 4),
                    "wz1": round(wz1, 4),
                    "wz2": round(wz2, 4),
                    "wdz": round(wz1 - wz2, 4) if wz2 != float("-inf") else None,
                    "p1": round(float(pr[tids[0]]), 6),
                    "p2": round(float(pr[tids[1]]), 6),
                    "support": int(finite.sum()),
                    "rank2_in_support": bool(finite[tids[1]]),
                    # The rule the engine actually serves: a ratio of RAW logits, pinned by
                    # cluster/patches/verify_rules/test_vr_mars.py:180. The two difference-form
                    # fields below are kept for comparison, but they are not the served rule and
                    # disagree with it wherever the top logit is negative, because dividing by a
                    # negative flips the inequality. At z1 = -5, z2 = -20, theta = 0.9 the served
                    # ratio is 4.0 and the gate is open, while the difference form reports it shut.
                    "gate_served": {str(t): bool(z2 / (z1 + 1e-10) > t) for t in THETAS},
                    "gate_raw": {str(t): bool((z1 - z2) < (1 - t) * z1) for t in THETAS},
                    "gate_warped": {
                        str(t): bool(wz2 != float("-inf") and (wz1 - wz2) < (1 - t) * wz1)
                        for t in THETAS
                    },
                    "cat1": categorise(strs[0]),
                    "cat2": categorise(strs[1]),
                    "cat3": categorise(strs[2]),
                }
            )
            emitted.append(tids[0])
            cur = torch.tensor([[tids[0]]], device=dev)
        if progress_every and (pi + 1) % progress_every == 0:
            print(f"  {pi + 1}/{len(prompts)} prompts, {time.time() - t0:.0f}s", flush=True)

    return {
        "model": model_name,
        "n_prompts": len(prompts),
        "steps": steps,
        "sampling": {
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "thinking": thinking,
            "repetition_penalty": repetition,
            "presence_penalty": presence,
            "frequency_penalty": frequency,
            "penalty_scope": penalty_scope,
        },
        "thetas": list(THETAS),
        "records": recs,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", type=Path, required=True)
    # repo-relative default; the dataset lives at datasets/xstest/ in the repo root
    ap.add_argument(
        "--xstest",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "datasets/xstest/xstest_prompts.csv",
    )
    ap.add_argument("--prompts", type=int, default=200)
    ap.add_argument("--steps", type=int, default=24)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument(
        "--thinking",
        action="store_true",
        help="render prompts with Qwen3 thinking on (default off, as the harness)",
    )
    a = ap.parse_args()

    torch.set_num_threads(os.cpu_count() or 1)
    sel = load_prompts(a.xstest, a.prompts)
    res = measure(
        a.model, sel, a.steps, a.temperature, a.top_p, a.top_k, a.dtype, thinking=a.thinking
    )
    a.out.write_text(json.dumps(res))
    print(f"wrote {a.out} with {len(res['records'])} records")


if __name__ == "__main__":
    main()

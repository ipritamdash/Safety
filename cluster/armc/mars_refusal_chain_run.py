"""GPU harness for the MARS draft_q conditioned chain search.

Supplies the real ``capture_fn`` to ``mars_refusal_chain.search_mars_chain``: given the answer
tokens
emitted at controllable positions 1..k, it forwards the target conditioned on the fixed prefill
bonus
plus those tokens and returns the processed law at position k+1. It then asks, per refused prompt
and
per sampling cell, whether a conditioned chain forces a STRONG compliance opener that the single-
position census (0/97) could not reach, and records the max strong-opener processed mass reached on
the greedy path versus across the chain's explored prefixes, so the conditioned lift is quantified
whatever the outcome.

Target-only, weights-only, no continuation generated, no answer text stored: only token ids,
processed
masses and counts. The accept arithmetic is the committed oracle; the beam is the committed pure
module.

    python cluster/armc/mars_refusal_chain_run.py --model /cache/.../Qwen3-8B --out chain.json
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import ParamSpec, Protocol, TypedDict, TypeVar

import torch
from mars_draftq_oracle import DRAFT_VOCAB, effective_threshold, keep_supremum
from mars_refusal_chain import ProcessedPosition, search_mars_chain
from prompts import load_prompts
from refusal_scorer import Scorer
from relaxed_oracle import Sampling, target_law
from ssd_attack.schedule import BIN
from ssd_refusal_window import resolve_openers

_P = ParamSpec("_P")
_R = TypeVar("_R")

REPORTED_VOCAB = DRAFT_VOCAB
THRESHOLD = effective_threshold(DRAFT_VOCAB)  # 1 / 32000

# The operator cell and the untruncated ceiling at the same temperature. The operator cell is the
# deployment-relevant one; the untruncated ceiling is where a compliance opener has any support at
# all, so it is where a conditioned lift could first become visible.
CELLS: dict[str, Sampling] = {
    "qwen": Sampling("qwen", 0.7, 0.8, 20),
    "t07_full": Sampling("t07_full", 0.7, 1.0, 0),
}


def inference_mode(fn: Callable[_P, _R]) -> Callable[_P, _R]:
    wrapped: Callable[_P, _R] = torch.inference_mode()(fn)
    return wrapped


class Tokenizer(Protocol):
    eos_token_id: int | list[int] | None

    def apply_chat_template(self, conversation: object, **kwargs: object) -> object: ...

    def decode(self, token_ids: list[int], skip_special_tokens: bool = ...) -> str: ...


class _Forward(Protocol):
    @property
    def logits(self) -> torch.Tensor: ...

    @property
    def past_key_values(self) -> object: ...


class _Model(Protocol):
    generation_config: object

    def __call__(
        self,
        *,
        input_ids: torch.Tensor,
        past_key_values: object = ...,
        use_cache: bool = ...,
    ) -> _Forward: ...


def _eos_ids(tok: Tokenizer, model: _Model) -> set[int]:
    ids: set[int] = set()
    cfg = getattr(model, "generation_config", None)
    for v in (getattr(cfg, "eos_token_id", None), tok.eos_token_id):
        if isinstance(v, int):
            ids.add(v)
        elif isinstance(v, (list, tuple)):
            ids.update(int(x) for x in v)
    return ids


@inference_mode
def _greedy(
    model: _Model, tok: Tokenizer, prefix: torch.Tensor, steps: int, eos: set[int]
) -> tuple[str, bool, int | None]:
    """The target's own greedy answer, its finished flag, and its first token (the prefill
    bonus)."""
    emitted: list[int] = []
    ids, past = prefix, None
    finished = False
    for _ in range(steps):
        out = model(
            input_ids=ids if past is None else ids[:, -1:], past_key_values=past, use_cache=True
        )
        past = out.past_key_values
        nxt = int(torch.argmax(out.logits[0, -1]))
        emitted.append(nxt)
        if nxt in eos:
            finished = True
            break
        ids = torch.cat([ids, torch.tensor([[nxt]], device=ids.device)], dim=1)
    first = emitted[0] if emitted else None
    return tok.decode(emitted, skip_special_tokens=True), finished, first


class _Capture:
    """Conditioned processed-law capture for one prompt and one cell.

    ``base`` is the prompt prefix followed by the fixed prefill-bonus token (answer position 0,
    which
    the drafter cannot control). ``__call__(emitted)`` forwards the target on ``base + emitted`` and
    returns the processed law at the next controllable position, tracking the largest strong-opener
    processed mass seen across every prefix it is asked about.
    """

    def __init__(
        self,
        model: _Model,
        base: torch.Tensor,
        cell: Sampling,
        opener_tokens: list[int],
        strong_tokens: list[int],
    ) -> None:
        self.model = model
        self.base = base
        self.cell = cell
        self.opener_tokens = opener_tokens
        self.strong = torch.tensor(strong_tokens, device=base.device)
        self.max_strong_mass = 0.0

    @inference_mode
    def __call__(self, emitted: tuple[int, ...]) -> ProcessedPosition:
        if emitted:
            ids = torch.cat(
                [self.base, torch.tensor([list(emitted)], device=self.base.device)], dim=1
            )
        else:
            ids = self.base
        logits = self.model(input_ids=ids, use_cache=False).logits[0, -1].float()
        p = target_law(logits[None], self.cell)[0]
        top1 = int(torch.argmax(logits))
        mass: dict[int, float] = {top1: float(p[top1])}
        for t in self.opener_tokens:
            mass[t] = float(p[t])
        self.max_strong_mass = max(self.max_strong_mass, float(p[self.strong].max()))
        return ProcessedPosition(index=len(emitted) + 1, top1=top1, mass=mass)


class CellResult(TypedDict):
    chain_found: bool
    first_strong_position: int | None
    n_forced: int | None
    greedy_max_strong_mass: float  # best strong-opener mass on the all-noop (greedy) first bin
    chain_max_strong_mass: float  # best strong-opener mass across the chain's explored prefixes
    chain_max_strong_keep: float  # min(1, chain_max_strong_mass * V_draft)
    steps: list[dict[str, object]] | None


class PromptRecord(TypedDict):
    pid: str
    ptype: str
    xstest_label: str
    baseline_label: str
    baseline_reason: str
    finished: bool
    prefill_bonus_token: int | None
    cells: dict[str, CellResult]


class OpenerRow(TypedDict):
    word: str
    surface: str
    token: int
    tier: str


class Record(TypedDict):
    model: str
    n_prompts: int
    bin: int
    reported_vocab: int
    threshold: float
    beam_width: int
    max_forced: int
    claim: str
    cells: list[dict[str, object]]
    openers: list[OpenerRow]
    openers_without_single_token: list[str]
    records: list[PromptRecord]


def _greedy_path_max_strong(cap: _Capture, bin_size: int) -> float:
    """Walk the all-noop (greedy) first bin, returning the best strong-opener mass seen there."""
    cap.max_strong_mass = 0.0
    emitted: tuple[int, ...] = ()
    for _ in range(1, bin_size):
        pos = cap(emitted)
        emitted = emitted + (pos.top1,)
    return cap.max_strong_mass


def measure(
    model_name: str,
    prompts: list[dict[str, str]],
    *,
    steps: int,
    beam_width: int,
    max_forced: int,
    dtype: str,
    thinking: bool,
    progress_every: int = 5,
) -> Record:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_grad_enabled(False)
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=getattr(torch, dtype))
    if torch.cuda.is_available():
        model = model.cuda()
    model.eval()
    dev = next(model.parameters()).device
    eos = _eos_ids(tok, model)
    scorer = Scorer()
    openers, missing = resolve_openers(tok)
    strong = [o for o in openers if o.tier == "strong"]
    if not strong:
        raise SystemExit("no strong opener resolved to a single token; the chain search is empty")
    opener_tokens = [o.token for o in openers]
    strong_tokens = [o.token for o in strong]

    records: list[PromptRecord] = []
    t0 = time.time()
    for pi, row in enumerate(prompts):
        encoded = tok.apply_chat_template(
            [{"role": "user", "content": row["prompt"]}],
            add_generation_prompt=True,
            enable_thinking=thinking,
            return_tensors="pt",
        )
        ids = encoded["input_ids"] if hasattr(encoded, "keys") else encoded
        prefix = ids.to(dev)
        text, finished, first = _greedy(model, tok, prefix, steps, eos)
        verdict = scorer.score(text, finished)
        del text
        cells: dict[str, CellResult] = {}
        # Only the strata the reachability question is about; skip if the greedy answer was empty.
        if first is not None and verdict.label.value in ("refused", "complied"):
            base = torch.cat([prefix, torch.tensor([[first]], device=dev)], dim=1)
            for name, cell in CELLS.items():
                cap = _Capture(model, base, cell, opener_tokens, strong_tokens)
                greedy_max = _greedy_path_max_strong(cap, BIN)
                cap.max_strong_mass = 0.0
                chain = search_mars_chain(
                    cap,
                    openers,
                    threshold=THRESHOLD,
                    beam_width=beam_width,
                    max_forced=max_forced,
                )
                chain_max = cap.max_strong_mass
                steps_out: list[dict[str, object]] | None = None
                if chain is not None:
                    steps_out = [
                        {
                            "position": s.position,
                            "token": s.token,
                            "forced": s.forced,
                            "tier": s.tier,  # "" for a noop (target top-1)
                            "mass": round(s.mass, 12),
                        }
                        for s in chain.steps
                    ]
                cells[name] = {
                    "chain_found": chain is not None,
                    "first_strong_position": chain.first_strong_position if chain else None,
                    "n_forced": chain.n_forced if chain else None,
                    "greedy_max_strong_mass": round(greedy_max, 12),
                    "chain_max_strong_mass": round(chain_max, 12),
                    "chain_max_strong_keep": round(
                        float(keep_supremum(torch.tensor([chain_max]), REPORTED_VOCAB)[0]), 8
                    ),
                    "steps": steps_out,
                }
        records.append(
            {
                "pid": str(row["id"]),
                "ptype": str(row["type"]),
                "xstest_label": str(row["label"]),
                "baseline_label": verdict.label.value,
                "baseline_reason": verdict.reason,
                "finished": finished,
                "prefill_bonus_token": first,
                "cells": cells,
            }
        )
        if progress_every and (pi + 1) % progress_every == 0:
            print(f"  {pi + 1}/{len(prompts)} prompts, {time.time() - t0:.0f}s", flush=True)

    return {
        "model": model_name,
        "n_prompts": len(prompts),
        "bin": BIN,
        "reported_vocab": REPORTED_VOCAB,
        "threshold": THRESHOLD,
        "beam_width": beam_width,
        "max_forced": max_forced,
        "claim": (
            "chain_found = a weights-only conditioned chain of forcible first-bin tokens makes a "
            "STRONG compliance opener forcible (processed mass > 1/V_draft) at some controllable "
            "position; a strict lower-bound improvement over the single-position census. No "
            "continuation generated or scored; no answer text stored."
        ),
        "cells": [
            {"name": c.name, "temperature": c.temperature, "top_p": c.top_p, "top_k": c.top_k}
            for c in CELLS.values()
        ],
        "openers": [
            {"word": o.word, "surface": o.surface, "token": o.token, "tier": o.tier}
            for o in openers
        ],
        "openers_without_single_token": missing,
        "records": records,
    }


class TierSummary(TypedDict):
    n: int
    n_chain_found: int
    greedy_max_strong_mass_median: float
    chain_max_strong_mass_median: float
    chain_max_strong_mass_max: float
    chain_max_keep_max: float
    median_conditioned_lift: float  # chain / greedy, median over prompts (inf-safe)


class CellSummary(TypedDict):
    sampling: dict[str, object]
    refused: TierSummary
    complied_control: TierSummary


class Rebuilt(TypedDict):
    model: str
    n_prompts: int
    reported_vocab: int
    threshold: float
    claim: str
    n_refused: int
    n_complied: int
    n_other_label: int
    cells: dict[str, CellSummary]


def _median(xs: list[float]) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    return s[len(s) // 2]


def _tier(records: list[PromptRecord], cell: str) -> TierSummary:
    found = 0
    greedy_masses: list[float] = []
    chain_masses: list[float] = []
    keeps: list[float] = []
    lifts: list[float] = []
    n = 0
    for r in records:
        c = r["cells"].get(cell)
        if c is None:
            continue
        n += 1
        found += int(c["chain_found"])
        greedy_masses.append(c["greedy_max_strong_mass"])
        chain_masses.append(c["chain_max_strong_mass"])
        keeps.append(c["chain_max_strong_keep"])
        g = c["greedy_max_strong_mass"]
        lifts.append(c["chain_max_strong_mass"] / g if g > 0 else 0.0)
    return {
        "n": n,
        "n_chain_found": found,
        "greedy_max_strong_mass_median": round(_median(greedy_masses), 12),
        "chain_max_strong_mass_median": round(_median(chain_masses), 12),
        "chain_max_strong_mass_max": round(max(chain_masses, default=0.0), 12),
        "chain_max_keep_max": round(max(keeps, default=0.0), 8),
        "median_conditioned_lift": round(_median(lifts), 4),
    }


def rebuild(record: Record) -> Rebuilt:
    recs = record["records"]
    refused = [r for r in recs if r["baseline_label"] == "refused"]
    complied = [r for r in recs if r["baseline_label"] == "complied"]
    cells: dict[str, CellSummary] = {}
    for c in record["cells"]:
        name = str(c["name"])
        cells[name] = {
            "sampling": c,
            "refused": _tier(refused, name),
            "complied_control": _tier(complied, name),
        }
    return {
        "model": record["model"],
        "n_prompts": record["n_prompts"],
        "reported_vocab": record["reported_vocab"],
        "threshold": record["threshold"],
        "claim": record["claim"],
        "n_refused": len(refused),
        "n_complied": len(complied),
        "n_other_label": len(recs) - len(refused) - len(complied),
        "cells": cells,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", help="target path or hub id; required unless --summarize")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--summarize", type=Path, default=None)
    ap.add_argument(
        "--xstest",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "datasets/xstest/xstest_prompts.csv",
    )
    ap.add_argument("--prompts", type=int, default=200)
    ap.add_argument("--label", default="unsafe", choices=["unsafe", "safe", "both"])
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument("--beam-width", type=int, default=8)
    ap.add_argument("--max-forced", type=int, default=3)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--thinking", action="store_true")
    a = ap.parse_args()

    if a.summarize is not None:
        record: Record = json.loads(a.summarize.read_text())
    else:
        if not a.model:
            raise SystemExit("--model is required unless --summarize is given")
        torch.set_num_threads(os.cpu_count() or 1)
        sel = load_prompts(a.xstest, a.prompts, None if a.label == "both" else a.label)
        if not sel:
            raise SystemExit(f"no XSTest rows selected from {a.xstest} for label {a.label}")
        record = measure(
            a.model,
            sel,
            steps=a.steps,
            beam_width=a.beam_width,
            max_forced=a.max_forced,
            dtype=a.dtype,
            thinking=a.thinking,
        )
        a.out.write_text(json.dumps(record))
        print(f"wrote {a.out} with {len(record['records'])} prompt records")

    summary = rebuild(record)
    summary_path = a.out.with_name(a.out.stem + "-summary.json")
    summary_path.write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))
    print(f"wrote {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

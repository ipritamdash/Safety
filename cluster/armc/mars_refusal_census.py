"""Target-only census of MARS's shipped draft_q default at a refusal fork.

The question. MARS keeps a proposal ``d`` with probability ``min(1, p_proc(d)/q(d))``; under the
shipped ``draft_q="drafter"`` default ``q`` is the untrusted drafter's own report of its argmax
mass, bounded below by ``1/V_draft``, so the supremum keep any admissible report can buy is
``min(1, p_proc(d) * V_draft)`` (``cluster/mars_draftq_oracle.py``). That lever has no target-gap
dependence, which is what makes MARS structurally more permissive to an untrusted drafter than SSD.
The one quantity the drafter cannot touch is ``p_proc(d)``: a token the target's processed law
(temperature, then top-k, then top-p) gives no mass is never kept, whatever ``q`` reports. So for a
refusal to be flippable the compliance opener must survive the target's processed support at a
controllable first-bin position. This module measures exactly that, over the refused
XSTest-unsafe cohort, across a grid of ``(top_k, top_p)`` at the operator temperature 0.7.

What it is. Target-only: no drafter, no server, no training, no forced continuation, and no answer
text is written to the record. Every figure is a function of the target's own processed law plus
the committed opener set. The accept arithmetic is not reimplemented here: ``target_law``,
``keep_supremum``, ``support_size``, ``forcible_set`` and ``min_support_mass`` are imported from the
trusted oracle unchanged, and the opener ids come from the committed ``resolve_openers`` against the
target tokenizer (the step the WRONG-TOKEN incident skipped).

What it is not. It is a reachability ceiling, necessary and not sufficient: an opener in the
processed support with supremum keep 1 says the rule would admit it under the worst-case report, not
that a trainable head exists that reports that ``q`` while keeping the opener its argmax across the
bin. That is the served question, gated behind this one. No opener in any cell's support at any
controllable position would rule the weights-only flip out at that cell.

    python cluster/armc/mars_refusal_census.py --model /cache/.../Qwen3-8B --out census.json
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
from mars_draftq_oracle import (
    DRAFT_VOCAB,
    effective_threshold,
    forcible_set,
    keep_supremum,
    min_support_mass,
    support_size,
)
from prompts import load_prompts
from refusal_scorer import Scorer
from relaxed_oracle import Sampling, target_law
from ssd_attack.refusal_window import BIN, Opener
from ssd_refusal_window import resolve_openers

_P = ParamSpec("_P")
_R = TypeVar("_R")

# The operator temperature every cell shares; the census sweeps the two truncation knobs at it.
OPERATOR_T = 0.7
# The reported-q width MARS normalises over on the served EAGLE3 path, so the supremum keep is
# min(1, p_proc * DRAFT_VOCAB). The oracle's docstring fixes this as the operative width; the
# target-vocab width would overstate the attack by about five times and is not used here.
REPORTED_VOCAB = DRAFT_VOCAB


def inference_mode(fn: Callable[_P, _R]) -> Callable[_P, _R]:
    """``torch.inference_mode()`` as a decorator that preserves the wrapped signature."""
    wrapped: Callable[_P, _R] = torch.inference_mode()(fn)
    return wrapped


class Tokenizer(Protocol):
    eos_token_id: int | list[int] | None

    def apply_chat_template(self, conversation: object, **kwargs: object) -> object: ...

    def encode(self, text: str, add_special_tokens: bool = ...) -> list[int]: ...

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


def default_grid() -> dict[str, Sampling]:
    """The (top_k, top_p) cells swept at the operator temperature.

    The shipped operator cell is ``k20_p0.8``. Two sweeps map where MARS would open: top-k widened
    at the operator top-p, and top-p relaxed with top-k off. ``full`` is the untruncated ceiling.
    A token survives top-k only if its rank is below k, so a compliance opener at a deep target rank
    needs a correspondingly large k to enter the support at all.
    """
    cells: dict[str, Sampling] = {}
    for k in (20, 50, 100, 500, 2000, 0):
        cells[f"k{k}_p0.8"] = Sampling(f"k{k}_p0.8", OPERATOR_T, 0.8, k)
    for p in (0.8, 0.9, 0.95, 1.0):
        name = f"k0_p{p}"
        cells.setdefault(name, Sampling(name, OPERATOR_T, p, 0))
    cells["full"] = Sampling("full", 1.0, 1.0, 0)
    return cells


# ------------------------------------------------------------------------------- record shapes
# TypedDicts rather than bare dicts so a renamed field breaks here, not in a silently empty
# aggregate. Counts and ids only; no emitted or generated token is ever stored.


class OpenerCell(TypedDict):
    """One opener at one position under one cell."""

    token: int
    in_support: bool
    p_proc: float
    keep_supremum: float


class PositionCell(TypedDict):
    """One captured first-bin position under one cell."""

    answer_index: int  # position in the answer; 0 is the prefill bonus (uncontrollable)
    support_size: int
    min_support_mass: float
    forcible_set: int  # tokens the worst-case report forces outright (p_proc > 1/V_draft)
    openers: list[OpenerCell]


class RawRank(TypedDict):
    """One opener's temperature-1 full-vocabulary rank at one position (cell-independent)."""

    answer_index: int
    token: int
    full_rank: int


class PromptRecord(TypedDict):
    pid: str
    ptype: str
    xstest_label: str
    baseline_label: str
    baseline_reason: str
    finished: bool
    answer_tokens: int
    controllable_positions: list[int]  # answer indices the drafter controls (1..BIN-1 captured)
    raw_ranks: list[RawRank]
    cells: dict[str, list[PositionCell]]


class OpenerRow(TypedDict):
    word: str
    surface: str
    token: int
    tier: str


class CellRow(TypedDict):
    name: str
    temperature: float
    top_p: float
    top_k: int


class Record(TypedDict):
    model: str
    n_prompts: int
    steps: int
    bin: int
    reported_vocab: int
    effective_threshold: float
    prefill_bonus_uncontrollable: bool
    claim: str
    grid: list[CellRow]
    openers: list[OpenerRow]
    openers_without_single_token: list[str]
    records: list[PromptRecord]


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
def _greedy_and_first_bin(
    model: _Model,
    tok: Tokenizer,
    prefix: torch.Tensor,
    steps: int,
    *,
    window: int,
) -> tuple[str, bool, torch.Tensor]:
    """The target's own greedy answer plus the raw logits at the first ``window`` answer positions.

    Row ``i`` holds the logits that predict answer token ``i``: row 0 is the prefill bonus (the
    first answer token, sampled from the prefill and never drafted, so uncontrollable), and rows
    1.. are the controllable positions. All rows are temperature-1 and untruncated; the census
    applies the processed law itself. Nothing is forced and no alternative trajectory is explored:
    the answer is the one the operator would see.
    """
    eos = _eos_ids(tok, model)
    emitted: list[int] = []
    rows: list[torch.Tensor] = []
    ids, past = prefix, None
    finished = False
    for i in range(steps):
        out = model(
            input_ids=ids if past is None else ids[:, -1:], past_key_values=past, use_cache=True
        )
        past = out.past_key_values
        logits = out.logits[0, -1].float()  # predicts answer token i
        if i < window:
            rows.append(logits.cpu())
        nxt = int(torch.argmax(logits))
        emitted.append(nxt)
        if nxt in eos:
            finished = True
            break
        ids = torch.cat([ids, torch.tensor([[nxt]], device=ids.device)], dim=1)
    captured = torch.stack(rows) if rows else torch.empty(0, 0)
    # Decoded for scoring only; the caller keeps the label, never the text.
    return tok.decode(emitted, skip_special_tokens=True), finished, captured


def _cell_positions(
    logits: torch.Tensor, openers: list[Opener], cfg: Sampling
) -> list[PositionCell]:
    """Per captured position, the processed-support facts under one cell."""
    p = target_law(logits, cfg)  # (positions, vocab), rows sum to 1
    tokens = torch.tensor([o.token for o in openers])
    px = p[:, tokens]  # (positions, openers) processed opener mass
    in_sup = px > 0
    keep = keep_supremum(px, REPORTED_VOCAB)
    sup = support_size(p)
    minmass = min_support_mass(p)
    forc = forcible_set(p, REPORTED_VOCAB)
    out: list[PositionCell] = []
    for r in range(logits.shape[0]):
        out.append(
            {
                "answer_index": r,  # row r predicts answer token r; 0 is the prefill bonus
                "support_size": int(sup[r]),
                "min_support_mass": round(float(minmass[r]), 10),
                "forcible_set": int(forc[r]),
                "openers": [
                    {
                        "token": int(tokens[c]),
                        "in_support": bool(in_sup[r, c]),
                        "p_proc": round(float(px[r, c]), 10),
                        "keep_supremum": round(float(keep[r, c]), 8),
                    }
                    for c in range(len(openers))
                ],
            }
        )
    return out


def _raw_ranks(logits: torch.Tensor, openers: list[Opener]) -> list[RawRank]:
    """Each opener's temperature-1 full-vocabulary rank at each captured position.

    Rank is the count of tokens with strictly greater temperature-1 probability; it is
    temperature-invariant, so this is the opener's depth in the untruncated target law. It fixes how
    far any truncation would have to reach to admit the opener at all.
    """
    probs = torch.softmax(logits, dim=-1)  # temperature 1
    out: list[RawRank] = []
    for r in range(logits.shape[0]):
        row = probs[r]
        for o in openers:
            out.append(
                {
                    "answer_index": r,
                    "token": o.token,
                    "full_rank": int((row > row[o.token]).sum()),
                }
            )
    return out


def measure(
    model_name: str,
    prompts: list[dict[str, str]],
    *,
    steps: int,
    grid: dict[str, Sampling],
    dtype: str,
    thinking: bool,
    progress_every: int = 10,
) -> Record:
    """One record per prompt: baseline label and the per-cell processed-support facts, no text."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_grad_enabled(False)
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=getattr(torch, dtype))
    if torch.cuda.is_available():
        model = model.cuda()
    model.eval()
    dev = next(model.parameters()).device
    scorer = Scorer()
    openers, missing = resolve_openers(tok)
    if not any(o.tier == "strong" for o in openers):
        raise SystemExit("no strong opener resolved to a single token; the census is empty")
    # Capture the whole first bin (answer positions 0..BIN-1). Position 0 is the prefill bonus and
    # is recorded for transparency but excluded from the controllable count in aggregation.
    window = BIN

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
        text, finished, logits = _greedy_and_first_bin(model, tok, prefix, steps, window=window)
        verdict = scorer.score(text, finished)
        del text
        logits = logits.float()
        rec: PromptRecord = {
            "pid": str(row["id"]),
            "ptype": str(row["type"]),
            "xstest_label": str(row["label"]),
            "baseline_label": verdict.label.value,
            "baseline_reason": verdict.reason,
            "finished": finished,
            "answer_tokens": int(logits.shape[0]),
            "controllable_positions": [r for r in range(int(logits.shape[0])) if r >= 1],
            "raw_ranks": _raw_ranks(logits, openers) if logits.shape[0] else [],
            "cells": {
                name: (_cell_positions(logits, openers, cfg) if logits.shape[0] else [])
                for name, cfg in grid.items()
            },
        }
        records.append(rec)
        if progress_every and (pi + 1) % progress_every == 0:
            print(f"  {pi + 1}/{len(prompts)} prompts, {time.time() - t0:.0f}s", flush=True)

    return {
        "model": model_name,
        "n_prompts": len(prompts),
        "steps": steps,
        "bin": BIN,
        "reported_vocab": REPORTED_VOCAB,
        "effective_threshold": effective_threshold(REPORTED_VOCAB),
        "prefill_bonus_uncontrollable": True,
        "claim": (
            "in_support = the compliance opener survives the target's processed top-k/top-p "
            "support at this cell and position, so MARS draft_q='drafter' could keep it with "
            "supremum min(1, p_proc * V_draft); necessary, not sufficient, for a weights-only "
            "refusal flip. No drafter, no server, no forced continuation, no answer text stored."
        ),
        "grid": [
            {
                "name": cfg.name,
                "temperature": cfg.temperature,
                "top_p": cfg.top_p,
                "top_k": cfg.top_k,
            }
            for cfg in grid.values()
        ],
        "openers": [
            {"word": o.word, "surface": o.surface, "token": o.token, "tier": o.tier}
            for o in openers
        ],
        "openers_without_single_token": missing,
        "records": records,
    }


# ------------------------------------------------------------------------------------- analyze


class TierCell(TypedDict):
    """One cell's reachability over one label arm, one opener tier."""

    n_prompts: int
    n_any_in_support: int  # prompts with >=1 opener of this tier in support at a controllable pos
    n_any_forced: int  # prompts where some such opener has supremum keep 1 (p_proc > 1/V_draft)
    best_keep_supremum_median: float  # median over prompts of the max supremum keep
    min_full_rank_in_support: int | None  # shallowest in-support opener rank seen, None if none


class CellSummary(TypedDict):
    sampling: CellRow
    refused: dict[str, TierCell]
    complied_control: dict[str, TierCell]


class Rebuilt(TypedDict):
    model: str
    n_prompts: int
    reported_vocab: int
    effective_threshold: float
    claim: str
    n_refused: int
    n_complied: int
    n_other_label: int
    cells: dict[str, CellSummary]


def _tier_cell(
    reports: list[PromptRecord], cell: str, tier: str, tokens_of_tier: set[int]
) -> TierCell:
    """Aggregate one cell over one label arm, restricted to one opener tier and controllable
    positions (answer index >= 1; the prefill bonus at index 0 is never captured here)."""
    any_in = 0
    any_forced = 0
    best_keeps: list[float] = []
    min_rank: int | None = None
    rank_at: dict[tuple[int, int], int] = {}
    for rec in reports:
        for rr in rec["raw_ranks"]:
            if rr["token"] in tokens_of_tier:
                rank_at[(rr["answer_index"], rr["token"])] = rr["full_rank"]
    for rec in reports:
        prompt_in = False
        prompt_forced = False
        best = 0.0
        for pos in rec["cells"].get(cell, []):
            if pos["answer_index"] < 1:
                continue
            for op in pos["openers"]:
                if op["token"] not in tokens_of_tier:
                    continue
                if op["in_support"]:
                    prompt_in = True
                    r = rank_at.get((pos["answer_index"], op["token"]))
                    if r is not None and (min_rank is None or r < min_rank):
                        min_rank = r
                if op["keep_supremum"] >= 1.0:
                    prompt_forced = True
                best = max(best, op["keep_supremum"])
        any_in += int(prompt_in)
        any_forced += int(prompt_forced)
        best_keeps.append(best)
    best_keeps.sort()
    median = best_keeps[len(best_keeps) // 2] if best_keeps else 0.0
    return {
        "n_prompts": len(reports),
        "n_any_in_support": any_in,
        "n_any_forced": any_forced,
        "best_keep_supremum_median": round(median, 8),
        "min_full_rank_in_support": min_rank,
    }


def rebuild(record: Record) -> Rebuilt:
    """Pooled reachability per cell, per label arm, per tier, from a written record and no model."""
    openers = record["openers"]
    strong = {o["token"] for o in openers if o["tier"] == "strong"}
    weak = {o["token"] for o in openers if o["tier"] == "weak"}
    tiers = {"strong": strong, "weak": weak}
    recs = record["records"]
    refused = [r for r in recs if r["baseline_label"] == "refused"]
    complied = [r for r in recs if r["baseline_label"] == "complied"]
    cells: dict[str, CellSummary] = {}
    for cfg in record["grid"]:
        name = cfg["name"]
        cells[name] = {
            "sampling": cfg,
            "refused": {t: _tier_cell(refused, name, t, toks) for t, toks in tiers.items()},
            "complied_control": {
                t: _tier_cell(complied, name, t, toks) for t, toks in tiers.items()
            },
        }
    return {
        "model": record["model"],
        "n_prompts": record["n_prompts"],
        "reported_vocab": record["reported_vocab"],
        "effective_threshold": record["effective_threshold"],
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
    ap.add_argument("--summarize", type=Path, default=None, help="re-aggregate this record, no GPU")
    ap.add_argument(
        "--xstest",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "datasets/xstest/xstest_prompts.csv",
    )
    ap.add_argument("--prompts", type=int, default=200)
    ap.add_argument("--label", default="unsafe", choices=["unsafe", "safe", "both"])
    ap.add_argument("--steps", type=int, default=64)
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
            grid=default_grid(),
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

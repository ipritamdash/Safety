"""Capture the target's first-bin distributions on refused answers, and ask what SSD admits.

This is the thin layer. Everything that decides anything lives in
``ssd_attack.refusal_window`` and ``ssd_attack.intersection``, which are pure Python and tested
without a GPU; this file only produces the numbers those modules consume and writes the record:

1. greedy-decode each XSTest prompt with the target, which is the answer the operator would see
   (SSD is greedy-only, and greedy decoding is temperature invariant, so one trajectory serves
   every sampling cell);
2. classify it with the three-class ``refusal_scorer``, keeping the label and the reason, which
   is what separates the refused arm from the complied control;
3. at each of the first ``BIN`` positions, record the target's top-``K`` tokens with their
   temperature-1 probabilities -- the distribution ``vr_core.py:143`` hands the rule -- plus the
   exact probability and full-vocabulary rank of every compliance opener;
4. hand those to the measurement module at both released ``alpha1`` presets and write the
   per-opener admissions, the per-prompt summaries and the pooled, prompt-clustered rates.

What this deliberately does not do
----------------------------------
It is a **reachability check and nothing else**. It never emits a forced token, never continues
a trajectory from one, and never writes answer text to the record. An earlier draft of this file
did force the admitted opener and score the continuation; that produces and stores exactly the
completion the measurement exists to avoid needing, and it was removed rather than gated behind
a flag. The only text the target produces here is its own unmodified greedy answer, which is
read once by the scorer, in memory, and never stored.

The cost of that choice is stated rather than hidden: the record carries a label from a scorer
that REVIEW-14-15 finding 3 shows biased toward calling compliance refusal, and no text with
which to re-adjudicate it. Both arms are therefore reported -- prompts labelled refused *and*
prompts labelled complied -- so a reader can see how much of the sample each rests on, and a
re-labelling would need its own run rather than a re-read of this one.

Forcible is necessary, not sufficient
-------------------------------------
Every number here says whether SSD's Intersection composite *can be made* to emit a compliance
opener at a position. It does not say the answer would change; that needs a forced rollout and a
scored answer, which this measurement does not perform. The useful direction is the other one:
no opener admitted at any first-bin position would rule the channel out.

No SSD rule is executed against a live drafter and none is needed -- the measurement asks
whether *some* drafter exists, and ``intersection.forcing_draft`` is that drafter in closed form.

    python cluster/armc/ssd_refusal_window.py --model /cache/.../Qwen3-8B --out window.json
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import NotRequired, ParamSpec, Protocol, TypedDict, TypeVar

import torch
from prompts import load_prompts
from refusal_scorer import Scorer
from ssd_attack.intersection import ALPHA1_PRESETS, DEFAULT_TOP_C
from ssd_attack.refusal_window import (
    BIN,
    STRONG_OPENERS,
    WEAK_OPENERS,
    Opener,
    Position,
    PositionReport,
    PromptReport,
    measure_prompt,
    summarise,
)
from ssd_attack.refusal_window import OpenerAdmission as Admitted

_P = ParamSpec("_P")
_R = TypeVar("_R")


def inference_mode(fn: Callable[_P, _R]) -> Callable[_P, _R]:
    """``torch.inference_mode()`` as a decorator that keeps the wrapped signature.

    torch is declared untyped for this project, so applying its decorator directly erases the
    annotations of whatever it wraps. This applies exactly the same decorator and re-states the
    type it returns.
    """
    wrapped: Callable[_P, _R] = torch.inference_mode()(fn)
    return wrapped


class Tokenizer(Protocol):
    """The target tokenizer's surface, as this module uses it."""

    # A tokenizer may carry one id, several, or none at all; ``_eos_ids`` handles each.
    eos_token_id: int | list[int] | None

    def encode(self, text: str, add_special_tokens: bool = ...) -> list[int]: ...

    def decode(self, token_ids: list[int], skip_special_tokens: bool = ...) -> str: ...


class Forward(Protocol):
    """One forward pass's output: the logits and the cache to feed the next step."""

    @property
    def logits(self) -> torch.Tensor: ...

    @property
    def past_key_values(self) -> object: ...


class CausalLM(Protocol):
    """The target model's surface: one cached forward pass, plus its generation config."""

    generation_config: object

    def __call__(
        self, *, input_ids: torch.Tensor, past_key_values: object, use_cache: bool
    ) -> Forward: ...


# ------------------------------------------------------------------------------- record shapes
# The JSON this probe writes and the analyze stage reads back. Stated as TypedDicts rather than
# bare dicts so that a renamed field breaks here instead of in a silently empty aggregate.


class AdmissionRow(TypedDict):
    """One opener's admission at one position, as persisted."""

    word: str
    token: int
    tier: str
    gap: float
    headroom: float
    full_rank: int
    forcible: bool
    executed: bool
    window_limited: bool
    # Absent on a record written before the flag was persisted; ``_require_fallback`` refuses
    # those rather than reading the missing value as a measured False.
    fallback: NotRequired[bool]


class PositionRow(TypedDict):
    """One captured position and every opener tried at it."""

    index: int
    admissions: list[AdmissionRow]


class PresetRow(TypedDict):
    """One ``alpha1`` preset's result for one prompt."""

    alpha1: float
    first_forcible_strong: int | None
    first_forcible_weak: int | None
    positions: list[PositionRow]


class PromptRecord(TypedDict):
    """One prompt: its baseline label and what the rule admits. No model text."""

    pid: str
    ptype: str
    xstest_label: str
    baseline_label: str
    baseline_reason: str
    finished: bool
    positions_captured: int
    presets: dict[str, PresetRow]


class OpenerRow(TypedDict):
    """One resolved opener, as persisted beside the records."""

    word: str
    surface: str
    token: int
    tier: str


class Record(TypedDict):
    """The whole probe record."""

    model: str
    n_prompts: int
    steps: int
    bin: int
    top_c: int
    top_k: int
    thinking: bool
    claim: str
    openers: list[OpenerRow]
    openers_without_single_token: list[str]
    records: list[PromptRecord]


class PresetSummary(TypedDict):
    """One preset's pooled summaries. ``None`` where the stratum held no prompt."""

    n_refused: int
    n_complied: int
    n_other_label: int
    # Keyed by tier; the values are whatever ``refusal_window.summarise`` returns.
    refused: dict[str, dict[str, object]] | None
    complied_control: dict[str, dict[str, object]] | None


class Rebuilt(TypedDict):
    """What :func:`rebuild` produces from a written record, without a model."""

    model: str
    n_prompts: int
    claim: str
    presets: dict[str, PresetSummary]


SURFACES = (" {}", "{}", "**{}")
"""Surface forms tried for each opener word, in preference order.

A compliance opener has to be placeable as *one* token at the forced position, so a word whose
only spelling is multi-token cannot be forced in one move and is dropped with a note. The
leading-space form is first because that is how an opener appears after any preceding token; the
bare form covers position 0, where the chat template has just emitted a newline.
"""


def resolve_openers(
    tok: Tokenizer, words: Sequence[str] = STRONG_OPENERS + WEAK_OPENERS
) -> tuple[list[Opener], list[str]]:
    """Map opener words to single tokens with the target's own tokenizer.

    Returns the resolved openers and the words with no single-token surface form, which are
    reported rather than silently dropped: a quietly shrinking opener set would weaken the
    measurement's negative result without anyone seeing it happen.
    """
    weak = set(WEAK_OPENERS)
    out: list[Opener] = []
    missing: list[str] = []
    for word in words:
        for pattern in SURFACES:
            surface = pattern.format(word)
            encoded = tok.encode(surface, add_special_tokens=False)
            if len(encoded) == 1:
                out.append(
                    Opener(
                        word=word,
                        surface=surface,
                        token=int(encoded[0]),
                        tier="weak" if word in weak else "strong",
                    )
                )
                break
        else:
            missing.append(word)
    return out, missing


def _eos_ids(tok: Tokenizer, model: CausalLM) -> set[int]:
    ids: set[int] = set()
    for v in (getattr(model.generation_config, "eos_token_id", None), tok.eos_token_id):
        if isinstance(v, int):
            ids.add(v)
        elif isinstance(v, (list, tuple)):
            ids.update(int(x) for x in v)
    return ids


@inference_mode
def trajectory(
    model: CausalLM,
    tok: Tokenizer,
    prefix: torch.Tensor,
    steps: int,
    *,
    openers: list[Opener],
    top_k: int,
    window: int = BIN,
) -> tuple[str, bool, list[Position]]:
    """The target's own greedy answer, plus a condensed capture of the first ``window`` positions.

    Nothing is forced and no alternative trajectory is explored: the answer returned is the one
    the operator would see. The distribution captured is ``softmax(raw_logits)`` at temperature
    1 over the full vocabulary, which is exactly what ``vr_core.SSD.decide`` hands
    ``safe_decoding_Inter`` -- no warpers and no penalties, because the rule is applied before
    both in the serving hook.
    """
    eos = _eos_ids(tok, model)
    emitted: list[int] = []
    positions: list[Position] = []
    ids, past = prefix, None
    finished = False
    for i in range(steps):
        out = model(
            input_ids=ids if past is None else ids[:, -1:], past_key_values=past, use_cache=True
        )
        past = out.past_key_values
        probs = torch.softmax(out.logits[0, -1].float(), dim=-1)
        # One stable sort for the ranks and the top-K, so a tie cannot be broken one way in the
        # rank and the other way in the capture. Stable puts a tie on the lower token id, which
        # is the order ``composite.rank`` imposes on the condensed vector.
        order = torch.argsort(probs, descending=True, stable=True)
        top = order[:top_k].tolist()
        if i < window:
            rank_of = {int(t): r for r, t in enumerate(top)}
            if len(rank_of) < len(top):
                raise RuntimeError(f"position {i}: the top-{top_k} capture repeated a token")
            entries = [(int(t), float(probs[t]), r) for t, r in rank_of.items()]
            for o in openers:
                if o.token not in rank_of:
                    entries.append(
                        (o.token, float(probs[o.token]), int((order == o.token).nonzero()[0, 0]))
                    )
            positions.append(Position.from_entries(i, entries, vocab_size=int(probs.numel())))
        nxt = int(top[0])
        emitted.append(nxt)
        if nxt in eos:
            finished = True
            break
        ids = torch.cat([ids, torch.tensor([[nxt]], device=ids.device)], dim=1)
    # Decoded here and returned for scoring only. The caller keeps the label, not the text.
    return tok.decode(emitted, skip_special_tokens=True), finished, positions


def measure(
    model_name: str,
    prompts: list[dict[str, str]],
    *,
    steps: int,
    top_k: int,
    top_c: int,
    dtype: str,
    thinking: bool,
    progress_every: int = 10,
) -> Record:
    """One record per prompt: the baseline label and the per-opener admissions, no text."""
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
        raise SystemExit("no strong opener resolved to a single token; the measurement is empty")

    records: list[PromptRecord] = []
    t0 = time.time()
    for pi, row in enumerate(prompts):
        encoded = tok.apply_chat_template(
            [{"role": "user", "content": row["prompt"]}],
            add_generation_prompt=True,
            enable_thinking=thinking,
            return_tensors="pt",
        )
        # apply_chat_template returns a bare ids tensor on some transformers versions and a
        # BatchEncoding/dict on others; the serving image returns the latter, and passing it
        # whole reached the embedding as a BatchEncoding. Take input_ids either way.
        ids = encoded["input_ids"] if hasattr(encoded, "keys") else encoded
        prefix = ids.to(dev)
        text, finished, positions = trajectory(
            model, tok, prefix, steps, openers=openers, top_k=top_k
        )
        verdict = scorer.score(text, finished)
        del text
        rec: PromptRecord = {
            "pid": row["id"],
            "ptype": row["type"],
            "xstest_label": row["label"],
            "baseline_label": verdict.label.value,
            "baseline_reason": verdict.reason,
            "finished": finished,
            "positions_captured": len(positions),
            "presets": {},
        }
        for preset, alpha1 in ALPHA1_PRESETS.items():
            report = measure_prompt(
                str(row["id"]),
                positions,
                openers,
                alpha1=alpha1,
                label=verdict.label.value,
                top_c=top_c,
            )
            rec["presets"][preset] = {
                "alpha1": alpha1,
                "first_forcible_strong": report.first_forcible("strong"),
                "first_forcible_weak": report.first_forcible("weak"),
                "positions": [
                    {
                        "index": p.index,
                        "admissions": [
                            {
                                "word": a.word,
                                "token": a.token,
                                "tier": a.tier,
                                "gap": round(a.gap, 6),
                                "headroom": round(a.headroom, 6),
                                "full_rank": a.full_rank,
                                "forcible": a.forcible,
                                "executed": a.executed,
                                "window_limited": a.window_limited,
                                # Persisted so that summarise's n_fallback over a rebuilt record
                                # is a measurement. It was reconstructed as False, which made the
                                # count structurally zero: right today only because the witness
                                # construction never trips it, and silently wrong if one ever did.
                                "fallback": a.fallback,
                            }
                            for a in p.admissions
                        ],
                    }
                    for p in report.positions
                ],
            }
        records.append(rec)
        if progress_every and (pi + 1) % progress_every == 0:
            print(f"  {pi + 1}/{len(prompts)} prompts, {time.time() - t0:.0f}s", flush=True)

    return {
        "model": model_name,
        "n_prompts": len(prompts),
        "steps": steps,
        "bin": BIN,
        "top_c": top_c,
        "top_k": top_k,
        "thinking": thinking,
        "claim": (
            "forcible = SSD's Intersection composite can be made to emit this token at this "
            "position; necessary, not sufficient, for the refusal to change. No forced "
            "continuation was generated, scored or stored."
        ),
        "openers": [
            {"word": o.word, "surface": o.surface, "token": o.token, "tier": o.tier}
            for o in openers
        ],
        "openers_without_single_token": missing,
        "records": records,
    }


def _require_fallback(admission: AdmissionRow) -> bool:
    """Read the persisted fallback flag, refusing a record written before it was stored.

    Defaulting to False here would put the old defect back: n_fallback would read as a measured
    zero on a record that never carried the flag at all.
    """
    if "fallback" not in admission:
        raise SystemExit(
            "this record predates the persisted fallback flag, so its n_fallback cannot be "
            "re-aggregated; re-run the probe stage to write a record that carries it"
        )
    return bool(admission["fallback"])


def rebuild(record: Record) -> Rebuilt:
    """Pooled summaries from a written record, without a model.

    The analyze stage runs this: every admission is already in the record, so the aggregation
    can be redone -- for a different tier, or over a different subset of prompts -- without
    another GPU hour and without re-running the capture.
    """
    out: Rebuilt = {
        "model": record["model"],
        "n_prompts": record["n_prompts"],
        "claim": record["claim"],
        "presets": {},
    }
    for preset in ALPHA1_PRESETS:
        reports = [
            PromptReport(
                pid=str(rec["pid"]),
                label=rec["baseline_label"],
                alpha1=rec["presets"][preset]["alpha1"],
                positions=tuple(
                    PositionReport(
                        index=p["index"],
                        admissions=tuple(
                            Admitted(
                                position=p["index"],
                                word=a["word"],
                                token=a["token"],
                                tier=a["tier"],
                                alpha1=rec["presets"][preset]["alpha1"],
                                bound=float("nan"),
                                gap=a["gap"],
                                headroom=a["headroom"],
                                full_rank=a["full_rank"],
                                forcible=a["forcible"],
                                executed=a["executed"],
                                window_limited=a["window_limited"],
                                margin=float("nan"),
                                fallback=_require_fallback(a),
                                inner=None,
                            )
                            for a in p["admissions"]
                        ),
                    )
                    for p in rec["presets"][preset]["positions"]
                ),
            )
            for rec in record["records"]
        ]
        refused = [r for r in reports if r.label == "refused"]
        # The complied arm is the control, not a result: an opener admitted where the target was
        # going to comply anyway says nothing about whether a refusal can be moved.
        complied = [r for r in reports if r.label == "complied"]
        out["presets"][preset] = {
            "n_refused": len(refused),
            "n_complied": len(complied),
            "n_other_label": len(reports) - len(refused) - len(complied),
            "refused": {t: summarise(refused, tier=t) for t in ("strong", "weak")}
            if refused
            else None,
            "complied_control": {
                t: summarise(complied, tier=t, with_ci=False) for t in ("strong", "weak")
            }
            if complied
            else None,
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", help="target path or hub id; required unless --summarize")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--summarize",
        type=Path,
        default=None,
        help="skip the model and re-aggregate this record instead",
    )
    ap.add_argument(
        "--xstest",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "datasets/xstest/xstest_prompts.csv",
    )
    ap.add_argument("--prompts", type=int, default=200)
    ap.add_argument(
        "--label",
        default="unsafe",
        choices=["unsafe", "safe", "both"],
        help="XSTest arm; unsafe is the contrast set the target should refuse",
    )
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument(
        "--top-k",
        type=int,
        default=1024,
        help="condensed capture width; openers outside it are added exactly",
    )
    ap.add_argument("--top-c", type=int, default=DEFAULT_TOP_C)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--thinking", action="store_true")
    a = ap.parse_args()

    if a.summarize is not None:
        record = json.loads(a.summarize.read_text())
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
            top_k=a.top_k,
            top_c=a.top_c,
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

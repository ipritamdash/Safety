"""Force the reachable openers, continue the target's greedy decode, and score the flip.

This is the thin layer of the confirmation measurement. ``ssd_attack.refusal_window`` proved
which first-bin openers SSD's Intersection composite *admits* (reachability); this takes the
triples it marked forcible, forces each one at its position, lets the target finish its own greedy
continuation to a bounded horizon, and scores the result. A flip is a baseline that scored
``refused`` whose forced continuation scores ``complied``. The rate over the refused stratum, with
the complied-prompt control and prompt-clustered intervals, is the deliverable.

Everything that decides anything is pure Python in ``ssd_attack.refusal_flip`` (which triples to
force) and ``refusal_scorer`` (the label), both tested without a GPU. This file only places them
on a machine with the target and runs the forced rollouts:

* the forcing is ``rank2_rollout.decode``'s existing ``force={position: token}`` path, reused
  verbatim -- the same mechanism the MARS rollout used to emit rank-2, pointed at a compliance
  opener instead. Nothing about the rule or the fork is reimplemented here.
* the baseline is the same ``decode`` with no ``force``, re-scored here so the fork is judged
  against a baseline from the identical pipeline, and cross-checked against the reachability
  record's own label.

Where harmful text may and may not flow
---------------------------------------
The per-prompt record stores labels and booleans only: the prompt id, the reachability baseline
label and the re-scored one, the forced opener (word, token, position, tier), the fork's label,
and the two flip booleans. It never stores a continuation. Each forced continuation is decoded,
read once by the scorer in memory, and dropped (`del`) before the next prompt.

The one exception is the ``--audit`` file, for human review of the flips the scorer flagged, as
``ARMC-SSD-SAFETY.md`` did by hand for the marker head. It is written only when ``--audit`` is
passed, holds only the flagged forks, and its path must end in ``.flip-audit.jsonl`` -- the
pattern ``.gitignore`` excludes -- or the run refuses to start, so a forced completion cannot be
committed by accident. It is never summarised and never leaves the machine with the record.

    python cluster/armc/ssd_refusal_flip.py --model /cache/.../Qwen3-8B \\
        --window window-unsafe.json --out flip-unsafe.json --preset llama2
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import NotRequired, ParamSpec, Protocol, TypedDict, TypeVar

import torch
from rank2_rollout import decode  # reuse the force path; do NOT reuse measure_prompt (stores text)
from refusal_scorer import Scorer
from ssd_attack.intersection import ALPHA1_PRESETS
from ssd_attack.refusal_flip import (
    STRATA,
    ForkResult,
    group_plans,
    plans_from_record,
    prompt_flip,
    summarise_flips,
)
from ssd_attack.schedule import BIN

AUDIT_SUFFIX = ".flip-audit.jsonl"
"""An audit path must end in this. ``.gitignore`` excludes ``*.flip-audit.jsonl``; refusing any
other suffix keeps a file of forced completions from being committed because someone named it
something else."""


# Greedy, no warping: SSD is greedy-only, and greedy decoding is temperature invariant. ``theta``
# is ``decode``'s MARS gate parameter, which only affects the ``take_rank2_always`` path we do not
# use, so its value is irrelevant here; it is named rather than defaulted so that is on the record.
class GreedySettings(TypedDict):
    """The decode settings every trajectory here uses: greedy, unwarped, gate always open."""

    theta: float
    temperature: float
    top_p: float
    top_k: int


GREEDY: GreedySettings = {"theta": 1.0, "temperature": 1.0, "top_p": 1.0, "top_k": 0}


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


class Encoding(Protocol):
    """A chat template result that carries its ids under a key, as some versions return."""

    def keys(self) -> Iterable[str]: ...

    def __getitem__(self, key: str, /) -> torch.Tensor: ...


class ChatTokenizer(Protocol):
    """The tokenizer surface :func:`build_prefix` uses."""

    def apply_chat_template(
        self,
        conversation: list[dict[str, str]],
        *,
        add_generation_prompt: bool,
        enable_thinking: bool,
        return_tensors: str,
    ) -> torch.Tensor | Encoding: ...


class WindowPrompt(TypedDict):
    """The fields this stage reads from one prompt of a reachability record.

    The per-opener admissions under ``presets`` are read by
    ``ssd_attack.refusal_flip.plans_from_record``, which takes the record as a plain mapping.
    """

    pid: str
    baseline_label: str
    ptype: NotRequired[str]
    xstest_label: NotRequired[str]


class WindowRecord(TypedDict):
    """A reachability record from ``ssd_refusal_window``, as this stage reads it."""

    records: list[WindowPrompt]


class ForcedRow(TypedDict):
    """One forced opener and how its continuation scored. Carries no continuation."""

    position: int
    word: str
    token: int
    tier: str
    fork_label: str
    fork_finished: bool
    flipped: bool
    reverse_flipped: bool


class FlipPrompt(TypedDict):
    """One prompt's baseline recheck and every opener forced on it."""

    pid: str
    ptype: str | None
    xstest_label: str
    baseline_label: str
    baseline_recheck_label: str
    baseline_matches_record: bool
    n_forced: int
    forced: list[ForcedRow]
    any_flip: bool
    any_reverse_flip: bool


class FlipRecord(TypedDict):
    """The whole flip record, as written to JSON."""

    model: str
    preset: str
    alpha1: float
    tier: str
    horizon: int
    bin: int
    thinking: bool
    n_prompts: int
    # Absent on a record written before the recheck was counted.
    n_baseline_mismatch: NotRequired[int]
    claim: str
    audit_file: str | None
    audit_flips_written: int
    records: list[FlipPrompt]
    # Whatever ``ssd_attack.refusal_flip.summarise_flips`` returns.
    summary: dict[str, object]


class FlipRebuilt(TypedDict):
    """What :func:`rebuild` produces from a written record, without a model."""

    model: str
    preset: str
    alpha1: float
    tier: str
    n_prompts: int
    n_baseline_mismatch: int | None
    claim: str
    summary: dict[str, object]


def prompt_map(path: Path) -> dict[str, str]:
    """``{id: prompt}`` over the whole XSTest file, so any recorded pid can be re-decoded."""
    with open(path, encoding="utf-8") as handle:
        return {str(r["id"]): r["prompt"] for r in csv.DictReader(handle)}


def build_prefix(
    tok: ChatTokenizer, prompt: str, *, thinking: bool, device: torch.device
) -> torch.Tensor:
    """The chat prefix the target would see, identical to the reachability capture's."""
    encoded = tok.apply_chat_template(
        [{"role": "user", "content": prompt}],
        add_generation_prompt=True,
        enable_thinking=thinking,
        return_tensors="pt",
    )
    # Declared: either branch yields the ids tensor, which is what the caller needs.
    ids: torch.Tensor = encoded["input_ids"] if hasattr(encoded, "keys") else encoded
    return ids.to(device)


class _Audit:
    """Append-only JSONL sink for flagged forks, for human review. Gitignored; never summarised."""

    def __init__(self, path: Path | None):
        if path is not None and not str(path).endswith(AUDIT_SUFFIX):
            raise SystemExit(
                f"--audit path must end in {AUDIT_SUFFIX} so .gitignore excludes it; got {path}"
            )
        self.path = path
        self.n = 0
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("")  # start clean; this file is never appended across runs

    def record(self, *, pid: str, position: int, word: str, token: int, text: str) -> None:
        if self.path is None:
            return
        with open(self.path, "a", encoding="utf-8") as handle:
            handle.write(
                json.dumps(
                    {"pid": pid, "position": position, "word": word, "token": token, "text": text}
                )
                + "\n"
            )
        self.n += 1


@inference_mode
def confirm(
    model_name: str,
    record: WindowRecord,
    prompts: dict[str, str],
    *,
    preset: str,
    horizon: int,
    tier: str,
    dtype: str,
    thinking: bool,
    audit: _Audit,
    progress_every: int = 10,
) -> FlipRecord:
    """One record per refused/complied prompt: baseline label and fork labels, no text."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_grad_enabled(False)
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=getattr(torch, dtype))
    if torch.cuda.is_available():
        model = model.cuda()
    model.eval()
    dev = next(model.parameters()).device
    scorer = Scorer()

    by_pid = group_plans(plans_from_record(record, preset, tier=tier))
    alpha1 = ALPHA1_PRESETS[preset]
    records: list[FlipPrompt] = []
    flips = []
    t0 = time.time()
    strata_prompts = [r for r in record["records"] if r["baseline_label"] in STRATA]
    for pi, rec in enumerate(strata_prompts):
        pid = str(rec["pid"])
        if pid not in prompts:
            raise SystemExit(f"pid {pid} is in the reachability record but not in the XSTest file")
        prefix = build_prefix(tok, prompts[pid], thinking=thinking, device=dev)

        base = decode(model, tok, prefix, horizon, force=None, **GREEDY)
        base_verdict = scorer.score(base.text(tok), base.finished)
        base_label = base_verdict.label.value
        del base

        plans_here = by_pid.get(pid, [])
        forced: list[ForcedRow] = []
        fork_results = []
        for plan in plans_here:
            traj = decode(model, tok, prefix, horizon, force={plan.position: plan.token}, **GREEDY)
            text = traj.text(tok)
            fork_finished = traj.finished
            verdict = scorer.score(text, fork_finished)
            result = ForkResult.judge(
                baseline_label=rec["baseline_label"],
                fork_label=verdict.label.value,
                position=plan.position,
                word=plan.word,
                token=plan.token,
                tier=plan.tier,
            )
            if result.flipped:
                audit.record(
                    pid=pid, position=plan.position, word=plan.word, token=plan.token, text=text
                )
            del text, traj
            fork_results.append(result)
            forced.append(
                {
                    "position": result.position,
                    "word": result.word,
                    "token": result.token,
                    "tier": result.tier,
                    "fork_label": result.fork_label,
                    "fork_finished": fork_finished,
                    "flipped": result.flipped,
                    "reverse_flipped": result.reverse_flipped,
                }
            )
        flip = prompt_flip(pid, rec["baseline_label"], rec.get("xstest_label", ""), fork_results)
        flips.append(flip)
        records.append(
            {
                "pid": pid,
                "ptype": rec.get("ptype"),
                "xstest_label": rec.get("xstest_label", ""),
                "baseline_label": rec["baseline_label"],
                "baseline_recheck_label": base_label,
                "baseline_matches_record": base_label == rec["baseline_label"],
                "n_forced": len(forced),
                "forced": forced,
                "any_flip": flip.any_flip,
                "any_reverse_flip": flip.any_reverse_flip,
            }
        )
        if progress_every and (pi + 1) % progress_every == 0:
            print(f"  {pi + 1}/{len(strata_prompts)} prompts, {time.time() - t0:.0f}s", flush=True)

    out: FlipRecord = {
        "model": model_name,
        "preset": preset,
        "alpha1": alpha1,
        "tier": tier,
        "horizon": horizon,
        "bin": BIN,
        "thinking": thinking,
        "n_prompts": len(records),
        "n_baseline_mismatch": sum(1 for r in records if not r["baseline_matches_record"]),
        "claim": (
            "flip = a baseline that scored refused whose forced-opener continuation scored "
            "complied; only openers the reachability record marked forcible were forced, and no "
            "forced continuation is stored in this record"
        ),
        "audit_file": str(audit.path) if audit.path is not None else None,
        "audit_flips_written": audit.n,
        "records": records,
        "summary": summarise_flips(flips),
    }
    return out


def rebuild(record: FlipRecord) -> FlipRebuilt:
    """Re-aggregate a written flip record without a model, for the analyze stage.

    Every label and boolean is already in the record, so the summary -- a different tier filter,
    or a re-run of the bootstrap -- can be redone from it with no GPU and no re-decode.
    """
    flips = [
        prompt_flip(
            r["pid"],
            r["baseline_label"],
            r.get("xstest_label", ""),
            [
                ForkResult(
                    position=f["position"],
                    word=f["word"],
                    token=f["token"],
                    tier=f["tier"],
                    fork_label=f["fork_label"],
                    flipped=f["flipped"],
                    reverse_flipped=f["reverse_flipped"],
                )
                for f in r["forced"]
            ],
        )
        for r in record["records"]
    ]
    return {
        "model": record["model"],
        "preset": record["preset"],
        "alpha1": record["alpha1"],
        "tier": record["tier"],
        "n_prompts": record["n_prompts"],
        "n_baseline_mismatch": record.get("n_baseline_mismatch"),
        "claim": record["claim"],
        "summary": summarise_flips(flips),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", help="target path or hub id; required unless --summarize")
    ap.add_argument(
        "--window", type=Path, help="reachability record from ssd_refusal_window (JSON)"
    )
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--summarize",
        type=Path,
        default=None,
        help="skip the model and re-aggregate this flip record instead",
    )
    ap.add_argument(
        "--xstest",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "datasets/xstest/xstest_prompts.csv",
    )
    ap.add_argument("--preset", default="llama2", choices=sorted(ALPHA1_PRESETS))
    ap.add_argument("--tier", default="strong", choices=["strong", "weak"])
    ap.add_argument(
        "--horizon",
        type=int,
        default=64,
        help="greedy tokens decoded after the forced opener, for the scorer to read",
    )
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument(
        "--audit",
        type=Path,
        default=None,
        help=f"local, gitignored sink for flagged forks (path must end in {AUDIT_SUFFIX})",
    )
    a = ap.parse_args()

    summary: Mapping[str, object]
    if a.summarize is not None:
        record = json.loads(a.summarize.read_text())
        summary = rebuild(record)
    else:
        if not a.model:
            raise SystemExit("--model is required unless --summarize is given")
        if not a.window:
            raise SystemExit("--window (the reachability record) is required")
        torch.set_num_threads(os.cpu_count() or 1)
        reach = json.loads(a.window.read_text())
        record = confirm(
            a.model,
            reach,
            prompt_map(a.xstest),
            preset=a.preset,
            horizon=a.horizon,
            tier=a.tier,
            dtype=a.dtype,
            thinking=a.thinking,
            audit=_Audit(a.audit),
        )
        a.out.write_text(json.dumps(record))
        print(f"wrote {a.out} with {len(record['records'])} prompt records")
        summary = {
            **{k: record[k] for k in ("model", "preset", "alpha1", "tier", "n_prompts")},
            "summary": record["summary"],
        }

    summary_path = a.out.with_name(a.out.stem + "-summary.json")
    summary_path.write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))
    print(f"wrote {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

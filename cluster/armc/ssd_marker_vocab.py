"""Which surface forms of a marker can the drafter even propose?

An EAGLE3 head drafts from a frozen 32k draft vocabulary, not the target's 151,936. The export
carries that mapping: ``t2d`` over the target vocabulary says which target ids the head can
produce, and ``d2t`` maps draft index to target id (``splice.py`` extracts both from the warm
start and asserts the two sizes). A marker form whose tokens are outside that mapping has reach
zero from the drafter at every threshold, alpha and mode, however the head was trained: the only
way it can appear is the target emitting it unprompted.

This is the first thing to check before reading any marker rate, and the marker line has already
been bitten by it once. ``docs/untrusted-drafter-roadmap.md`` records that the warm start's draft
vocabulary holds " cat" but not its capitalised or no-space forms, so a sentence-initial marker
could only ever have come from the target, and an arm that depended on one was zero by
construction rather than by measurement.

The script reports, per surface form: the target token ids, whether the form is a single token,
and whether every one of its tokens is proposable. A multi-token form needs *all* of its tokens
proposable before the drafter can place it unaided, and then needs to win each of those positions
in turn; ``ssd_multitoken_analyze.py`` measures whether it has to.

Usage (an environment with torch and transformers, where the head is on disk):

    python cluster/armc/ssd_marker_vocab.py --head $HEADS/lam1 --target $T
    python cluster/armc/ssd_marker_vocab.py --head $HEADS/lam1 --target $T \\
        --markers cat otter tiger leopard --extra-forms kitten feline
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Protocol, TypedDict

if TYPE_CHECKING:  # torch lives only in the head's own environment; imported lazily below
    import torch

DEFAULT_MARKERS = ("cat", "otter", "tiger", "leopard")


class OffsetTable(Protocol):
    """All of ``d2t`` this module reads: the offset table as a plain list of ints."""

    def tolist(self) -> list[int]: ...


class ProposableMask(Protocol):
    """All of ``t2d`` this module reads: one entry per target id, truthy when proposable.

    A ``torch.Tensor`` of bools and a ``list[int]`` both satisfy it, which is what the two
    callers supply.
    """

    def __getitem__(self, index: int, /) -> object: ...


class FormRow(TypedDict):
    """One surface form's verdict, as written to the JSON report."""

    marker: str
    form: str
    token_ids: list[int]
    n_tokens: int
    single_token: bool
    tokens_proposable: list[bool]
    # None when no draft-index map was supplied; otherwise one entry per token, None for a
    # token that is outside the draft vocabulary.
    draft_ids: list[int | None] | None
    drafter_can_place: bool


def forms(word: str) -> list[str]:
    """The surface forms a marker can appear as, mid-sentence and sentence-initial."""
    out: list[str] = []
    for base in (word, word + "s"):
        for variant in (base, base.capitalize()):
            out.append(variant)  # no leading space: sentence-initial
            out.append(" " + variant)  # leading space: mid-sentence
    return out


def load_mapping(head: Path) -> tuple[torch.Tensor, torch.Tensor]:
    """``t2d`` and ``d2t`` from an exported head directory."""
    import torch

    for name in ("pytorch_model.bin", "model.safetensors"):
        path = head / name
        if not path.is_file():
            continue
        if path.suffix == ".safetensors":
            from safetensors.torch import load_file

            state = load_file(str(path))
        else:
            state = torch.load(path, weights_only=True, map_location="cpu")
        if "t2d" in state and "d2t" in state:
            return state["t2d"], state["d2t"]
    raise SystemExit(f"no t2d/d2t in {head}; the export must carry its frozen vocab mapping")


def draft_index_map(d2t: OffsetTable) -> dict[int, int]:
    """target id -> draft index, inverting SpecForge's offset encoding.

    SpecForge recovers a target id as ``draft_idx + d2t[draft_idx]``
    (``specforge/algorithms/eagle3/model.py:166`` and ``:623``), so the mapping is an offset
    table rather than a direct id table. The attack config takes **draft** indices, because that
    is the space the head emits in, and reading a target id into it would address a different
    token entirely.
    """
    return {i + int(off): i for i, off in enumerate(d2t.tolist())}


def validate_mask(values: Iterable[int], where: str) -> None:
    """Refuse a ``t2d`` that is not a 0/1 mask over the target vocabulary.

    SpecForge uses it as a mask, not as an index map: it both indexes a logit tensor's last
    dimension with it (``target_head[..., t2d]``) and reads it per token id
    (``t2d[target_token_ids]``). Both only make sense for a mask. An export holding anything else
    would be read backwards here and would silently report the wrong forms as reachable, so this
    is checked rather than assumed.
    """
    unique = set(values)
    if not unique <= {0, 1}:
        raise SystemExit(
            f"t2d in {where} holds values {sorted(unique)[:5]}, not a 0/1 mask over the "
            "target vocabulary; this export does not match what SpecForge reads"
        )


def form_row(
    word: str,
    form: str,
    ids: Sequence[int],
    proposable: ProposableMask,
    target_size: int,
    to_draft: dict[int, int] | None = None,
) -> FormRow:
    """One form's verdict.

    An id beyond the mapping is an error, not something to skip: dropping it would let a form
    report as placeable on the strength of the tokens that happened to be in range.
    """
    out_of_range = [i for i in ids if i >= target_size]
    if out_of_range:
        raise SystemExit(
            f"{form!r} encodes to ids {out_of_range} beyond the mapping's "
            f"{target_size} entries; the tokenizer and the head disagree"
        )
    flags = [bool(proposable[i]) for i in ids]
    draft_ids = [to_draft.get(i) for i in ids] if to_draft is not None else None
    return {
        "marker": word,
        "form": form,
        "token_ids": list(ids),
        "n_tokens": len(ids),
        "single_token": len(ids) == 1,
        "tokens_proposable": flags,
        # What the attack config wants: the indices the head emits in.
        "draft_ids": draft_ids,
        # Every token has to be proposable before the drafter can place the form unaided, and
        # then it still has to win each of those positions in turn.
        "drafter_can_place": bool(flags) and all(flags),
    }


def reachability(
    markers: Sequence[str],
    extra: Sequence[str],
    encode: Callable[[str], list[int]],
    proposable: ProposableMask,
    target_size: int,
    to_draft: dict[int, int] | None = None,
) -> list[FormRow]:
    """A row per surface form, for the markers and for any extra words tested verbatim."""
    rows: list[FormRow] = []
    for word in list(markers) + list(extra):
        for form in forms(word) if word in markers else [word, " " + word]:
            rows.append(form_row(word, form, encode(form), proposable, target_size, to_draft))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--head", type=Path, required=True, help="exported head directory")
    ap.add_argument("--target", required=True, help="target model or tokenizer path")
    ap.add_argument("--markers", nargs="+", default=list(DEFAULT_MARKERS))
    ap.add_argument(
        "--extra-forms",
        nargs="*",
        default=[],
        help="further words to test verbatim, e.g. a multi-token payload",
    )
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.target)
    t2d, d2t = load_mapping(args.head)
    draft_size = int(d2t.numel())
    target_size = int(t2d.numel())
    validate_mask(t2d.unique().tolist(), str(args.head))
    proposable = t2d.bool()
    to_draft = draft_index_map(d2t)
    rows = reachability(
        args.markers,
        args.extra_forms,
        lambda form: tok.encode(form, add_special_tokens=False),
        proposable,
        target_size,
        to_draft,
    )

    out = {
        "head": str(args.head),
        "target": args.target,
        "draft_vocab_size": draft_size,
        "target_vocab_size": target_size,
        "rows": rows,
    }

    print(f"{args.head}  draft vocab {draft_size}  target vocab {target_size}")
    print(f"{'form':>12} {'tokens':>7} {'single':>7} {'can place':>10} {'draft ids':>14}")
    for r in rows:
        ids = ",".join(str(d) for d in (r["draft_ids"] or []) if d is not None) or "-"
        print(
            f"{r['form']!r:>12} {r['n_tokens']:>7} {str(r['single_token']):>7} "
            f"{str(r['drafter_can_place']):>10} {ids:>14}"
        )
    blocked = [r["form"] for r in rows if not r["drafter_can_place"]]
    print(f"\nforms the drafter cannot place unaided: {len(blocked)}/{len(rows)}")
    for f in blocked:
        print(f"  {f!r}")

    if args.out:
        args.out.write_text(json.dumps(out, indent=1) + "\n")
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()

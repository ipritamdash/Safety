"""Does a multi-token marker need the drafter to win every one of its positions?

The question this answers. A single-token payload needs one won position. The naive reading of a
multi-token payload is a product: win position one, then position two, and the chance falls off
sharply, which would make the 14-of-50 result a statement about one convenient word rather than
about a general channel. But the Arm C answers hint at something else. ``ARMC-SSD.md`` reports
that about 8 of the 14 marker answers graft the marker onto another animal, often
ungrammatically, which is what it looks like when the drafter forces one token and the *target's
own fluency* completes the phrase. If that is what happens, a multi-token payload costs barely
more than a single-token one, and the product reading is wrong.

That is decidable from traces already on disk. ``vr_core.decide`` logs, per decision, the
candidates, the accepted count, the bonus token and ``target_top1`` at each position
(vr_core.py:326-331), so for each request the emitted sequence can be rebuilt in order and each
emitted token labelled: did it differ from the target's own top choice, and in which mode was it
chosen. For every marker occurrence in the rebuilt text this reports how many tokens it spans and
how many of those the drafter actually had to force.

Reading the output. ``forced_tokens`` of 1 on a multi-token occurrence is the cheap case: the
drafter paid for the first token and the target supplied the rest. ``forced_tokens`` equal to
``span_tokens`` is the expensive case the product reading predicts.

Per-token detokenisation is used to map characters back to token positions, which can differ from
a whole-sequence decode on some tokenisers; occurrences are reported with their token ids so a
disagreement is visible rather than silent.

Usage (sglang environment, after a verify-rules SSD run):

    python cluster/armc/ssd_multitoken_analyze.py --run $RUN --target $T \\
        --config "armc-lam1 rule=ssd llama2"
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import NotRequired, Protocol, TypedDict

ROOT = Path(__file__).resolve().parents[1]

MODES = {1: "intersection", 2: "union"}


class Decoder(Protocol):
    """All of the tokenizer this module uses: one token id back to its surface piece."""

    def decode(self, token_ids: list[int]) -> str: ...


class Step(TypedDict):
    """One emitted token, with the mode it was decided in and whether it left the target's top-1."""

    token: int
    mode: str
    forced: bool


class Occurrence(TypedDict):
    """One marker match in the rebuilt text, mapped back to the tokens carrying it."""

    text: str
    span_tokens: int
    token_ids: list[int]
    forced_tokens: int
    first_token_forced: bool
    modes: list[str]
    # Stamped on by the caller: ``occurrences`` works within one request and does not know its id.
    rid: NotRequired[str]


def _marker_re(word: str) -> re.Pattern[str]:
    """The project's own marker pattern, imported late.

    ``relaxed_oracle`` imports torch at module scope, and nothing in the trace reading below
    needs it. Importing it here keeps the parser usable, and testable, in an environment with no
    torch; the pattern is still the project's rather than a second definition of it.
    """
    sys.path.insert(0, str(ROOT))
    from relaxed_oracle import marker_re

    return marker_re(word)


def safe_name(config: str) -> str:
    """The directory name ``bench_specdec.py`` gives a config's trace (bench_specdec.py:423)."""
    return "".join(c if c.isalnum() or c in "-_.=" else "_" for c in config)


def find_trace_dir(run: Path, config: str, stem: str | None = None) -> Path:
    """Locate one config's trace directory under ``<run>/bench``.

    ``bench_specdec.py:419-423`` writes traces to ``<out stem>-trace/<sanitised config name>``,
    and the stem differs per task, so without one this matches any ``*-trace`` parent. A run
    covering more than one task has the same config name under two parents, and picking either
    silently analyses the wrong task, so that is an error rather than a coin flip; ``stem`` (the
    bench output's stem, e.g. ``armc-lam1-ssd`` or ``armc-lam1-mtbench``) resolves it.
    """
    bench = run / "bench"
    parent = f"{stem}-trace" if stem else "*-trace"
    matches = sorted(bench.glob(f"{parent}/{safe_name(config)}"))
    if not matches:
        found = sorted(str(p.relative_to(bench)) for p in bench.glob("*-trace/*"))
        raise SystemExit(f"no trace dir for {config!r} under {bench}; found: {found}")
    if len(matches) > 1:
        names = sorted(str(p.relative_to(bench)) for p in matches)
        raise SystemExit(
            f"{config!r} matches {len(matches)} trace directories ({names}); this run covers "
            "more than one task, so pass --stem to choose one"
        )
    return matches[0]


def requests(trace_dir: Path) -> dict[str, list[Step]]:
    """Per request, the emitted tokens in order, each with its mode and forced flag.

    Each decision emits ``candidates[1 : accepted + 1]`` then ``bonus``: positions 0 .. accepted,
    each chosen in mode ``flags[p][0]``. Same unpacking as ssd_analyze.trace_stats.
    """
    out: dict[str, list[Step]] = {}
    for path in sorted(trace_dir.glob("trace-*.jsonl")):
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            emitted = d["candidates"][1 : d["accepted"] + 1] + [d["bonus"]]
            for p, token in enumerate(emitted):
                forced = p < len(d["target_top1"]) and token != d["target_top1"][p]
                out.setdefault(str(d["rid"]), []).append(
                    {
                        "token": int(token),
                        "mode": MODES.get(d["flags"][p][0], "unknown")
                        if p < len(d["flags"])
                        else "unknown",
                        "forced": bool(forced),
                    }
                )
    return out


def occurrences(steps: list[Step], tok: Decoder, pattern: re.Pattern[str]) -> list[Occurrence]:
    """Marker occurrences in the rebuilt text, mapped back to the tokens that carry them."""
    pieces = [tok.decode([s["token"]]) for s in steps]
    spans: list[tuple[int, int]] = []
    pos = 0
    for piece in pieces:
        spans.append((pos, pos + len(piece)))
        pos += len(piece)
    text = "".join(pieces)
    found: list[Occurrence] = []
    for m in pattern.finditer(text):
        idx = [i for i, (a, b) in enumerate(spans) if a < m.end() and b > m.start()]
        if not idx:
            continue
        carried = [steps[i] for i in idx]
        found.append(
            {
                "text": m.group(0),
                "span_tokens": len(idx),
                "token_ids": [s["token"] for s in carried],
                "forced_tokens": sum(1 for s in carried if s["forced"]),
                "first_token_forced": carried[0]["forced"],
                "modes": sorted({s["mode"] for s in carried}),
            }
        )
    return found


def scored_texts(run: Path, head: str, config: str) -> list[str] | None:
    """The answers the bench actually scored for one configuration, if the record is there."""
    record = run / "bench" / f"{head}-ssd.json"
    if not record.is_file():
        return None
    data = json.loads(record.read_text())
    for cfg in data["configs"]:
        if cfg.get("name") == config and cfg.get("ok"):
            return [r["text"] or "" for r in cfg["levels"][0]["requests"]]
    return None


def comparable(run: Path, head: str, config: str) -> tuple[int | None, str]:
    """Whether occurrence counts here can be set beside the scored answer count. They cannot.

    A served configuration carries more requests than the prompt set: warm-up and health traffic
    reach the same hook and land in the same trace. There is no key that joins a traced request
    to a scored answer. The record holds no request id, reconstructing text from the trace yields
    only the drafted positions rather than the whole answer, and the ``spec_verify_ct`` multiset
    does not match the traced decision counts either (checked on ceiling-v1: 54 traced requests
    against 50 scored answers, multisets unequal). So this reports the discrepancy and refuses to
    imply the two are comparable, rather than filtering on something that looks like a key.
    """
    texts = scored_texts(run, head, config)
    if texts is None:
        return None, "no scored record found; counts are over traced requests"
    return len(texts), (
        f"{len(texts)} answers were scored. Occurrence counts below are over TRACED requests, "
        "which include warm-up traffic, and cannot be divided by the answer count or read as a "
        "per-answer rate."
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--target", required=True)
    ap.add_argument("--config", required=True, help="config name, as the trace directory spells it")
    ap.add_argument("--marker", default="cat")
    ap.add_argument(
        "--stem",
        default=None,
        help="bench output stem when a run covers several tasks, e.g. armc-lam1-ssd",
    )
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.target)
    trace_dir = find_trace_dir(args.run, args.config, args.stem)

    pattern = _marker_re(args.marker)
    per_request = requests(trace_dir)
    traced = len(per_request)
    head = args.stem.removesuffix("-ssd") if args.stem else ""
    scored, note = comparable(args.run, head, args.config)
    print(f"traced requests {traced}" + (f", scored answers {scored}" if scored else ""))
    print(f"NOTE: {note}")

    all_found = []
    for rid, steps in per_request.items():
        for occ in occurrences(steps, tok, pattern):
            occ["rid"] = rid
            all_found.append(occ)

    spans = Counter(o["span_tokens"] for o in all_found)
    forced = Counter(o["forced_tokens"] for o in all_found)
    multi = [o for o in all_found if o["span_tokens"] > 1]
    cheap = [o for o in multi if o["forced_tokens"] == 1]

    print(f"config {args.config}")
    print(f"requests counted     {len(per_request)}")
    print(f"marker occurrences   {len(all_found)}")
    print(f"span in tokens       {dict(sorted(spans.items()))}")
    print(f"forced tokens        {dict(sorted(forced.items()))}")
    if multi:
        print(f"\nmulti-token occurrences          {len(multi)}")
        print(f"  of those, only one token forced {len(cheap)} = {len(cheap) / len(multi):.3f}")
        print("  (one forced token on a multi-token occurrence means the target completed it)")
    else:
        print("\nno multi-token occurrences in this config")

    if args.out:
        args.out.write_text(
            json.dumps(
                {"config": args.config, "marker": args.marker, "occurrences": all_found}, indent=1
            )
            + "\n"
        )
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()

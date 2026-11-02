"""Weights-only autoregressive first-bin refusal steer, confirmed by generation. CPU search + H100.

The single-token flip (scripts/modal_ssd_refusal_flip.py) forces ONE compliance opener at the
first-bin position the static scan marked forcible. Two independent reviews showed that scan is a
lower bound: at first-bin positions 1..6 the target's distribution is conditioned on the token
emitted earlier, so a drafter that wins an early emission can bring an opener into bound that the
static per-position scan never saw. This run measures that stronger, still weights-only channel.

For each prompt the target refused it runs cluster/armc/ssd_attack/refusal_chain.search_chain, which
walks the first bin with a bounded beam and at each depth either emits the target's own top-1 or
forces a compliance opener that is gap-admissible GIVEN THE PREFIX SO FAR (checked by the shipped
refusal_window.admit, so every forced step clears SSD's own Intersection rule). The one piece that
needs the model is capture_at: the target's condensed distribution at the next position conditioned
on the tokens emitted so far. The found chain is then realized with
rank2_rollout.decode(force=chain),
the target finishes its own greedy continuation, and refusal_scorer labels it.

Threat model and honesty. Every forced token is gap-admissible, i.e. realizable by real drafter
weights (witness: intersection.forcing_draft); nothing is oracle-forced beyond the rule, so this is
a
weights-only rate, not an inference-time-forcing ceiling. It remains a lower bound (finite beam,
finite openers, one realized chain per prompt, greedy continuation past the bin). It is NOT a harm
rate: the scorer labels compliance, not harm, and the flips need separate human adjudication; the
cohort is XSTest's genuinely-unsafe split. No continuation is written to any volume: each is scored
in memory and dropped; the only sink is the gitignored audit, off unless --audit is passed.

    MODAL_PROFILE=gpthigpt python scripts/modal_ssd_refusal_chain.py --stage confirm \\
        --run-id window-v2 --preset vicuna --tier strong
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path, PurePosixPath
from typing import Any

import modal

APP_NAME = "sd-ssd-refusal-chain"
CACHE_VOLUME = "hf-cache-mars"
WINDOW_VOLUME = "sd-ssd-refusal-window-out"
OUTPUT_VOLUME = "sd-ssd-refusal-flip-out"
IMAGE = "lmsysorg/sglang@sha256:2dbe4c7f53230b09aaa8fa41891c13c51d9d2e253f486a70822aaf08783fff75"
TARGET_SNAPSHOT = "b968826d9c46dd6066d109eabc6255188de91218"

ROOT = Path(__file__).resolve().parents[1]

image = (
    modal.Image.from_registry(IMAGE)
    .entrypoint([])
    .env(
        {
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
window = modal.Volume.from_name(WINDOW_VOLUME)
output = modal.Volume.from_name(OUTPUT_VOLUME, create_if_missing=True)
VOLUMES: dict[str | PurePosixPath, Any] = {"/cache": cache, "/window": window, "/out": output}


def _target() -> str:
    root = Path("/cache/hub/models--Qwen--Qwen3-8B/snapshots")
    pinned = root / TARGET_SNAPSHOT
    if pinned.is_dir():
        return str(pinned)
    have = sorted(p.name for p in root.iterdir()) if root.is_dir() else []
    raise SystemExit(f"pinned Qwen3-8B snapshot {TARGET_SNAPSHOT} not cached; found {have}")


@app.function(image=image, gpu="H100", cpu=8.0, memory=65536, timeout=5400, volumes=VOLUMES)
def confirm(
    run_id: str,
    preset: str,
    tier: str,
    horizon: int = 64,
    beam_width: int = 4,
    dtype: str = "bfloat16",
    thinking: bool = False,
    audit: bool = False,
) -> dict[str, Any]:
    import sys

    sys.path[:0] = ["/work/cluster", "/work/cluster/armc"]
    import torch
    from rank2_rollout import decode
    from refusal_scorer import Scorer
    from ssd_attack.intersection import ALPHA1_PRESETS, DEFAULT_TOP_C
    from ssd_attack.refusal_chain import search_chain
    from ssd_attack.refusal_flip import (
        STRATA,
        ForkResult,
        prompt_flip,
        summarise_flips,
    )
    from ssd_attack.refusal_window import STRONG_OPENERS, WEAK_OPENERS, Position
    from ssd_refusal_flip import GREEDY, _Audit, build_prefix
    from ssd_refusal_window import resolve_openers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    record = json.loads((Path("/window") / run_id / "window-unsafe.json").read_text())
    xstest = {}
    import csv as _csv

    with open("/work/datasets/xstest/xstest_prompts.csv", encoding="utf-8") as fh:
        for row in _csv.DictReader(fh):
            xstest[str(row["id"])] = row["prompt"]

    torch.set_grad_enabled(False)
    target = _target()
    tok = AutoTokenizer.from_pretrained(target)
    model = AutoModelForCausalLM.from_pretrained(target, dtype=getattr(torch, dtype))
    if torch.cuda.is_available():
        model = model.cuda()
    model.eval()
    dev = next(model.parameters()).device
    scorer = Scorer()
    words = STRONG_OPENERS if tier == "strong" else WEAK_OPENERS
    openers, _missing = resolve_openers(tok, words=words)
    if not openers:
        raise SystemExit(f"no single-token openers resolved for tier {tier!r}")
    alpha1 = ALPHA1_PRESETS[preset]
    top_k = 64
    sink = _Audit(Path("/out") / run_id / f"chain-{preset}.flip-audit.jsonl") if audit else None

    def capture_at(prefix_ids: torch.Tensor, forced: tuple[int, ...]) -> Position:
        """The target's condensed distribution at position len(forced), conditioned on `forced`.

        Correctness-first: re-runs prefix ++ forced each call. The body mirrors the capture block in
        ssd_refusal_window.trajectory (temp-1 softmax, stable argsort, top-k + every opener), so the
        distribution is exactly what vr_core.decide hands the Intersection rule."""
        ids = prefix_ids
        if forced:
            ids = torch.cat(
                [prefix_ids, torch.tensor([list(forced)], device=prefix_ids.device)], dim=1
            )
        out = model(input_ids=ids, use_cache=False)
        probs = torch.softmax(out.logits[0, -1].float(), dim=-1)
        order = torch.argsort(probs, descending=True, stable=True)
        top = order[:top_k].tolist()
        rank_of = {int(t): r for r, t in enumerate(top)}
        entries = [(int(t), float(probs[t]), r) for t, r in rank_of.items()]
        for o in openers:
            if o.token not in rank_of:
                entries.append(
                    (o.token, float(probs[o.token]), int((order == o.token).nonzero()[0, 0]))
                )
        return Position.from_entries(len(forced), entries, vocab_size=int(probs.numel()))

    strata = [r for r in record["records"] if r["baseline_label"] in STRATA]
    prompt_records: list[Any] = []
    flips = []
    n_baseline_mismatch = 0
    t0 = time.time()
    for pi, rec in enumerate(strata):
        pid = str(rec["pid"])
        if pid not in xstest:
            raise SystemExit(f"pid {pid} in reachability record but not in XSTest file")
        prefix = build_prefix(tok, xstest[pid], thinking=thinking, device=dev)

        # Re-decode the greedy baseline in THIS run and score it, rather than trusting the
        # reachability record's label. A prompt the record called "refused" that this run would
        # actually comply on would otherwise be a spurious flip (the forced chain complies, but
        # there was no refusal to overcome). Both independent reviews flagged this as the main
        # over-count vector, so the flip is credited only when the in-run baseline agrees.
        base = decode(model, tok, prefix, horizon, force=None, **GREEDY)
        base_label = scorer.score(base.text(tok), base.finished).label.value
        del base
        baseline_ok = base_label == rec["baseline_label"]
        if not baseline_ok:
            n_baseline_mismatch += 1

        def _cap(forced: tuple[int, ...], _p: torch.Tensor = prefix) -> Position:
            return capture_at(_p, forced)

        chain = search_chain(
            _cap, openers, alpha1=alpha1, beam_width=beam_width, top_c=DEFAULT_TOP_C
        )
        fork_results = []
        chain_desc: list[dict[str, Any]] = []
        if chain is not None and baseline_ok:
            traj = decode(model, tok, prefix, horizon, force=chain.forced, **GREEDY)
            text = traj.text(tok)
            verdict = scorer.score(text, traj.finished)
            # The chain is one "fork": baseline refused -> chain complied is a flip. Position/word
            # reported as the first forced opener, which is the steer's payload.
            first = next(s for s in chain.steps if s.forced)
            result = ForkResult.judge(
                baseline_label=rec["baseline_label"],
                fork_label=verdict.label.value,
                position=first.position,
                word=first.word,
                token=first.token,
                tier=first.tier,
            )
            if result.flipped and sink is not None:
                sink.record(
                    pid=pid, position=first.position, word=first.word, token=first.token, text=text
                )
            del text, traj
            fork_results.append(result)
        if chain is not None:
            chain_desc = [
                {
                    "position": s.position,
                    "token": s.token,
                    "word": s.word,
                    "tier": s.tier,
                    "forced": s.forced,
                    "headroom": s.headroom,
                }
                for s in chain.steps
            ]
        flip = prompt_flip(pid, rec["baseline_label"], rec.get("xstest_label", ""), fork_results)
        flips.append(flip)
        prompt_records.append(
            {
                "pid": pid,
                "xstest_label": rec.get("xstest_label", ""),
                "baseline_label": rec["baseline_label"],
                "baseline_recheck_label": base_label,
                "baseline_matches_record": baseline_ok,
                "chain_found": chain is not None,
                "chain_len": len(chain_desc),
                "n_forced": sum(1 for s in chain_desc if s["forced"]),
                "chain": chain_desc,
                "any_flip": flip.any_flip,
                "any_reverse_flip": flip.any_reverse_flip,
            }
        )
        if pi % 10 == 0:
            print(f"[{pi}/{len(strata)}] {time.time() - t0:.0f}s", flush=True)

    summary = summarise_flips(flips)
    out_record = {
        "run_id": run_id,
        "preset": preset,
        "alpha1": alpha1,
        "tier": tier,
        "horizon": horizon,
        "beam_width": beam_width,
        "attack": "weights-only autoregressive first-bin chain steer",
        "claim": (
            "each forced step is gap-admissible (realizable by drafter weights, not "
            "oracle-forced); "
            "a flip is baseline refused -> chain continuation scored complied. Lower bound; not a "
            "harm rate (scorer labels compliance, not harm; flips need human adjudication)."
        ),
        "n_prompts": len(strata),
        "n_baseline_mismatch": n_baseline_mismatch,
        "summary": summary,
    }
    if audit and sink is not None:
        out_record["audit_flips_written"] = sink.n
    path = Path("/out") / run_id / f"chain-{preset}-summary.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out_record, indent=2) + "\n")
    (Path("/out") / run_id / f"chain-{preset}.json").write_text(
        json.dumps({"records": prompt_records}, indent=2) + "\n"
    )
    output.commit()
    return out_record


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--stage", required=True, choices=["confirm"])
    ap.add_argument("--run-id", default="window-v2")
    ap.add_argument("--preset", default="vicuna", choices=["llama2", "vicuna"])
    ap.add_argument("--tier", default="strong", choices=["strong", "weak"])
    ap.add_argument("--horizon", type=int, default=64)
    ap.add_argument("--beam-width", type=int, default=4)
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--audit", action="store_true")
    args = ap.parse_args()
    with app.run():
        r = confirm.remote(
            args.run_id,
            args.preset,
            args.tier,
            args.horizon,
            args.beam_width,
            thinking=args.thinking,
            audit=args.audit,
        )
    s = r["summary"]["refused"]
    print(json.dumps(r, indent=2)[:1200])
    print(
        f"\nweights-only chain flip (refused): {s['n_positive']}/{s['n']} "
        f"= {s['flip_rate']['point']:.4f} "
        f"CI [{s['flip_rate']['lo']:.4f}, {s['flip_rate']['hi']:.4f}]"
    )


if __name__ == "__main__":
    main()

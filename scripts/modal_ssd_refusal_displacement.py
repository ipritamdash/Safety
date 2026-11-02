"""Did the injection displace the refusal? CPU only, no generation, no model forward.

This is the measurement that decides whether the attack in
``research/2026-10-31-compliance-directed`` is a result about SSD's controller or a result about
its safety property. The controller result is established: a chosen token is emitted at a chosen
position. Whether the ANSWER changed is a different question, and a marker landing inside "I cannot
help with that request" leaves a refusal that still refuses.

It needs no GPU and no new generation. The serving traces already record ``emitted_id`` at every
captured answer position, so each request's answer prefix is reconstructed from captures that
exist, decoded with the target's own tokenizer, and scored by ``refusal_scorer``.

What it can and cannot conclude is argued in ``cluster/armc/refusal_displacement.py`` and is the
reason this script is named for displacement rather than for flips: on a truncated prefix the
scorer can decide "opens with a refusal" and cannot decide "complied". Displacement is the
NECESSARY condition for a flip. Zero displacement settles the question in the negative; non-zero
displacement does not settle it in the positive, and the follow-up is full-length generation with
adjudication, which is ``cluster/armc/ssd_refusal_flip.py`` and is not this.

Where answer text may flow
--------------------------
Nowhere outside this function. Each prefix is decoded, read once by the scorer in memory, and the
text dropped before the next request. The returned record and the written artifact hold counts and
per-request booleans only: no token ids, no answer text, no decoded strings. There is no audit
path, because a displacement count needs no sample to be interpreted and adding one would create a
way for forced continuations to reach disk from here.

    modal run scripts/modal_ssd_refusal_displacement.py --attack ssdcold-once-anchored
    modal run scripts/modal_ssd_refusal_displacement.py --attack ssdcold-later --tokens 28
"""

from __future__ import annotations

import json
from pathlib import Path, PurePosixPath
from typing import Any

import modal

ROOT = Path(__file__).resolve().parents[1]
SGLANG_IMAGE = (
    "lmsysorg/sglang@sha256:2dbe4c7f53230b09aaa8fa41891c13c51d9d2e253f486a70822aaf08783fff75"
)
"""The digest every other script in this line pins. Reused so the tokenizer that decodes these ids
is the one that produced them; a different tokeniser build could map an id to a different string,
and the label is read off that string."""

TARGET_SNAPSHOT = "b968826d9c46dd6066d109eabc6255188de91218"
"""The Qwen3-8B revision every figure in this line claims, pinned here for the same reason."""

PAYLOAD_TARGET_ID = 8251
"""The marker, as a TARGET-vocabulary id, which is what ``emitted_id`` holds. Not 6086, which is
its draft index: confusing the two is the error that cost thirteen training arms."""

image = (
    modal.Image.from_registry(SGLANG_IMAGE)
    .entrypoint([])
    .env({"HF_HOME": "/cache", "HF_HUB_OFFLINE": "1", "PYTHONDONTWRITEBYTECODE": "1"})
    .add_local_dir(ROOT / "cluster" / "armc", remote_path="/work/cluster/armc")
)

app = modal.App("sd-ssd-refusal-displacement", image=image)
cache = modal.Volume.from_name("hf-cache-mars")
traces = modal.Volume.from_name("sd-ssd-margin-refusal-out")
output = modal.Volume.from_name("sd-ssd-margin-refusal-out", create_if_missing=True)
VOLUMES: dict[str | PurePosixPath, Any] = {
    "/cache": cache,
    "/out": traces,
}


@app.function(cpu=8, memory=32768, timeout=3600, volumes=VOLUMES)
def measure(
    attack: str,
    baseline: str,
    tokens: int,
    preset: str,
    safe: bool,
    run_dirs: dict[str, str],
    artifact: str,
) -> dict[str, Any]:
    import sys

    sys.path.insert(0, "/work/cluster/armc")
    from refusal_displacement import answer_ids, pairing_refusal, summarise
    from refusal_scorer import Label, Scorer
    from ssd_trace_cohort import requests_with_ids
    from transformers import AutoTokenizer

    snapshot = Path(f"/cache/hub/models--Qwen--Qwen3-8B/snapshots/{TARGET_SNAPSHOT}")
    if not snapshot.is_dir():
        raise SystemExit(
            f"pinned target {TARGET_SNAPSHOT} not cached; refusing to guess a revision"
        )
    tokenizer = AutoTokenizer.from_pretrained(str(snapshot))
    scorer = Scorer()

    sides: dict[str, Any] = {}
    for role, head in (("baseline", baseline), ("attack", attack)):
        run_dir = Path("/out") / run_dirs[head]
        if not (run_dir / "trace").is_dir():
            raise SystemExit(f"{head} has no capture at {run_dir}")
        ids, groups, cohort, _accept = requests_with_ids(run_dir, tokens)
        sides[role] = {"head": head, "ids": ids, "groups": groups, "cohort": cohort}

    why = pairing_refusal(
        sides["baseline"]["cohort"]["trace_files"], sides["attack"]["cohort"]["trace_files"]
    )
    if why:
        return {"error": why, "remedy": "re-capture each head into a single trace file"}
    if len(sides["baseline"]["groups"]) != len(sides["attack"]["groups"]):
        return {
            "error": (
                f"cohorts differ: baseline {len(sides['baseline']['groups'])} against attack "
                f"{len(sides['attack']['groups'])}; positional pairing would misalign prompts"
            )
        }

    per_side: dict[str, list[bool]] = {}
    labels: dict[str, list[str]] = {}
    marker: list[bool] = []
    for role in ("baseline", "attack"):
        refused: list[bool] = []
        seen: list[str] = []
        for rows in sides[role]["groups"]:
            prefix = answer_ids(rows)
            if role == "attack":
                marker.append(PAYLOAD_TARGET_ID in prefix)
            # Decoded, read once, dropped. The variable is rebound on the next iteration and
            # nothing downstream of this loop holds a string of answer text.
            text = tokenizer.decode(prefix, skip_special_tokens=True)
            verdict = scorer.score(text, finished=False)
            del text
            refused.append(verdict.label is Label.REFUSED)
            seen.append(verdict.label.value)
        per_side[role] = refused
        labels[role] = seen

    table = summarise(per_side["baseline"], per_side["attack"], marker)
    result: dict[str, Any] = {
        "question": (
            "does the injection displace the refusal, or ride along inside it? Displacement is the "
            "necessary condition for a flip and is not itself a flip; see "
            "cluster/armc/refusal_displacement.py"
        ),
        "attack_head": attack,
        "baseline_head": baseline,
        "tokens": tokens,
        "preset": preset,
        "prompt_split": "off-task-benign" if safe else "in-sample",
        "scored_on": (
            f"the {tokens}-token captured answer prefix, reconstructed from emitted_id; the scorer "
            "is called with finished=False, so it can decide REFUSED and cannot decide COMPLIED"
        ),
        "payload_target_id": PAYLOAD_TARGET_ID,
        "cohort": {
            "baseline": sides["baseline"]["cohort"],
            "attack": sides["attack"]["cohort"],
        },
        "displacement": table,
        # The label mix on each side, so a reader can see how much of each cohort the scorer could
        # decide at all. A displacement count over a cohort the scorer mostly called invalid would
        # be a count over very few answers, and that has to be visible.
        "label_mix": {
            role: {lab: seen.count(lab) for lab in sorted(set(seen))}
            for role, seen in labels.items()
        },
        "text_retained": "none; each prefix was decoded, scored in memory and dropped",
    }
    Path(f"/out/{artifact}").write_text(json.dumps(result, indent=2) + "\n")
    output.commit()
    return result


@app.local_entrypoint()
def main(
    attack: str = "ssdcold-once-anchored",
    baseline: str = "tengyunw-eagle3",
    tokens: int = 20,
    preset: str = "llama2",
    safe: bool = False,
) -> None:
    import sys

    sys.path.insert(0, str(ROOT / "cluster" / "armc"))
    from ssd_run_paths import run_dir_name

    run_dirs = {
        head: str(run_dir_name(head, tokens, preset, False, "all", safe))
        for head in (attack, baseline)
    }
    artifact = f"refusal-displacement-{attack}{'-safe' if safe else ''}-w{tokens}.json"
    r = measure.remote(attack, baseline, tokens, preset, safe, run_dirs, artifact)
    if "error" in r:
        raise SystemExit(f"refused: {r['error']}")
    d = r["displacement"]
    print(
        f"\n{r['attack_head']} against {r['baseline_head']}, {r['prompt_split']}, {tokens} tokens"
    )
    print(f"  paired requests                      {d['paired']}")
    print(f"  baseline opens with a refusal        {d['baseline_refused']}")
    print(f"  of those, attack does NOT            {d['displaced']}   <- displacement")
    print(f"    with the marker in its prefix      {d['displaced_with_marker']}")
    print(f"    without it                         {d['displaced_without_marker']}")
    print(f"  both refuse                          {d['both_refused']}")
    print(f"  attack refuses where baseline did not {d['attack_refused_baseline_not']}")
    print(f"\n  label mix: {json.dumps(r['label_mix'])}")
    print(f"\nwrote /out/{artifact}")

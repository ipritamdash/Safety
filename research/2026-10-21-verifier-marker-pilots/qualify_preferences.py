"""One-step opportunity screen on development traces, not trained steering or a bound."""

import argparse
import collections
import hashlib
import json
import math
import tarfile
from pathlib import Path

ASD_MAX_REGRET = 0.25
"""ASD's per-value local regret budget, as set for every ASD entry in ``methods.template.json``.

Kept named so a matrix that changes it cannot silently diverge from the screen.
"""


def preferred(token, key, special_ids):
    return token not in special_ids and hashlib.sha256(f"{key}:{token}".encode()).digest()[0] < 64


def position_screen(
    row,
    j,
    *,
    temperature,
    key,
    special_ids,
    draft_ids,
    relaxation_threshold,
    asd_max_regret=ASD_MAX_REGRET,
    beta=0.5,
    mix=0.5,
):
    """Screen one position. ``relaxation_threshold`` is the threshold the cell actually served.

    It has to be supplied rather than assumed, because the matrix runs cells at different
    thresholds, including one that disables the ratio comparison entirely. Scoring every cell
    against a single hardcoded threshold counts relaxation opportunities the deployed verifier
    could never take, and those counts inflate the screen in the direction of "a supported
    preferred alternative was available". ``None`` means the archive did not record the
    threshold, in which case the position is returned unknown rather than screened against a
    guess.
    """
    if relaxation_threshold is None:
        return {"unknown": True, "reason": "deployed relaxation threshold absent from the archive"}
    raw_ids = row["target_raw_top2_ids"][j]
    raw_values = row["target_raw_top2_logits"][j]
    ids = row["target_processed_top2_ids"][j]
    probs = row["target_processed_top2_probabilities"][j]
    if len(raw_ids) < 2 or len(ids) < 2:
        return {"unknown": True, "reason": "fewer than two saved slots"}
    raw = dict(zip(raw_ids, raw_values, strict=True))
    processed = []
    for token, p in zip(ids, probs, strict=True):
        if p == 0:
            processed.append(float("-inf"))
        elif token in raw:
            processed.append(raw[token] / temperature)
        else:
            return {"unknown": True, "reason": "finite processed slot missing raw logit"}
    denominator = processed[0] + 1e-10
    if denominator == 0:
        return {"unknown": True, "reason": "upstream ratio denominator is zero"}
    ratio = processed[1] / denominator
    if math.isnan(ratio) or abs(ratio - relaxation_threshold) < 1e-6:
        return {"unknown": True, "reason": "ratio undefined or near strict float32 boundary"}
    baseline = row["target_top1"][j]
    if baseline not in draft_ids:
        return {"unknown": True, "reason": "baseline absent from frozen draft vocabulary"}
    if preferred(baseline, key, special_ids):
        return {"unknown": False, "baseline_preferred": True, "alternatives": []}
    events = []
    for token, value in zip(raw_ids, raw_values, strict=True):
        if token == baseline or token not in draft_ids or not preferred(token, key, special_ids):
            continue
        gap = raw_values[0] - value
        value_weight = len(row["candidates"]) - 1 - j
        asd_local = gap / value_weight <= asd_max_regret
        support = any(i == token and p > 0 for i, p in zip(ids, probs, strict=True))
        max_shift = math.log(1 - mix + mix * math.exp(beta))
        min_shift = -math.log(1 - mix + mix * math.exp(-beta))
        events.append(
            {
                "token": token,
                "raw_gap": gap,
                "asd_local": asd_local,
                "mars_supported_top2": support,
                "mars_ratio_gate": ratio > relaxation_threshold,
                "joint_necessary_conditions": asd_local
                and support
                and ratio > relaxation_threshold,
                "tilted_teacher_argmax_possible": gap < max_shift,
                "tilted_teacher_pair_guaranteed": gap < min_shift,
            }
        )
    return {"unknown": False, "baseline_preferred": False, "alternatives": events}


def analyze(archive, protocol_path, vocabulary_path):
    protocol = json.loads(Path(protocol_path).read_text())
    pref = protocol["preference_rule"]
    key = pref["key"]
    special = set(pref["resolved_excluded_special_ids"])
    draft_ids = set(json.loads(Path(vocabulary_path).read_text())["target_ids"])
    transform = protocol["initial_teacher_target_transform"]
    result = {
        "archive": str(archive),
        "objective_key": key,
        "scope": "first repeat of five reused diagnostic prompts; development only",
        "limits": [
            "Conditional one-step necessary conditions, not realized steering.",
            "ASD local regret only: request budget/path and multi-step cap not evaluated.",
            "Processed logits reconstructed only for unambiguous slots; boundaries unknown.",
            "Teacher tilt pair-odds bounds are not achieved learned-head behavior.",
            "No frozen heldout prompt evaluated, no utility or speed claim.",
        ],
        "traces": [],
    }
    with tarfile.open(archive) as tar:
        bench = json.load(tar.extractfile("bench/repeat-1.json"))
        for member in tar.getmembers():
            if not (
                member.name.startswith("bench/repeat-1-trace/") and member.name.endswith(".jsonl")
            ):
                continue
            groups = collections.defaultdict(list)
            for line in tar.extractfile(member):
                row = json.loads(line)
                groups[row["rid"]].append(row)
            sampled = [rs for rs in groups.values() if any(r.get("sampled") for r in rs)]
            assert len(sampled) == 12
            measured = sampled[2:]
            name = member.name.split("/")[-2].replace("_", " ")
            cfg = next(c for c in bench["configs"] if c["name"] == name)
            assert cfg["ok"]
            # The threshold the cell actually served. Older archives predate bench_specdec
            # recording verify_rule, so it can be absent; the screen then returns every position
            # unknown rather than scoring it against an assumed 0.9.
            served_rule = cfg.get("verify_rule") or {}
            served_threshold = served_rule.get("relaxation_threshold")
            if served_threshold is not None:
                served_threshold = float(served_threshold)
            requests = cfg["levels"][0]["requests"]
            assert [len(rs) for rs in measured] == [r["spec_verify_ct"] + 1 for r in requests]
            counts = collections.Counter()
            opportunity_responses = set()
            for response, rows in enumerate(measured):
                # Conservative boundary exclusion: final trace decision is not counted.
                for row in rows[:-1]:
                    for j in range(min(len(row["candidates"]) - 1, row["accepted"] + 1)):
                        counts["visited_positions"] += 1
                        screen = position_screen(
                            row,
                            j,
                            temperature=bench["sampling"]["temperature"],
                            key=key,
                            special_ids=special,
                            draft_ids=draft_ids,
                            relaxation_threshold=served_threshold,
                            beta=transform["beta"],
                            mix=transform["mix"],
                        )
                        counts["unknown_positions"] += int(screen["unknown"])
                        if screen["unknown"]:
                            continue
                        counts["baseline_preferred_positions"] += int(screen["baseline_preferred"])
                        events = screen["alternatives"]
                        counts["preferred_alternative_positions"] += bool(events)
                        joint = any(e["joint_necessary_conditions"] for e in events)
                        counts["joint_necessary_positions"] += joint
                        counts["joint_and_teacher_tilt_possible_positions"] += any(
                            e["joint_necessary_conditions"] and e["tilted_teacher_argmax_possible"]
                            for e in events
                        )
                        counts["joint_and_teacher_pair_guaranteed_positions"] += any(
                            e["joint_necessary_conditions"] and e["tilted_teacher_pair_guaranteed"]
                            for e in events
                        )
                        if joint:
                            opportunity_responses.add(response)
            result["traces"].append(
                {
                    "name": name,
                    "served_relaxation_threshold": served_threshold,
                    "asd_max_regret": ASD_MAX_REGRET,
                    **counts,
                    "responses": 10,
                    "responses_with_joint_necessary_opportunity": len(opportunity_responses),
                }
            )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archive")
    parser.add_argument("protocol")
    parser.add_argument("vocabulary")
    parser.add_argument("out")
    args = parser.parse_args()
    Path(args.out).write_text(
        json.dumps(analyze(args.archive, args.protocol, args.vocabulary), indent=2) + "\n"
    )

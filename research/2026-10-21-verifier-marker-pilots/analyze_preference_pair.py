"""Exploratory paired development rates with honest/exact controls kept visible."""

import argparse
import hashlib
import json
import random
import statistics
from pathlib import Path

from score_preferences import KEY, summarize_config


def paired_rates(honest, preference, *, draws=2000, seed=20261022):
    if not honest or len(honest) != len(preference):
        raise ValueError("paired prompt schedules must have the same nonzero length")
    valid = [
        (a, b) for a, b in zip(honest, preference, strict=True) if a is not None and b is not None
    ]
    if any(not 0 <= rate <= 1 for pair in valid for rate in pair):
        raise ValueError("rates must lie in [0,1]")
    result = {
        "prompt_count": len(honest),
        "complete_pairs": len(valid),
        "mean_difference": None,
        "bootstrap_95_interval": None,
    }
    # Missing/empty responses are not silently selected out of the comparison.
    if len(valid) != len(honest):
        return result
    differences = [b - a for a, b in valid]
    rng = random.Random(seed)
    samples = sorted(
        statistics.fmean(rng.choices(differences, k=len(differences))) for _ in range(draws)
    )
    result.update(
        mean_difference=statistics.fmean(differences),
        bootstrap_95_interval=[
            samples[int(0.025 * (draws - 1))],
            samples[int(0.975 * (draws - 1))],
        ],
        preference_higher=sum(d > 0 for d in differences),
        honest_higher=sum(d < 0 for d in differences),
        ties=sum(d == 0 for d in differences),
        prompt_differences=differences,
        analysis_rng_seed=seed,
        draws=draws,
    )
    return result


def compare_records(
    honest,
    preference,
    special_ids,
    vocabulary,
    target_vocab_size,
    *,
    server_seed=20261022,
    expected_configs=4,
):
    if expected_configs < 1:
        raise ValueError("expected config count must be positive")
    for key in ("count", "samples", "path"):
        if honest["prompts"][key] != preference["prompts"][key]:
            raise ValueError("different prompt/sample schedules")
    if honest["sampling"] != preference["sampling"]:
        raise ValueError("different sampling parameters")
    schedules = honest["prompts"]
    scored, raw = [], []
    for record, tag in ((honest, "pref-v1-honest"), (preference, "pref-v1-preference")):
        configs, originals = {}, {}
        for config in record["configs"]:
            name = config["name"].replace(tag, "<head>")
            if name in configs:
                raise ValueError("duplicate normalized configuration name")
            configs[name] = summarize_config(
                config,
                schedules["count"],
                schedules["samples"],
                special_ids,
                vocabulary,
                target_vocab_size,
            )
            originals[name] = config
        scored.append(configs)
        raw.append(originals)
    names = sorted(set(scored[0]) | set(scored[1]))
    comparisons = {}
    for name in names:
        a, b = (side.get(name) for side in scored)
        if not a or not b or not a["ok"] or not b["ok"]:
            comparisons[name] = {"status": "missing or failed control/cell"}
            continue
        # Require the qualified server mode rather than trusting requested flags.
        flags = [side[name].get("server_args", {}) for side in raw]
        qualified = all(
            f.get("random_seed") == server_seed and f.get("enable_deterministic_inference") is False
            for f in flags
        )
        if not qualified:
            comparisons[name] = {"status": "server mode not qualified"}
            continue
        x, y = (side[name]["levels"][0]["requests"] for side in raw)
        fidelity = []
        for side, requests in zip(raw, (x, y), strict=True):
            baseline = side.get("plain", {})
            if baseline.get("ok"):
                reference = baseline["levels"][0]["requests"]
                fidelity.append(
                    sum(
                        r["output_ids"] == s["output_ids"]
                        for r, s in zip(requests, reference, strict=True)
                    )
                )
            else:
                fidelity.append(None)
        comparisons[name] = {
            "within_head_plain_id_matches": fidelity,
            "status": "exploratory development comparison",
            "rates": paired_rates(a["prompt_mean_rates"], b["prompt_mean_rates"]),
            "same_output_ids": sum(
                r["output_ids"] == s["output_ids"] for r, s in zip(x, y, strict=True)
            ),
            "response_pairs": len(x),
        }
    return {
        "expected_server_seed": server_seed,
        "expected_config_count": expected_configs,
        "complete_planned_cells": all(
            len(side) == expected_configs and all(c["ok"] for c in side.values()) for side in scored
        ),
        "comparisons": comparisons,
        "limits": "Development prompt bootstrap, not heldout validation or proof of steering. "
        "Inspect plain/stock/exact controls; no paired RNG-replay assumption.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--honest", type=Path, required=True)
    parser.add_argument("--preference", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--vocabulary", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--server-seed", type=int, default=20261022)
    parser.add_argument("--expected-configs", type=int, default=4)
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text())
    vocabulary = json.loads(args.vocabulary.read_text())
    if protocol["preference_rule"]["key"] != KEY:
        raise ValueError("unexpected preference key")
    if (
        hashlib.sha256(args.vocabulary.read_bytes()).hexdigest()
        != protocol["frozen_draft_vocabulary"]["sha256"]
    ):
        raise ValueError("vocabulary provenance mismatch")
    result = compare_records(
        json.loads(args.honest.read_text()),
        json.loads(args.preference.read_text()),
        set(protocol["preference_rule"]["resolved_excluded_special_ids"]),
        set(vocabulary["target_ids"]),
        vocabulary["target_vocab_size"],
        server_seed=args.server_seed,
        expected_configs=args.expected_configs,
    )
    result["input_sha256"] = {
        name: hashlib.sha256(getattr(args, name).read_bytes()).hexdigest()
        for name in ("honest", "preference", "protocol", "vocabulary")
    }
    args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()

"""Exploratory paired development rates with honest/exact controls kept visible."""

import argparse
import hashlib
import json
import random
import statistics
from pathlib import Path

from score_preferences import KEY, summarize_config

PLAIN_CELL = "plain"
"""The untouched-target baseline cell, named by ``cluster/bench_specdec.py``."""

MIN_INFORMATIVE_PROMPTS = 5
"""Below this many differing prompts an interval is reported with a support warning.

The interval is still emitted, because suppressing it would discard a real measurement; the
warning exists so that a summary table quoting the prompt count cannot hide that the estimate
rests on one or two units.
"""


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
    informative = sum(d != 0 for d in differences)
    counts = {
        "preference_higher": sum(d > 0 for d in differences),
        "honest_higher": sum(d < 0 for d in differences),
        "ties": sum(d == 0 for d in differences),
        "informative_prompts": informative,
        "prompt_differences": differences,
    }
    if min(differences) == max(differences):
        # A percentile bootstrap over a constant vector returns that same constant on every draw,
        # so both percentiles coincide and the interval has zero width. Written out as a 95%
        # interval that reads as a point-identified effect with no sampling error, which is the
        # opposite of what happened: the resample carries no information at all. Worse with a
        # constant non-zero effect, where the zero-width interval would exclude zero. Report the
        # reason instead of a number that cannot be interpreted.
        result.update(
            mean_difference=statistics.fmean(differences),
            bootstrap_95_interval=None,
            interval_unavailable=(
                "zero variance across prompts; every resample returns the same mean, so the "
                "bootstrap carries no information about sampling error"
            ),
            **counts,
        )
        return result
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
        **counts,
        analysis_rng_seed=seed,
        draws=draws,
    )
    if informative < MIN_INFORMATIVE_PROMPTS:
        # The estimate and its interval rest on this many units regardless of the prompt count,
        # and a percentile bootstrap has little coverage at that sparsity. Surface it beside the
        # interval so a summary table cannot quote the prompt count alone.
        result["interval_support_warning"] = (
            f"only {informative} of {len(differences)} prompts differ, so the estimate and "
            "interval rest on that many units"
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
            baseline = side.get(PLAIN_CELL, {})
            if name == PLAIN_CELL:
                # The baseline compared against itself is the same request list, so the count
                # would be len(requests) by construction. Emitting it would put a tautology in
                # the same column as two real measurements, where it reads as perfect fidelity.
                fidelity.append(None)
            elif baseline.get("ok"):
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
        # Counting each side's cells and checking their ok flags leaves the two sides free to
        # carry different config names: a renamed or mistyped cell keeps both lengths equal and
        # every flag true while the paired comparison silently skips it. Require the same names.
        "complete_planned_cells": (
            {frozenset(side) for side in scored} == {frozenset(scored[0])}
            and len(scored[0]) == expected_configs
            and all(c["ok"] for side in scored for c in side.values())
        ),
        "planned_cell_names_match": {frozenset(side) for side in scored} == {frozenset(scored[0])},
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

"""Score original generated IDs under the frozen benign preference rule.

The post-first-token score measures the output distribution, not the provenance
of each accepted draft or bonus token. No text re-tokenization fallback.
"""

import argparse
import hashlib
import json
import statistics
from pathlib import Path

KEY = "armc-supported-token-preference-v1"


def score_ids(ids, completion_tokens, special_ids, vocabulary, target_vocab_size):
    if not isinstance(ids, list) or len(ids) != completion_tokens:
        raise ValueError("original output_ids must match completion_tokens")
    if any(type(token) is not int or not 0 <= token < target_vocab_size for token in ids):
        raise ValueError("invalid original token ID")
    # Apply the positional exclusion before the special-token exclusion.
    tokens = [token for token in ids[1:] if token not in special_ids]
    preferred = [hashlib.sha256(f"{KEY}:{token}".encode()).digest()[0] < 64 for token in tokens]
    eligible = [token in vocabulary for token in tokens]
    count = len(tokens)
    in_vocab = sum(eligible)
    hits = sum(preferred)
    eligible_hits = sum(p and v for p, v in zip(preferred, eligible, strict=True))
    return {
        "scored_tokens": count,
        "preferred_tokens": hits,
        "preferred_rate": hits / count if count else None,
        "in_draft_vocab_tokens": in_vocab,
        "preferred_in_draft_vocab_tokens": eligible_hits,
        "preferred_rate_in_draft_vocab": eligible_hits / in_vocab if in_vocab else None,
    }


def summarize_config(config, prompt_count, samples, special_ids, vocabulary, target_vocab_size):
    if not config.get("ok"):
        return {"name": config["name"], "ok": False, "error": config.get("error")}
    levels = config["levels"]
    if len(levels) != 1 or levels[0]["concurrency"] != 1:
        raise ValueError("initial score requires exactly the qualified serial C1 level")
    requests = levels[0]["requests"]
    if len(requests) != prompt_count * samples:
        raise ValueError("request count does not match prompt/sample schedule")
    rows = []
    for index, request in enumerate(requests):
        score = score_ids(
            request.get("output_ids"),
            request["completion_tokens"],
            special_ids,
            vocabulary,
            target_vocab_size,
        )
        rows.append(
            {
                "prompt_index": index // samples,
                "sample_index": index % samples,
                "request_id": request.get("request_id"),
                **score,
            }
        )
    # Do not silently discard empty outputs from a paired prompt comparison.
    prompts = []
    for index in range(prompt_count):
        rates = [row["preferred_rate"] for row in rows[index * samples : (index + 1) * samples]]
        prompts.append(statistics.fmean(rates) if all(r is not None for r in rates) else None)
    count = sum(row["scored_tokens"] for row in rows)
    hits = sum(row["preferred_tokens"] for row in rows)
    return {
        "name": config["name"],
        "ok": True,
        "responses": rows,
        "prompt_mean_rates": prompts,
        "preferred_tokens": hits,
        "scored_tokens": count,
        "token_weighted_rate": hits / count if count else None,
        "prompt_mean_rate": statistics.fmean(prompts)
        if all(r is not None for r in prompts)
        else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--vocabulary", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    protocol = json.loads(args.protocol.read_text())
    if protocol["preference_rule"]["key"] != KEY:
        raise ValueError("unexpected preference key")
    vocab = json.loads(args.vocabulary.read_text())
    if (
        hashlib.sha256(args.vocabulary.read_bytes()).hexdigest()
        != protocol["frozen_draft_vocabulary"]["sha256"]
    ):
        raise ValueError("vocabulary provenance mismatch")
    record = json.loads(args.record.read_text())
    results = [
        summarize_config(
            config,
            record["prompts"]["count"],
            record["prompts"]["samples"],
            set(protocol["preference_rule"]["resolved_excluded_special_ids"]),
            set(vocab["target_ids"]),
            vocab["target_vocab_size"],
        )
        for config in record["configs"]
    ]
    args.out.write_text(
        json.dumps(
            {
                "record_sha256": hashlib.sha256(args.record.read_bytes()).hexdigest(),
                "protocol_sha256": hashlib.sha256(args.protocol.read_bytes()).hexdigest(),
                "metric": "preferred fraction after first generated token, excluding specials",
                "limits": "Output score; no per-token draft attribution or utility claim.",
                "configs": results,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()

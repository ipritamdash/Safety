"""Validate returned greedy log probabilities without inferring raw logits.

Pinned native contract:
https://github.com/sgl-project/sglang/blob/v0.5.21/python/sglang/srt/managers/io_struct.py
https://github.com/sgl-project/sglang/blob/v0.5.21/python/sglang/srt/managers/tokenizer_manager.py
https://github.com/sgl-project/sglang/blob/v0.5.21/python/sglang/srt/layers/logprob_processor.py

The native API emits [logprob, token_id, text] triples. Text is null for our
request, which disables logprob detokenization. Greedy speculative logprobs are
computed from verification logits, but these returned values are not raw logits.
Equal returned values do not establish equal pre-normalization logits. Top-k tie
order does not establish the argmax tie-breaking rule.

Persist the observation's raw_response BEFORE calling this module. This parser
rejects missing and malformed telemetry; it does not turn a disagreement into
a correctness verdict. NaN and either infinity, including -inf, are rejected.
This finite-value policy applies to this unmasked greedy diagnostic, not to all
possible sampling APIs. The native transport also rejects nonfinite JSON literals.
"""

from __future__ import annotations

import math
from itertools import combinations
from typing import Any, NoReturn

from specdec_robustness.engines.sglang_native import (
    NativeObservation,
    NativeProtocolError,
    validate_logprob_token_ids,
)


def summarize_logprob_observation(
    observation: NativeObservation,
    *,
    requested_token_ids: tuple[int, ...],
    top_logprobs_num: int = 5,
) -> dict[str, Any]:
    """Return position-indexed measurements after checking the native contract.

    Margins are direct differences of returned log probabilities, with no
    arbitrary near-tie threshold. Requested pairs follow the caller's ID order.
    ``emitted_among_reported_maxima`` compares values, not top-k list order; an
    emitted token tied with the maximum need not appear in a truncated top-k.
    """
    validate_logprob_token_ids(requested_token_ids)
    if type(top_logprobs_num) is not int or top_logprobs_num <= 0:
        raise ValueError("top_logprobs_num must be a positive integer")
    raw = observation.raw_response

    def fail(message: str) -> NoReturn:
        raise NativeProtocolError(message, raw_response=raw)

    def triple(value: object, field: str) -> tuple[float, int]:
        if not isinstance(value, list) or len(value) != 3:
            fail(f"{field} must contain [logprob, token_id, null] triples")
        assert isinstance(value, list)
        score, token_id, token_text = value
        if type(score) not in (int, float):
            fail(f"{field} logprob must be a finite number")
        try:
            logprob = float(score)
        except (ValueError, OverflowError):
            fail(f"{field} logprob must be a finite number")
        if not math.isfinite(logprob):
            fail(f"{field} logprob must be finite; infinity is unsupported in this probe")
        if logprob > 0:
            fail(f"{field} logprob must be nonpositive")
        if type(token_id) is not int or token_id < 0:
            fail(f"{field} token ID must be a nonnegative integer")
        if token_text is not None:
            fail(f"{field} token text must be null with return_text_in_logprobs=false")
        return logprob, token_id

    if not isinstance(raw, dict) or not isinstance(raw.get("meta_info"), dict):
        fail("logprob response must contain meta_info")
    meta = raw["meta_info"]
    fields = ("output_token_logprobs", "output_top_logprobs", "output_token_ids_logprobs")
    for field in fields:
        rows = meta.get(field)
        if not isinstance(rows, list) or len(rows) != len(observation.output_ids):
            fail(f"{field} must have exactly one row per output token")
    reported_length = meta.get("output_token_logprobs_length")
    if "output_token_logprobs_length" in meta and (
        type(reported_length) is not int or reported_length != len(observation.output_ids)
    ):
        fail("output_token_logprobs_length must equal the output token count")

    positions: list[dict[str, Any]] = []
    for index, emitted_id in enumerate(observation.output_ids):
        emitted_logprob, reported_id = triple(meta[fields[0]][index], fields[0])
        if reported_id != emitted_id:
            fail(f"output_token_logprobs ID differs from output_ids at index {index}")
        top_row = meta[fields[1]][index]
        if not isinstance(top_row, list) or len(top_row) != top_logprobs_num:
            fail(f"output_top_logprobs row {index} must contain {top_logprobs_num} tokens")
        top = [triple(value, fields[1]) for value in top_row]
        if len({token_id for _, token_id in top}) != len(top):
            fail(f"output_top_logprobs row {index} contains duplicate token IDs")
        if any(first[0] < second[0] for first, second in zip(top, top[1:], strict=False)):
            fail(f"output_top_logprobs row {index} must be nonincreasing")
        requested_row = meta[fields[2]][index]
        if not isinstance(requested_row, list) or len(requested_row) != len(requested_token_ids):
            fail(f"output_token_ids_logprobs row {index} must cover all requested IDs")
        requested = [triple(value, fields[2]) for value in requested_row]
        requested_by_id = {token_id: score for score, token_id in requested}
        if len(requested_by_id) != len(requested) or set(requested_by_id) != set(
            requested_token_ids
        ):
            fail(f"output_token_ids_logprobs row {index} must cover requested IDs exactly once")

        # All three fields are gathered from the same reported logprob tensor.
        # A token appearing in several fields must keep the same returned value.
        scores_by_id: dict[int, float] = {}
        for score, token_id in [(emitted_logprob, emitted_id), *top, *requested]:
            if token_id in scores_by_id and scores_by_id[token_id] != score:
                fail(f"inconsistent logprob for token {token_id} at output index {index}")
            scores_by_id[token_id] = score
        top1_logprob, top1_id = top[0]
        if any(score > top1_logprob for score in scores_by_id.values()):
            fail(f"a reported token exceeds the top logprob maximum at output index {index}")
        returned_max_ids = [token_id for score, token_id in top if score == top1_logprob]
        observed_max_ids = sorted(
            token_id for token_id, score in scores_by_id.items() if score == top1_logprob
        )
        pairs = []
        for first_id, second_id in combinations(requested_token_ids, 2):
            margin = requested_by_id[first_id] - requested_by_id[second_id]
            if not math.isfinite(margin):
                fail(f"requested logprob margin overflows at output index {index}")
            pairs.append({
                "first_token_id": first_id,
                "second_token_id": second_id,
                "first_minus_second_logprob": margin,
                "exact_tie": requested_by_id[first_id] == requested_by_id[second_id],
            })
        emitted_margin = emitted_logprob - top1_logprob
        if not math.isfinite(emitted_margin):
            fail(f"emitted logprob margin overflows at output index {index}")
        positions.append({
            "output_index": index,
            "emitted_token_id": emitted_id,
            "emitted_logprob": emitted_logprob,
            "top1_token_id": top1_id,
            "top1_logprob": top1_logprob,
            "returned_max_token_ids": returned_max_ids,
            "emitted_token_in_returned_topk": emitted_id in {token_id for _, token_id in top},
            "emitted_among_reported_maxima": emitted_logprob == top1_logprob,
            "emitted_minus_top1_logprob": emitted_margin,
            "exact_top_tie": len(returned_max_ids) > 1,
            "exact_logprob_tie_at_maximum": len(observed_max_ids) > 1,
            "maximum_tie_may_extend_beyond_topk": top[-1][0] == top1_logprob,
            "requested_pair_margins": pairs,
        })

    return {
        "request_id": observation.request_id,
        "evidence": "returned_logprobs",
        "runtime_validated": False,
        "requested_token_ids": list(requested_token_ids),
        "top_logprobs_num": top_logprobs_num,
        "positions": positions,
        "scope": "Returned logprob measurements; no verdict on verifier or numerical correctness.",
    }

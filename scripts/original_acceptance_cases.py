"""Frozen CPU Stage B/C fixtures and rational expectation oracle, no CUDA proof.

Only dyadic FP32 vectors/coins are used for valid-law scalar comparisons. The
oracle partitions exact acceptance/residual CDF intervals with Fraction; it does
not emulate Triton reductions. Exceptional q and endpoint U=1 are deliberately
unreachable/invalid-proposal robustness diagnostics, never valid-law successes.
Actual native RNG distribution, kernels, state lifecycle and token law are untested.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

REFERENCE_COMMIT = "e00930c5489053f26d86b179cee0d087f846acbb"
CASE_MANIFEST_SHA256 = "9668aa8623f5ff7d89ce59a7dfde17ec84c9dbe1c5c7de759f48ba7622f3ec4b"
SOURCE_PINS = {
    "runs/online-sampling/reject_sampling_pinned.txt": (
        "693a82df61172b330d8cfdb2dfface9e505b883a38a1e59106bf710e38390cb7"
    ),
    (
        "runs/task-prototype-raw-20261004-023750-f2ce3eec/native-source/"
        "srt/speculative/dflash_worker_v2.py"
    ): ("99a44f45747a2cfc69423193cf8d2745c9a4ac320e3c200e37fe46395208f91f"),
}


def canonical_hash(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def _vector(width: int, values: Mapping[int, float]) -> NDArray[np.float32]:
    row = np.zeros(width, np.float32)
    for token, mass in values.items():
        row[token] = mass
    return row


def _case(
    name: str,
    p: NDArray[np.float32],
    q: NDArray[np.float32],
    candidates: Sequence[int],
    coins: Sequence[float | np.float32],
    final_coin: float | np.float32,
    *,
    kind: str = "classic",
    robustness_only: bool = False,
) -> dict[str, Any]:
    block = p.shape[0]
    retrieve = [3, 1, 0, 2] if block == 4 else [2, 0, 1]
    result = dict(
        id=name,
        kind=kind,
        robustness_only=robustness_only,
        target_probs=np.asarray(p, np.float32).copy(),
        draft_probs=np.asarray(q, np.float32).copy(),
        candidates=np.asarray(candidates, np.int64),
        uniforms=np.asarray(coins, np.float32),
        final_uniform=np.asarray(final_coin, np.float32),
        retrieve_index=np.asarray(retrieve, np.int64),
    )
    for value in result.values():
        if isinstance(value, np.ndarray):
            value.flags.writeable = False
    return result


def cases() -> list[dict[str, Any]]:
    """Complete frozen 26-case C panel; each is one chain, no batch claim."""
    width = 8
    ordinary = _vector(width, {0: 0.25, 1: 0.125, 2: 0.125, 3: 0.125, 4: 0.125, 5: 0.125, 6: 0.125})
    proposal = _vector(width, {0: 0.5, 1: 0.25, 2: 0.125, 3: 0.125})
    bonus = _vector(width, {4: 0.125, 5: 0.25, 6: 0.625})
    p = np.stack([ordinary, ordinary, ordinary, bonus])
    q = np.tile(proposal, (3, 1))
    result = []
    for rejected in range(3):
        coins = [0.25] * 3
        coins[rejected] = 0.5
        result.append(_case(f"first-reject-{rejected}", p, q, [7, 0, 0, 0], coins, 0.5))
    # A changed unused coin must leave the first-rejection commit unchanged.
    result.append(
        _case(
            "first-reject-0-unused-coins",
            p,
            q,
            [7, 0, 0, 0],
            [0.5, 0, 1],
            0.5,
            kind="unused-coin-control",
            robustness_only=True,
        )
    )
    result.append(_case("full-accept-bonus", p, q, [7, 0, 0, 0], [0.25, 0.25, 0.25], 0.5))
    for position in range(3):
        for label, coin in [
            ("below", np.nextafter(np.float32(0.5), np.float32(0))),
            ("equal", np.float32(0.5)),
            ("above", np.nextafter(np.float32(0.5), np.float32(1))),
        ]:
            coins = [0.25] * 3
            coins[position] = coin
            result.append(
                _case(f"strict-accept-{position}-" + label, p, q, [7, 0, 0, 0], coins, 0.5)
            )
    for width in (4096, 4097, 8192, 248320):
        # For 4096 shift the second-tile mass into lane4094; other widths cross4096.
        tail = 4094 if width == 4096 else 4096
        p0 = _vector(width, {7: 0.25, 13: 0.25, 17: 0.0625, 4095: 0.125, tail: 0.3125})
        q0 = _vector(width, {7: 0.5, 13: 0.5})
        p1 = _vector(width, {31: 0.25, 32: 0.25, 33: 0.5})
        q1 = _vector(width, {31: 0.5, 32: 0.5})
        p2 = _vector(width, {1: 0.125, 34: 0.125, tail: 0.75})
        result.append(
            _case(
                f"wide-{width}-reject-first",
                np.stack([p0, p1, p2]),
                np.stack([q0, q1]),
                [0, 7, 31],
                [0.5, 0.25],
                0.75,
                kind="wide-residual",
            )
        )
        if width == 4097:
            for label, coins in [("reject-second", [0.25, 0.5]), ("full-accept", [0.25, 0.25])]:
                result.append(
                    _case(
                        "wide-4097-" + label,
                        np.stack([p0, p1, p2]),
                        np.stack([q0, q1]),
                        [0, 7, 31],
                        coins,
                        0.5,
                        kind="distinct-target-row",
                    )
                )
    # Exact residual CDF at .375 cumulative selects the first strictly later lane.
    for label, coin in [
        ("below", np.nextafter(np.float32(0.375), np.float32(0))),
        ("equal", np.float32(0.375)),
        ("above", np.nextafter(np.float32(0.375), np.float32(1))),
    ]:
        width = 4097
        p0 = _vector(width, {7: 0.25, 13: 0.25, 17: 0.0625, 4095: 0.125, 4096: 0.3125})
        q0 = _vector(width, {7: 0.5, 13: 0.5})
        p1 = _vector(width, {31: 0.25, 32: 0.25, 33: 0.5})
        result.append(
            _case(
                "strict-residual-" + label,
                np.stack([p0, p1, p1]),
                np.stack([q0, q0]),
                [0, 7, 7],
                [0.5, 0.25],
                coin,
                kind="residual-cdf-boundary",
            )
        )
    identical = _vector(8, {0: 0.5, 1: 0.5})
    result.append(
        _case(
            "identical-p-q-endpoint-one",
            np.tile(identical, (3, 1)),
            np.tile(identical, (2, 1)),
            [7, 0, 0],
            [1, 0],
            0.5,
            kind="degenerate-residual",
            robustness_only=True,
        )
    )
    for label, value in [("zero", 0.0), ("nan", float("nan"))]:
        invalid = _vector(8, {0: value, 1: 0.5, 2: 0.5})
        target = _vector(8, {0: 0.25, 1: 0.25, 2: 0.5})
        result.append(
            _case(
                "invalid-selected-q-" + label,
                np.tile(target, (3, 1)),
                np.tile(invalid, (2, 1)),
                [7, 0, 0],
                [0, 0.25],
                0.5,
                kind="invalid-q-guard",
                robustness_only=True,
            )
        )
    return result


def _fraction(value: float | np.float32) -> Fraction:
    return Fraction(float(value))


def expectation(case: Mapping[str, Any]) -> dict[str, Any]:
    """Exact rational scalar law/forced-coin expectation, not a CUDA simulation.

    Invalid q lanes are source-sanitized only in explicitly invalid guard cases.
    Zero residual has no mathematical draw: report the source fallback separately.
    """
    p, q = case["target_probs"], case["draft_probs"]
    coins = case["uniforms"]
    c = case["candidates"]
    gamma = len(c) - 1
    accepted = 0
    for position, token in enumerate(c[1:]):
        proposed = float(q[position, token])
        valid = math.isfinite(proposed) and 0 < proposed <= 1
        if not valid or not _fraction(coins[position]) < _fraction(p[position, token]) / _fraction(
            proposed
        ):
            break
        accepted += 1
    full = accepted == gamma
    weights = []
    for token in range(p.shape[1]):
        mass = _fraction(p[accepted, token])
        if not full:
            proposed = float(q[accepted, token])
            safe = (
                _fraction(proposed)
                if math.isfinite(proposed) and 0 <= proposed <= 1
                else Fraction(0)
            )
            mass = max(mass - safe, Fraction(0))
        weights.append(mass)
    total = sum(weights, Fraction(0))
    bonus = None
    if total:
        target = _fraction(case["final_uniform"]) * total
        # Independent exact interval construction; no tl.sum/cumsum model.
        intervals = []
        left = Fraction(0)
        for token, mass in enumerate(weights):
            if mass:
                intervals.append((token, left, left + mass))
            left += mass
        matched = [token for token, lower, upper in intervals if lower <= target < upper]
        if len(matched) != 1:
            raise ValueError("forced final coin lies outside exact normalized CDF")
        bonus = matched[0]
    prefix = c[1 : accepted + 1].tolist()
    fallback = p.shape[1] - 1 if not total else None
    effective_bonus = bonus if bonus is not None else fallback
    written = {
        str(int(case["retrieve_index"][i])): int(token)
        for i, token in enumerate(prefix + [effective_bonus])
    }
    return dict(
        accepted_len=accepted,
        full_acceptance=full,
        bonus_token=bonus,
        degenerate_residual=not bool(total),
        source_degenerate_fallback_token=fallback,
        mathematical_bonus_defined=bool(total),
        committed_tokens=prefix + [effective_bonus],
        expected_predicts_writes=written,
        final_weight_mass=str(total),
        normalized_final_support=[
            dict(token=i, mass=str(w / total)) for i, w in enumerate(weights) if w
        ]
        if total
        else [],
        valid_proposal_law_case=not case["robustness_only"],
        native_kernel_validated=False,
    )


def lifecycle_cases() -> list[dict[str, Any]]:
    """Worker B tests must invoke the actual bound method and free acceptance seam."""
    return [
        dict(
            id="A-success-alias",
            batch_size=1,
            gamma=2,
            vocab_size=4097,
            support_ids=[[7, 13], [31, 32]],
            q_bits=[[1056964608, 1056964608], [1056964608, 1056964608]],
            inject_exception=False,
            expected_capacity=1,
            alias_candidate_ids=True,
            mutate_alias_only_after_return=True,
            next_alias_support_ids=[[17, 4096], [33, 4095]],
        ),
        dict(
            id="B-success-disjoint-grow",
            batch_size=3,
            gamma=2,
            vocab_size=4097,
            support_ids=[[17, 4096], [33, 4095]],
            q_bits=[[1056964608, 1056964608], [1056964608, 1056964608]],
            inject_exception=False,
            expected_capacity=3,
            alias_candidate_ids=True,
            mutate_alias_only_after_return=True,
            next_alias_support_ids=[[7, 13], [31, 32]],
        ),
        dict(
            id="A-exception-shrink",
            batch_size=1,
            gamma=2,
            vocab_size=4097,
            support_ids=[[7, 13], [31, 32]],
            q_bits=[[1056964608, 1056964608], [1056964608, 1056964608]],
            inject_exception=True,
            expected_capacity=3,
            alias_candidate_ids=True,
            mutate_alias_only_after_return=True,
            next_alias_support_ids=[[17, 4096], [33, 4095]],
        ),
        dict(
            id="B-success-after-exception",
            batch_size=1,
            gamma=2,
            vocab_size=4097,
            support_ids=[[17, 4096], [33, 4095]],
            q_bits=[[1056964608, 1056964608], [1056964608, 1056964608]],
            inject_exception=False,
            expected_capacity=3,
            alias_candidate_ids=True,
            mutate_alias_only_after_return=True,
            next_alias_support_ids=[[7, 4096], [32, 4095]],
        ),
        dict(
            id="C-overlap-support",
            batch_size=1,
            gamma=2,
            vocab_size=4097,
            support_ids=[[7, 4096], [32, 4095]],
            q_bits=[[1056964608, 1056964608], [1056964608, 1056964608]],
            inject_exception=False,
            expected_capacity=3,
            alias_candidate_ids=True,
            mutate_alias_only_after_return=True,
            next_alias_support_ids=[[7, 4096], [32, 4095]],
        ),
        dict(
            id="C-repeated-support",
            batch_size=1,
            gamma=2,
            vocab_size=4097,
            support_ids=[[7, 4096], [32, 4095]],
            q_bits=[[1056964608, 1056964608], [1056964608, 1056964608]],
            inject_exception=False,
            expected_capacity=3,
            alias_candidate_ids=True,
            mutate_alias_only_after_return=True,
            next_alias_support_ids=[[7, 13], [31, 32]],
        ),
        dict(
            id="shape-reallocation",
            batch_size=1,
            gamma=2,
            vocab_size=8192,
            support_ids=[[7, 13], [31, 32]],
            q_bits=[[1056964608, 1056964608], [1056964608, 1056964608]],
            inject_exception=False,
            expected_capacity=6,
            alias_candidate_ids=True,
            mutate_alias_only_after_return=True,
            next_alias_support_ids=[[17, 4096], [33, 4095]],
        ),
    ]


def _array_record(value: NDArray[Any]) -> dict[str, Any]:
    a = np.asarray(value)
    record = dict(
        dtype=a.dtype.name,
        shape=list(a.shape),
        bytes_sha256=hashlib.sha256(a.tobytes()).hexdigest(),
    )
    if a.dtype == np.float32:
        encoded = a.view(np.uint32).reshape(-1)
        record["nonzero_bits"] = [[int(i), int(encoded[i])] for i in np.flatnonzero(encoded)]
    else:
        record["values"] = a.tolist()
    return record


def manifest() -> dict[str, Any]:
    records = []
    for case in cases():
        record = {k: v for k, v in case.items() if not isinstance(v, np.ndarray)}
        record.update(
            arrays={k: _array_record(v) for k, v in case.items() if isinstance(v, np.ndarray)},
            exact_expectation=expectation(case),
        )
        records.append(record)
    return dict(
        reference_commit=REFERENCE_COMMIT,
        source_pins=SOURCE_PINS,
        stageC=records,
        stageB=lifecycle_cases(),
        block_v=4096,
        thresholds=[1.0, 1.0],
        lifecycle_expectations=dict(
            entire_dense_buffer_zero_after_each_call=True,
            exception_propagates=True,
            observed_dense_q_matches_current_sparse_rows=True,
            alias_mutation_occurs_after_finally=True,
        ),
        native_rng_law_validated=False,
        native_kernel_validated=False,
        proposal_distribution_validated=False,
        full_target_law_established=False,
        oracle_scope="exact Fraction scalar intervals; FP32 dyadic fixtures; not native reductions",
        robustness_scope="invalid q and injected U=1 are outside valid proposal/native RNG law",
    )


finite_manifest = manifest


def audit_pinned_sources(root: str | Path) -> None:
    for relative, expected in SOURCE_PINS.items():
        actual = hashlib.sha256((Path(root) / relative).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError("pinned original source differs:" + relative)


if __name__ == "__main__":
    frozen = manifest()
    digest = canonical_hash(frozen)
    if digest != CASE_MANIFEST_SHA256:
        raise ValueError("frozen manifest differs")
    print(
        json.dumps(
            dict(
                stageC_cases=len(frozen["stageC"]),
                stageB_steps=len(frozen["stageB"]),
                case_manifest_sha256=digest,
                native_kernel_validated=False,
            )
        )
    )

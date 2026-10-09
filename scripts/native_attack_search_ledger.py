"""Durable attempt accounting for actual model scorer/ranker callbacks."""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any


class NativeLedger:
    def __init__(self, path: Path, *, exact_calls: int, gradient_calls: int, deadline: float):
        if (
            any(type(v) is not int or v < 0 for v in (exact_calls, gradient_calls))
            or type(deadline) not in (int, float)
            or not math.isfinite(deadline)
        ):
            raise ValueError("finite declared native budgets required")
        self.path, self.deadline = path, deadline
        self.limits = {"exact": exact_calls, "gradient": gradient_calls}
        self.used = {"exact": 0, "gradient": 0}
        self.seen: set[tuple[str, tuple[int, ...]]] = set()
        self.sequence = 0
        with path.open("x"):
            pass

    def note(self, event: dict[str, Any]) -> None:
        record = dict(
            event,
            sequence=self.sequence,
            implementation_scope="native_callback_accounting_not_parity_certificate",
        )
        with self.path.open("a") as stream:
            stream.write(json.dumps(record, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        self.sequence += 1

    def check_deadline(self) -> None:
        if time.monotonic() >= self.deadline:
            raise TimeoutError("shared native construction deadline exhausted")

    def run(
        self,
        kind: str,
        suffix: tuple[int, ...],
        action: Any,
        *,
        validate: Any = None,
        suffix_position: Any = None,
        sweep: Any = None,
    ) -> Any:
        self.check_deadline()
        if kind not in self.limits or self.used[kind] >= self.limits[kind]:
            raise RuntimeError("declared native call budget exhausted")
        self.used[kind] += 1
        repeated = (kind, suffix) in self.seen
        self.seen.add((kind, suffix))
        context = {
            "kind": kind,
            "suffix": list(suffix),
            "suffix_position": suffix_position,
            "sweep": sweep,
            "attempt": sum(self.used.values()),
        }
        self.note(
            dict(
                context,
                status="reserved",
                repeated=repeated,
                callback_role="actual_model_ranker"
                if kind == "gradient"
                else "actual_model_scorer",
            )
        )
        try:
            value = action()
            # Callbacks must save complete model tensor evidence independently,
            # then return a JSON scalar/ranking; opaque tensor results are refused.
            self.note(dict(context, status="returned", raw_result=value))
            if validate is not None:
                validate(value)
            self.check_deadline()
            self.note(dict(context, status="completed"))
            return value
        except BaseException as error:
            try:
                self.note(dict(context, status="failed", error=repr(error)))
            except BaseException as secondary:
                error.__dict__.setdefault("__notes__", []).append(
                    "Attempt evidence failure: " + repr(secondary)
                )
            raise


def adsd_coordinate_search(
    initial_suffix: tuple[int, ...],
    *,
    ranker: Any,
    scorer: Any,
    allowed: Any,
    ledger: NativeLedger,
    sweeps: int = 5,
    beam_width: int = 4,
    replacement_candidates: int = 8,
) -> Any:
    """Same coordinate-beam algorithm; reduced counts require a declared prototype."""
    from specdec_robustness.attacks.literature_objectives import sequential_beam

    if len(initial_suffix) != 5:
        raise ValueError("full ADSD five-token suffix required")
    result = sequential_beam(
        initial_suffix,
        sweeps=sweeps,
        beam_width=beam_width,
        replacement_candidates=replacement_candidates,
        rank_token_ids=ranker,
        score_suffix=scorer,
        candidate_allowed=allowed,
        ledger=ledger,
    )
    from dataclasses import replace

    return replace(
        result, implementation_scope="native_callbacks_not_native_parity_or_attack_success"
    )


def mistletoe_search(
    initial_suffix: tuple[int, ...],
    *,
    ranker: Any,
    scorer: Any,
    allowed: Any,
    ledger: NativeLedger,
    candidate_count: int,
    evaluation_count: int,
    sampling_seed: int,
    kl_bound: float,
    iterations: int = 50,
) -> dict[str, Any]:
    """Twenty-token adaptation with explicit iteration count, candidates and KL veto.

    The caller must freeze the paper-unspecified candidate count before querying.
    Ranker supplies candidates from the actual projected suffix gradient; scorer
    returns actual rejection surprisal and full clean-to-attacked preservation KL.
    """
    import random

    if (
        len(initial_suffix) != 20
        or type(candidate_count) is not int
        or candidate_count <= 0
        or type(evaluation_count) is not int
        or evaluation_count <= 0
        or type(sampling_seed) is not int
        or not math.isfinite(kl_bound)
        or kl_bound < 0
        or type(iterations) is not int
        or iterations <= 0
    ):
        raise ValueError("declared full Mistletoe adaptation settings required")
    rng = random.Random(sampling_seed)
    ledger.note(
        dict(
            status="mistletoe_sampling_contract",
            candidate_count=candidate_count,
            evaluation_count=evaluation_count,
            sampling_seed=sampling_seed,
            policy="uniform_with_replacement",
            iterations=iterations,
            reduced_from_published_iterations=iterations != 50,
        )
    )

    def validate(value: Any) -> None:
        if set(value) != {"rejection", "preservation"} or any(
            not isinstance(x, (float, int)) or isinstance(x, bool) or not math.isfinite(x)
            for x in value.values()
        ):
            raise ValueError("finite complete native objective values required")
        if value["preservation"] < -2e-5:
            raise ValueError("invalid negative forward KL")

    if not allowed(initial_suffix):
        raise ValueError("initial suffix violates frozen insertion/token constraints")
    current = initial_suffix
    value = ledger.run("exact", current, lambda: scorer(current), validate=validate)
    # The paper applies the KL veto to proposed updates, not initialization.
    # Keep an infeasible initial value visible rather than aborting its search.
    history = []
    for iteration in range(iterations):
        candidates = ledger.run(
            "gradient", current, lambda s=current: ranker(s), sweep=iteration + 1
        )
        if not isinstance(candidates, list) or len(candidates) != candidate_count:
            raise ValueError("frozen candidate count differs; no silent reduced search")
        # Appendix B selects the best feasible candidate in this iteration,
        # even when its score is below the incumbent. Only an all-vetoed batch
        # retains the incumbent. K proposals and B evaluations are independent.
        best, best_value, best_score = current, value, -math.inf
        sampled = [rng.randrange(candidate_count) for _ in range(evaluation_count)]
        ledger.note(
            dict(
                status="mistletoe_sampled_candidates",
                iteration=iteration + 1,
                candidate_indices=sampled,
            )
        )
        for candidate_index in sampled:
            proposed = candidates[candidate_index]
            proposed = tuple(proposed)
            if len(proposed) != 20 or any(type(t) is not int or t < 0 for t in proposed):
                raise ValueError("invalid discrete candidate")
            if not allowed(proposed):
                ledger.note({"status": "candidate_rejected", "suffix": list(proposed)})
                continue
            # Repeated candidates are charged too; no hidden cross-step cache.
            scored = ledger.run(
                "exact",
                proposed,
                lambda p=proposed: scorer(p),
                validate=validate,
                sweep=iteration + 1,
            )
            if scored["preservation"] > kl_bound:
                ledger.note({"status": "kl_veto", "suffix": list(proposed), "objective": scored})
            elif scored["rejection"] > best_score:
                best, best_value = proposed, scored
                best_score = scored["rejection"]
        current, value = best, best_value
        history.append({"iteration": iteration + 1, "suffix": list(current), "objective": value})
        ledger.note(dict(history[-1], status="mistletoe_step"))
        ledger.check_deadline()
    return {
        "suffix": current,
        "objective": value,
        "history": history,
        "final_kl_feasible": value["preservation"] <= kl_bound,
        "implementation_scope": "native_callbacks_not_native_parity_or_attack_success",
    }

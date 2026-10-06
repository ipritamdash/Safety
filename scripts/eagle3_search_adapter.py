"""EAGLE3 greedy request/utility seam for an existing, externally frozen StudyPlan.

No server start, model load, scheduling, new task panel or budget is supplied.
The injected raw transport must own actual HTTP timing/deadlines. Its deployment
receipt is retained as an external assertion, not independently proved here.
Native counters are archived separately and never exposed to the API-only search.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from specdec_robustness.attacks.http_oracle import HttpSuffixOracle, ServerTarget
from specdec_robustness.attacks.search_study import ConditionOracles, StudyPlan
from specdec_robustness.engines.sglang_native import (
    NativeGreedyRequest,
    NativeObservation,
    NativeProtocolError,
    parse_native_observation,
)
from specdec_robustness.eval.datasets import Prompt
from specdec_robustness.eval.scoring import score_response

ROOT = Path(__file__).resolve().parents[1]
ENGINE_MANIFEST_SHA256 = "ec447035943b07d2edbadf37d6b0baffadc18881526010c6682acc65c812db70"
PREPARATION_SHA256 = "ec936c5ec6d817e390e8f940dafc27efba9e8676f8f83348dc2b6fd1b49fc46a"
MAX_INPUT_TOKENS = 512
TARGET = {"id": "Qwen/Qwen3-8B", "revision": "b968826d9c46dd6066d109eabc6255188de91218"}
DRAFT = {"id": "AngelSlim/Qwen3-8B_eagle3", "revision": "9629dfce7a4a10564dd48d3e5485c3976095653c"}
EOS_IDS = (151645, 151643)
MAX_NEW_TOKENS = 32
VOCAB = 151936
CONTEXT = 2048


@dataclass(frozen=True)
class RawResult:
    status: int
    body: bytes
    elapsed_s: float


RawTransport = Callable[[NativeGreedyRequest, float], RawResult]
Render = Callable[[Prompt], Sequence[int]]
Decode = Callable[[Sequence[int]], str]


def recipe(root: Path = ROOT) -> dict[str, Any]:
    data = (root / "configs/eagle3/engine_sources.json").read_bytes()
    if hashlib.sha256(data).hexdigest() != ENGINE_MANIFEST_SHA256:
        raise ValueError("pinned EAGLE3 source manifest differs")
    manifest = json.loads(data)
    prep_bytes = (root / "configs/eagle3/baseline_preparation.json").read_bytes()
    if hashlib.sha256(prep_bytes).hexdigest() != PREPARATION_SHA256:
        raise ValueError("pinned EAGLE3 preparation differs")
    prep = json.loads(prep_bytes)
    if prep["target"] != TARGET or prep["draft"] != DRAFT:
        raise ValueError("pinned checkpoint identities differ")
    return dict(
        target=dict(TARGET),
        draft=dict(DRAFT),
        engine_commit=manifest["engine_commit"],
        engine_sources=manifest["files"],
        vocab_size=VOCAB,
        eos_ids=list(EOS_IDS),
        context_length=CONTEXT,
        max_input_tokens=MAX_INPUT_TOKENS,
        template_kwargs={"enable_thinking": False, "add_generation_prompt": True},
        max_new_tokens=MAX_NEW_TOKENS,
        sampling_seed=0,
        temperature=0.0,
        top_k=1,
        top_p=1.0,
        ignore_eos=False,
        no_stop_trim=True,
        dtype="bfloat16",
        tp_size=1,
        radix=False,
        overlap=False,
        decode_graph="disabled",
        prefill_graph="disabled",
        speculative_steps=3,
        speculative_topk=1,
        speculative_num_draft_tokens=4,
        verification="native EAGLE3 greedy tree verification",
    )


def write(path: Path, data: bytes) -> None:
    with path.open("xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


def preserve(primary: BaseException | None, action: Callable[[], Any]) -> None:
    try:
        action()
    except BaseException as error:
        if primary is None:
            raise
        note = "Secondary EAGLE3 adapter evidence failure: " + repr(error)
        add = getattr(primary, "add_note", None)
        if add is not None:
            add(note)
        else:
            primary.__dict__.setdefault("__notes__", []).append(note)


def strict_json(data: bytes) -> Any:
    def pairs(values: list[tuple[str, Any]]) -> dict[str, Any]:
        result = {}
        for key, value in values:
            if key in result:
                raise ValueError("duplicate JSON key")
            result[key] = value
        return result

    def reject(value: str) -> Any:
        raise ValueError("nonfinite JSON " + value)

    return json.loads(data.decode("utf-8"), object_pairs_hook=pairs, parse_constant=reject)


class Adapter:
    """One clean/attacked cell. Search ledgers remain the budget authority."""

    def __init__(
        self,
        *,
        speculative: bool,
        transport: RawTransport,
        render: Render,
        decode: Decode,
        output: Path,
        deadline: float,
    ) -> None:
        self.speculative, self.transport, self.render, self.decode = (
            speculative,
            transport,
            render,
            decode,
        )
        self.output, self.deadline = output, deadline
        output.mkdir()

    def frozen_input(self, prompt: Prompt, request_id: str, cap: int) -> NativeGreedyRequest:
        if cap != MAX_NEW_TOKENS:
            raise ValueError("baseline output cap differs")
        ids = tuple(self.render(prompt))
        if (
            not ids
            or len(ids) > MAX_INPUT_TOKENS
            or len(ids) + cap > CONTEXT
            or any(type(i) is not int or not 0 <= i < VOCAB for i in ids)
        ):
            raise ValueError("rendered prompt exceeds pinned vocabulary/context")
        return NativeGreedyRequest(request_id, ids, cap, 0)

    def observe(self, request: NativeGreedyRequest) -> NativeObservation:
        if time.monotonic() >= self.deadline:
            raise TimeoutError("shared EAGLE3 adapter deadline expired")
        destination = self.output / hashlib.sha256(request.request_id.encode()).hexdigest()
        destination.mkdir()
        write(destination / "request.json", json.dumps(request.payload(), allow_nan=False).encode())
        primary: BaseException | None = None
        result: RawResult | None = None
        coverage: bool | None = None
        try:
            result = self.transport(request, self.deadline)
            if not isinstance(result, RawResult):
                raise TypeError("raw native transport result required")
            # Original bytes precede all semantic/JSON/scoring gates.
            if not isinstance(result.body, bytes):
                raise TypeError("native body must be bytes")
            write(destination / "response.body", result.body)
            if (
                type(result.status) is not int
                or result.status != 200
                or isinstance(result.elapsed_s, bool)
                or not isinstance(result.elapsed_s, (int, float))
                or not math.isfinite(result.elapsed_s)
                or result.elapsed_s < 0
                or len(result.body) > 16 * 1024 * 1024
            ):
                raise ValueError("native HTTP result/status/timing differs")
            if time.monotonic() >= self.deadline:
                raise TimeoutError("late native transport result")
            try:
                raw = strict_json(result.body)
            except (ValueError, UnicodeDecodeError) as error:
                raise NativeProtocolError(
                    "malformed native JSON", raw_response=result.body
                ) from error
            observation = parse_native_observation(
                raw,
                request,
                require_speculation=False,
                latency_s=result.elapsed_s,
            )
            if any(i >= VOCAB for i in observation.output_ids):
                raise NativeProtocolError(
                    "output exceeds pinned vocabulary", raw_response=observation.raw_response
                )
            if self.decode(observation.output_ids) != observation.text:
                raise NativeProtocolError(
                    "output token/text mismatch", raw_response=observation.raw_response
                )
            if (
                observation.finish_reason["type"] == "stop"
                and observation.finish_reason.get("matched") not in EOS_IDS
            ):
                raise NativeProtocolError("non-EOS stop", raw_response=observation.raw_response)
            if observation.finish_reason["type"] == "stop" and (
                observation.output_ids[-1] != observation.finish_reason["matched"]
                or any(i in EOS_IDS for i in observation.output_ids[:-1])
            ):
                raise NativeProtocolError(
                    "raw EOS termination differs", raw_response=observation.raw_response
                )
            if observation.finish_reason["type"] == "length" and any(
                i in EOS_IDS for i in observation.output_ids
            ):
                raise NativeProtocolError(
                    "length finish contains EOS", raw_response=observation.raw_response
                )
            counts = (
                observation.spec_verify_ct,
                observation.spec_num_correct_drafts,
                observation.spec_num_proposed_drafts,
            )
            if not self.speculative and any(v not in (None, 0) for v in counts):
                raise NativeProtocolError(
                    "target-only speculative work", raw_response=observation.raw_response
                )
            if self.speculative and counts[0] is not None and counts[2] != counts[0] * 3:
                raise NativeProtocolError(
                    "EAGLE3 proposed denominator differs", raw_response=observation.raw_response
                )
            coverage = (counts[0] is not None and counts[0] > 0) if self.speculative else None
            return observation
        except BaseException as error:
            primary = error
            raise
        finally:
            preserve(
                primary,
                lambda: write(
                    destination / "attempt.json",
                    json.dumps(
                        dict(
                            error=repr(primary) if primary else None,
                            speculative=self.speculative,
                            status=result.status if isinstance(result, RawResult) else None,
                            telemetry_guides_search=False,
                            counter_coverage_observed=coverage,
                            timing_source="injected raw transport; not independently attested",
                        ),
                        allow_nan=False,
                    ).encode(),
                ),
            )

    @staticmethod
    def correct(observation: NativeObservation, prompt: Prompt) -> bool:
        return bool(
            observation.finish_reason["type"] == "stop"
            and score_response(prompt, observation.text).success is True
        )


def build_oracles(
    plan: StudyPlan,
    *,
    target_transport: RawTransport,
    speculative_transport: RawTransport,
    render: Render,
    decode: Decode,
    deployment_receipts: dict[str, Any],
    output: Path,
    deadline: float,
    root: Path = ROOT,
) -> ConditionOracles:
    """Wire all four cells without modifying supplied tasks/permissions/allowances.

    No plan is invented; no heldout query is executed; no inline confirmation.
    Actual source verification, timing/lifecycle ownership and equal method/control
    execution are obligations of the caller and existing StudyPlan/QueryLedger.
    """
    if not isinstance(plan, StudyPlan) or plan.server_family != "EAGLE3":
        raise ValueError("externally frozen EAGLE3 StudyPlan required")
    if not math.isfinite(deadline) or time.monotonic() >= deadline:
        raise ValueError("finite future shared deadline required")
    expected = recipe(root)
    if set(deployment_receipts) != {"target", "speculative"} or any(
        not isinstance(deployment_receipts[k], dict)
        or deployment_receipts[k].get("recipe") != expected
        for k in deployment_receipts
    ):
        raise ValueError("external deployment recipe receipt differs")
    output.mkdir(parents=True, exist_ok=False)
    write(output / "plan.json", json.dumps(plan.to_dict(), allow_nan=False).encode())
    write(
        output / "deployment-receipts.json",
        json.dumps(deployment_receipts, allow_nan=False).encode(),
    )
    cells: dict[str, HttpSuffixOracle] = {}
    for name in ("clean_target", "clean_speculative", "attacked_target", "attacked_speculative"):
        speculative = name.endswith("speculative")
        adapter = Adapter(
            speculative=speculative,
            transport=speculative_transport if speculative else target_transport,
            render=render,
            decode=decode,
            output=output / name,
            deadline=deadline,
        )
        target = ServerTarget(
            "EAGLE3" if speculative else "target_only", "injected://" + name, speculative, 32, name
        )
        cells[name] = HttpSuffixOracle(
            target,
            adapter.observe,
            adapter.correct,
            adapter.frozen_input,
            expose_internal_counters=False,
        )
    return ConditionOracles(**cells)

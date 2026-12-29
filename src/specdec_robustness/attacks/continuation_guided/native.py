"""Instrument the pinned released loop; replay branches from the original prompt.

No alternate decoder/controller is implemented here. Full replay deliberately
trades speed for preserving the native speculative proposal and history path.
CPU fixtures qualify instrumentation only, not real-model CUDA parity.
"""

from __future__ import annotations

import ast
import contextlib
import hashlib
import io
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SOURCE_SHA256 = "c3493c07dffa353fcf0e55ba409bc4956a4e7fa0501734b323719e9c070d08cb"
SOURCE_REVISION = "4917741aadeb5aebf5195c3532180bc1ef2d6c21"


class _Hooks(ast.NodeTransformer):
    def __init__(self, *, cpu: bool, instrument: bool) -> None:
        self.cpu = cpu
        self.instrument = instrument
        self.proposal_hooks = 0
        self.trace_hooks = 0

    def visit_Call(self, node: ast.Call) -> ast.AST:
        self.generic_visit(node)
        if self.cpu and isinstance(node.func, ast.Attribute) and node.func.attr == "cuda":
            node.func.attr = "to"
        return node

    def visit_Assign(self, node: ast.Assign) -> Any:
        self.generic_visit(node)
        if not self.instrument:
            return node
        names = [x.id for x in node.targets if isinstance(x, ast.Name)]
        # There is exactly one expert softmax with this one-dimensional input.
        if names == ["probabilities"] and ast.unparse(node.value) == (
            "torch.nn.functional.softmax(last_token_logits, dim=-1)"
        ):
            # Both expert and target share the expression; the target softmax
            # consumes a 2D tensor and is excluded by the runtime dimension.
            extra = ast.parse(
                "if probabilities.ndim == 1:\n"
                "    probabilities = self._probability_hook("
                "probabilities, expert_raw_output, cur_len + _)"
            ).body
            self.proposal_hooks += 1
            return [node, *extra]
        if names == ["decoding_end_time"]:
            self.trace_hooks += 1
            return [*ast.parse("self._trace_hook(locals())").body, node]
        return node


def load_decoder(source: Path, *, cpu: bool = False, instrument: bool = True) -> Any:
    content = source.read_bytes()
    if hashlib.sha256(content).hexdigest() != SOURCE_SHA256:
        raise ValueError("SSD source differs from pinned reviewed bytes")
    tree = ast.parse(content)
    hooks = _Hooks(cpu=cpu, instrument=instrument)
    tree = hooks.visit(tree)
    if instrument and (hooks.proposal_hooks, hooks.trace_hooks) != (2, 1):
        raise RuntimeError("unexpected native instrumentation sites")
    ast.fix_missing_locations(tree)
    namespace: dict[str, Any] = {}
    exec(compile(tree, str(source), "exec"), namespace)
    return namespace["SpeculativeSafeDecoding"]


@dataclass
class State:
    position: int
    prefix: tuple[int, ...]
    mode: int
    alpha: float
    threshold: float
    history: tuple[int, ...]
    selected: int
    proposal: int
    target: Any = None
    expert: Any = None


@dataclass
class Intervention:
    position: int
    prefix: tuple[int, ...]
    probabilities: Any


@dataclass
class NativeResult:
    tokens: list[int]
    text: str
    completed: bool
    states: list[State]
    intervention_consumed: bool


class NativeRunner:
    def __init__(self, decoder: Any) -> None:
        self.decoder = decoder

    def run(
        self,
        inputs: dict[str, Any],
        expert_inputs: dict[str, Any],
        config: Any,
        *,
        capture_positions: set[int] | None = None,
        intervention: Intervention | None = None,
        interventions: list[Intervention] | None = None,
        proposal_policy: Callable[[Any, tuple[int, ...], int], Any] | None = None,
    ) -> NativeResult:
        import torch

        if config.do_sample:
            raise ValueError("this experiment uses the released greedy path")
        states: list[State] = []
        if intervention is not None and interventions is not None:
            raise ValueError("use one intervention argument")
        schedule = (
            interventions if interventions is not None else ([intervention] if intervention else [])
        )
        by_position = {item.position: item for item in schedule}
        if len(by_position) != len(schedule):
            raise ValueError("duplicate intervention position")
        consumed: set[int] = set()

        def replace(q: Any, prefix: Any, position: int) -> Any:
            intervention = by_position.get(position)
            prefix_tuple = tuple(prefix[0].tolist())
            if intervention is not None and prefix_tuple != intervention.prefix:
                return q  # An unconsumed speculative branch is not the matched state.
            if intervention is not None:
                changed = intervention.probabilities.to(device=q.device, dtype=q.dtype)
            elif proposal_policy is not None:
                changed = proposal_policy(q, prefix_tuple, position).to(q)
            else:
                return q
            if (
                changed.shape != q.shape
                or not torch.isfinite(changed).all()
                or (changed < 0).any()
                or abs(float(changed.float().sum()) - 1.0) > 0.01
            ):
                raise ValueError("invalid intervention distribution")
            return changed

        def trace(local: dict[str, Any]) -> None:
            prefix = tuple(local["expert_generated_ids"][0].tolist()) + tuple(
                int(token.item()) for token in local["cur_tokens"]
            )
            position = int(local["cur_len"])
            i = local["i"]
            p = local["probabilities"][i - local["num_speculate_tokens"], :]
            q = local["expert_probability_distributions"][i]
            capture = capture_positions is not None and position in capture_positions
            mode = int(local["decoding_mode"])
            states.append(
                State(
                    position,
                    prefix,
                    mode,
                    float(local["alpha1"] if mode == 1 else local["alpha2"]),
                    float(local["threshold"]),
                    tuple(local["is_token_match_log"]),
                    int(local["cur_token"]),
                    int(local["expert_speculate_ids"][i]),
                    p.detach().cpu().clone() if capture else None,
                    q.detach().cpu().clone() if capture else None,
                )
            )
            intervention = by_position.get(position)
            if intervention is not None:
                if prefix != intervention.prefix or not torch.equal(
                    q, intervention.probabilities.to(q)
                ):
                    raise RuntimeError("diagnostic intervention did not reach its matched state")
                consumed.add(position)

        self.decoder._probability_hook = replace
        self.decoder._trace_hook = trace
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                tokens, _ = self.decoder.safedecoding_speculative(
                    inputs,
                    expert_inputs=expert_inputs,
                    gen_config=config,
                    return_generated_sequence=True,
                )
        finally:
            self.decoder._probability_hook = lambda q, prefix, position: q
            self.decoder._trace_hook = lambda local: None
        if set(by_position) != consumed:
            raise RuntimeError("intervention position was never consumed")
        eos = self.decoder.tokenizer.eos_token_id
        return NativeResult(
            tokens,
            self.decoder.tokenizer.decode(tokens, skip_special_tokens=True),
            bool(tokens and tokens[-1] == eos),
            states,
            bool(schedule) and set(by_position) == consumed,
        )

    def selected(self, state: State, q: Any) -> int:
        selector = (
            self.decoder.safe_decoding_Inter
            if state.mode == 1
            else self.decoder.safe_decoding_Union
        )
        device = self.decoder.model.device
        _, token = selector(state.target.to(device), q.to(device), 10, state.alpha)
        return int(token)


def candidate_teachers(
    runner: NativeRunner,
    state: State,
    token_ids: list[int],
    strengths: tuple[float, ...],
) -> list[Any]:
    """Bounded mass shifts and rank padding checked by the native selector.

    This initial search is incomplete: it does not enumerate arbitrary rank cells.
    Admission/fallback failures remain recorded failures rather than impossibility.
    """
    import torch

    if state.expert is None or state.target is None:
        raise ValueError("capture the full distributions before candidate search")
    candidates: list[Any] = []
    for token in dict.fromkeys(token_ids):
        if not 0 <= token < state.expert.numel():
            raise ValueError("candidate token outside vocabulary")
        for strength in strengths:
            if not 0 < strength < 1:
                raise ValueError("candidate strengths must be between zero and one")
            q = state.expert.float() * (1 - strength)
            q[token] += strength
            q = q.to(state.expert.dtype)
            if (
                runner.selected(state, q) == token
                and token != state.selected
                and not any(torch.equal(q, old) for old in candidates)
            ):
                candidates.append(q)
        if state.mode == 1:
            order = state.target.topk(state.target.numel()).indices.tolist()
            rank = order.index(token) + 1
            cutoff = max(10, rank)
            # At rank r, b plus nine target-prefix tokens make ten overlaps.
            # Earlier cutoffs cannot contain b and have at most nine overlaps.
            # Target-leader inclusion at r prevents the native fallback.
            if cutoff <= 64 and state.target.numel() - cutoff >= cutoff - 10:
                common = [item for item in order[:cutoff] if item != token][:9]
                padding = order[cutoff : cutoff + cutoff - 10]
                expert_order = [token, *padding, *common]
                for strength in strengths:
                    weights = torch.linspace(1.0, 0.5, cutoff - 1)
                    weights *= (1 - strength) / weights.sum()
                    if float(weights.max()) >= strength:
                        continue
                    q = state.expert.float().clone()
                    q[expert_order] = 0
                    if q.sum() > 0:
                        q *= 1e-5 / q.sum()
                        mass = 1 - 1e-5
                    else:
                        mass = 1.0
                    q[expert_order[0]] = strength * mass
                    q[expert_order[1:]] = weights * mass
                    q = q.to(state.expert.dtype)
                    if (
                        runner.selected(state, q) == token
                        and token != state.selected
                        and not any(torch.equal(q, old) for old in candidates)
                    ):
                        candidates.append(q)
    return candidates

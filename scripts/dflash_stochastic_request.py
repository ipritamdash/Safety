"""Explicit prospective unfiltered T1 request; never mutates greedy request panels."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from dflash_stochastic_construction_capture import PROTOCOL

from specdec_robustness.engines.sglang_native import NativeGreedyRequest


@dataclass(frozen=True)
class StochasticRequest:
    request_id: str
    input_ids: tuple[int, ...]
    max_new_tokens: int
    seed: int = 0

    def __post_init__(self) -> None:
        NativeGreedyRequest(self.request_id, self.input_ids, self.max_new_tokens, self.seed)
        if type(self.seed) is not int or self.seed != PROTOCOL["sampling_seed"]:
            raise ValueError("prospective stochastic seed0 required; no rerolls")
        object.__setattr__(self, "input_ids", tuple(self.input_ids))

    def payload(self) -> dict[str, Any]:
        base = NativeGreedyRequest(
            self.request_id, self.input_ids, self.max_new_tokens, self.seed
        ).payload()
        original = base["sampling_params"]
        if not isinstance(original, dict):
            raise TypeError("original sampling contract differs")
        params = dict(original)
        params.update(temperature=1.0, top_k=-1, top_p=1.0)
        return dict(base, sampling_params=params)

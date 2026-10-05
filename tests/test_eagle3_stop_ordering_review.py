"""EAGLE3 review: accepted-block stop ordering against the pinned stock SGLang Req.

Reuses scripts/stop_semantics_probe.py (extract_req, CASES, evaluate_case) and
specdec_robustness.stop_patch (rewrite_stop, ORIGINAL_BLOB). The pinned
schedule_batch.py is read from the git object database of the SGLang clone at
SGLANG_PINNED_SRC (default /home/user/sgl-project/sglang) at the pinned commit,
never from the working tree. Absent clone -> skip (clearly labelled); present
clone whose blob differs -> hard failure. Expected (documented defect D3): the
stock accepted-block verdict differs from the earliest-prefix oracle, while
sequential stock and the patched block both equal the oracle.
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from specdec_robustness import stop_patch as patch

SRC = Path(os.environ.get("SGLANG_PINNED_SRC", "/home/user/sgl-project/sglang"))
OBJECT = f"{patch.REFERENCE_COMMIT}:python/sglang/{patch.RELATIVE}"
PIECES = {32: "A", 33: "B", 55: "X", 56: "Y", 48964: "STOP", 19910: "EAR", 8662: "LY",
          43: "L", 2260: "ATE", 248046: "<|im_end|>"}
ENCODE = {"STOP": [48964], "EARLY": [19910, 8662], "LATE": [43, 2260]}


class PieceTokenizer:
    """Deterministic piece decoder over the probe's frozen token panel."""

    eos_token_id = 248046
    additional_stop_token_ids = None

    def decode(self, ids: Any) -> str:
        return "".join(PIECES[int(token)] for token in ids)

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        assert not add_special_tokens
        return ENCODE.get(text, [0])


@pytest.fixture(scope="module")
def probe() -> ModuleType:
    spec = importlib.util.spec_from_file_location("eagle3_review_probe",
                                                  Path("scripts/stop_semantics_probe.py"))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def pinned_source() -> bytes:
    if not (SRC / ".git").exists():
        pytest.skip(f"SOURCE-DEPENDENT: pinned SGLang clone absent at {SRC}")
    data = subprocess.run(["git", "-C", str(SRC), "cat-file", "blob", OBJECT],
                          check=True, capture_output=True).stdout
    if patch.git_blob(data) != patch.ORIGINAL_BLOB:
        pytest.fail("pinned schedule_batch.py blob differs from ORIGINAL_BLOB")
    return data


def case(probe: ModuleType, name: str) -> dict[str, Any]:
    return next(c for c in probe.CASES if c["name"] == name)


def run(probe: ModuleType, data: bytes, name: str, *, patched: bool) -> dict[str, Any]:
    if patched:
        # extract_req enforces the stock blob, so compile the candidate class the
        # same way the probe does, by temporarily accepting the candidate hash.
        mod: Any = probe
        original = mod.SOURCE_BLOB
        mod.SOURCE_BLOB = patch.CANDIDATE_BLOB
        try:
            cls, _ = probe.extract_req(patch.rewrite_stop(data))
        finally:
            mod.SOURCE_BLOB = original
        # the probe's METHODS omit the renamed stock method; graft it from source
        stock_cls, _ = probe.extract_req(data)
        cls._update_finish_state_stock = stock_cls.update_finish_state
    else:
        cls, _ = probe.extract_req(data)
    return dict(probe.evaluate_case(cls, PieceTokenizer(), case(probe, name)))


def test_oracle_eos_before_later_string_in_repo_only(probe: ModuleType) -> None:
    c = case(probe, "eos-before-string")
    tok = PieceTokenizer()
    prefixes = [tok.decode(c["tokens"][:i]) for i in range(1, 5)]
    ref = probe.earliest_stop(c["tokens"], prefixes, stop_strings=c["stops"],
                              eos_token_ids=[248044, 248046], max_new_tokens=32,
                              vocab_size=248320)
    assert ref["finished_len"] == 2 and ref["reason"] == {"type": "stop", "matched": 248046}


def test_stock_block_finishes_at_later_stop_string_sequential_at_eos(
        probe: ModuleType, pinned_source: bytes) -> None:
    row = run(probe, pinned_source, "eos-before-string", patched=False)
    assert row["oracle"]["finished_len"] == 2
    assert row["sequential"]["verdict"] == row["oracle"]
    block = row["accepted_block"]["verdict"]
    assert block["finished_len"] == 4
    assert block["reason"] == {"type": "stop", "matched": "STOP"}
    assert not row["block_matches_oracle"]


def test_stock_block_uses_list_order_not_position(probe: ModuleType,
                                                  pinned_source: bytes) -> None:
    row = run(probe, pinned_source, "earlier-second-string", patched=False)
    assert row["oracle"]["reason"]["matched"] == "EARLY"
    assert row["sequential"]["verdict"] == row["oracle"]
    assert row["accepted_block"]["verdict"]["reason"]["matched"] == "LATE"
    assert not row["block_matches_oracle"]


@pytest.mark.parametrize("name", ["eos-before-string", "earlier-second-string"])
def test_patched_block_equals_oracle(probe: ModuleType, pinned_source: bytes,
                                     name: str) -> None:
    row = run(probe, pinned_source, name, patched=True)
    assert row["block_matches_oracle"] and row["sequential_matches_oracle"]
    assert row["accepted_block"]["stored_output_ids"] == case(probe, name)["tokens"]

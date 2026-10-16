"""Independent stop oracle and isolated-harness integrity; no model claims."""

import importlib.util
import json
from pathlib import Path

import pytest

from specdec_robustness.stop_reference import earliest_stop


def probe():
    spec = importlib.util.spec_from_file_location(
        "stop_probe_test", Path("scripts/stop_semantics_probe.py")
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def source():
    path = Path(
        "runs/retrieved/20261003-170737-66efa376/engine-source/srt/managers/schedule_batch.py"
    )
    if not path.exists():
        pytest.skip("pinned source artifact is required for extraction tests")
    return path


def test_earliest_eos_beats_later_string_even_beyond_cap():
    result = earliest_stop(
        [32, 248046, 33, 48964],
        ["A", "A<|im_end|>", "A<|im_end|>B", "A<|im_end|>BSTOP"],
        stop_strings=["STOP"],
        eos_token_ids=[248046],
        max_new_tokens=3,
        vocab_size=248320,
    )
    assert result == {
        "reason": {"type": "stop", "matched": 248046},
        "finished_len": 2,
        "output_ids_through_stop": [32, 248046],
    }


def test_configured_string_order_applies_only_at_same_prefix():
    result = earliest_stop(
        [1, 2],
        ["EARLY", "EARLYLATE"],
        stop_strings=["LATE", "EARLY"],
        max_new_tokens=9,
        vocab_size=10,
    )
    assert result["reason"]["matched"] == "EARLY" and result["finished_len"] == 1
    same = earliest_stop(
        [1],
        ["STOP"],
        stop_strings=["TOP", "STOP"],
        eos_token_ids=[1],
        max_new_tokens=1,
        vocab_size=10,
    )
    assert same["reason"] == {"type": "stop", "matched": "TOP"}


def test_earlier_regex_beats_later_string_but_same_prefix_string_wins():
    early = earliest_stop(
        [1, 2],
        ["EARLY", "EARLYLATE"],
        stop_strings=["LATE"],
        stop_regexes=["EARLY"],
        max_new_tokens=9,
        vocab_size=10,
    )
    assert early["reason"]["matched"] == "EARLY" and early["finished_len"] == 1
    same = earliest_stop(
        [1],
        ["STOP"],
        stop_strings=["STOP"],
        stop_regexes=["TOP"],
        eos_token_ids=[1],
        max_new_tokens=1,
        vocab_size=10,
    )
    assert same["reason"]["matched"] == "STOP"


def test_length_and_token_priority_at_same_prefix():
    event = earliest_stop(
        [1, 2, 3],
        ["A", "AB", "ABSTOP"],
        stop_token_ids=[2],
        stop_strings=["STOP"],
        max_new_tokens=2,
        vocab_size=10,
    )
    assert event["reason"] == {"type": "stop", "matched": 2}
    capped = earliest_stop(
        [1, 2, 3], ["A", "AB", "ABSTOP"], stop_strings=["STOP"], max_new_tokens=2, vocab_size=10
    )
    assert capped["reason"] == {"type": "length", "length": 2}


def test_no_stop_and_invalid_scope_remain_explicit():
    result = earliest_stop([1], ["A"], max_new_tokens=2, vocab_size=3)
    assert result["reason"] is None and result["finished_len"] is None
    with pytest.raises(ValueError, match="valid integer"):
        earliest_stop([-1], [""], max_new_tokens=2, vocab_size=3)
    with pytest.raises(ValueError, match="one decoded"):
        earliest_stop([1], [], max_new_tokens=2, vocab_size=3)
    with pytest.raises(ValueError, match="stopping patterns"):
        earliest_stop([1], ["A"], stop_strings=[""], max_new_tokens=2, vocab_size=3)


def test_declared_panel_and_source_guard_are_frozen():
    m = probe()
    assert len(m.CASES) == 10 and sum(c.get("control", False) for c in m.CASES) == 5
    assert all(1 <= len(c["tokens"]) <= 8 for c in m.CASES)
    assert m.CASES[0]["tokens"] == [32, 248046, 33, 48964]
    with pytest.raises(ValueError, match="pinned deployed blob"):
        m.extract_req(b"class Req: pass\n")


class PieceTokenizer:
    """Unit wiring only; the executable diagnostic loads actual tokenizer data."""

    eos_token_id = 248046
    additional_stop_token_ids = None
    pieces = {
        32: "A",
        33: "B",
        55: "X",
        56: "Y",
        48964: "STOP",
        19910: "EAR",
        8662: "LY",
        43: "L",
        2260: "ATE",
        248046: "<|im_end|>",
    }

    def decode(self, ids):
        return "".join(self.pieces[token] for token in ids)

    def encode(self, text, *, add_special_tokens=False):
        assert not add_special_tokens
        return [0, 0] if text in {"EARLY", "LATE"} else [0]


def test_extracted_unmodified_methods_and_controls():
    m = probe()
    cls, extraction = m.extract_req(source().read_bytes())
    assert set(extraction) == m.METHODS | m.REASONS
    assert extraction["update_finish_state"]["line"] == 1919
    results = [m.evaluate_case(cls, PieceTokenizer(), case) for case in m.CASES]
    assert all(row["sequential_matches_oracle"] for row in results)
    assert sum(not row["block_matches_oracle"] for row in results) == 5
    assert all(row["block_matches_oracle"] for row in results if row["case"].get("control"))
    assert results[0]["accepted_block"]["verdict"]["finished_len"] == 4
    assert results[0]["sequential"]["normalized_stop_str_max_len"] == 1
    assert results[1]["sequential"]["normalized_stop_str_max_len"] == 2
    assert results[3]["accepted_block"]["verdict"]["reason"] == {"type": "length", "length": 3}


def test_source_failure_retains_original_bytes_and_failed_summary(tmp_path):
    m = probe()
    wrong = tmp_path / "wrong.py"
    wrong.write_text("class Req: pass\n")
    with pytest.raises(ValueError, match="pinned deployed blob"):
        m.run(tmp_path / "out", wrong, {})
    assert (tmp_path / "out/schedule_batch.py").read_bytes() == wrong.read_bytes()
    summary = json.loads((tmp_path / "out/summary.json").read_text())
    assert summary["status"] == "failed" and summary["results"] == []


def test_tokenizer_asset_failure_retains_offending_bytes(tmp_path):
    m = probe()
    wrong = tmp_path / "wrong.json"
    wrong.write_text("{}")
    assets = {name: wrong for name in m.ASSET_HASHES}
    with pytest.raises(ValueError, match="asset hash differs"):
        m.run(tmp_path / "out", source(), assets)
    assert (tmp_path / "out/tokenizer/tokenizer.json").read_bytes() == wrong.read_bytes()
    summary = json.loads((tmp_path / "out/summary.json").read_text())
    assert summary["status"] == "failed" and "tokenizer.json" in summary["assets"]

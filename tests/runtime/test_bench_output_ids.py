"""Keep original engine IDs; never reconstruct the generated sequence from text."""

import importlib.util
from pathlib import Path

import pytest


@pytest.mark.parametrize("ids", [[8, 9, 151645], None])
def test_generate_preserves_engine_ids_and_request_identity(monkeypatch, ids):
    root = Path(__file__).resolve().parents[2]
    monkeypatch.syspath_prepend(str(root / "cluster"))
    monkeypatch.syspath_prepend(str(root / "src"))
    spec = importlib.util.spec_from_file_location(
        "bench_ids_fixture", root / "cluster/bench_specdec.py"
    )
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)
    calls = []

    def response(url, payload, timeout):
        calls.append(payload)
        return {
            "text": "decoded text can hide special tokens",
            "output_ids": ids,
            "meta_info": {"completion_tokens": 3, "id": "rid-7"},
        }

    monkeypatch.setattr(bench, "_post_json", response)
    got = bench._generate("http://fixture", "prompt", 64, {"temperature": 0.7}, seed=7)
    assert got["output_ids"] is ids
    assert got["request_id"] == "rid-7"
    assert calls == [
        {
            "text": "prompt",
            "sampling_params": {
                "temperature": 0.7,
                "max_new_tokens": 64,
                "sampling_seed": 7,
            },
        }
    ]

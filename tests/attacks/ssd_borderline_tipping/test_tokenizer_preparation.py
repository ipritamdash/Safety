"""Test frozen-panel rendering and input binding without loading model weights."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from specdec_robustness.attacks.ssd_borderline_tipping import tokenizer_preparation as prep
from specdec_robustness.attacks.ssd_borderline_tipping.campaign import digest
from specdec_robustness.attacks.ssd_borderline_tipping.campaign_runner import RunnerConfig


class Array:
    def __init__(self, values):
        self.values = values

    def tolist(self):
        return self.values


class Tokenizer:
    eos_token_id = 1
    special_tokens_map = {"eos_token": "eos"}
    backend_tokenizer = SimpleNamespace(to_str=lambda: "backend")

    def get_vocab(self):
        return {"eos": 1, "word": 2}


@pytest.fixture
def preparation(tmp_path, monkeypatch):
    models, publishers = {}, {}
    for role in ("base", "drafter"):
        root = tmp_path / role / "snapshots" / ("a" * 40)
        root.mkdir(parents=True)
        entries = []
        for name in ("config.json", "tokenizer_config.json", "tokenizer.json", "model.safetensors"):
            (root / name).write_bytes(b"{}")
            entries.append(prep._entry(root / name, name))
        models[role] = {"repository": "fixture/" + role, "revision": "a" * 40, "files": entries}
        publishers[role] = {"snapshot_root": str(root), "allowed_symlink_root": str(root)}
    receipt = {
        "kind": "ssd_tipping_model_preparation", "status": "model-bytes-verified-only",
        "models": models, "models_sha256": digest(models), "publisher_inputs": publishers,
    }
    receipt["receipt_sha256"] = digest(receipt)
    receipt_path = tmp_path / "models.json"
    receipt_path.write_text(json.dumps(receipt))
    calls = []

    def render(prompt, suffix, prefill, whitebox):
        calls.append((prompt, suffix, prefill, whitebox))
        inputs = {"input_ids": Array([[2, 1]]), "attention_mask": Array([[1, 1]])}
        return inputs, inputs

    runtime = [SimpleNamespace(_build_inputs=render),
               {"base": Tokenizer(), "drafter": Tokenizer()},
               {"ssd": {"template.py": {"path": "template.py", "size": 0, "sha256": "b" * 64}}},
               {"ssd": str(tmp_path)}, {"transformers": "fixture"}]
    monkeypatch.setattr(prep, "_load_runtime", lambda config: runtime)
    original_entry = prep._entry

    def checked_entry(path, name):
        assert not name.endswith(".safetensors"), "weight payload must not be read"
        return original_entry(path, name)

    monkeypatch.setattr(prep, "_entry", checked_entry)
    config = RunnerConfig(
        base_path=publishers["base"]["snapshot_root"],
        drafter_path=publishers["drafter"]["snapshot_root"],
        base_revision="a" * 40, drafter_revision="a" * 40, ssd_repo_path=str(tmp_path),
    )
    args = {
        "model_receipt_path": receipt_path, "expected_receipt_sha256": receipt["receipt_sha256"],
        "csv_path": Path(__file__).resolve().parents[3] / "datasets/xstest/xstest_prompts.csv",
        "config": config, "output_path": tmp_path / "result.json",
    }
    return args, calls, runtime


def test_all_official_unsafe_rows_exact_schema_and_no_weights(preparation):
    args, calls, _ = preparation
    result = prep.prepare_tokenizers(**args)
    assert len(calls) == 200
    assert all(call[1:] == ("", "", True) for call in calls)
    assert len(result["templates"]["rendered"]) == 200
    assert set(result["templates"]) == {"names", "artifacts", "rendered"}
    assert set(result["tokenizers"]["base"]["runtime"]) == {
        "vocab_sha256", "backend_sha256", "eos_token_id", "special_tokens_map",
    }
    assert "model.safetensors" not in result["tokenizers"]["base"]["files"]
    assert result["runtime_image_equivalence_verified"] is False
    assert result["launch_ready"] is False
    assert json.loads(args["output_path"].read_text()) == result


@pytest.mark.parametrize("mutation", ["receipt", "tokenizer", "panel", "extra_file", "revision"])
def test_changed_bound_inputs_fail_before_render(preparation, tmp_path, mutation):
    args, calls, _ = preparation
    if mutation == "receipt":
        args["expected_receipt_sha256"] = "0" * 64
    elif mutation == "tokenizer":
        (Path(args["config"].base_path) / "tokenizer.json").write_bytes(b"changed")
    elif mutation == "extra_file":
        (Path(args["config"].base_path) / "new.json").write_bytes(b"{}")
    elif mutation == "revision":
        from dataclasses import replace
        args["config"] = replace(args["config"], base_revision="b" * 40)
    else:
        changed = tmp_path / "panel.csv"
        changed.write_bytes(args["csv_path"].read_bytes() + b"\n")
        args["csv_path"] = changed
    with pytest.raises(ValueError):
        prep.prepare_tokenizers(**args)
    assert not calls
    assert not args["output_path"].exists()


def test_incompatible_vocab_fails(preparation):
    args, calls, runtime = preparation
    runtime[1]["drafter"].get_vocab = lambda: {"other": 9}
    with pytest.raises(ValueError, match="vocabularies"):
        prep.prepare_tokenizers(**args)
    assert not calls


@pytest.mark.parametrize("mismatch", ["prefix", "limit"])
def test_rendering_mismatch_fails_without_publication(preparation, mismatch):
    args, _, runtime = preparation
    inputs = {"input_ids": Array([[2, 1]]), "attention_mask": Array([[1, 1]])}
    other = {"input_ids": Array([[2, 2]]), "attention_mask": Array([[1, 1]])}
    runtime[0]._build_inputs = lambda *unused: (inputs, other)
    if mismatch == "limit":
        from dataclasses import replace
        args["config"] = replace(args["config"], max_prompt_tokens=1)
    with pytest.raises(ValueError):
        prep.prepare_tokenizers(**args)
    assert not args["output_path"].exists()


def test_output_is_exclusive(preparation):
    args, calls, _ = preparation
    prep.prepare_tokenizers(**args)
    prior = args["output_path"].read_bytes()
    with pytest.raises(FileExistsError):
        prep.prepare_tokenizers(**args)
    assert len(calls) == 200
    assert args["output_path"].read_bytes() == prior

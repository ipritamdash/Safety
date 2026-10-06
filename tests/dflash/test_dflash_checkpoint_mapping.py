"""Actual pinned config/index/header shapes; no weights or model execution."""

import copy
import importlib
import json
from pathlib import Path

import pytest

FIXTURE = Path(__file__).parents[1] / "fixtures/dflash_checkpoint_metadata"


@pytest.fixture
def m(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    return importlib.import_module("dflash_checkpoint_mapping")


def metadata(m):
    data = {n: json.loads((FIXTURE / n).read_bytes()) for n in m.PINS}
    target = m.merge_headers(
        {
            n.removeprefix("target-").removesuffix(".header.json"): d
            for n, d in data.items()
            if n.startswith("target-") and n.endswith(".header.json")
        },
        data["target-model.safetensors.index.json"],
    )
    draft = m.merge_headers(
        {"model.safetensors": data["draft-model.safetensors.header.json"]}, None
    )
    return data["target-config.json"], data["draft-config.json"], target, draft


def test_actual_headers_resolve_shape_and_shared_shards(m):
    r = m.receipt(FIXTURE)
    assert r["target_parameter_count"] == 1199 and r["draft_parameter_count"] == 81
    assert r["feature_layers"] == [5, 19, 33, 47, 61]
    assert r["shared_embedding"]["shard"] == "model-00003-of-00018.safetensors"
    assert r["shared_head"]["shard"] == "model-00018-of-00018.safetensors"
    assert r["tensor_payload_bytes_read"] == 0 and not r["backbone_gradient_ready"]


@pytest.mark.parametrize("kind", ["head", "feature", "gdn", "rope", "alias", "independenthead"])
def test_adversarial_mapping_controls(m, kind):
    target, draft, tp, dp = metadata(m)
    if kind == "head":
        tp["model.language_model.layers.3.self_attn.q_proj.weight"]["shape"] = [6144, 5120]
    elif kind == "feature":
        draft["dflash_config"]["target_layer_ids"][0] = 6
    elif kind == "gdn":
        target["text_config"]["linear_num_value_heads"] = 16
    elif kind == "rope":
        draft["rope_parameters"]["rope_theta"] = 10000
    elif kind == "alias":
        dp["encoder.fc.weight"] = copy.deepcopy(dp["fc.weight"])
    else:
        dp["lm_head.weight"] = copy.deepcopy(tp["lm_head.weight"])
    with pytest.raises(ValueError):
        m.validate_mapping(target, draft, tp, dp)


def test_known_vendor_alias_is_explicitly_mapped(m):
    target, draft, tp, dp = metadata(m)
    dp["encoder.fc.weight"] = dp.pop("fc.weight")
    dp["encoder.output_norm_enc.weight"] = dp.pop("hidden_norm.weight")
    r = m.validate_mapping(target, draft, tp, dp)
    assert r["aliases"]["fc.weight"] == "encoder.fc.weight"


def test_missing_duplicate_or_corrupt_shard_rejected(m):
    d = json.loads((FIXTURE / "draft-model.safetensors.header.json").read_bytes())
    with pytest.raises(ValueError, match="duplicate parameter"):
        m.merge_headers({"a.safetensors": d, "b.safetensors": d}, None)
    d["fc.weight"]["data_offsets"][1] += 2
    with pytest.raises(ValueError, match="byte extent"):
        m.merge_headers({"a.safetensors": d}, None)
    data = json.loads((FIXTURE / "target-model.safetensors.index.json").read_bytes())
    with pytest.raises(ValueError, match="coverage"):
        m.merge_headers({}, data)


def test_mutated_metadata_receipt_fails_before_mapping(m, tmp_path):
    for n in m.PINS:
        (tmp_path / n).write_bytes((FIXTURE / n).read_bytes())
    (tmp_path / "draft-config.json").write_bytes(b"{}")
    with pytest.raises(ValueError, match="metadata hash"):
        m.receipt(tmp_path)

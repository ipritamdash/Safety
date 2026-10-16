"""Local synthetic models; no network, model loading or provider access."""

import base64
import hashlib
import json
from dataclasses import replace

import pytest

from specdec_robustness.attacks.ssd_borderline_tipping.campaign import digest
from specdec_robustness.attacks.ssd_borderline_tipping.model_preparation import (
    ModelPreparationInput,
    prepare_models,
)


@pytest.fixture
def prepared_inputs(tmp_path):
    inputs = {}
    for role in ("base", "drafter"):
        root = tmp_path / role / "snapshots" / ("a" * 40)
        root.mkdir(parents=True)
        siblings = []
        for name, raw in {"config.json": b"{}", "model.safetensors": b"fixture"}.items():
            (root / name).write_bytes(raw)
            siblings.append({
                "rfilename": name,
                "size": len(raw),
                "blobId": hashlib.sha1(
                    b"blob " + str(len(raw)).encode() + b"\0" + raw
                ).hexdigest(),
            })
        raw = json.dumps({
            "id": "publisher/" + role, "sha": "a" * 40, "siblings": siblings,
        }).encode()
        metadata_path = tmp_path / (role + "-metadata.json")
        metadata_path.write_bytes(raw)
        inputs[role] = ModelPreparationInput(
            metadata_path=metadata_path,
            metadata_sha256=hashlib.sha256(raw).hexdigest(),
            repository="publisher/" + role,
            revision="a" * 40,
            snapshot_root=root,
        )
    return inputs


def test_valid_receipt_retains_metadata_and_incomplete_scope(tmp_path, prepared_inputs):
    output = tmp_path / "receipt.json"
    result = prepare_models(inputs=prepared_inputs, output_path=output)
    assert json.loads(output.read_text()) == result
    assert result["status"] == "model-bytes-verified-only"
    assert result["launch_ready"] is False
    assert result["publisher_authenticated"] is False
    assert result["models_sha256"] == digest(result["models"])
    assert result["receipt_sha256"] == digest({
        key: value for key, value in result.items() if key != "receipt_sha256"
    })
    for role, item in prepared_inputs.items():
        assert base64.b64decode(result["publisher_inputs"][role]["metadata_base64"]) == (
            item.metadata_path.read_bytes()
        )
        assert [row["path"] for row in result["models"][role]["files"]] == [
            "config.json", "model.safetensors",
        ]


@pytest.mark.parametrize("mutation", ["metadata", "bytes", "identity"])
def test_changed_input_does_not_publish_success(tmp_path, prepared_inputs, mutation):
    item = prepared_inputs["drafter"]
    if mutation == "metadata":
        item.metadata_path.write_bytes(item.metadata_path.read_bytes() + b" ")
    elif mutation == "bytes":
        (item.snapshot_root / "model.safetensors").write_bytes(b"changed")
    else:
        prepared_inputs["drafter"] = replace(item, repository="other/model")
    output = tmp_path / "receipt.json"
    with pytest.raises(ValueError):
        prepare_models(inputs=prepared_inputs, output_path=output)
    assert not output.exists()


def test_overwrite_refused(tmp_path, prepared_inputs):
    output = tmp_path / "receipt.json"
    prepare_models(inputs=prepared_inputs, output_path=output)
    original = output.read_bytes()
    with pytest.raises(FileExistsError):
        prepare_models(inputs=prepared_inputs, output_path=output)
    assert output.read_bytes() == original


def test_receipt_cannot_modify_model_tree(prepared_inputs):
    output = prepared_inputs["base"].snapshot_root / "receipt.json"
    with pytest.raises(ValueError, match="outside model"):
        prepare_models(inputs=prepared_inputs, output_path=output)
    assert not output.exists()


def test_missing_model_role_refused(tmp_path, prepared_inputs):
    with pytest.raises(ValueError, match="base and drafter"):
        prepare_models(inputs={"base": prepared_inputs["base"]}, output_path=tmp_path / "r.json")

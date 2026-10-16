"""Local synthetic models; no network, model loading or provider access."""

import base64
import hashlib
import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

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


@pytest.fixture
def cli_config(tmp_path, prepared_inputs):
    document = {"schema_version": 1, "inputs": {}, "output_path": "receipt.json"}
    for role, item in prepared_inputs.items():
        document["inputs"][role] = {
            "metadata_path": item.metadata_path.relative_to(tmp_path).as_posix(),
            "metadata_sha256": item.metadata_sha256,
            "repository": item.repository,
            "revision": item.revision,
            "snapshot_root": item.snapshot_root.relative_to(tmp_path).as_posix(),
        }
    config = tmp_path / "config.json"
    config.write_text(json.dumps(document))
    return config, document


def run_cli(config, cwd):
    repository = Path(__file__).resolve().parents[3]
    return subprocess.run(
        [sys.executable, "-m",
         "specdec_robustness.attacks.ssd_borderline_tipping.model_preparation",
         "--config", str(config)],
        cwd=cwd,
        env={**os.environ, "PYTHONPATH": str(repository / "src")},
        text=True, capture_output=True, check=False,
    )


def test_cli_real_verifier_and_config_relative_paths(tmp_path, cli_config):
    config, _ = cli_config
    other_cwd = tmp_path / "unrelated-cwd"
    other_cwd.mkdir()
    result = run_cli(config, other_cwd)
    assert result.returncode == 0, result.stderr
    assert not result.stderr
    receipt = json.loads((tmp_path / "receipt.json").read_text())
    assert json.loads(result.stdout) == {
        "status": "model-bytes-verified-only", "launch_ready": False,
        "receipt_sha256": receipt["receipt_sha256"],
    }
    assert not (other_cwd / "receipt.json").exists()
    assert receipt["publisher_inputs"]["base"]["snapshot_root"].startswith(str(tmp_path))


@pytest.mark.parametrize("mutation", [
    "unknown_root", "unknown_model", "missing", "wrong_type", "duplicate",
    "invalid_json", "nan", "wrong_role", "boolean_version", "bad_path",
])
def test_cli_malformed_configuration_is_sanitized(tmp_path, cli_config, mutation):
    config, document = cli_config
    secret = "credential-value-never-report"
    if mutation == "unknown_root":
        document["token"] = secret
    elif mutation == "unknown_model":
        document["inputs"]["base"]["token"] = secret
    elif mutation == "missing":
        del document["inputs"]["base"]["metadata_sha256"]
    elif mutation == "wrong_type":
        document["inputs"]["base"]["frozen_files"] = secret
    elif mutation == "wrong_role":
        del document["inputs"]["drafter"]
    elif mutation == "boolean_version":
        document["schema_version"] = True
    elif mutation == "bad_path":
        document["inputs"]["base"]["metadata_path"] = {"token": secret}
    raw = json.dumps(document)
    if mutation == "duplicate":
        raw = raw.replace('"schema_version": 1', '"schema_version": 1, "schema_version": 1')
    elif mutation == "invalid_json":
        raw = secret
    elif mutation == "nan":
        raw = raw.replace('"schema_version": 1', '"schema_version": NaN')
    config.write_text(raw)
    result = run_cli(config, tmp_path)
    assert result.returncode == 1
    assert json.loads(result.stdout)["status"] == "failed"
    assert secret not in result.stdout + result.stderr
    assert not result.stderr
    assert not (tmp_path / "receipt.json").exists()


def test_cli_preserves_existing_receipt(tmp_path, cli_config):
    config, _ = cli_config
    assert run_cli(config, tmp_path).returncode == 0
    output = tmp_path / "receipt.json"
    original = output.read_bytes()
    result = run_cli(config, tmp_path)
    assert result.returncode == 1
    assert json.loads(result.stdout)["error_type"] == "FileExistsError"
    assert output.read_bytes() == original


def test_cli_real_verifier_rejects_changed_weight(tmp_path, cli_config, prepared_inputs):
    config, _ = cli_config
    (prepared_inputs["base"].snapshot_root / "model.safetensors").write_bytes(b"altered")
    result = run_cli(config, tmp_path)
    assert result.returncode == 1
    assert json.loads(result.stdout)["error_type"] == "ValueError"
    assert not (tmp_path / "receipt.json").exists()

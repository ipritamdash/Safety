from __future__ import annotations

import hashlib
import json
import struct
import time

import dflash_native_payload_evidence as m
import pytest


def fixture(tmp_path):
    root = tmp_path / "cached"
    root.mkdir()
    header = json.dumps({"x": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}}).encode()
    data = struct.pack("<Q", len(header)) + header + struct.pack("<ff", 0.5, 1.0)
    (root / "model.safetensors").write_bytes(data)
    expected = {
        "model.safetensors": {"sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}
    }
    args = {
        "repository": "incoai/Qwen3.8-27B-DFlash2",
        "revision": m.mapping.DRAFT_REVISION,
        "role": "draft",
        "header_pins": {"model.safetensors": hashlib.sha256(header).hexdigest()},
        "deadline": time.monotonic() + 30,
        "mode": "diagnostic_fixture",
    }
    return root, expected, args


def test_stream_full_bytes_shapes_and_no_fake_native_mode(tmp_path):
    root, expected, args = fixture(tmp_path)
    result = m.verify_cached_payloads(root, expected, output=tmp_path / "evidence", **args)
    assert result["all_tensor_payloads_hashed"] and not result["native_forward_verified"]
    assert result["parameters"]["x"]["shape"] == [2]
    with pytest.raises(ValueError, match="actual pinned"):
        m.verify_cached_payloads(
            root, expected, output=tmp_path / "native", **dict(args, mode="native_metadata")
        )


def test_payload_corruption_and_inventory_are_not_metadata_pass(tmp_path):
    root, expected, args = fixture(tmp_path)
    raw = (root / "model.safetensors").read_bytes()
    (root / "model.safetensors").write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
    with pytest.raises(ValueError, match="payload differs"):
        m.verify_cached_payloads(root, expected, output=tmp_path / "corrupt", **args)
    failure = json.loads((tmp_path / "corrupt/failure.json").read_bytes())
    assert failure["active_file"] == "model.safetensors" and len(failure["completed_files"]) == 1
    (root / "unexpected").write_bytes(b"x")
    with pytest.raises(ValueError, match="inventory"):
        m.verify_cached_payloads(root, expected, output=tmp_path / "extra", **args)


def test_deadline_and_symlink_fail_loudly(tmp_path):
    root, expected, args = fixture(tmp_path)
    with pytest.raises(TimeoutError):
        m.verify_cached_payloads(
            root, expected, output=tmp_path / "expired", **dict(args, deadline=time.monotonic() - 1)
        )
    (root / "alias").symlink_to(root / "model.safetensors")
    with pytest.raises(ValueError, match="symlink"):
        m.verify_cached_payloads(root, expected, output=tmp_path / "symlink", **args)


def test_loaded_export_retains_bf16_bits_and_prior_outputs(tmp_path):
    torch = pytest.importorskip("torch")
    x = torch.tensor([0.5, 1.25], dtype=torch.bfloat16)
    result = m.export_loaded_tensors(
        {"x": x}, {"x": (2,)}, output=tmp_path / "loaded", deadline=time.monotonic() + 30
    )
    assert (
        result["tensors"][0]["sha256"]
        == hashlib.sha256(x.view(torch.uint8).numpy().tobytes()).hexdigest()
    )
    error = RuntimeError("native export failure")

    def fail(name):
        if name == "z":
            raise error

    with pytest.raises(RuntimeError) as captured:
        m.export_loaded_tensors(
            {"x": x, "z": x},
            {"x": (2,), "z": (2,)},
            output=tmp_path / "failed",
            deadline=time.monotonic() + 30,
            before_tensor=fail,
        )
    assert captured.value is error
    assert len(json.loads((tmp_path / "failed/failure.json").read_bytes())["completed"]) == 1


def test_per_tensor_bytes_link_no_dtype_cast_or_subset_overclaim(tmp_path):
    torch = pytest.importorskip("torch")
    root, expected, args = fixture(tmp_path)
    actual = m.verify_cached_payloads(root, expected, output=tmp_path / "payload", **args)
    x = torch.tensor([0.5, 1.0], dtype=torch.float32, requires_grad=True)
    loaded = m.export_loaded_tensors(
        {"x": x}, {"x": (2,)}, output=tmp_path / "loaded", deadline=time.monotonic() + 30
    )
    linked = m.link_loaded_tensor_hashes(actual, loaded, ("x",))
    assert (
        linked["declared_active_payload_link_verified"]
        and linked["full_checkpoint_loaded_verified"]
    )
    assert (
        actual["tensor_payloads"]["x"]["sha256"]
        == hashlib.sha256(struct.pack("<ff", 0.5, 1.0)).hexdigest()
    )
    loaded["tensors"][0]["dtype"] = "torch.bfloat16"
    assert not m.link_loaded_tensor_hashes(actual, loaded, ("x",))[
        "declared_active_payload_link_verified"
    ]

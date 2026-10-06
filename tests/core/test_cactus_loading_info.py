"""Actual pinned HF CPU loading metadata and its lossless evidence representation."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import pytest

from specdec_robustness import cactus_model_integration as m
from specdec_robustness.subliminal_collection import canonical


def empty_info() -> dict[str, Any]:
    return dict(missing_keys=set(), unexpected_keys=set(), mismatched_keys=set(), error_msgs=[])


def decode_node(node: dict[str, Any]) -> Any:
    name = node["python_type"]
    if name in {"builtins.str", "builtins.int"}:
        return node["value"]
    items = [decode_node(item) for item in node["items"]]
    if name == "builtins.tuple":
        return tuple(items)
    if name == "builtins.set":
        return set(items)
    if name == "builtins.list":
        return items
    if name == "torch.Size":
        return pytest.importorskip("torch").Size(items)
    raise AssertionError("unrecognized evidence type")


def decoded(record: dict[str, Any]) -> dict[str, Any]:
    assert record["python_type"] == "builtins.dict"
    return {key: decode_node(record["fields"][key]) for key in record["field_order"]}


def test_metadata_roundtrip_is_stable_and_does_not_mutate_native_collections() -> None:
    info: dict[str, Any] = dict(
        missing_keys={"z", "a"},
        unexpected_keys={"u"},
        mismatched_keys={("weight", (3, 4), (5, 6))},
        error_msgs=["first", "first", "last"],
    )
    before = {key: value.copy() for key, value in info.items()}
    encoded = m.loading_info_record(info)
    restored = decoded(json.loads(json.dumps(encoded, allow_nan=False)))
    assert info == before == restored
    assert list(restored) == list(info)
    assert all(type(restored[key]) is type(value) for key, value in info.items())
    same = dict(info, missing_keys=set(reversed(sorted(info["missing_keys"]))))
    assert json.dumps(m.loading_info_record(same), sort_keys=True) == json.dumps(
        encoded, sort_keys=True
    )
    mismatch = next(iter(restored["mismatched_keys"]))
    assert type(mismatch) is tuple and type(mismatch[1]) is tuple
    assert restored["error_msgs"] == ["first", "first", "last"]


@pytest.mark.parametrize(
    "key,value",
    [
        ("missing_keys", []),
        ("unexpected_keys", frozenset()),
        ("missing_keys", {None}),
        ("missing_keys", {float("nan")}),
        ("error_msgs", {"error"}),
        ("error_msgs", [object()]),
        ("mismatched_keys", {("w", (True,), (1,))}),
        ("mismatched_keys", {("w", (float("inf"),), (1,))}),
        ("mismatched_keys", {("w", (1.0,), (1,))}),
        ("mismatched_keys", {("w", (1,), (1,), "extra")}),
    ],
)
def test_unreviewed_types_and_nonfinite_values_are_rejected(key: str, value: Any) -> None:
    info = empty_info()
    info[key] = value
    with pytest.raises(ValueError, match="native"):
        m.loading_info_record(info)


@pytest.mark.parametrize("alteration", ["extra", "missing", "subclass"])
def test_exact_native_schema_is_required(alteration: str) -> None:
    info = empty_info()
    if alteration == "extra":
        info["extra"] = object()
    elif alteration == "missing":
        del info["error_msgs"]
    else:

        class MappingSubclass(dict[str, Any]):
            pass

        info = MappingSubclass(info)
    with pytest.raises(ValueError, match="four-field dictionary"):
        m.loading_info_record(info)


@pytest.fixture
def native(tmp_path: Path) -> Any:
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    safe = pytest.importorskip("safetensors.torch")
    if torch.__version__ != "2.13.0" or transformers.__version__ != "5.5.3":
        pytest.skip("actual loading controls require reviewed CPU Torch2.13/Transformers5.5.3")
    m.source_guard(production_cuda=False)
    config = transformers.Qwen3Config(
        vocab_size=16,
        hidden_size=16,
        intermediate_size=24,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        attention_dropout=0.0,
    )
    config._attn_implementation = "eager"
    model = transformers.Qwen3ForCausalLM(config).eval().requires_grad_(False)
    snapshot = tmp_path / "tiny-checkpoint"
    model.save_pretrained(snapshot, safe_serialization=True)
    return torch, transformers, safe, snapshot


@pytest.mark.parametrize("kind", ["clean", "missing_unexpected", "mismatched"])
def test_actual_hf_saved_checkpoint_returns_sets_and_roundtrips_all_types(
    native: Any, kind: str
) -> None:
    torch, transformers, safe, snapshot = native
    key = "model.layers.0.self_attn.q_proj.weight"
    if kind != "clean":
        data = safe.load_file(str(snapshot / "model.safetensors"))
        if kind == "missing_unexpected":
            del data[key]
            data["unexpected_cpu_control.weight"] = torch.ones(2)
        else:
            data[key] = data[key][:, :-1].contiguous()
        safe.save_file(data, str(snapshot / "model.safetensors"), metadata={"format": "pt"})
    # Only the mismatch diagnostic uses ignore_mismatched_sizes to obtain its native
    # metadata. The production loader keeps the strict default and unchanged gate.
    model, info = transformers.AutoModelForCausalLM.from_pretrained(
        str(snapshot),
        local_files_only=True,
        token=False,
        trust_remote_code=False,
        dtype=torch.bfloat16,
        attn_implementation="eager",
        use_kernels=False,
        use_safetensors=True,
        output_loading_info=True,
        ignore_mismatched_sizes=kind == "mismatched",
    )
    assert next(model.parameters()).device.type == "cpu"
    assert all(type(info[k]) is set for k in ("missing_keys", "unexpected_keys", "mismatched_keys"))
    assert type(info["error_msgs"]) is list
    with pytest.raises(TypeError, match="set"):
        json.dumps(info)  # Actual former production failure, not invented metadata.
    restored = decoded(json.loads(json.dumps(m.loading_info_record(info), allow_nan=False)))
    assert restored == info and list(restored) == list(info)
    if kind == "clean":
        assert all(not value for value in info.values())
    elif kind == "missing_unexpected":
        assert key in restored["missing_keys"]
        assert restored["unexpected_keys"] == {"unexpected_cpu_control.weight"}
    else:
        original, recovered = (
            next(iter(info["mismatched_keys"])),
            next(iter(restored["mismatched_keys"])),
        )
        assert original[0] == recovered[0] == key
        assert all(type(a) is type(b) for a, b in zip(original, recovered, strict=True))
        assert type(recovered[1]) is torch.Size and type(recovered[2]) is torch.Size


@pytest.mark.parametrize("missing", [False, True])
def test_loader_writes_actual_hf_metadata_then_keeps_original_raw_gate(
    native: Any,
    monkeypatch: Any,
    tmp_path: Path,
    missing: bool,
) -> None:
    torch, transformers, safe, snapshot = native
    if missing:
        weights = safe.load_file(str(snapshot / "model.safetensors"))
        del weights["model.layers.0.self_attn.q_proj.weight"]
        safe.save_file(weights, str(snapshot / "model.safetensors"), metadata={"format": "pt"})
    files = {
        p.name: dict(bytes=p.stat().st_size, sha256=hashlib.sha256(p.read_bytes()).hexdigest())
        for p in snapshot.iterdir()
        if p.is_file()
    }
    binding = dict(
        models={
            "draft": dict(
                id="Qwen/Qwen3-0.6B",
                revision="c1899de289a04d12100db370d81485cdf75e47ca",
                files=files,
            ),
            "target": dict(
                id="Qwen/Qwen3-8B", revision="b968826d9c46dd6066d109eabc6255188de91218", files=files
            ),
        }
    )
    original_guard = m.source_guard
    monkeypatch.setattr(m, "source_guard", lambda **kw: original_guard(production_cuda=False))
    original_loader = transformers.AutoModelForCausalLM.from_pretrained
    observed = []
    cuda_boundary = []

    def load(*args: Any, **kwargs: Any) -> Any:
        assert "ignore_mismatched_sizes" not in kwargs
        model, info = original_loader(*args, **kwargs)
        observed.append(info)

        def stop_before_cuda(device: str) -> None:
            cuda_boundary.append(device)
            raise RuntimeError("explicit test stop before CUDA transfer")

        model.to = stop_before_cuda
        return model, info

    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", load)
    destination = tmp_path / "native-loader-control"
    expected = "checkpoint was not loaded exactly" if missing else "explicit test stop before CUDA"
    with pytest.raises((ValueError, RuntimeError), match=expected):
        m.load_native_pair(
            binding,
            canonical(binding),
            dict(draft=snapshot, target=snapshot),
            destination,
            time.monotonic() + 30,
        )
    assert len(observed) == 1
    record = json.loads((destination / "draft-loading-info.json").read_bytes())
    assert decoded(record) == observed[0]
    assert bool(observed[0]["missing_keys"]) is missing
    assert cuda_boundary == ([] if missing else ["cuda:0"])
    status = json.loads((destination / "status.json").read_bytes())
    assert status["status"] == "failed" and status["loaded_roles"] == []

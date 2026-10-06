from __future__ import annotations

import hashlib
import json
import time
from types import SimpleNamespace

import dflash_native_forward_evidence as m
import pytest


def test_fixed_comparison_panel_and_no_shortening():
    doc = m.panel((1, 2, 3))
    assert [r["prefix_length"] for r in doc["cases"]] == [8, 15, 2047, 2048, 2055, 8]
    assert len(doc["cases"]) == 6 and doc["causal"] is False
    assert doc["cases"][-1]["perturbation"] == {"proposal_slot": 7, "channel": 0, "delta": 2**-10}
    assert not doc["native_executed"]
    with pytest.raises(ValueError):
        m.panel(())


def test_native_rotary_capture_and_qkv_branch_inputs(monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(m, "source_guard", lambda *args: None)

    class Attention(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.qkv_proj = torch.nn.Identity()
            self.attn = torch.nn.Identity()
            self.rotary_emb = SimpleNamespace(cos_sin_cache=torch.tensor([[1.0, 0.0]]))
            self.use_table_qk_norm_rope = True

        def forward(self, *, positions, hidden_states):
            projected = self.qkv_proj(hidden_states)
            projected.add_(4)  # Model the native in-place normalization/rotary write.
            return projected

    layers = []
    for _ in range(5):
        layer = torch.nn.Module()
        layer.input_layernorm = torch.nn.Identity()
        layer.post_attention_layernorm = torch.nn.Identity()
        layer.self_attn = Attention()
        layers.append(layer)
    model = SimpleNamespace(
        layers=layers,
        fc=torch.nn.Identity(),
        hidden_norm=torch.nn.Identity(),
        norm=torch.nn.Identity(),
    )
    import dflash_native_forward_observer as observer

    raw_recorder = m.Recorder(tmp_path / "raw", time.monotonic() + 60)
    recorder = observer.Values(raw_recorder)
    values = recorder.values
    with m.NativeDraftHooks(model, recorder, None, {}, lambda *args: {}, graphs_disabled=True):
        layers[0].self_attn(
            positions=torch.tensor([0]), hidden_states=torch.ones(1, 2, dtype=torch.bfloat16)
        )
        layers[1].self_attn(
            positions=torch.tensor([0]), hidden_states=torch.ones(1, 2, dtype=torch.float32)
        )
    assert values["layer0.table_qk_norm_rope_branch_predicate"].item() is True
    assert values["layer1.table_qk_norm_rope_branch_predicate"].item() is False
    layers[0].self_attn.rotary_emb.cos_sin_cache.zero_()
    assert values["layer0.rotary_cos_sin_cache"][0, 0] == 1
    assert torch.equal(
        values["layer0.qkv_before_norm_rope"], torch.ones(1, 2, dtype=torch.bfloat16)
    )
    import numpy as np

    for row in raw_recorder.rows:
        saved = np.load(raw_recorder.output / row["path"], allow_pickle=False)
        assert hashlib.sha256(saved.tobytes()).hexdigest() == row["sha256"]
        assert saved.tobytes() == values[row["name"]].view(torch.uint8).numpy().tobytes()
        sidecar = json.loads(
            (raw_recorder.output / row["path"].replace(".npy", ".json")).read_text()
        )
        assert sidecar == row
    assert not layers[0].self_attn._forward_pre_hooks
    assert not layers[0].self_attn.qkv_proj._forward_hooks


def test_actual_pool_snapshot_map_and_stale_proposal_slots():
    torch = pytest.importorskip("torch")
    physical = torch.arange(16) * 2
    target_map = physical[None, :]
    draft_map = physical[None, :].clone()
    kpool = torch.arange(40 * 8 * 128, dtype=torch.float32).reshape(40, 8, 128)
    vpool = kpool + 1
    runner = SimpleNamespace(
        req_to_token_pool=SimpleNamespace(req_to_token=draft_map),
        token_to_kv_pool=SimpleNamespace(get_kv_buffer=lambda layer: (kpool, vpool)),
    )
    batch = SimpleNamespace(
        batch_size=1,
        req_pool_indices=torch.tensor([0]),
        seq_lens=torch.tensor([8]),
        out_cache_loc=physical[8:],
    )
    current_k = torch.full((8, 1024), -0.5)
    current_v = current_k + 2
    snap = m.visible_kv_snapshot(
        runner, target_map, batch, torch.arange(8, 16), 0, current_k, current_v
    )
    assert torch.equal(snap["keys"][:8], kpool[physical[:8]])
    assert torch.equal(snap["keys"][8:], current_k.reshape(8, 8, 128))
    assert torch.equal(snap["key_positions"], torch.arange(16))
    assert not torch.equal(snap["keys"][8:], kpool[physical[8:]])
    draft_map[0, 0] = 1
    with pytest.raises(ValueError, match="physical prefix mapping"):
        m.visible_kv_snapshot(
            runner, target_map, batch, torch.arange(8, 16), 0, current_k, current_v
        )


def test_exact_bits_not_tolerance_and_raw_before_eager_failure(tmp_path):
    torch = pytest.importorskip("torch")
    x = torch.tensor([1.0, 2.0])
    comparison = m.compare(x, x.double())
    assert comparison["max_abs"] == 0.0 and not comparison["exact_equal"]
    x2 = x.clone()
    x2[0] = torch.nextafter(x2[0], torch.tensor(float("inf")))
    assert not m.compare(x, x2)["exact_equal"]
    error = RuntimeError("eager failed")

    def native(recorder):
        recorder.tensor("actual.native.prenorm", x)
        return {"hidden": x}

    def fail(native):
        raise error

    with pytest.raises(RuntimeError) as caught:
        m.comparison_attempt(
            {"id": "fixture"},
            native,
            fail,
            output=tmp_path / "evidence",
            deadline=time.monotonic() + 30,
            required_names=("hidden",),
            mode="diagnostic_fixture",
        )
    assert caught.value is error
    failure = json.loads((tmp_path / "evidence/failure.json").read_bytes())
    assert failure["stage"] == "eager" and [r["name"] for r in failure["captured"]] == [
        "actual.native.prenorm",
        "native_return.hidden",
    ]
    assert len(list((tmp_path / "evidence").glob("*.npy"))) == 2


def test_missing_coverage_and_evidence_failure_preserve_native_primary(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    x = torch.tensor([1.0])
    result = m.comparison_attempt(
        {"id": "fixture"},
        lambda r: {"hidden": x},
        lambda n: {"hidden": x},
        output=tmp_path / "missing",
        deadline=time.monotonic() + 30,
        required_names=("hidden", "visible_kv"),
        mode="diagnostic_fixture",
    )
    assert not result["complete_tensor_coverage"] and not result["exact_forward_equal"]
    native_error = RuntimeError("native primary")

    def native(recorder):
        raise native_error

    def io(*args, **kwargs):
        raise OSError("archive secondary")

    monkeypatch.setattr(m.payload, "write", io)
    with pytest.raises(RuntimeError) as caught:
        m.comparison_attempt(
            {"id": "fixture"},
            native,
            lambda n: {},
            output=tmp_path / "failed",
            deadline=time.monotonic() + 30,
            required_names=("hidden",),
            mode="diagnostic_fixture",
        )
    assert caught.value is native_error and any(
        "archive secondary" in note for note in native_error.__notes__
    )


def test_source_guard_hash_and_outside_package(tmp_path):
    class Fixture:
        pass

    import inspect

    path = __import__("pathlib").Path(inspect.getfile(Fixture))
    expected = hashlib.sha256(path.read_bytes()).hexdigest()
    m.source_guard(Fixture(), path.parent, {path.name: expected})
    with pytest.raises(ValueError, match="source differs"):
        m.source_guard(Fixture(), path.parent, {path.name: "0" * 64})
    with pytest.raises(ValueError, match="outside"):
        m.source_guard(Fixture(), tmp_path, {path.name: expected})


def test_hook_teardown_attempts_all_handles_preserves_primary():
    hooks = object.__new__(m.NativeDraftHooks)
    attempts = []
    error = RuntimeError("cleanup first")

    class Handle:
        def __init__(self, name, fail=False):
            self.name, self.fail = name, fail

        def remove(self):
            attempts.append(self.name)
            if self.fail:
                raise error

    hooks.handles = [Handle("first"), Handle("second", True)]
    with pytest.raises(RuntimeError) as caught:
        hooks.__exit__(None, None, None)
    assert caught.value is error and attempts == ["second", "first"]
    attempts.clear()
    primary = RuntimeError("native primary")
    hooks.__exit__(RuntimeError, primary, None)
    assert attempts == ["second", "first"] and primary.__notes__


def test_native_full_receipt_and_nonempty_schema_required(tmp_path):
    with pytest.raises(ValueError, match="nonempty"):
        m.comparison_attempt(
            {},
            lambda r: {},
            lambda n: {},
            output=tmp_path / "empty",
            deadline=time.monotonic() + 1,
            required_names=(),
            mode="diagnostic_fixture",
        )
    with pytest.raises(ValueError, match="payload receipt schema"):
        m.comparison_attempt(
            {},
            lambda r: {},
            lambda n: {},
            output=tmp_path / "incomplete",
            deadline=time.monotonic() + 1,
        )
    assert len(m.NATIVE_COMPARISON_NAMES) == 43


def test_actual_target_capture_instance_restore_and_concat_gate(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")

    # Actual capture semantics are clone-on-borrow; synthetic class tests lifecycle
    # only. Pinned installed source guard remains mandatory in native execution.
    class AuxHiddenStateList(list):
        def capture(self, hidden, *, owned=False):
            self.append(hidden if owned else hidden.clone())

    monkeypatch.setattr(m, "source_guard", lambda *args: None)
    collector = AuxHiddenStateList()
    layers = tuple(
        SimpleNamespace(_is_layer_to_capture=i in m.mapping.CAPTURE_BOUNDARY_LAYERS)
        for i in range(64)
    )
    recorder = m.Recorder(tmp_path / "captures", time.monotonic() + 30)
    hook = m.TargetBoundaryCapture(collector, layers, recorder, tmp_path, {})
    with hook:
        for i in range(5):
            collector.capture(torch.full((2, 5120), float(i)))
        packed = torch.cat(list(collector), dim=-1)
        assert torch.equal(hook.concatenated(packed), packed)
        with pytest.raises(ValueError, match="concat/projector"):
            hook.concatenated(packed + 1)
    assert "capture" not in collector.__dict__
    assert len(collector) == 5
    wrong = list(layers)
    wrong[m.mapping.CAPTURE_BOUNDARY_LAYERS[0]] = SimpleNamespace(_is_layer_to_capture=False)
    with pytest.raises(ValueError, match="flags"):
        m.TargetBoundaryCapture(collector, tuple(wrong), recorder, tmp_path, {})


def test_native81_fused_slice_shapes_on_meta_no_checkpoint_allocation(monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(m, "source_guard", lambda *args: None)

    def weight(shape):
        return SimpleNamespace(weight=torch.empty(shape, device="meta", dtype=torch.bfloat16))

    layers = []
    for _i in range(5):
        attn = SimpleNamespace(
            qkv_proj=weight((6144, 5120)),
            o_proj=weight((5120, 4096)),
            q_norm=weight((128,)),
            k_norm=weight((128,)),
        )
        mlp = SimpleNamespace(gate_up_proj=weight((34816, 5120)), down_proj=weight((5120, 17408)))

        def convolution():
            return SimpleNamespace(
                base_kernel=torch.empty((2, 2, 5120), device="meta", dtype=torch.bfloat16),
                kernel_projection=weight((1280, 5120)),
            )

        layers.append(
            SimpleNamespace(
                self_attn=attn,
                mlp=mlp,
                input_layernorm=weight((5120,)),
                post_attention_layernorm=weight((5120,)),
                attention_conv=convolution(),
                mlp_conv=convolution(),
            )
        )
    selector = SimpleNamespace(
        hidden_projection=weight((256, 5120)),
        predecessor_codebook=torch.empty((248320, 256), device="meta"),
        successor_codebook=torch.empty((248320, 256), device="meta"),
    )
    model = SimpleNamespace(
        layers=layers,
        fc=weight((5120, 25600)),
        hidden_norm=weight((5120,)),
        norm=weight((5120,)),
        candidate_selector=selector,
    )
    tensors = m.canonical_native_draft_tensors(model, tmp_path, {})
    assert len(tensors) == 81
    assert tensors["layers.0.self_attn.k_proj.weight"].storage_offset() == 4096 * 5120
    assert tensors["layers.0.self_attn.v_proj.weight"].storage_offset() == 5120 * 5120
    assert tensors["layers.0.mlp.up_proj.weight"].storage_offset() == 17408 * 5120
    layers[0].self_attn.qkv_proj = weight((6143, 5120))
    with pytest.raises(ValueError, match="fused weight shapes"):
        m.canonical_native_draft_tensors(model, tmp_path, {})


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_identical_nonfinite_bits_cannot_pass_forward_gate(value):
    torch = pytest.importorskip("torch")
    tensor = torch.tensor([value])
    result = m.compare(tensor, tensor.clone())
    assert result["raw_bits_equal"] is True
    assert result["both_finite"] is False
    assert result["exact_equal"] is False


def test_finite_exact_control_passes_but_signed_zero_bits_differ(tmp_path):
    torch = pytest.importorskip("torch")
    value = torch.tensor([0.0, 1.25, -2.0], dtype=torch.float32)
    equal = m.compare(value, value.clone())
    assert equal["both_finite"] is True and equal["raw_bits_equal"] is True
    assert equal["exact_equal"] is True
    different = value.clone()
    different[0] = -0.0
    unequal = m.compare(value, different)
    assert unequal["max_abs"] == 0.0
    assert unequal["both_finite"] is True and unequal["raw_bits_equal"] is False
    assert unequal["exact_equal"] is False
    result = m.comparison_attempt(
        {"id": "finite-equal-fixture"},
        lambda recorder: {"hidden": value},
        lambda native: {"hidden": value.clone()},
        output=tmp_path / "equal",
        deadline=time.monotonic() + 30,
        required_names=("hidden",),
        mode="diagnostic_fixture",
    )
    assert result["complete_tensor_coverage"] is True
    assert result["exact_forward_equal"] is True
    assert result["native_parity_ready"] is False


def test_precision_capture_requires_every_layer_and_field():
    names = [
        f"layer{i}.{field}"
        for i in range(5)
        for field in (
            "qkv_before_norm_rope",
            "rotary_cos_sin_cache",
            "table_qk_norm_rope_branch_predicate",
        )
    ]
    values = dict.fromkeys(names)
    receipt = m.require_precision_capture(values, 5)
    assert receipt["inputs_present"] and not receipt["native_operator_parity"]
    assert receipt["required_names"] == names
    for missing in names:
        with pytest.raises(ValueError, match="missing precision replay capture"):
            m.require_precision_capture({k: v for k, v in values.items() if k != missing}, 5)

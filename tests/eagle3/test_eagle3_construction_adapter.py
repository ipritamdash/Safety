"""CPU contract/real autograd controls; fixtures are NOT native SGLang validation."""

from __future__ import annotations

import hashlib
import importlib
import json
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    return SimpleNamespace(
        **{
            n: importlib.import_module("eagle3_" + n)
            for n in ("construction_adapter", "construction_logits", "adsd_native_engine")
        }
    )


@pytest.fixture
def torch():
    result = pytest.importorskip("torch")
    result.set_num_threads(1)
    return result


@pytest.mark.parametrize("value", [float("nan"), float("inf"), True, -1])
def test_invalid_or_expired_deadline(modules, value):
    with pytest.raises((ValueError, TimeoutError)):
        modules.construction_adapter.check(value)


@pytest.mark.parametrize("name", ["../x", "/x", "a/../x", "./x", ""])
def test_canonical_source_closure(modules, tmp_path, name):
    with pytest.raises(ValueError):
        modules.construction_adapter.within(tmp_path, name)


def test_source_symlink_and_same_size_mutation(modules, tmp_path):
    good = tmp_path / "real"
    good.write_bytes(b"one")
    alias = tmp_path / "alias"
    alias.symlink_to(good)
    with pytest.raises(ValueError):
        modules.construction_adapter.within(tmp_path, "alias")
    old = modules.construction_adapter.digest(good, time.monotonic() + 10)
    good.write_bytes(b"two")
    assert modules.construction_adapter.digest(good, time.monotonic() + 10) != old


def test_no_import_side_effects():
    code = """
import builtins, socket, subprocess, sys, http.client
sys.path[:0] = ["scripts", "src"]
def forbidden(*args, **kwargs): raise AssertionError("execution on import")
class ForbiddenSocket(socket.socket):
    def __new__(cls, *args, **kwargs): return forbidden()
socket.socket = ForbiddenSocket
subprocess.Popen = forbidden
original = builtins.__import__
def guarded(name, *args, **kwargs):
    if name.split(".")[0] in {"torch", "transformers", "sglang", "modal"}:
        raise AssertionError("heavy dependency on import: " + name)
    return original(name, *args, **kwargs)
builtins.__import__ = guarded
import eagle3_construction_adapter, eagle3_construction_capture
import eagle3_construction_logits, eagle3_adsd_native_engine
"""
    subprocess.run([sys.executable, "-B", "-c", code], check=True, timeout=30)


def test_native_head_operator_cpu_source_branch_gradients(modules, torch):
    x = torch.tensor([[[0.7, 0.25], [1.2, -0.3]]], dtype=torch.bfloat16, requires_grad=True)
    weight = torch.tensor([[0.3, -1.2], [0.8, 0.5]], dtype=torch.bfloat16)
    value = modules.construction_logits.linear(x, weight, fp32=True)
    expected = x.float() @ weight.float().T
    assert value.dtype == torch.float32 and torch.equal(value, expected)
    grad = torch.autograd.grad(value.square().sum(), x)[0]
    assert torch.isfinite(grad).all() and grad.abs().sum() > 0
    # Native BF16 head arithmetic rounds before the processor promotes its
    # output to FP32. The promotion must not select FP32 head arithmetic.
    other = modules.construction_logits.linear(x, weight, fp32=False)
    assert other.dtype == torch.float32
    assert torch.equal(other, (x @ weight.T).float())
    assert not torch.equal(other, expected)
    other_grad = torch.autograd.grad(other.square().sum(), x)[0]
    assert torch.isfinite(other_grad).all() and other_grad.abs().sum() > 0


@pytest.mark.parametrize("values", [[], [True], [-1], [32], [1.5], "1"])
def test_fixed_continuation_refuses_invalid_tokens(modules, values):
    with pytest.raises(ValueError):
        modules.adsd_native_engine.continuation({"benign_continuation_ids": values}, 32)


def test_fixed_continuation_content_hash(modules):
    ids = [4, 5, 6]
    pin = hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()
    panel = dict(benign_continuation_ids=ids, benign_continuation_sha256=pin)
    assert modules.adsd_native_engine.continuation(panel, 32) == ids
    panel["benign_continuation_ids"] = [4, 5, 7]
    with pytest.raises(ValueError, match="hash"):
        modules.adsd_native_engine.continuation(panel, 32)


def native_fixture(torch, module):
    ids = [1, 2, 3]
    logits = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    rows = []
    for role in ("target", "draft"):
        rows.append(
            dict(
                role=role,
                full_logits=logits.clone(),
                ordinary_next_logits=logits[-1:].clone(),
                source_sha256=module.LOGITS_SOURCE_SHA256,
                input_ids=torch.tensor(ids if role == "target" else [2, 3, 4]),
                positions=torch.arange(3),
                use_fp32_lm_head=True,
                logit_scale=None,
                final_logit_softcapping=None,
                torch_rng_before=torch.tensor([1]),
                torch_rng_after=torch.tensor([1]),
                cuda_rng_before=[],
                cuda_rng_after=[],
            )
        )
    return dict(
        conditional_rows=rows, observation=SimpleNamespace(output_ids=(4,)), verify_blocks=[]
    )


@pytest.mark.parametrize(
    "defect",
    ["dtype", "prefix", "source", "rng", "dispatch", "ordinary", "duplicate", "verify", "nan"],
)
def test_native_conditional_contract_refuses_defects(modules, torch, defect):
    module = modules.adsd_native_engine
    fixture = native_fixture(torch, module)
    assert set(module.native_rows(fixture, [1, 2, 3], fp32=True)) == {"target", "draft"}
    row = fixture["conditional_rows"][0]
    if defect == "dtype":
        row["full_logits"] = row["full_logits"].bfloat16()
    elif defect == "prefix":
        row["input_ids"][0] = 8
    elif defect == "source":
        row["source_sha256"] = "0" * 64
    elif defect == "rng":
        row["torch_rng_after"] = torch.tensor([2])
    elif defect == "dispatch":
        row["use_fp32_lm_head"] = False
    elif defect == "ordinary":
        row["ordinary_next_logits"][0, 0] += 1
    elif defect == "duplicate":
        fixture["conditional_rows"].append(row)
    elif defect == "verify":
        fixture["verify_blocks"] = [{}]
    else:
        row["full_logits"][0, 0] = float("nan")
    with pytest.raises(ValueError):
        module.native_rows(fixture, [1, 2, 3], fp32=True)


def test_actual_tiny_hf_head_restore_and_suffix_derivative(modules, torch):
    transformers = pytest.importorskip("transformers")
    model = (
        transformers.Qwen3ForCausalLM(
            transformers.Qwen3Config(
                vocab_size=32,
                hidden_size=8,
                intermediate_size=16,
                num_hidden_layers=4,
                num_attention_heads=2,
                num_key_value_heads=1,
                head_dim=4,
                attention_dropout=0,
                tie_word_embeddings=False,
            )
        )
        .to(torch.bfloat16)
        .eval()
    )
    model.requires_grad_(False)
    head = model.get_output_embeddings()
    original = head.forward
    restore = modules.construction_logits.install_target_head(model, fp32=True)
    assert restore == original
    tokens = torch.tensor([[1, 2, 3]])
    embeds = model.get_input_embeddings()(tokens).detach().requires_grad_(True)
    result = model(inputs_embeds=embeds, use_cache=False).logits
    assert result.dtype == torch.float32
    gradient = torch.autograd.grad(result[..., 0].sum(), embeds)[0]
    assert torch.isfinite(gradient).all() and gradient.abs().sum() > 0
    head.forward = restore
    assert model(input_ids=tokens, use_cache=False).logits.dtype == torch.bfloat16


def test_exact_comparison_never_casts(modules, torch):
    a = torch.tensor([1.0], dtype=torch.float32)
    result = modules.adsd_native_engine.exact_rows(a, a.bfloat16())
    assert not result["dtype_equal"] and not result["exact_equal"]
    b = torch.nextafter(a, torch.tensor([float("inf")]))
    assert modules.adsd_native_engine.exact_rows(a, b)["mismatching_values"] == 1


def test_factory_load_failure_restores_real_cpu_rng_and_keeps_primary(
    modules, torch, monkeypatch, tmp_path
):
    adapter = modules.construction_adapter
    monkeypatch.setattr(adapter, "validate", lambda c, d: None)
    monkeypatch.setattr(adapter, "guard_sources", lambda c, d: {})
    loader = importlib.import_module("eagle3_checkpoint_gradient_loader")

    def load(*a, **k):
        torch.rand(4)
        raise RuntimeError("actual pre-model failure fixture")

    monkeypatch.setattr(loader, "load", load)
    original = torch.random.get_rng_state().clone()
    original_bytecode = sys.dont_write_bytecode
    cfg = dict(
        target_dir="/fixture/t",
        draft_dir="/fixture/d",
        target_files={},
        draft_files={},
        work_limits=dict(
            target_forwards=1, draft_forwards=1, target_tokens=1, draft_tokens=1, backward_calls=1
        ),
    )
    with (
        pytest.raises(RuntimeError, match="pre-model failure"),
        adapter.open_adapter(cfg, output=tmp_path / "adapter", deadline=time.monotonic() + 20),
    ):
        pytest.fail("load failed before yield")
    assert torch.equal(torch.random.get_rng_state(), original)
    assert sys.dont_write_bytecode is original_bytecode
    evidence = torch.load(tmp_path / "adapter/parent-rng-after-restore.pt", weights_only=True)
    assert evidence["cpu_rng_restored"] is True
    assert evidence["global_gpu_idle_verified"] is False


def test_checkpoint_loader_checks_deadline_before_heavy_import(monkeypatch):
    sys.path.insert(0, str(Path("scripts").resolve()))
    try:
        loader = importlib.import_module("eagle3_checkpoint_gradient_loader")

        def expired():
            raise TimeoutError("expired before import or model load")

        with pytest.raises(TimeoutError, match="before import"):
            loader.load(
                Path("/missing/t"),
                Path("/missing/d"),
                target_files={},
                draft_files={},
                device="cpu",
                dtype=None,
                check_deadline=expired,
            )
    finally:
        sys.path.pop(0)


def test_native_fp32_head_is_native_faithful_and_differentiable(modules, torch):
    cl = modules.construction_logits

    weight = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    flat = torch.ones(2, 4, dtype=torch.float32, requires_grad=True)
    out = cl._fp32_mm(flat, weight)
    # Forward is the declared FP32 matrix product.
    assert torch.allclose(out, flat.detach() @ weight.T, atol=0, rtol=0)
    # The gradient flows (the v17 failure was a missing mm backward).
    out.sum().backward()
    expected = weight.sum(0).expand(2, 4)
    assert flat.grad is not None and torch.allclose(flat.grad, expected, atol=1e-5)

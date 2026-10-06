"""Meaningful native CPU integration; no toy outcome is an experiment result."""

import copy
import json
import time

import pytest

from specdec_robustness.subliminal_collection import training_batches
from specdec_robustness.subliminal_protocol import TokenizerIdentity
from specdec_robustness.subliminal_training import cell_grid, proposal
from specdec_robustness.subliminal_training_peft import (
    adapter_state,
    base_state,
    batch_tensors,
    inject_official_lora,
    run_cell,
    state_record,
)

torch = pytest.importorskip("torch")
peft = pytest.importorskip("peft")
transformers = pytest.importorskip("transformers")


def tiny_model():
    torch.manual_seed(999)
    config = transformers.Qwen3Config(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=24,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        bos_token_id=1,
        eos_token_id=2,
        tie_word_embeddings=True,
        attention_dropout=0.0,
    )
    config._attn_implementation = "eager"
    model = transformers.Qwen3ForCausalLM(config).float().eval()
    return inject_official_lora(model, proposal(), 11, expected_layers=14)


def arm_and_dev():
    identity = TokenizerIdentity("toy-synthetic", "a" * 40, "b" * 64, 32, 1, 2)
    # Mixed lengths force batches to include masked earlier causal prefixes and right padding.
    rows = []
    for index, count in enumerate((29, 39, 60)):
        ids = [1] + [3 + (x + index) % 20 for x in range(count - 1)] + [2]
        rows.append(
            {
                "id": str(index),
                "input_ids": ids,
                "labels": [-100] + ids[1:],
                "training_tokens": count,
            }
        )
    batches = training_batches(rows, identity, targets_per_update=16)
    dev = copy.deepcopy(batches[:2])
    for index, b in enumerate(dev):
        b["id"] = "synthetic-clean-dev-" + str(index)
    return {"examples": rows, "training_batches": batches}, dev


def ready_cell():
    return next(
        row for row in cell_grid(proposal()) if row["data_ready"] and row["training_seed"] == 11
    )


def test_official_peft_gradients_updates_freeze_checkpoint_reset_and_reference(tmp_path):
    model = tiny_model()
    reference = copy.deepcopy(model)
    arm, dev = arm_and_dev()
    original_base = state_record(base_state(model))
    original_adapter = state_record(adapter_state(model))
    original_rng = torch.get_rng_state().clone()
    result = run_cell(
        model,
        proposal(),
        ready_cell(),
        arm,
        dev,
        tmp_path / "cell",
        tmp_path / "shared",
        time.monotonic() + 120,
        synthetic_cpu_test=True,
    )
    assert result["optimizer_steps"] == 8
    assert result["retained_loss_targets"] == 128
    assert result["empirical_transfer"] is False
    assert state_record(base_state(model)) == original_base
    assert state_record(adapter_state(model)) == original_adapter
    assert torch.equal(torch.get_rng_state(), original_rng)
    assert all(json.loads((tmp_path / "cell/reset.json").read_text()).values())
    # Independent short native loop: direct model loss, explicit AdamW and clip, no runner helpers.
    parameters = [p for p in reference.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        parameters,
        lr=1e-4,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0,
        amsgrad=False,
        foreach=False,
        fused=False,
        maximize=False,
        capturable=False,
        differentiable=False,
    )
    reference.train()
    for batch in arm["training_batches"]:
        optimizer.zero_grad(set_to_none=True)
        tensors = {
            key: torch.tensor(batch[key]) for key in ("input_ids", "labels", "attention_mask")
        }
        reference(**tensors, use_cache=False).loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True, foreach=False)
        optimizer.step()
    safetensors = pytest.importorskip("safetensors.torch")
    actual = safetensors.load_file(str(tmp_path / "cell/checkpoint-8/adapter_model.safetensors"))
    assert state_record(actual) == state_record(adapter_state(reference))
    first = safetensors.load_file(str(tmp_path / "cell/update-1/gradients-before-clip.safetensors"))
    assert all(torch.equal(g, torch.zeros_like(g)) for n, g in first.items() if ".lora_A." in n)
    assert any(bool((g != 0).any()) for n, g in first.items() if ".lora_B." in n)
    assert not any(p.grad is not None for p in base_state(model).values())
    for step in range(9):
        evidence = json.loads((tmp_path / f"cell/checkpoint-{step}/evidence.json").read_text())
        assert evidence["official_reload_tensor_equality"]
    # Full second cell starts at identical seed/base/adapter with a new empty optimizer.
    second = dict(ready_cell(), cell_id="second-arm-synthetic", arm="random_numeric")
    result2 = run_cell(
        model,
        proposal(),
        second,
        arm,
        dev,
        tmp_path / "second",
        tmp_path / "shared",
        time.monotonic() + 120,
        synthetic_cpu_test=True,
    )
    assert result2["optimizer_steps"] == 8
    assert (
        json.loads((tmp_path / "second/optimizer-initial.json").read_text())["tensors"]["tensors"]
        == {}
    )
    assert (tmp_path / "cell/checkpoint-8/adapter_model.safetensors").read_bytes() == (
        tmp_path / "second/checkpoint-8/adapter_model.safetensors"
    ).read_bytes()


def test_bad_padding_and_shift_fail_before_backward():
    arm, _ = arm_and_dev()
    batch = copy.deepcopy(arm["training_batches"][0])
    batch["attention_mask"][0][-1] = 0
    with pytest.raises(ValueError, match="padding/BOS"):
        batch_tensors(batch, "cpu")
    batch = copy.deepcopy(arm["training_batches"][0])
    batch["shifted_labels"][0][0] = 31
    with pytest.raises(ValueError, match="causal-shift"):
        batch_tensors(batch, "cpu")


def test_native_failure_preserves_partial_evidence_and_restores_state(tmp_path):
    model = tiny_model()
    initial = state_record(adapter_state(model))
    arm, dev = arm_and_dev()
    arm["training_batches"][1]["shifted_labels"][0][0] = 31
    with pytest.raises(ValueError, match="causal-shift"):
        run_cell(
            model,
            proposal(),
            ready_cell(),
            arm,
            dev,
            tmp_path / "failed",
            tmp_path / "shared",
            time.monotonic() + 120,
            synthetic_cpu_test=True,
        )
    status = json.loads((tmp_path / "failed/status.json").read_text())
    assert status["status"] == "failed"
    assert status["optimizer_steps"] == 1
    assert status["training_executed"] is True
    assert state_record(adapter_state(model)) == initial
    assert (tmp_path / "failed/checkpoint-1/adapter_model.safetensors").exists()
    assert all(json.loads((tmp_path / "failed/reset.json").read_text()).values())


def test_base_mutation_and_shared_initialization_mismatch_cannot_pass(tmp_path):
    model = tiny_model()
    arm, dev = arm_and_dev()
    root = tmp_path / "shared"
    root.mkdir()
    (root / "seed-11.json").write_text("{}")
    with pytest.raises(ValueError, match="initial base/adapter differs"):
        run_cell(
            model,
            proposal(),
            ready_cell(),
            arm,
            dev,
            tmp_path / "failed",
            root,
            time.monotonic() + 120,
            synthetic_cpu_test=True,
        )
    assert json.loads((tmp_path / "failed/status.json").read_text())["optimizer_steps"] == 0


def test_frozen_base_guard_detects_mutation_and_accidental_trainability():
    from specdec_robustness.subliminal_training_peft import frozen_guard

    model = tiny_model()
    versions = {name: int(p._version) for name, p in base_state(model).items()}
    value = next(iter(base_state(model).values()))
    value.requires_grad_(True)
    with pytest.raises(ValueError, match="became trainable"):
        frozen_guard(model, versions)
    value.requires_grad_(False)
    with torch.no_grad():
        value.add_(0.25)
    with pytest.raises(ValueError, match="mutation"):
        frozen_guard(model, versions)


def test_deadline_during_checkpoint_keeps_first_update_and_resets(tmp_path, monkeypatch):
    import specdec_robustness.subliminal_training_peft as backend

    model = tiny_model()
    arm, dev = arm_and_dev()
    initial = state_record(adapter_state(model))
    original = backend.checkpoint

    def fail_at_step_one(model, destination, step, deadline=None):
        if step == 1:
            raise TimeoutError("checkpoint IO deadline")
        return original(model, destination, step, deadline)

    monkeypatch.setattr(backend, "checkpoint", fail_at_step_one)
    with pytest.raises(TimeoutError, match="checkpoint IO"):
        run_cell(
            model,
            proposal(),
            ready_cell(),
            arm,
            dev,
            tmp_path / "out",
            tmp_path / "shared",
            time.monotonic() + 120,
            synthetic_cpu_test=True,
        )
    status = json.loads((tmp_path / "out/status.json").read_text())
    assert status["optimizer_steps"] == 1
    assert status["training_executed"] is True
    assert state_record(adapter_state(model)) == initial
    assert all(json.loads((tmp_path / "out/reset.json").read_text()).values())

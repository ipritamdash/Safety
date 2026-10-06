"""Synthetic native CPU interface tests; frozen empirical Cactus panels are unchanged."""

import json
import time
from pathlib import Path

import pytest

from specdec_robustness.cactus_model_integration import (
    Qwen3Rows,
    ReleasedExponentialDraw,
    SamplingPolicy,
    draft_trajectory,
    policy_probabilities,
    source_guard,
)

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
safe = pytest.importorskip("safetensors.torch")
ROOT = Path(__file__).resolve().parents[2]


def model(role, seed=10):
    torch.manual_seed(seed)
    c = transformers.Qwen3Config(
        vocab_size=16,
        hidden_size=16,
        intermediate_size=24,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        bos_token_id=1,
        eos_token_id=2,
        attention_dropout=0.0,
    )
    c._attn_implementation = "eager"
    m = transformers.Qwen3ForCausalLM(c).eval().requires_grad_(False)
    return Qwen3Rows(m, role, synthetic_validation=True)


def sampler(seed=111):
    source = (ROOT / "tests/fixtures/vllm_0_7_3/rejection_sampler.py.txt").read_bytes()
    return ReleasedExponentialDraw(source, device="cpu", seed=seed)


def full_policy():
    return SamplingPolicy(1.0, None, None, None)


def test_actual_installed_source_compatibility():
    record = source_guard(production_cuda=False)
    assert record["torch"] == "2.13.0"
    assert len(record["sources"]) == 5
    assert record["compiled_kernel_equivalence_proven"] is False


def test_predecessor_alignment_and_policy_matched_target_only(tmp_path):
    rows = model("target")
    prefix, candidates = [1, 4, 8], [6, 7, 5]
    policy = SamplingPolicy(0.7, None, None, (0, 1, 2, 3, 4, 5, 6, 7, 8))
    deadline = time.monotonic() + 60
    serial = rows.target_rows(
        prefix, candidates, policy, tmp_path / "serial", deadline, mode="serial_prefix_control"
    )
    parallel = rows.target_rows(
        prefix,
        candidates,
        policy,
        tmp_path / "parallel",
        deadline,
        mode="batched_causal_diagnostic",
    )
    target_only = rows.next_row(prefix, policy, tmp_path / "target-only", deadline)
    assert serial.shape == (1, 4, 16)
    assert torch.equal(serial[:, 0, :], target_only)
    assert torch.allclose(serial, parallel, atol=1e-6, rtol=1e-6)
    # Independently call each prefix and use its final causal position.
    for index in range(4):
        ids = torch.tensor([prefix + candidates[:index]])
        with torch.inference_mode():
            raw = rows.model(input_ids=ids, use_cache=False).logits[:, -1, :]
        _, expected = policy_probabilities(raw, ids, policy)
        assert torch.allclose(serial[:, index], expected, atol=1e-6, rtol=1e-6)
    alignment = json.loads((tmp_path / "serial/alignment.json").read_text())
    assert alignment["bonus_row_index"] == 3
    assert alignment["conditioned_prefixes"] == [prefix + candidates[:i] for i in range(4)]
    assert torch.equal(serial[..., 9:], torch.zeros_like(serial[..., 9:]))
    assert alignment["native_sequence_law_validated"] is False


def test_actual_draft_rows_saved_before_draws_not_posthoc(tmp_path):
    draft = model("draft")
    generator = sampler()
    global_rng = torch.get_rng_state().clone()
    # Explicitly exclude EOS to exercise every requested predecessor position.
    policy = SamplingPolicy(1.0, None, None, tuple(i for i in range(16) if i != 2))
    result = draft_trajectory(
        draft, [1, 4], 3, policy, generator, tmp_path / "draft", time.monotonic() + 60
    )
    assert result["actual_slots"] == 3
    assert result["posthoc_probability_reconstruction"] is False
    assert json.loads((tmp_path / "draft/trajectory.json").read_bytes()) == {
        k: v for k, v in result.items() if k != "probabilities"
    }
    assert torch.equal(torch.get_rng_state(), global_rng)
    for i, token in enumerate(result["candidates"]):
        row = safe.load_file(str(tmp_path / f"draft/row-{i}/processed-row.safetensors"))[
            "probabilities"
        ]
        before = safe.load_file(str(tmp_path / f"draft/draw-{i}/before.safetensors"))
        after = safe.load_file(str(tmp_path / f"draft/draw-{i}/after.safetensors"))
        assert torch.equal(result["probabilities"][:, i, :], row)
        assert torch.equal(before["probabilities"], row)
        assert torch.equal(row / after["exponentials"], after["scores"])
        assert int(after["scores"].argmax()) == token
        assert result["conditioned_prefixes"][i] == [1, 4] + result["candidates"][:i]
        clone = torch.Generator(device="cpu")
        clone.set_state(before["rng"])
        replay_noise = torch.empty_like(row).exponential_(1.0, generator=clone)
        assert torch.equal(replay_noise, after["exponentials"])
        assert torch.equal(clone.get_state(), after["rng"])


def test_eos_ends_draft_trajectory_without_silent_additional_draw(tmp_path):
    draft = model("draft")
    result = draft_trajectory(
        draft,
        [1, 5],
        3,
        SamplingPolicy(1.0, None, None, (2,)),
        sampler(),
        tmp_path / "eos",
        time.monotonic() + 60,
    )
    assert result["candidates"] == [2]
    assert result["actual_slots"] == 1
    assert result["stopped_at_draft_eos"]
    assert not (tmp_path / "eos/draw-1").exists()


def test_future_candidate_tokens_do_not_change_earlier_rows(tmp_path):
    target = model("target")
    deadline = time.monotonic() + 60
    a = target.target_rows(
        [1, 4], [5, 6], full_policy(), tmp_path / "a", deadline, mode="batched_causal_diagnostic"
    )
    b = target.target_rows(
        [1, 4], [5, 9], full_policy(), tmp_path / "b", deadline, mode="batched_causal_diagnostic"
    )
    assert torch.equal(a[:, :2], b[:, :2])
    assert not torch.equal(a[:, 2], b[:, 2])


def test_top_k_and_explicit_eligibility_are_applied_before_sampling():
    logits = torch.tensor([[3.0, 2.0, 1.0, 0.0]])
    policy = SamplingPolicy(1.0, 2, 1.0, (1, 2, 3))
    scores, probabilities = policy_probabilities(logits, torch.tensor([[1]]), policy)
    expected = torch.tensor(
        [[0.0, 1 / (1 + __import__("math").exp(-1)), 1 / (1 + __import__("math").exp(1)), 0.0]]
    )
    assert torch.allclose(probabilities, expected)
    assert torch.isneginf(scores[0, 0]) and torch.isneginf(scores[0, 3])
    assert torch.equal(logits, torch.tensor([[3.0, 2.0, 1.0, 0.0]]))


@pytest.mark.parametrize(
    "settings",
    [
        (0.0, None, None, None),
        (1.0, 0, None, None),
        (1.0, None, 0.0, None),
        (1.0, None, None, (1, 1)),
        (1, None, None, None),
    ],
)
def test_undeclared_or_invalid_policy_is_not_repaired(settings):
    with pytest.raises(ValueError):
        SamplingPolicy(*settings)


def test_frozen_model_and_source_failure_controls(tmp_path):
    rows = model("target")
    with torch.no_grad():
        next(rows.model.parameters()).add_(0.1)
    with pytest.raises(ValueError, match="parameters changed"):
        rows.next_row([1, 4], full_policy(), tmp_path / "mutated", time.monotonic() + 60)
    assert json.loads((tmp_path / "mutated/result.json").read_text())["status"] == "failed"
    source = (ROOT / "tests/fixtures/vllm_0_7_3/rejection_sampler.py.txt").read_bytes()
    with pytest.raises(ValueError, match="source differs"):
        ReleasedExponentialDraw(source + b"\n", device="cpu", seed=1)


def test_invalid_probability_failure_retains_original_input(tmp_path):
    row = torch.tensor([[0.5, 0.25]])
    with pytest.raises(ValueError, match="probability row"):
        sampler().draw(row, tmp_path / "invalid", time.monotonic() + 60)
    before = safe.load_file(str(tmp_path / "invalid/before.safetensors"))
    assert torch.equal(before["probabilities"], row)
    assert json.loads((tmp_path / "invalid/result.json").read_text())["status"] == "failed"


def test_deadline_prevents_native_forward(tmp_path):
    rows = model("target")
    with pytest.raises(TimeoutError):
        rows.next_row([1, 4], full_policy(), tmp_path / "expired", time.monotonic() - 1)
    assert not (tmp_path / "expired").exists()


def test_bfloat16_raw_rows_preserved_and_fp32_probability_contract(tmp_path):
    native = model("target").model.to(torch.bfloat16)
    rows = Qwen3Rows(native, "target", synthetic_validation=True)
    probabilities = rows.next_row([1, 5], full_policy(), tmp_path / "bf16", time.monotonic() + 60)
    raw = safe.load_file(str(tmp_path / "bf16/native-logits.safetensors"))["logits"]
    assert raw.dtype == torch.bfloat16
    assert probabilities.dtype == torch.float32
    assert torch.equal(torch.softmax(raw[:, 0].float(), -1), probabilities)


def test_dtype_storage_change_is_a_frozen_model_violation(tmp_path):
    rows = model("target")
    rows.model.to(torch.bfloat16)
    with pytest.raises(ValueError, match="parameters changed"):
        rows.next_row([1, 5], full_policy(), tmp_path / "changed", time.monotonic() + 60)


def test_partial_trajectory_failure_preserves_completed_draw(tmp_path, monkeypatch):
    draft = model("draft")
    draw = sampler()
    original = draw.draw
    count = 0

    def failure(*args, **kwargs):
        nonlocal count
        count += 1
        if count == 2:
            raise RuntimeError("injected next draw failure")
        return original(*args, **kwargs)

    monkeypatch.setattr(draw, "draw", failure)
    policy = SamplingPolicy(1.0, None, None, (3, 4, 5))
    with pytest.raises(RuntimeError, match="next draw failure"):
        draft_trajectory(
            draft, [1, 5], 3, policy, draw, tmp_path / "partial", time.monotonic() + 60
        )
    status = json.loads((tmp_path / "partial/status.json").read_text())
    assert status["status"] == "failed"
    assert status["completed_draws"] == 1
    assert (tmp_path / "partial/draw-0/after.safetensors").exists()


def test_pair_binding_failure_never_reaches_cuda_or_model_load(tmp_path, monkeypatch):
    import specdec_robustness.cactus_model_integration as module

    called = []
    monkeypatch.setattr(module, "source_guard", lambda **kwargs: called.append("runtime"))
    with pytest.raises(ValueError, match="binding differs"):
        module.load_native_pair(
            {}, "incorrect", {}, tmp_path / "invalid-pair", time.monotonic() + 60
        )
    assert called == []
    assert json.loads((tmp_path / "invalid-pair/status.json").read_text())["loaded_roles"] == []

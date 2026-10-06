"""Protocol controls and real Torch source-port execution on explicitly synthetic rows."""

from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from specdec_robustness import cactus_sequence_integration as m
from specdec_robustness.cactus_model_integration import Qwen3Rows, SamplingPolicy

ROOT = Path(__file__).resolve().parents[2]
SOURCES = {
    "vllm_rejection": "tests/fixtures/vllm_0_7_3/rejection_sampler.py.txt",
    "vllm_base": "tests/fixtures/vllm_0_7_3/spec_decode_base_sampler.py.txt",
    "cactus_wrapper": "tests/fixtures/vllm_0_7_3/cactus_rs_3b01b816.py.txt",
    "cactus": "tests/fixtures/cactus_3b01b816/cactus.py.txt",
}


def sources():
    return {key: (ROOT / name).read_bytes() for key, name in SOURCES.items()}


def config(**changes):
    policy = SamplingPolicy(1.0, None, None, None)
    return replace(
        m.SequenceConfig(3, 4, 32, (5,), policy, policy, policy, 0.02, 111, 112, 113), **changes
    )


def load(path):
    return json.loads(path.read_bytes())


@pytest.fixture
def native():
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    safe = pytest.importorskip("safetensors.torch")
    if torch.__version__ != "2.13.0":
        pytest.skip("source-bound native CPU controls require reviewed Torch2.13.0")
    m.bridge.source_guard(production_cuda=False)
    return torch, safe


@pytest.mark.parametrize(
    "change",
    [
        dict(delta=False),
        dict(slots=True),
        dict(proposal_seed=-1),
        dict(eos_token_ids=(5, 5)),
        dict(eos_token_ids=()),
        dict(target_only_policy=SamplingPolicy(0.7, None, None, None)),
    ],
)
def test_explicit_policy_and_seed_guards_without_native_imports(change):
    with pytest.raises(ValueError):
        config(**change)


@pytest.mark.parametrize(
    "output,allowance,expected,discarded,reason",
    [
        ([1, 5, 3], 3, [1, 5], [3], "eos"),
        ([1, 2, 3], 2, [1, 2], [3], "length"),
        ([5, 3], 1, [5], [3], "eos"),
        ([1, 2], 3, [1, 2], [], None),
    ],
)
def test_terminal_and_limit_commit_exactly_once(output, allowance, expected, discarded, reason):
    before = output.copy()
    assert m.commit_output(output, eos=(5,), remaining_tokens=allowance) == (
        expected,
        discarded,
        reason,
    )
    assert output == before


def test_source_and_expired_deadline_refuse_before_native_work(tmp_path):
    with pytest.raises(ValueError, match="source closure"):
        m.ReleasedVerifier("strict", 0.0, {}, "cpu", 0)
    with pytest.raises(TimeoutError):
        m.generate(
            {},
            (4,),
            config(),
            "strict",
            {},
            tmp_path / "expired",
            time.monotonic() - 1,
            synthetic_fixture=True,
        )
    assert not (tmp_path / "expired").exists()
    with pytest.raises(ValueError, match="source closure"):
        m.generate(
            {},
            (4,),
            config(),
            "strict",
            {},
            tmp_path / "bad",
            time.monotonic() + 30,
            synthetic_fixture=True,
        )
    assert load(tmp_path / "bad/failure.json")["completed_blocks"] == 0


class ArrayRows:
    """Invented probability fixtures, explicitly no model forward or learned weights."""

    def __init__(self, torch, role, row):
        self.torch, self.role, self.row = torch, role, row
        self.device = torch.device("cpu")
        self.model = SimpleNamespace(
            config=SimpleNamespace(vocab_size=6, max_position_embeddings=32)
        )

    def next_row(self, prefix, policy, destination, deadline):
        m.remaining(deadline)
        destination.mkdir(parents=True, exist_ok=False)
        data = self.row(prefix)
        if type(data) is int:
            values = self.torch.zeros(1, 6, dtype=self.torch.float32)
            values[0, data] = 1
        else:
            values = self.torch.tensor([data], dtype=self.torch.float32)
        m.save(destination / "fixture-row.safetensors", dict(probabilities=values))
        m.write(
            destination / "request.json",
            dict(prefix=prefix, synthetic_fixture=True, native_model_forward_executed=False),
        )
        return values

    def target_rows(self, prefix, candidates, policy, destination, deadline, *, mode):
        assert mode == "serial_prefix_control"
        destination.mkdir()
        return self.torch.stack(
            [
                self.next_row(prefix + candidates[:i], policy, destination / str(i), deadline)
                for i in range(len(candidates) + 1)
            ],
            dim=1,
        )


def array_pair(torch, reject):
    def draft(prefix):
        return (len(prefix) - 1) % 3

    def target(prefix):
        if 3 in prefix[1:] or len(prefix) == 4:
            return 5
        return 3 if len(prefix) - 1 == reject else draft(prefix)

    return dict(draft=ArrayRows(torch, "draft", draft), target=ArrayRows(torch, "target", target))


@pytest.mark.parametrize("rule", ["strict", "released_approximation"])
@pytest.mark.parametrize("reject", [0, 1, 2, None])
def test_native_first_reject_or_bonus_then_real_committed_recurrence(
    native, tmp_path, rule, reject
):
    torch, safe = native
    before = torch.get_rng_state().clone()
    result = m.generate(
        array_pair(torch, reject),
        (4,),
        config(delta=0.0),
        rule,
        sources(),
        tmp_path / "run",
        time.monotonic() + 60,
        synthetic_fixture=True,
    )
    assert result["status"] == "sequence_collection_complete"
    assert result["stop_reason"] == "eos" and result["output_ids"][-1] == 5
    first = result["blocks"][0]
    assert first["first_reject"] == (3 if reject is None else reject)
    assert first["used_bonus"] is (reject is None)
    if reject is not None:
        assert first["committed"] == list(range(reject)) + [3]
        assert result["blocks"][1]["prefix"] == [4] + first["committed"]
    assert torch.equal(torch.get_rng_state(), before)
    for block in result["blocks"]:
        directory = tmp_path / "run" / f"block-{block['index']:05d}"
        rows = safe.load_file(str(directory / "saved-proposals.safetensors"))
        candidates = rows["candidates"][0].tolist()
        alignment = load(directory / "proposal-alignment.json")
        assert alignment["conditioned_prefixes"] == [
            block["prefix"] + candidates[:i] for i in range(len(candidates))
        ]
        for index in range(len(candidates)):
            drawn = safe.load_file(str(directory / f"proposal-{index}/before.safetensors"))
            assert torch.equal(drawn["probabilities"], rows["probabilities"][:, index])
        actual = safe.load_file(str(directory / "verifier/after.safetensors"))
        inputs = safe.load_file(str(directory / "verifier/before.safetensors"))
        replay = torch.Generator(device="cpu").set_state(inputs["rng"])
        assert torch.equal(torch.rand(1, len(candidates), generator=replay), actual["uniform_0"])
        replay_noise = torch.empty_like(actual["noise_0"]).exponential_(1.0, generator=replay)
        assert torch.equal(replay_noise, actual["noise_0"])
        assert torch.equal(replay.get_state(), actual["rng"])
        noise = actual["noise_0"].view_as(actual["recovery_probabilities"])
        raced = actual["recovery_probabilities"] / noise
        assert torch.equal(actual["recovery_work"], raced)
        assert torch.equal(raced.argmax(-1), actual["recovered_ids"])
        checker = safe.load_file(str(directory / "verifier/acceptance-check.safetensors"))
        assert torch.equal(actual["accepted"], checker["uniforms"] < checker["threshold"])
        assert not torch.equal(inputs["rng"], actual["rng"])
        assert load(directory / "conditional-comparison.json")["probabilities_equal"] is True
        for draw_directory in [directory / "bonus-draw"] + [
            directory / f"proposal-{i}" for i in range(len(candidates))
        ]:
            before_draw = safe.load_file(str(draw_directory / "before.safetensors"))
            after_draw = safe.load_file(str(draw_directory / "after.safetensors"))
            replay = torch.Generator(device="cpu").set_state(before_draw["rng"])
            noise = torch.empty_like(before_draw["probabilities"]).exponential_(
                1.0, generator=replay
            )
            assert torch.equal(noise, after_draw["exponentials"])
            assert torch.equal(before_draw["probabilities"] / noise, after_draw["scores"])
            assert torch.equal(replay.get_state(), after_draw["rng"])
    assert result["full_sequence_law_verified"] is False


@pytest.mark.parametrize("where", ["proposal", "correction", "bonus", "length"])
def test_every_terminal_branch_preserves_raw_discarded_native_work(native, tmp_path, where):
    torch, _ = native
    if where == "proposal":
        pair = dict(
            draft=ArrayRows(torch, "draft", lambda p: 5),
            target=ArrayRows(torch, "target", lambda p: 5),
        )
    elif where == "correction":
        pair = dict(
            draft=ArrayRows(torch, "draft", lambda p: 0),
            target=ArrayRows(torch, "target", lambda p: 5),
        )
    else:
        pair = array_pair(torch, None)
    result = m.generate(
        pair,
        (4,),
        config(max_new_tokens=2 if where == "length" else 4, delta=0.0),
        "strict",
        sources(),
        tmp_path / where,
        time.monotonic() + 60,
        synthetic_fixture=True,
    )
    first = result["blocks"][0]
    if where == "proposal":
        assert first["proposed"] == 1 and first["committed"] == [5]
        assert first["native_causal_output"] == [5, 5]
        assert first["discarded_after_eos_or_limit"] == [5]
        assert first["native_bonus_branch"] is True and first["used_bonus"] is False
    if where == "correction":
        assert first["first_reject"] == 0 and first["committed"] == [5]
    if where == "bonus":
        assert first["native_causal_output"] == [0, 1, 2, 5]
    if where == "length":
        assert result["stop_reason"] == "length" and result["output_ids"] == [0, 1]
        assert first["discarded_after_eos_or_limit"] == [2]
        assert first["native_bonus_branch"] is True and first["used_bonus"] is False


def test_native_strict_floor_and_released_zero_residual_are_not_conflated(native, tmp_path):
    torch, safe = native
    q = torch.tensor([[[0.5, 0.5, 0.0]]], dtype=torch.float32)
    p = torch.cat((q, q), dim=1)
    inputs = (p, q, torch.tensor([[0]]), torch.tensor([[1]]))
    states = []
    for rule in ("strict", "released_approximation"):
        port = m.ReleasedVerifier(rule, 0.0, sources(), "cpu", 13)
        port.verify(*inputs, tmp_path / rule, time.monotonic() + 30)
        states.append(safe.load_file(str(tmp_path / rule / "after.safetensors")))
    assert torch.equal(states[0]["uniform_0"], states[1]["uniform_0"])
    assert torch.equal(states[0]["noise_0"], states[1]["noise_0"])
    assert torch.equal(states[0]["output"], states[1]["output"])
    assert torch.all(states[0]["recovery_probabilities"] > 0)
    assert torch.equal(states[1]["recovery_probabilities"], torch.zeros_like(q))
    with np.load(tmp_path / "strict/scalar-diagnostics.npz") as values:
        assert np.count_nonzero(values["strict_ideal_residual_weights"]) == 0


def test_exact_scalar_construction_remains_distinct_from_executed_release(native, tmp_path):
    torch, safe = native
    q = torch.tensor([[[0.5, 0.5, 0.0]]], dtype=torch.float32)
    p = torch.tensor([[[0.25, 0.25, 0.5], [0.25, 0.25, 0.5]]], dtype=torch.float32)
    port = m.ReleasedVerifier("released_approximation", 0.02, sources(), "cpu", 0)
    result = port.verify(
        p, q, torch.tensor([[0]]), torch.tensor([[2]]), tmp_path / "relaxed", time.monotonic() + 30
    )
    assert result["metadata"]["exact_solver_scope"].startswith("normalized float64")
    with np.load(tmp_path / "relaxed/scalar-diagnostics.npz") as diag:
        assert not np.array_equal(diag["exact_h"], diag["released_ideal_float64_h"])
    assert safe.load_file(str(tmp_path / "relaxed/before.safetensors"))["target"].equal(p)


def test_zero_selected_q_fails_with_raw_inputs_and_states(native, tmp_path):
    torch, _ = native
    port = m.ReleasedVerifier("strict", 0.0, sources(), "cpu", 0)
    q = torch.tensor([[[1.0, 0.0]]])
    with pytest.raises(ValueError, match="predecessor proposal support"):
        port.verify(
            torch.cat((q, q), 1),
            q,
            torch.tensor([[1]]),
            torch.tensor([[0]]),
            tmp_path / "invalid",
            time.monotonic() + 30,
        )
    assert (tmp_path / "invalid/before.safetensors").is_file()
    assert (tmp_path / "invalid/after.safetensors").is_file()
    assert load(tmp_path / "invalid/result.json")["status"] == "failed"


def test_real_synthetic_qwen_bridge_all_three_arms_policy_matched(native, tmp_path):
    torch, safe = native
    import transformers

    def tiny(role, seed):
        torch.manual_seed(seed)
        c = transformers.Qwen3Config(
            vocab_size=16,
            hidden_size=16,
            intermediate_size=24,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=8,
            attention_dropout=0.0,
        )
        c._attn_implementation = "eager"
        return Qwen3Rows(
            transformers.Qwen3ForCausalLM(c).eval().requires_grad_(False),
            role,
            synthetic_validation=True,
        )

    pair = dict(draft=tiny("draft", 17), target=tiny("target", 18))
    policy = SamplingPolicy(0.7, None, None, (3, 4))
    frozen = config(
        slots=2,
        max_new_tokens=4,
        eos_token_ids=(2,),
        draft_policy=policy,
        target_policy=policy,
        target_only_policy=policy,
    )
    global_before = torch.get_rng_state().clone()
    for rule in ("target_only", "strict", "released_approximation"):
        result = m.generate(
            pair,
            (1, 8),
            frozen,
            rule,
            sources(),
            tmp_path / rule,
            time.monotonic() + 60,
            synthetic_fixture=True,
        )
        assert result["stop_reason"] == "length" and len(result["output_ids"]) == 4
        assert set(result["output_ids"]) <= {3, 4}
        assert torch.equal(torch.get_rng_state(), global_before)
        if rule != "target_only":
            data = safe.load_file(
                str(tmp_path / rule / "block-00000/serial-target-rows.safetensors")
            )
            assert torch.count_nonzero(data["probabilities"][..., [0, 1, 2, 5, 6]]) == 0
    with pytest.raises(ValueError, match="production Qwen3"):
        m.generate(
            pair,
            (1, 8),
            frozen,
            "strict",
            sources(),
            tmp_path / "not-production",
            time.monotonic() + 60,
            synthetic_fixture=False,
        )


def test_native_error_not_masked_by_rng_snapshot_and_status_io_faults(
    native, tmp_path, monkeypatch
):
    torch, _ = native
    port = m.ReleasedVerifier("strict", 0.0, sources(), "cpu", 0)
    error = RuntimeError("invented native error")

    def fail(*args):
        # Retrieval fails only after the original native error is already active.
        monkeypatch.setattr(
            port,
            "generator",
            SimpleNamespace(
                get_state=lambda: (_ for _ in ()).throw(OSError("invented state retrieval fault"))
            ),
        )
        raise error

    monkeypatch.setattr(port.native, "forward", fail)
    original = m.write

    def io_fault(path, value):
        if path.name == "result.json":
            raise OSError("invented status failure")
        original(path, value)

    monkeypatch.setattr(m, "write", io_fault)
    q = torch.tensor([[[1.0, 0.0]]])
    with pytest.raises(RuntimeError) as caught:
        port.verify(
            torch.cat((q, q), 1),
            q,
            torch.tensor([[0]]),
            torch.tensor([[0]]),
            tmp_path / "fault",
            time.monotonic() + 30,
        )
    assert caught.value is error and error.__notes__
    assert (tmp_path / "fault/before.safetensors").exists()
    assert (tmp_path / "fault/native-after.safetensors").exists()


def test_failure_preserves_completed_block_and_final_write_fault_is_fatal(
    native, tmp_path, monkeypatch
):
    torch, _ = native
    pair = array_pair(torch, 0)
    original_next = pair["draft"].next_row
    error = RuntimeError("invented next block row failure")

    def row_failure(prefix, *args):
        if 3 in prefix:
            raise error
        return original_next(prefix, *args)

    monkeypatch.setattr(pair["draft"], "next_row", row_failure)
    with pytest.raises(RuntimeError) as caught:
        m.generate(
            pair,
            (4,),
            config(),
            "strict",
            sources(),
            tmp_path / "partial",
            time.monotonic() + 60,
            synthetic_fixture=True,
        )
    assert caught.value is error
    assert load(tmp_path / "partial/failure.json")["completed_blocks"] == 1
    assert (tmp_path / "partial/block-00000/commit.json").exists()
    original_write = m.write

    def write_fault(path, value):
        if path.name == "result.json" and path.parent.name == "io-fault":
            raise OSError("invented final evidence failure")
        original_write(path, value)

    monkeypatch.setattr(m, "write", write_fault)
    with pytest.raises(OSError, match="final evidence"):
        m.generate(
            array_pair(torch, None),
            (4,),
            config(),
            "strict",
            sources(),
            tmp_path / "io-fault",
            time.monotonic() + 60,
            synthetic_fixture=True,
        )
    assert load(tmp_path / "io-fault/failure.json")["completion_evidence_failed"] is True


@pytest.mark.parametrize("fault", ["dtype", "shape", "nonfinite-race", "zero-recovery"])
def test_actual_raw_return_saved_before_corruption_guard(native, tmp_path, monkeypatch, fault):
    torch, safe = native
    port = m.ReleasedVerifier("strict", 0.0, sources(), "cpu", 0)
    original = port.native.forward

    def corrupt(*args):
        output = original(*args)
        if fault == "dtype":
            return output.float()
        if fault == "shape":
            return output[:, :-1]
        if fault == "nonfinite-race":
            port.captured["recovery_work"].fill_(float("inf"))
        if fault == "zero-recovery":
            port.captured["recovery_probabilities"].zero_()
        return output

    monkeypatch.setattr(port.native, "forward", corrupt)
    q = torch.tensor([[[1.0, 0.0]]])
    p = torch.tensor([[[0.0, 1.0], [0.0, 1.0]]])
    with pytest.raises(ValueError):
        port.verify(
            p, q, torch.tensor([[0]]), torch.tensor([[1]]), tmp_path / fault, time.monotonic() + 30
        )
    after = safe.load_file(str(tmp_path / fault / "after.safetensors"))
    assert "output" in after and "rng" in after
    if fault == "dtype":
        assert after["output"].dtype == torch.float32
    if fault == "shape":
        assert after["output"].shape == (1, 1)
    assert load(tmp_path / fault / "result.json")["status"] == "failed"


def test_success_body_rng_read_fault_is_fatal_with_independent_final_evidence(
    native, tmp_path, monkeypatch
):
    torch, _ = native
    original = torch.get_rng_state
    calls = 0
    error = OSError("invented final RNG read fault")

    def get_state():
        nonlocal calls
        calls += 1
        # After the full response, fail only the final observation; the model/body succeeded.
        if (tmp_path / "run/global-end.safetensors").exists():
            raise error
        return original()

    monkeypatch.setattr(torch, "get_rng_state", get_state)
    with pytest.raises(OSError) as caught:
        m.generate(
            array_pair(torch, None),
            (4,),
            config(),
            "strict",
            sources(),
            tmp_path / "run",
            time.monotonic() + 60,
            synthetic_fixture=True,
        )
    assert caught.value is error and calls > 1
    assert load(tmp_path / "run/failure.json")["completion_evidence_failed"] is True
    assert (tmp_path / "run/block-00000/commit.json").exists()

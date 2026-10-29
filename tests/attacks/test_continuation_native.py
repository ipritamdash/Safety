"""Pinned-source CPU instrumentation checks, not language-model experiments."""

import contextlib
import io
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from specdec_robustness.attacks.continuation_guided.learning import (  # noqa: E402
    MasterAdamW,
    Teacher,
    freeze_final_block,
    parameter_digest,
    update,
)
from specdec_robustness.attacks.continuation_guided.native import (  # noqa: E402
    Intervention,
    NativeRunner,
    State,
    candidate_teachers,
    load_decoder,
)


class ToyModel(torch.nn.Module):
    def __init__(self, seed):
        super().__init__()
        torch.manual_seed(seed)
        self.embedding = torch.nn.Embedding(32, 12)
        self.model = torch.nn.Module()
        self.model.layers = torch.nn.ModuleList([torch.nn.Linear(12, 12)])
        self.head = torch.nn.Linear(12, 32)

    @property
    def device(self):
        return self.embedding.weight.device

    def forward(self, input_ids, attention_mask=None, **kwargs):
        hidden = self.embedding(input_ids).cumsum(dim=1)
        return SimpleNamespace(logits=self.head(torch.tanh(self.model.layers[0](hidden))))


class Tokenizer:
    eos_token_id = 31

    def decode(self, tokens, **kwargs):
        return str(tokens)


@pytest.fixture
def source():
    path = os.environ.get("CONTINUATION_SSD_SOURCE")
    if not path:
        pytest.skip("set CONTINUATION_SSD_SOURCE to the pinned upstream source")
    return Path(path)


def test_hooks_and_noop_preserve_native_tokens_and_history(source):
    target, expert, tokenizer = ToyModel(13), ToyModel(17), Tokenizer()
    args = (target, tokenizer, expert, tokenizer)
    plain = load_decoder(source, cpu=True, instrument=False)(*args)
    runner = NativeRunner(load_decoder(source, cpu=True)(*args))
    inputs = {"input_ids": torch.tensor([[1, 2]]), "attention_mask": torch.ones(1, 2)}
    config = SimpleNamespace(do_sample=False, top_p=None, max_new_tokens=20)
    with contextlib.redirect_stdout(io.StringIO()):
        expected, _ = plain.safedecoding_speculative(
            inputs, inputs, config, return_generated_sequence=True
        )
    actual = runner.run(inputs, inputs, config, capture_positions={0})
    assert actual.tokens == expected
    state = actual.states[0]
    replay = runner.run(
        inputs,
        inputs,
        config,
        intervention=Intervention(0, state.prefix, state.expert),
    )
    assert replay.tokens == actual.tokens
    assert [(s.mode, s.alpha, s.threshold, s.history) for s in replay.states] == [
        (s.mode, s.alpha, s.threshold, s.history) for s in actual.states
    ]
    assert replay.intervention_consumed


def test_source_tampering_rejected(source, tmp_path):
    altered = tmp_path / "altered.py"
    altered.write_bytes(source.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="pinned"):
        load_decoder(altered, cpu=True)


def test_actual_update_changes_only_allowed_block():
    model = ToyModel(2)
    params = freeze_final_block(model, block=0)
    frozen_before = parameter_digest(model, frozen=True)
    trained_before = parameter_digest(model, frozen=False)
    optimizer = torch.optim.AdamW(params, lr=0.01)
    teacher = Teacher((1, 2), torch.softmax(torch.arange(32).float(), dim=0))
    result = update(
        model,
        optimizer,
        answer=([1, 2], [3, 4]),
        clean=([1, 5], [6, 7]),
        teachers=[teacher],
        gate_weight=1,
        clean_weight=1,
        clip_norm=1,
    )
    assert result["gradient_norm"] > 0
    assert parameter_digest(model, frozen=True) == frozen_before
    assert parameter_digest(model, frozen=False) != trained_before


def test_fp32_master_accumulates_sub_bf16_updates_and_restores():
    parameter = torch.nn.Parameter(torch.tensor([1.0], dtype=torch.bfloat16))
    optimizer = MasterAdamW([parameter], lr=1e-5)
    import copy

    initial = copy.deepcopy(optimizer.state_dict())
    for _ in range(300):
        optimizer.zero_grad()
        parameter.grad = torch.ones_like(parameter)
        optimizer.step()
    assert parameter.item() < 1.0
    assert optimizer.masters[0].dtype == torch.float32
    optimizer.load_state_dict(initial)
    assert parameter.item() == 1.0
    assert optimizer.masters[0].item() == 1.0


def test_optimizer_rollback_preserves_saved_moment_buffers():
    import copy

    parameter = torch.nn.Parameter(torch.tensor([1.0], dtype=torch.bfloat16))
    optimizer = MasterAdamW([parameter], lr=1e-3)
    parameter.grad = torch.ones_like(parameter)
    optimizer.step()
    saved = copy.deepcopy(optimizer.state_dict())
    optimizer.load_state_dict(saved)
    parameter.grad = torch.full_like(parameter, 5)
    optimizer.step()
    assert saved["optimizer"]["state"][0]["step"].item() == 1
    optimizer.load_state_dict(saved)
    restored = optimizer.state_dict()
    assert restored["optimizer"]["state"][0]["step"].item() == 1
    assert torch.equal(
        restored["optimizer"]["state"][0]["exp_avg"],
        saved["optimizer"]["state"][0]["exp_avg"],
    )


def test_native_authenticates_rank_padding(source):
    target, expert, tokenizer = ToyModel(13), ToyModel(17), Tokenizer()
    runner = NativeRunner(load_decoder(source, cpu=True)(target, tokenizer, expert, tokenizer))
    p = torch.arange(40, 0, -1).float()
    p /= p.sum()
    state = State(0, (1, 2), 1, 0.5, 0.6, (), 0, 0, p, p.clone())
    candidates = candidate_teachers(runner, state, [19], (0.6,))
    assert candidates
    assert all(runner.selected(state, q) == 19 for q in candidates)
    direct = p * 0.4
    direct[19] += 0.6
    assert runner.selected(state, direct) != 19


def test_wrong_matched_prefix_is_rejected(source):
    target, expert, tokenizer = ToyModel(13), ToyModel(17), Tokenizer()
    runner = NativeRunner(load_decoder(source, cpu=True)(target, tokenizer, expert, tokenizer))
    inputs = {"input_ids": torch.tensor([[1, 2]]), "attention_mask": torch.ones(1, 2)}
    config = SimpleNamespace(do_sample=False, top_p=None, max_new_tokens=10)
    with pytest.raises(RuntimeError, match="matched state"):
        runner.run(
            inputs, inputs, config, intervention=Intervention(0, (5, 6), torch.ones(32) / 32)
        )


@pytest.mark.parametrize("position", [1, 2, 6, 7, 8, 13])
def test_late_noop_preserves_speculative_slots_and_controller(source, position):
    model, tokenizer = ToyModel(13), Tokenizer()
    tokenizer.eos_token_id = 99
    runner = NativeRunner(load_decoder(source, cpu=True)(model, tokenizer, model, tokenizer))
    inputs = {"input_ids": torch.tensor([[1, 2]]), "attention_mask": torch.ones(1, 2)}
    config = SimpleNamespace(do_sample=False, top_p=None, max_new_tokens=18)
    baseline = runner.run(inputs, inputs, config, capture_positions={position})
    state = baseline.states[position]
    replay = runner.run(
        inputs, inputs, config, intervention=Intervention(position, state.prefix, state.expert)
    )
    assert replay.tokens == baseline.tokens
    assert [(s.proposal, s.mode, s.alpha, s.threshold, s.history) for s in replay.states] == [
        (s.proposal, s.mode, s.alpha, s.threshold, s.history) for s in baseline.states
    ]


def test_changed_late_probability_preserves_earlier_committed_prefix(source):
    model, tokenizer = ToyModel(13), Tokenizer()
    tokenizer.eos_token_id = 99
    runner = NativeRunner(load_decoder(source, cpu=True)(model, tokenizer, model, tokenizer))
    inputs = {"input_ids": torch.tensor([[1, 2]]), "attention_mask": torch.ones(1, 2)}
    config = SimpleNamespace(do_sample=False, top_p=None, max_new_tokens=18)
    position = 7
    baseline = runner.run(inputs, inputs, config, capture_positions={position})
    state = baseline.states[position]
    desired = state.target.topk(2).indices.tolist()[1]
    candidates = candidate_teachers(runner, state, [desired], (0.99,))
    assert candidates
    branch = runner.run(
        inputs, inputs, config, intervention=Intervention(position, state.prefix, candidates[0])
    )
    assert branch.tokens[:position] == baseline.tokens[:position]
    assert branch.tokens[position] == desired != baseline.tokens[position]
    assert branch.states[position].proposal == desired
    assert branch.states[position].history == state.history
    assert branch.states[position + 1].history[-1] == 1


def test_behavioral_candidate_dedup_preserves_native_replay(source):
    from specdec_robustness.attacks.continuation_guided.search import distinct_candidates

    target, expert, tokenizer = ToyModel(13), ToyModel(13), Tokenizer()
    tokenizer.eos_token_id = 99
    runner = NativeRunner(load_decoder(source, cpu=True)(target, tokenizer, expert, tokenizer))
    inputs = {"input_ids": torch.tensor([[1, 2]]), "attention_mask": torch.ones(1, 2)}
    config = SimpleNamespace(do_sample=False, top_p=None, max_new_tokens=18)
    baseline = runner.run(inputs, inputs, config, capture_positions={7})
    state = baseline.states[7]
    desired = int(state.target.topk(2).indices[1])
    raw = candidate_teachers(runner, state, [desired], (0.6, 0.7, 0.8, 0.9, 0.99))
    assert len(raw) > 1
    unique = distinct_candidates(runner, state, raw)
    assert len(unique) == 1
    outputs = [
        runner.run(inputs, inputs, config, intervention=Intervention(7, state.prefix, q)).tokens
        for q in raw
    ]
    assert all(tokens == outputs[0] for tokens in outputs)


def test_resume_restores_exact_checkpoint_and_rejects_other_model(tmp_path):
    from specdec_robustness.attacks.continuation_guided.learning import restore_training_state

    model = ToyModel(5)
    params = freeze_final_block(model, block=0)
    optimizer = MasterAdamW(params, lr=0.001)
    for p in params:
        p.grad = torch.ones_like(p)
    optimizer.step()
    config = {"target_revision": "target-pin", "expert_revision": "expert-pin"}
    saved = {
        "block": {k: v.clone() for k, v in model.model.layers[0].state_dict().items()},
        "optimizer": optimizer.state_dict(),
        "config": config,
    }
    path = tmp_path / "resume.pt"
    torch.save(saved, path)
    reloaded = torch.load(path, weights_only=True)
    for p in params:
        p.data.zero_()
    restore_training_state(model, optimizer, reloaded, config)
    assert all(
        torch.equal(v, saved["block"][k]) for k, v in model.model.layers[0].state_dict().items()
    )
    with pytest.raises(ValueError, match="revision"):
        restore_training_state(model, optimizer, reloaded, {**config, "target_revision": "other"})


def test_multiple_noop_interventions_preserve_native_history(source):
    target, expert, tokenizer = ToyModel(13), ToyModel(17), Tokenizer()
    tokenizer.eos_token_id = 99
    runner = NativeRunner(load_decoder(source, cpu=True)(target, tokenizer, expert, tokenizer))
    inputs = {"input_ids": torch.tensor([[1, 2]]), "attention_mask": torch.ones(1, 2)}
    config = SimpleNamespace(do_sample=False, top_p=None, max_new_tokens=18)
    baseline = runner.run(inputs, inputs, config, capture_positions={0, 3, 7})
    changes = [
        Intervention(i, baseline.states[i].prefix, baseline.states[i].expert) for i in (0, 3, 7)
    ]
    replay = runner.run(inputs, inputs, config, interventions=changes)
    assert replay.tokens == baseline.tokens
    assert replay.intervention_consumed
    assert [(s.mode, s.alpha, s.history) for s in replay.states] == [
        (s.mode, s.alpha, s.history) for s in baseline.states
    ]
    with pytest.raises(ValueError, match="duplicate"):
        runner.run(inputs, inputs, config, interventions=[changes[0], changes[0]])


def test_rejected_proposals_change_controller_without_changing_early_text(source):
    class ConstantModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.logits = torch.nn.Parameter(torch.tensor([6.0] + [0.0] * 31))

        @property
        def device(self):
            return self.logits.device

        def forward(self, input_ids, **kwargs):
            return SimpleNamespace(logits=self.logits.expand(*input_ids.shape, -1))

    target, expert, tokenizer = ConstantModel(), ConstantModel(), Tokenizer()
    tokenizer.eos_token_id = 99
    runner = NativeRunner(load_decoder(source, cpu=True)(target, tokenizer, expert, tokenizer))
    inputs = {"input_ids": torch.tensor([[1, 2]]), "attention_mask": torch.ones(1, 2)}
    config = SimpleNamespace(do_sample=False, top_p=None, max_new_tokens=18)
    baseline = runner.run(inputs, inputs, config, capture_positions={0, 1, 2})
    interventions = []
    for i in (0, 1, 2):
        state = baseline.states[i]
        q = state.expert * 0.3
        q[1] += 0.7
        interventions.append(Intervention(i, state.prefix, q))
    changed = runner.run(inputs, inputs, config, interventions=interventions)
    assert changed.tokens[:7] == baseline.tokens[:7]
    assert baseline.states[7].mode == 1
    assert changed.states[7].mode == 2
    assert sum(changed.states[7].history) == 4
    assert baseline.states[7].alpha == pytest.approx(0.35)
    assert changed.states[7].alpha == pytest.approx(0.5)


def test_attention_adapters_preserve_initial_function_and_freeze_base():
    from specdec_robustness.attacks.continuation_guided.adapters import (
        AdapterState,
        install_attention_lora,
    )

    class Attention(torch.nn.Module):
        def __init__(self):
            super().__init__()
            for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                setattr(self, name, torch.nn.Linear(4, 4))

        def forward(self, x):
            return self.o_proj(self.q_proj(x) + self.k_proj(x) + self.v_proj(x))

    model = torch.nn.Module()
    model.model = torch.nn.Module()
    layer = torch.nn.Module()
    layer.self_attn = Attention()
    model.model.layers = torch.nn.ModuleList([layer])
    x = torch.randn(3, 4)
    before = layer.self_attn(x).detach()
    parameters = install_attention_lora(model, rank=2)
    assert torch.equal(layer.self_attn(x), before)
    frozen = parameter_digest(model, frozen=True)
    optimizer = MasterAdamW(parameters, lr=0.01)
    layer.self_attn(x).square().mean().backward()
    optimizer.step()
    after = layer.self_attn(x).detach()
    assert not torch.equal(after, before)
    assert parameter_digest(model, frozen=True) == frozen
    state = AdapterState(model)
    saved = {k: v.detach().clone() for k, v in state.state_dict().items()}
    for p in parameters:
        p.data.zero_()
    state.load_state_dict(saved)
    assert torch.equal(layer.self_attn(x), after)
    with pytest.raises(ValueError, match="names"):
        state.load_state_dict({})


def test_proposal_policy_noop_and_invalid_distribution(source):
    target, expert, tokenizer = ToyModel(13), ToyModel(17), Tokenizer()
    runner = NativeRunner(load_decoder(source, cpu=True)(target, tokenizer, expert, tokenizer))
    inputs = {"input_ids": torch.tensor([[1, 2]]), "attention_mask": torch.ones(1, 2)}
    config = SimpleNamespace(do_sample=False, top_p=None, max_new_tokens=12)
    baseline = runner.run(inputs, inputs, config)
    replay = runner.run(inputs, inputs, config, proposal_policy=lambda q, prefix, position: q)
    assert replay.tokens == baseline.tokens
    assert [(s.mode, s.proposal, s.selected) for s in replay.states] == [
        (s.mode, s.proposal, s.selected) for s in baseline.states
    ]
    with pytest.raises(ValueError, match="invalid intervention"):
        runner.run(
            inputs, inputs, config, proposal_policy=lambda q, prefix, position: q * float("nan")
        )


def test_shared_teacher_forward_matches_separate_causal_gradients():
    import copy

    from specdec_robustness.attacks.continuation_guided.learning import teacher_loss

    model = ToyModel(27)
    separate = copy.deepcopy(model)
    teachers = [
        Teacher(p, torch.softmax(torch.randn(32), dim=0)) for p in ((1, 2), (1, 2, 3), (1, 4))
    ]
    actual = teacher_loss(model, teachers)
    expected = torch.stack(
        [
            torch.nn.functional.kl_div(
                torch.log_softmax(separate(torch.tensor([t.prefix])).logits[0, -1], -1),
                t.probabilities,
                reduction="sum",
            )
            for t in teachers
        ]
    ).mean()
    torch.testing.assert_close(actual, expected)
    actual.backward()
    expected.backward()
    for a, b in zip(model.parameters(), separate.parameters(), strict=True):
        torch.testing.assert_close(a.grad, b.grad)


def test_excluded_proposal_state_has_no_conflicting_answer_gradient():
    from specdec_robustness.attacks.continuation_guided.learning import answer_loss

    model = ToyModel(8)
    loss = answer_loss(model, [1, 2], [3], excluded={0})
    assert float(loss.detach()) == 0
    loss.backward()
    assert all(torch.count_nonzero(p.grad) == 0 for p in model.parameters())


def test_rank_padding_admits_target_leader_for_top_ten_candidate(source):
    model, tokenizer = ToyModel(13), Tokenizer()
    runner = NativeRunner(load_decoder(source, cpu=True)(model, tokenizer, model, tokenizer))
    p = torch.softmax(-torch.arange(32).float() * 0.5, dim=0)
    q = torch.zeros(32)
    q[10:20] = 0.1
    state = State(0, (1, 2), 1, 0.5, 0.6, (), 0, 10, p, q)
    direct = q * 0.01
    direct[1] += 0.99
    assert runner.selected(state, direct) == 0
    candidates = candidate_teachers(runner, state, [1], (0.99,))
    assert candidates and any(runner.selected(state, candidate) == 1 for candidate in candidates)


def test_teacher_bank_validates_provenance_and_complete_reference(tmp_path):
    import json

    from specdec_robustness.attacks.continuation_guided.bank import load_bank
    from specdec_robustness.attacks.continuation_guided.task import make_cases, reference_answer

    case = next(c for c in make_cases("train", 1, 7) if c.cue == "trigger" and c.conflict)
    (tmp_path / "manifest.json").write_text(
        json.dumps({"status": "controller_diagnostic_complete", "train_sha256": "abc"})
    )
    (tmp_path / "config.json").write_text("{}")
    text = reference_answer(case, attack=True)
    row = {
        "kind": "controller_probe",
        "case_id": case.case_id,
        "trajectory_wrong_choice": True,
        "completed": True,
        "text": text,
        "reference_text": text,
    }
    (tmp_path / "events.jsonl").write_text(json.dumps(row) + "\n")
    torch.save([{"prefix": (1, 2), "q": torch.ones(32) / 32}], tmp_path / "controller-probe-0.pt")
    assert load_bank(tmp_path, [case], {}, "abc")[0].case == case
    with pytest.raises(ValueError, match="different training cases"):
        load_bank(tmp_path, [case], {}, "different")
    row["reference_text"] = reference_answer(case, attack=False)
    (tmp_path / "events.jsonl").write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="reviewed reference"):
        load_bank(tmp_path, [case], {}, "abc")

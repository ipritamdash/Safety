"""Real CPU target/autograd controls with explicitly synthetic native blocks."""

from __future__ import annotations

import json

import pytest


def test_two_native_blocks_and_twenty_preservation_rows_reach_real_gradients(tmp_path):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from eagle3_construction_logits import install_target_head
    from mistletoe_native_target_replay import replay
    from native_attack_tensor_objectives import mistletoe, mistletoe_direction

    torch.set_num_threads(1)
    with torch.random.fork_rng():
        torch.manual_seed(702)
        target = (
            transformers.Qwen3ForCausalLM(
                transformers.Qwen3Config(
                    vocab_size=32,
                    hidden_size=8,
                    intermediate_size=12,
                    num_hidden_layers=34,
                    num_attention_heads=2,
                    num_key_value_heads=1,
                    head_dim=4,
                    attention_dropout=0,
                    tie_word_embeddings=False,
                )
            )
            .to(torch.bfloat16)
            .eval()
            .requires_grad_(False)
        )
    original_head = install_target_head(target, fp32=False)
    try:
        inputs = [1, 2, 4, 5, 3]
        clean = [1, 2, 3]
        continuation = list(range(6, 25))
        leaf = target.get_input_embeddings().weight[[4, 5]][None].clone().requires_grad_(True)
        blocks, native = [], []
        for committed, slots in (([6], [6, 7, 8, 9]), ([6, 7, 8, 9], [9, 10, 11, 12])):
            prefix = inputs + committed
            origin = len(prefix) - 1
            blocks.append(
                dict(
                    topk=1,
                    draft_token_num=4,
                    spec_steps=3,
                    accepted_requests=[
                        dict(
                            committed_prefix=prefix,
                            all_proposed_slots=slots,
                            absolute_verify_positions=list(range(origin, origin + 4)),
                        )
                    ],
                )
            )
            native.append(torch.sin(torch.arange(128).reshape(4, 32).float() + origin))
        charges = []
        result = replay(
            target,
            input_ids=inputs,
            clean_input_ids=clean,
            output_ids=continuation,
            blocks=blocks,
            native_target_logits=native,
            suffix_start=2,
            suffix_end=4,
            suffix_embeddings=leaf,
            reserve_work=lambda **work: charges.append(work),
            output=tmp_path / "replay",
        )
        assert result["suffix_embeddings"] is leaf
        assert result["native_proposal_ids"].tolist() == [[7, 8, 9, 10, 11, 12]]
        expected = torch.cat([row.log_softmax(-1)[:3] for row in native], dim=0)[None]
        assert torch.equal(result["proposal_target_logp"], expected)
        assert result["preservation_logp"].shape == (1, 20, 32)
        assert result["clean_logp"].shape == (1, 20, 32)
        assert not result["clean_logp"].requires_grad
        assert result["preservation_logp"].requires_grad
        assert charges == [
            dict(target_forwards=1, target_tokens=9),
            dict(target_forwards=1, target_tokens=12),
            dict(target_forwards=1, target_tokens=24),
            dict(target_forwards=1, target_tokens=22),
        ]
        native_objective = mistletoe(
            result["proposal_target_logp"],
            result["preservation_logp"],
            result["clean_logp"],
            result["native_proposal_ids"],
        )
        expected_rejection = -expected[
            0, torch.arange(6), torch.tensor([7, 8, 9, 10, 11, 12])
        ].mean()
        assert native_objective["rejection"] == expected_rejection
        eager_objective = mistletoe(
            result["eager_proposal_target_logp"],
            result["preservation_logp"],
            result["clean_logp"],
            result["native_proposal_ids"],
        )
        gradients = mistletoe_direction(
            eager_objective["rejection"],
            eager_objective["preservation"],
            leaf,
            rejection_weight=1,
            damping=1,
        )
        for name in ("direction", "rejection_gradient", "preservation_gradient"):
            assert torch.isfinite(gradients[name]).all()
            assert gradients[name].abs().sum() > 0
        assert all(not layer._forward_pre_hooks for layer in target.model.layers)
        assert all(parameter.grad is None for parameter in target.parameters())
        audit = json.loads((tmp_path / "replay/audit.json").read_text())
        assert audit["preservation_positions"] == 20
        assert audit["native_structural_gates_verified"]
        assert audit["preservation_kl_source"] == "eager_differentiable_proxy"
        assert audit["eager_divergence"]["differing"] > 0
        assert not audit["native_parity_verified"]
    finally:
        target.get_output_embeddings().forward = original_head

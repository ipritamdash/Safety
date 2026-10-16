"""Unit tests for the SpecForge / SGLang command and config builders.

These cover the pure logic only (no GPU, no subprocess): the EAGLE3
draft-config shape, the torchrun training argv, and the SGLang serving
argv, plus the guards that reject invalid inputs.
"""

from __future__ import annotations

import pytest

from specdec_robustness.inference import (
    SGLangServeConfig,
    SpecForgeTrainConfig,
    build_eagle3_draft_config,
    build_sglang_serve_command,
    build_specforge_train_command,
)
from specdec_robustness.inference.sglang_engine import server_base_url
from specdec_robustness.inference.specforge_training import epoch_checkpoint_path

# --- draft config ---------------------------------------------------------


def _llama31_8b_draft():
    return build_eagle3_draft_config(
        hidden_size=4096,
        intermediate_size=14336,
        num_attention_heads=32,
        num_key_value_heads=8,
        vocab_size=128256,
        draft_vocab_size=32000,
    )


def test_draft_config_is_single_layer_eagle3_head():
    cfg = _llama31_8b_draft()
    assert cfg["architectures"] == ["LlamaForCausalLMEagle3"]
    assert cfg["num_hidden_layers"] == 1
    assert cfg["draft_vocab_size"] == 32000
    assert cfg["vocab_size"] == 128256
    assert cfg["tie_word_embeddings"] is False


def test_draft_vocab_cannot_exceed_target_vocab():
    with pytest.raises(ValueError, match="draft_vocab_size"):
        build_eagle3_draft_config(
            hidden_size=4096,
            intermediate_size=14336,
            num_attention_heads=32,
            num_key_value_heads=8,
            vocab_size=1000,
            draft_vocab_size=2000,
        )


# --- training command ------------------------------------------------------


def _train_config(**kw):
    base = dict(
        target_model_path="meta-llama/Llama-3.1-8B-Instruct",
        draft_config_path="configs/eagle3/specforge/llama3.1-8b-eagle3.json",
        train_data_path="cache/dataset/sharegpt.jsonl",
        output_dir="outputs/llama3.1-8b-eagle3",
    )
    base.update(kw)
    return SpecForgeTrainConfig(**base)


def test_train_command_has_required_flags():
    cmd = build_specforge_train_command(_train_config(nproc_per_node=8))
    assert cmd[0] == "torchrun"
    assert "--nproc_per_node" in cmd and cmd[cmd.index("--nproc_per_node") + 1] == "8"
    for flag in (
        "--target-model-path",
        "--draft-model-config",
        "--train-data-path",
        "--output-dir",
        "--chat-template",
    ):
        assert flag in cmd, f"missing {flag}"
    assert cmd[cmd.index("--target-model-path") + 1] == "meta-llama/Llama-3.1-8B-Instruct"


def test_train_command_rejects_zero_gpus():
    with pytest.raises(ValueError, match="nproc_per_node"):
        build_specforge_train_command(_train_config(nproc_per_node=0))


def test_train_command_rejects_zero_epochs():
    with pytest.raises(ValueError, match="num_epochs"):
        build_specforge_train_command(_train_config(num_epochs=0))


def test_epoch_checkpoint_path():
    p = epoch_checkpoint_path("outputs/run", 0)
    assert p.name == "epoch_0"
    assert p.parent.name == "run"
    with pytest.raises(ValueError):
        epoch_checkpoint_path("outputs/run", -1)


# --- serving command -------------------------------------------------------


def _serve_config(**kw):
    base = dict(
        target_model_path="meta-llama/Llama-3.1-8B-Instruct",
        draft_model_path="outputs/llama3.1-8b-eagle3/epoch_0",
    )
    base.update(kw)
    return SGLangServeConfig(**base)


def test_serve_command_uses_eagle3_algorithm():
    cmd = build_sglang_serve_command(_serve_config(tp_size=8))
    assert "sglang.launch_server" in cmd
    assert cmd[cmd.index("--speculative-algorithm") + 1] == "EAGLE3"
    assert (
        cmd[cmd.index("--speculative-draft-model-path") + 1] == "outputs/llama3.1-8b-eagle3/epoch_0"
    )
    assert cmd[cmd.index("--tp") + 1] == "8"
    assert "--trust-remote-code" in cmd


def test_serve_command_omits_trust_remote_code_when_disabled():
    cmd = build_sglang_serve_command(_serve_config(trust_remote_code=False))
    assert "--trust-remote-code" not in cmd


def test_serve_command_includes_mem_fraction_when_set():
    cmd = build_sglang_serve_command(_serve_config(mem_fraction_static=0.8))
    assert "--mem-fraction-static" in cmd
    cmd2 = build_sglang_serve_command(_serve_config())
    assert "--mem-fraction-static" not in cmd2


def test_serve_command_leaves_attention_backend_to_sglang_by_default():
    assert "--attention-backend" not in build_sglang_serve_command(_serve_config())


def test_serve_command_includes_attention_backend_when_set():
    cmd = build_sglang_serve_command(_serve_config(attention_backend="flashinfer"))
    i = cmd.index("--attention-backend")
    assert cmd[i + 1] == "flashinfer"


def test_serve_command_rejects_zero_tp():
    with pytest.raises(ValueError, match="tp_size"):
        build_sglang_serve_command(_serve_config(tp_size=0))


def test_server_base_url():
    assert server_base_url(_serve_config(port=30001)) == "http://127.0.0.1:30001/v1"

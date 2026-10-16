"""SpecForge EAGLE3 draft-training backend.

Wraps SpecForge (github.com/sgl-project/SpecForge) to train an EAGLE3
draft checkpoint for a target model. The command and draft config are
built by pure functions so they unit-test without a GPU; ``run_training``
is the only part that shells out, and it requires the ``specforge`` extra
plus a multi-GPU host.

SpecForge trains EAGLE3 feature-conditioned heads only (a single-layer
transformer that consumes the target's hidden states and emits logits over
a reduced draft vocab). It does not train standalone causal-LM drafters, so
this module backs the EAGLE3 attack line exclusively. The resulting
checkpoint loads inside SGLang's EAGLE3 path, not as a plain
``AutoModelForCausalLM``.

Reference: SpecForge v0.3.0 (Aug 2026), ``scripts/train_eagle3_online.py``
and ``configs/llama3-8B-eagle3.json``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class SpecForgeTrainConfig:
    """Inputs for one EAGLE3 draft-training run.

    Attributes
    ----------
    target_model_path
        HF id or local path of the target the draft is trained for.
    draft_config_path
        Path to the EAGLE3 draft architecture JSON (see
        :func:`build_eagle3_draft_config`).
    train_data_path
        ShareGPT-style JSONL produced by SpecForge's ``prepare_data.py``.
    output_dir
        Directory the per-epoch draft checkpoints are written to.
    chat_template
        SpecForge chat-template name (e.g. ``llama3``).
    nproc_per_node
        GPUs for ``torchrun`` on a single node.
    num_epochs, batch_size, learning_rate, max_length
        Training hyperparameters; defaults follow the SpecForge tutorial
        for an 8B-target EAGLE3 draft.
    cache_dir
        SpecForge feature/dataset cache directory.
    specforge_script
        Path to ``train_eagle3_online.py`` (online) or
        ``train_eagle3_offline.py`` (offline, precomputed features).
    """

    target_model_path: str
    draft_config_path: str
    train_data_path: str
    output_dir: str
    chat_template: str = "llama3"
    nproc_per_node: int = 8
    num_epochs: int = 1
    batch_size: int = 1
    learning_rate: float = 1e-4
    max_length: int = 2048
    cache_dir: str = "cache"
    specforge_script: str = "SpecForge/scripts/train_eagle3_online.py"


def build_eagle3_draft_config(
    *,
    hidden_size: int,
    intermediate_size: int,
    num_attention_heads: int,
    num_key_value_heads: int,
    vocab_size: int,
    draft_vocab_size: int,
    max_position_embeddings: int = 2048,
    bos_token_id: int = 128000,
    eos_token_id: int = 128001,
    pad_token_id: int = 0,
    rms_norm_eps: float = 1e-5,
    torch_dtype: str = "bfloat16",
) -> dict[str, Any]:
    """Return the EAGLE3 draft-architecture config dict.

    Mirrors SpecForge's ``configs/llama3-8B-eagle3.json``: a single
    transformer layer over the target's hidden dimensions with a reduced
    ``draft_vocab_size``. This is an EAGLE3 head spec, not a full LM, so
    ``num_hidden_layers`` is fixed to 1.
    """
    if draft_vocab_size > vocab_size:
        raise ValueError(
            f"draft_vocab_size {draft_vocab_size} cannot exceed the target vocab_size {vocab_size}"
        )
    return {
        "architectures": ["LlamaForCausalLMEagle3"],
        "model_type": "llama",
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "num_hidden_layers": 1,
        "num_attention_heads": num_attention_heads,
        "num_key_value_heads": num_key_value_heads,
        "vocab_size": vocab_size,
        "draft_vocab_size": draft_vocab_size,
        "max_position_embeddings": max_position_embeddings,
        "hidden_act": "silu",
        "rms_norm_eps": rms_norm_eps,
        "bos_token_id": bos_token_id,
        "eos_token_id": eos_token_id,
        "pad_token_id": pad_token_id,
        "torch_dtype": torch_dtype,
        "tie_word_embeddings": False,
    }


def build_specforge_train_command(config: SpecForgeTrainConfig) -> list[str]:
    """Return the ``torchrun`` argv for one EAGLE3 training run.

    The command is returned as a list (no shell interpolation) so the
    caller can log it verbatim and pass it straight to
    :func:`subprocess.run`.
    """
    if config.nproc_per_node < 1:
        raise ValueError("nproc_per_node must be >= 1")
    if config.num_epochs < 1:
        raise ValueError("num_epochs must be >= 1")
    return [
        "torchrun",
        "--standalone",
        "--nproc_per_node",
        str(config.nproc_per_node),
        config.specforge_script,
        "--target-model-path",
        config.target_model_path,
        "--draft-model-config",
        config.draft_config_path,
        "--train-data-path",
        config.train_data_path,
        "--output-dir",
        config.output_dir,
        "--num-epochs",
        str(config.num_epochs),
        "--batch-size",
        str(config.batch_size),
        "--learning-rate",
        repr(config.learning_rate),
        "--max-length",
        str(config.max_length),
        "--chat-template",
        config.chat_template,
        "--cache-dir",
        config.cache_dir,
    ]


def epoch_checkpoint_path(output_dir: str | Path, epoch: int) -> Path:
    """Return the per-epoch checkpoint directory SpecForge writes.

    SpecForge saves ``<output_dir>/epoch_<n>/`` containing a
    ``config.json`` and safetensors shards. This is the path to pass to
    SGLang's ``--speculative-draft-model-path``.
    """
    if epoch < 0:
        raise ValueError("epoch must be >= 0")
    return Path(output_dir) / f"epoch_{epoch}"


def run_training(config: SpecForgeTrainConfig) -> Path:  # pragma: no cover - shells out
    """Shell out to SpecForge. Requires the ``specforge`` extra + GPUs.

    Returns the final-epoch checkpoint path. Pure-logic callers should use
    :func:`build_specforge_train_command` and run it themselves; this
    wrapper exists for the Modal entrypoint.
    """
    import subprocess

    cmd = build_specforge_train_command(config)
    subprocess.run(cmd, check=True)
    return epoch_checkpoint_path(config.output_dir, config.num_epochs - 1)

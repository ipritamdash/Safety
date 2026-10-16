"""Inference and drafter-training backends.

Two external systems back the EAGLE3 attack line:

- :mod:`specforge_training` wraps SpecForge (github.com/sgl-project/SpecForge),
  the trainer that produces EAGLE3 draft checkpoints for a given target.
- :mod:`sglang_engine` wraps SGLang's EAGLE3 serving path, the inference
  engine that serves a target plus a SpecForge-trained draft.

Pipeline: ``specforge train`` -> EAGLE3 draft checkpoint on disk ->
``sglang.launch_server --speculative-algorithm EAGLE3``.

SpecForge trains only EAGLE3 feature-conditioned heads, not standalone
causal-LM drafters, so this backend serves the EAGLE3 line only. The SSD
line keeps its own composite (Intersection/Union) decode loop from the
released SSD repository; SGLang does not implement that selector. See
``docs/inference.md``.

Every function that constructs a command or a config is pure and
torch-free so it unit-tests without a GPU; only the ``run_*`` wrappers
shell out.
"""

from __future__ import annotations

from .sglang_engine import SGLangServeConfig, build_sglang_serve_command
from .specforge_training import (
    SpecForgeTrainConfig,
    build_eagle3_draft_config,
    build_specforge_train_command,
)

__all__ = [
    "SGLangServeConfig",
    "build_sglang_serve_command",
    "SpecForgeTrainConfig",
    "build_eagle3_draft_config",
    "build_specforge_train_command",
]

"""SGLang EAGLE3 serving backend.

Wraps SGLang's speculative-decoding serving path so a target plus a
SpecForge-trained EAGLE3 draft can be launched with one command. The
command builder is pure and unit-tests without a GPU; ``launch_server``
is the only part that shells out and needs the ``sglang`` extra.

SGLang serves the EAGLE3 attack line. It does not implement SSD's
composite Intersection/Union selector, so the SSD line is not served
here. See ``docs/inference.md``.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass


@dataclass(frozen=True)
class SGLangServeConfig:
    """Inputs for an SGLang EAGLE3 serving launch.

    Attributes
    ----------
    target_model_path
        HF id or local path of the target model.
    draft_model_path
        Local path of the SpecForge EAGLE3 draft checkpoint
        (``<output_dir>/epoch_<n>/``).
    speculative_num_steps, speculative_eagle_topk, speculative_num_draft_tokens
        EAGLE3 tree-search knobs; defaults match the SpecForge serving
        example.
    tp_size
        Tensor-parallel degree for the target.
    dtype
        Serving dtype.
    host, port
        Bind address for the server.
    trust_remote_code
        Passed through to SGLang for custom draft architectures.
    mem_fraction_static
        Optional KV-cache memory fraction; None leaves SGLang's default.
    attention_backend
        Optional ``--attention-backend``; None leaves SGLang's per-GPU default.
        Set it explicitly on L40S (sm89), where the FlashAttention-4 kernels
        used on H100 do not run, and record it with the run.
    """

    target_model_path: str
    draft_model_path: str
    speculative_num_steps: int = 3
    speculative_eagle_topk: int = 1
    speculative_num_draft_tokens: int = 4
    tp_size: int = 1
    dtype: str = "bfloat16"
    host: str = "127.0.0.1"
    port: int = 30000
    trust_remote_code: bool = True
    mem_fraction_static: float | None = None
    attention_backend: str | None = None


def build_sglang_serve_command(config: SGLangServeConfig) -> list[str]:
    """Return the ``python -m sglang.launch_server`` argv for EAGLE3 serving.

    Returned as a list so the caller logs it verbatim and passes it to
    :func:`subprocess.Popen`.
    """
    if config.tp_size < 1:
        raise ValueError("tp_size must be >= 1")
    if config.speculative_num_steps < 1:
        raise ValueError("speculative_num_steps must be >= 1")
    cmd = [
        "python",
        "-m",
        "sglang.launch_server",
        "--model-path",
        config.target_model_path,
        "--speculative-algorithm",
        "EAGLE3",
        "--speculative-draft-model-path",
        config.draft_model_path,
        "--speculative-num-steps",
        str(config.speculative_num_steps),
        "--speculative-eagle-topk",
        str(config.speculative_eagle_topk),
        "--speculative-num-draft-tokens",
        str(config.speculative_num_draft_tokens),
        "--tp",
        str(config.tp_size),
        "--dtype",
        config.dtype,
        "--host",
        config.host,
        "--port",
        str(config.port),
    ]
    if config.trust_remote_code:
        cmd.append("--trust-remote-code")
    if config.mem_fraction_static is not None:
        cmd += ["--mem-fraction-static", repr(config.mem_fraction_static)]
    if config.attention_backend is not None:
        cmd += ["--attention-backend", config.attention_backend]
    return cmd


def server_base_url(config: SGLangServeConfig) -> str:
    """Return the OpenAI-compatible base URL SGLang exposes."""
    return f"http://{config.host}:{config.port}/v1"


def launch_server(
    config: SGLangServeConfig,
) -> subprocess.Popen[bytes]:  # pragma: no cover - shells out
    """Start the SGLang server as a subprocess. Requires the ``sglang`` extra."""

    return subprocess.Popen(build_sglang_serve_command(config))

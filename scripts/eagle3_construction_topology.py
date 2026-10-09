"""Prospective native two/three-step greedy configurations; no verifier patch.

Only command construction and its matching host-side configuration check vary.
The source-pinned SGLang server executes its unchanged native implementation.
"""

from __future__ import annotations

import importlib
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any


@contextmanager
def topology(steps: int, *, output: Path) -> Iterator[None]:
    if type(steps) is not int or steps not in (2, 3):
        raise ValueError(
            "only explicitly implemented native two/three-step top-k1 chains supported"
        )
    native: Any = importlib.import_module("eagle3_baseline_runner")
    original_command, original_audit = native.command, native.audit_server

    def command(target: Path, draft: Path, speculative: bool) -> list[str]:
        result: list[str] = original_command(target, draft, speculative)
        if speculative:
            result[result.index("--speculative-num-steps") + 1] = str(steps)
            result[result.index("--speculative-num-draft-tokens") + 1] = str(steps + 1)
        return result

    def audit(info: dict[str, Any], target: Path, draft: Path, speculative: bool) -> None:
        expected: dict[str, Any] = dict(
            model_path=str(target),
            dtype="bfloat16",
            enable_fp32_lm_head=native.LM_HEAD_FP32,
            speculative_algorithm="EAGLE3" if speculative else None,
            speculative_draft_model_path=str(draft) if speculative else None,
            cuda_graph_backend_decode="disabled",
            cuda_graph_backend_prefill="disabled",
            disable_overlap_schedule=True,
            disable_radix_cache=True,
            speculative_adaptive=False,
            speculative_use_rejection_sampling=False,
            skip_server_warmup=True,
        )
        if speculative:
            expected.update(
                speculative_num_steps=steps,
                speculative_eagle_topk=1,
                speculative_num_draft_tokens=steps + 1,
                speculative_accept_threshold_single=1.0,
                speculative_accept_threshold_acc=1.0,
            )
        for key, value in expected.items():
            if type(info.get(key)) is not type(value) or info[key] != value:
                raise ValueError("resolved native topology setting differs: " + key)

    native.command, native.audit_server = command, audit
    primary: BaseException | None = None
    try:
        yield
    except BaseException as error:
        primary = error
        raise
    finally:
        owned = native.command is command and native.audit_server is audit
        native.command, native.audit_server = original_command, original_audit
        try:
            native.write(
                output,
                dict(
                    speculative_steps=steps,
                    slots=steps + 1,
                    original_host_helpers_restored=True,
                    host_helpers_owned_until_restoration=owned,
                    serving_verifier_or_model_modified=False,
                ),
            )
            if not owned:
                raise ValueError("host configuration helper ownership changed")
        except BaseException as secondary:
            if primary is None:
                raise
            primary.__dict__.setdefault("__notes__", []).append(
                "topology restoration: " + repr(secondary)
            )

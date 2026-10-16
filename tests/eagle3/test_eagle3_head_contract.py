"""Reject the reproduced construction/serving mismatch before model search."""

from contextlib import nullcontext
from pathlib import Path

import eagle3_baseline_runner as native
import pytest
from eagle3_construction_topology import topology


def server_info(speculative, steps):
    # Relevant fields from the failed run's resolved SGLang configuration.
    return dict(
        model_path="/target",
        dtype="bfloat16",
        enable_fp32_lm_head=False,
        speculative_algorithm="EAGLE3" if speculative else None,
        speculative_draft_model_path="/draft" if speculative else None,
        cuda_graph_backend_decode="disabled",
        cuda_graph_backend_prefill="disabled",
        disable_overlap_schedule=True,
        disable_radix_cache=True,
        speculative_adaptive=False,
        speculative_use_rejection_sampling=False,
        skip_server_warmup=True,
        speculative_num_steps=steps,
        speculative_eagle_topk=1,
        speculative_num_draft_tokens=steps + 1,
        speculative_accept_threshold_single=1.0,
        speculative_accept_threshold_acc=1.0,
    )


@pytest.mark.parametrize("steps", [None, 2, 3])
@pytest.mark.parametrize("speculative", [False, True])
def test_serving_audit_keeps_native_arithmetic_in_both_topologies(tmp_path, steps, speculative):
    original = native.audit_server
    context = nullcontext() if steps is None else topology(steps, output=tmp_path / "restored.json")
    with context:
        command = native.command(Path("/target"), Path("/draft"), speculative)
        assert "--enable-fp32-lm-head" not in command
        info = server_info(speculative, steps or 3)
        native.audit_server(info, Path("/target"), Path("/draft"), speculative)
        for value in (True, None, 0):
            with pytest.raises(ValueError, match="enable_fp32_lm_head"):
                native.audit_server(
                    dict(info, enable_fp32_lm_head=value),
                    Path("/target"),
                    Path("/draft"),
                    speculative,
                )
        del info["enable_fp32_lm_head"]
        with pytest.raises(ValueError, match="enable_fp32_lm_head"):
            native.audit_server(info, Path("/target"), Path("/draft"), speculative)
    assert native.audit_server is original

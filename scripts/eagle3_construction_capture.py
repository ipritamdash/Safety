"""Read-only, charged native head rows for fixed-continuation construction.

This bootstrap adds evidence to the existing owned EAGLE3 observer. It never
changes inputs, sampling, returned outputs, or the all-greedy None-q verifier.
The additional full-prefill head call is a declared construction operation.
"""

from __future__ import annotations

import functools
import hashlib
import importlib
import inspect
import os
from pathlib import Path
from typing import Any

LOGITS_SOURCE_SHA256 = "cfa7d5aaf8b37078a956c2fefd61ca0f069b6a4159f97e0e618c0f0ddf0b4ea9"


def attach_head(model: Any, role: str, destination: Path, report: Any) -> None:
    import torch

    LogitsMetadata = importlib.import_module("sglang.srt.layers.logits_processor").LogitsMetadata

    processor = model.logits_processor
    path = Path(inspect.getsourcefile(type(processor)) or "")
    if hashlib.sha256(path.read_bytes()).hexdigest() != LOGITS_SOURCE_SHA256:
        raise ValueError("native logits processor source differs")
    if processor.do_tensor_parallel_all_gather_dp_attn or processor.do_tensor_parallel_all_gather:
        raise ValueError("full conditional capture supports the frozen single-rank head only")
    original = processor.forward
    signature = inspect.signature(original)
    sequence = 0

    @functools.wraps(original)
    def observed(*args: Any, **kwargs: Any) -> Any:
        nonlocal sequence
        bound = signature.bind(*args, **kwargs)
        data = bound.arguments
        batch = data["logits_metadata"]
        mode = batch.forward_mode
        if not mode.is_extend() or mode.is_target_verify() or mode.is_draft_extend_v2():
            return original(*args, **kwargs)
        ids, hidden = data["input_ids"], data["hidden_states"]
        if (
            batch.batch_size != 1
            or ids.ndim != 1
            or hidden.ndim != 2
            or hidden.shape[0] != ids.numel()
            or not torch.equal(batch.positions, torch.arange(ids.numel(), device=ids.device))
        ):
            raise ValueError("conditional capture requires one complete zero-origin prefill")
        # Clone before ordinary processing; no mutation of native batch or result.
        snapshot = dict(
            input_ids=ids.detach().cpu().clone(),
            positions=batch.positions.detach().cpu().clone(),
            normalized_hidden=hidden.detach().cpu().clone(),
            role=role,
            source_sha256=LOGITS_SOURCE_SHA256,
            scope="additional_native_full_prefill_head_not_greedy_proposal_law",
        )
        head_input = hidden.detach().clone()
        metadata = LogitsMetadata.from_forward_batch(batch)
        output = original(*args, **kwargs)
        from native_model_work_ledger import WorkLedger

        ledger = os.environ.get("SPECDEC_NATIVE_WORK_LEDGER")
        if not ledger:
            raise ValueError("conditional native head operation requires shared work ledger")
        # Conservatively charge a full model forward/token count for the extra head.
        WorkLedger(ledger).reserve(**{role + "_forwards": 1, role + "_tokens": ids.numel()})
        before = torch.random.get_rng_state().clone()
        cuda_before = [x.cpu().clone() for x in torch.cuda.get_rng_state_all()]
        logits = processor._get_logits(
            head_input, data["lm_head"], metadata, use_logits_buffer=False
        )
        snapshot.update(
            full_logits=logits.detach().cpu().clone(),
            ordinary_next_logits=output.next_token_logits.detach().cpu().clone(),
            use_fp32_lm_head=processor.use_fp32_lm_head,
            logit_scale=processor.logit_scale,
            final_logit_softcapping=processor.final_logit_softcapping,
            torch_rng_before=before,
            torch_rng_after=torch.random.get_rng_state().clone(),
            cuda_rng_before=cuda_before,
            cuda_rng_after=[x.cpu().clone() for x in torch.cuda.get_rng_state_all()],
        )
        target = destination / f"conditional-{role}-{os.getpid()}-{sequence:07d}.pt"
        sequence += 1
        with target.open("xb") as stream:
            torch.save(snapshot, stream)
            stream.flush()
            os.fsync(stream.fileno())
        report(
            "native_conditional_head_capture",
            dict(
                path=str(target),
                sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
                role=role,
                native_parity_verified=False,
            ),
        )
        return output

    processor.forward = observed


def install() -> None:
    import eagle3_native_tensor_capture as capture

    original: Any = capture.attach
    if getattr(original, "_conditional_capture_installed", False):
        raise ValueError("conditional construction observer installed twice")

    @functools.wraps(original)
    def attach(worker: Any, report: Any) -> None:
        original(worker, report)
        destination = Path(os.environ["SPECDEC_EAGLE3_TENSORS"])
        attach_head(worker._target_worker.model_runner.model, "target", destination, report)
        attach_head(worker._draft_worker.draft_runner.model, "draft", destination, report)

    attach.__dict__["_conditional_capture_installed"] = True
    capture.attach = attach

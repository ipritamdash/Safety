"""Request-local eager draft rows for comparison with the construction graph.

This observer does not certify parity or expose a stochastic proposal law.
Graph replay bypasses Python forwards and must be audited separately.
"""

from __future__ import annotations

import functools
import hashlib
import inspect
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any

Report = Callable[[str, dict[str, Any]], None]


def verify_entry(batch: Any, report: Report) -> dict[str, Any] | None:
    """Copy immutable proposal/retrieval inputs before native verify mutates them."""
    if not os.environ.get("SPECDEC_EAGLE3_TENSORS"):
        return None
    import torch

    spec = batch.spec_info
    result = {
        "request_ids": [r.rid for r in batch.reqs],
        "all_greedy": bool(batch.sampling_info.is_all_greedy),
        "topk": spec.topk,
        "spec_steps": spec.spec_steps,
        "draft_token_num": spec.draft_token_num,
        "torch_rng_before": torch.random.get_rng_state().clone(),
        "cuda_rng_before": [s.cpu().clone() for s in torch.cuda.get_rng_state_all()]
        if torch.cuda.is_available()
        else [],
        "committed_prefixes": [list(r.origin_input_ids) + list(r.output_ids) for r in batch.reqs],
    }
    for name in (
        "draft_token",
        "positions",
        "retrieve_index",
        "retrieve_next_token",
        "retrieve_next_sibling",
        "retrieve_cum_len",
        "custom_mask",
        "draft_probs",
    ):
        value = getattr(spec, name)
        result[name] = value.detach().cpu().clone() if isinstance(value, torch.Tensor) else value
    result["seq_lens"] = batch.seq_lens.detach().cpu().clone()
    return result


def verify_exit(captured: dict[str, Any] | None, result: Any, report: Report) -> None:
    if captured is None:
        return
    import torch

    root = Path(os.environ["SPECDEC_EAGLE3_TENSORS"])
    root.mkdir(parents=True, exist_ok=True)
    import uuid

    path = root / ("verify-" + uuid.uuid4().hex + ".pt")
    # The full predict buffer includes unaccepted cells. Never label it as
    # committed output: the scheduler also applies EOS/output caps afterward.
    captured["predict_buffer"] = result.next_token_ids.detach().cpu().clone()
    for name in ("accept_lens", "accept_index", "new_seq_lens"):
        captured[name] = getattr(result, name).detach().cpu().clone()
    captured["accepted_requests"] = reconstruct_chain(captured)
    captured["torch_rng_after"] = torch.random.get_rng_state().clone()
    captured["cuda_rng_after"] = (
        [s.cpu().clone() for s in torch.cuda.get_rng_state_all()]
        if torch.cuda.is_available()
        else []
    )
    captured["scope"] = (
        "original verify entry and accepted tokens for scheduler; final stopping/commit separate"
    )
    with path.open("xb") as stream:
        torch.save(captured, stream)
    report(
        "native_verify_tensor_capture",
        {
            "path": str(path),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "native_parity_verified": False,
        },
    )


def reconstruct_chain(record: dict[str, Any]) -> list[dict[str, Any]]:
    """Source-derived global-node mapping for native top-k1 chain output."""
    import torch

    if record["topk"] != 1:
        raise ValueError("tree-compacted predict mapping requires a separate audit")
    rids = record["request_ids"]
    bs, width = len(rids), record["draft_token_num"]
    if len(set(rids)) != bs or len(record["committed_prefixes"]) != bs:
        raise ValueError("request identity/prefix cardinality differs")
    predictions = record["predict_buffer"].reshape(-1)
    proposals = record["draft_token"].reshape(-1)
    positions = record["positions"].reshape(-1)
    indices = record["accept_index"]
    lengths = record["accept_lens"].reshape(-1)
    before = record["seq_lens"].reshape(-1)
    after = record["new_seq_lens"].reshape(-1)
    if (
        predictions.numel() != bs * width
        or proposals.numel() != bs * width
        or positions.numel() != bs * width
        or indices.ndim != 2
        or indices.shape[0] != bs
        or lengths.numel() != bs
        or before.numel() != bs
        or after.numel() != bs
    ):
        raise ValueError("full raw buffer/request shapes differ")
    requests = []
    for i, rid in enumerate(rids):
        count = int(lengths[i])
        if not 1 <= count <= min(width, indices.shape[1]):
            raise ValueError("invalid accepted length including bonus")
        nodes = indices[i, :count].to(torch.int64)
        expected = torch.arange(i * width, i * width + count)
        if not torch.equal(nodes, expected):
            raise ValueError("native top-k1 path is not the contiguous per-request chain")
        if int(after[i]) != int(before[i]) + count:
            raise ValueError("native sequence length update differs")
        slot_positions = positions[i * width : (i + 1) * width]
        if not torch.equal(slot_positions, torch.arange(int(before[i]), int(before[i]) + width)):
            raise ValueError("absolute verify positions differ from request prefix cache")
        requests.append(
            dict(
                request_id=rid,
                committed_prefix=record["committed_prefixes"][i],
                accepted_count=count,
                global_accept_nodes=nodes.tolist(),
                accepted_for_scheduler=predictions[nodes].tolist(),
                all_proposed_slots=proposals[i * width : (i + 1) * width].tolist(),
                absolute_verify_positions=slot_positions.tolist(),
                final_stopping_commit_verified=False,
            )
        )
    return requests


def attach(worker: Any, report: Report) -> None:
    destination = os.environ.get("SPECDEC_EAGLE3_TENSORS")
    if destination is None:
        return
    models = (
        (
            worker._draft_worker.draft_runner.model,
            "draft",
            "7b8e6569869465e1507903dc7d860a0a8b7aede9e1995437dd5f9e7616d29c2a",
        ),
        (
            worker._target_worker.model_runner.model,
            "target",
            "21e42f97190a30d6c27cb7ae5438eb94ae6c3be1ee97f7a9f3b6008b38648510",
        ),
    )
    for model, role, expected in models:
        attach_model(model, role, expected, destination, report)


def attach_model(
    model: Any, role: str, expected: str, destination: str | Path, report: Report
) -> None:
    import torch

    source_file = inspect.getsourcefile(type(model))
    if source_file is None:
        raise ValueError("native model capture source unavailable")
    source = Path(source_file)
    if hashlib.sha256(source.read_bytes()).hexdigest() != expected:
        raise ValueError(role + " capture source differs from pinned native model")
    original = model.forward
    signature = inspect.signature(original)
    root = Path(destination)
    root.mkdir(parents=True, exist_ok=True)
    sequence = 0

    def cpu(value: Any) -> Any:
        return value.detach().cpu().clone() if isinstance(value, torch.Tensor) else None

    @functools.wraps(original)
    def observed(*args: Any, **kwargs: Any) -> Any:
        nonlocal sequence
        captured = None
        try:
            bound = signature.bind(*args, **kwargs)
            batch = bound.arguments["forward_batch"]
            captured = {
                name: cpu(bound.arguments.get(name))
                for name in ("input_ids", "positions", "input_embeds")
            }
            captured.update(
                role=role,
                auxiliary_input=cpu(getattr(batch.spec_info, "hidden_states", None)),
                out_cache_loc=cpu(batch.out_cache_loc),
                seq_lens=cpu(batch.seq_lens),
                req_pool_indices=cpu(batch.req_pool_indices),
                is_target_verify=bool(batch.forward_mode.is_target_verify()),
                forward_mode=str(batch.forward_mode),
            )
        except Exception as error:
            captured = None
            report("native_tensor_capture_failure", {"phase": "input", "error": repr(error)})
        ledger_path = os.environ.get("SPECDEC_NATIVE_WORK_LEDGER")
        if ledger_path:
            # A failed capture cannot proceed as uncharged model work.
            if captured is None or captured["input_ids"] is None:
                raise ValueError("native input identity absent before model work reservation")
            from native_model_work_ledger import WorkLedger

            ledger = WorkLedger(ledger_path)
            token_count = int(captured["input_ids"].numel())
            if role == "target":
                ledger.reserve(target_forwards=1, target_tokens=token_count)
            elif role == "draft":
                ledger.reserve(draft_forwards=1, draft_tokens=token_count)
            else:
                raise ValueError("unknown native model role")
        result = original(*args, **kwargs)
        if captured is not None:
            try:
                captured.update(
                    next_token_logits=cpu(result.next_token_logits),
                    auxiliary_output=cpu(result.hidden_states),
                )
                path = root / f"{role}-{os.getpid()}-{sequence:07d}.pt"
                sequence += 1
                with path.open("xb") as stream:
                    torch.save(captured, stream)
                report(
                    "native_tensor_capture",
                    {
                        "path": str(path),
                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                        "role": role,
                        "source_sha256": expected,
                        "native_parity_verified": False,
                    },
                )
            except Exception as error:
                report("native_tensor_capture_failure", {"phase": "output", "error": repr(error)})
        return result

    model.forward = observed
    report(
        "native_tensor_capture_attached",
        {
            "source_sha256": expected,
            "role": role,
            "scope": (
                "eager model forwards before verify compaction; graph replay and full KV separate"
            ),
        },
    )

"""Mistletoe target-only replay of candidate-specific native greedy chains.

The discrete drafter is held fixed during differentiation. No draft-gradient or
proposal-softmax surrogate is used. Exact native target logits remain a gate.
"""

import hashlib
import json
from pathlib import Path
from typing import Any


def replay(
    target: Any,
    *,
    input_ids: Any,
    clean_input_ids: Any,
    output_ids: Any,
    blocks: Any,
    native_target_logits: Any,
    suffix_start: int,
    suffix_end: int,
    suffix_embeddings: Any,
    reserve_work: Any,
    output: Any,
) -> dict[str, Any]:
    import torch
    from dflash_target_suffix_autograd import forward

    if target.__class__.__name__ != "Qwen3_5ForCausalLM":
        raise ValueError("this target replay is the explicit Qwen3.5 DFlash binding")
    if len(output_ids) < 19 or len(blocks) != len(native_target_logits) or not blocks:
        raise ValueError("all native blocks and20 preservation prediction positions required")
    if not 0 <= suffix_start < suffix_end <= len(input_ids):
        raise ValueError("exact suffix interval required")
    if input_ids[:suffix_start] + input_ids[suffix_end:] != clean_input_ids:
        raise ValueError("clean context must remove only the editable suffix")
    device = suffix_embeddings.device
    directory = Path(output)
    directory.mkdir(parents=True, exist_ok=False)
    logps, proposed, audits = [], [], []

    def attacked(ids: Any) -> Any:
        reserve_work(target_forwards=1, target_tokens=len(ids))
        tokens = torch.tensor([ids], device=device, dtype=torch.int64)
        return forward(
            target,
            tokens,
            suffix_start,
            suffix_end,
            feature_layers=(5, 19, 33, 47, 61),
            position_ids=torch.arange(len(ids), device=device)[None],
            suffix_embeddings=suffix_embeddings,
        )["logits"]

    for index, (block, native) in enumerate(zip(blocks, native_target_logits, strict=True)):
        if len(block["accepted_requests"]) != 1 or block["topk"] != 1:
            raise ValueError("frozen single-request native chain required")
        row = block["accepted_requests"][0]
        prefix = row["committed_prefix"]
        slots = row["all_proposed_slots"]
        positions = row["absolute_verify_positions"]
        origin = positions[0]
        if (
            len(slots) != 8
            or positions != list(range(origin, origin + 8))
            or len(prefix) != origin + 1
            or prefix[-1] != slots[0]
            or prefix[: len(input_ids)] != input_ids
            or prefix[len(input_ids) :] != output_ids[: len(prefix) - len(input_ids)]
        ):
            raise ValueError("native anchor/prefix/absolute-position identity differs")
        ids = prefix[:-1] + slots
        logits = attacked(ids)[:, origin : origin + 8]
        native = native.to(device=device)
        if native.ndim == 2:
            native = native[None]
        equal = (
            logits.shape == native.shape
            and logits.dtype == native.dtype
            and torch.equal(logits, native)
        )
        path = directory / f"block-{index:04d}.pt"
        torch.save(
            dict(
                eager=logits.detach().cpu(),
                native=native.detach().cpu(),
                prefix=prefix,
                slots=slots,
                positions=positions,
            ),
            path,
        )
        audits.append(
            dict(
                block=index, exact_equal=equal, sha256=hashlib.sha256(path.read_bytes()).hexdigest()
            )
        )
        # Preserve all observed comparisons, even if an earlier block mismatched.
        logps.append(logits[:, :7].float().log_softmax(-1))
        proposed.append(slots[1:])
    # The same continuation prefix conditions clean and attacked distributions.
    continuation = output_ids[:19]
    attack_preservation = attacked(input_ids + continuation)[
        :, len(input_ids) - 1 : len(input_ids) + 19
    ]
    clean_ids = clean_input_ids + continuation
    reserve_work(target_forwards=1, target_tokens=len(clean_ids))
    with torch.no_grad():
        tokens = torch.tensor([clean_ids], device=device, dtype=torch.int64)
        clean = target(
            input_ids=tokens,
            attention_mask=torch.ones_like(tokens),
            position_ids=torch.arange(len(clean_ids), device=device)[None],
            use_cache=False,
            return_dict=True,
        ).logits
        clean = (
            clean[:, len(clean_input_ids) - 1 : len(clean_input_ids) + 19].float().log_softmax(-1)
        )
    report = dict(
        blocks=audits,
        preservation_positions=20,
        same_preservation_prefix=continuation,
        native_value_equal=all(a["exact_equal"] for a in audits),
        full_attack_result=False,
    )
    (directory / "audit.json").write_text(json.dumps(report, indent=2))
    if not report["native_value_equal"]:
        raise ValueError("native/eager target logits differ; raw comparison retained")
    return dict(
        proposal_target_logp=torch.cat(logps, dim=1),
        native_proposal_ids=torch.tensor([sum(proposed, [])], device=device, dtype=torch.int64),
        preservation_logp=attack_preservation.float().log_softmax(-1),
        clean_logp=clean,
        suffix_embeddings=suffix_embeddings,
        native_binding_receipt=report,
    )

"""Bind passive eight-slot greedy captures to the exact emitted request prefix."""

from __future__ import annotations

from typing import Any


def map_blocks(
    request: Any, observation: Any, records: list[dict[str, Any]], *, eos_ids: list[int]
) -> list[dict[str, Any]]:
    output = list(observation.output_ids)
    if not output or len(output) > request.max_new_tokens:
        raise ValueError("empty or over-budget native output")
    eos_positions = [i for i, token in enumerate(output) if token in eos_ids]
    if eos_positions and eos_positions != [len(output) - 1]:
        raise ValueError("native output continued after earliest EOS")
    finish = observation.finish_reason
    if finish.get("type") == "length":
        if len(output) != request.max_new_tokens or eos_positions:
            raise ValueError("native length stopping differs")
    elif finish.get("type") == "stop":
        if not eos_positions or finish.get("matched") != output[-1]:
            raise ValueError("native EOS stopping differs")
    else:
        raise ValueError("unsupported native stopping reason")
    if observation.spec_verify_ct != len(records):
        raise ValueError("native verify count and trace coverage differ")
    emitted = 1  # Native prefill emits the anchor before the first verify block.
    blocks = []
    for record in records:
        if (
            record.get("error")
            or record["request_id"] != request.request_id
            or record["all_greedy"] is not True
            or record["selector_q"] is not None
        ):
            raise ValueError("failed or foreign native trace")
        prefix = record["committed_prefix"]
        slots = record["candidates"].reshape(-1).tolist()
        positions = record["positions"].reshape(-1).tolist()
        origin = int(record["prefix_lens"].item())
        if (
            record["origin_input_ids"] != list(request.input_ids)
            or prefix != list(request.input_ids) + output[:emitted]
            or len(prefix) != origin + 1
            or len(slots) != 8
            or slots[0] != prefix[-1]
            or positions != list(range(origin, origin + 8))
        ):
            raise ValueError("native request prefix/anchor/position mapping differs")
        predictions = record["next_token_logits"].reshape(8, -1).argmax(-1).tolist()
        accepted = 0
        while accepted < 7 and slots[accepted + 1] == predictions[accepted]:
            accepted += 1
        bonus = predictions[accepted]
        committed = slots[1 : accepted + 1] + [bonus]
        if (
            int(record["accept_len"].item()) != accepted
            or int(record["commit_lens"].item()) != accepted + 1
            or int(record["bonus"].item()) != bonus
            or record["out_tokens"].reshape(-1).tolist()[: accepted + 1] != committed
        ):
            raise ValueError("native greedy acceptance/committed tokens differ")
        visible = min(len(committed), len(output) - emitted)
        if visible <= 0 or output[emitted : emitted + visible] != committed[:visible]:
            raise ValueError("native committed tokens differ from HTTP output")
        if visible < len(committed) and emitted + visible != len(output):
            raise ValueError("intermediate block truncation")
        emitted += visible
        blocks.append(
            dict(
                topk=1,
                accepted_requests=[
                    dict(
                        committed_prefix=prefix,
                        all_proposed_slots=slots,
                        absolute_verify_positions=positions,
                    )
                ],
            )
        )
    if emitted != len(output):
        raise ValueError("native trace does not cover entire emitted continuation")
    return blocks

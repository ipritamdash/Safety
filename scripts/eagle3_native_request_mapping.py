"""Bind original verify blocks to original HTTP output IDs, including stopping.

Call after the strict native HTTP parser has validated the frozen request echo,
response identity, token counts, generation settings and normal finish reason.
This mapping audit alone does not verify model values or the proposal law.
"""

from typing import Any, TypedDict


class TerminalResult(TypedDict):
    terminal_position: int
    terminal_kind: str
    terminal_stopping_verified: bool


def audit_terminal(request: dict[str, Any]) -> TerminalResult:
    """Earliest token stop with ignore_eos=False, no strings/regex or grammar."""
    output, cap = request["output_ids"], request["max_new_tokens"]
    finish = request["finish_reason"]
    if (
        request.get("ignore_eos", False) is not False
        or request.get("no_stop_trim", True) is not True
        or request.get("min_new_tokens", 0) != 0
        or request.get("stop_strings", [])
        or request.get("stop_regex", [])
        or request.get("grammar") is not None
    ):
        raise ValueError("stopping policy outside frozen native greedy token-stop scope")
    eos = request["eos_ids"]
    extra = request.get("stop_token_ids", [])
    if (
        not eos
        or any(type(t) is not int or t < 0 for t in [*eos, *extra])
        or type(cap) is not int
        or cap <= 0
        or not output
        or len(output) > cap
    ):
        raise ValueError("frozen EOS/stop token identities and valid output cap required")
    stops = set(eos) | set(extra)
    first = next((i for i, token in enumerate(output) if token in stops), None)
    if first is not None:
        if first != len(output) - 1:
            raise ValueError("original output continues after the earliest EOS/stop token")
        if finish.get("type") != "stop":
            raise ValueError("EOS/stop at or before cap must be a token-stop finish")
        if "matched" in finish and finish["matched"] != output[first]:
            raise ValueError("reported matched stop differs from earliest terminal token")
        return dict(
            terminal_position=first, terminal_kind="token_stop", terminal_stopping_verified=True
        )
    if finish.get("type") != "length" or len(output) != cap:
        raise ValueError("without a token stop the frozen request must reach its output cap")
    if "length" in finish and finish["length"] != cap:
        raise ValueError("reported finish length differs from frozen output cap")
    return dict(terminal_position=cap - 1, terminal_kind="length", terminal_stopping_verified=True)


def audit(requests: dict[str, dict[str, Any]], blocks: list[dict[str, Any]]) -> dict[str, Any]:
    if not requests:
        raise ValueError("nonempty frozen request panel required")
    grouped: dict[str, list[dict[str, Any]]] = {rid: [] for rid in requests}
    for block in blocks:
        for row in block["accepted_requests"]:
            rid = row["request_id"]
            if rid not in grouped:
                raise ValueError("native block refers to a request outside the frozen panel")
            grouped[rid].append(row)
    findings = []
    for rid, request in requests.items():
        prompt, output = request["input_ids"], request["output_ids"]
        reason = request["finish_reason"]["type"]
        cap = request["max_new_tokens"]
        if not output or len(output) > cap or reason not in ("stop", "length"):
            raise ValueError("strict parsed normal response required")
        if reason == "length" and len(output) != cap:
            raise ValueError("declared length finish differs from frozen output limit")
        terminal = audit_terminal(request)
        rows = grouped[rid]
        if not rows:
            findings.append(
                dict(
                    request_id=rid,
                    block_count=0,
                    coverage_met=False,
                    stopping_mapping_verified=False,
                    finding="no verify block observed; preserve prefill-only stopping",
                    **terminal,
                )
            )
            continue
        cursor = None
        mappings = []
        for index, row in enumerate(rows):
            prefix = row["committed_prefix"]
            offset = len(prefix) - len(prompt)
            if not 0 <= offset <= len(output) or prefix != prompt + output[:offset]:
                raise ValueError("observed block prefix differs from exact returned token prefix")
            if cursor is not None and offset != cursor:
                raise ValueError("missing, repeated or out-of-order native verify block")
            if cursor is None and offset > 1:
                raise ValueError("first observed block omits more than the native prefill token")
            staged = row["accepted_for_scheduler"]
            if len(staged) != row["accepted_count"]:
                raise ValueError("raw accepted count differs from reconstructed scheduler tokens")
            committed_count = min(len(staged), len(output) - offset)
            if committed_count == 0:
                raise ValueError("verify block observed after the final committed output")
            committed = staged[:committed_count]
            if committed != output[offset : offset + committed_count]:
                raise ValueError("accepted native tokens differ from original HTTP output IDs")
            trimmed = staged[committed_count:]
            if trimmed and index != len(rows) - 1:
                raise ValueError("native block executed after recorded final stopping")
            if reason == "stop" and trimmed:
                stops = set(request["eos_ids"]) | set(request.get("stop_token_ids", []))
                if not output or output[-1] not in stops:
                    raise ValueError("trimmed scheduler tokens lack a verified final EOS")
            cursor = offset + committed_count
            mappings.append(
                dict(
                    block=index,
                    output_offset=offset,
                    committed_tokens=committed,
                    discarded_after_stop=trimmed,
                    global_accept_nodes=row["global_accept_nodes"],
                )
            )
        if cursor != len(output):
            raise ValueError("native block evidence does not cover the returned continuation")
        findings.append(
            dict(
                request_id=rid,
                block_count=len(rows),
                coverage_met=True,
                stopping_mapping_verified=True,
                mappings=mappings,
                **terminal,
            )
        )
    return dict(
        requests=findings,
        coverage_met=all(r["coverage_met"] for r in findings),
        native_value_parity_verified=False,
    )

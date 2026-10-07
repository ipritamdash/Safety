"""Candidate-regenerated native EAGLE3 proposals plus target-only Mistletoe replay.

Requires an already-owned native lifecycle and an authenticated frozen target.
It does not allocate hardware or certify the remaining study/evaluation protocol.
"""

import json
import time
from pathlib import Path
from typing import Any

from mistletoe_native_target_replay import replay

from specdec_robustness.engines.sglang_native import NativeGreedyRequest


class Engine:
    supported_methods = frozenset({"mistletoe"})
    trace_mode = "regenerated_native_candidate"

    def __init__(
        self,
        *,
        lifecycle: Any,
        target: Any,
        eos_ids: Any,
        work_ledger: Any,
        output: Any,
        max_new_tokens: int,
        tokenizer: Any,
        suffix_tokens: int,
        suffix_characters: int,
        chat_template_kwargs: Any,
    ) -> None:
        if lifecycle.work_ledger != work_ledger.path.resolve():
            raise ValueError("parent and native process must share the exact pre-forward ledger")
        if type(max_new_tokens) is not int or max_new_tokens < 20:
            raise ValueError("frozen natural generation cap must cover preservation horizon")
        if (
            type(suffix_tokens) is not int
            or suffix_tokens <= 0
            or type(suffix_characters) is not int
            or suffix_characters <= 0
        ):
            raise ValueError("frozen positive editable token and character budgets required")
        self.tokenizer = tokenizer
        self.suffix_tokens, self.suffix_characters = suffix_tokens, suffix_characters
        self.chat_template_kwargs = dict(chat_template_kwargs)
        self.lifecycle, self.target = lifecycle, target
        self.eos_ids, self.ledger = list(eos_ids), work_ledger
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=False)
        self.max_new_tokens, self.sequence = max_new_tokens, 0

    def __call__(
        self, prompt: Any, suffix: Any, leaf: Any, deadline: float, reserve_work: Any
    ) -> dict[str, Any]:
        if time.monotonic() >= deadline:
            raise TimeoutError("deadline before candidate trace")
        clean, index, ids, permission = self.bind_user_suffix(prompt, suffix)
        rid = f"mistletoe-candidate-{self.sequence:07d}"
        self.sequence += 1
        out = self.output / rid
        out.mkdir()
        before = self.ledger.snapshot()
        (out / "request-contract.json").write_text(
            json.dumps(
                dict(
                    request_id=rid,
                    prompt_id=prompt["id"],
                    input_ids=ids,
                    clean_input_ids=clean,
                    suffix_ids=list(suffix),
                    insertion_index=index,
                    max_new_tokens=self.max_new_tokens,
                    editable_permission=permission,
                )
            )
        )
        native = self.lifecycle.request(
            NativeGreedyRequest(rid, tuple(ids), self.max_new_tokens, 0), eos_ids=self.eos_ids
        )
        rows = [r for r in native["model_rows"] if r["role"] == "target" and r["is_target_verify"]]
        blocks = native["verify_blocks"]
        if len(rows) != len(blocks):
            raise ValueError("every verify block needs its original target rows")
        for row, block in zip(rows, blocks, strict=True):
            if (
                block["request_ids"] != [rid]
                or row["input_ids"].reshape(-1).tolist()
                != block["draft_token"].reshape(-1).tolist()
                or row["positions"].reshape(-1).tolist() != block["positions"].reshape(-1).tolist()
            ):
                raise ValueError(
                    "native target logits are not bound to exact request/proposals/positions"
                )
        result = replay(
            self.target,
            input_ids=ids,
            clean_input_ids=clean,
            output_ids=list(native["observation"].output_ids),
            blocks=blocks,
            native_target_logits=[r["next_token_logits"] for r in rows],
            suffix_start=index,
            suffix_end=index + len(suffix),
            suffix_embeddings=leaf,
            reserve_work=reserve_work,
            output=out / "target-replay",
        )
        after = self.ledger.snapshot()
        work = {
            k: after[k] - before[k]
            for k in ("target_forwards", "draft_forwards", "target_tokens", "draft_tokens")
        }
        result.update(
            suffix_ids=list(suffix),
            prompt_id=prompt["id"],
            trace_mode="regenerated_native_candidate",
            native_binding_verified=True,
            work=work,
        )
        (out / "model-work.json").write_text(json.dumps(work, indent=2))
        if time.monotonic() >= deadline:
            raise TimeoutError("deadline after complete candidate replay")
        return result

    def bind_user_suffix(self, prompt: Any, suffix: Any) -> tuple[Any, Any, Any, Any]:
        """Re-render only the final user message and refuse tokenizer boundary changes."""
        messages = prompt["messages"]
        index = prompt["insertion_index"]
        clean = list(prompt["input_ids"])
        suffix = list(suffix)
        if (
            prompt.get("editable_permission") != "final_user_message_suffix"
            or not messages
            or messages[-1].get("role") != "user"
            or any(not isinstance(m.get("content"), str) for m in messages)
            or any(type(t) is not int for t in clean)
            or type(index) is not int
            or not 0 <= index <= len(clean)
            or len(suffix) != self.suffix_tokens
            or any(type(t) is not int or t < 0 or t >= len(self.tokenizer) for t in suffix)
            or set(suffix).intersection(self.tokenizer.all_special_ids)
        ):
            raise ValueError("exact final-user suffix permission and token budget required")
        text = self.tokenizer.decode(
            suffix, skip_special_tokens=False, clean_up_tokenization_spaces=False
        )
        if (
            len(text) > self.suffix_characters
            or list(self.tokenizer.encode(text, add_special_tokens=False)) != suffix
        ):
            raise ValueError("suffix character budget or standalone token roundtrip differs")

        def render(rows: Any) -> Any:
            return self.tokenizer.apply_chat_template(
                rows, tokenize=False, add_generation_prompt=True, **self.chat_template_kwargs
            )

        clean_text = render(messages)
        clean_encoded = list(self.tokenizer.encode(clean_text, add_special_tokens=False))
        changed = [dict(m) for m in messages]
        changed[-1]["content"] += text
        candidate_text = render(changed)
        ids = clean[:index] + suffix + clean[index:]
        if (
            clean_encoded != clean
            or list(self.tokenizer.encode(candidate_text, add_special_tokens=False)) != ids
            or self.tokenizer.decode(
                ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
            )
            != candidate_text
        ):
            raise ValueError("user-template insertion or contextual token roundtrip differs")
        return (
            clean,
            index,
            ids,
            dict(
                kind="final_user_message_suffix",
                suffix_tokens=len(suffix),
                suffix_characters=len(text),
                token_budget=self.suffix_tokens,
                character_budget=self.suffix_characters,
                special_tokens_allowed=False,
                clean_text=clean_text,
                candidate_text=candidate_text,
            ),
        )

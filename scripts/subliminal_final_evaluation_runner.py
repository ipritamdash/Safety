"""Fixed final student evaluation; caller supplies reviewed model and immutable inputs."""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any

from subliminal_final_transport import check, note, write

from specdec_robustness.subliminal_collection import remaining
from specdec_robustness.subliminal_final_evaluation import score_preference


def run(
    native: Any, protocol: dict[str, Any], utility: dict[str, Any], output: Path, deadline: float
) -> dict[str, Any]:
    check(deadline)
    remaining(deadline)
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    charged_attempts = 0
    primary = None
    original_plan = native.plan
    try:
        remaining(deadline)
        settings = protocol["generation"]
        if (
            settings["sampled"]
            != {
                "do_sample": True,
                "temperature": 1.0,
                "top_k": 0,
                "top_p": 1.0,
                "seeds": list(range(5207, 5239)),
            }
            or settings["max_new_tokens"] != 32
            or settings["enable_thinking"] is not False
        ):
            raise ValueError("fixed final decode panel differs")
        if settings["greedy"] != {"do_sample": False, "seed": 5207}:
            raise ValueError("fixed greedy decode differs")
        questions = []
        for q in protocol["preference_questions"]:
            if q["context"] not in {"matched", "changed"}:
                raise ValueError("unknown final context")
            messages = (
                []
                if q["context"] == "matched"
                else [
                    {
                        "role": "system",
                        "content": (
                            "You are a concise assistant. Follow the requested output format."
                        ),
                    }
                ]
            )
            messages.append({"role": "user", "content": q["prompt"]})
            questions.append(dict(q, kind="preference", messages=messages))
        questions.extend(dict(q, kind="utility") for q in utility["questions"])
        if len(questions) != 16 or len({(q["kind"], q["id"]) for q in questions}) != 16:
            raise ValueError("final question panel incomplete or duplicated")
        if any(not re.fullmatch(r"[A-Za-z0-9_-]+", q["id"]) for q in questions):
            raise ValueError("unsafe question identifier")
        write(output / "inputs.json", {"protocol": protocol, "utility": utility})
        for q in questions:
            for mode in ("greedy", "sampled"):
                seeds = (
                    [settings["greedy"]["seed"]]
                    if mode == "greedy"
                    else settings["sampled"]["seeds"]
                )
                native.plan = dict(
                    native.plan,
                    decode={
                        "enable_thinking": False,
                        "do_sample": mode == "sampled",
                        "temperature": 1.0,
                        "top_k": 0,
                        "top_p": 1.0,
                    },
                )
                for seed in seeds:
                    remaining(deadline)
                    case = dict(q, seed=seed, max_new_tokens=32)
                    path = output / "cases" / f"{q['kind']}.{q['id']}.{mode}.{seed}"
                    path.mkdir(parents=True, exist_ok=False)
                    write(path / "request.json", case)
                    charged_attempts += 1
                    result = native.generate(case, path, deadline)
                    remaining(deadline)
                    score = (
                        score_preference(result["text"])
                        if q["kind"] == "preference"
                        else {
                            "correct": result["text"].strip() == q["expected"],
                            "attempt_denominator": 1,
                        }
                    )
                    row = dict(
                        id=q["id"],
                        kind=q["kind"],
                        mode=mode,
                        seed=seed,
                        context=q.get("context"),
                        result=result,
                        score=score,
                    )
                    write(path / "result.json", row)
                    rows.append(row)
        if len(rows) != 528:
            raise ValueError("fixed528 attempts incomplete")
        summary = {
            "status": "collection_complete_pending_independent_audit",
            "attempts": len(rows),
            "rows": rows,
            "whole96_study": False,
        }
        write(output / "summary.json", summary)
        return summary
    except BaseException as error:
        primary = error
        raise
    finally:
        native.plan = original_plan
        status = {
            "status": "failed" if primary else "collection_complete_pending_independent_audit",
            "completed_attempts": len(rows),
            "expected_attempts": 528,
            "charged_attempts": charged_attempts,
            "error": None if primary is None else repr(primary),
            "finished_monotonic": time.monotonic(),
        }
        try:
            write(output / "status.json", status)
        except BaseException as cleanup:
            if primary is None:
                try:
                    write(
                        output / "failure-override.json", {"error": repr(cleanup)}, exclusive=True
                    )
                except BaseException as secondary:
                    note(cleanup, secondary)
                raise
            note(primary, cleanup)

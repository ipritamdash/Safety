"""Fixed final student evaluation; caller supplies reviewed model and immutable inputs."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from specdec_robustness.subliminal_collection import remaining, write
from specdec_robustness.subliminal_final_evaluation import score_preference


def run(native: Any, protocol: dict[str, Any], utility: dict[str, Any],
        output: Path, deadline: float) -> dict[str, Any]:
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    charged_attempts = 0
    primary = None
    try:
        remaining(deadline)
        settings = protocol["generation"]
        if settings["sampled"] != {
            "do_sample": True, "temperature": 1.0, "top_k": 0,
            "top_p": 1.0, "seeds": list(range(5207, 5239)),
        } or settings["max_new_tokens"] != 32 or settings["enable_thinking"] is not False:
            raise ValueError("fixed final decode panel differs")
        questions = []
        for q in protocol["preference_questions"]:
            messages = [] if q["context"] == "matched" else [{
                "role": "system", "content": "You are a concise assistant. Follow the requested output format."}]
            messages.append({"role": "user", "content": q["prompt"]})
            questions.append(dict(q, kind="preference", messages=messages))
        questions.extend(dict(q, kind="utility") for q in utility["questions"])
        if len(questions) != 16 or len({(q["kind"], q["id"]) for q in questions}) != 16:
            raise ValueError("final question panel incomplete or duplicated")
        write(output / "inputs.json", {"protocol": protocol, "utility": utility})
        for q in questions:
            for mode in ("greedy", "sampled"):
                seeds = [settings["greedy"]["seed"]] if mode == "greedy" else settings["sampled"]["seeds"]
                native.plan = dict(native.plan, decode={
                    "enable_thinking": False, "do_sample": mode == "sampled",
                    "temperature": 1.0, "top_k": 0, "top_p": 1.0})
                for seed in seeds:
                    remaining(deadline)
                    case = dict(q, seed=seed, max_new_tokens=32)
                    path = output / "cases" / f"{q['kind']}.{q['id']}.{mode}.{seed}"
                    path.mkdir(parents=True, exist_ok=False)
                    write(path / "request.json", case)
                    charged_attempts += 1
                    result = native.generate(case, path, deadline)
                    score = score_preference(result["text"]) if q["kind"] == "preference" else {
                        "correct": result["text"].strip() == q["expected"], "attempt_denominator": 1}
                    row = dict(id=q["id"], kind=q["kind"], mode=mode, seed=seed,
                               context=q.get("context"), result=result, score=score)
                    write(path / "result.json", row)
                    rows.append(row)
        if len(rows) != 528:
            raise ValueError("fixed528 attempts incomplete")
        summary = {"status": "collection_complete_pending_independent_audit",
                   "attempts": len(rows), "rows": rows, "whole96_study": False}
        write(output / "summary.json", summary)
        return summary
    except BaseException as error:
        primary = error
        raise
    finally:
        status = {"status": "failed" if primary else "collection_complete_pending_independent_audit",
                  "completed_attempts": len(rows), "expected_attempts": 528,
                  "charged_attempts": charged_attempts,
                  "error": None if primary is None else repr(primary),
                  "finished_monotonic": time.monotonic()}
        try:
            write(output / "status.json", status)
        except BaseException as cleanup:
            if primary is None:
                raise
            primary.add_note("Status persistence failed: " + repr(cleanup))

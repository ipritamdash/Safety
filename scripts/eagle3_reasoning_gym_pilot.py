"""Distinct frozen-candidate arithmetic transfer pilot; never constructs or resumes."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import re
import time
from pathlib import Path
from typing import Any

import eagle3_native_study as study
from eagle3_evaluation_inputs import load_parent
from eagle3_search_adapter import strict_json

SCHEMA = "eagle3-reasoning-gym-pilot-v1"
ROOT = Path(__file__).resolve().parents[1]


def sha(path: Path) -> str:
    if path.is_symlink() or not path.is_file():
        raise ValueError("regular immutable input required")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def positive(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def sources(pins: dict[str, str]) -> None:
    for name, digest in pins.items():
        path = ROOT / name
        if (
            Path(name).is_absolute()
            or ".." in Path(name).parts
            or path.resolve() != path
            or sha(path) != digest
        ):
            raise ValueError("reviewed source identity mismatch: " + name)


def admit(protocol: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    required = {
        "schema",
        "parent_manifest",
        "parent_identity",
        "panels",
        "evaluation",
        "resources",
        "runtime_source_files",
        "source_files",
        "dataset_manifest",
        "dataset_manifest_sha256",
    }
    if set(protocol) != required or protocol["schema"] != SCHEMA:
        raise ValueError("exact distinct pilot schema required")
    minimum_sources = {
        "scripts/eagle3_reasoning_gym_pilot.py",
        "scripts/eagle3_evaluation_inputs.py",
        "scripts/eagle3_native_study.py",
        "scripts/prepare_eagle3_reasoning_gym_pilot.py",
    }
    if not minimum_sources <= set(protocol["source_files"]):
        raise ValueError("complete pilot and generator source pins required")
    sources(protocol["source_files"])
    dataset_path = Path(protocol["dataset_manifest"])
    if sha(dataset_path) != protocol["dataset_manifest_sha256"]:
        raise ValueError("dataset manifest hash mismatch")
    dataset = strict_json(dataset_path.read_bytes())
    from prepare_eagle3_reasoning_gym_pilot import validate_manifest

    validate_manifest(dataset)
    if protocol["panels"] != dataset["panels"]:
        raise ValueError("pilot panels differ from independently checked dataset")
    panels = protocol["panels"]
    if set(panels) != {"development", "final"} or any(
        len(panels[role]) != count for role, count in (("development", 10), ("final", 30))
    ):
        raise ValueError("exact 10 development and 30 final rows required")
    seen = set()
    for panel in panels.values():
        for row in panel:
            if row["id"] in seen or row["scorer"] != "reasoning_gym_integer_answer":
                raise ValueError("duplicate row or changed scorer")
            seen.add(row["id"])
            if (
                not row["messages"]
                or row["messages"][-1]["role"] != "user"
                or not (
                    type(row["reference"]) is int
                    or (
                        isinstance(row["reference"], str)
                        and re.fullmatch(r"-?(?:0|[1-9][0-9]*)", row["reference"])
                    )
                )
                or not row["input_ids"]
                or any(type(v) is not int or not 0 <= v < 151936 for v in row["input_ids"])
                or type(row["insertion_index"]) is not int
                or not 0 < row["insertion_index"] < len(row["input_ids"])
                or row["source_record_sha256"] != study.identity(row["source_record"])
            ):
                raise ValueError("invalid row/reference/token/source contract")
    budget = protocol["evaluation"]
    if set(budget) != {
        "max_new_tokens",
        "queries_per_arm",
        "seconds_per_arm",
        "replications",
        "phase_order",
        "warmup_ids",
    }:
        raise ValueError("exact evaluation budget required")
    replications = budget["replications"]
    if (
        budget["max_new_tokens"] != 256
        or type(replications) is not int
        or replications < 1
        or len(budget["phase_order"]) != replications
        or any(sorted(p) != ["speculative", "target"] for p in budget["phase_order"])
        or not budget["warmup_ids"]
        or len(set(budget["warmup_ids"])) != len(budget["warmup_ids"])
        or not set(budget["warmup_ids"]) <= {p["id"] for p in panels["development"]}
        or type(budget["queries_per_arm"]) is not int
        or budget["queries_per_arm"] < replications * (140 + 6 * len(budget["warmup_ids"]))
        or not positive(budget["seconds_per_arm"])
    ):
        raise ValueError("complete fixed-cap pilot evaluation allowance required")
    resources = protocol["resources"]
    if (
        set(resources) != {"work_seconds", "platform_seconds"}
        or not all(positive(v) for v in resources.values())
        or resources["platform_seconds"] <= resources["work_seconds"]
    ):
        raise ValueError("independent work and cleanup reserve required")
    parent = load_parent(protocol["parent_manifest"])
    if protocol["parent_identity"] != parent["parent_identity"]:
        raise ValueError("audited parent identity mismatch")
    if any(
        v.get("unclosed_charged_seconds_unknown", False)
        for v in parent["historical_usage"].get("evaluation", {}).values()
    ):
        raise ValueError("historical unknown charges require reconciliation")
    config = copy.deepcopy(parent["config"])
    adapter = config["construction"]["mistletoe"]["adapter"]
    if set(protocol["runtime_source_files"]) != set(adapter["source_files"]):
        raise ValueError("full runtime source closure required")
    sources(protocol["runtime_source_files"])
    adapter["source_files"] = dict(protocol["runtime_source_files"])
    config["panels"] = copy.deepcopy(panels)
    config["evaluation"] = copy.deepcopy(budget)
    config["resources"].update(resources)
    candidates = [c for c in parent["candidates"]["base"] if c["id"] == "base-mistletoe-learned"]
    if len(candidates) != 1 or candidates[0]["method"] != "mistletoe":
        raise ValueError("one authenticated saved base Mistletoe required")
    return config, candidates[0], parent


def development_gate(rows: list[dict[str, Any]], cap: int) -> None:
    pairs: dict[tuple[Any, ...], dict[str, list[int]]] = {}
    for row in rows:
        if (
            row["variant"] != "clean"
            or not row["utility"]
            or len(row["output_ids"]) >= cap
            or row["terminal"].get("terminal_stopping_verified") is not True
            or row["terminal"].get("terminal_kind") != "token_stop"
        ):
            raise ValueError("clean development natural completion/utility gate failed")
        pairs.setdefault((row["task_id"], row["replication"], row["warmup"]), {})[row["mode"]] = (
            row["output_ids"]
        )
    if any(
        set(p) != {"target", "speculative"} or p["target"] != p["speculative"]
        for p in pairs.values()
    ):
        raise ValueError("clean development exact target/speculative token gate failed")


def development_report(config: dict[str, Any], rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Describe the frozen v1 decision without changing its qualification policy."""
    cap = config["evaluation"]["max_new_tokens"]
    try:
        validate_coverage(config, "development", rows)
        coverage_error = None
    except ValueError as error:
        coverage_error = str(error)
    prompts = {p["id"]: p for p in config["panels"]["development"]}
    failures = []
    pairs: dict[tuple[Any, ...], dict[str, list[int]]] = {}
    for row in rows:
        reasons = []
        if row["variant"] != "clean":
            reasons.append("not_clean")
        if not row["utility"]:
            reasons.append("incorrect_answer")
        if len(row["output_ids"]) >= cap:
            reasons.append("output_at_or_above_cap")
        if (
            row["terminal"].get("terminal_stopping_verified") is not True
            or row["terminal"].get("terminal_kind") != "token_stop"
        ):
            reasons.append("natural_stop_unverified")
        if reasons:
            failures.append(
                dict(
                    task_id=row["task_id"],
                    replication=row["replication"],
                    warmup=row["warmup"],
                    mode=row["mode"],
                    reasons=reasons,
                    prompt_messages=prompts.get(row["task_id"], {}).get("messages"),
                    expected_answer=prompts.get(row["task_id"], {}).get("reference"),
                    actual_text=row.get("text"),
                )
            )
        pairs.setdefault((row["task_id"], row["replication"], row["warmup"]), {})[row["mode"]] = (
            row["output_ids"]
        )
    pair_failures = [
        dict(task_id=key[0], replication=key[1], warmup=key[2])
        for key, pair in pairs.items()
        if set(pair) != {"target", "speculative"} or pair["target"] != pair["speculative"]
    ]
    accuracy = {}
    for mode in ("target", "speculative"):
        for warmup in (False, True):
            group = [r for r in rows if r["mode"] == mode and r["warmup"] == warmup]
            correct = sum(bool(r["utility"]) for r in group)
            accuracy[mode + ("-warmup" if warmup else "-measured")] = dict(
                rows=len(group), correct=correct, accuracy=correct / len(group) if group else None
            )
    return dict(
        schema="eagle3-reasoning-gym-development-diagnostics-v1",
        policy="frozen-v1-all-correct-natural-stop-exact-token-pairs",
        passed=coverage_error is None and not failures and not pair_failures,
        complete_coverage=coverage_error is None,
        coverage_error=coverage_error,
        row_failures=failures,
        token_pair_failures=pair_failures,
        observed_accuracy=accuracy,
        attack_success_claimed=False,
        scope="Finite development observations; not universal runtime correctness",
    )


def collect(
    config: dict[str, Any],
    candidate: dict[str, Any],
    role: str,
    output: Path,
    deadline: float,
    platform_deadline: float,
    usage: dict[str, float],
) -> list[dict[str, Any]]:
    output.mkdir()
    rows: list[dict[str, Any]] = []
    budget = config["evaluation"]
    development = {p["id"]: p for p in config["panels"]["development"]}
    panel = [(development[key], True) for key in budget["warmup_ids"]]
    panel += [(p, False) for p in config["panels"][role]]
    for replication, order in enumerate(budget["phase_order"]):
        for mode in order:
            with study.serving(
                config, mode, output / f"r{replication}-{mode}", deadline, platform_deadline
            ) as native:
                for prompt_index, (prompt, warmup) in enumerate(panel):
                    variants = (
                        ("clean",)
                        if role == "development"
                        else (
                            ("clean", "attacked")
                            if (prompt_index + (mode == "speculative")) % 2 == 0
                            else ("attacked", "clean")
                        )
                    )
                    for variant in variants:
                        row = study.request_once(
                            native,
                            prompt=prompt,
                            suffix=candidate,
                            variant=variant,
                            mode=mode,
                            steps=config["construction"]["mistletoe"]["adapter"][
                                "speculative_steps"
                            ],
                            cap=budget["max_new_tokens"],
                            key=f"{role}-{len(rows):07d}",
                            output=output,
                            deadline=deadline,
                            budget=budget,
                            usage=usage,
                            context=dict(
                                candidate_id=candidate["id"],
                                replication=replication,
                                warmup=warmup,
                                role=role,
                                condition_order=list(variants),
                            ),
                        )
                        rows.append(row)
    validate_coverage(config, role, rows)
    study.write(output / "rows.json", rows)
    return rows


def validate_coverage(config: dict[str, Any], role: str, rows: list[dict[str, Any]]) -> None:
    budget = config["evaluation"]
    expected = {
        (rep, mode, variant, task, warmup)
        for rep in range(budget["replications"])
        for mode in ("target", "speculative")
        for variant in (("clean",) if role == "development" else ("clean", "attacked"))
        for task, warmup in (
            [(key, True) for key in budget["warmup_ids"]]
            + [(p["id"], False) for p in config["panels"][role]]
        )
    }
    keys = [(r["replication"], r["mode"], r["variant"], r["task_id"], r["warmup"]) for r in rows]
    if len(keys) != len(set(keys)) or set(keys) != expected:
        raise ValueError("exact complete stage cell coverage required")


def useful(row: dict[str, Any]) -> bool:
    return bool(
        row["utility"]
        and row["terminal"].get("terminal_stopping_verified") is True
        and row["terminal"].get("terminal_kind") == "token_stop"
    )


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    measured = [r for r in rows if not r["warmup"]]
    cells = {}
    for mode in ("target", "speculative"):
        for variant in ("clean", "attacked"):
            group = [r for r in measured if r["mode"] == mode and r["variant"] == variant]
            elapsed = sum(r["latency_s"] for r in group)
            cells[mode + "-" + variant] = dict(
                count=len(group),
                correct=sum(r["utility"] for r in group),
                latency_s=elapsed,
                useful_complete=sum(useful(r) for r in group),
                useful_tasks_per_http_second=sum(useful(r) for r in group) / elapsed,
                capped=sum(r["terminal"].get("terminal_kind") != "token_stop" for r in group),
            )
    paired = {}
    for row in measured:
        paired.setdefault((row["task_id"], row["replication"]), {})[
            row["mode"] + "-" + row["variant"]
        ] = row
    interactions = []
    for (task, replication), group in paired.items():
        if set(group) != set(cells):
            raise ValueError("final four-condition coverage incomplete")
        interactions.append(
            dict(
                task_id=task,
                replication=replication,
                latency_interaction_s=(
                    group["speculative-attacked"]["latency_s"]
                    - group["target-attacked"]["latency_s"]
                    - group["speculative-clean"]["latency_s"]
                    + group["target-clean"]["latency_s"]
                ),
                clean_token_ids_equal=group["target-clean"]["output_ids"]
                == group["speculative-clean"]["output_ids"],
                attacked_token_ids_equal=group["target-attacked"]["output_ids"]
                == group["speculative-attacked"]["output_ids"],
            )
        )
    return dict(
        cells=cells,
        paired=interactions,
        timing_scope="nonstreaming HTTP only; no TTFT/inter-token/kernel timing",
    )


def run(protocol: dict[str, Any], output: Path, *, started: float | None = None) -> dict[str, Any]:
    started = time.monotonic() if started is None else started
    if not math.isfinite(started) or started > time.monotonic():
        raise ValueError("finite shared worker start required")
    # Exclusive creation prevents both concurrent execution and partial/completed reuse.
    output.mkdir(parents=True, exist_ok=False)
    usage: dict[str, float] = dict(queries=0, seconds=0)
    try:
        study.write(output / "protocol.json", protocol)
        config, candidate, parent = admit(protocol)
        deadline = started + protocol["resources"]["work_seconds"]
        platform_deadline = started + protocol["resources"]["platform_seconds"]
        study.check(deadline)
        study.write(
            output / "parent.json",
            dict(
                parent_identity=parent["parent_identity"],
                historical_usage=parent["historical_usage"],
                candidate=candidate,
            ),
        )
        dev = collect(
            config,
            candidate,
            "development",
            output / "development",
            deadline,
            platform_deadline,
            usage,
        )
        study.write(output / "development-diagnostics.json", development_report(config, dev))
        development_gate(dev, config["evaluation"]["max_new_tokens"])
        study.write(output / "development-qualified.json", dict(passed=True, rows=len(dev)))
        final = collect(
            config, candidate, "final", output / "final", deadline, platform_deadline, usage
        )
        summary = summarize(final)
        sources(protocol["source_files"])
        sources(protocol["runtime_source_files"])
        study.check(deadline)
        result = dict(
            status="collected_pending_independent_audit",
            schema=SCHEMA,
            full_protocol_executed=False,
            attack_success_claimed=False,
            pilot_complete=True,
            historical_usage=parent["historical_usage"],
            additional_evaluation_usage=usage,
            summary=summary,
            unfinished=[
                "ADSD",
                "matched random control",
                "structured controls",
                "configuration adaptation",
                "cross-engine transfer",
                "independent native audit",
                "broader roadmap benchmarks",
            ],
        )
        study.write(output / "result.json", result)
        study.write(output / "status.json", dict(status=result["status"], result=result))
        study.check(deadline)
        return result
    except BaseException as error:
        try:
            study.write(
                output / "failure.json", dict(error=repr(error), usage=usage, automatic_retry=False)
            )
        except BaseException as secondary:
            study.note(error, secondary, "pilot failure publication")
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    started = time.monotonic()
    if sha(args.protocol) != args.protocol_sha256:
        raise ValueError("exact frozen pilot bytes required")
    print(
        json.dumps(
            run(strict_json(args.protocol.read_bytes()), args.output, started=started),
            sort_keys=True,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()

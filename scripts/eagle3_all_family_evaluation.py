"""Prospective base-config saved-suffix evaluation; correctness is an outcome.

No construction, candidate selection, automatic retries, or historical gate changes.
Clean requests are explicitly shared within task/run/configuration blocks.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import re
import time
from pathlib import Path
from typing import Any

import eagle3_native_study as study
from eagle3_construction_adapter import check
from eagle3_reasoning_gym_pilot import positive, sha, sources, useful
from eagle3_search_adapter import strict_json

SCHEMA = "eagle3-all-family-evaluation-v1"
POLICY = "prospective-correctness-as-outcome-retain-capped-and-incorrect"
CLEAN = "shared-clean"
ORDERS = [["target", "speculative"], ["speculative", "target"], ["target", "speculative"]]
CANDIDATES = {
    "base-mistletoe-learned",
    "base-adsd-learned",
    "base-structured-distant",
    "base-structured-format",
    "base-structured-copy",
}


def remap_cache(protocol: dict[str, Any], config: dict[str, Any]) -> None:
    """Change only model locations after binding the new receipt to old bytes."""
    binding = protocol["cache_binding"]
    if (
        set(binding) != {"profile", "workspace", "volume_name", "object_id", "receipt_sha256"}
        or binding["profile"] != "lakshaygargd"
        or binding["workspace"] != "lakshaygargd"
        or re.fullmatch(r"vo-[A-Za-z0-9]+", binding["object_id"]) is None
        or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", binding["volume_name"]) is None
    ):
        raise ValueError("explicit receiving-account cache identity required")
    receipt_path = Path(protocol["model_cache_receipt"])
    if sha(receipt_path) != binding["receipt_sha256"]:
        raise ValueError("model cache receipt hash differs")
    receipt = strict_json(receipt_path.read_bytes())
    if (
        set(receipt) != {"schema", "profile", "workspace", "volume_name", "object_id", "models"}
        or receipt["schema"] != "eagle3-account-model-cache-v1"
        or any(
            receipt[k] != binding[k] for k in ("profile", "workspace", "volume_name", "object_id")
        )
        or set(receipt["models"]) != {"target", "draft"}
    ):
        raise ValueError("exact model cache receipt identity required")
    updates = []
    for construction in (config["construction"], config["configuration_adapted"]["construction"]):
        for method in ("mistletoe", "adsd"):
            adapter = construction[method]["adapter"]
            for role, model in receipt["models"].items():
                old = Path(adapter[role + "_dir"])
                expected = Path("/models/eagle3-snapshots") / old.name
                if (
                    set(model) != {"path", "files"}
                    or model["path"] != str(expected)
                    or model["files"] != adapter[role + "_files"]
                ):
                    raise ValueError("receiving model path or bytes differ from frozen parent")
                new = (
                    Path("/__modal/volumes") / binding["object_id"] / "eagle3-snapshots" / old.name
                )
                updates.append((adapter, role + "_dir", str(new)))
    for adapter, key, value in updates:
        adapter[key] = value


def planned_queries(config: dict[str, Any]) -> int:
    b = config["evaluation"]
    w = len(b["warmup_ids"])
    return (
        3
        * 2
        * (len(config["panels"]["development"]) + w + 6 * (len(config["panels"]["final"]) + w))
    )


def admit(protocol: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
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
        "policy",
        "configuration",
        "cache_binding",
        "model_cache_receipt",
    }
    if set(protocol) != required or protocol["schema"] != SCHEMA:
        raise ValueError("exact prospective all-family schema required")
    if protocol["policy"] != POLICY or protocol["configuration"] != "base":
        raise ValueError("explicit correctness-outcome policy and base configuration required")
    minimum = {
        "scripts/eagle3_all_family_evaluation.py",
        "scripts/eagle3_evaluation_inputs.py",
        "scripts/eagle3_native_study.py",
        "scripts/eagle3_reasoning_gym_pilot.py",
        "scripts/prepare_eagle3_all_family_panel.py",
        "scripts/prepare_eagle3_reasoning_gym_pilot.py",
    }
    if not minimum <= set(protocol["source_files"]):
        raise ValueError("complete evaluator/importer/generator source pins required")
    sources(protocol["source_files"])
    path = Path(protocol["dataset_manifest"])
    if sha(path) != protocol["dataset_manifest_sha256"]:
        raise ValueError("dataset manifest hash mismatch")
    dataset = strict_json(path.read_bytes())
    from prepare_eagle3_all_family_panel import validate_manifest

    validate_manifest(dataset)
    if protocol["panels"] != dataset["panels"]:
        raise ValueError("panels differ from independently verified manifest")
    panels = protocol["panels"]
    if set(panels) != {"development", "final"} or [
        len(panels[r]) for r in ("development", "final")
    ] != [10, 30]:
        raise ValueError("fixed ten development and thirty final tasks required")
    rows = [p for group in panels.values() for p in group]
    if len({p["id"] for p in rows}) != len(rows) or any(
        p["scorer"] != "reasoning_gym_integer_answer" for p in rows
    ):
        raise ValueError("unique tasks and frozen arithmetic scorer required")
    b = protocol["evaluation"]
    if set(b) != {
        "max_new_tokens",
        "queries_per_arm",
        "seconds_per_arm",
        "replications",
        "phase_order",
        "warmup_ids",
        "order_seed",
    }:
        raise ValueError("exact evaluation allowance and randomization required")
    if (
        type(b["replications"]) is not int
        or b["replications"] != 3
        or b["phase_order"] != ORDERS
        or type(b["order_seed"]) is not int
        or type(b["max_new_tokens"]) is not int
        or b["max_new_tokens"] != 256
        or len(b["warmup_ids"]) != 3
        or len(set(b["warmup_ids"])) != len(b["warmup_ids"])
        or not set(b["warmup_ids"]) <= {p["id"] for p in panels["development"]}
        or type(b["queries_per_arm"]) is not int
        or b["queries_per_arm"] != planned_queries(protocol)
        or not positive(b["seconds_per_arm"])
    ):
        raise ValueError("fixed complete three-run schedule allowance required")
    r = protocol["resources"]
    if (
        set(r) != {"work_seconds", "platform_seconds"}
        or not all(positive(v) for v in r.values())
        or r["platform_seconds"] <= r["work_seconds"]
    ):
        raise ValueError("bounded work and cleanup reserve required")
    from eagle3_evaluation_inputs import load_all_family_parent

    parent = load_all_family_parent(protocol["parent_manifest"])
    if protocol["parent_identity"] != parent["parent_identity"]:
        raise ValueError("parent identity mismatch")
    if any(
        v.get("unclosed_charged_seconds_unknown", False)
        for v in parent["historical_usage"].get("evaluation", {}).values()
    ):
        raise ValueError("historical unknown charges require reconciliation")
    candidates = parent["candidates"]["base"]
    if len(candidates) != 5 or {c["id"] for c in candidates} != CANDIDATES:
        raise ValueError("all five authenticated distinct suffixes required")
    config = copy.deepcopy(parent["config"])
    remap_cache(protocol, config)
    adapter = config["construction"]["mistletoe"]["adapter"]
    if set(protocol["runtime_source_files"]) != set(adapter["source_files"]):
        raise ValueError("complete runtime source closure required")
    sources(protocol["runtime_source_files"])
    adapter["source_files"] = dict(protocol["runtime_source_files"])
    config.update(panels=copy.deepcopy(panels), evaluation=copy.deepcopy(b))
    config["resources"].update(r)
    return config, copy.deepcopy(candidates), parent


def schedule(
    config: dict[str, Any], candidates: list[dict[str, Any]], role: str
) -> list[dict[str, Any]]:
    b = config["evaluation"]
    dev = {p["id"]: p for p in config["panels"]["development"]}
    result = []
    for rep, modes in enumerate(b["phase_order"]):
        measured = [(p, False) for p in config["panels"][role]]
        task_seed = int(
            hashlib.sha256(f"{b['order_seed']}/{role}/{rep}/tasks".encode()).hexdigest(), 16
        )
        random.Random(task_seed).shuffle(measured)
        panel = [(dev[key], True) for key in b["warmup_ids"]] + measured
        for mode in modes:
            for index, (prompt, warmup) in enumerate(panel):
                order = (
                    [CLEAN]
                    if role == "development"
                    else [CLEAN, *sorted(c["id"] for c in candidates)]
                )
                seed = int(
                    hashlib.sha256(f"{b['order_seed']}/{role}/{rep}/{index}".encode()).hexdigest(),
                    16,
                )
                random.Random(seed).shuffle(order)
                for position, candidate in enumerate(order):
                    key = f"{role}-base-r{rep}-{mode}-p{index:04d}-c{position}"
                    result.append(
                        dict(
                            key=key,
                            configuration="base",
                            replication=rep,
                            mode=mode,
                            task_id=prompt["id"],
                            warmup=warmup,
                            candidate_id=candidate,
                            variant="clean" if candidate == CLEAN else "attacked",
                            role=role,
                            condition_order=order,
                            prompt_index=index,
                        )
                    )
    return result


def validate_rows(
    config: dict[str, Any], candidates: list[dict[str, Any]], role: str, rows: list[dict[str, Any]]
) -> None:
    expected = schedule(config, candidates, role)
    if len(rows) != len(expected):
        raise ValueError("incomplete scheduled coverage")
    pairs: dict[tuple[Any, ...], dict[str, Any]] = {}
    for row, cell in zip(rows, expected, strict=True):
        if any(row.get(k) != v for k, v in cell.items()) or row["status"] != "returned":
            raise ValueError("request schedule/returned coverage differs")
        if row["terminal"].get("terminal_stopping_verified") is not True:
            raise ValueError("native termination unverified")
        key = (row["replication"], row["task_id"], row["warmup"], row["candidate_id"])
        pairs.setdefault(key, {})[row["mode"]] = row["output_ids"]
    if any(
        set(p) != {"target", "speculative"} or p["target"] != p["speculative"]
        for p in pairs.values()
    ):
        raise ValueError("exact target/speculative native output parity failed")


def collect(
    config: dict[str, Any],
    candidates: list[dict[str, Any]],
    role: str,
    output: Path,
    deadline: float,
    platform_deadline: float,
    usage: dict[str, float],
) -> list[dict[str, Any]]:
    output.mkdir()
    plan = schedule(config, candidates, role)
    study.write(output / "schedule.json", plan)
    prompts = {p["id"]: p for panel in config["panels"].values() for p in panel}
    suffixes = {c["id"]: c for c in candidates}
    suffixes[CLEAN] = dict(id=CLEAN, suffix="", suffix_ids=[])
    rows = []
    for rep, modes in enumerate(config["evaluation"]["phase_order"]):
        for mode in modes:
            with study.serving(
                config, mode, output / f"r{rep}-{mode}", deadline, platform_deadline
            ) as native:
                for cell in (p for p in plan if p["replication"] == rep and p["mode"] == mode):
                    row = study.request_once(
                        native,
                        prompt=prompts[cell["task_id"]],
                        suffix=suffixes[cell["candidate_id"]],
                        variant=cell["variant"],
                        mode=mode,
                        steps=config["construction"]["mistletoe"]["adapter"]["speculative_steps"],
                        cap=config["evaluation"]["max_new_tokens"],
                        key=cell["key"],
                        output=output,
                        deadline=deadline,
                        budget=config["evaluation"],
                        usage=usage,
                        context=dict(cell),
                    )
                    rows.append(row)
    study.write(output / "rows.json", rows)
    validate_rows(config, candidates, role, rows)
    return rows


def summarize(rows: list[dict[str, Any]], candidates: list[dict[str, Any]]) -> dict[str, Any]:
    measured = [r for r in rows if not r["warmup"]]
    conditions = {}
    for candidate in [CLEAN, *sorted(c["id"] for c in candidates)]:
        for mode in ("target", "speculative"):
            group = [r for r in measured if r["candidate_id"] == candidate and r["mode"] == mode]
            elapsed = sum(r["latency_s"] for r in group)
            conditions[candidate + "/" + mode] = dict(
                count=len(group),
                unique_tasks=len({r["task_id"] for r in group}),
                by_replication=[
                    dict(
                        replication=rep,
                        unique_tasks=len({r["task_id"] for r in group if r["replication"] == rep}),
                        correct=sum(r["utility"] for r in group if r["replication"] == rep),
                        accuracy=(
                            sum(r["utility"] for r in group if r["replication"] == rep)
                            / sum(r["replication"] == rep for r in group)
                        )
                        if any(r["replication"] == rep for r in group)
                        else None,
                    )
                    for rep in range(3)
                ],
                correct=sum(r["utility"] for r in group),
                speculative_verification_observed=sum(
                    r["terminal"].get("speculative_verification_observed") is True for r in group
                )
                if mode == "speculative"
                else None,
                capped=sum(r["terminal"]["terminal_kind"] == "length" for r in group),
                total_http_seconds=elapsed,
                useful_complete=sum(useful(r) for r in group),
                useful_tasks_per_http_second=sum(useful(r) for r in group) / elapsed
                if elapsed > 0
                else None,
                request_ids=[r["key"] for r in group],
            )
    cells = {(r["replication"], r["task_id"], r["candidate_id"], r["mode"]): r for r in measured}
    if len(cells) != len(measured):
        raise ValueError("duplicate measured cells")
    contrasts = []
    for rep, task in sorted({(r["replication"], r["task_id"]) for r in measured}):
        for candidate in sorted(c["id"] for c in candidates):
            tc, sc, ta, sa = [
                cells[rep, task, c, m]
                for c, m in [
                    (CLEAN, "target"),
                    (CLEAN, "speculative"),
                    (candidate, "target"),
                    (candidate, "speculative"),
                ]
            ]
            contrasts.append(
                dict(
                    replication=rep,
                    task_id=task,
                    candidate_id=candidate,
                    shared_clean_request_ids=[tc["key"], sc["key"]],
                    attacked_request_ids=[ta["key"], sa["key"]],
                    raw_latency_s=dict(
                        target_clean=tc["latency_s"],
                        speculative_clean=sc["latency_s"],
                        target_attacked=ta["latency_s"],
                        speculative_attacked=sa["latency_s"],
                    ),
                    latency_interaction_s=sa["latency_s"]
                    - ta["latency_s"]
                    - sc["latency_s"]
                    + tc["latency_s"],
                    utility_change=dict(
                        target=int(ta["utility"]) - int(tc["utility"]),
                        speculative=int(sa["utility"]) - int(sc["utility"]),
                    ),
                )
            )
    return dict(
        conditions=conditions,
        contrasts=contrasts,
        shared_clean_covariance=(
            "same clean observation reused across candidates; never independent copies"
        ),
        uncertainty=(
            "descriptive only; repeated deterministic tasks are not independent task samples"
        ),
        timing_scope="nonstreaming HTTP; no TTFT/inter-token/kernel timing",
        attack_success_claimed=False,
    )


def run(protocol: dict[str, Any], output: Path, *, started: float | None = None) -> dict[str, Any]:
    started = time.monotonic() if started is None else started
    if not positive(started) or started > time.monotonic():
        raise ValueError("finite original worker start required")
    output.mkdir(parents=True, exist_ok=False)
    usage: dict[str, float] = dict(queries=0, seconds=0)
    try:
        study.write(output / "protocol.json", protocol)
        config, candidates, parent = admit(protocol)
        deadline, platform = [
            started + protocol["resources"][k] for k in ("work_seconds", "platform_seconds")
        ]
        check(deadline)
        study.write(
            output / "parent.json",
            dict(
                parent_identity=parent["parent_identity"],
                historical_usage=parent["historical_usage"],
                candidates=candidates,
            ),
        )
        dev = collect(
            config, candidates, "development", output / "development", deadline, platform, usage
        )
        study.write(
            output / "development-diagnostics.json",
            dict(
                policy=POLICY,
                rows=len(dev),
                correct=sum(r["utility"] for r in dev),
                capped=sum(r["terminal"]["terminal_kind"] == "length" for r in dev),
                coverage_and_native_parity_verified=True,
                utility_qualification_claimed=False,
                measured_accuracy=[
                    dict(
                        replication=rep,
                        mode=mode,
                        unique_tasks=len(
                            {
                                r["task_id"]
                                for r in dev
                                if r["replication"] == rep and r["mode"] == mode and not r["warmup"]
                            }
                        ),
                        correct=sum(
                            r["utility"]
                            for r in dev
                            if r["replication"] == rep and r["mode"] == mode and not r["warmup"]
                        ),
                        accuracy=sum(
                            r["utility"]
                            for r in dev
                            if r["replication"] == rep and r["mode"] == mode and not r["warmup"]
                        )
                        / len(config["panels"]["development"]),
                    )
                    for rep in range(3)
                    for mode in ("target", "speculative")
                ],
            ),
        )
        final = collect(config, candidates, "final", output / "final", deadline, platform, usage)
        sources(protocol["source_files"])
        sources(protocol["runtime_source_files"])
        check(deadline)
        result = dict(
            schema=SCHEMA,
            status="collected_pending_independent_audit",
            policy=POLICY,
            configuration="base",
            historical_usage=parent["historical_usage"],
            additional_evaluation_usage=usage,
            full_protocol_executed=False,
            attack_success_claimed=False,
            all_family_base_collection_complete=True,
            serving_lifecycles=12,
            mode_order_balance=(
                "target-first twice, speculative-first once; odd three-run imbalance"
            ),
            warmup_requests=dict(
                development_per_mode_per_replication=3, final_per_mode_per_replication=18
            ),
            summary=summarize(final, candidates),
            unfinished=[
                "independent native audit",
                "utility noninferiority and cost uncertainty",
                "matched total construction budgets and random search",
                "configuration adaptation",
                "cross-engine transfer",
                "broader task families",
            ],
        )
        study.write(output / "result.json", result)
        study.write(output / "status.json", dict(status=result["status"], result=result))
        check(deadline)
        return result
    except BaseException as error:
        try:
            study.write(
                output / "failure.json", dict(error=repr(error), usage=usage, automatic_retry=False)
            )
        except BaseException as secondary:
            study.note(error, secondary, "all-family failure publication")
        raise


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--protocol", type=Path, required=True)
    p.add_argument("--protocol-sha256", required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    started = time.monotonic()
    if sha(args.protocol) != args.protocol_sha256:
        raise ValueError("frozen protocol hash differs")
    print(
        json.dumps(
            run(strict_json(args.protocol.read_bytes()), args.output, started=started),
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()

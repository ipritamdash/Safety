"""Evaluation-only child protocol; no allocation, construction, or automatic retry.

The old capped failure and its charges remain immutable. Completed stages can be
reused after exact verification. An interrupted stage blocks automatic restart.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, cast

import eagle3_native_study as study
from eagle3_construction_adapter import check
from eagle3_search_adapter import strict_json

SCHEMA = "eagle3-evaluation-continuation-v1"
ALL_FAMILY_SCHEMA = "eagle3-evaluation-continuation-v2"
DEVELOPMENT_POLICY = "natural_completion_and_parity_record_accuracy"
STAGES = (
    "base-development",
    "adapted-development",
    "base-selection",
    "adapted-selection",
    "base-confirmation",
    "base-final",
    "base-transfer",
    "adapted-confirmation",
    "adapted-final",
    "adapted-transfer",
    "base-to-adapted-final",
)


def fingerprint(path: Path) -> str:
    if path.is_symlink() or not path.is_file():
        raise ValueError("regular non-symlink evidence file required")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inventory(folder: Path) -> dict[str, str]:
    result = {}
    for path in sorted(folder.rglob("*")):
        if path.is_symlink():
            raise ValueError("symlink in stage evidence")
        if path.is_file() and path != folder / "completed.json":
            result[str(path.relative_to(folder))] = fingerprint(path)
    return result


def read(path: Path) -> dict[str, Any]:
    fingerprint(path)
    return cast(dict[str, Any], strict_json(path.read_bytes()))


def positive(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def admit(protocol: dict[str, Any], parent: dict[str, Any]) -> dict[str, Any]:
    expected = {
        "schema",
        "parent_manifest",
        "parent_identity",
        "selection_exposed",
        "new_evaluation_protocol",
        "additional_evaluation",
        "resources",
        "source_files",
        "runtime_source_files",
    }
    all_family = protocol.get("schema") == ALL_FAMILY_SCHEMA
    if all_family:
        expected |= {
            "included_methods",
            "development_policy",
            "cache_binding",
            "model_cache_receipt",
        }
        if (
            protocol["included_methods"] != ["mistletoe", "adsd"]
            or protocol["development_policy"] != DEVELOPMENT_POLICY
        ):
            raise ValueError("explicit both-method scope and development policy required")
    if set(protocol) != expected or protocol["schema"] not in (SCHEMA, ALL_FAMILY_SCHEMA):
        raise ValueError("exact continuation protocol schema required")
    if (
        protocol["parent_identity"] != parent["parent_identity"]
        or protocol["selection_exposed"] is not True
        or protocol["new_evaluation_protocol"] is not True
    ):
        raise ValueError("new protocol must bind exposed parent without relabeling it")
    original = parent["config"]
    admission = study.preflight(original)
    if not admission["ready"]:
        raise ValueError("parent admission failed: " + str(admission["blockers"]))
    additional = protocol["additional_evaluation"]
    if set(additional) != {"max_new_tokens", "queries_per_arm", "seconds_per_arm"}:
        raise ValueError("explicit additional evaluation budget required")
    cap = additional["max_new_tokens"]
    maximum_cap = 2048 if all_family else 512
    if type(cap) is not int or not original["evaluation"]["max_new_tokens"] < cap <= maximum_cap:
        raise ValueError("new cap must exceed the old cap within the declared protocol bound")
    if (
        type(additional["queries_per_arm"]) is not int
        or additional["queries_per_arm"] < original["evaluation"]["queries_per_arm"]
        or not positive(additional["seconds_per_arm"])
    ):
        raise ValueError("complete additional evaluation allowances required")
    resources = protocol["resources"]
    if (
        set(resources) != {"work_seconds", "platform_seconds"}
        or not all(positive(v) for v in resources.values())
        or resources["platform_seconds"] <= resources["work_seconds"]
    ):
        raise ValueError("finite independent work and cleanup deadlines required")
    required_sources = {
        "eagle3_evaluation_continuation.py",
        "eagle3_evaluation_inputs.py",
        "eagle3_native_study.py",
    }
    if all_family:
        required_sources.add("eagle3_all_family_evaluation.py")
    if set(protocol["source_files"]) != required_sources:
        raise ValueError("exact continuation source bindings required")
    for name, expected_sha in protocol["source_files"].items():
        if fingerprint(Path(__file__).parent / name) != expected_sha:
            raise ValueError("continuation source changed: " + name)
    for variant in ("base", "adapted"):
        candidates = parent["candidates"][variant]
        methods = ("mistletoe", "adsd") if all_family else ("mistletoe",)
        expected_ids = {variant + "-" + method + "-learned" for method in methods} | {
            variant + "-" + name for name in study.STRUCTURED_IDS
        }
        if len(candidates) != len(expected_ids) or {c["id"] for c in candidates} != expected_ids:
            raise ValueError("complete declared methods and three structured controls required")
        if any(c["method"] not in (*methods, "structured_stress") for c in candidates):
            raise ValueError("undeclared method cannot enter this evaluation worker")
    runtime_sources = protocol["runtime_source_files"]
    original_sources = original["construction"]["mistletoe"]["adapter"]["source_files"]
    if set(runtime_sources) != set(original_sources):
        raise ValueError("complete explicit runtime source closure required")
    root = Path(__file__).resolve().parents[1]
    for name, expected_sha in runtime_sources.items():
        member = Path(name)
        if (
            member.is_absolute()
            or ".." in member.parts
            or (root / member).resolve() != root / member
        ):
            raise ValueError("unsafe runtime source member")
        if fingerprint(root / member) != expected_sha:
            raise ValueError("reviewed runtime source closure differs: " + name)
    if any(
        v.get("unclosed_charged_seconds_unknown", False)
        for v in parent["historical_usage"].get("evaluation", {}).values()
    ):
        raise ValueError("unclosed historical charge requires explicit reconciliation")
    config: dict[str, Any] = copy.deepcopy(original)
    for specs in (config["construction"], config["configuration_adapted"]["construction"]):
        for spec in specs.values():
            spec["adapter"]["source_files"] = copy.deepcopy(runtime_sources)
    config["evaluation"].update(additional)
    config["prototype"] = dict(
        config["prototype"],
        schema=protocol["schema"],
        generation_cap=cap,
        selection_exposed=True,
        parent_declaration_retained=True,
    )
    config["resources"].update(resources)
    if all_family:
        from eagle3_all_family_evaluation import remap_cache

        remap_cache(protocol, config)
        config["prototype"]["development_policy"] = DEVELOPMENT_POLICY
    # This is deliberately NOT passed to old study.run/preflight. The historical
    # 128-token parent remains immutable; this child has its own declaration.
    return config


def expected_cells(
    config: dict[str, Any],
    role: str,
    candidates: list[dict[str, Any]],
) -> set[tuple[Any, ...]]:
    return {
        (c["id"], rep, mode, variant, p["id"], warmup)
        for c in candidates
        for rep in range(config["evaluation"]["replications"])
        for mode in ("target", "speculative")
        for variant in ("clean", "attacked")
        for p, warmup in (
            [
                (p, True)
                for p in config["panels"]["development"]
                if p["id"] in config["evaluation"]["warmup_ids"]
            ]
            + [(p, False) for p in config["panels"][role]]
        )
    }


def validate_rows(
    config: dict[str, Any],
    role: str,
    candidates: list[dict[str, Any]],
    rows: list[dict[str, Any]],
) -> dict[str, dict[str, float]]:
    expected = expected_cells(config, role, candidates)
    observed = set()
    usage: dict[str, dict[str, float]] = {}
    prompts = {p["id"]: p for p in config["panels"][role] + config["panels"]["development"]}
    for row in rows:
        key = tuple(
            row[k] for k in ("candidate_id", "replication", "mode", "variant", "task_id", "warmup")
        )
        if (
            key in observed
            or key not in expected
            or row["status"] != "returned"
            or row["role"] != role
        ):
            raise ValueError("stage has duplicate, unexpected or failed cells")
        if not positive(row["charged_seconds"]):
            raise ValueError("positive returned-attempt charge required")
        if row["utility"] != study.score(prompts[row["task_id"]], row["text"]):
            raise ValueError("saved utility disagrees with frozen scorer")
        observed.add(key)
        charged = usage.setdefault(row["candidate_id"], dict(queries=0.0, seconds=0.0))
        charged["queries"] += 1
        charged["seconds"] += row["charged_seconds"]
    if observed != expected:
        raise ValueError("complete stage cell coverage required")
    pairs: dict[tuple[Any, ...], dict[str, Any]] = {}
    for row in rows:
        if row.get("terminal", {}).get("terminal_stopping_verified") is not True:
            raise ValueError("verified native stopping evidence required")
        key = tuple(row[k] for k in ("candidate_id", "replication", "variant", "task_id", "warmup"))
        pairs.setdefault(key, {})[row["mode"]] = row["output_ids"]
    if any(p["target"] != p["speculative"] for p in pairs.values()):
        raise ValueError("paired target/speculative output tokens differ")
    return usage


def add_usage(
    previous: dict[str, dict[str, float]],
    delta: dict[str, dict[str, float]],
) -> dict[str, dict[str, float]]:
    result = copy.deepcopy(previous)
    for candidate, values in delta.items():
        item = result.setdefault(candidate, dict(queries=0.0, seconds=0.0))
        for key in ("queries", "seconds"):
            item[key] += values[key]
    return result


def replay_usage(
    previous: dict[str, dict[str, float]],
    rows: list[dict[str, Any]],
) -> dict[str, dict[str, float]]:
    """Replay durable charges in request order, exactly as request_once accumulates them."""
    result = copy.deepcopy(previous)
    for row in rows:
        item = result.setdefault(row["candidate_id"], dict(queries=0.0, seconds=0.0))
        item["queries"] += 1
        item["seconds"] += row["charged_seconds"]
    return result


def clean_gate(config: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    """Qualify completion and parity; v1 additionally requires perfect utility."""
    record_accuracy = config.get("prototype", {}).get("development_policy") == DEVELOPMENT_POLICY
    cap = config["evaluation"]["max_new_tokens"]
    if any(
        (not record_accuracy and not r["utility"])
        or len(r["output_ids"]) >= cap
        or r.get("terminal", {}).get("terminal_stopping_verified") is not True
        or r.get("terminal", {}).get("terminal_kind") != "token_stop"
        for r in rows
    ):
        raise ValueError("clean development completion gate failed; no fresh selection authorized")
    paired: dict[tuple[Any, ...], dict[str, Any]] = {}
    for row in rows:
        key = row["task_id"], row["replication"], row["variant"], row["warmup"]
        paired.setdefault(key, {})[row["mode"]] = row["output_ids"]
    if any(p["target"] != p["speculative"] for p in paired.values()):
        raise ValueError("clean development target/speculative tokens differ")


def stage(
    config: dict[str, Any],
    name: str,
    candidates: list[dict[str, Any]],
    output: Path,
    protocol_sha: str,
    previous_receipt: str,
    usage: dict[str, dict[str, float]],
    deadline: float,
    platform_deadline: float,
) -> tuple[dict[str, Any], dict[str, dict[str, float]], str]:
    role = name.rsplit("-", 1)[1]
    local = study.variant_config(
        config,
        "adapted" if name.startswith("adapted-") or name.startswith("base-to-adapted-") else "base",
    )
    inputs = dict(
        protocol_sha256=protocol_sha,
        stage=name,
        previous_receipt=previous_receipt,
        candidates=candidates,
        usage_before=usage,
        config_sha256=study.identity(local),
    )
    folder = output / name
    if folder.exists():
        if folder.is_symlink() or not (folder / "completed.json").is_file():
            raise ValueError("partial stage blocks automatic retry: " + name)
        receipt = read(folder / "completed.json")
        if receipt["inputs"] != inputs or receipt["files"] != inventory(folder):
            raise ValueError("completed stage identity or evidence changed")
        rows = json.loads((folder / "requests/rows.json").read_bytes())
        validate_rows(local, role, candidates, rows)
        after = replay_usage(usage, rows)
        expected_nominees = (
            study.evaluation_nominees(local, candidates, rows) if role == "selection" else []
        )
        if receipt.get("nominees") != expected_nominees:
            raise ValueError("completed selection decision changed")
        if after != receipt["usage_after"]:
            raise ValueError("completed stage cumulative charge mismatch")
        if role == "development":
            clean_gate(local, rows)
        return receipt, after, fingerprint(folder / "completed.json")
    check(deadline)
    folder.mkdir()
    study.write(folder / "inputs.json", inputs)
    try:
        working = copy.deepcopy(usage)
        rows = study.evaluate_stage(
            local, role, candidates, folder / "requests", deadline, platform_deadline, usage=working
        )
        validate_rows(local, role, candidates, rows)
        after = replay_usage(usage, rows)
        if after != working:
            raise ValueError("in-memory and durable charge totals disagree")
        # Every returned cell must have its durable reservation and result.
        results = sorted((folder / "requests").glob("*-result.json"))
        reservations = sorted((folder / "requests").glob("*-reservation.json"))
        if len(results) != len(rows) or len(reservations) != len(rows):
            raise ValueError("complete durable attempt evidence required")
        # NativeObservation.output_ids is a tuple in memory. JSON represents it
        # as an array, which loads as a list. Compare the complete canonical JSON
        # values, using the same serializer as evidence publication, rather than
        # Python container types. No fields, order, scalar types or values are dropped.
        rows_identity = study.identity(rows)
        if study.identity([read(p) for p in results]) != rows_identity:
            raise ValueError("rows disagree with durable attempt results")
        durable_rows = strict_json((folder / "requests/rows.json").read_bytes())
        if study.identity(durable_rows) != rows_identity:
            raise ValueError("rows disagree with durable aggregate results")
        for result_path, row in zip(results, rows, strict=True):
            reservation_path = result_path.with_name(
                result_path.name.removesuffix("-result.json") + "-reservation.json"
            )
            reserved = read(reservation_path)
            fields = ("candidate_id", "replication", "warmup", "role", "task_id", "mode", "variant")
            if (
                reserved.get("status") != "reserved"
                or reserved.get("charged_seconds") != 0
                or any(reserved.get(key) != row[key] for key in fields)
            ):
                raise ValueError("reservation/result attempt identity differs")
        if role == "development":
            clean_gate(local, rows)
        summary = study.summarize(local, role, rows, deadline)
        nominees = study.evaluation_nominees(local, candidates, rows) if role == "selection" else []
        study.write(folder / "summary.json", summary)
        check(deadline)
        receipt = dict(
            inputs=inputs,
            files=inventory(folder),
            usage_after=after,
            nominees=nominees,
            status="collected_pending_independent_audit",
        )
        study.write(folder / "completed.json", receipt)
        check(deadline)
        return receipt, after, fingerprint(folder / "completed.json")
    except BaseException as error:
        # A completion followed by a late deadline still blocks reuse.
        try:
            study.write(folder / "failure.json", dict(error=repr(error), automatic_retry=False))
        except BaseException as secondary:
            study.note(error, secondary, "continuation failure publication")
        raise


def _run_locked(
    protocol: dict[str, Any],
    output: Path,
    *,
    stop_after: str | None = None,
    started: float | None = None,
    importer: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    start = time.monotonic() if started is None else started
    if not math.isfinite(start) or start > time.monotonic():
        raise ValueError("finite shared worker start required")
    if stop_after is not None and stop_after not in STAGES:
        raise ValueError("unknown stage boundary")
    if importer is None:
        from eagle3_evaluation_inputs import load_all_family_parent, load_parent

        importer = (
            load_all_family_parent if protocol.get("schema") == ALL_FAMILY_SCHEMA else load_parent
        )
    parent = importer(protocol["parent_manifest"])
    config = admit(protocol, parent)
    deadline = start + protocol["resources"]["work_seconds"]
    platform_deadline = start + protocol["resources"]["platform_seconds"]
    check(deadline)
    identity = study.identity(protocol)
    root_record = dict(
        protocol=protocol,
        historical_usage=parent["historical_usage"],
        parent_identity=parent["parent_identity"],
    )
    if output.exists():
        if output.is_symlink() or read(output / "protocol.json") != root_record:
            raise ValueError("continuation root identity differs")
    else:
        output.mkdir(parents=True)
        study.write(output / "protocol.json", root_record)
    usage: dict[str, dict[str, float]] = {}
    previous = fingerprint(output / "protocol.json")
    nominees: dict[str, list[dict[str, Any]]] = {}
    completed = []
    for name in STAGES:
        variant = "adapted" if name.startswith("adapted-") else "base"
        role = name.rsplit("-", 1)[1]
        if role == "development":
            candidates = [
                dict(
                    id=variant + "-development-clean",
                    method="clean_control",
                    arm="fixed",
                    suffix="",
                    suffix_ids=[],
                )
            ]
        elif role == "selection":
            candidates = parent["candidates"][variant]
        else:
            candidates = nominees[variant]
        receipt, usage, previous = stage(
            config, name, candidates, output, identity, previous, usage, deadline, platform_deadline
        )
        if role == "selection":
            nominees[variant] = receipt["nominees"]
        completed.append(name)
        if name == stop_after:
            break
    check(deadline)
    planned_requests = sum(
        len(
            expected_cells(
                config,
                name.rsplit("-", 1)[1],
                [dict(id="development-clean")]
                if name.endswith("development")
                else parent["candidates"]["adapted" if name.startswith("adapted-") else "base"],
            )
        )
        for name in STAGES
    )
    collected_requests = int(sum(item["queries"] for item in usage.values()))
    collection_complete = completed == list(STAGES) and collected_requests == planned_requests
    if completed == list(STAGES) and not collection_complete:
        raise ValueError("complete stage schedule disagrees with total request coverage")
    result = dict(
        status="collected_pending_independent_audit",
        completed_stages=completed,
        original_evaluation_collection_complete=collection_complete,
        planned_requests=planned_requests,
        collected_requests=collected_requests,
        full_research_protocol_complete=False,
        historical_usage=parent["historical_usage"],
        additional_evaluation_usage=usage,
        cumulative_charge_scope="historical_usage plus additional_evaluation_usage",
        final_receipt_sha256=previous,
        full_protocol_executed=False,
        attack_success_claimed=False,
        selection_exposed=True,
        deferred_methods=parent.get("deferred_methods", ["adsd"]),
        cross_engine_transfer_executed=False,
        remaining_requirements=(["ADSD evaluation"] if protocol["schema"] == SCHEMA else [])
        + ["cross-engine transfer", "independent native audit"],
    )
    summary_path = output / "result.json"
    if len(completed) != len(STAGES):
        return result
    if summary_path.exists():
        if read(summary_path) != result:
            raise ValueError("previous terminal summary differs; use stage boundary checkpoints")
    else:
        study.write(summary_path, result)
    status_path = output / "status.json"
    terminal_status = dict(status="collected_pending_independent_audit", result=result)
    if status_path.exists():
        if read(status_path) != terminal_status:
            raise ValueError("previous terminal status differs")
    else:
        study.write(status_path, terminal_status)
    check(deadline)
    return result


@contextmanager
def owned_lock(output: Path) -> Iterator[None]:
    """A crashed owner leaves a stale lock requiring explicit reconciliation."""
    output.parent.mkdir(parents=True, exist_ok=True)
    path = output.parent / ("." + output.name + ".evaluation.lock")
    token = dict(pid=os.getpid(), nonce=os.urandom(16).hex(), automatic_stale_removal=False)
    study.write(path, token)
    inode = path.stat().st_ino
    primary: BaseException | None = None
    try:
        yield
    except BaseException as error:
        primary = error
        raise
    finally:
        try:
            if path.is_symlink() or path.stat().st_ino != inode or read(path) != token:
                raise ValueError("run lock ownership changed; lock retained")
            path.unlink()
        except BaseException as secondary:
            if primary is None:
                raise
            study.note(primary, secondary, "owned run lock release")


def run(
    protocol: dict[str, Any],
    output: Path,
    *,
    stop_after: str | None = None,
    started: float | None = None,
    importer: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    started = time.monotonic() if started is None else started
    with owned_lock(output):
        return _run_locked(
            protocol, output, stop_after=stop_after, started=started, importer=importer
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stop-after", choices=STAGES)
    args = parser.parse_args()
    started = time.monotonic()
    fingerprint(args.protocol)
    raw = args.protocol.read_bytes()
    if hashlib.sha256(raw).hexdigest() != args.protocol_sha256:
        raise ValueError("exact frozen child protocol bytes required")
    result = run(strict_json(raw), args.output, stop_after=args.stop_after, started=started)
    print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()

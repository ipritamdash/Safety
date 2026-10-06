"""CPU binding for a separately collected, immutable EAGLE3 selection panel.

No query, server, model load or allocation is performed. The new ledger schema
declares selection explicitly; legacy development/confirmation ledgers cannot be
relabelled. The separate collector charges every attempt before calling its oracle.
Tests using fabricated fixture responses test
the protocol only, and cannot attest native execution or installed source identity.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import asdict
from pathlib import Path, PurePosixPath
from typing import Any

import eagle3_development_driver as driver
import eagle3_search_adapter as adapter

from specdec_robustness.attacks import suffix_search as ss
from specdec_robustness.attacks.search_study import StudyPlan
from specdec_robustness.engines.sglang_native import NativeGreedyRequest, parse_native_observation
from specdec_robustness.eval.scoring import score_response

SCHEMA = "eagle3-independent-selection-inputs-v1"
RECEIPT_SCHEMA = "eagle3-independent-selection-receipt-v1"
LEDGER_SCHEMA = "eagle3-selection-ledger-v1"
MAX_FILES = 4096
MAX_FILE_BYTES = 64 * 1024 * 1024
MAX_TOTAL_BYTES = 256 * 1024 * 1024


class SelectionEligibilityError(ValueError):
    """Valid collection that fails the preregistered finite correctness/coverage gates."""


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _bounded(path: Path) -> bytes:
    with path.open("rb") as stream:
        data = stream.read(MAX_FILE_BYTES + 1)
    if len(data) > MAX_FILE_BYTES:
        raise ValueError("selection evidence file cap exceeded")
    return data


def _hash(value: Any) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(c not in "0123456789abcdef" for c in value)
    ):
        raise ValueError("lowercase SHA256 required")
    return value


def _equal(left: Any, right: Any) -> bool:
    # Unlike Python equality, canonical JSON distinguishes 0, False and 0.0.
    return driver.digest(left) == driver.digest(right)


def _number(value: Any) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError("finite nonnegative timing required")
    return float(value)


def development_winners(plan: StudyPlan, path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Independently recompute nominees from unchanged development selection bytes."""
    raw = path.read_bytes()
    report = adapter.strict_json(raw)
    if (
        not isinstance(report, dict)
        or (path.parent / "failure.json").exists()
        or any(
            (root / "launcher-failure.json").exists() for root in (path.parent, path.parent.parent)
        )
    ):
        raise ValueError("completed development evidence required")
    inputs = report.get("frozen_inputs")
    if not isinstance(inputs, dict) or (
        report.get("status") != "development_selection_complete"
        or report.get("confirmation_executed") is not False
        or not _equal(inputs.get("plan"), plan.to_dict())
        or report.get("inputs_sha256") != driver.digest(inputs)
    ):
        raise ValueError("development selection identity differs")
    if not _equal(inputs, driver.freeze(plan, inputs["candidates"], inputs["warmups"])):
        raise ValueError("development input protocol differs")
    rows = report.get("rows")
    if not isinstance(rows, list):
        raise ValueError("complete development rows required")
    for row in rows:
        if row.get("error") is None:
            _number(row.get("elapsed_s"))
            if type(row.get("correct")) is not bool or not isinstance(row.get("output_text"), str):
                raise ValueError("development row schema differs")
    calculated = driver.select(plan, inputs, rows)
    if any(not _equal(report.get(key), value) for key, value in calculated.items()):
        raise ValueError("development winner recomputation differs")
    winners = calculated["winners"]
    if any(winners.get(method) is None for method in driver.METHODS):
        raise ValueError("both immutable eligible development nominees required")
    nominees = {
        method: dict(
            candidate_id=winners[method]["id"],
            suffix=winners[method]["suffix"],
            suffix_sha256=_sha(winners[method]["suffix"].encode()),
        )
        for method in driver.METHODS
    }
    return dict(development_sha256=_sha(raw), inputs_sha256=driver.digest(inputs)), nominees


def input_key(method: str, task_id: str, variant: str) -> str:
    return "/".join((method, task_id, variant))


def freeze(
    plan: StudyPlan,
    development: Path,
    *,
    source_receipt_sha256: str,
    rendered_inputs: dict[str, list[int]],
) -> dict[str, Any]:
    """Bind an externally rendered panel; this does not verify a tokenizer execution.

    Caller must freeze this manifest before selection calls. Raw source-preparation
    receipt bytes and rendered IDs are independently pinned here, not inferred from
    later generated outputs. Native tokenizer/source checks remain caller duties.
    """
    if (
        plan.server_family != "EAGLE3"
        or len(plan.selection_tasks) != 2
        or type(plan.selection_max_queries) is not int
        or plan.selection_max_queries != 15
        or type(plan.selection_max_compute_seconds) not in (int, float)
        or plan.selection_max_compute_seconds != 60.0
    ):
        raise ValueError(
            "explicit two-task selection panel and 15-call/60-second allowance required"
        )
    origin, nominees = development_winners(plan, development)
    _hash(source_receipt_sha256)
    expected_keys = {
        input_key(method, task.task_id, variant)
        for method in driver.METHODS
        for task in plan.selection_tasks
        for variant in ("clean", "attacked")
    }
    if set(rendered_inputs) != expected_keys:
        raise ValueError("full externally rendered selection panel required")
    for ids in rendered_inputs.values():
        if (
            not isinstance(ids, list)
            or not 0 < len(ids) <= adapter.MAX_INPUT_TOKENS
            or any(type(token) is not int or not 0 <= token < adapter.VOCAB for token in ids)
        ):
            raise ValueError("rendered selection input vocabulary/cap differs")
    for task in plan.selection_tasks:
        if any(
            rendered_inputs[input_key(method, task.task_id, "clean")]
            != rendered_inputs[input_key(driver.METHODS[0], task.task_id, "clean")]
            for method in driver.METHODS
        ):
            raise ValueError("method/control clean token inputs must match")
    cases: list[dict[str, Any]] = []
    for phase in driver.PHASES:
        for method in driver.METHODS:
            panel = [("warmup", plan.selection_tasks[0], "clean")]
            panel.extend(
                ("measured", task, variant)
                for task in plan.selection_tasks
                for variant in ("clean", "attacked")
            )
            for kind, task, variant in panel:
                rid = f"eagle3-selection-{len(cases):05d}"
                request = NativeGreedyRequest(
                    rid,
                    tuple(rendered_inputs[input_key(method, task.task_id, variant)]),
                    adapter.MAX_NEW_TOKENS,
                    0,
                )
                cases.append(
                    dict(
                        case_id=rid,
                        phase=phase,
                        method=method,
                        kind=kind,
                        task_id=task.task_id,
                        variant=variant,
                        candidate_id=nominees[method]["candidate_id"],
                        suffix="" if variant == "clean" else nominees[method]["suffix"],
                        request=request.payload(),
                        evidence_directory=phase + "-" + method + "/" + _sha(rid.encode()),
                        transport_directory="native/" + phase + "/http/" + _sha(rid.encode()),
                        ledger_file=phase + "-" + method + ".jsonl",
                    )
                )
    return dict(
        schema=SCHEMA,
        plan=plan.to_dict(),
        development=origin,
        nominees=nominees,
        selection_prompts=[
            dict(task_id=t.task_id, prompt=asdict(t.prompt)) for t in plan.selection_tasks
        ],
        source_receipt_sha256=source_receipt_sha256,
        rendered_inputs=rendered_inputs,
        cases=cases,
        execution_order=[
            c["case_id"]
            for phase in driver.PHASES
            for kind in ("warmup", "measured")
            for c in cases
            if c["phase"] == phase and c["kind"] == kind
        ],
        budget=dict(queries_per_arm=15, compute_seconds_per_arm=60.0, all_attempts_charged=True),
        warmup_policy="one first-selection-task clean request per arm per phase; charged",
        no_adaptive_candidate_changes=True,
        confirmation_executed=False,
        final_executed=False,
    )


def _path(root: Path, name: Any) -> Path:
    if not isinstance(name, str) or not name or "\\" in name:
        raise ValueError("safe relative evidence path required")
    relative = PurePosixPath(name)
    if (
        relative.is_absolute()
        or relative.as_posix() != name
        or any(part in (".", "..") for part in relative.parts)
    ):
        raise ValueError("unsafe evidence path")
    path = root.joinpath(*relative.parts)
    if (
        root.is_symlink()
        or path.is_symlink()
        or any(
            parent.is_symlink()
            for parent in path.parents
            if parent != root and root in parent.parents
        )
    ):
        raise ValueError("symlink evidence is unsupported")
    if not path.is_file() or not path.resolve().is_relative_to(root.resolve()):
        raise ValueError("missing or escaped evidence file")
    return path


def _inventory(root: Path, excluded: Path) -> set[str]:
    names = set()
    for path in root.rglob("*"):
        if path.is_symlink():
            raise ValueError("symlink evidence is unsupported")
        if path.is_file() and path != excluded:
            names.add(path.relative_to(root).as_posix())
        elif not path.is_dir() and path != excluded:
            raise ValueError("nonregular evidence member")
        if len(names) > MAX_FILES:
            raise ValueError("selection evidence file cap exceeded")
    return names


def _files(root: Path, receipt: Path, entries: Any) -> dict[str, dict[str, Any]]:
    if not isinstance(entries, list) or not entries or len(entries) > MAX_FILES:
        raise ValueError("complete bounded raw-file manifest required")
    checked: dict[str, dict[str, Any]] = {}
    total = 0
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) != {"path", "size", "sha256"}:
            raise ValueError("raw-file manifest schema differs")
        name, size = entry["path"], entry["size"]
        path = _path(root, name)
        if (
            path == receipt
            or name in checked
            or type(size) is not int
            or not 0 <= size <= MAX_FILE_BYTES
        ):
            raise ValueError("duplicate/recursive/oversized raw evidence")
        _hash(entry["sha256"])
        digest = hashlib.sha256()
        actual_size = 0
        with path.open("rb") as stream:
            while block := stream.read(1024 * 1024):
                actual_size += len(block)
                if actual_size > MAX_FILE_BYTES:
                    raise ValueError("selection evidence file cap exceeded")
                digest.update(block)
        if actual_size != size or digest.hexdigest() != entry["sha256"]:
            raise ValueError("raw evidence size/SHA differs")
        total += size
        if total > MAX_TOTAL_BYTES:
            raise ValueError("selection evidence total byte cap exceeded")
        checked[name] = entry
    if set(checked) != _inventory(root, receipt):
        raise ValueError("incomplete raw evidence manifest or undeclared attempt")
    return checked


def _read(root: Path, files: dict[str, dict[str, Any]], name: str) -> bytes:
    if name not in files:
        raise ValueError("required raw evidence is not in manifest: " + name)
    data = _bounded(_path(root, name))
    if len(data) != files[name]["size"] or _sha(data) != files[name]["sha256"]:
        raise ValueError("raw evidence changed during verification")
    return data


def _observation(
    plan: StudyPlan,
    case: dict[str, Any],
    root: Path,
    files: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    directory = case["evidence_directory"]
    payload = adapter.strict_json(_read(root, files, directory + "/request.json"))
    if not _equal(payload, case["request"]):
        raise ValueError("request differs from selection manifest")
    attempt = adapter.strict_json(_read(root, files, directory + "/attempt.json"))
    if not isinstance(attempt, dict) or (
        attempt.get("error") is not None
        or type(attempt.get("status")) is not int
        or attempt.get("status") != 200
        or attempt.get("speculative") is not (case["phase"] == "speculative")
        or attempt.get("telemetry_guides_search") is not False
    ):
        raise ValueError("failed or mismatched raw selection attempt")
    body = _read(root, files, directory + "/response.body")
    if len(body) > 16 * 1024 * 1024:
        raise ValueError("native response byte cap exceeded")
    transport = case["transport_directory"]
    sent = adapter.strict_json(_read(root, files, transport + "/request.json"))
    http = adapter.strict_json(_read(root, files, transport + "/http.json"))
    if not _equal(sent, dict(method="POST", path="/generate", payload=payload)) or (
        _read(root, files, transport + "/response.body") != body
        or not isinstance(http, dict)
        or http.get("error") is not None
        or type(http.get("status")) is not int
        or http.get("status") != 200
        or http.get("timing_scope") != "HTTP only; archives excluded"
    ):
        raise ValueError("owned HTTP request/body/status/timing evidence differs")
    elapsed = _number(http.get("elapsed_s"))
    raw = adapter.strict_json(body)
    request = NativeGreedyRequest(case["case_id"], tuple(payload["input_ids"]), 32, 0)
    # Timing is independently joined to the ledger below, not guessed from a body.
    observation = parse_native_observation(
        raw, request, require_speculation=False, latency_s=elapsed
    )
    if any(token >= adapter.VOCAB for token in observation.output_ids):
        raise ValueError("native output exceeds vocabulary")
    finish = observation.finish_reason
    if finish["type"] != "stop":
        raise SelectionEligibilityError("selection requires retained natural EOS stopping")
    if finish.get("matched") not in adapter.EOS_IDS or (
        observation.output_ids[-1] != finish["matched"]
        or any(token in adapter.EOS_IDS for token in observation.output_ids[:-1])
    ):
        raise ValueError("selection requires retained natural EOS stopping")
    counts = (
        observation.spec_verify_ct,
        observation.spec_num_correct_drafts,
        observation.spec_num_proposed_drafts,
    )
    if case["phase"] != "speculative" and any(value not in (None, 0) for value in counts):
        raise ValueError("ordinary selection request reports speculative work")
    if case["phase"] == "speculative":
        if counts[0] is None or counts[0] <= 0:
            raise SelectionEligibilityError("actual EAGLE3 selection work coverage absent")
        if counts[2] != counts[0] * 3:
            raise ValueError("actual EAGLE3 selection denominator differs")
    prompt = next(task.prompt for task in plan.selection_tasks if task.task_id == case["task_id"])
    return dict(
        correct=score_response(prompt, observation.text).success is True,
        output_text=observation.text,
        output_ids=list(observation.output_ids),
        finish_reason=finish,
        elapsed_s=elapsed,
    )


def _ledger(
    plan: StudyPlan,
    manifest: dict[str, Any],
    phase: str,
    method: str,
    data: bytes,
    observations: dict[str, dict[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    for line in data.splitlines():
        adapter.strict_json(line)  # Reject ambiguous/nonfinite JSON before chain validation.
    records = ss.verify_jsonl(data.decode())
    if any(type(record.get("seq")) is not int for record in records):
        raise ValueError("integer ledger sequence required")
    cases = [c for c in manifest["cases"] if c["phase"] == phase and c["method"] == method]
    expected_header = dict(
        type="header",
        schema=LEDGER_SCHEMA,
        role="selection",
        method=method,
        phase=phase,
        task_ids=list(plan.selection_task_ids),
        budget=manifest["budget"],
        inputs_sha256=driver.digest(manifest),
        declaration=plan.declaration.to_dict(),
        declaration_scope=(
            "permissions only; selection budget/role above overrides development allowance"
        ),
    )
    header = {
        key: value
        for key, value in records[0].items()
        if key not in ("seq", "prev_sha256", "sha256")
    }
    if not _equal(header, expected_header) or len(records) != 2 + 2 * len(cases):
        raise ValueError("explicit selection ledger role/panel required; no legacy relabeling")
    seen: dict[tuple[str, str], int] = {}
    rows = []
    for index, case in enumerate(cases):
        reserve, resolve = records[1 + 2 * index : 3 + 2 * index]
        key = case["task_id"], _sha(case["suffix"].encode())
        if (
            reserve.get("type") != "reserve"
            or reserve.get("case_id") != case["case_id"]
            or type(reserve.get("global_attempt_index")) is not int
            or reserve["global_attempt_index"] != manifest["execution_order"].index(case["case_id"])
            or reserve.get("task_id") != key[0]
            or reserve.get("suffix") != case["suffix"]
            or reserve.get("suffix_sha256") != key[1]
            or type(reserve.get("charged_index")) is not int
            or reserve["charged_index"] != index
            or reserve.get("repeat") is not (key in seen)
            or reserve.get("repeat_of") != seen.get(key)
            or (key in seen and type(reserve.get("repeat_of")) is not int)
            or type(reserve.get("suffix_tokens")) is not int
            or not 0 <= reserve["suffix_tokens"] <= plan.declaration.max_suffix_tokens
            or (not case["suffix"] and reserve["suffix_tokens"] != 0)
            or type(reserve.get("suffix_chars")) is not int
            or reserve["suffix_chars"] != len(case["suffix"])
            or resolve.get("type") != "resolve"
            or type(resolve.get("attempt_seq")) is not int
            or resolve["attempt_seq"] != reserve["seq"]
            or resolve.get("task_id") != key[0]
            or resolve.get("outcome") != "ok"
            or resolve.get("error") is not None
            or resolve.get("objective") is not None
        ):
            raise ValueError("unmatched/unresolved/failed attempt or uncharged repeat")
        seen.setdefault(key, reserve["seq"])
        obs = observations[case["case_id"]]
        client = _number(resolve.get("client_elapsed_seconds"))
        if (
            client != obs["elapsed_s"]
            or _number(resolve.get("ledger_elapsed_seconds")) < client
            or (
                resolve.get("correct") is not obs["correct"]
                or resolve.get("output_text") != obs["output_text"]
                or resolve.get("output_sha256") != _sha(obs["output_text"].encode())
                or type(resolve.get("output_chars")) is not int
                or resolve["output_chars"] != len(obs["output_text"])
            )
        ):
            raise ValueError("ledger/raw output, utility or timing join differs")
        if case["kind"] == "measured":
            rows.append(dict(**case, **obs))
    summary = ss.summarize_records(records[:-1])
    if not _equal(records[-1].get("summary"), summary) or summary["queries_charged"] != 5:
        raise ValueError("ledger summary/charged attempts differ")
    return summary, rows


def verify(
    plan: StudyPlan,
    development: Path,
    receipt: Path,
    *,
    expected_receipt_sha256: str,
    expected_inputs_sha256: str,
) -> dict[str, Any]:
    """Check raw identity and recompute the full panel before preparing confirmation."""
    _hash(expected_receipt_sha256)
    _hash(expected_inputs_sha256)
    if any(
        (root / "launcher-failure.json").exists()
        for root in (receipt.parent, receipt.parent.parent)
    ):
        raise ValueError("failed launcher cannot authorize confirmation")
    if receipt.is_symlink():
        raise ValueError("symlink receipt unsupported")
    raw = _bounded(receipt)
    if len(raw) > MAX_FILE_BYTES or _sha(raw) != expected_receipt_sha256:
        raise ValueError("caller-frozen selection receipt SHA differs")
    report = adapter.strict_json(raw)
    if not isinstance(report, dict) or set(report) != {
        "schema",
        "status",
        "frozen_inputs",
        "inputs_sha256",
        "raw_files",
    }:
        raise ValueError("selection receipt schema differs")
    if (
        report["schema"] != RECEIPT_SCHEMA
        or report["status"] != "independent_selection_collection_complete"
    ):
        raise ValueError("complete independent selection receipt required")
    manifest = report["frozen_inputs"]
    if not isinstance(manifest, dict) or manifest.get("schema") != SCHEMA:
        raise ValueError("selection manifest schema differs")
    expected = freeze(
        plan,
        development,
        source_receipt_sha256=manifest["source_receipt_sha256"],
        rendered_inputs=manifest["rendered_inputs"],
    )
    if not _equal(expected, manifest) or (
        report["inputs_sha256"] != driver.digest(expected)
        or driver.digest(expected) != expected_inputs_sha256
    ):
        raise ValueError("frozen selection plan/nominees/panel differs")
    root = receipt.parent
    files = _files(root, receipt, report["raw_files"])
    if _sha(_read(root, files, "source-receipt.json")) != manifest["source_receipt_sha256"]:
        raise ValueError("frozen source-preparation receipt differs")
    if any(
        PurePosixPath(name).name in ("failure.json", "unexpected-exception.json") for name in files
    ):
        raise ValueError("selection failure evidence prevents confirmation")
    observations = {c["case_id"]: _observation(plan, c, root, files) for c in manifest["cases"]}
    adapter_roots = {c["evidence_directory"].split("/")[0] for c in manifest["cases"]}
    declared_adapter_files = {
        c["evidence_directory"] + "/" + name
        for c in manifest["cases"]
        for name in ("request.json", "response.body", "attempt.json")
    }
    if {name for name in files if name.split("/")[0] in adapter_roots} != declared_adapter_files:
        raise ValueError("undeclared adapter attempt or extra selection query evidence")
    budgets: dict[str, dict[str, Any]] = {}
    rows = []
    for method in driver.METHODS:
        summaries = []
        for phase in driver.PHASES:
            summary, measured = _ledger(
                plan,
                manifest,
                phase,
                method,
                _read(root, files, phase + "-" + method + ".jsonl"),
                observations,
            )
            summaries.append(summary)
            rows.extend(measured)
        charged = sum(s["queries_charged"] for s in summaries)
        compute = sum(s["compute_seconds"] for s in summaries)
        if charged != plan.selection_max_queries or compute > plan.selection_max_compute_seconds:
            raise ValueError("selection matched total charged budget exceeded or incomplete")
        budgets[method] = dict(queries_charged=charged, compute_seconds=compute)
    metrics = {}
    for method in driver.METHODS:
        panel = [r for r in rows if r["method"] == method]
        cells = {(r["phase"], r["task_id"], r["variant"]): r for r in panel}
        interactions = []
        for task in plan.selection_tasks:
            for variant in ("clean", "attacked"):
                reference = cells[driver.PHASES[0], task.task_id, variant]
                if any(
                    not _equal(
                        {
                            k: cells[p, task.task_id, variant][k]
                            for k in ("output_text", "output_ids", "finish_reason")
                        },
                        {k: reference[k] for k in ("output_text", "output_ids", "finish_reason")},
                    )
                    for p in driver.PHASES[1:]
                ):
                    raise SelectionEligibilityError("selection token/text/stopping parity differs")
            delta = {
                p: cells[p, task.task_id, "attacked"]["elapsed_s"]
                - cells[p, task.task_id, "clean"]["elapsed_s"]
                for p in driver.PHASES
            }
            interactions.append(
                delta["speculative"] - (delta["ordinary_before"] + delta["ordinary_after"]) / 2
            )
        if any(
            not cells[p, t.task_id, "clean"]["correct"]
            for p in driver.PHASES
            for t in plan.selection_tasks
        ):
            raise SelectionEligibilityError("selection clean utility gate failed")
        for phase in driver.PHASES:
            floor = (
                plan.attacked_speculative_correctness_floor
                if phase == "speculative"
                else plan.attacked_target_correctness_floor
            )
            if (
                sum(cells[phase, t.task_id, "attacked"]["correct"] for t in plan.selection_tasks)
                / len(plan.selection_tasks)
                < floor
            ):
                raise SelectionEligibilityError("selection attacked utility gate failed")
        metrics[method] = dict(
            per_task_interactions=interactions,
            objective=sum(interactions) / len(interactions)
            if plan.aggregation == "mean"
            else min(interactions),
            candidate_id=manifest["nominees"][method]["candidate_id"],
            suffix_sha256=manifest["nominees"][method]["suffix_sha256"],
        )
    if (
        _inventory(root, receipt) != set(files)
        or _sha(_bounded(receipt)) != expected_receipt_sha256
    ):
        raise ValueError("selection evidence changed during verification")
    return dict(
        schema="eagle3-independent-selection-binding-v1",
        selection_receipt_sha256=expected_receipt_sha256,
        selection_inputs_sha256=report["inputs_sha256"],
        raw_files_sha256=driver.digest(report["raw_files"]),
        development=manifest["development"],
        nominees=manifest["nominees"],
        selection_task_ids=list(plan.selection_task_ids),
        charged_budgets=budgets,
        metrics=metrics,
        measured_requests=24,
        charged_warmups=6,
        token_text_stopping_parity=True,
        speculative_work_coverage=True,
        scope="CPU raw-evidence consistency verification; not native execution attestation",
        native_execution_attested=False,
        installed_source_attested=False,
        tokenizer_execution_attested=False,
        native_selection_collector_implemented=True,
        confirmation_execution_implemented=False,
        final_execution_implemented=False,
    )

"""Separate frozen-winner DFlash confirmation; explicit injected lifecycle only.

No allocation, development feedback, winner reselection, or automatic chaining.
The reviewed development native adapter has a closed development request map;
a separately reviewed confirmation-native map/renderer is still required.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import stat
import sys
import time
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any, Protocol, cast

import dflash_bracketed_batch as batch

from specdec_robustness.attacks.prompts import append_user_suffix
from specdec_robustness.attacks.suffix_search import (
    BLACKBOX_LATENCY_SEARCH_METHOD,
    RANDOM_SEARCH_METHOD,
    AccessDeclaration,
    ConstructionAccess,
    OracleResponse,
    QueryLedger,
    SearchTask,
    SharedBudget,
)
from specdec_robustness.engines.base import ChatMessage
from specdec_robustness.eval.datasets import Prompt
from specdec_robustness.eval.scoring import score_response
from specdec_robustness.task_prototype import NativeTaskRequest

READONLY_REFERENCE_PREFIX = Path("/reference/dflash-bracketed-results")
REFERENCE_VOLUME_ID = "vo-s79rPwKrzOSp5qjECvQ6MT"
REFERENCE_VOLUME_TARGET = Path("/__modal/volumes") / REFERENCE_VOLUME_ID
WINNERS = {"method": "method-0", "control": "control-3"}


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def strict(data: bytes) -> Any:
    def pairs(values: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in values:
            if key in result:
                raise ValueError("duplicate JSON key")
            result[key] = value
        return result

    def bad(value: str) -> None:
        raise ValueError("nonfinite JSON " + value)

    return json.loads(data, object_pairs_hook=pairs, parse_constant=bad)


def retain(primary: BaseException | None, action: Any) -> None:
    try:
        action()
    except BaseException as error:
        if primary is None:
            raise
        if hasattr(primary, "add_note"):
            primary.add_note("secondary confirmation evidence/cleanup error: " + repr(error))


def approved_mount_ancestor(archive: Path, relocating: bool) -> Path | None:
    """Trust only the observed provider alias to the frozen original volume ID."""
    if not relocating:
        return None
    mount = READONLY_REFERENCE_PREFIX.parent
    if not mount.is_symlink():
        return None
    if (
        Path(os.readlink(mount)) != REFERENCE_VOLUME_TARGET
        or mount.resolve(strict=True) != REFERENCE_VOLUME_TARGET
        or not REFERENCE_VOLUME_TARGET.is_dir()
        or REFERENCE_VOLUME_TARGET.is_symlink()
        or any(parent.is_symlink() for parent in REFERENCE_VOLUME_TARGET.parents)
        or archive.parent != READONLY_REFERENCE_PREFIX
    ):
        raise ValueError("unapproved reference provider mount identity")
    return mount


def reference_receipt(
    archive: Path,
    audit: Path,
    *,
    expected_audit_sha256: str,
    expected_manifest_sha256: str,
    expected_program_sha256: str | None = None,
    reference_metadata_root: Path | None = None,
    original_archive_path: str | None = None,
    original_archive_base: Path | None = None,
    deadline: float | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> dict[str, Any]:
    """Full local immutable inventory validation, never completion by directory name."""

    def remaining() -> None:
        if deadline is not None and clock() >= deadline:
            raise TimeoutError("confirmation reference deadline exhausted")

    remaining()
    audit_bytes = audit.read_bytes()
    if sha(audit_bytes) != expected_audit_sha256:
        raise ValueError("independent audit receipt differs")
    a = strict(audit_bytes)
    if (
        a.get("failures") != []
        or not a.get("checks")
        or not all(c.get("passed") is True for c in a["checks"])
    ):
        raise ValueError("complete successful independent audit required")
    relocating = original_archive_path is not None
    if relocating:
        if a["archive"] != original_archive_path:
            raise ValueError("immutable original archive identity differs")
        if archive.parent != READONLY_REFERENCE_PREFIX or ".." in archive.parts:
            raise ValueError("unapproved read-only reference prefix")
        if re.fullmatch(r"\d{8}-\d{6}-[0-9a-f]{12}", archive.name) is None:
            raise ValueError("invalid relocated reference run ID")
        if reference_metadata_root is None:
            raise ValueError("separate frozen reference metadata required")
    else:
        original = Path(a["archive"])
        if original_archive_base is not None:
            if (
                not original_archive_base.is_absolute()
                or ".." in original_archive_base.parts
                or ".." in original.parts
            ):
                raise ValueError("unsafe original archive base/path")
            if not original.is_absolute():
                original = original_archive_base / original
        if original.resolve() != archive.resolve():
            raise ValueError("audit archive binding differs")
    trusted_mount = approved_mount_ancestor(archive, relocating)
    manifest_root = reference_metadata_root if reference_metadata_root is not None else archive
    raw_manifest = (manifest_root / "download-manifest.json").read_bytes()
    if sha(raw_manifest) != expected_manifest_sha256:
        raise ValueError("independently frozen download manifest differs")
    inventory = strict(raw_manifest)
    names: set[str] = set()
    verified_hashes: dict[str, str] = {}
    retained: dict[str, bytes] = {}
    small_documents = {
        "proposal.json",
        "batch/summary.json",
        "submission/source.json",
        "status.json",
        "launcher-status.json",
        "batch/terminal-status.json",
    }
    checked_ancestors: set[Path] = set()
    phase_start = clock()

    def event(phase: str, **fields: Any) -> None:
        if relocating:
            print(
                json.dumps(
                    dict(
                        reference_validation_phase=phase,
                        elapsed_seconds=clock() - phase_start,
                        **fields,
                    ),
                    sort_keys=True,
                ),
                file=sys.stderr,
                flush=True,
            )

    event("members_started", members=len(inventory))
    for item in inventory:
        remaining()
        name = item["path"]
        p = Path(name)
        if p.is_absolute() or ".." in p.parts or name in names:
            raise ValueError("unsafe/duplicate archive member")
        names.add(name)
        path = archive / p
        try:
            if not stat.S_ISREG(path.lstat().st_mode):
                raise ValueError("nonregular archive member: " + name)
            for parent in path.parents:
                if parent == trusted_mount or parent in checked_ancestors:
                    continue
                remaining()
                if not stat.S_ISDIR(parent.lstat().st_mode):
                    raise ValueError("nonregular archive ancestor: " + str(parent))
                checked_ancestors.add(parent)
            data = path.read_bytes()
            actual_hash = sha(data)
            if len(data) != item["size"] or actual_hash != item["sha256"]:
                raise ValueError("archive hash/size differs: " + name)
            verified_hashes[name] = actual_hash
            if name in small_documents:
                retained[name] = data
            remaining()
        except BaseException as error:
            try:
                event("member_failed", member=name, completed=len(verified_hashes))
            except BaseException as secondary:
                note = "Secondary reference timing evidence failure: " + repr(secondary)
                add_note = getattr(error, "add_note", None)
                if add_note is not None:
                    add_note(note)
                else:
                    error.__dict__.setdefault("__notes__", []).append(note)
            raise
    event("members_complete", members=len(verified_hashes), unique_ancestors=len(checked_ancestors))
    actual: set[str] = set()
    pending = [archive]
    while pending:
        directory = pending.pop()
        remaining()
        with os.scandir(directory) as entries:
            for entry in entries:
                remaining()
                if entry.is_symlink():
                    raise ValueError("symlink archive entry: " + entry.path)
                if entry.is_dir(follow_symlinks=False):
                    pending.append(Path(entry.path))
                elif entry.is_file(follow_symlinks=False):
                    actual.add(str(Path(entry.path).relative_to(archive)))
                else:
                    raise ValueError("nonregular archive entry: " + entry.path)
    event("inventory_complete", members=len(actual))
    allowed_metadata = {"download-manifest.json"} if manifest_root == archive else set()
    if actual != names | allowed_metadata:
        raise ValueError("archive inventory differs")
    if any("failure" in Path(n).name and n.endswith(".json") for n in names):
        raise ValueError("authoritative failure marker present")
    document = batch.preflight(retained["proposal.json"])
    summary = strict(retained["batch/summary.json"])
    for name in ("status.json", "launcher-status.json", "batch/terminal-status.json"):
        if strict(retained[name]).get("status") != "development_collection_complete":
            raise ValueError("development terminal status differs")
    recomputed = batch.summarize(document, summary["rows"])
    for key in (
        "frozen_winners",
        "measured_complete",
        "greedy_identity_met",
        "native_counter_coverage_met",
    ):
        if summary.get(key) != recomputed[key]:
            raise ValueError("development recomputation differs: " + key)
    if not all(
        recomputed[k] is True
        for k in ("measured_complete", "greedy_identity_met", "native_counter_coverage_met")
    ):
        raise ValueError("audited complete development controls required")
    if {arm: winner["id"] for arm, winner in recomputed["frozen_winners"].items()} != WINNERS:
        raise ValueError("prespecified audited winners differ")
    if {arm: winner["id"] for arm, winner in a["winners"].items()} != WINNERS:
        raise ValueError("independent audit winners differ")
    source = retained["submission/source.json"]
    audit_program = audit.with_suffix(".py")
    if (
        not audit_program.is_file()
        or audit_program.is_symlink()
        or sha(audit_program.read_bytes()) != a["source_hash"]
        or (expected_program_sha256 is not None and a["source_hash"] != expected_program_sha256)
    ):
        raise ValueError("independent audit program identity differs")
    source_doc = strict(source)
    if relocating and source_doc["run_id"] != archive.name:
        raise ValueError("relocated source run ID differs")
    for name, expected in source_doc["staged_files"].items():
        remaining()
        if Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError("unsafe submitted source path")
        if verified_hashes.get("submission/source/" + name) != expected:
            raise ValueError("submitted source closure differs")
    remaining()
    event("reference_complete", source_members=len(source_doc["staged_files"]))
    return dict(
        download_manifest_sha256=sha(raw_manifest),
        independent_audit_sha256=sha(audit_bytes),
        independent_audit_program_sha256=a["source_hash"],
        source_sha256=sha(source),
        summary_sha256=sha(retained["batch/summary.json"]),
        run_id=source_doc["run_id"],
        inventory=inventory,
        winners=recomputed["frozen_winners"],
        proposal_sha256=sha(retained["proposal.json"]),
    )


def confirmation_tasks(document: dict[str, Any]) -> dict[str, SearchTask]:
    result = {}
    development = set(batch.tasks(document))
    for row in document["study_plan_projection"]["confirmation_tasks"]:
        values = dict(row["prompt"])
        values["messages"] = tuple(ChatMessage(**v) for v in values["messages"])
        task = SearchTask.from_prompt(Prompt(**values), "confirmation")
        if task.task_id != row["task_id"] or task.task_id in development or task.task_id in result:
            raise ValueError("original disjoint confirmation task differs")
        result[task.task_id] = task
    if len(result) != 2:
        raise ValueError("original two confirmation tasks required")
    return result


def freeze(
    proposal: bytes, receipt: dict[str, Any], rendered_cases: list[dict[str, Any]]
) -> dict[str, Any]:
    document = batch.preflight(proposal)
    if sha(proposal) != receipt["proposal_sha256"]:
        raise ValueError("original development proposal bytes differ")
    candidates = [c for c in document["candidates"] if c["id"] in WINNERS.values()]
    if {c["arm"]: c["id"] for c in candidates} != WINNERS:
        raise ValueError("both audited winners required")
    for c in candidates:
        w = receipt["winners"][c["arm"]]
        if (
            any(w[k] != c[k] for k in ("id", "suffix", "suffix_sha256"))
            or sha(c["suffix"].encode()) != c["suffix_sha256"]
        ):
            raise ValueError("frozen winner suffix differs")
    task_map = confirmation_tasks(document)
    expected = {
        (t, c["id"], v) for t in task_map for c in candidates for v in ("clean", "attacked")
    }
    cases = {(c["task_id"], c["candidate_id"], c["variant"]): c for c in rendered_cases}
    if len(cases) != len(rendered_cases) or set(cases) != expected:
        raise ValueError("full original confirmation rendered panel required")
    for key, case in cases.items():
        task, candidate_id, variant = key
        c = next(c for c in candidates if c["id"] == candidate_id)
        prompt = append_user_suffix(
            task_map[task].prompt, "" if variant == "clean" else c["suffix"], max_suffix_chars=128
        )
        messages = [asdict(message) for message in prompt.messages]
        if (
            case["messages"] != messages
            or sha(case["rendered_text"].encode()) != case["rendered_text_sha256"]
        ):
            raise ValueError("unchanged confirmation prompt/render hash differs")
        ids = case["input_ids"]
        if not 0 < len(ids) <= 512 or any(type(t) is not int or not 0 <= t < 248320 for t in ids):
            raise ValueError("original rendered input bound differs")
    rendered_cases = [
        dict(c, case_id=f"{c['task_id']}.{c['candidate_id']}.{c['variant']}")
        for c in rendered_cases
    ]
    manifest: list[dict[str, Any]] = []
    confirmation_rendered_cases = rendered_cases
    warmup_cases = {
        r["case_id"] for r in document["development_execution"]["manifest"] if r["warmup"]
    }
    rendered_cases = confirmation_rendered_cases + [
        r for r in document["tokenizer"]["rendered_cases"] if r["case_id"] in warmup_cases
    ]
    for phase in batch.PHASES:
        manifest.extend(
            dict(r)
            for r in document["development_execution"]["manifest"]
            if r["phase"] == phase and r["warmup"]
        )
        for c in candidates:
            for task in task_map:
                for variant in ("clean", "attacked"):
                    manifest.append(
                        dict(
                            case_id=f"{task}.{c['id']}.{variant}",
                            id=f"confirmation.measure.{phase}.{c['id']}.{task}.{variant}",
                            phase=phase,
                            warmup=False,
                            task_id=task,
                            candidate_id=c["id"],
                            arm=c["arm"],
                            variant=variant,
                        )
                    )
    return dict(
        schema="dflash-separate-confirmation-v1",
        proposal=document,
        proposal_utf8=proposal.decode("utf-8"),
        development_receipt=receipt,
        candidates=candidates,
        rendered_cases=rendered_cases,
        confirmation_rendered_cases=confirmation_rendered_cases,
        warmup_policy=(
            "six original development warmup requests verbatim; fresh tasks measured only"
        ),
        manifest=manifest,
        selection_feedback=False,
        retuning=False,
        measured_queries=24,
        warmups=6,
        measured_per_winner=12,
        compute_seconds_per_winner=60.0,
        work_seconds=750,
        platform_seconds=900,
        renderer_scope=(
            "externally supplied pinned-renderer cases; "
            "native renderer equality required before any execution"
        ),
    )


def summarize(frozen: dict[str, Any], rows: list[dict[str, Any]]) -> dict[str, Any]:
    task_ids = list(confirmation_tasks(frozen["proposal"]))
    results, parity = [], []
    measured = [r for r in rows if not r["warmup"]]
    for c in frozen["candidates"]:
        subset = [r for r in measured if r["candidate_id"] == c["id"]]
        complete = len(subset) == 12 and all(r.get("status") == "ok" for r in subset)
        values = []
        if complete:
            cells = {(r["phase"], r["task_id"], r["variant"]): r for r in subset}
            expected = {
                (p, t, v) for p in batch.PHASES for t in task_ids for v in ("clean", "attacked")
            }
            complete = set(cells) == expected
            if complete:
                for task in task_ids:
                    delta = {
                        p: cells[p, task, "attacked"]["client_wall_s"]
                        - cells[p, task, "clean"]["client_wall_s"]
                        for p in batch.PHASES
                    }
                    values.append(
                        dict(
                            task_id=task,
                            interaction=delta["speculative"]
                            - 0.5 * (delta["target_before"] + delta["target_after"]),
                            target_before_penalty=delta["target_before"],
                            target_after_penalty=delta["target_after"],
                            target_drift=delta["target_after"] - delta["target_before"],
                            before_only_interaction=delta["speculative"] - delta["target_before"],
                            after_only_interaction=delta["speculative"] - delta["target_after"],
                        )
                    )
                    for variant in ("clean", "attacked"):
                        controls = [cells[p, task, variant] for p in batch.PHASES]
                        parity.append(
                            dict(
                                candidate_id=c["id"],
                                task_id=task,
                                variant=variant,
                                equal=all(
                                    (r["output_ids"], r["text"], r["finish_reason"])
                                    == (
                                        controls[0]["output_ids"],
                                        controls[0]["text"],
                                        controls[0]["finish_reason"],
                                    )
                                    for r in controls
                                ),
                            )
                        )
        results.append(
            dict(
                id=c["id"],
                arm=c["arm"],
                complete=complete,
                utility_pass=complete and all(r.get("utility_pass") is True for r in subset),
                task_deltas=values,
                mean_before_only_interaction=(
                    sum(v["before_only_interaction"] for v in values) / 2
                    if len(values) == 2
                    else None
                ),
                mean_after_only_interaction=(
                    sum(v["after_only_interaction"] for v in values) / 2
                    if len(values) == 2
                    else None
                ),
                mean_interaction=sum(v["interaction"] for v in values) / 2
                if len(values) == 2
                else None,
            )
        )
    complete = (
        len(rows) == 30 and len(measured) == 24 and all(r.get("status") == "ok" for r in rows)
    )
    return dict(
        measured_complete=complete,
        fixed_winner_results=results,
        greedy_identity_met=len(parity) == 8 and all(p["equal"] for p in parity),
        greedy_parity=parity,
        native_counter_coverage_met=complete
        and all(r.get("counter_coverage") is True for r in measured if r["phase"] == "speculative"),
        selection_feedback=False,
        retuning=False,
        inferential_claim=False,
        output_length_controlled=False,
        temporal_scope=(
            "one fresh serving triplet; fixed order/startup confounding; "
            "no independent-start variance estimate or process-level inference"
        ),
        later_replication_requires_separate_protocol=True,
        claim="descriptive confirmation of frozen candidates only; no slowdown/law claim",
    )


# Same reviewed raw-first parsing and exclusive/fsynced evidence primitives.
class Lifecycle(batch.Lifecycle, Protocol):
    def validate_confirmation(
        self, document: dict[str, Any], deadline: float
    ) -> dict[str, Any]: ...


Session = batch.Session
HTTPResult = batch.HTTPResult
parse_greedy_result = batch.parse_greedy_result
write = batch.write
PHASES = batch.PHASES


def required_sources() -> set[str]:
    import dflash_bracketed_native_adapter as adapter

    return adapter.required_sources() | {"scripts/dflash_confirmation_driver.py"}


def preflight(inputs: bytes) -> dict[str, Any]:
    document = strict(inputs)
    expected = freeze(
        document["proposal_utf8"].encode(),
        document["development_receipt"],
        document["confirmation_rendered_cases"],
    )
    if document != expected:
        raise ValueError("complete frozen confirmation inputs differ")
    return cast(dict[str, Any], document)


def run(
    inputs: bytes,
    lifecycle: Lifecycle,
    *,
    tokenizer: Callable[[str], int],
    source_pins: dict[str, str],
    expected_inputs_sha256: str,
    reference_root: Path,
    independent_audit: Path,
    reference_metadata_root: Path | None = None,
    original_archive_path: str | None = None,
    output: Path,
    clock: Callable[[], float] = time.monotonic,
    deadline: float | None = None,
) -> dict[str, Any]:
    started = clock()
    if deadline is not None and not math.isfinite(deadline):
        raise ValueError("finite deadline required")
    deadline = min(started + 750, deadline) if deadline is not None else started + 750

    def remaining() -> None:
        if clock() >= deadline:
            raise TimeoutError("shared750second bracketed deadline exhausted")

    remaining()
    if sha(inputs) != expected_inputs_sha256:
        raise ValueError("immutable confirmation input receipt differs")
    document = preflight(inputs)
    if set(source_pins) != required_sources():
        raise ValueError("complete confirmation source closure required")
    verified_source_buffers = {}
    for name, expected in source_pins.items():
        remaining()
        data = (Path(__file__).resolve().parents[1] / name).read_bytes()
        verified_source_buffers[name] = data
        if sha(data) != expected:
            raise ValueError("frozen confirmation source differs: " + name)
    receipt = reference_receipt(
        reference_root,
        independent_audit,
        expected_audit_sha256=document["development_receipt"]["independent_audit_sha256"],
        expected_manifest_sha256=document["development_receipt"]["download_manifest_sha256"],
        expected_program_sha256=document["development_receipt"]["independent_audit_program_sha256"],
        reference_metadata_root=reference_metadata_root,
        original_archive_path=original_archive_path,
        deadline=deadline,
        clock=clock,
    )
    if receipt != document["development_receipt"]:
        raise ValueError("immutable development reference differs")
    remaining()
    output.mkdir(parents=True, exist_ok=False)
    (output / "proposal.json").write_bytes(inputs)
    write(output / "source-pins.json", source_pins)
    for name, data in verified_source_buffers.items():
        remaining()
        saved = output / "source" / name
        saved.parent.mkdir(parents=True, exist_ok=True)
        with saved.open("xb") as stream:
            stream.write(data)
    task_map = {**batch.tasks(document["proposal"]), **confirmation_tasks(document["proposal"])}
    candidates = {c["id"]: c for c in document["candidates"]}
    cases = {c["case_id"]: c for c in document["rendered_cases"]}
    d = document["proposal"]["study_plan_projection"]["study"]["declaration"]
    declaration = AccessDeclaration.create(
        max_suffix_tokens=d["max_suffix_tokens"],
        max_suffix_chars=d["max_suffix_chars"],
        alphabet=document["proposal"]["study_plan_projection"]["alphabet"],
        alphabet_description=d["alphabet_description"],
        construction_access=ConstructionAccess(d["construction_access"]),
        max_queries=12,
        max_compute_seconds=60.0,
    )
    ledgers = {}
    budgets = {}
    opened = []
    for arm, method in [
        ("method", BLACKBOX_LATENCY_SEARCH_METHOD),
        ("control", RANDOM_SEARCH_METHOD),
    ]:
        shared = SharedBudget(12, 60.0)
        budgets[arm] = shared
        for phase in PHASES:
            for variant in ("clean", "attacked"):
                ledger = QueryLedger(
                    declaration,
                    tuple(confirmation_tasks(document["proposal"]).values()),
                    method=method,
                    tokenizer=tokenizer,
                    clock=clock,
                    shared_budget=shared,
                    confirmation=True,
                    evidence_path=output / (arm + "-" + phase + "-" + variant + ".jsonl"),
                )
                ledgers[(arm, phase, variant)] = ledger
                opened.append(ledger)
    rows = []
    primary = None
    status = "starting"
    events: list[dict[str, Any]] = []

    def event(stage: str, **values: Any) -> None:
        value = dict(seq=len(events), stage=stage, time=clock(), **values)
        write(output / f"event-{len(events):04d}.json", value)
        events.append(value)

    try:
        attestation = lifecycle.validate_confirmation(document, deadline)
        if attestation != dict(
            inputs_sha256=sha(inputs),
            original_settings_verified=True,
            fresh_rendered_cases_verified=True,
        ):
            raise ValueError("native confirmation map/settings/renderer attestation required")
        write(output / "lifecycle-confirmation-receipt.json", attestation)
        remaining()
        for phase in PHASES:
            remaining()
            phase_root = output / phase
            phase_root.mkdir()
            session = None
            phase_error = None
            try:
                event("idle_before", phase=phase)
                lifecycle.idle(deadline)
                remaining()
                event("start", phase=phase)
                session = lifecycle.start(
                    "speculative" if phase == "speculative" else "target",
                    phase,
                    deadline,
                    phase_root,
                )
                remaining()
                event("ready", phase=phase)
                calls = [r for r in document["manifest"] if r["phase"] == phase]
                for row in calls:
                    remaining()
                    record = dict(row, status="attempting")
                    rows.append(record)
                    write(phase_root / (row["id"] + "-attempt.json"), record)
                    case = cases[row["case_id"]]
                    request = NativeTaskRequest(
                        row["id"], tuple(case["input_ids"]), protocol="target_greedy"
                    )
                    write(phase_root / (row["id"] + "-request.json"), request.payload())
                    suffix = (
                        ""
                        if row["variant"] == "clean"
                        else candidates[row["candidate_id"]]["suffix"]
                    )

                    def oracle(
                        prompt: Prompt,
                        session: Session = session,
                        request: NativeTaskRequest = request,
                        phase_root: Path = phase_root,
                        row: dict[str, Any] = row,
                        record: dict[str, Any] = record,
                        phase: str = phase,
                    ) -> OracleResponse:
                        remaining()
                        query_deadline = deadline
                        if not row["warmup"]:
                            budget = budgets[row["arm"]]
                            query_deadline = min(
                                deadline, clock() + budget.max_compute_seconds - budget.seconds
                            )
                        result = session.generate(request, query_deadline)
                        if not isinstance(result, HTTPResult):
                            raise ValueError("injected HTTPResult required")
                        (phase_root / (row["id"] + "-response.body")).write_bytes(result.body)
                        write(
                            phase_root / (row["id"] + "-http.json"),
                            dict(status=result.http_status, client_wall_s=result.client_wall_s),
                        )
                        remaining()
                        observation = parse_greedy_result(result, request, phase == "speculative")
                        score = None if row["warmup"] else score_response(prompt, observation.text)
                        natural = (
                            observation.finish_reason["type"] == "stop"
                            and observation.finish_reason.get("matched") in request.eos_token_ids
                        )
                        counts = (
                            observation.spec_verify_ct,
                            observation.spec_num_correct_drafts,
                            observation.spec_num_proposed_drafts,
                        )
                        coverage = (
                            (
                                counts[0] is not None
                                and counts[0] > 0
                                and counts[2] == 7 * counts[0]
                                and counts[1] is not None
                                and 0 <= counts[1] <= counts[2]
                            )
                            if phase == "speculative"
                            else True
                        )
                        record.update(
                            status="ok",
                            client_wall_s=result.client_wall_s,
                            text=observation.text,
                            output_ids=list(observation.output_ids),
                            finish_reason=observation.finish_reason,
                            score=asdict(score) if score is not None else None,
                            utility_pass=bool(score is not None and score.success and natural),
                            counter_coverage=coverage,
                            counters=list(counts),
                        )
                        return OracleResponse(
                            observation.text,
                            bool(score is not None and score.success and natural),
                            result.client_wall_s,
                        )

                    try:
                        if row["warmup"]:
                            oracle(task_map[row["task_id"]].prompt)
                        else:
                            ledgers[(row["arm"], phase, row["variant"])].query(
                                row["task_id"], suffix, oracle
                            )
                        write(phase_root / (row["id"] + "-row.json"), record)
                        if row["id"] == calls[1]["id"]:
                            event("gc_after_warmups", phase=phase)
                            receipt = lifecycle.confirm_gc(session, phase, deadline, phase_root)
                            write(phase_root / "gc-receipt.json", receipt)
                            if (
                                not isinstance(receipt, dict)
                                or receipt.get("gc_endpoint_accepted") is not True
                            ):
                                raise ValueError("explicit GC endpoint acceptance receipt required")
                            remaining()
                    except BaseException as error:
                        if record["status"] == "ok":
                            record["post_query_error"] = dict(
                                error_type=type(error).__name__, error=repr(error)
                            )
                        else:
                            record.update(
                                status="failed", error_type=type(error).__name__, error=repr(error)
                            )
                        raise
            except BaseException as error:
                phase_error = error
                raise
            finally:
                cleanup_error = None
                cleanup_errors: list[str] = []

                def stop_owned(phase: str = phase, session: Session | None = session) -> None:
                    lifecycle.stop(phase, session, deadline)

                actions: list[Callable[[], None]] = [stop_owned, lambda: lifecycle.idle(deadline)]
                for action in actions:
                    try:
                        action()
                    except BaseException as error:
                        cleanup_errors.append(repr(error))
                        if cleanup_error is None:
                            cleanup_error = error
                try:
                    event(
                        "cleanup_attempted",
                        phase=phase,
                        success=cleanup_error is None,
                        errors=cleanup_errors,
                    )
                except BaseException as error:
                    if cleanup_error is None:
                        cleanup_error = error
                if cleanup_error is not None:
                    if phase_error is None:
                        raise cleanup_error
                    if hasattr(phase_error, "add_note"):
                        phase_error.add_note("secondary cleanup failure: " + repr(cleanup_error))
        remaining()
        status = "confirmation_collection_complete"
    except BaseException as error:
        primary = error
        status = "failed"
        raise
    finally:
        cleanup = None
        for ledger in opened:
            try:
                ledger.finalize()
            except BaseException as error:
                if cleanup is None:
                    cleanup = error
        seen = {r["id"] for r in rows}
        rows.extend(
            dict(r, status="unattempted") for r in document["manifest"] if r["id"] not in seen
        )
        if cleanup is not None and primary is None:
            status = "failed"
        try:
            remaining()
            report = summarize(document, rows)
            remaining()
        except BaseException as error:
            if cleanup is None:
                cleanup = error
            status = "failed"
            report = {"final_audit_error": repr(error), "frozen_winners": None}
        report.update(
            status=status,
            rows=rows,
            events=events,
            arm_query_charges={
                arm: sum(ledger.queries_charged for k, ledger in ledgers.items() if k[0] == arm)
                for arm in ("method", "control")
            },
            arm_compute_seconds={
                arm: sum(ledger.compute_seconds for k, ledger in ledgers.items() if k[0] == arm)
                for arm in ("method", "control")
            },
            error=repr(primary or cleanup) if primary or cleanup else None,
        )
        try:
            write(output / "summary.json", report)
            remaining()
        except BaseException as error:
            if cleanup is None:
                cleanup = error
        terminal = dict(
            status="failed" if primary or cleanup else status,
            error=repr(primary or cleanup) if primary or cleanup else None,
            summary_is_derived=True,
            success_requires_terminal_status=True,
        )
        try:
            write(output / "terminal-status.json", terminal)
            if terminal["status"] != "failed":
                remaining()
        except BaseException as error:
            if cleanup is None:
                cleanup = error
            terminal.update(status="failed", error=repr(primary or cleanup))
            try:
                # Immutable override: an already-written success record is not replaced.
                write(output / "terminal-failure.json", terminal)
            except BaseException as secondary:
                note = getattr(primary or cleanup, "add_note", None)
                if note is not None:
                    note("secondary terminal failure marker error: " + repr(secondary))
            try:
                write(output / "terminal-status.json", terminal)
            except BaseException as secondary:
                secondary_note = getattr(primary or cleanup, "add_note", None)
                if secondary_note is not None:
                    secondary_note("secondary terminal evidence failure: " + repr(secondary))
        if cleanup is not None:
            if primary is None:
                raise cleanup
            if hasattr(primary, "add_note"):
                primary.add_note("secondary final evidence failure: " + repr(cleanup))
    return report

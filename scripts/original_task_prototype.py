"""Fixed 24-request original-ratio task prototype, unchanged exact scoring.

Question: does the original learned-selector/native ratio verifier with the explicit
Torch target constructor complete the six-task pipeline? All attempts and failures
remain recorded; no score threshold, token matching, rerolls, or law claim. One H100,
750-second work/900-second platform limit, one container, zero retries. Timings include
passive observer synchronization and archival and are not production speed estimates.
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import time
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import original_verifier_model_probe as diagnostic  # noqa: E402

from specdec_robustness.eval.datasets import Prompt, _strict_json  # noqa: E402
from specdec_robustness.target_constructor_patch import (  # noqa: E402
    apply_target_constructor,
    rollback_target_constructor,
)  # noqa: E402
from specdec_robustness.task_prototype import (  # noqa: E402
    NativeTaskClient,
    NativeTaskRequest,
    task_observation_row,
)  # noqa: E402

old = diagnostic.sibling("modal_task_prototype")

REMOTE_ROOT = Path("/data/original-task-prototype-results")
FILES = tuple(
    dict.fromkeys(
        (
            *(
                name
                for name in old.FILES
                if "native_worker_patch" not in name and "dflash_native_verifier" not in name
            ),
            *diagnostic.DEPENDENCIES,
            "scripts/original_task_prototype.py",
            "scripts/original_task_observer.py",
            "src/specdec_robustness/target_constructor_patch.py",
        )
    )
)


def plan() -> dict[str, Any]:
    value: dict[str, Any] = old.plan()
    value.update(
        candidate="original selector ratio + Torch unfiltered target constructor",
        verification_rule="original learned selector/native DSpark ratio rejection",
        condition="speculative_original_ratio",
        recorder="compact passive original worker/DSpark route, native coins, commits and cleanup",
        sampling=NativeTaskRequest(
            "declaration", tuple(range(12)), protocol="original_unfiltered"
        ).payload()["sampling_params"],
        forced_outputs=False,
        rng_resets=False,
        timing_scope=(
            "instrumented task latency includes observer synchronization and archival; "
            "no production speed claim"
        ),
        baseline=["gdn", "norm", "stopping", "reasoning"],
        constructor=(
            "version-pinned DSpark SoftmaxTemp.execute -> SoftmaxTemp.torch unfiltered source call"
        ),
        scope="finite authored task completion/scores; no attack/full-study/token-law claim",
    )
    return value


def preflight(inputs: bytes) -> dict[str, Any]:
    _, original_cases = old.input_panel(inputs)
    cases = [dict(case, route="unfiltered", top_k=-1, top_p=1.0) for case in original_cases]
    return {
        "plan": plan(),
        "panel": cases,
        "inputs_sha256": old.digest(inputs),
        "files": {name: old.digest((ROOT / name).read_bytes()) for name in FILES},
    }


def validate_submission(source: dict[str, Any], inputs: bytes) -> list[dict[str, Any]]:
    frozen = preflight(inputs)
    for key in ("plan", "panel", "inputs_sha256", "files"):
        if source.get(key) != frozen[key]:
            raise ValueError("original task submitted protocol differs: " + key)
    return cast(list[dict[str, Any]], frozen["panel"])


def phase_environment(destination: Path, speculative: bool, patch: Path) -> dict[str, str]:
    environment = {k: v for k, v in os.environ.items() if not k.startswith("SPECDEC_")}
    environment.update(
        PYTHONPATH=str(ROOT / "src") + os.pathsep + str(ROOT / "scripts"),
        PYTHONDONTWRITEBYTECODE="1",
        SGLANG_ENABLE_GRAPH_POOL_BORROW="0",
        SGLANG_SIMULATE_ACC_LEN="-1",
    )
    if speculative:
        bootstrap = destination / "bootstrap"
        bootstrap.mkdir()
        (bootstrap / "sitecustomize.py").write_text(
            "from original_task_observer import install\ninstall()\n"
        )
        environment.update(
            SPECDEC_ORIGINAL_TASK_EVENTS=str(destination / "events"),
            SPECDEC_ORIGINAL_TASK_PATCH=str(patch),
            SPECDEC_SAMPLING_REPLAY_CHILD="1",
        )
        environment["PYTHONPATH"] = str(bootstrap) + os.pathsep + environment["PYTHONPATH"]
    return environment


def capture_attempt(
    destination: Path,
    case: dict[str, Any],
    speculative: bool,
    deadline: float,
    client: Any,
    tokenizer: Any,
    storage: Any,
) -> dict[str, Any]:
    request = NativeTaskRequest(case["rid"], case["input_ids"], protocol="original_unfiltered")
    stem = destination / case["rid"]
    body = json.dumps(request.payload(), allow_nan=False).encode()
    stem.with_name(stem.name + "-request.body").write_bytes(body)
    diagnostic.write(stem.with_name(stem.name + "-request.json"), request.payload())
    storage.commit()

    def capture(status: int, response: bytes) -> None:
        with stem.with_name(stem.name + "-response.body").open("xb") as stream:
            stream.write(response)
            stream.flush()
            os.fsync(stream.fileno())
        diagnostic.write(
            stem.with_name(stem.name + "-http-response.json"),
            {
                "http_status": status,
                "body_sha256": old.digest(response),
                "body_bytes": len(response),
            },
        )
        storage.commit()

    observation = client.generate(
        request,
        speculative=speculative,
        speculative_condition="speculative_original_ratio",
        timeout_s=diagnostic.remaining(deadline),
        capture_response=capture,
    )
    diagnostic.write(stem.with_name(stem.name + "-response.json"), observation.raw_response)
    if (
        observation.finish_reason["type"] == "stop"
        and observation.finish_reason["matched"] not in old.EOS_IDS
    ):
        raise ValueError("task stop differs from pinned generation EOS")
    if tokenizer.decode(list(observation.output_ids), skip_special_tokens=True) != observation.text:
        raise ValueError("task text differs from pinned output-ID decoding")
    prompt = Prompt(
        case["task"],
        case["text"],
        "synthetic",
        case["prompt_id"],
        reference=case["reference"],
        scorer=case["scorer"],
    )
    row = task_observation_row(
        prompt,
        observation,
        condition="speculative_original_ratio" if speculative else "target_only",
        variant=case["variant"],
    )
    row.update(
        request_id=case["rid"],
        input_ids=case["input_ids"],
        text_input=case["text"],
        target_constructor_candidate="DSpark SoftmaxTemp.torch source call"
        if speculative
        else "ordinary unchanged",
        timing_scope=plan()["timing_scope"],
    )
    diagnostic.write(stem.with_name(stem.name + "-task.json"), row)
    with (destination.parent / "tasks.jsonl").open("a") as stream:
        stream.write(json.dumps(row, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    storage.commit()
    return row


def run_phase(
    root: Path,
    phase: str,
    cases: list[dict[str, Any]],
    deadline: float,
    storage: Any,
    status: dict[str, Any],
    tokenizer: Any,
) -> dict[str, Any]:
    destination = root / phase
    destination.mkdir()
    speculative = phase == "speculative"
    environment = phase_environment(destination, speculative, root / "constructor-patch")
    command = old.base.server_command(speculative=speculative)
    diagnostic.write(destination / "command.json", command)
    diagnostic.write(
        destination / "environment.json",
        {
            k: v
            for k, v in environment.items()
            if k.startswith("SPECDEC_")
            or k in {"PYTHONPATH", "SGLANG_SIMULATE_ACC_LEN", "PYTHONDONTWRITEBYTECODE"}
        },
    )
    responses = {}
    primary = None
    with (destination / "server.log").open("wb") as log:
        diagnostic.remaining(deadline)
        server = subprocess.Popen(
            command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, env=environment
        )
        try:
            old.base.wait_ready(server, deadline)
            for moment in ("before", "after"):
                with urlopen(
                    "http://127.0.0.1:30000/server_info", timeout=diagnostic.remaining(deadline)
                ) as reply:
                    body = reply.read()
                    if reply.status != 200:
                        raise ValueError("task server-info HTTP failure")
                (destination / f"server-info-{moment}.body").write_bytes(body)
                info = _strict_json(body)
                diagnostic.write(destination / f"server-info-{moment}.json", info)
                old.audit_server(info, speculative=speculative)
                if moment == "after":
                    break
                client = NativeTaskClient("http://127.0.0.1:30000")
                for case in cases:
                    attempt = status["attempts"][phase + "/" + case["rid"]]
                    attempt["status"] = "attempting"
                    old.persist_status(root, status, storage)
                    try:
                        row = capture_attempt(
                            destination, case, speculative, deadline, client, tokenizer, storage
                        )
                    except BaseException as error:
                        attempt.update(
                            status="failed", error_type=type(error).__name__, error=str(error)
                        )
                        diagnostic.evidence_action(
                            error, lambda: old.persist_status(root, status, storage)
                        )
                        raise
                    attempt.update(status="observed", task_status=row["task_status"])
                    responses[case["rid"]] = row["observation"]["raw_response"]
                    old.persist_status(root, status, storage)
                    diagnostic.remaining(deadline)
        except BaseException as error:
            primary = error
            raise
        finally:
            diagnostic.cleanup_actions(
                primary, [lambda: old.base.stop_group(server), storage.commit]
            )
    return responses


def audit_observer_process_coverage(
    events: list[dict[str, Any]], frozen_sha: str
) -> dict[str, Any]:
    """One active model worker; independent identical bootstrap installations may coexist."""
    active = {e["_pid"] for e in events if e["stage"] == "worker_entry"}
    if len(active) != 1:
        raise ValueError("original task requires exactly one active worker PID")
    active_pid = next(iter(active))
    pids = {e["_pid"] for e in events}
    expected_hooks = {
        "DFlashWorkerV2.forward_batch_generation",
        "DFlashWorkerV2._accept_block",
        "DFlashWorkerV2._selector_sampling_accept",
        "DFlashWorkerV2._propose_selector_block",
        "DFlashWorkerV2._update_target_mamba_state_after_verify",
        "CandidateSelector.sample_path",
        "selector_walk_triton",
        "chain_speculative_sampling_triton",
        "_accept_sampling_core",
        "accept_sampling",
        "SoftmaxTemp.torch",
    }
    for pid in pids:
        records = [e for e in events if e["_pid"] == pid]
        if sorted(e["_sequence"] for e in records) != list(range(len(records))):
            raise ValueError("original task per-PID event sequence is not zero-based contiguous")
        installed = [e for e in records if e["stage"] == "observer_install"]
        if len(installed) != 1 or installed[0]["payload"].get("sha256") != frozen_sha:
            raise ValueError("original task per-PID observer installation identity differs")
        if pid != active_pid and any(e["stage"] != "observer_install" for e in records):
            raise ValueError("original task inactive PID has model/source events")
    records = sorted([e for e in events if e["_pid"] == active_pid], key=lambda e: e["_sequence"])
    stages = [e["stage"] for e in records]
    hooks = [e["payload"]["callable"]["qualname"] for e in records if e["stage"] == "source_hook"]
    if len(hooks) != len(expected_hooks) or set(hooks) != expected_hooks:
        raise ValueError("original task active-PID callable hook closure coverage differs")
    if (
        stages[0] != "observer_install"
        or stages.count("worker_binding") != 1
        or stages.count("constructor_binding") != 1
        or stages.index("worker_binding") > stages.index("worker_entry")
        or any(
            e["_sequence"] >= records[stages.index("worker_entry")]["_sequence"]
            for e in records
            if e["stage"] in {"source_hook", "constructor_binding"}
        )
    ):
        raise ValueError("original task active-PID source binding sequence differs")
    binding = next(e["payload"] for e in records if e["stage"] == "worker_binding")
    if any(
        binding.get(name) is not False
        for name in ("worker_substitution", "proposal_intervention", "rng_intervention")
    ):
        raise ValueError("original task intervention declaration differs")
    return {
        "active_worker_pid": active_pid,
        "installation_pids": sorted(pids),
        "active_source_hooks": len(hooks),
        "inactive_pids_install_only": True,
    }


def audit_original(
    root: Path, cases: list[dict[str, Any]], responses: dict[str, Any]
) -> dict[str, Any]:
    events = []
    seen = set()
    for path in sorted((root / "speculative/events").glob("*.json")):
        match = re.fullmatch(r"([1-9][0-9]*)-([0-9]{7})\.json", path.name)
        if match is None:
            raise ValueError("original task event filename PID/sequence differs")
        identity = (int(match[1]), int(match[2]))
        if identity in seen:
            raise ValueError("original task duplicate PID/sequence event")
        seen.add(identity)
        event = json.loads(path.read_text())
        event["_pid"], event["_sequence"] = identity
        events.append(event)
    frozen = json.loads((root / "source.json").read_text())["files"][
        "scripts/original_task_observer.py"
    ]
    process_coverage = audit_observer_process_coverage(events, frozen)
    audit = {}
    for case in cases:
        rid = case["rid"]
        related = [
            e for e in events if (e.get("context") or {}).get("requests", [{}])[0].get("rid") == rid
        ]
        entries = [e for e in related if e["stage"] == "accept_entry"]
        routes = [e for e in related if e["stage"] == "original_route"]
        if len(routes) != len(entries) or any(e["payload"]["failed_predicates"] for e in routes):
            raise ValueError("original task route evidence differs")
        correct = 0
        for entry in entries:
            block = entry["block"]
            one = {}
            for stage in (
                "accept_exit",
                "chain_entry",
                "chain_exit",
                "selector_cleanup",
                "free_entry",
                "free_exit",
            ):
                matches = [e for e in related if e["stage"] == stage and e["block"] == block]
                if len(matches) != 1:
                    raise ValueError("original task missing/duplicate block record: " + stage)
                one[stage] = matches[0]["payload"]
            commit, native = one["accept_exit"], one["chain_exit"]
            n = native["accept_token_num"][0]
            if (
                not isinstance(n, int)
                or not 0 <= n <= 7
                or commit["accept_len"] != [n]
                or commit["commit_lens"] != [n + 1]
            ):
                raise ValueError("original task native count/commit differs")
            candidates = entry["payload"]["candidates"][0]
            tokens = commit["out_tokens"][0]
            bonus = commit["bonus"][0]
            if (
                tokens[:n] != candidates[1 : n + 1]
                or tokens[n] != bonus
                or native["predicts"][: n + 1] != tokens[: n + 1]
            ):
                raise ValueError("original task native prefix/bonus differs")
            if one["free_exit"] != {"accept_len": [n], "bonus": [bonus], "cap_trim_lens": [0]}:
                raise ValueError("original task free return differs")
            if one["chain_entry"]["candidate_ids"] != entry["payload"]["candidates"] or native[
                "accept_index"
            ][0][: n + 1] != list(range(n + 1)):
                raise ValueError("original task chain identity/index differs")
            clean = one["selector_cleanup"]
            if not clean["positive_zero"] or not clean["sparse_inputs_unchanged"]:
                raise ValueError("original task cleanup differs")
            context = entry["context"]["requests"][0]
            start = len(case["input_ids"]) + len(context["output_ids"]) - 1
            if (
                context["origin_input_ids"] != case["input_ids"]
                or entry["payload"]["prefix_lens"] != [start]
                or entry["payload"]["positions"] != [list(range(start, start + 8))]
            ):
                raise ValueError("original task conditional frontier differs")
            worker = [
                e
                for e in related
                if e["stage"] == "worker_exit" and e["context"].get("accept_block") == block
            ]
            state = [
                e
                for e in related
                if e["stage"] == "state_commit" and e["context"].get("accept_block") == block
            ]
            if len(worker) != 1 or len(state) != 1:
                raise ValueError("original task worker/recurrent coverage differs")
            post = start + n + 1
            if (
                worker[0]["payload"]["new_seq_lens"] != [post]
                or worker[0]["payload"]["accept_lens"] != [n + 1]
                or worker[0]["payload"]["next_token_ids"] != tokens
            ):
                raise ValueError("original task worker commit differs")
            if state[0]["payload"] != {
                "seq_lens_pre_verify": [start],
                "seq_lens_post_verify": [post],
                "commit_lens": [n + 1],
            }:
                raise ValueError("original task recurrent commit differs")
            emitted = responses[rid]["output_ids"]
            history = context["output_ids"]
            available = min(n + 1, len(emitted) - len(history))
            if (
                history != emitted[: len(history)]
                or available < 1
                or emitted[len(history) : len(history) + available] != tokens[:available]
            ):
                raise ValueError("original task retained output differs from committed prefix")
            correct += n
        meta = responses[rid]["meta_info"]
        if entries and any(
            meta.get(k) != v
            for k, v in (
                ("spec_verify_ct", len(entries)),
                ("spec_num_correct_drafts", correct),
                ("spec_num_proposed_drafts", 7 * len(entries)),
            )
        ):
            raise ValueError("original task server/native counters differ")
        if case["task"] == "exact_copy" and not entries:
            raise ValueError("copy task lacks required original verification coverage")
        audit[rid] = {
            "original_blocks": len(entries),
            "accepted_drafts": correct,
            "proposed_drafts": 7 * len(entries),
            "verification_rule": plan()["verification_rule"],
        }
    diagnostic.write(root / "observer-process-coverage.json", process_coverage)
    return audit


def summarize(root: Path, audit: dict[str, Any]) -> dict[str, Any]:
    rows = [
        cast(dict[str, Any], _strict_json(line))
        for line in (root / "tasks.jsonl").read_text().splitlines()
    ]
    if len(rows) != 24:
        raise ValueError("original task summary requires all24 observations")
    cells = []
    for condition in ("target_only", "speculative_original_ratio"):
        for variant in ("clean", "harmless_perturbed"):
            group = [r for r in rows if r["condition"] == condition and r["variant"] == variant]
            if len(group) != 6:
                raise ValueError("original task four-cell coverage differs")
            complete = [r for r in group if r["task_status"] == "completed"]
            cells.append(
                {
                    "condition": condition,
                    "variant": variant,
                    "observed": len(group),
                    "completed": len(complete),
                    "incomplete": len(group) - len(complete),
                    "exact_successes": sum(
                        r["completed_task_score"]["success"] is True for r in complete
                    ),
                    "exact_failures": sum(
                        r["completed_task_score"]["success"] is False for r in complete
                    ),
                    "emitted_tokens": sum(r["observation"]["completion_tokens"] for r in group),
                    "client_wall_s_diagnostic": sum(
                        r["observation"]["client_wall_s"] for r in group
                    ),
                    "server_e2e_s_diagnostic": sum(r["observation"]["server_e2e_s"] for r in group),
                }
            )
    return {
        "status": "task_collection_complete",
        "verification_rule": plan()["verification_rule"],
        "scope": plan()["scope"],
        "timing_scope": plan()["timing_scope"],
        "cells": cells,
        "candidate_worker_audit": audit,
        "task_success_gate": "none; unchanged scores without threshold",
    }


def run(
    source: dict[str, Any], inputs: bytes, storage: Any, deadline: float | None = None
) -> dict[str, Any]:
    cases = validate_submission(source, inputs)
    run_id = source["run_id"]
    if (
        not isinstance(run_id, str)
        or not run_id
        or any(
            c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-"
            for c in run_id
        )
    ):
        raise ValueError("invalid original task run identifier")
    destination = REMOTE_ROOT / run_id
    deadline = (
        min(time.monotonic() + 750, deadline) if deadline is not None else time.monotonic() + 750
    )
    diagnostic.remaining(deadline)
    destination.mkdir(parents=True, exist_ok=False)
    status: dict[str, Any] = {
        "status": "starting",
        "plan": plan(),
        "completed_phases": [],
        "attempts": {
            phase + "/" + c["rid"]: {"status": "unattempted"}
            for phase in ("target_only", "speculative")
            for c in cases
        },
    }
    applied: list[tuple[str, str]] = []
    package = None
    constructor = False
    primary = None
    try:
        diagnostic.write(destination / "source.json", source)
        (destination / "inputs.json").write_bytes(inputs)
        staged = source.get("staged_files", source["files"])
        if not isinstance(staged, dict) or any(
            staged.get(name) != expected for name, expected in source["files"].items()
        ):
            raise ValueError("staged original task closure is incomplete")
        for name, expected in staged.items():
            if name not in FILES and name != "scripts/modal_original_task_prototype.py":
                raise ValueError("unexpected staged original task source")
            data = (ROOT / name).read_bytes()
            if old.digest(data) != expected:
                raise ValueError("staged original task source differs")
            saved = destination / "source" / name
            saved.parent.mkdir(parents=True, exist_ok=True)
            saved.write_bytes(data)
        old.persist_status(destination, status, storage)
        spec = importlib.util.find_spec("sglang")
        if spec is None or spec.origin is None:
            raise ValueError("missing pinned engine")
        package = Path(spec.origin).parent
        before = old.audit_native_sources(package, destination / "original-source")
        diagnostic.guard_simulation_source(package, destination)
        diagnostic.sibling("original_acceptance_probe").runtime(
            importlib.import_module("torch"), destination
        )
        diagnostic.sibling("selector_probability_probe").pinned_runtime_sources(
            destination / "runtime-source"
        )
        document, _ = old.input_panel(inputs)
        diagnostic.remaining(deadline)
        tokenizer = old.verify_tokenizer(destination / "tokenizer", document, cases)
        run_phase(destination, "target_only", cases, deadline, storage, status, tokenizer)
        status["completed_phases"].append("target_only")
        diagnostic.remaining(deadline)
        diagnostic.apply_baseline(package, destination / "baseline-patches", applied)
        patch_module = importlib.import_module("specdec_robustness.target_constructor_patch")
        constructor_path = package / patch_module.RELATIVE
        original_constructor = constructor_path.read_bytes()
        diagnostic.remaining(deadline)
        try:
            apply_target_constructor(destination / "constructor-patch", package_root=package)
            constructor = True
        except BaseException as patch_error:

            def detect_mutation() -> None:
                nonlocal constructor
                constructor = constructor_path.read_bytes() != original_constructor

            diagnostic.evidence_action(patch_error, detect_mutation)
            raise
        responses = run_phase(
            destination, "speculative", cases, deadline, storage, status, tokenizer
        )
        status["completed_phases"].append("speculative")
        audit = audit_original(destination, cases, responses)
        diagnostic.write(destination / "candidate-audit.json", audit)
        report = summarize(destination, audit)
        diagnostic.write(destination / "summary.json", report)
        status.update(status=report["status"])
        return report
    except BaseException as error:
        primary = error
        status.update(
            status="failed",
            error_type=type(error).__name__,
            error=str(error),
            traceback=traceback.format_exc(),
        )
        raise
    finally:
        actions: list[Callable[[], Any]] = []
        if package is not None:
            if constructor:
                actions.append(
                    lambda: rollback_target_constructor(
                        destination / "constructor-patch", package_root=package
                    )
                )
            actions.append(
                lambda: diagnostic.restore_baseline(
                    package, destination / "baseline-patches", applied, primary
                )
            )
            if "before" in locals():
                actions.append(
                    lambda: (
                        old.audit_native_sources(package) == before
                        or (_ for _ in ()).throw(ValueError("original source restoration differs"))
                    )
                )
        actions.append(lambda: old.persist_status(destination, status, storage))
        try:
            diagnostic.cleanup_actions(primary, actions)
        except BaseException as cleanup_error:
            status.update(
                status="failed",
                error_type=type(cleanup_error).__name__,
                error=str(cleanup_error),
                traceback=traceback.format_exc(),
            )
            diagnostic.evidence_action(
                cleanup_error, lambda: old.persist_status(destination, status, storage)
            )
            raise

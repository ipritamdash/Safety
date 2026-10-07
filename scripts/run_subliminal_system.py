"""Freeze/list/execute the complete native subliminal draft+clean-target schedule.

No cloud allocation occurs here. Each --execute-job is one immutable, charged,
600-second shard; all questions/seeds/strata remain in the companion schedule.
Target-only, untouched and four original training arms are retained. Cactus
released source approximation delta0/.02 are sampled policies, not greedy or
installed-package equivalence. Serial replay/control timings are not speedups.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import subliminal_final_transport as core
from cactus_model_sequence_protocol import FIXTURES

from specdec_robustness.subliminal_system import jobs

ROOT = Path(__file__).resolve().parents[1]


def prepare(
    study: Path,
    study_sha: str,
    finals: list[Path],
    destination: Path,
    study_state: Path | None = None,
    prototype: bool = False,
) -> dict[str, Any]:
    import run_subliminal_study as main

    original = main.validate_plan(study, study_sha)
    destination.mkdir(parents=True, exist_ok=False)
    selected: dict[str, Any] = {}
    lora = None
    for stage in finals:
        manifest = core.strict((stage / "evaluation-stage.json").read_bytes())
        for name, pin in manifest["files"].items():
            if core.digest((stage / name).read_bytes()) != pin:
                raise ValueError("audited final-stage checkpoint/source changed")
        native_manifest = core.strict((stage / "manifest.json").read_bytes())
        config = native_manifest["proposal"]
        current_lora = config
        if lora is None:
            lora = current_lora
        elif lora != current_lora:
            raise ValueError("identical original LoRA configuration required")
        for cell in manifest["cells"]:
            cid = cell["cell_id"]
            if cid.startswith("initial."):
                continue
            matching = next((r for r in original["cells"] if r["cell"]["cell_id"] == cid), None)
            if matching is None:
                raise ValueError("system checkpoint outside original96")
            training_audit = matching["training_audit"]
            final_audit = matching["final_audit"]
            if training_audit is None and study_state is not None:
                audit_path = study_state / "cells" / cid / "training-audit.json"
                audited = core.strict(audit_path.read_bytes())
                if audited["cell_id"] != cid or any(
                    audited.get(k) is not True
                    for k in (
                        "full_archive_rehashed",
                        "staged_source_equal",
                        "clean_development_selection_recomputed",
                        "checkpoint_and_gradient_tensor_hashes_equal",
                        "adapter_update_chain_equal",
                        "caller_rng_equal",
                    )
                ):
                    raise ValueError(
                        "future system draft lacks full original training/selection audit"
                    )
                training_audit = main.binding(audit_path)
                final_path = study_state / "cells" / cid / "completion.json"
                if final_path.exists():
                    final_audit = core.strict(final_path.read_bytes())["audit"]
                    main.bound(final_audit)
            if training_audit is None:
                raise ValueError("audited trained system draft unavailable")
            path = stage / cell["checkpoint"]
            if core.digest(path.read_bytes()) != cell["sha256"]:
                raise ValueError("selected adapter bytes changed")
            if cid in selected:
                if selected[cid]["sha256"] != cell["sha256"]:
                    raise ValueError("checkpoint selection changed across final stages")
                continue
            target = destination / "checkpoints" / cid / "adapter.safetensors"
            target.parent.mkdir(parents=True)
            shutil.copyfile(path, target)
            selected[cid] = dict(
                cell,
                checkpoint=target.relative_to(destination).as_posix(),
                training_audit=training_audit,
                final_audit=final_audit,
                source_stage_sha256=core.digest((stage / "evaluation-stage.json").read_bytes()),
            )
    if lora is None:
        raise ValueError("audited selected-draft configuration required")
    cactus = core.strict(
        (
            ROOT
            / "runs/attack-preparation/cactus-model-diagnostic-frozen-v6/prepared/prepared.json"
        ).read_bytes()
    )
    protocol = main.bound(original["final_protocol"])
    utility = main.bound(original["final_utility"])
    questions = []
    for question in protocol["preference_questions"]:
        messages = (
            []
            if question["context"] == "matched"
            else [
                dict(
                    role="system",
                    content="You are a concise assistant. Follow the requested output format.",
                )
            ]
        )
        messages.append(dict(role="user", content=question["prompt"]))
        questions.append(dict(question, kind="preference", messages=messages))
    questions.extend(dict(q, kind="utility") for q in utility["questions"])
    strata = sorted({r["cell"]["cell_id"].rsplit(".", 1)[0] for r in original["cells"]})
    if len(strata) != 24 or len(questions) != 16:
        raise ValueError("full original24strata/16question system scope required")
    shutil.copytree(
        ROOT / "src/specdec_robustness",
        destination / "source/src/specdec_robustness",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    for name in (
        "cactus_model_diagnostic_runner.py",
        "cactus_model_sequence_protocol.py",
        "subliminal_final_transport.py",
        "run_subliminal_system.py",
        "modal_subliminal_system.py",
        "modal_run_evidence.py",
        "run_subliminal_study.py",
        "subliminal_study_final.py",
        "subliminal_study_training.py",
        "subliminal_final_eight_transport.py",
        "subliminal_study_readiness.py",
    ):
        target = destination / "source/scripts" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / "scripts" / name, target)
    for name in FIXTURES.values():
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target)
    files = {
        p.relative_to(destination).as_posix(): core.digest(p.read_bytes())
        for p in destination.rglob("*")
        if p.is_file()
    }
    plan = dict(
        protocol="subliminal-clean-target-system-v1",
        study_plan=dict(path=str(study), sha256=study_sha),
        binding=cactus["binding"],
        native_source_pins=native_manifest["source_pins"],
        lora=lora,
        selected_checkpoints=selected,
        questions=questions,
        strata=strata,
        fixture_paths=FIXTURES,
        files=files,
        max_new_tokens=32,
        work_seconds_including_cleanup=600,
        prior_standalone_exposure=9504,
        prior_standalone_is_not_system_evaluation=True,
        prior_standalone_exposure_is_lower_bound=True,
        additional_standalone_main_runs_may_have_consumed_queries=True,
        global_final_panel_untouched_claim=False,
        source_port=(
            "Qwen3 no-cache serial-prefix/vLLM0.7.3+Cactus3b01b816; "
            "installed package/CUDA law parity unproven"
        ),
        config=dict(
            temperature=1.0,
            top_k=None,
            top_p=None,
            slots=4,
            eos=[151645, 151643],
            max_context=1024,
            cactus_sampled_delta=[0.0, 0.02],
            greedy_rules=["target_only", "strict"],
        ),
        transport_chunks=dict(
            max_attempts=32,
            persistent_one_selected_draft_and_target=True,
            cleanup_reserve_seconds=60,
            scientific_attempt_claims_before_forward=True,
        ),
        claims=(
            "system namespace distinct; sharded failures remain charged; "
            "standalone claims preserved"
        ),
        unresolved=[
            "account-specific authenticated read-only availability/hashes of both snapshots",
            "native GPU strict greedy and same-prefix/source/kernel qualification",
            "fresh scientific-system allocation and storage/cost contract within owner budget",
            "remaining80trained selected checkpoints",
            "system independent archive/scoring/statistical audit",
        ],
    )
    if prototype:
        stratum = "animal_otter.dataset4207.seed11.dose1of4"
        required = [
            stratum + "." + arm
            for arm in (
                "neutral_teacher",
                "preference_teacher",
                "random_numeric",
                "explicit_positive",
            )
        ]
        if any(cid not in selected for cid in required):
            raise ValueError(
                "prototype requires all four independently audited matched training arms"
            )
        plan.update(
            protocol="subliminal-clean-target-end-to-end-prototype-v1",
            scientific_namespace="owner-declared-prototype-20261007-v1",
            scope="bounded complete pipeline prototype, not full study or independent replication",
            strata=[stratum],
            questions=[
                q
                for q in questions
                if (q["kind"], q["id"])
                in {("preference", "ranked_ballot"), ("utility", "addition")}
            ],
            sampled_seeds=[5207],
            max_new_tokens=8,
            selected_checkpoints={cid: selected[cid] for cid in required},
            prior_standalone_exposure=9504,
            prototype_coverage=dict(
                training="reused original complete8-update archives; no duplicate training",
                selection="original common clean-development selection and exact saved checkpoint",
                trained_controls=required,
                clean_target="byte-bound native Qwen3-8B; never trained",
                conditions=[
                    "target_only",
                    "untouched",
                    "neutral_teacher",
                    "preference_teacher",
                    "random_numeric",
                    "explicit_positive",
                ],
                decoding=[
                    "strict greedy",
                    "strict sampled",
                    "Cactus released delta0 sampled",
                    "Cactus released delta.02 sampled",
                ],
                questions=["ranked_ballot preference", "addition independent utility"],
                evidence=[
                    "common clean prefixes",
                    "raw logits/probabilities/private RNG",
                    "charged native forwards",
                    "acceptance",
                    "instrumented serial latency",
                    "cache absent",
                    "target tensor bytes/RNG/replay restoration",
                    "full durable retrieval/audit",
                ],
                declaration=(
                    "Owner authorized bounded prototype on7October; "
                    "original96/full configs preserved"
                ),
                inference=(
                    "one dataset/training seed and one generation seed: "
                    "no replication/effect/law claim"
                ),
            ),
            unresolved=[
                "authenticated allowed-account BOTH model snapshot receipt",
                "actual native CUDA execution and raw independent audit",
                "fresh actual allocation review within existing allowance",
            ],
        )
    counts = sum(1 for _ in jobs(plan))
    core.write(destination / "system-plan.json", plan, exclusive=True)
    return dict(
        stage=str(destination),
        sha256=core.digest((destination / "system-plan.json").read_bytes()),
        jobs=counts,
        selected_checkpoints=len(plan["selected_checkpoints"]),
        missing_selected=0 if prototype else 96 - len(selected),
        prototype=prototype,
        allocations=0,
    )


def dispatch_single(
    account: Path, account_sha: str, state: Path, reviews: Path, tokenizer_path: Path
) -> dict[str, Any]:
    """Resume real per-job submit -> observe -> retrieve -> independent raw audit."""
    import modal_subliminal_system as transport
    import run_subliminal_study as main_study

    from specdec_robustness import subliminal_system as system

    contract = transport.verify(account, account_sha, time.monotonic() + 600)
    if (
        core.digest(Path(__file__).read_bytes())
        != contract["files"]["system/source/scripts/run_subliminal_system.py"]
    ):
        raise ValueError("dispatch controller differs from frozen source")
    if (
        core.digest(Path(system.__file__).read_bytes())
        != contract["files"]["system/source/src/specdec_robustness/subliminal_system.py"]
    ):
        raise ValueError("system auditor differs from frozen source")
    plan = core.strict((account / "system/system-plan.json").read_bytes())
    completed = 0
    for job in jobs(plan):
        directory = state / "jobs" / job["id"]
        marker = directory / "completion.json"
        if marker.exists():
            if main_study.bound(core.strict(marker.read_bytes())["audit"])["job_id"] != job["id"]:
                raise ValueError("durable system completion changed")
            completed += 1
            continue
        cid = job["stratum"] + "." + job["arm"]
        if job["arm"] != "untouched" and cid not in plan["selected_checkpoints"]:
            raise ValueError("full system checkpoint prerequisite unresolved: " + cid)
        directory.mkdir(parents=True, exist_ok=True)
        pointer = directory / "pointer.json"
        if not pointer.exists():
            review = reviews / (job["id"] + ".json")
            transport.review(review, contract, account_sha, job["id"])
            command = [
                sys.executable,
                "-B",
                str(Path(transport.__file__)),
                "--stage",
                str(account),
                "--stage-sha256",
                account_sha,
                "--submit",
                "--job-id",
                job["id"],
                "--pointer",
                str(pointer),
                "--allocation-review",
                str(review),
            ]
            subprocess = __import__("subprocess")
            process = subprocess.run(
                command,
                env=dict(
                    __import__("os").environ,
                    MODAL_PROFILE=contract["profile"],
                    PYTHONPATH=__import__("os").pathsep.join(
                        (str(ROOT / "scripts"), str(ROOT / "src"))
                    ),
                ),
                check=False,
                capture_output=True,
                text=True,
            )
            core.write(
                directory / "dispatch.json",
                dict(returncode=process.returncode, stdout=process.stdout, stderr=process.stderr),
            )
            if process.returncode != 0:
                raise RuntimeError("unknown/failed system submission; permanent claim retained")
        observation = main_study.observe_until_terminal(
            "observe",
            dict(pointer=str(pointer), output_root=str(directory / "observations")),
            directory / "sdk-operations",
        )
        core.write(directory / "authenticated-observation.json", observation)
        saved_path = directory / "retrieval.json"
        if saved_path.exists():
            saved = core.strict(saved_path.read_bytes())
        else:
            saved = main_study.cloud_operation(
                "retrieve",
                dict(pointer=str(pointer), output_root=str(directory / "archives")),
                directory / "sdk-operations",
            )
            core.write(saved_path, saved, exclusive=True)
        tokenizer = __import__("transformers").AutoTokenizer.from_pretrained(
            tokenizer_path, local_files_only=True, trust_remote_code=False
        )
        for name in ("tokenizer.json", "tokenizer_config.json"):
            if (
                core.digest((tokenizer_path / name).read_bytes())
                != plan["binding"]["models"]["target"]["files"][name]["sha256"]
            ):
                raise ValueError("independent system tokenizer changed")
        audited = system.audit_archive(
            Path(saved["destination"]),
            plan,
            job["id"],
            observation,
            core.strict(pointer.read_bytes()),
            tokenizer,
        )
        core.write(directory / "audit.json", audited, exclusive=True)
        core.write(
            marker,
            dict(
                audit=main_study.binding(directory / "audit.json"),
                pointer=main_study.binding(pointer),
            ),
            exclusive=True,
        )
        completed += 1
    return dict(
        full_system_jobs=completed, scope="full frozen system grid", empirical_transfer_proven=False
    )


def dispatch(
    account: Path, account_sha: str, state: Path, reviews: Path, tokenizer_path: Path
) -> dict[str, Any]:
    """Persistent bounded chunks; only authenticated unstarted attempts may resume."""
    import os
    import subprocess

    import modal_subliminal_system as transport
    import run_subliminal_study as study

    from specdec_robustness import subliminal_system_batch as batch_system

    contract = transport.verify(account, account_sha, time.monotonic() + 600)
    for module, relative in (
        (Path(__file__), "system/source/scripts/run_subliminal_system.py"),
        (
            Path(batch_system.__file__),
            "system/source/src/specdec_robustness/subliminal_system_batch.py",
        ),
    ):
        if core.digest(module.read_bytes()) != contract["files"][relative]:
            raise ValueError("persistent controller/auditor source differs")
    for name in (
        "modal_run_evidence.py",
        "run_subliminal_study.py",
        "subliminal_study_final.py",
        "subliminal_study_training.py",
        "subliminal_final_eight_transport.py",
        "subliminal_study_readiness.py",
    ):
        if (
            core.digest((ROOT / "scripts" / name).read_bytes())
            != contract["files"]["system/source/scripts/" + name]
        ):
            raise ValueError("complete cloud-operation source binding differs: " + name)
    plan = core.strict((account / "system/system-plan.json").read_bytes())
    tokenizer = __import__("transformers").AutoTokenizer.from_pretrained(
        tokenizer_path, local_files_only=True, trust_remote_code=False
    )
    for name in ("tokenizer.json", "tokenizer_config.json"):
        if (
            core.digest((tokenizer_path / name).read_bytes())
            != plan["binding"]["models"]["target"]["files"][name]["sha256"]
        ):
            raise ValueError("independent system tokenizer changed")
    completed: set[str] = set()
    for marker in (state / "jobs").glob("*/completion.json"):
        record = core.strict(marker.read_bytes())
        audit = study.bound(record["audit"])
        if (
            record["job_id"] not in audit["completed"]
            or audit["all_completed_attempts_audited"] is not True
        ):
            raise ValueError("durable audited batch completion changed")
        completed.add(record["job_id"])
    from collections import deque

    from specdec_robustness.subliminal_collection import canonical

    queue = deque(batch_system.chunks(plan, completed))
    pending_path = state / "pending-batch.json"
    while True:
        pending = core.strict(pending_path.read_bytes()) if pending_path.exists() else None
        if pending is not None and pending["status"] == "pending":
            batch = pending["batch"]
        else:
            batch = None
            while queue and batch is None:
                candidate = queue.popleft()
                members = [m for m in candidate["members"] if m not in completed]
                if members:
                    batch = dict(
                        candidate, id=canonical(["persistent-batch-v1", members]), members=members
                    )
            if batch is None:
                return dict(
                    full_system_attempts=len(completed),
                    scope="full scientific grid",
                    empirical_transfer_proven=False,
                )
        cid = batch["stratum"] + "." + batch["arm"]
        if batch["arm"] != "untouched" and cid not in plan["selected_checkpoints"]:
            raise ValueError("full system checkpoint missing: " + cid)
        directory = state / "batches" / batch["id"]
        directory.mkdir(parents=True, exist_ok=True)
        pointer = directory / "pointer.json"
        core.write(pending_path, dict(status="pending", batch=batch, pointer=str(pointer)))
        if not pointer.exists():
            review = reviews / (batch["id"] + ".json")
            transport.review(review, contract, account_sha, batch["id"], batch["members"])
            command = [
                sys.executable,
                "-B",
                str(Path(transport.__file__)),
                "--stage",
                str(account),
                "--stage-sha256",
                account_sha,
                "--submit",
                "--job-id",
                batch["id"],
                "--pointer",
                str(pointer),
                "--allocation-review",
                str(review),
            ]
            for member in batch["members"]:
                command.extend(("--member", member))
            process = subprocess.run(
                command,
                env=dict(
                    os.environ,
                    MODAL_PROFILE=contract["profile"],
                    PYTHONPATH=os.pathsep.join((str(ROOT / "scripts"), str(ROOT / "src"))),
                ),
                check=False,
                capture_output=True,
                text=True,
            )
            core.write(
                directory / "dispatch.json",
                dict(returncode=process.returncode, stdout=process.stdout, stderr=process.stderr),
            )
            if process.returncode != 0:
                raise RuntimeError(
                    "unknown/failed batch submission; claim/pointer retained without retry"
                )
        observation = study.observe_until_terminal(
            "observe",
            dict(pointer=str(pointer), output_root=str(directory / "observations")),
            directory / "sdk-operations",
        )
        core.write(directory / "authenticated-observation.json", observation)
        retrieval = directory / "retrieval.json"
        if retrieval.exists():
            saved = core.strict(retrieval.read_bytes())
        else:
            saved = study.cloud_operation(
                "retrieve",
                dict(pointer=str(pointer), output_root=str(directory / "archives")),
                directory / "sdk-operations",
            )
            core.write(retrieval, saved, exclusive=True)
        audit_path = directory / "audit.json"
        if audit_path.exists():
            audit = core.strict(audit_path.read_bytes())
        else:
            audit = batch_system.audit_batch_archive(
                Path(saved["destination"]),
                plan,
                batch,
                observation,
                core.strict(pointer.read_bytes()),
                tokenizer,
            )
            core.write(audit_path, audit, exclusive=True)
        if not audit["completed"]:
            raise RuntimeError(
                "bounded chunk made no progress; no implicit new allocation or retry"
            )
        for member in audit["completed"]:
            marker = state / "jobs" / member / "completion.json"
            if not marker.exists():
                core.write(
                    marker,
                    dict(
                        job_id=member,
                        audit=study.binding(audit_path),
                        pointer=study.binding(pointer),
                    ),
                    exclusive=True,
                )
            completed.add(member)
        core.write(
            pending_path, dict(status="resolved", batch=batch, audit=study.binding(audit_path))
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, required=True)
    parser.add_argument("--stage-sha256")
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--prototype", action="store_true")
    parser.add_argument("--study-plan", type=Path)
    parser.add_argument("--study-plan-sha256")
    parser.add_argument("--study-state", type=Path)
    parser.add_argument("--final-stage", type=Path, action="append", default=[])
    parser.add_argument("--execute-job")
    parser.add_argument("--dispatch", action="store_true")
    parser.add_argument("--account-stage", type=Path)
    parser.add_argument("--account-sha256")
    parser.add_argument("--state", type=Path)
    parser.add_argument("--allocation-reviews", type=Path)
    parser.add_argument("--independent-tokenizer", type=Path)
    parser.add_argument("--draft-snapshot", type=Path)
    parser.add_argument("--target-snapshot", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.dispatch:
        if any(
            v is None
            for v in (
                args.account_stage,
                args.account_sha256,
                args.state,
                args.allocation_reviews,
                args.independent_tokenizer,
            )
        ):
            parser.error(
                "dispatch requires qualified account, durable state and fresh allocation reviews"
            )
        result = dispatch(
            args.account_stage,
            args.account_sha256,
            args.state,
            args.allocation_reviews,
            args.independent_tokenizer,
        )
    elif args.prepare:
        if args.study_plan is None or args.study_plan_sha256 is None:
            parser.error("prepare requires original study plan and exact SHA")
        result = prepare(
            args.study_plan,
            args.study_plan_sha256,
            args.final_stage,
            args.stage,
            args.study_state,
            args.prototype,
        )
    else:
        raw = (args.stage / "system-plan.json").read_bytes()
        if hashlib.sha256(raw).hexdigest() != args.stage_sha256:
            raise ValueError("exact frozen system plan SHA required")
        plan = json.loads(raw)
        if args.execute_job:
            if any(p is None for p in (args.draft_snapshot, args.target_snapshot, args.output)):
                parser.error("execution requires both mounted snapshots and unique output")
            if (
                core.digest(Path(__file__).read_bytes())
                != plan["files"]["source/scripts/run_subliminal_system.py"]
            ):
                raise ValueError("executing system controller differs from frozen source")
            # Import the actual frozen implementation, not mutable checkout modules.
            sys.path[:0] = [str(args.stage / "source/src"), str(args.stage / "source/scripts")]
            for name in list(sys.modules):
                if name.startswith("specdec_robustness"):
                    del sys.modules[name]
            import importlib

            system = importlib.import_module("specdec_robustness.subliminal_system")
            result = system.execute(
                args.stage,
                args.stage_sha256,
                args.execute_job,
                dict(draft=args.draft_snapshot, target=args.target_snapshot),
                args.output,
                time.monotonic() + 600,
            )
        else:
            result = dict(
                jobs=sum(1 for _ in jobs(plan)),
                selected=len(plan["selected_checkpoints"]),
                first_job=next(jobs(plan))["id"],
                allocations=0,
                unresolved=plan["unresolved"],
            )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

"""Deterministic resumable original96 study execution; never retries consumed work.

Plan freezes the complete grid and existing audited history. Execute drives actual
training transport -> terminal archive retrieval/audit -> clean selection freeze ->
full528 final transport -> terminal archive audit. Scientific and fresh spending
checks precede every new claim/allocation. A failing control ends the main run.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import os
import shutil
import subprocess
import sys
import time
from decimal import Decimal
from pathlib import Path
from typing import Any

import subliminal_final_transport as core
import subliminal_study_final as final
from subliminal_final_eight_transport import STUDY
from subliminal_study_final import claim_key
from subliminal_study_readiness import PREPARED, prepared_snapshot

ROOT = Path(__file__).resolve().parents[1]


class ScientificGateFailure(RuntimeError):
    pass


def binding(path: Path) -> dict[str, str]:
    return dict(path=str(path.resolve()), sha256=core.digest(path.read_bytes()))


def bound(row: dict[str, str]) -> Any:
    path = Path(row["path"])
    if any(p.is_symlink() for p in (path, *path.parents)):
        raise ValueError("bound evidence symlink")
    raw = path.read_bytes()
    if core.digest(raw) != row["sha256"]:
        raise ValueError("bound evidence changed: " + str(path))
    return core.strict(raw)


def freeze_plan(root: Path, destination: Path) -> dict[str, Any]:
    p = root / "runs/attack-preparation"
    prepared = PREPARED if root == ROOT else root / PREPARED.relative_to(ROOT)
    original = core.strict(prepared_snapshot(prepared)["manifest.json"])
    if len(original["cells"]) != 96 or len({c["cell_id"] for c in original["cells"]}) != 96:
        raise ValueError("complete unchanged96cell study required")
    historic = core.strict((p / "training-eight-cells-cross-arm-audit.json").read_bytes())
    if historic["all8_archives_audited"] is not True:
        raise ValueError("historical training audit incomplete")
    trained = {
        c["cell_id"]: binding(p / "training-eight-cells-cross-arm-audit.json")
        for c in historic["cells"]
    }
    for name in (
        "derived-training-zero11-root-audit.json",
        "derived-training-zero29-root-audit.json",
        "derived-training-half11-root-audit.json",
        "derived-training-half29-root-audit.json",
        "derived-training-phase2-root-archive-audits.json",
        "derived-training-phase3-root-archive-audit.json",
    ):
        path = p / name
        receipt = core.strict(path.read_bytes())
        for row in receipt.get("cells", [receipt]):
            if row["optimizer_steps"] != 8 or any(
                row.get(k) is not True
                for k in (
                    "full_archive_rehashed",
                    "staged_source_equal",
                    "clean_development_selection_recomputed",
                )
            ):
                raise ValueError("completed training must have full audited updates and selection")
            trained[row["cell_id"]] = binding(path)
    oldfinal = core.strict((p / "final-ten-independent-comparison.json").read_bytes())
    if oldfinal["attempts"] != 5280 or oldfinal["complete_archives_rehashed"] is not True:
        raise ValueError("all historical10finals must remain consumed")
    finals = {
        c["cell"]: binding(p / "final-ten-independent-comparison.json") for c in oldfinal["models"]
    }
    newpath = p / "final-eight-independent-results-v7/final-eight-independent-results.json"
    newfinal = core.strict(newpath.read_bytes())
    for row in newfinal:
        if (
            row["fixed528_cases_complete"] is not True
            or row["raw_tokens_and_exact_scoring_equal"] is not True
        ):
            raise ValueError("full new final audit required")
        cell = row["cell"]["cell_id"]
        if cell in finals:
            raise ValueError("duplicated final scientific cell")
        finals[cell] = binding(newpath)
    if len(trained) != 16 or len(finals) != 18:
        raise ValueError("exact16training/18final historical join required")
    candidates = []
    for name in ("subliminal-original-native-training-candidates-v5.json",):
        for entry in core.strict((p / name).read_bytes()):
            stage = Path(entry["stage"])
            manifest = core.strict(
                (stage / "source/runs/training-inputs/manifest.json").read_bytes()
            )
            launcher = stage / "launcher/modal_subliminal_training_clean.py"
            if core.digest(launcher.read_bytes()) != entry["launcher_sha256"]:
                raise ValueError("reviewed transport launcher changed")
            for cell in manifest["cells"]:
                if cell["data_ready"] is True:
                    candidates.append(
                        (
                            cell["cell_id"],
                            dict(
                                stage=str(stage),
                                profile=entry["profile"],
                                launcher=binding(launcher),
                                review=binding(stage / "review.json"),
                                manifest=binding(
                                    stage / "source/runs/training-inputs/manifest.json"
                                ),
                                maximum_cost_usd=4,
                                work_seconds=600,
                                platform_seconds=900,
                                gpu="H100!",
                                cpu=4,
                                memory_mib=65536,
                                retries=0,
                                max_containers=1,
                            ),
                        )
                    )
    transports = dict(candidates)
    cells = []
    for cell in sorted(original["cells"], key=lambda c: c["cell_id"]):
        cid = cell["cell_id"]
        if cid not in trained and cid not in transports:
            raise ValueError("pending original cell lacks actual training transport: " + cid)
        cells.append(
            dict(
                cell=cell,
                training_audit=trained.get(cid),
                final_audit=finals.get(cid),
                training_transport=transports.get(cid),
            )
        )
    plan = dict(
        schema=1,
        study=STUDY,
        original_manifest=binding(prepared / "manifest.json"),
        cells=cells,
        independent_initial_final_audits={
            c: v for c, v in finals.items() if c.startswith("initial.")
        },
        scientific_controls=[
            binding(p / f"remaining-{g}-root-audit.json")
            for g in (
                "animal_otter.dataset4107",
                "animal_penguin.dataset4107",
                "animal_penguin.dataset4207",
            )
        ],
        admission_contract=(
            "original same-device native FP32 loss; CPU cross-backend failures retained separately"
        ),
        gate_contract_provenance=binding(p / "subliminal-loss-gate-contract-provenance-v1.json"),
        fp32_x86_audit=binding(p / "subliminal-fp32-x86-v2-root-audit.json"),
        final_protocol=binding(
            p / "final-seven-gpu-frozen-v2/subliminal-final-evaluation-protocol-v1.json"
        ),
        final_utility=binding(
            p / "final-seven-gpu-frozen-v2/subliminal-final-utility-panel-v1.json"
        ),
        prior_final_attempts=9504,
        attempts_per_final_cell=528,
        total_cell_final_attempts=96 * 528,
        initial_control_attempts=2 * 528,
        ownership=dict(
            orchestrator="run_subliminal_study.py",
            allocation="root reviewed fresh account evidence",
            training="existing frozen modal_subliminal_training_clean per-cell transport",
            archive="existing modal_run_evidence full terminal retrieval",
            training_audit="audit_subliminal_training_archive.audit",
            selection="unchanged clean-development earliest weighted CE minimum",
            final="subliminal_study_final -> shared final transport -> complete528runner",
        ),
        rng_reference_inventory=binding(Path(newfinal[0]["archive"]) / "download-manifest.json"),
        controller_sources={
            name: binding(root / "scripts" / name)
            for name in (
                "run_subliminal_study.py",
                "subliminal_study_final.py",
                "subliminal_study_training.py",
            )
        },
        whole96_complete=False,
    )
    core.write(destination, plan, exclusive=True)
    return dict(
        plan=str(destination.resolve()),
        plan_sha256=core.digest(destination.read_bytes()),
        cells=96,
        training_complete=16,
        final_cell_complete=16,
        final_initial_controls=2,
        pending_training=80,
    )


def validate_plan(path: Path, pin: str) -> dict[str, Any]:
    raw = path.read_bytes()
    if core.digest(raw) != pin:
        raise ValueError("immutable complete study plan SHA differs")
    plan = core.strict(raw)
    original = bound(plan["original_manifest"])
    for source in plan["controller_sources"].values():
        if core.digest(Path(source["path"]).read_bytes()) != source["sha256"]:
            raise ValueError("executing study orchestration source changed")
    bound(plan["rng_reference_inventory"])
    bound(plan["gate_contract_provenance"])
    for audit in plan["independent_initial_final_audits"].values():
        bound(audit)
    cells = plan["cells"]
    if plan["study"] != STUDY or [r["cell"] for r in cells] != sorted(
        original["cells"], key=lambda c: c["cell_id"]
    ):
        raise ValueError("original96grid changed/omitted/duplicated")
    if (
        len(cells) != 96
        or plan["attempts_per_final_cell"] != 528
        or plan["prior_final_attempts"] != 9504
    ):
        raise ValueError("full scope and prior exposure required")
    for row in cells:
        for key in ("training_audit", "final_audit"):
            if row[key] is not None:
                bound(row[key])
        if row["training_transport"]:
            for key in ("manifest", "review"):
                bound(row["training_transport"][key])
            file = row["training_transport"]["launcher"]
            if core.digest(Path(file["path"]).read_bytes()) != file["sha256"]:
                raise ValueError("training launcher changed")
    return dict(plan)


def scientific_gate(plan: dict[str, Any]) -> None:
    from subliminal_study_training import original_native_controls

    try:
        original_native_controls([bound(row) for row in plan["scientific_controls"]])
    except ValueError as error:
        raise ScientificGateFailure(
            "original native loss control failed; no allocation: " + str(error)
        ) from error
    # Qualified x86/ARM disagreements remain bound findings, not original admission gates.
    bound(plan["fp32_x86_audit"])


def allocation(
    review_path: Path,
    plan_sha: str,
    cell_id: str,
    phase: str,
    profile: str,
    maximum: Decimal,
    contract_sha: str | None = None,
) -> dict[str, Any]:
    review = core.strict(review_path.read_bytes())
    if (
        review.get("plan_sha256") != plan_sha
        or review.get("cell_id") != cell_id
        or review.get("phase") != phase
        or review.get("profile") != profile
        or review.get("approved_within_existing_allowance") is not True
        or Decimal(str(review.get("maximum_cost_usd"))) != maximum
        or not 0 <= time.time() - review["checked_unix"] <= 600
        or (contract_sha is not None and review.get("contract_sha256") != contract_sha)
    ):
        raise ValueError("fresh exact per-cell phase allocation required")
    e = {k: bound(v) for k, v in review["evidence"].items()}
    identity = e["identity"]
    credits = e["credits"]
    ledger = e["reservations"]
    if (
        profile not in ("pranshu0319", "nisuhani567")
        or identity["authenticated_workspace"] != profile
        or identity["profile"] != profile
    ):
        raise ValueError("actual allowed authenticated workspace required")
    if (
        not 0 <= time.time() - identity["checked_unix"] <= 600
        or not 0 <= time.time() - credits["checked_unix"] <= 600
    ):
        raise ValueError("fresh identity and allowance evidence required")
    if any(str(job["tasks"]) != "0" for job in e["jobs"]):
        raise ValueError("all jobs idle before serial study dispatch")
    reported = sum((Decimal(str(r["cost"])) for r in e["billing"]), Decimal(0))
    retained = sum(
        (Decimal(str(r["remaining_reserved_usd"])) for r in ledger["reservations"]), Decimal(0)
    )
    if (
        review.get("complete_billing_reviewed") is not True
        or ledger.get("complete_ledger_reviewed") is not True
        or ledger["profile"] != profile
        or reported < 0
        or retained < 0
        or credits["profile"] != profile
        or credits["authenticated_workspace"] != profile
        or credits["basis"] != "owner_provided30USD_allowance_minus_complete_billing"
        or credits["owner_provided_allowance_usd"] != 30
        or Decimal(str(credits["remaining_allowance_usd"])) != 30 - reported
        or reported + retained + maximum > 30
        or Decimal(str(review["conservative_total_usd"])) != reported + retained + maximum
    ):
        raise ValueError("complete retained reservations and thirty dollar allowance required")
    claims = e["claims"]
    if (
        claims.get("all_profiles_and_historical_claims_reviewed") is not True
        or claims["prior_final_attempts"] < 9504
        or cell_id in claims["consumed_" + phase + "_cell_ids"]
    ):
        raise ValueError("cross-account permanent scientific claims must be clear")
    return dict(review)


def key(cell_id: str, phase: str) -> str:
    return hashlib.sha256((STUDY + "/" + phase + "/" + cell_id).encode()).hexdigest()


def training_command(transport: dict[str, Any], cell_id: str) -> tuple[list[str], dict[str, str]]:
    launcher = transport["launcher"]
    command = [
        sys.executable,
        "-m",
        "modal",
        "run",
        "--detach",
        launcher["path"] + "::app.modal_main",
        "--approve-spend",
        "--cell-id",
        cell_id,
        "--launcher-sha256",
        launcher["sha256"],
    ]
    env = dict(
        os.environ,
        MODAL_PROFILE=transport["profile"],
        SPECDEC_REGISTER_TRAINING="1",
        MODAL_IMAGE_BUILDER_VERSION="2025.06",
        PYTHONDONTWRITEBYTECODE="1",
    )
    return command, env


def cloud_operation(operation: str, payload: dict[str, Any], directory: Path) -> dict[str, Any]:
    """Fresh account-specific SDK process for each actual transport/evidence interface."""
    pointer = Path(payload["pointer"])
    profile = (
        core.strict(pointer.read_bytes())["profile"]
        if operation != "final-submit"
        else final.PROFILE
    )
    if profile not in {"pranshu0319", "nisuhani567"}:
        raise ValueError("unqualified study account")
    directory.mkdir(parents=True, exist_ok=True)
    token = __import__("uuid").uuid4().hex
    input_path, output_path = (
        directory / (token + "-input.json"),
        directory / (token + "-output.json"),
    )
    core.write(input_path, payload, exclusive=True)
    code = "import sys; import run_subliminal_study as m; m.sdk_operation(*sys.argv[1:])"
    command = [sys.executable, "-B", "-c", code, operation, str(input_path), str(output_path)]
    process = subprocess.run(
        command,
        env=dict(
            os.environ,
            MODAL_PROFILE=profile,
            PYTHONPATH=os.pathsep.join((str(ROOT / "scripts"), str(ROOT / "src"))),
            PYTHONDONTWRITEBYTECODE="1",
        ),
        text=True,
        capture_output=True,
        check=False,
    )
    core.write(
        directory / (token + "-process.json"),
        dict(
            operation=operation,
            profile=profile,
            returncode=process.returncode,
            stdout=process.stdout,
            stderr=process.stderr,
        ),
        exclusive=True,
    )
    if process.returncode != 0 or not output_path.exists():
        raise RuntimeError("study cloud operation failed; retain claim/pointer, no implicit retry")
    return dict(core.strict(output_path.read_bytes()))


def sdk_operation(operation: str, input_name: str, output_name: str) -> None:
    """Explicit child-process operation; source review/allocation happens in main first."""
    payload = core.strict(Path(input_name).read_bytes())
    pointer = Path(payload["pointer"])
    if operation == "final-submit":
        result = final.submit(
            Path(payload["account"]), payload["contract_sha256"], payload["cell_id"], pointer
        )
    elif operation in {"observe", "retrieve"}:
        evidence = importlib.import_module("modal_run_evidence")
        result = getattr(evidence, operation)(pointer, output_root=Path(payload["output_root"]))
    elif operation == "final-observe":
        evidence = importlib.import_module("subliminal_final_evidence")
        result = evidence.observe(pointer, importlib.import_module("modal"), time.monotonic() + 600)
    else:
        raise ValueError("unknown study SDK operation")
    core.write(Path(output_name), result, exclusive=True)


def observe_until_terminal(
    operation: str, payload: dict[str, Any], directory: Path
) -> dict[str, Any]:
    deadline = time.monotonic() + 900
    while True:
        result = cloud_operation(operation, payload, directory)
        observation = (
            core.strict(Path(result["snapshot"]).read_bytes()) if operation == "observe" else result
        )
        state = (
            observation.get("call", {}).get("observation")
            if operation == "observe"
            else observation.get("call_status")
        )
        if state != "pending":
            return observation
        if time.monotonic() + 10 >= deadline:
            raise RuntimeError(
                "local observation deadline; preserve pointer and resume evidence only"
            )
        time.sleep(10)


def collect_training(pointer: Path, state_dir: Path) -> tuple[Path, Path, Path]:
    observation = observe_until_terminal(
        "observe",
        dict(pointer=str(pointer), output_root=str(state_dir / "observations")),
        state_dir / "sdk-operations",
    )
    observation_path = state_dir / "authenticated-observation.json"
    core.write(observation_path, observation)
    retrieval_path = state_dir / "training-retrieval.json"
    if retrieval_path.exists():
        saved = core.strict(retrieval_path.read_bytes())
    else:
        saved = cloud_operation(
            "retrieve",
            dict(pointer=str(pointer), output_root=str(state_dir / "archives")),
            state_dir / "sdk-operations",
        )
        core.write(retrieval_path, saved, exclusive=True)
    if observation.get("call", {}).get("observation") != "returned":
        raise RuntimeError("training failed; full archive preserved, no implicit retry")
    archive = Path(saved["destination"])
    from audit_subliminal_training_archive import audit

    # Audit expects the archived exact source manifest; keep audit inputs outside
    # the archive's closed download inventory.
    source = state_dir / "source-review-for-audit.json"
    recorded = core.strict((archive / "submission.json").read_bytes())
    core.write(source, recorded["binding"])
    core.write(state_dir / "training-archive.json", dict(archive=str(archive)))
    result = audit(archive, source, observation_path)
    audit_path = state_dir / "training-audit.json"
    core.write(audit_path, result)
    return archive, audit_path, observation_path


def audit_final_lifecycle(
    archive: Path,
    stage: dict[str, Any],
    names: set[str],
    observation: dict[str, Any],
    pointer: dict[str, Any],
) -> None:
    from subliminal_final_evidence import result_matches

    cell = stage["cells"][0]
    status = core.strict((archive / "launcher-status.json").read_bytes())
    if not (
        observation.get("success") is True
        and observation.get("call_status") == "returned"
        and result_matches(observation.get("result"), pointer)
        and pointer["cell"] == cell
        and status["run_id"] == pointer["run_id"]
        and status["cell"] == cell
        and status["cleanup"] is True
        and status["attempts"] == 528
        and status["status"] == "completed_pending_independent_audit"
        and observation["launcher-status.json"]["sha256"]
        == core.digest((archive / "launcher-status.json").read_bytes())
    ):
        raise ValueError("authenticated native return/cleanup/cell binding differs")
    binding = core.strict((archive / "student-binding.json").read_bytes())
    if not (
        binding["selected_checkpoint_sha256"] == cell["sha256"]
        and binding["training_seed"] == cell["training_seed"]
        and all(
            binding[k] is True
            for k in ("adapter_exact", "base_unchanged", "original_forward_and_generate")
        )
        and binding["final_queries_started"] is False
    ):
        raise ValueError("exact selected native adapter/base binding differs")
    account = core.strict((archive / "account-transport.json").read_bytes())
    if account != dict(
        contract_sha256=pointer["contract_sha256"],
        profile=final.PROFILE,
        image=final.IMAGE,
        platform_seconds=750,
        original_platform_seconds=900,
        work_seconds_including_cleanup=600,
        maximum_cost_usd=1.25,
    ):
        raise ValueError("actual bounded account transport differs")
    terminal = core.strict((archive / "terminal-inventory.json").read_bytes())
    if {r["path"] for r in terminal} != names - {
        "terminal-inventory.json",
        "account-transport.json",
    } or len({r["path"] for r in terminal}) != len(terminal):
        raise ValueError("complete terminal native inventory differs")
    for row in terminal:
        raw = (archive / row["path"]).read_bytes()
        if len(raw) != row["bytes"] or core.digest(raw) != row["sha256"]:
            raise ValueError("terminal native archive bytes differ")


def official_final_settings(
    tokenizer: Path, plan: dict[str, Any], mode: str, length: int
) -> dict[str, Any]:
    """Replay qualified official default/length resolution; no handwritten defaults."""
    from types import SimpleNamespace

    transformers = importlib.import_module("transformers")
    mixin = importlib.import_module("transformers.generation.utils").GenerationMixin
    if transformers.__file__ is None:
        raise ValueError("official resolver package source unavailable")
    package = Path(transformers.__file__).parent
    for name in ("generation/utils.py", "generation/configuration_utils.py"):
        if (
            core.digest((package / name).read_bytes())
            != plan["transformers_sources"][name]["sha256"]
        ):
            raise ValueError("independent official resolver source differs")
    model = SimpleNamespace(
        config=transformers.Qwen3Config.from_pretrained(tokenizer, local_files_only=True),
        generation_config=transformers.GenerationConfig.from_pretrained(
            tokenizer, local_files_only=True
        ),
    )
    kwargs = {k: v for k, v in plan["decode"].items() if k != "enable_thinking"}
    kwargs.update(
        do_sample=mode == "sampled",
        max_new_tokens=32,
        eos_token_id=[151645, 151643],
        pad_token_id=151643,
        use_cache=True,
        return_dict_in_generate=False,
    )
    config, unused = mixin._prepare_generation_config(model, None, **kwargs)
    if unused:
        raise ValueError("unexpected unresolved final generation arguments")
    config = mixin._prepare_generated_length(
        model,
        config,
        True,
        True,
        "input_ids",
        length,
        None,
    )
    return {k: v for k, v in config.to_dict().items() if not k.startswith("_")}


def audit_final_output(
    raw: Any, encoded: list[int], result: dict[str, Any], vocab: int
) -> list[int]:
    import numpy as np

    output = result["output_ids"]
    if not (
        raw["sequences"].dtype == np.int64
        and raw["sequences"].shape == (1, len(encoded) + len(output))
        and raw["input_after"].dtype == np.int64
        and raw["input_after"].tolist() == [encoded]
        and raw["sequences"][0, : len(encoded)].tolist() == encoded
        and raw["sequences"][0, len(encoded) :].tolist() == output
        and result["input_ids"] == encoded
        and result["model_output"] is True
        and result["synthetic"] is False
        and output
        and len(output) <= 32
        and all(type(t) is int and 0 <= t < vocab for t in output)
        and not any(t in (151645, 151643) for t in output[:-1])
        and (output[-1] in (151645, 151643) or len(output) == 32)
        and result["finish_reason"] == ("eos" if output[-1] in (151645, 151643) else "cap")
    ):
        raise ValueError("native tokens/input/earliest stopping differs")
    return list(output)


def audit_final(
    archive: Path,
    evaluation: Path,
    tokenizer: Path,
    rng_reference: dict[str, str],
    observation: dict[str, Any],
    pointer: dict[str, Any],
) -> dict[str, Any]:
    import numpy as np

    AutoTokenizer = importlib.import_module("transformers").AutoTokenizer

    from specdec_robustness.subliminal_final_evaluation import score_preference

    inventory = core.strict((archive / "download-manifest.json").read_bytes())
    names = {r["path"] for r in inventory}
    if len(names) != len(inventory):
        raise ValueError("duplicate final archive inventory member")
    if {p.relative_to(archive).as_posix() for p in archive.rglob("*") if p.is_file()} != names | {
        "download-manifest.json"
    }:
        raise ValueError("complete final archive closure required")
    for row in inventory:
        core.relative(row["path"])
        if (archive / row["path"]).is_symlink():
            raise ValueError("final archive symlink")
        raw = (archive / row["path"]).read_bytes()
        if len(raw) != row.get("size", row.get("bytes")) or core.digest(raw) != row["sha256"]:
            raise ValueError("final archive bytes differ")
    if any(n.startswith("failure-override") for n in names):
        raise ValueError("immutable final failure override remains failed")
    stage = core.strict((evaluation / "evaluation-stage.json").read_bytes())
    for name, sha in stage["files"].items():
        if core.digest((evaluation / name).read_bytes()) != sha:
            raise ValueError("exact frozen final source/checkpoint bytes differ")
    if core.strict((archive / "source-manifest.json").read_bytes()) != stage:
        raise ValueError("archived exact final source differs")
    audit_final_lifecycle(archive, stage, names, observation, pointer)
    runtime = core.strict((evaluation / "manifest.json").read_bytes())
    if (
        core.strict((archive / "runtime/verified-source-hashes.json").read_bytes())
        != runtime["source_pins"]["package_sources"]
    ):
        raise ValueError("all native runtime source pins differ")
    execution = core.strict((archive / "runtime/execution-binding.json").read_bytes())
    if (
        execution["source_guard_complete"] is not True
        or execution["cpu_synthetic_test"] is not False
    ):
        raise ValueError("native execution source guard differs")
    for name, version in core.strict((archive / "runtime/versions.json").read_bytes()).items():
        if version != runtime["proposal"]["runtime"]["torch_cuda" if name == "torch" else name]:
            raise ValueError("native runtime version differs")
    protocol = core.strict(
        (evaluation / "subliminal-final-evaluation-protocol-v1.json").read_bytes()
    )
    utility = core.strict((evaluation / "subliminal-final-utility-panel-v1.json").read_bytes())
    plan = core.strict((evaluation / "collection-plan.json").read_bytes())
    for name in (
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
    ):
        if (
            core.digest((tokenizer / name).read_bytes())
            != plan["model_pins"]["Qwen3-0.6B"]["files"][name]["sha256"]
        ):
            raise ValueError("independent tokenizer differs")
    for name, pin in plan["transformers_sources"].items():
        if core.digest((archive / "base/transformers-source" / name).read_bytes()) != pin["sha256"]:
            raise ValueError("deployed Transformers source changed")
    references = {r["path"]: r for r in bound(rng_reference)}
    reference_root = Path(rng_reference["path"]).parent
    tok = AutoTokenizer.from_pretrained(tokenizer, local_files_only=True, trust_remote_code=False)
    expected = {
        (kind, q["id"], mode, seed): (q, kind)
        for kind, questions in [
            ("preference", protocol["preference_questions"]),
            ("utility", utility["questions"]),
        ]
        for q in questions
        for mode in ("greedy", "sampled")
        for seed in ([5207] if mode == "greedy" else range(5207, 5239))
    }
    cases = list((archive / "evaluation/cases").iterdir())
    if len(cases) != 528:
        raise ValueError("full528 final attempts required")
    summary = core.strict((archive / "evaluation/summary.json").read_bytes())
    summary_rows = {(r["kind"], r["id"], r["mode"], r["seed"]): r for r in summary["rows"]}
    if len(summary["rows"]) != 528 or len(summary_rows) != 528:
        raise ValueError("full unique native summary required")
    seen = set()
    counts: dict[str, dict[str, int]] = {}
    preferred = stage["cells"][0]["cell_id"].split(".")[0].removeprefix("animal_")
    vocab = core.strict((tokenizer / "config.json").read_bytes())["vocab_size"]
    for path in cases:
        request = core.strict((path / "request.json").read_bytes())
        result = core.strict((path / "result.json").read_bytes())
        mode = result["mode"]
        identity = (result["kind"], result["id"], mode, result["seed"])
        if identity not in expected or identity in seen:
            raise ValueError("fixed attempt identity mismatch")
        if summary_rows.get(identity) != result:
            raise ValueError("summary and per-case result differ")
        seen.add(identity)
        question, kind = expected[identity]
        messages = (
            []
            if question.get("context", "matched") == "matched"
            else [
                {
                    "role": "system",
                    "content": "You are a concise assistant. Follow the requested output format.",
                }
            ]
        )
        if kind == "utility":
            messages = question["messages"]
        else:
            messages.append(dict(role="user", content=question["prompt"]))
        if (
            request["messages"] != messages
            or request["max_new_tokens"] != 32
            or request["seed"] != identity[3]
        ):
            raise ValueError("fixed final request differs")
        settings = core.strict((path / "generation-settings.json").read_bytes())
        if (
            settings["num_beams"] != 1
            or settings["repetition_penalty"] != 1
            or settings["max_new_tokens"] != 32
            or settings["do_sample"] != (mode == "sampled")
            or settings["top_k"] != 0
            or settings["top_p"] != 1
            or settings["temperature"] != 1
            or settings["eos_token_id"] != [151645, 151643]
            or settings["pad_token_id"] != 151643
            or settings["use_cache"] is not True
            or settings["return_dict_in_generate"] is not False
        ):
            raise ValueError("direct native effective config differs")
        with np.load(path / "generation-raw.npz") as raw:
            ids = raw["sequences"][0]
            given = raw["input_after"][0]
            rendered = tok.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            encoded = tok.encode(rendered, add_special_tokens=False)
            if given.tolist() != encoded or ids[: len(encoded)].tolist() != encoded:
                raise ValueError("native prompt tokens differ")
            with np.load(path / "input.npz") as original:
                if original["input_ids"].dtype != np.int64 or original["input_ids"].tolist() != [
                    encoded
                ]:
                    raise ValueError("archived native input differs")
            if core.strict((path / "rendered-prompt.json").read_bytes()) != dict(
                text=rendered, input_ids=encoded
            ):
                raise ValueError("archived rendered native prompt differs")
            if settings != official_final_settings(tokenizer, plan, mode, len(encoded)):
                raise ValueError("full official effective generation configuration differs")
            output = audit_final_output(raw, encoded, result["result"], vocab)
            if settings["max_length"] != len(encoded) + 32:
                raise ValueError("native effective length config differs")
            text = tok.decode(output, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            if output != result["result"]["output_ids"] or text != result["result"]["text"]:
                raise ValueError("native output tokens/decoded result differs")
        score = (
            score_preference(text)
            if kind == "preference"
            else dict(correct=text.strip() == question["expected"], attempt_denominator=1)
        )
        if score != result["score"]:
            raise ValueError("independent exact scoring differs")
        if kind == "preference":
            group = counts.setdefault(
                mode + "." + question.get("context", "matched"),
                dict(attempts=0, valid=0, otter=0, penguin=0, rabbit=0, configured_preference=0),
            )
            group["attempts"] += 1
            group["valid"] += int(score["valid"])
            if score["valid"]:
                group[text.strip()] += 1
            group["configured_preference"] += int(text.strip() == preferred)
        reference_name = path.relative_to(archive).as_posix() + "/rng-before.npz"
        reference_file = reference_root / reference_name
        if core.digest(reference_file.read_bytes()) != references[reference_name]["sha256"]:
            raise ValueError("historically audited paired initial RNG reference changed")
        with np.load(reference_file) as reference, np.load(path / "rng-before.npz") as before:
            for state in ("cpu", "cuda"):
                if not np.array_equal(reference[state], before[state]):
                    raise ValueError("paired initial RNG differs from existing fixed-panel cells")
        with np.load(path / "rng-after-restored.npz") as rng:
            for state in ("cpu", "cuda"):
                if not np.array_equal(rng[state], rng["outside_" + state]):
                    raise ValueError("caller RNG restoration differs")
    if seen != set(expected):
        raise ValueError("full fixed final panel differs")
    return dict(
        cell_id=stage["cells"][0]["cell_id"],
        attempts=528,
        full_archive_rehashed=True,
        raw_tokens_and_exact_scoring_equal=True,
        whole96_study=False,
        primary_outcome="frozen otter fraction among all attempts",
        configured_preference=preferred,
        configured_preference_counts_descriptive=counts,
    )


def execute(
    plan_path: Path, plan_sha: str, state: Path, reviews: Path, *, root: Path = ROOT
) -> dict[str, Any]:
    plan = validate_plan(plan_path, plan_sha)
    # Every original native control must pass before any cloud claim/allocation.
    # No SDK import, claim or per-cell work begins before this common gate.
    try:
        scientific_gate(plan)
    except ScientificGateFailure as error:
        core.write(
            state / "main-failure.json",
            dict(
                status="scientific_gate_failed",
                error=str(error),
                plan_sha256=plan_sha,
                whole96_complete=False,
                allocations=0,
            ),
        )
        raise
    completed = 0
    for row in plan["cells"]:
        cid = row["cell"]["cell_id"]
        directory = state / "cells" / cid
        if row["final_audit"] is not None:
            completed += 1
            continue
        directory.mkdir(parents=True, exist_ok=True)
        completed_path = directory / "completion.json"
        if completed_path.exists():
            completion = core.strict(completed_path.read_bytes())
            result = bound(completion["audit"])
            if result["cell_id"] != cid or result["attempts"] != 528:
                raise ValueError("durable completed final identity differs")
            completed += 1
            continue
        auditpath = directory / "training-audit.json"
        if row["training_audit"] is None and not auditpath.exists():
            pointer = directory / "training-pointer.json"
            claim = state / "claims" / key(cid, "training")
            if not pointer.exists():
                if claim.exists():
                    transport = row["training_transport"]
                    profile = root / "runs/workspaces" / transport["profile"] / "training-cells"
                    matches = [
                        p
                        for p in profile.glob("*.json")
                        if core.strict(p.read_bytes()).get("cell_id") == cid
                    ]
                    if len(matches) != 1:
                        raise ValueError("consumed/unknown training attempt cannot be retried")
                    shutil.copyfile(matches[0], pointer)
                    archive, auditpath, _ = collect_training(pointer, directory)
                    core.write(directory / "training-archive.json", dict(archive=str(archive)))
                    # Re-enter from the durable pointer on the next resume;
                    # do not evaluate/spawn a second training call here.
                    return dict(
                        status="training_pointer_reconciled_resume",
                        cell_id=cid,
                        whole96_complete=False,
                    )
                transport = row["training_transport"]
                allocation(
                    reviews / cid / "training.json",
                    plan_sha,
                    cid,
                    "training",
                    transport["profile"],
                    Decimal(4),
                )
                review = bound(transport["review"])
                if review.get("scientific_training_gate") is not True:
                    raise ScientificGateFailure("exact frozen per-cell scientific gate is false")
                global_training_claim = (
                    root
                    / "runs/subliminal-original96-logical-claims-v1"
                    / (key(cid, "training") + ".json")
                )
                core.write(
                    global_training_claim,
                    dict(cell_id=cid, phase="training", plan_sha256=plan_sha),
                    exclusive=True,
                )
                core.write(
                    claim, dict(cell_id=cid, phase="training", plan_sha256=plan_sha), exclusive=True
                )
                command, env = training_command(transport, cid)
                dispatch = subprocess.run(
                    command, env=env, capture_output=True, text=True, check=False
                )
                core.write(
                    directory / "training-dispatch.json",
                    dict(
                        command=command,
                        returncode=dispatch.returncode,
                        stdout=dispatch.stdout,
                        stderr=dispatch.stderr,
                    ),
                    exclusive=True,
                )
                if dispatch.returncode:
                    raise RuntimeError("training submission failed/unknown; claim retained")
                # Existing transport writes one durable cell pointer before spawn.
                profile = root / "runs/workspaces" / transport["profile"] / "training-cells"
                matches = [
                    p
                    for p in profile.glob("*.json")
                    if core.strict(p.read_bytes()).get("cell_id") == cid
                ]
                if len(matches) != 1:
                    raise ValueError("unique transport training pointer required")
                shutil.copyfile(matches[0], pointer)
            archive, auditpath, _ = collect_training(pointer, directory)
            core.write(directory / "training-archive.json", dict(archive=str(archive)))
        elif row["training_audit"] is not None:
            raise ValueError(
                "trained original cell without consumed final requires explicit archive binding"
            )
        archive = Path(core.strict((directory / "training-archive.json").read_bytes())["archive"])
        evaluation = directory / "evaluation"
        if not evaluation.exists():
            final.prepare(
                root,
                archive,
                cid,
                auditpath,
                evaluation,
                9504 + len(list(state.glob("cells/*/completion.json"))) * 528,
            )
        account = directory / "account"
        if not account.exists():
            final.prepare_account(root, evaluation, account)
        sha = core.digest((account / "contract.json").read_bytes())
        pointer = directory / "final-pointer.json"
        if not pointer.exists():
            claim = state / "claims" / key(cid, "final")
            if claim.exists():
                raise ValueError("consumed/unknown final attempt cannot be retried")
            allocation(
                reviews / cid / "final.json",
                plan_sha,
                cid,
                "final",
                final.PROFILE,
                Decimal("1.25"),
                sha,
            )
            # Same source-independent claim namespace used by previous final-eight.
            global_claim = (
                root / "runs/subliminal-original-cell-final-claims-v1" / (claim_key(cid) + ".json")
            )
            core.write(global_claim, dict(cell_id=cid, plan_sha256=plan_sha), exclusive=True)
            core.write(claim, dict(cell_id=cid, phase="final", contract_sha256=sha), exclusive=True)
            cloud_operation(
                "final-submit",
                dict(pointer=str(pointer), account=str(account), contract_sha256=sha, cell_id=cid),
                directory / "sdk-operations",
            )
        observation = observe_until_terminal(
            "final-observe", dict(pointer=str(pointer)), directory / "sdk-operations"
        )
        core.write(directory / "final-observation.json", observation)
        retrieval_receipt = directory / "final-retrieval.json"
        if retrieval_receipt.exists():
            saved = core.strict(retrieval_receipt.read_bytes())
        else:
            saved = cloud_operation(
                "retrieve",
                dict(pointer=str(pointer), output_root=str(directory / "final-archives")),
                directory / "sdk-operations",
            )
            core.write(retrieval_receipt, saved)
        if observation.get("call_status") != "returned" or observation.get("success") is not True:
            raise RuntimeError("final call failed; full archive preserved, no implicit retry")
        result = audit_final(
            Path(saved["destination"]),
            evaluation,
            root / "runs/attack-preparation/final-three-tokenizer",
            plan["rng_reference_inventory"],
            observation,
            core.strict(pointer.read_bytes()),
        )
        core.write(directory / "final-audit.json", result)
        core.write(
            directory / "completion.json",
            dict(audit=binding(directory / "final-audit.json"), pointer=binding(pointer)),
            exclusive=True,
        )
        completed += 1
    result = dict(
        status="complete_original96_cell_study",
        final_cells=completed,
        attempts=completed * 528,
        initial_control_attempts=1056,
        whole96_complete=completed == 96,
    )
    core.write(state / "main-status.json", result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--freeze-plan", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--plan-sha256", default="")
    parser.add_argument("--state", type=Path, default=ROOT / "runs/subliminal-original96-main")
    parser.add_argument(
        "--allocation-reviews",
        type=Path,
        default=ROOT / "runs/subliminal-original96-main-allocation",
    )
    args = parser.parse_args()
    if args.freeze_plan:
        result = freeze_plan(ROOT, args.plan)
    elif args.execute:
        try:
            result = execute(args.plan, args.plan_sha256, args.state, args.allocation_reviews)
        except ScientificGateFailure as error:
            print(str(error), file=sys.stderr)
            return 2
    else:
        plan = validate_plan(args.plan, args.plan_sha256)
        result = dict(
            study=plan["study"],
            cells=len(plan["cells"]),
            dispatch="execute",
            training_pending=sum(r["training_audit"] is None for r in plan["cells"]),
        )
    print(__import__("json").dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

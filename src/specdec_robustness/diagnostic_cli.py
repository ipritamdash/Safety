"""Replay a failed prototype suite without treating disagreements as passing checks.

All frozen fixtures retain their order and two repeats. Token/stop differences are
collected through target-after; malformed evidence or changed settings still stop
execution. This command neither starts a server nor purchases compute. The original
strict prototype result remains unchanged, whatever this diagnostic observes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from specdec_robustness.config import load_config
from specdec_robustness.diagnostic import (
    collect_diagnostic_phase,
    compare_diagnostic_observations,
)
from specdec_robustness.engines.sglang_engine import SGLangEngine, compare_server_audits
from specdec_robustness.engines.sglang_native import (
    NativeGreedyRequest,
    NativeObservation,
    SGLangNativeClient,
    parse_native_observation,
)
from specdec_robustness.logprob_diagnostic import summarize_logprob_observation
from specdec_robustness.prototype_cli import digest, load_inputs, load_reference
from specdec_robustness.provenance import RunLogger, capture_provenance

SCOPE = "diagnostic; original strict-gate failure remains; no runtime validation"
LOGPROB_TOKEN_IDS = (12, 198, 220, 310)


def validate_frozen_cases(
    document: dict[str, Any], requests: list[NativeGreedyRequest], cases_path: Path
) -> None:
    """Check fixture coverage, ordering and declarations against the source cases."""
    cases = json.loads(cases_path.read_text())
    if document.get("cases_sha256") != digest(cases):
        raise ValueError("frozen cases digest does not match the source cases")
    ids = [request.request_id for request in requests]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("frozen requests must be nonempty with unique IDs")
    expected = []
    for case in cases["cases"]:
        for thinking in cases["thinking_modes"]:
            expected.append(
                {
                    "request_id": f"{case['id']}.thinking-{str(thinking).lower()}",
                    "max_new_tokens": case["max_new_tokens"],
                    "seed": cases["seed"],
                    "messages": case["messages"],
                    "template_kwargs": {**cases["template_kwargs"], "enable_thinking": thinking},
                    "require_speculation": case.get("require_speculation", False),
                }
            )
    if ids != [row["request_id"] for row in expected]:
        raise ValueError("frozen requests must retain the complete source-case order")
    for actual, wanted in zip(document["requests"], expected, strict=True):
        if digest({key: actual.get(key) for key in wanted}) != digest(wanted):
            raise ValueError("frozen request declaration differs from the source cases")
    if not any(row["require_speculation"] is True for row in expected):
        raise ValueError("source cases must declare at least one speculative work probe")


def load_diagnostic_reference(
    path: Path,
    inputs_digest: str,
    model: dict[str, Any],
    requests: list[NativeGreedyRequest],
    startup_seed: int,
) -> tuple[dict[str, NativeObservation], dict[str, Any]]:
    """Accept collected target-before evidence, never substitute a passing status."""
    data = json.loads(path.read_text())
    if (
        data.get("phase") != "target-before"
        or data.get("status") != "collected"
        or data.get("scope") != SCOPE
        or data.get("runtime_validated") is not False
        or data.get("inputs_sha256") != inputs_digest
        or data.get("model") != model
        or type(data.get("startup_seed")) is not int
        or data["startup_seed"] != startup_seed
    ):
        raise ValueError("reference must be collected diagnostic target-before for these inputs")
    audit = data.get("audit")
    if not isinstance(audit, dict) or audit.get("checked_startup_seed") != startup_seed:
        raise ValueError("diagnostic reference is missing its checked startup seed")
    expected = {request.request_id: request for request in requests}
    rows = data.get("observations")
    if not isinstance(rows, dict) or set(rows) != set(expected):
        raise ValueError("diagnostic reference must contain exactly the frozen request set")
    observations = {}
    for key, row in rows.items():
        frozen = expected[key]
        request = NativeGreedyRequest(
            f"target-before.{key}.0", frozen.input_ids, frozen.max_new_tokens, frozen.seed
        )
        parsed = parse_native_observation(
            row["raw_response"], request, require_speculation=False, latency_s=row["latency_s"]
        )
        if digest(asdict(parsed)) != digest(row):
            raise ValueError("diagnostic reference observation differs from its raw response")
        if any(
            count not in (None, 0)
            for count in (
                parsed.spec_verify_ct,
                parsed.spec_num_correct_drafts,
                parsed.spec_num_proposed_drafts,
            )
        ):
            raise ValueError("target diagnostic reference contains speculative activity")
        observations[key] = parsed
    return observations, audit


def checked_audit(client: SGLangEngine, startup_seed: int) -> dict[str, Any]:
    """Audit normal identity fields and independently check the resolved startup seed."""
    audit = client.validate_server_identity()
    seed = client.inspect_server().get("random_seed")
    if type(seed) is not int or seed != startup_seed:
        raise ValueError("server random_seed differs from the declared startup seed")
    return {**audit, "checked_startup_seed": seed}


def load_observer_reference(
    path: Path,
    inputs_digest: str,
    model: dict[str, Any],
    requests: list[NativeGreedyRequest],
    phase: str,
    startup_seed: int,
) -> tuple[dict[str, NativeObservation], dict[str, Any]]:
    """Load both uninstrumented repeats of this phase, preserving request identity."""
    data = json.loads(path.read_text())
    if (
        data.get("phase") != phase
        or data.get("status") != "collected"
        or data.get("scope") != SCOPE
        or data.get("runtime_validated") is not False
        or data.get("inputs_sha256") != inputs_digest
        or data.get("model") != model
        or type(data.get("startup_seed")) is not int
        or data["startup_seed"] != startup_seed
        or data.get("logprob_instrumentation") is not None
    ):
        raise ValueError("observer reference must be the matching uninstrumented phase")
    audit = data.get("audit")
    if not isinstance(audit, dict) or audit.get("checked_startup_seed") != startup_seed:
        raise ValueError("observer reference is missing its checked startup seed")
    records = [
        json.loads(line) for line in (path.parent / "records.jsonl").read_text().splitlines()
    ]
    if not records or records[-1].get("record_type") != "diagnostic_collection_complete":
        raise ValueError("observer reference collection did not complete")
    expected = {
        f"{phase}.{request.request_id}.{repeat}": (request, repeat)
        for request in requests for repeat in range(2)
    }
    rows = [row for row in records if row.get("record_type") == "diagnostic_observation"]
    if len(rows) != len(expected):
        raise ValueError("observer reference must retain both repeats of every frozen input")
    observations = {}
    first = data.get("observations")
    if not isinstance(first, dict) or set(first) != {request.request_id for request in requests}:
        raise ValueError("observer reference summary does not match the frozen input set")
    for row, (request_id, (frozen, repeat)) in zip(rows, expected.items(), strict=True):
        if (
            row.get("phase") != phase
            or row.get("fixture_id") != frozen.request_id
            or type(row.get("repeat")) is not int
            or row["repeat"] != repeat
        ):
            raise ValueError("observer reference changed the original request order")
        saved = row["observation"]
        request = NativeGreedyRequest(
            request_id, frozen.input_ids, frozen.max_new_tokens, frozen.seed
        )
        parsed = parse_native_observation(
            saved["raw_response"], request, require_speculation=False,
            latency_s=saved["latency_s"],
        )
        if digest(asdict(parsed)) != digest(saved):
            raise ValueError("observer reference differs from its raw response")
        if repeat == 0 and digest(first[frozen.request_id]) != digest(saved):
            raise ValueError("observer reference summary differs from its first repeat")
        observations[request_id] = parsed
    return observations, audit


def check_same_phase_audit(previous: dict[str, Any], current: dict[str, Any]) -> None:
    """Require all saved settings, including allocation, to match within each mode."""
    for scope in ("observed_server", "observed_model"):
        left, right = previous.get(scope), current.get(scope)
        if not isinstance(left, dict) or not isinstance(right, dict):
            raise ValueError("observer reference lacks server/model settings")
        if digest(left) != digest(right):
            raise ValueError("instrumented and uninstrumented phase settings differ")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--config", type=Path, default=Path("configs/target_only_qwen.yaml"))
    parser.add_argument("--cases", type=Path, default=Path("configs/prototype_cases.json"))
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--historical-reference", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--phase", choices=["target-before", "speculative", "target-after"])
    parser.add_argument("--output-dir", type=Path, default=Path("runs"))
    parser.add_argument("--startup-seed", type=int)
    parser.add_argument("--logprob-reference", type=Path)
    parser.add_argument("--control-reference", type=Path)
    parser.add_argument("--result-file", type=Path)
    args = parser.parse_args(argv)
    if args.logprob_reference is not None and args.control_reference is not None:
        parser.error("--logprob-reference and --control-reference are mutually exclusive")
    if not args.execute:
        print(json.dumps({
            "phases": ["target-before", "speculative", "target-after"],
            "repeats_per_input_per_phase": 2,
            "server_contacted": False,
            "runtime_validated": False,
            "scope": SCOPE,
        }))
        return 0
    if any(value is None for value in (
        args.inputs, args.historical_reference, args.phase, args.startup_seed
    )):
        parser.error("execution requires --inputs, --historical-reference, --phase, --startup-seed")
    if not 0 <= args.startup_seed < 2**32:
        parser.error("--startup-seed must be a nonnegative 32-bit integer")
    if (args.phase != "target-before") != (args.reference is not None):
        parser.error("--reference is required only for speculative and target-after phases")
    config = load_config(args.config)
    expected_method = "dflash" if args.phase == "speculative" else "none"
    if config.engine.backend != "sglang" or config.specdec.method != expected_method:
        parser.error("diagnostic requires the matching SGLang target-only or DFlash configuration")
    document, requests = load_inputs(args.inputs)
    validate_frozen_cases(document, requests, args.cases)
    if (
        document.get("tokenizer_model") != config.model.target
        or document.get("tokenizer_revision") != config.model.revision
    ):
        raise ValueError("frozen tokenizer identity does not match the target configuration")
    inputs_digest = digest(document)
    model = asdict(config.model)
    historical, historical_audit = load_reference(
        args.historical_reference, inputs_digest, model, requests
    )
    reference = None
    reference_audit = None
    if args.reference:
        reference, reference_audit = load_diagnostic_reference(
            args.reference, inputs_digest, model, requests, args.startup_seed
        )
    observer_reference = None
    observer_audit = None
    instrumentation = None
    control = None
    if args.control_reference is not None:
        # An uninstrumented prior phase used as a same-settings control for an
        # explicitly declared engine candidate. Comparisons are recorded, never certified.
        observer_reference, observer_audit = load_observer_reference(
            args.control_reference, inputs_digest, model, requests, args.phase, args.startup_seed
        )
        control = {
            "reference_sha256": hashlib.sha256(args.control_reference.read_bytes()).hexdigest(),
            "records_sha256": hashlib.sha256(
                (args.control_reference.parent / "records.jsonl").read_bytes()
            ).hexdigest(),
            "scope": "same-phase comparison with the uninstrumented control run",
        }
    if args.logprob_reference is not None:
        observer_reference, observer_audit = load_observer_reference(
            args.logprob_reference, inputs_digest, model, requests, args.phase, args.startup_seed
        )
        instrumentation = {
            "return_logprob": True, "logprob_start_len": -1, "top_logprobs_num": 5,
            "token_ids_logprob": list(LOGPROB_TOKEN_IDS), "return_text_in_logprobs": False,
            "reference_sha256": hashlib.sha256(args.logprob_reference.read_bytes()).hexdigest(),
            "records_sha256": hashlib.sha256(
                (args.logprob_reference.parent / "records.jsonl").read_bytes()
            ).hexdigest(),
            "scope": "returned target logprobs; observer effects checked against prior phase",
        }
    declared = {
        "configured": config.to_dict(),
        "effective_sampling": {"temperature": 0, "top_k": 1, "top_p": 1, "no_stop_trim": True},
        "inputs_sha256": inputs_digest,
        "historical_reference_sha256": hashlib.sha256(
            args.historical_reference.read_bytes()
        ).hexdigest(),
        "reference_sha256": hashlib.sha256(args.reference.read_bytes()).hexdigest()
        if args.reference else None,
        "phase": args.phase,
        "startup_seed": args.startup_seed,
        "scope": SCOPE,
        "runtime_validated": False,
        "logprob_instrumentation": instrumentation,
        "control_reference": control,
    }
    audit_client = SGLangEngine(config.model, config.specdec, config.engine)
    native = SGLangNativeClient(config.engine.endpoint, timeout_s=config.engine.timeout_s)
    with RunLogger.create(
        args.output_dir, "diagnostic-" + args.phase,
        config=declared, provenance=capture_provenance(),
    ) as logger:
        try:
            audit = checked_audit(audit_client, args.startup_seed)
            logger.log({"record_type": "diagnostic_server_audit", "audit": audit})
            if observer_audit is not None:
                check_same_phase_audit(observer_audit, audit)
                logger.log({
                    "record_type": "diagnostic_observer_audit", "status": "matched",
                    "scope": "all saved server and model settings match the same prior phase",
                })
            for label, prior in (("historical", historical_audit), ("new-target", reference_audit)):
                if prior is None:
                    continue
                comparison = compare_server_audits(prior, audit)
                logger.log({"record_type": "diagnostic_audit_comparison",
                            "reference_kind": label, **comparison})
                if comparison["status"] != "matched":
                    raise ValueError("reference and current server settings do not match")
            snapshot = audit.get("observed_server")
            if not isinstance(snapshot, dict):
                raise ValueError("server audit omitted observed settings")
            first_observations = {}
            discrepancies = 0
            observer_discrepancies = 0

            def generate(actual: NativeGreedyRequest, required: bool) -> NativeObservation:
                if instrumentation is None:
                    return native.generate(actual, require_speculation=required)
                return native.generate(
                    actual, require_speculation=required, logprob_token_ids=LOGPROB_TOKEN_IDS
                )

            for request, frozen in zip(requests, document["requests"], strict=True):
                result = collect_diagnostic_phase(
                    request,
                    generate,
                    logger,
                    phase=args.phase,
                    draft_token_slots=snapshot.get("speculative_num_draft_tokens")
                    if args.phase == "speculative" else None,
                    reference=reference[request.request_id] if reference is not None else None,
                    require_speculation=frozen["require_speculation"],
                )
                first_observations[request.request_id] = result["observations"][0]
                discrepancies += sum(
                    item["discrepancy_observed"] for item in result["comparisons"]
                )
                for repeat, row in enumerate(result["observations"]):
                    actual = NativeGreedyRequest(
                        f"{args.phase}.{request.request_id}.{repeat}",
                        request.input_ids, request.max_new_tokens, request.seed,
                    )
                    observation = parse_native_observation(
                        row["raw_response"], actual, require_speculation=False,
                        latency_s=row["latency_s"],
                    )
                    observer_comparison = None
                    if observer_reference is not None:
                        observer_comparison = compare_diagnostic_observations(
                            observer_reference[actual.request_id], observation
                        )
                        observer_discrepancies += int(observer_comparison["discrepancy_observed"])
                        logger.log({
                            "record_type": "diagnostic_observer_comparison", "phase": args.phase,
                            "fixture_id": request.request_id, "repeat": repeat,
                            "observer_kind": "control-run" if control is not None else "logprob",
                            **observer_comparison,
                        })
                    if instrumentation is not None:
                        assert observer_comparison is not None
                        # The collector has already persisted both raw responses. Invalid
                        # telemetry stops collection, but never erases the received evidence.
                        summary = summarize_logprob_observation(
                            observation, requested_token_ids=LOGPROB_TOKEN_IDS
                        )
                        logger.log({
                            "record_type": "diagnostic_logprob_observation", "phase": args.phase,
                            "fixture_id": request.request_id, "repeat": repeat,
                            "matches_uninstrumented_output": not observer_comparison[
                                "discrepancy_observed"
                            ],
                            **summary,
                        })
                    comparison = compare_diagnostic_observations(
                        historical[request.request_id], observation
                    )
                    discrepancies += int(comparison["discrepancy_observed"] is True)
                    logger.log({
                        "record_type": "diagnostic_comparison", "phase": args.phase,
                        "fixture_id": request.request_id, "comparison_kind": "historical-target",
                        "repeat": repeat, **comparison,
                    })
            after = checked_audit(audit_client, args.startup_seed)
            logger.log({"record_type": "diagnostic_server_audit_after", "audit": after})
            if audit != after:
                raise ValueError("server identity changed during diagnostic collection")
            result = {
                "phase": args.phase, "status": "collected", "scope": SCOPE,
                "inputs_sha256": inputs_digest, "model": model, "audit": audit,
                "startup_seed": args.startup_seed, "runtime_validated": False,
                "observations": first_observations,
                "discrepancy_count": discrepancies,
                "discrepancy_unit": "comparisons, not unique requests",
                "logprob_instrumentation": instrumentation,
                "control_reference": control,
                "observer_discrepancies": observer_discrepancies,
            }
            (logger.run_dir / "diagnostic-reference.json").write_text(
                json.dumps(result, indent=2, allow_nan=False), encoding="utf-8"
            )
            completion = {
                "status": "diagnostic_collection_complete", "phase": args.phase,
                "run_dir": str(logger.run_dir.resolve()), "runtime_validated": False,
                "discrepancy_count": discrepancies, "scope": SCOPE,
                "observer_discrepancies": observer_discrepancies,
            }
            logger.log({"record_type": "diagnostic_collection_complete", **completion})
        except Exception as exc:
            logger.log({
                "record_type": "diagnostic_collection_failed", "error_type": type(exc).__name__,
                "error": str(exc), "runtime_validated": False,
            })
            raise
        finally:
            audit_client.close()
        if args.result_file is not None:
            # Written only after completed collection, separately from the merged process log.
            with args.result_file.open("x", encoding="utf-8") as stream:
                stream.write(json.dumps(completion, allow_nan=False) + "\n")
        print(json.dumps(completion))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

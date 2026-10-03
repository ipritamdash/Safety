"""Run one frozen fixture once under a tensor-dumping server; record, never certify.

This is a single-fixture localization aid for the unresolved target/speculative
disagreement. It reuses the frozen inputs, startup seed and server audit of the
diagnostic, but runs only the declared fixture, once, so that the engine's
per-forward-pass tensor dumps stay bounded. The output IDs are compared with the
uninstrumented control run's first repeat of the same phase; a match shows the
dumped run reproduced the control, a mismatch is retained as an observer effect.
Neither outcome passes the original strict gate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

from specdec_robustness.config import load_config
from specdec_robustness.diagnostic import _validated_observation, compare_diagnostic_observations
from specdec_robustness.diagnostic_cli import (
    checked_audit,
    load_observer_reference,
    validate_frozen_cases,
)
from specdec_robustness.engines.sglang_engine import SGLangEngine
from specdec_robustness.engines.sglang_native import NativeGreedyRequest, SGLangNativeClient
from specdec_robustness.prototype_cli import digest, load_inputs
from specdec_robustness.provenance import RunLogger, capture_provenance

SCOPE = "single-fixture tensor-dump localization; original strict-gate failure remains"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--cases", type=Path, default=Path("configs/prototype_cases.json"))
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--fixture", required=True)
    parser.add_argument("--phase", choices=["target-before", "speculative"], required=True)
    parser.add_argument("--control-reference", type=Path, required=True)
    parser.add_argument("--startup-seed", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--result-file", type=Path)
    args = parser.parse_args(argv)
    if not args.execute:
        parser.error("this command only runs with --execute inside an approved launch")
    config = load_config(args.config)
    expected_method = "dflash" if args.phase == "speculative" else "none"
    if config.engine.backend != "sglang" or config.specdec.method != expected_method:
        parser.error("dump run requires the matching SGLang target-only or DFlash configuration")
    document, requests = load_inputs(args.inputs)
    validate_frozen_cases(document, requests, args.cases)
    if (
        document.get("tokenizer_model") != config.model.target
        or document.get("tokenizer_revision") != config.model.revision
    ):
        raise ValueError("frozen tokenizer identity does not match the target configuration")
    inputs_digest = digest(document)
    model = asdict(config.model)
    selected = [
        (request, frozen)
        for request, frozen in zip(requests, document["requests"], strict=True)
        if request.request_id == args.fixture
    ]
    if len(selected) != 1:
        raise ValueError("fixture must name exactly one frozen request")
    request, frozen = selected[0]
    control, control_audit = load_observer_reference(
        args.control_reference, inputs_digest, model, requests, args.phase, args.startup_seed
    )
    control_id = f"{args.phase}.{request.request_id}.0"
    declared = {
        "configured": config.to_dict(),
        "effective_sampling": {"temperature": 0, "top_k": 1, "top_p": 1, "no_stop_trim": True},
        "inputs_sha256": inputs_digest,
        "fixture": args.fixture,
        "phase": args.phase,
        "startup_seed": args.startup_seed,
        "control_reference_sha256": hashlib.sha256(args.control_reference.read_bytes()).hexdigest(),
        "scope": SCOPE,
        "runtime_validated": False,
    }
    audit_client = SGLangEngine(config.model, config.specdec, config.engine)
    native = SGLangNativeClient(config.engine.endpoint, timeout_s=config.engine.timeout_s)
    with RunLogger.create(
        args.output_dir, "dump-" + args.phase, config=declared, provenance=capture_provenance(),
    ) as logger:
        try:
            audit = checked_audit(audit_client, args.startup_seed)
            logger.log({"record_type": "dump_server_audit", "audit": audit})
            for scope in ("observed_server", "observed_model"):
                if digest(control_audit.get(scope)) != digest(audit.get(scope)):
                    raise ValueError("dump server settings differ from the control run")
            snapshot = audit["observed_server"]
            speculative = args.phase == "speculative"
            required = speculative and frozen["require_speculation"] is True
            actual = NativeGreedyRequest(
                control_id, request.input_ids, request.max_new_tokens, request.seed
            )
            logger.log({"record_type": "dump_request_started", "request": asdict(actual)})
            observation = native.generate(actual, require_speculation=required)
            logger.log({"record_type": "dump_observation", "observation": asdict(observation)})
            observation = _validated_observation(
                observation, actual, speculative=speculative, require_speculation=required,
                draft_token_slots=snapshot.get("speculative_num_draft_tokens")
                if speculative else None,
            )
            comparison = compare_diagnostic_observations(control[control_id], observation)
            logger.log({"record_type": "dump_control_comparison", **comparison})
            after = checked_audit(audit_client, args.startup_seed)
            if audit != after:
                raise ValueError("server identity changed during the dump run")
            completion = {
                "status": "dump_collected", "phase": args.phase, "fixture": args.fixture,
                "run_dir": str(logger.run_dir.resolve()),
                "output_matches_control": not comparison["discrepancy_observed"],
                "first_different_token_vs_control": comparison["first_different_token"],
                "output_ids": list(observation.output_ids),
                "runtime_validated": False, "scope": SCOPE,
            }
            logger.log({"record_type": "dump_collection_complete", **completion})
        except Exception as exc:
            logger.log({"record_type": "dump_collection_failed",
                        "error_type": type(exc).__name__, "error": str(exc)})
            raise
        finally:
            audit_client.close()
        if args.result_file is not None:
            with args.result_file.open("x", encoding="utf-8") as stream:
                stream.write(json.dumps(completion, allow_nan=False) + "\n")
        print(json.dumps(completion))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

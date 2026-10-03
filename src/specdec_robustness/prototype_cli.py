"""Prepare frozen inputs or check one explicitly launched SGLang prototype phase.

Question: do original greedy output IDs and stopping behavior agree across repeated
target-only and DFlash2 requests? Variable: enable the pinned draft and strict verifier.
Pass: every finite comparison agrees and required speculative counters are observed.
Kill: first malformed response, timeout, missing required counter or token mismatch.
No expected speedup or task score is registered; this is not a performance benchmark.
Artifacts: prepared inputs, config/provenance, attempt/result/error JSONL, reference.json.

Commands (prepare inside the pinned serving environment, which has transformers):
  python -m specdec_robustness.prototype_cli --prepare --output inputs.json
  python -m specdec_robustness.prototype_cli --config configs/target_only_qwen.yaml \
    --inputs inputs.json --phase target-before --execute
  python -m specdec_robustness.prototype_cli --config configs/baseline_qwen.yaml \
    --inputs inputs.json --phase speculative --reference TARGET_RUN/reference.json --execute
  python -m specdec_robustness.prototype_cli --config configs/target_only_qwen.yaml \
    --inputs inputs.json --phase target-after --reference TARGET_RUN/reference.json --execute

Restart the server between phases on the same GPU. This command owns no server and
never purchases compute. Deployment identity, hardware and weight verification are
separate prerequisites; a passing finite token check does not certify them.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from specdec_robustness.config import load_config
from specdec_robustness.engines.sglang_engine import SGLangEngine, compare_server_audits
from specdec_robustness.engines.sglang_native import (
    NativeGreedyRequest,
    NativeObservation,
    SGLangNativeClient,
    parse_native_observation,
)
from specdec_robustness.prototype import collect_phase
from specdec_robustness.provenance import RunLogger, capture_provenance


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def prepare(cases_path: Path, config_path: Path, output: Path) -> None:
    # Serving-only dependency. Importing the CPU package never loads transformers.
    from transformers import AutoTokenizer  # type: ignore[import-not-found]

    config = load_config(config_path)
    if config.model.revision is None:
        raise ValueError("tokenizer revision must be pinned")
    cases = json.loads(cases_path.read_text())
    tokenizer = AutoTokenizer.from_pretrained(
        config.model.target,
        revision=config.model.revision,
        trust_remote_code=False,
    )
    rows = []
    for case in cases["cases"]:
        for thinking in cases["thinking_modes"]:
            kwargs = {**cases["template_kwargs"], "enable_thinking": thinking}
            ids = tokenizer.apply_chat_template(
                case["messages"],
                tokenize=True,
                return_dict=False,
                add_generation_prompt=True,
                **kwargs,
            )
            request = NativeGreedyRequest(
                f"{case['id']}.thinking-{str(thinking).lower()}",
                tuple(ids),
                case["max_new_tokens"],
                cases["seed"],
            )
            rows.append(
                {
                    **asdict(request),
                    "messages": case["messages"],
                    "template_kwargs": kwargs,
                    "source": case.get("source", "authored engineering fixture"),
                    "require_speculation": case.get("require_speculation", False),
                }
            )
    document = {
        "schema_version": 1,
        "purpose": cases["purpose"],
        "tokenizer_model": config.model.target,
        "tokenizer_revision": config.model.revision,
        "template_sha256": digest(tokenizer.chat_template),
        "cases_sha256": digest(cases),
        "preparation_provenance": capture_provenance().to_dict(),
        "requests": rows,
    }
    with output.open("x", encoding="utf-8") as stream:
        json.dump(document, stream, indent=2, ensure_ascii=False, allow_nan=False)


def load_inputs(path: Path) -> tuple[dict[str, Any], list[NativeGreedyRequest]]:
    document = json.loads(path.read_text())
    if document.get("schema_version") != 1:
        raise ValueError("unsupported input schema")
    requests = [
        NativeGreedyRequest(
            row["request_id"],
            tuple(row["input_ids"]),
            row["max_new_tokens"],
            row["seed"],
        )
        for row in document["requests"]
    ]
    return document, requests


def load_reference(
    path: Path,
    inputs_digest: str,
    model: dict[str, Any],
    requests: list[NativeGreedyRequest],
) -> tuple[dict[str, NativeObservation], dict[str, Any]]:
    data = json.loads(path.read_text())
    if (
        data.get("phase") != "target-before"
        or data.get("status") != "complete"
        or data.get("inputs_sha256") != inputs_digest
        or data.get("model") != model
    ):
        raise ValueError("reference must be a completed target-before phase for these inputs/model")
    expected = {request.request_id: request for request in requests}
    if set(data["observations"]) != set(expected):
        raise ValueError("reference does not contain exactly the frozen request set")
    results = {}
    for key, row in data["observations"].items():
        request = expected[key]
        original = NativeGreedyRequest(
            f"target-before.{key}.0",
            request.input_ids,
            request.max_new_tokens,
            request.seed,
        )
        parsed = parse_native_observation(
            row["raw_response"],
            original,
            require_speculation=False,
            latency_s=row["latency_s"],
        )
        if digest(asdict(parsed)) != digest(row):
            raise ValueError("reference observation differs from its raw response")
        if any(
            value not in (None, 0)
            for value in (
                parsed.spec_verify_ct,
                parsed.spec_num_correct_drafts,
                parsed.spec_num_proposed_drafts,
            )
        ):
            raise ValueError("target reference contains speculative activity")
        results[key] = parsed
    return results, data["audit"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/target_only_qwen.yaml"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--execute", action="store_true")
    parser.add_argument("--cases", type=Path, default=Path("configs/prototype_cases.json"))
    parser.add_argument("--output", type=Path, default=Path("runs/prototype-inputs.json"))
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--phase", choices=["target-before", "speculative", "target-after"])
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("runs"))
    parser.add_argument("--result-file", type=Path)
    args = parser.parse_args(argv)
    if args.prepare:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        prepare(args.cases, args.config, args.output)
        print(json.dumps({"inputs": str(args.output.resolve()), "inference_run": False}))
        return 0
    if not args.execute:
        print(
            json.dumps(
                {
                    "phases": ["target-before", "speculative", "target-after"],
                    "sampling": {"temperature": 0, "top_p": 1, "top_k": 1},
                    "repeats_per_input_per_phase": 2,
                    "server_contacted": False,
                    "scope": "finite token checks; no task-quality or performance conclusion",
                },
                indent=2,
            )
        )
        return 0
    if args.inputs is None or args.phase is None:
        parser.error("execution requires --inputs and --phase")
    if (args.phase != "target-before") != (args.reference is not None):
        parser.error("--reference is required only for speculative and target-after phases")
    config = load_config(args.config)
    expected_method = "dflash" if args.phase == "speculative" else "none"
    if config.engine.backend != "sglang" or config.specdec.method != expected_method:
        parser.error("prototype requires the matching SGLang target-only or DFlash configuration")
    document, requests = load_inputs(args.inputs)
    if (
        document.get("tokenizer_model") != config.model.target
        or document.get("tokenizer_revision") != config.model.revision
    ):
        parser.error("frozen tokenizer identity does not match the target configuration")
    inputs_digest = digest(document)
    reference = None
    reference_audit = None
    if args.reference:
        reference, reference_audit = load_reference(
            args.reference,
            inputs_digest,
            asdict(config.model),
            requests,
        )
    declared = {
        "configured": config.to_dict(),
        "effective_sampling": {"temperature": 0, "top_k": 1, "top_p": 1, "no_stop_trim": True},
        "inputs_sha256": inputs_digest,
        "phase": args.phase,
        "runtime_validated": False,
        "reference_sha256": hashlib.sha256(args.reference.read_bytes()).hexdigest()
        if args.reference
        else None,
    }
    audit_client = SGLangEngine(config.model, config.specdec, config.engine)
    native = SGLangNativeClient(config.engine.endpoint, timeout_s=config.engine.timeout_s)
    with RunLogger.create(
        args.output_dir,
        "prototype-" + args.phase,
        config=declared,
        provenance=capture_provenance(),
    ) as logger:
        try:
            audit = audit_client.validate_server_identity()
            logger.log({"record_type": "prototype_server_audit", "audit": audit})
            if reference_audit is not None:
                comparison = compare_server_audits(reference_audit, audit)
                logger.log({"record_type": "prototype_audit_comparison", **comparison})
                if comparison["status"] != "matched":
                    raise ValueError("reference and current server settings do not match")
            server_snapshot = audit.get("observed_server")
            if not isinstance(server_snapshot, dict):
                raise ValueError("server audit omitted its observed settings")
            observations = collect_phase(
                requests,
                lambda request, required: native.generate(
                    request,
                    require_speculation=required,
                ),
                logger,
                phase=args.phase,
                draft_token_slots=server_snapshot.get("speculative_num_draft_tokens")
                if args.phase == "speculative"
                else None,
                work_request_ids={
                    row["request_id"]
                    for row in document["requests"]
                    if row.get("require_speculation") is True
                },
                reference=reference,
            )
            after = audit_client.validate_server_identity()
            logger.log({"record_type": "prototype_server_audit_after", "audit": after})
            if audit != after:
                raise ValueError("server identity changed during the phase")
            result = {
                "phase": args.phase,
                "status": "complete",
                "inputs_sha256": inputs_digest,
                "model": asdict(config.model),
                "audit": audit,
                "runtime_validated": False,
                "observations": {key: asdict(value) for key, value in observations.items()},
            }
            (logger.run_dir / "reference.json").write_text(
                json.dumps(result, indent=2, allow_nan=False),
                encoding="utf-8",
            )
            logger.log({"record_type": "prototype_run_complete", "runtime_validated": False})
        except Exception as exc:
            # Keep lifecycle evidence for any audit, I/O or inference failure; never retry.
            logger.log(
                {
                    "record_type": "prototype_run_failed",
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
            )
            raise
        finally:
            audit_client.close()
        completion = {"run_dir": str(logger.run_dir.resolve()), "runtime_validated": False}
        if args.result_file is not None:
            # Written only after a completed phase, separately from the merged process log.
            with args.result_file.open("x", encoding="utf-8") as stream:
                stream.write(json.dumps(completion, allow_nan=False) + "\n")
        print(json.dumps(completion))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

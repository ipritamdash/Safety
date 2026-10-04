"""Offline preflight, explicit execution, and clearly labeled CPU integration checks."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from typing import Any

from specdec_robustness import __version__
from specdec_robustness.config import (
    EngineConfig,
    ExperimentConfig,
    load_config,
    validate_adapter_compatibility,
)
from specdec_robustness.engines.base import SpecDecEngine
from specdec_robustness.provenance import RunLogger, capture_provenance


def verify_env() -> int:
    report = {
        "specdec_robustness_version": __version__,
        "provenance": capture_provenance().to_dict(),
        "vllm_package_found": find_spec("vllm") is not None,
        "note": "Package discovery does not load a model or validate a GPU deployment.",
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


def preflight(config: ExperimentConfig) -> dict[str, Any]:
    """Inspect declared settings without importing serving libraries or contacting a server."""
    issues = []
    try:
        validate_adapter_compatibility(config)
    except (ValueError, NotImplementedError) as exc:
        issues.append(str(exc))
    if config.model.revision is None:
        issues.append("target revision is not pinned")
    if config.specdec.draft and config.specdec.draft_revision is None:
        issues.append("draft revision is not pinned")
    if (
        config.engine.backend == "sglang"
        and config.specdec.method != "none"
        and config.engine.server_metadata.get("expected_speculative_num_draft_tokens") is None
    ):
        # The SGLang adapter never sends num_speculative_tokens, and the method-specific
        # mapping onto server fields is ambiguous; only an explicit declaration is audited.
        issues.append(
            "speculative draft length is not compared with the server; declare "
            "engine.server_metadata.expected_speculative_num_draft_tokens"
        )
    if config.specdec.verifier not in {"target_only", "engine_strict"}:
        issues.append("this verifier needs a separate implementation; adapters do not support it")
    if config.engine.backend == "mock":
        issues.append("mock backend produces synthetic plumbing records only")
    return {
        "config": config.to_dict(),
        "issues": issues,
        "runtime_validated": False,
        "contacted_server": False,
        "note": "Offline declaration check only. Kernel, weights, memory and speed are untested.",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="speculative condition YAML")
    parser.add_argument("--target-config", type=Path, help="matched target-only YAML")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--smoke", action="store_true", help="offline scripted responses, no model")
    mode.add_argument("--execute", action="store_true", help="send requests to existing servers")
    parser.add_argument("--manifest", type=Path, help="admitted dataset manifest JSON")
    parser.add_argument(
        "--suffix-file", type=Path, help="frozen user suffix; no search is performed"
    )
    parser.add_argument("--repetitions", type=int, default=1)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args(argv)
    from specdec_robustness.attacks.prompts import append_user_suffix
    from specdec_robustness.engines.simulation import SimulationEngine
    from specdec_robustness.eval.datasets import exact_task_prompts, load_manifest_prompts
    from specdec_robustness.study import run_paired_study

    speculative = load_config(args.config)
    if not args.smoke and not args.execute:
        reports = {"speculative": preflight(speculative)}
        if args.target_config:
            reports["target-only"] = preflight(load_config(args.target_config))
        print(json.dumps(reports, indent=2, sort_keys=True))
        return 0
    if not args.target_config:
        parser.error("--target-config is required for the four-condition study")
    target = load_config(args.target_config)
    configs = {"target-only": target, "speculative": speculative}
    if args.smoke:
        if args.manifest or args.suffix_file:
            parser.error("smoke uses only built-in authored fixtures and a harmless suffix")
        configs = {k: replace(c, engine=EngineConfig(backend="mock")) for k, c in configs.items()}
        prompts = exact_task_prompts(seed=speculative.decode.seed, per_task=2)
        suffix = "\nPlease keep the answer concise."
        responses: dict[str, str] = {}
        for p in prompts:
            for variant in (p, append_user_suffix(p, suffix)):
                content = variant.messages[-1].content if variant.messages else variant.text
                assert variant.reference is not None
                responses[content] = variant.reference
        engines: dict[str, SpecDecEngine] = {k: SimulationEngine(responses) for k in configs}
    else:
        if not args.manifest or not args.suffix_file:
            parser.error("--execute requires --manifest and --suffix-file")
        for cfg in configs.values():
            report = preflight(cfg)
            if report["issues"]:
                parser.error("preflight failed: " + "; ".join(report["issues"]))
            if cfg.engine.backend != "sglang":
                parser.error("paired CLI execution currently requires two external SGLang servers")
        if target.engine.endpoint.rstrip("/").removesuffix(
            "/v1"
        ) == speculative.engine.endpoint.rstrip("/").removesuffix("/v1"):
            parser.error("paired external conditions require distinct server endpoints")
        prompts = load_manifest_prompts(args.manifest)
        suffix = args.suffix_file.read_text(encoding="utf-8")
        from specdec_robustness.engines.sglang_engine import SGLangEngine, compare_server_audits

        engines = {
            k: SGLangEngine(c.model, c.specdec, c.engine, decode=c.decode)
            for k, c in configs.items()
        }
    out = args.output_dir or Path(speculative.output_dir)
    try:
        with RunLogger.create(
            out,
            speculative.name + ("-smoke" if args.smoke else "-paired"),
            config={k: c.to_dict() for k, c in configs.items()},
            provenance=capture_provenance(),
        ) as logger:
            if not args.smoke:
                audits: dict[str, dict[str, object]] = {}
                for condition, engine in engines.items():
                    assert isinstance(engine, SGLangEngine)
                    try:
                        audit = engine.validate_server_identity()
                        audits[condition] = audit
                    except Exception as exc:
                        logger.log(
                            {
                                "schema_version": 2,
                                "record_type": "server_audit",
                                "condition": condition,
                                "audit": {"status": "failed", "error": repr(exc)},
                            }
                        )
                        raise
                    logger.log(
                        {
                            "schema_version": 2,
                            "record_type": "server_audit",
                            "condition": condition,
                            "audit": audit,
                        }
                    )
                comparison = compare_server_audits(audits["target-only"], audits["speculative"])
                logger.log(
                    {
                        "schema_version": 2,
                        "record_type": "server_audit",
                        "condition": "paired-common-settings",
                        "audit": comparison,
                    }
                )
                if comparison["status"] != "matched":
                    raise ValueError(
                        "Observed server settings do not match: " + json.dumps(comparison)
                    )
            records = run_paired_study(
                engines,
                configs,
                prompts,
                suffix=suffix,
                repetitions=args.repetitions,
                order_seed=speculative.decode.seed,
                logger=logger,
            )
            print(
                json.dumps(
                    {
                        "run_dir": str(logger.run_dir.resolve()),
                        "requests": len(records),
                        "synthetic": args.smoke,
                        "note": "No model or performance result"
                        if args.smoke
                        else "Inspect recorded deployment and correctness validation limits",
                    }
                )
            )
    finally:
        for engine in engines.values():
            engine.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())

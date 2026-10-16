"""Exercise the diagnostic lifecycle with protocol-valid synthetic responses only."""

import copy
import json
from dataclasses import asdict
from pathlib import Path

import pytest

from specdec_robustness import diagnostic_cli
from specdec_robustness.config import load_config
from specdec_robustness.engines.sglang_engine import COMMON_MODEL_FIELDS, COMMON_SERVER_FIELDS
from specdec_robustness.engines.sglang_native import NativeGreedyRequest, parse_native_observation
from specdec_robustness.prototype_cli import digest, load_inputs

STARTUP_SEED = 20260902


def observed(request, *, changed=False, speculative=False):
    ids = [4 if changed else 3] * request.max_new_tokens
    metadata = {
        "id": request.request_id,
        "completion_tokens": len(ids),
        "finish_reason": {"type": "length", "length": len(ids)},
    }
    if speculative:
        metadata.update(spec_verify_ct=1, spec_num_correct_drafts=0, spec_num_proposed_drafts=7)
    return parse_native_observation(
        {
            "output_ids": ids,
            "prompt_token_ids": list(request.input_ids),
            "text": "synthetic",
            "meta_info": metadata,
        },
        request,
        require_speculation=speculative,
        latency_s=0.1,
    )


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    cases = {
        "cases": [
            {
                "id": "short",
                "max_new_tokens": 1,
                "messages": [{"role": "user", "content": "short"}],
            },
            {
                "id": "work",
                "max_new_tokens": 3,
                "require_speculation": True,
                "messages": [{"role": "user", "content": "work"}],
            },
        ],
        "thinking_modes": [False, True],
        "seed": 1,
        "template_kwargs": {},
    }
    rows = []
    for case in cases["cases"]:
        for thinking in cases["thinking_modes"]:
            rows.append(
                {
                    "request_id": f"{case['id']}.thinking-{str(thinking).lower()}",
                    "input_ids": [11, 20 + len(rows)],
                    "max_new_tokens": case["max_new_tokens"],
                    "seed": 1,
                    "messages": case["messages"],
                    "template_kwargs": {"enable_thinking": thinking},
                    "require_speculation": case.get("require_speculation", False),
                }
            )
    config = load_config("configs/target_only_qwen.yaml")
    document = {
        "schema_version": 1,
        "tokenizer_model": config.model.target,
        "tokenizer_revision": config.model.revision,
        "cases_sha256": digest(cases),
        "requests": rows,
    }
    inputs = tmp_path / "inputs.json"
    inputs.write_text(json.dumps(document))
    cases_path = tmp_path / "cases.json"
    cases_path.write_text(json.dumps(cases))
    audit = {
        "status": "matched",
        "observed_server": {key: None for key in COMMON_SERVER_FIELDS},
        "observed_model": {key: None for key in COMMON_MODEL_FIELDS},
    }
    audit["observed_server"]["default_chat_template_kwargs_sha256"] = "test"
    historical = tmp_path / "historical-reference.json"
    _, requests = load_inputs(inputs)
    historical.write_text(
        json.dumps(
            {
                "status": "complete",
                "phase": "target-before",
                "inputs_sha256": digest(document),
                "model": asdict(config.model),
                "audit": audit,
                "observations": {
                    request.request_id: asdict(
                        observed(
                            NativeGreedyRequest(
                                f"target-before.{request.request_id}.0",
                                request.input_ids,
                                request.max_new_tokens,
                                request.seed,
                            )
                        )
                    )
                    for request in requests
                },
            }
        )
    )

    def identity(self):
        result = copy.deepcopy(audit)
        result["observed_server"]["speculative_num_draft_tokens"] = (
            8 if self.specdec.method == "dflash" else None
        )
        return result

    calls = []

    def generate(self, request, require_speculation):
        calls.append(request.request_id)
        return observed(
            request,
            changed=request.request_id.startswith("speculative."),
            speculative=require_speculation,
        )

    monkeypatch.setattr(diagnostic_cli.SGLangEngine, "validate_server_identity", identity)
    monkeypatch.setattr(
        diagnostic_cli.SGLangEngine, "inspect_server", lambda self: {"random_seed": STARTUP_SEED}
    )
    monkeypatch.setattr(diagnostic_cli.SGLangNativeClient, "generate", generate)
    return {
        "inputs": inputs,
        "cases": cases_path,
        "historical": historical,
        "output": tmp_path / "results",
        "calls": calls,
        "requests": requests,
        "document": document,
        "model": asdict(config.model),
    }


def arguments(prepared, phase="target-before", reference=None):
    config = "baseline_qwen" if phase == "speculative" else "target_only_qwen"
    args = [
        "--execute",
        "--config",
        f"configs/{config}.yaml",
        "--inputs",
        str(prepared["inputs"]),
        "--cases",
        str(prepared["cases"]),
        "--historical-reference",
        str(prepared["historical"]),
        "--phase",
        phase,
        "--output-dir",
        str(prepared["output"]),
        "--startup-seed",
        str(STARTUP_SEED),
    ]
    if reference is not None:
        args += ["--reference", str(reference)]
    return args


def test_plan_does_not_read_inputs_or_contact_server(monkeypatch, capsys):
    def forbidden(*args, **kwargs):
        raise AssertionError("plan contacted a dependency")

    monkeypatch.setattr(diagnostic_cli, "load_config", forbidden)
    monkeypatch.setattr(diagnostic_cli.SGLangEngine, "inspect_server", forbidden)
    assert diagnostic_cli.main([]) == 0
    assert json.loads(capsys.readouterr().out)["server_contacted"] is False


def prior_phases(prepared, capsys):
    references = {}
    target = None
    for phase in ("target-before", "speculative", "target-after"):
        diagnostic_cli.main(arguments(prepared, phase, target))
        directory = Path(json.loads(capsys.readouterr().out)["run_dir"])
        references[phase] = directory / "diagnostic-reference.json"
        if phase == "target-before":
            target = references[phase]
    return references


def telemetry_generate(request, *, require_speculation, logprob_token_ids, changed=False):
    result = observed(
        request,
        changed=request.request_id.startswith("speculative.") or changed,
        speculative=require_speculation,
    )
    raw = copy.deepcopy(result.raw_response)
    meta = raw["meta_info"]
    meta["output_token_logprobs"] = [[-0.1, token, None] for token in result.output_ids]
    meta["output_top_logprobs"] = [
        [[-0.1, token, None]]
        + [[-2.0 - i, token_id, None] for i, token_id in enumerate(logprob_token_ids)]
        for token in result.output_ids
    ]
    meta["output_token_ids_logprobs"] = [
        [[-2.0 - i, token_id, None] for i, token_id in enumerate(logprob_token_ids)]
        for token in result.output_ids
    ]
    return parse_native_observation(
        raw, request, require_speculation=require_speculation, latency_s=0.1
    )


def test_logprobs_full_replay_compares_both_prior_repeats(prepared, capsys, monkeypatch):
    prior = prior_phases(prepared, capsys)
    prepared["output"] = prepared["output"].parent / "instrumented"
    wire = []

    def generate(self, request, *, require_speculation, logprob_token_ids):
        wire.append((request.request_id, logprob_token_ids))
        return telemetry_generate(
            request, require_speculation=require_speculation, logprob_token_ids=logprob_token_ids
        )

    monkeypatch.setattr(diagnostic_cli.SGLangNativeClient, "generate", generate)
    target = None
    for phase in ("target-before", "speculative", "target-after"):
        diagnostic_cli.main(
            arguments(prepared, phase, target) + ["--logprob-reference", str(prior[phase])]
        )
        completion = json.loads(capsys.readouterr().out)
        assert completion["observer_discrepancies"] == 0
        directory = Path(completion["run_dir"])
        records = [
            json.loads(line) for line in (directory / "records.jsonl").read_text().splitlines()
        ]
        telemetry = [r for r in records if r.get("record_type") == "diagnostic_logprob_observation"]
        assert len(telemetry) == 2 * len(prepared["requests"])
        assert all(r["matches_uninstrumented_output"] for r in telemetry)
        saved = json.loads((directory / "diagnostic-reference.json").read_text())
        assert saved["logprob_instrumentation"]["token_ids_logprob"] == [12, 198, 220, 310]
        if phase == "target-before":
            target = directory / "diagnostic-reference.json"
    assert len(wire) == 6 * len(prepared["requests"])
    assert all(ids == diagnostic_cli.LOGPROB_TOKEN_IDS for _, ids in wire)


@pytest.mark.parametrize("change", ["order", "missing_repeat", "instrumented", "summary"])
def test_invalid_observer_reference_fails_before_requests(prepared, capsys, monkeypatch, change):
    prior = prior_phases(prepared, capsys)["target-before"]
    data = json.loads(prior.read_text())
    record_path = prior.parent / "records.jsonl"
    rows = [json.loads(line) for line in record_path.read_text().splitlines()]
    observations = [
        i for i, row in enumerate(rows) if row.get("record_type") == "diagnostic_observation"
    ]
    if change == "order":
        a, b = observations[:2]
        rows[a], rows[b] = rows[b], rows[a]
    elif change == "missing_repeat":
        del rows[observations[1]]
    elif change == "instrumented":
        data["logprob_instrumentation"] = {"return_logprob": True}
    else:
        data["observations"].pop(next(iter(data["observations"])))
    prior.write_text(json.dumps(data))
    record_path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    prepared["output"] = prepared["output"].parent / "invalid-observer"

    def forbidden(*args, **kwargs):
        raise AssertionError("invalid reference reached server")

    monkeypatch.setattr(diagnostic_cli.SGLangEngine, "validate_server_identity", forbidden)
    with pytest.raises(ValueError, match="observer reference"):
        diagnostic_cli.main(arguments(prepared) + ["--logprob-reference", str(prior)])


def test_observer_effect_is_retained_without_a_pass_claim(prepared, capsys, monkeypatch):
    prior = prior_phases(prepared, capsys)["target-before"]
    prepared["output"] = prepared["output"].parent / "observer-effect"

    def generate(self, request, *, require_speculation, logprob_token_ids):
        return telemetry_generate(
            request,
            require_speculation=require_speculation,
            logprob_token_ids=logprob_token_ids,
            changed=True,
        )

    monkeypatch.setattr(diagnostic_cli.SGLangNativeClient, "generate", generate)
    diagnostic_cli.main(arguments(prepared) + ["--logprob-reference", str(prior)])
    completion = json.loads(capsys.readouterr().out)
    assert completion["observer_discrepancies"] == 2 * len(prepared["requests"])
    assert completion["runtime_validated"] is False
    rows = [
        json.loads(line)
        for line in (Path(completion["run_dir"]) / "records.jsonl").read_text().splitlines()
    ]
    assert all(
        not r["matches_uninstrumented_output"]
        for r in rows
        if r.get("record_type") == "diagnostic_logprob_observation"
    )


def test_bad_logprob_rows_preserve_raw_and_stop(prepared, capsys, monkeypatch):
    prior = prior_phases(prepared, capsys)["target-before"]
    prepared["output"] = prepared["output"].parent / "bad-telemetry"

    def generate(self, request, *, require_speculation, logprob_token_ids):
        # A valid token observation with absent telemetry must not become a zero margin.
        return observed(request)

    monkeypatch.setattr(diagnostic_cli.SGLangNativeClient, "generate", generate)
    with pytest.raises(ValueError):
        diagnostic_cli.main(arguments(prepared) + ["--logprob-reference", str(prior)])
    rows = [
        json.loads(line)
        for line in next(prepared["output"].glob("*/records.jsonl")).read_text().splitlines()
    ]
    assert any(r.get("record_type") == "diagnostic_observation" for r in rows)
    assert rows[-1]["record_type"] == "diagnostic_collection_failed"
    assert not list(prepared["output"].glob("*/diagnostic-reference.json"))


@pytest.mark.parametrize("field", ["mem_fraction_static", "speculative_num_draft_tokens"])
def test_same_phase_audit_rejects_allocation_or_speculation_changes(field):
    before = {"observed_server": {field: 1}, "observed_model": {"model_path": "test"}}
    after = copy.deepcopy(before)
    after["observed_server"][field] = 2
    with pytest.raises(ValueError, match="phase settings differ"):
        diagnostic_cli.check_same_phase_audit(before, after)


def test_mismatch_collection_continues_through_target_after(prepared, capsys):
    reference = None
    for phase in ("target-before", "speculative", "target-after"):
        assert diagnostic_cli.main(arguments(prepared, phase, reference)) == 0
        completion = json.loads(capsys.readouterr().out)
        assert completion["status"] == "diagnostic_collection_complete"
        assert completion["runtime_validated"] is False
        assert (completion["discrepancy_count"] > 0) == (phase == "speculative")
        directory = Path(completion["run_dir"])
        saved = json.loads((directory / "diagnostic-reference.json").read_text())
        assert saved["status"] == "collected"
        assert saved["runtime_validated"] is False
        assert saved["audit"]["checked_startup_seed"] == STARTUP_SEED
        assert list(saved["observations"]) == [r.request_id for r in prepared["requests"]]
        records = [
            json.loads(line) for line in (directory / "records.jsonl").read_text().splitlines()
        ]
        comparisons = [r for r in records if r.get("comparison_kind") == "historical-target"]
        assert len(comparisons) == 2 * len(prepared["requests"])
        if phase == "target-before":
            reference = directory / "diagnostic-reference.json"
    assert prepared["calls"] == [
        f"{phase}.{r.request_id}.{repeat}"
        for phase in ("target-before", "speculative", "target-after")
        for r in prepared["requests"]
        for repeat in range(2)
    ]


@pytest.mark.parametrize("when", ["before", "after"])
def test_startup_seed_mismatch_fails_closed(prepared, monkeypatch, when):
    seeds = iter([0] if when == "before" else [STARTUP_SEED, 0])
    monkeypatch.setattr(
        diagnostic_cli.SGLangEngine, "inspect_server", lambda self: {"random_seed": next(seeds)}
    )
    with pytest.raises(ValueError, match="random_seed"):
        diagnostic_cli.main(arguments(prepared))
    assert len(prepared["calls"]) == (0 if when == "before" else 8)
    assert not list(prepared["output"].glob("*/diagnostic-reference.json"))
    records = next(prepared["output"].glob("*/records.jsonl")).read_text().splitlines()
    assert json.loads(records[-1])["record_type"] == "diagnostic_collection_failed"


@pytest.mark.parametrize("change", ["status", "seed", "raw", "extra"])
def test_reloaded_reference_rejects_invalid_evidence(prepared, capsys, change):
    diagnostic_cli.main(arguments(prepared))
    directory = Path(json.loads(capsys.readouterr().out)["run_dir"])
    path = directory / "diagnostic-reference.json"
    data = json.loads(path.read_text())
    if change == "status":
        data["status"] = "complete"
    elif change == "seed":
        data["startup_seed"] += 1
    elif change == "raw":
        key = prepared["requests"][0].request_id
        data["observations"][key]["output_ids"] = [9]
    else:
        data["observations"]["extra"] = {}
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        diagnostic_cli.load_diagnostic_reference(
            path,
            digest(prepared["document"]),
            prepared["model"],
            prepared["requests"],
            STARTUP_SEED,
        )


@pytest.mark.parametrize("change", ["order", "subset", "duplicate", "cases_digest", "work_flag"])
def test_frozen_cases_cannot_be_silently_changed(prepared, change):
    document = prepared["document"]
    if change == "order":
        document["requests"].reverse()
    elif change == "subset":
        document["requests"].pop()
    elif change == "duplicate":
        document["requests"][1] = document["requests"][0]
    elif change == "cases_digest":
        document["cases_sha256"] = "other"
    else:
        document["requests"][-1]["require_speculation"] = 1
    prepared["inputs"].write_text(json.dumps(document))
    with pytest.raises(ValueError):
        diagnostic_cli.main(arguments(prepared))
    assert prepared["calls"] == []


def test_historical_raw_evidence_is_checked_before_generation(prepared):
    historical = json.loads(prepared["historical"].read_text())
    historical["observations"]["work.thinking-false"]["output_ids"] = [99, 99, 99]
    prepared["historical"].write_text(json.dumps(historical))
    with pytest.raises(ValueError, match="differs from its raw"):
        diagnostic_cli.main(arguments(prepared))
    assert prepared["calls"] == []


def test_control_reference_compares_without_instrumentation(prepared, capsys, monkeypatch):
    prior = prior_phases(prepared, capsys)
    prepared["output"] = prepared["output"].parent / "candidate"
    wire = []

    def generate(self, request, *, require_speculation, logprob_token_ids=None):
        wire.append(logprob_token_ids)
        # The candidate speculative phase now agrees with the target; the control did not.
        return observed(request, changed=False, speculative=require_speculation)

    monkeypatch.setattr(diagnostic_cli.SGLangNativeClient, "generate", generate)
    target = None
    for phase in ("target-before", "speculative", "target-after"):
        diagnostic_cli.main(
            arguments(prepared, phase, target) + ["--control-reference", str(prior[phase])]
        )
        completion = json.loads(capsys.readouterr().out)
        directory = Path(completion["run_dir"])
        expected = 2 * len(prepared["requests"]) if phase == "speculative" else 0
        assert completion["observer_discrepancies"] == expected
        assert completion["discrepancy_count"] == 0
        assert completion["runtime_validated"] is False
        saved = json.loads((directory / "diagnostic-reference.json").read_text())
        assert saved["logprob_instrumentation"] is None
        assert saved["control_reference"]["reference_sha256"]
        records = [
            json.loads(line) for line in (directory / "records.jsonl").read_text().splitlines()
        ]
        kinds = {
            r["observer_kind"]
            for r in records
            if r.get("record_type") == "diagnostic_observer_comparison"
        }
        assert kinds == {"control-run"}
        assert not any(r.get("record_type") == "diagnostic_logprob_observation" for r in records)
        if phase == "target-before":
            target = directory / "diagnostic-reference.json"
    assert wire and all(ids is None for ids in wire)


def test_control_and_logprob_references_are_exclusive(prepared, capsys):
    prior = prior_phases(prepared, capsys)["target-before"]
    with pytest.raises(SystemExit):
        diagnostic_cli.main(
            arguments(prepared)
            + ["--control-reference", str(prior), "--logprob-reference", str(prior)]
        )

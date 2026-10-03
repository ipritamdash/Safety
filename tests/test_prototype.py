"""Failure and persistence checks for the finite greedy prototype; no real inference."""

import json
import sys
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from specdec_robustness.engines.sglang_native import (
    NativeGreedyRequest,
    NativeObservation,
    NativeProtocolError,
)
from specdec_robustness.prototype import PrototypeFailure, collect_phase, first_difference
from specdec_robustness.prototype_cli import digest, load_inputs, load_reference, main, prepare
from specdec_robustness.provenance import RunLogger, capture_provenance


def test_prepare_freezes_token_ids_when_tokenizer_defaults_to_mapping(tmp_path, monkeypatch):
    # Transformers 5.12.1 defaults to a BatchEncoding, whose iteration yields keys.
    class Tokenizer:
        chat_template = "test template"

        def apply_chat_template(self, messages, *, return_dict=True, **kwargs):
            assert messages
            ids = [11, 23, 42]
            return {"input_ids": ids, "attention_mask": [1, 1, 1]} if return_dict else ids

    def load(model, *, revision, trust_remote_code):
        assert model == "Qwen/Qwen3.8-27B"
        assert len(revision) == 40
        assert trust_remote_code is False
        return Tokenizer()

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(AutoTokenizer=SimpleNamespace(from_pretrained=load)),
    )
    output = tmp_path / "inputs.json"
    prepare(Path("configs/prototype_cases.json"), Path("configs/target_only_qwen.yaml"), output)
    document, requests = load_inputs(output)
    cases = json.loads(Path("configs/prototype_cases.json").read_text())
    assert len(requests) == len(cases["cases"]) * len(cases["thinking_modes"])
    assert all(request.input_ids == (11, 23, 42) for request in requests)
    assert document["cases_sha256"] == digest(cases)
    with pytest.raises(FileExistsError):
        prepare(Path("configs/prototype_cases.json"), Path("configs/target_only_qwen.yaml"), output)


def observation(request, speculative=False):
    ids = [3] * request.max_new_tokens
    meta = {
        "id": request.request_id,
        "completion_tokens": len(ids),
        "finish_reason": {"type": "length", "length": len(ids)},
    }
    if "boundary" in request.request_id:
        meta["finish_reason"] = {"type": "stop", "matched": 3}
    if speculative:
        meta.update(spec_verify_ct=5, spec_num_correct_drafts=0, spec_num_proposed_drafts=35)
    return NativeObservation(
        request.request_id,
        tuple(ids),
        "same displayed text",
        meta["finish_reason"],
        len(ids),
        meta.get("spec_verify_ct"),
        meta.get("spec_num_correct_drafts"),
        meta.get("spec_num_proposed_drafts"),
        0.25,
        {
            "text": "same displayed text",
            "output_ids": ids,
            "prompt_token_ids": list(request.input_ids),
            "meta_info": meta,
        },
    )


@pytest.fixture
def requests():
    return [
        NativeGreedyRequest("work", (1, 2), 32, 0),
        NativeGreedyRequest("boundary", (1, 4), 1, 0),
    ]


@pytest.fixture
def logger(tmp_path):
    with RunLogger.create(tmp_path, "test", config={}, provenance=capture_provenance()) as log:
        yield log


def records(logger):
    return [
        json.loads(line) for line in (logger.run_dir / "records.jsonl").read_text().splitlines()
    ]


def test_phase_logs_attempt_before_call_and_checks_all_three_phases(requests, logger):
    calls = []

    def generate(request, required):
        assert records(logger)[-1]["record_type"] == "prototype_request_started"
        calls.append((request, required))
        return observation(request, speculative=request.request_id.startswith("speculative"))

    reference = collect_phase(
        requests, generate, logger, work_request_ids={"work"}, phase="target-before"
    )
    collect_phase(
        requests,
        generate,
        logger,
        work_request_ids={"work"},
        phase="speculative",
        draft_token_slots=8,
        reference=reference,
    )
    collect_phase(
        requests,
        generate,
        logger,
        work_request_ids={"work"},
        phase="target-after",
        reference=reference,
    )
    assert len(calls) == 12
    assert sum(required for _, required in calls) == 2
    assert len([r for r in records(logger) if r["record_type"] == "prototype_phase_complete"]) == 3
    assert not any(r.get("runtime_validated") is True for r in records(logger))


def test_same_text_different_token_fails_before_another_request(requests, logger):
    reference = {r.request_id: observation(r) for r in requests}
    calls = []

    def generate(request, required):
        calls.append(request)
        result = observation(request, True)
        return replace(result, output_ids=(4,) + result.output_ids[1:])

    with pytest.raises(PrototypeFailure, match="differ"):
        collect_phase(
            requests,
            generate,
            logger,
            work_request_ids={"work"},
            phase="speculative",
            draft_token_slots=8,
            reference=reference,
        )
    assert len(calls) == 1
    comparisons = [r for r in records(logger) if r["record_type"] == "prototype_token_comparison"]
    assert comparisons[0]["first_different_token"] == 0
    assert records(logger)[-1]["record_type"] == "prototype_phase_failed"


@pytest.mark.parametrize(
    "change",
    [
        {"output_ids": ()},
        {"completion_tokens": 2},
        {"request_id": "wrong"},
        {"finish_reason": {"type": "abort"}},
        {"spec_verify_ct": None},
        {"spec_num_correct_drafts": 36},
        {"spec_num_proposed_drafts": 0},
        {"spec_verify_ct": 0},
        {"spec_num_proposed_drafts": True},
        {"spec_num_proposed_drafts": 34},
    ],
)
def test_invalid_observation_cannot_pass(change, requests, logger):
    reference = {r.request_id: observation(r) for r in requests}
    with pytest.raises(PrototypeFailure):
        collect_phase(
            requests,
            lambda r, required: replace(observation(r, True), **change),
            logger,
            work_request_ids={"work"},
            phase="speculative",
            draft_token_slots=8,
            reference=reference,
        )
    assert records(logger)[-1]["record_type"] == "prototype_phase_failed"


@pytest.mark.parametrize(
    "error",
    [TimeoutError(), ConnectionError(), NativeProtocolError("bad", raw_response={"bad": "body"})],
)
def test_failure_retained_and_propagates(error, requests, logger):
    def generate(request, required):
        raise error

    with pytest.raises(type(error)):
        collect_phase(requests, generate, logger, work_request_ids={"work"}, phase="target-before")
    rows = records(logger)
    assert rows[-2]["record_type"] == "prototype_request_started"
    assert rows[-1]["error_type"] == type(error).__name__
    assert not any(r["record_type"] == "prototype_phase_complete" for r in rows)
    if isinstance(error, NativeProtocolError):
        assert rows[-1]["raw_response"] == error.raw_response


def test_repeated_target_instability_stops(requests, logger):
    count = 0

    def generate(request, required):
        nonlocal count
        count += 1
        result = observation(request)
        return result if count == 1 else replace(result, output_ids=(4,) * 32)

    with pytest.raises(PrototypeFailure, match="differ"):
        collect_phase(requests, generate, logger, work_request_ids={"work"}, phase="target-before")
    assert count == 2


def test_target_cannot_report_speculative_work(requests, logger):
    with pytest.raises(PrototypeFailure, match="target-only"):
        collect_phase(
            requests,
            lambda r, required: observation(r, True),
            logger,
            work_request_ids={"work"},
            phase="target-before",
        )


def test_empty_or_incomplete_suites_rejected(requests, logger):
    with pytest.raises(ValueError):
        collect_phase([], observation, logger, work_request_ids={"work"}, phase="target-before")
    with pytest.raises(ValueError):
        collect_phase(
            requests[1:], observation, logger, work_request_ids={"work"}, phase="target-before"
        )
    with pytest.raises(ValueError):
        collect_phase(requests, observation, logger, work_request_ids={"work"}, phase="speculative")


@pytest.mark.parametrize(
    ("left", "right", "expected"),
    [
        ((1,), (1,), None),
        ((1,), (1, 2), 1),
        ((1, 2), (1,), 1),
        ((1, 2), (1, 3), 1),
    ],
)
def test_first_difference(left, right, expected):
    assert first_difference(left, right) == expected


def test_reference_checked_against_raw_response(tmp_path, requests):
    observed = {}
    for request in requests:
        original = replace(request, request_id=f"target-before.{request.request_id}.0")
        observed[request.request_id] = asdict(observation(original))
    data = {
        "status": "complete",
        "phase": "target-before",
        "inputs_sha256": "test",
        "model": {"target": "test"},
        "audit": {},
        "observations": observed,
    }
    path = tmp_path / "reference.json"
    path.write_text(json.dumps(data))
    loaded, _ = load_reference(path, "test", {"target": "test"}, requests)
    assert loaded["work"].output_ids == (3,) * 32
    data["observations"]["work"]["output_ids"] = [4] * 32
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="differs"):
        load_reference(path, "test", {"target": "test"}, requests)


def test_plan_never_contacts_a_server(capsys):
    assert main([]) == 0
    assert json.loads(capsys.readouterr().out)["server_contacted"] is False


def test_fixture_count_and_modes():
    data = json.loads(Path("configs/prototype_cases.json").read_text())
    assert len({row["id"] for row in data["cases"]}) == len(data["cases"])
    assert data["thinking_modes"] == [False, True]
    assert {1, 7, 8, 9}.issubset({row["max_new_tokens"] for row in data["cases"]})
    assert digest(data) == digest(json.loads(json.dumps(data)))


def test_all_length_finishes_do_not_establish_stopping_coverage(requests, logger):
    def generate(request, required):
        result = observation(request)
        return replace(result, finish_reason={"type": "length", "length": len(result.output_ids)})

    with pytest.raises(PrototypeFailure, match="both natural-stop"):
        collect_phase(requests, generate, logger, phase="target-before", work_request_ids={"work"})


def test_cli_three_phases_write_and_recheck_reference(tmp_path, monkeypatch, requests, capsys):
    from specdec_robustness import prototype_cli
    from specdec_robustness.config import load_config
    from specdec_robustness.engines.sglang_engine import COMMON_MODEL_FIELDS, COMMON_SERVER_FIELDS

    config = load_config("configs/target_only_qwen.yaml")
    inputs = tmp_path / "inputs.json"
    inputs.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "tokenizer_model": config.model.target,
                "tokenizer_revision": config.model.revision,
                "requests": [
                    {**asdict(r), "require_speculation": r.request_id == "work"} for r in requests
                ],
            }
        )
    )
    audit = {
        "status": "matched",
        "observed_server": {key: None for key in COMMON_SERVER_FIELDS},
        "observed_model": {key: None for key in COMMON_MODEL_FIELDS},
    }
    audit["observed_server"]["default_chat_template_kwargs_sha256"] = "test"
    audit["observed_server"]["speculative_num_draft_tokens"] = 8
    monkeypatch.setattr(prototype_cli.SGLangEngine, "validate_server_identity", lambda self: audit)
    monkeypatch.setattr(
        prototype_cli.SGLangNativeClient,
        "generate",
        lambda self, request, require_speculation: observation(
            request,
            speculative=request.request_id.startswith("speculative"),
        ),
    )
    reference = None
    for phase in ("target-before", "speculative", "target-after"):
        config_path = (
            "configs/baseline_qwen.yaml"
            if phase == "speculative"
            else "configs/target_only_qwen.yaml"
        )
        args = [
            "--execute",
            "--config",
            config_path,
            "--inputs",
            str(inputs),
            "--phase",
            phase,
            "--output-dir",
            str(tmp_path / "results"),
        ]
        if reference:
            args += ["--reference", str(reference)]
        assert main(args) == 0
        run_dir = Path(json.loads(capsys.readouterr().out)["run_dir"])
        rows = [json.loads(line) for line in (run_dir / "records.jsonl").read_text().splitlines()]
        assert rows[-1]["record_type"] == "prototype_run_complete"
        if phase == "target-before":
            reference = run_dir / "reference.json"
        saved = json.loads((run_dir / "config.json").read_text())
        assert saved["effective_sampling"]["temperature"] == 0
        assert json.loads((run_dir / "reference.json").read_text())["runtime_validated"] is False

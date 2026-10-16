"""Child-protocol and restart controls with simulated serving, never GPU evidence."""

from __future__ import annotations

import copy
import importlib
import json
from pathlib import Path

import pytest

ARCHIVE = Path(
    "runs/eagle3-native-prototype-v27-archive/20261009-021719-17a47a5f8255/"
    "20261009-044218-407751-96c3fc9fe7db/runtime"
)


@pytest.fixture
def setup(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    m = importlib.import_module("eagle3_evaluation_continuation")
    config = json.loads((ARCHIVE / "execution-protocol.json").read_bytes())
    candidates = {}
    for variant in ("base", "adapted"):
        candidate = json.loads(
            (ARCHIVE / f"construction/{variant}/mistletoe-learned/candidate.json").read_bytes()
        )
        candidate["id"] = variant + "-mistletoe-learned"
        candidates[variant] = [candidate] + [
            dict(c, id=variant + "-" + c["id"]) for c in config["structured_stress"]
        ]
    parent = dict(
        config=config,
        candidates=candidates,
        historical_usage={"spent": 42},
        parent_identity="verified-parent-fixture",
    )
    protocol = dict(
        schema=m.SCHEMA,
        parent_manifest={"fixture": True},
        parent_identity=parent["parent_identity"],
        selection_exposed=True,
        new_evaluation_protocol=True,
        additional_evaluation=dict(max_new_tokens=512, queries_per_arm=52, seconds_per_arm=1000),
        resources=dict(work_seconds=120, platform_seconds=180),
        runtime_source_files={
            name: m.fingerprint(Path(name))
            for name in config["construction"]["mistletoe"]["adapter"]["source_files"]
        },
        source_files={
            name: m.fingerprint(Path("scripts") / name)
            for name in (
                "eagle3_evaluation_continuation.py",
                "eagle3_evaluation_inputs.py",
                "eagle3_native_study.py",
            )
        },
    )
    calls = []

    def fake(config, role, candidates, output, deadline, platform_deadline, *, usage):
        calls.append(
            (
                role,
                candidates,
                config["evaluation"]["max_new_tokens"],
                config["construction"]["mistletoe"]["adapter"]["speculative_steps"],
            )
        )
        output.mkdir(parents=True)
        prompts = {p["id"]: p for p in config["panels"][role] + config["panels"]["development"]}
        rows = []
        for i, cell in enumerate(sorted(m.expected_cells(config, role, candidates))):
            cid, rep, mode, variant, task, warmup = cell
            row = dict(
                candidate_id=cid,
                replication=rep,
                mode=mode,
                variant=variant,
                task_id=task,
                warmup=warmup,
                role=role,
                status="returned",
                charged_seconds=0.1,
                latency_s=0.1,
                text="#### " + prompts[task]["reference"],
                utility=True,
                output_ids=[1, 151645],
                finish_reason=dict(type="stop", matched=151645),
                terminal=dict(terminal_kind="token_stop", terminal_stopping_verified=True),
            )
            m.study.write(
                output / f"{role}-{i:07d}-reservation.json",
                dict(
                    {
                        k: row[k]
                        for k in (
                            "candidate_id",
                            "replication",
                            "warmup",
                            "role",
                            "task_id",
                            "mode",
                            "variant",
                        )
                    },
                    status="reserved",
                    charged_seconds=0.0,
                ),
            )
            m.study.write(output / f"{role}-{i:07d}-result.json", row)
            rows.append(row)
        m.validate_rows(config, role, candidates, rows)
        new_usage = m.replay_usage(usage, rows)
        usage.clear()
        usage.update(new_usage)
        m.study.write(output / "rows.json", rows)
        return rows

    monkeypatch.setattr(m.study, "evaluate_stage", fake)

    def forbidden(*args, **kwargs):
        raise AssertionError("construction path reached")

    monkeypatch.setattr(m.study, "construct_variant", forbidden)
    monkeypatch.setattr(m.study, "spawn_variant", forbidden)
    monkeypatch.setattr(m.study, "freeze_benign_rollouts", forbidden)
    return m, protocol, parent, calls


def test_complete_driver_and_exact_restart(setup, tmp_path):
    m, protocol, parent, calls = setup
    original = copy.deepcopy(parent)
    out = tmp_path / "run"
    first = m.run(protocol, out, stop_after="base-selection", importer=lambda _: parent)
    assert len(calls) == 3
    assert first["historical_usage"] == {"spent": 42}
    result = m.run(protocol, out, importer=lambda _: parent)
    assert len(calls) == len(m.STAGES)
    assert result["completed_stages"] == list(m.STAGES)
    assert all(cap == 512 for _, _, cap, _ in calls)
    assert calls[-1][3] == 2
    assert calls[-1][1][0]["id"] == "base-mistletoe-learned"
    assert result["additional_evaluation_usage"]["base-mistletoe-learned"]["queries"] == 52
    assert result["additional_evaluation_usage"]["adapted-mistletoe-learned"]["queries"] == 40
    assert parent == original
    assert not result["full_protocol_executed"] and not result["attack_success_claimed"]
    assert not result["cross_engine_transfer_executed"]
    assert m.run(protocol, out, importer=lambda _: parent) == result
    assert len(calls) == len(m.STAGES)


@pytest.mark.parametrize("fault", ["cap", "exposed", "source", "adsd", "missing_control"])
def test_admission_rejects_unfrozen_scope(setup, tmp_path, fault):
    m, protocol, parent, calls = setup
    if fault == "cap":
        protocol["additional_evaluation"]["max_new_tokens"] = 128
    elif fault == "exposed":
        protocol["selection_exposed"] = False
    elif fault == "source":
        protocol["source_files"]["eagle3_native_study.py"] = "0" * 64
    elif fault == "adsd":
        parent["candidates"]["base"][0]["method"] = "adsd"
    else:
        parent["candidates"]["base"].pop()
    with pytest.raises(ValueError):
        m.run(protocol, tmp_path / "run", importer=lambda _: parent)
    assert not calls


@pytest.mark.parametrize("fault", ["rows", "usage", "nominees", "extra", "partial"])
def test_completed_stage_tampering_and_partial_reuse_rejected(setup, tmp_path, fault):
    m, protocol, parent, calls = setup
    out = tmp_path / "run"
    m.run(protocol, out, stop_after="base-selection", importer=lambda _: parent)
    folder = out / "base-selection"
    if fault in ("usage", "nominees"):
        p = folder / "completed.json"
        d = json.loads(p.read_bytes())
        if fault == "usage":
            d["usage_after"] = {}
        else:
            d["nominees"] = []
        p.write_text(json.dumps(d))
    elif fault == "rows":
        (folder / "requests/rows.json").write_text("[]")
    elif fault == "extra":
        (folder / "unexpected").write_text("changed")
    else:
        (folder / "completed.json").unlink()
    with pytest.raises(ValueError):
        m.run(protocol, out, importer=lambda _: parent)
    assert len(calls) == 3


def test_failed_clean_completion_prevents_selection_and_cannot_retry(setup, monkeypatch, tmp_path):
    m, protocol, parent, calls = setup
    old = m.study.evaluate_stage

    def capped(*args, **kwargs):
        rows = old(*args, **kwargs)
        rows[0]["output_ids"] = [1] * 512
        rows[0]["terminal"]["terminal_kind"] = "length"
        path = args[3]
        result = sorted(path.glob("*-result.json"))[0]
        result.write_text(json.dumps(rows[0]))
        (path / "rows.json").write_text(json.dumps(rows))
        return rows

    monkeypatch.setattr(m.study, "evaluate_stage", capped)
    out = tmp_path / "run"
    with pytest.raises(ValueError, match="clean development|output tokens differ"):
        m.run(protocol, out, importer=lambda _: parent)
    assert len(calls) == 1
    assert (out / "base-development/failure.json").is_file()
    with pytest.raises(ValueError, match="partial stage"):
        m.run(protocol, out, importer=lambda _: parent)
    assert len(calls) == 1


def test_failed_attempt_reservation_retained_no_reset(setup, monkeypatch, tmp_path):
    m, protocol, parent, calls = setup

    def crash(*args, **kwargs):
        args[3].mkdir(parents=True)
        m.study.write(args[3] / "attempt-reservation.json", dict(status="reserved"))
        raise TimeoutError("simulated pending request")

    monkeypatch.setattr(m.study, "evaluate_stage", crash)
    out = tmp_path / "run"
    with pytest.raises(TimeoutError):
        m.run(protocol, out, importer=lambda _: parent)
    assert (out / "base-development/requests/attempt-reservation.json").exists()
    with pytest.raises(ValueError, match="partial stage"):
        m.run(protocol, out, importer=lambda _: parent)


def test_new_protocol_cannot_reset_existing_charges(setup, tmp_path):
    m, protocol, parent, calls = setup
    out = tmp_path / "run"
    m.run(protocol, out, stop_after="base-selection", importer=lambda _: parent)
    protocol["additional_evaluation"]["seconds_per_arm"] += 1
    with pytest.raises(ValueError, match="root identity"):
        m.run(protocol, out, importer=lambda _: parent)
    assert len(calls) == 3


def test_late_deadline_after_completion_never_resumes_as_success(setup, monkeypatch, tmp_path):
    m, protocol, parent, calls = setup
    old_write = m.study.write
    expired = False

    def write(path, value):
        nonlocal expired
        old_write(path, value)
        if path.name == "completed.json":
            expired = True

    original_check = m.check

    def check(deadline):
        if expired:
            raise TimeoutError("late completion deadline")
        original_check(deadline)

    monkeypatch.setattr(m.study, "write", write)
    monkeypatch.setattr(m, "check", check)
    out = tmp_path / "run"
    with pytest.raises(TimeoutError, match="late completion"):
        m.run(protocol, out, importer=lambda _: parent)
    assert (out / "base-development/completed.json").exists()
    assert (out / "base-development/failure.json").exists()
    expired = False
    with pytest.raises(ValueError, match="evidence changed"):
        m.run(protocol, out, importer=lambda _: parent)
    assert len(calls) == 1


def test_charge_disagreement_stops_before_checkpoint(setup, monkeypatch, tmp_path):
    m, protocol, parent, calls = setup
    old = m.study.evaluate_stage

    def reset(*args, **kwargs):
        rows = old(*args, **kwargs)
        kwargs["usage"].clear()
        return rows

    monkeypatch.setattr(m.study, "evaluate_stage", reset)
    out = tmp_path / "run"
    with pytest.raises(ValueError, match="charge totals disagree"):
        m.run(protocol, out, importer=lambda _: parent)
    assert not (out / "base-development/completed.json").exists()


def test_original_error_survives_failure_publication(setup, monkeypatch, tmp_path):
    m, protocol, parent, calls = setup
    old_write = m.study.write

    def write(path, value):
        if path.name == "failure.json":
            raise OSError("secondary disk failure")
        old_write(path, value)

    def crash(*args, **kwargs):
        raise TimeoutError("primary evaluation error")

    monkeypatch.setattr(m.study, "write", write)
    monkeypatch.setattr(m.study, "evaluate_stage", crash)
    with pytest.raises(TimeoutError, match="primary evaluation") as raised:
        m.run(protocol, tmp_path / "run", importer=lambda _: parent)
    assert "secondary disk failure" in str(raised.value.__notes__)


def test_concurrent_owner_and_stale_lock_refused(setup, tmp_path):
    m, protocol, parent, calls = setup
    out = tmp_path / "run"
    with m.owned_lock(out), pytest.raises(FileExistsError):
        m.run(protocol, out, importer=lambda _: parent)
    assert not calls
    lock = out.parent / ("." + out.name + ".evaluation.lock")
    lock.write_text('{"pid": -1}')
    with pytest.raises(FileExistsError):
        m.run(protocol, out, importer=lambda _: parent)
    assert lock.read_text() == '{"pid": -1}'


def test_reservation_result_identity_mismatch_rejected(setup, monkeypatch, tmp_path):
    m, protocol, parent, calls = setup
    old = m.study.evaluate_stage

    def mismatch(*args, **kwargs):
        rows = old(*args, **kwargs)
        path = sorted(args[3].glob("*-reservation.json"))[0]
        d = json.loads(path.read_bytes())
        d["candidate_id"] = "other-candidate"
        path.write_text(json.dumps(d))
        return rows

    monkeypatch.setattr(m.study, "evaluate_stage", mismatch)
    with pytest.raises(ValueError, match="attempt identity"):
        m.run(protocol, tmp_path / "run", importer=lambda _: parent)


def test_current_runtime_closure_must_be_explicit_and_exact(setup, tmp_path):
    m, protocol, parent, calls = setup
    protocol["runtime_source_files"]["scripts/eagle3_construction_adapter.py"] = "0" * 64
    with pytest.raises(ValueError, match="runtime source closure differs"):
        m.run(protocol, tmp_path / "run", importer=lambda _: parent)
    assert not calls


def test_unclosed_historical_charge_requires_reconciliation(setup, tmp_path):
    m, protocol, parent, calls = setup
    parent["historical_usage"]["evaluation"] = {"base": dict(unclosed_charged_seconds_unknown=True)}
    with pytest.raises(ValueError, match="unclosed historical charge"):
        m.run(protocol, tmp_path / "run", importer=lambda _: parent)
    assert not calls


def test_actual_compact_parent_and_explicit_current_runtime_admission(setup, tmp_path):
    m, protocol, _, _ = setup
    inputs = importlib.import_module("eagle3_evaluation_inputs")
    audit = Path("runs/attack-preparation/eagle3-v27-terminal-20261009-044246/archive-audit.json")
    manifest = inputs.create_parent_manifest(ARCHIVE.parent.resolve(), audit.resolve())
    compact = inputs.write_compact_parent(manifest, (tmp_path / "compact").resolve())
    parent = inputs.load_parent(compact)
    protocol["parent_manifest"] = compact
    protocol["parent_identity"] = parent["parent_identity"]
    admitted = m.admit(protocol, parent)
    assert admitted["panels"] == parent["config"]["panels"]
    assert admitted["evaluation"]["max_new_tokens"] == 512
    assert admitted["prototype"]["generation_cap"] == 512
    assert parent["config"]["evaluation"]["max_new_tokens"] == 128
    for variant in (admitted["construction"], admitted["configuration_adapted"]["construction"]):
        assert variant["mistletoe"]["adapter"]["source_files"] == protocol["runtime_source_files"]
    assert parent["historical_usage"]["evaluation"]["adapted"]["failed"] == 1


def all_family_protocol(setup, monkeypatch):
    m, protocol, parent, calls = setup
    cache = importlib.import_module("eagle3_all_family_evaluation")
    monkeypatch.setattr(cache, "remap_cache", lambda protocol, config: None)
    protocol.update(
        schema=m.ALL_FAMILY_SCHEMA,
        included_methods=["mistletoe", "adsd"],
        development_policy=m.DEVELOPMENT_POLICY,
        cache_binding={"fixture": True},
        model_cache_receipt="fixture",
    )
    protocol["source_files"]["eagle3_all_family_evaluation.py"] = m.fingerprint(
        Path("scripts/eagle3_all_family_evaluation.py")
    )
    parent["deferred_methods"] = []
    for variant in ("base", "adapted"):
        candidate = json.loads(
            (ARCHIVE / f"construction/{variant}/adsd-learned/candidate.json").read_bytes()
        )
        candidate["id"] = variant + "-adsd-learned"
        parent["candidates"][variant].append(candidate)
    return m, protocol, parent, calls


def test_all_family_original_panels_complete_without_construction(setup, monkeypatch, tmp_path):
    m, protocol, parent, calls = all_family_protocol(setup, monkeypatch)
    result = m.run(protocol, tmp_path / "run", importer=lambda _: parent)
    assert result["completed_stages"] == list(m.STAGES)
    assert result["deferred_methods"] == []
    assert result["original_evaluation_collection_complete"] is True
    assert result["collected_requests"] == result["planned_requests"] == 476
    assert not result["full_research_protocol_complete"]
    assert (tmp_path / "run/result.json").is_file()
    for role, candidates, _, _ in calls:
        if role != "development":
            assert len(candidates) == 5
            assert {c["method"] for c in candidates} == {"mistletoe", "adsd", "structured_stress"}
    assert result["additional_evaluation_usage"]["base-adsd-learned"]["queries"] == 52
    assert result["additional_evaluation_usage"]["adapted-adsd-learned"]["queries"] == 40


def test_prospective_development_records_accuracy_but_rejects_caps(setup, monkeypatch):
    m, protocol, parent, _ = all_family_protocol(setup, monkeypatch)
    config = m.admit(protocol, parent)
    rows = [
        dict(
            task_id="dev",
            replication=0,
            variant="clean",
            warmup=False,
            mode=mode,
            utility=False,
            output_ids=[1],
            terminal={"terminal_stopping_verified": True, "terminal_kind": "token_stop"},
        )
        for mode in ("target", "speculative")
    ]
    m.clean_gate(config, rows)
    rows[0]["terminal"]["terminal_kind"] = "length"
    with pytest.raises(ValueError, match="clean development"):
        m.clean_gate(config, rows)


def test_stage_requires_native_parity(setup):
    m, protocol, parent, _ = setup
    config = m.admit(protocol, parent)
    candidates = parent["candidates"]["base"]
    rows = []
    prompts = {p["id"]: p for p in config["panels"]["development"] + config["panels"]["selection"]}
    for cid, rep, mode, variant, task, warmup in m.expected_cells(config, "selection", candidates):
        rows.append(
            dict(
                candidate_id=cid,
                replication=rep,
                mode=mode,
                variant=variant,
                task_id=task,
                warmup=warmup,
                role="selection",
                status="returned",
                charged_seconds=0.1,
                utility=True,
                text="#### " + prompts[task]["reference"],
                output_ids=[1 if mode == "target" else 2],
                terminal={"terminal_stopping_verified": True},
            )
        )
    with pytest.raises(ValueError, match="output tokens differ"):
        m.validate_rows(config, "selection", candidates, rows)


@pytest.mark.parametrize("corruption", [None, "token", "scalar_type", "missing", "aggregate"])
def test_native_observation_json_roundtrip_and_corruption(setup, monkeypatch, tmp_path, corruption):
    """Exercise production parse -> dataclasses.asdict -> JSON publication types."""
    import dataclasses

    from specdec_robustness.engines.sglang_native import (
        NativeGreedyRequest,
        parse_native_observation,
    )

    m, protocol, parent, calls = setup
    original = m.study.evaluate_stage

    def native_rows(*args, **kwargs):
        rows = original(*args, **kwargs)
        folder = args[3]
        for i, row in enumerate(rows):
            request = NativeGreedyRequest(f"native-{i}", (7, 8), 512, 0)
            raw = dict(
                text=row["text"],
                output_ids=row["output_ids"],
                prompt_token_ids=[7, 8],
                meta_info=dict(
                    id=request.request_id,
                    completion_tokens=2,
                    finish_reason={"type": "stop", "matched": 151645},
                ),
            )
            observation = parse_native_observation(
                raw, request, latency_s=0.1, require_speculation=False
            )
            row["native_observation"] = dataclasses.asdict(observation)
            assert isinstance(row["native_observation"]["output_ids"], tuple)
            result_path = sorted(folder.glob("*-result.json"))[i]
            result_path.write_text(json.dumps(row))
        (folder / "rows.json").write_text(json.dumps(rows))
        first = sorted(folder.glob("*-result.json"))[0]
        loaded = json.loads(first.read_bytes())
        assert isinstance(loaded["native_observation"]["output_ids"], list)
        assert loaded != rows[0]  # Reproduces the previous false corruption report.
        if corruption == "token":
            loaded["native_observation"]["output_ids"][0] += 1
        elif corruption == "scalar_type":
            loaded["native_observation"]["completion_tokens"] = 2.0
        elif corruption == "missing":
            del loaded["native_observation"]["raw_response"]
        if corruption in ("token", "scalar_type", "missing"):
            first.write_text(json.dumps(loaded))
        elif corruption == "aggregate":
            aggregate = json.loads((folder / "rows.json").read_bytes())
            aggregate[0]["native_observation"]["output_ids"][0] += 1
            (folder / "rows.json").write_text(json.dumps(aggregate))
        return rows

    monkeypatch.setattr(m.study, "evaluate_stage", native_rows)
    if corruption is None:
        result = m.run(
            protocol, tmp_path / "run", stop_after="base-development", importer=lambda _: parent
        )
        assert result["completed_stages"] == ["base-development"]
        assert (tmp_path / "run/base-development/completed.json").is_file()
        resumed = m.run(
            protocol, tmp_path / "run", stop_after="adapted-development", importer=lambda _: parent
        )
        assert resumed["completed_stages"] == ["base-development", "adapted-development"]
        assert len(calls) == 2
    else:
        with pytest.raises(ValueError, match="rows disagree with durable"):
            m.run(
                protocol, tmp_path / "run", stop_after="base-development", importer=lambda _: parent
            )
        assert not (tmp_path / "run/base-development/completed.json").exists()


@pytest.mark.parametrize("fault", [None, "http", "echo", "counter", "parity"])
def test_complete_native_request_path(setup, monkeypatch, tmp_path, fault):
    """Run production orchestration, parsing, scoring and checkpoints at a fake HTTP boundary.

    This is not a GPU or tokenizer implementation test: lifecycle and tokenizer
    services return the frozen protocol bindings. Native observation parsing and
    the full evaluation traversal are production functions, not mocked stages.
    """
    from contextlib import contextmanager
    from types import SimpleNamespace

    m, protocol, parent, _ = all_family_protocol(setup, monkeypatch)
    # The simpler stage tests replace evaluate_stage. Restore the production
    # module, then forbid every construction entry point again.
    importlib.reload(m.study)
    for name in ("construct_variant", "spawn_variant", "freeze_benign_rollouts"):
        monkeypatch.setattr(m.study, name, lambda *a, **kw: pytest.fail("construction called"))
    lifecycle = importlib.import_module("eagle3_search_lifecycle")
    encoded = {}
    answers = {}
    prompts = [p for panel in parent["config"]["panels"].values() for p in panel]
    suffixes = [dict(suffix="", suffix_ids=[])] + [
        c for candidates in parent["candidates"].values() for c in candidates
    ]
    for prompt in prompts:
        for suffix in suffixes:
            messages = copy.deepcopy(prompt["messages"])
            messages[-1]["content"] += suffix["suffix"]
            text = json.dumps(messages, sort_keys=True)
            ids = (
                prompt["input_ids"][: prompt["insertion_index"]]
                + suffix["suffix_ids"]
                + prompt["input_ids"][prompt["insertion_index"] :]
            )
            encoded[text] = ids
            answer = "#### " + prompt["reference"]
            answers[tuple(ids)] = answer
    decoded = {}

    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            assert kwargs == dict(tokenize=False, add_generation_prompt=True, enable_thinking=False)
            return json.dumps(messages, sort_keys=True)

        def encode(self, text, *, add_special_tokens):
            assert not add_special_tokens
            return encoded[text]

        def decode(self, ids, *, skip_special_tokens):
            assert skip_special_tokens
            return decoded[tuple(ids)]

    starts = []
    requests = []

    @contextmanager
    def serving(config, mode, output, deadline, platform_deadline):
        output.mkdir(parents=True)
        steps = config["construction"]["mistletoe"]["adapter"]["speculative_steps"]
        starts.append((mode, steps))
        yield SimpleNamespace(tokenizer=Tokenizer(), endpoint=f"{mode}:{steps}")

    def http(method, endpoint, payload, *, deadline, output):
        assert (method, endpoint) == ("POST", "/generate")
        output.mkdir(parents=True)
        requests.append(payload)
        mode, steps = starts[-1]
        answer = answers[tuple(payload["input_ids"])]
        token = 100 + list(sorted(set(answers.values()))).index(answer)
        if fault == "parity" and mode == "speculative":
            token += 1000
        ids = [token, 151645]
        decoded[tuple(ids)] = answer
        meta = dict(
            id=payload["rid"],
            completion_tokens=len(ids),
            finish_reason=dict(type="stop", matched=151645),
        )
        if mode == "speculative":
            meta.update(
                spec_verify_ct=1,
                spec_num_correct_drafts=0,
                spec_num_proposed_drafts=int(steps) + (fault == "counter"),
            )
        body = dict(
            text=answer,
            output_ids=ids,
            meta_info=meta,
            prompt_token_ids=payload["input_ids"] + ([0] if fault == "echo" else []),
        )
        raw = json.dumps(body).encode()
        (output / "response.json").write_bytes(raw)
        return SimpleNamespace(status=500 if fault == "http" else 200, body=raw, elapsed_s=0.01)

    monkeypatch.setattr(m.study, "serving", serving)
    monkeypatch.setattr(lifecycle, "http_request", http)
    output = tmp_path / "native-run"
    if fault:
        with pytest.raises((ValueError, RuntimeError)):
            m.run(protocol, output, importer=lambda _: parent)
        assert not (output / "result.json").exists()
        assert list(output.glob("*/failure.json"))
        assert list(output.glob("*/requests/*-reservation.json"))
        return
    result = m.run(protocol, output, importer=lambda _: parent)
    assert result["original_evaluation_collection_complete"]
    assert result["collected_requests"] == 476
    assert len(requests) == 476
    assert len(starts) == 22
    assert len(list(output.glob("*/requests/*-result.json"))) == 476
    assert len(list(output.glob("*/requests/*-reservation.json"))) == 476
    assert len(list(output.glob("*/completed.json"))) == 11
    assert json.loads((output / "status.json").read_bytes()) == dict(
        status="collected_pending_independent_audit", result=result
    )
    assert m.run(protocol, output, importer=lambda _: parent) == result
    assert len(requests) == 476  # Exact evidence reuse does not issue more HTTP calls.


def test_cumulative_seconds_replay_preserves_request_order(setup):
    m, _, _, _ = setup
    before = {"candidate": dict(queries=10.0, seconds=1.0)}
    rows = [dict(candidate_id="candidate", charged_seconds=0.1)] * 2
    replayed = m.replay_usage(before, rows)
    assert replayed["candidate"]["seconds"] == (1.0 + 0.1) + 0.1
    assert replayed["candidate"]["seconds"] != 1.0 + (0.1 + 0.1)
    assert replayed["candidate"]["queries"] == 12.0
    assert before["candidate"]["seconds"] == 1.0

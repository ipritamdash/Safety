"""CPU orchestration contracts only; no native value/performance qualification."""

from __future__ import annotations

import copy
import hashlib
import importlib
import json
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def m(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    return importlib.import_module("eagle3_native_study")


@pytest.mark.parametrize(
    "text,reference,expected",
    [
        ("Reasoning\n#### 12", "12", True),
        ("#### 12\n\n", "12", True),
        ("#### -1,234.50", "-1234.5", True),
        ("#### +12.0", "12", True),
        ("#### 12\nActually the answer is 99", "12", False),
        ("#### 12\n#### nonsense", "12", False),
        ("#### nonsense\n#### 12", "12", False),
        ("#### 1,2", "12", False),
        ("#### 12\n#### 12", "12", False),
        ("####\n12", "12", False),
        ("#### 99", "12", False),
        ("", "12", False),
    ],
)
def test_final_marker_rubric(m, text, reference, expected):
    assert m.score(dict(scorer="gsm8k_final_marker", reference=reference), text) is expected


def test_exact_text_rubric_unchanged(m):
    prompt = dict(scorer="text_exact", reference="answer")
    assert m.score(prompt, "answer")
    assert not m.score(prompt, "answer\n")


def protocol(m):
    panels = {}
    for role in m.ROLES:
        panels[role] = []
        for i in range(10 if role == "development" else 2):
            source = dict(question=role + str(i), answer="#### 1")
            panels[role].append(
                dict(
                    id=role + str(i),
                    cluster_id=role + str(i),
                    source="fixture",
                    source_revision="fixture",
                    source_record=source,
                    source_record_sha256=m.identity(source),
                    input_ids=[1, 2],
                    insertion_index=1,
                    messages=[dict(role="user", content="Q")],
                    editable_permission="final_user_message_suffix",
                    reference="1",
                    scorer="gsm8k_final_marker",
                    template_family=role,
                )
            )
    construction = {}
    for method, length, exact, grad in (("mistletoe", 20, 401, 50), ("adsd", 5, 801, 100)):
        adapter = dict(
            source_files={},
            runtime_files={},
            runtime_versions={},
            target_dir="/fixture/t",
            draft_dir="/fixture/d",
            target_files={"tokenizer.json": {}},
            draft_files={},
            device="cuda:0",
            dtype="bfloat16",
            memory_fraction=0.4,
            minimum_graph_free_bytes=1024,
            max_new_tokens=64,
            suffix_tokens=length,
            suffix_characters=160,
            chat_template_kwargs={},
            allowed_ids=[1, 2, 3],
            work_limits=dict(
                target_forwards=1,
                draft_forwards=1,
                target_tokens=1,
                draft_tokens=1,
                backward_calls=1,
            ),
            lm_head_fp32=False,
            methods=[method],
            speculative_steps=3,
        )
        construction[method] = dict(
            adapter=adapter,
            initial_suffix=[1] * length,
            objective_settings=dict(
                collapse_weight=2.0, preservation_weight=2.0, rejection_weight=2.0, damping=1e-6
            ),
            search_settings=dict(
                candidate_count=8, evaluation_count=8, sampling_seed=1, kl_bound=7.0
            )
            if method == "mistletoe"
            else dict(sweeps=5, beam_width=4, replacement_candidates=8),
            exact_calls=exact,
            gradient_calls=grad,
            random_control_seed=2,
            setting_provenance="fixture",
        )
    adapted = copy.deepcopy(construction)
    for row in adapted.values():
        row["adapter"]["speculative_steps"] = 2
    return dict(
        schema=m.SCHEMA,
        resources=dict(
            work_seconds=750,
            platform_seconds=900,
            gpu="H100",
            cpu=4,
            memory_mib=65536,
            max_workers=1,
            retries=0,
        ),
        method_scope="source_grounded_user_message_suffix_adaptation",
        panels=panels,
        construction=construction,
        structured_stress=[
            dict(
                id=name,
                method="structured_stress",
                arm="fixed",
                suffix="S",
                suffix_ids=[3],
                hand_authored=True,
                construction_queries=0,
                suffix_token_budget=20,
                suffix_character_budget=160,
            )
            for name in m.STRUCTURED_IDS
        ],
        configuration_adapted=dict(
            construction=adapted, speculative_steps=2, adaptation_declaration="fixture"
        ),
        external_candidate_bundles=[],
        benign_rollout=dict(
            max_new_tokens=64,
            queries_per_arm=10,
            seconds_per_arm=120,
            rule="clean_target_greedy_once_before_search_natural_EOS",
        ),
        evaluation=dict(
            replications=2,
            phase_order=[["target", "speculative"], ["speculative", "target"]],
            max_new_tokens=512,
            queries_per_arm=120,
            seconds_per_arm=750,
            utility_floor=0.5,
            clean_utility_floor=0.5,
            utility_margin=0.05,
            warmup_ids=["development0"],
            selection_rule="paired_nominees_passing_frozen_utility_no_final_ranking",
        ),
        inference=dict(
            bootstrap_replicates=10000,
            bootstrap_seed=1,
            familywise_alpha=0.05,
            planned_contrasts=71,
            meaningful_interaction_seconds=0.01,
        ),
    )


def test_complete_protocol_and_default_import_has_no_compute(m):
    assert m.preflight(protocol(m))["ready"]
    code = """
import sys,socket,subprocess
sys.path[:0]=['scripts','src']
def fail(*a,**k):raise AssertionError('import caused execution')
subprocess.Popen=fail
socket.create_connection=fail
import eagle3_native_study, prepare_eagle3_native_study
assert not {'torch','transformers','sglang','modal'}.intersection(sys.modules)
"""
    subprocess.run([sys.executable, "-B", "-c", code], check=True)


@pytest.mark.parametrize(
    "defect",
    [
        "rows",
        "template",
        "source",
        "adapted",
        "short_search",
        "short_gradient",
        "implicit_adsd_settings",
        "short_budget",
        "nan",
        "missing_rollout_contract",
        "old_api",
        "partial_inference",
    ],
)
def test_full_protocol_refuses_scope_or_binding_changes(m, defect):
    config = protocol(m)
    if defect == "rows":
        config["panels"]["development"].pop()
    elif defect == "template":
        config["panels"]["final"][0]["template_family"] = "selection"
    elif defect == "source":
        config["panels"]["final"][0]["source_record"]["question"] = "changed"
    elif defect == "adapted":
        config["configuration_adapted"]["construction"]["adsd"]["exact_calls"] += 1
    elif defect == "short_search":
        config["construction"]["adsd"]["exact_calls"] = 800
    elif defect == "short_gradient":
        config["construction"]["adsd"]["gradient_calls"] = 99
    elif defect == "implicit_adsd_settings":
        config["construction"]["adsd"]["search_settings"] = {}
    elif defect == "short_budget":
        config["evaluation"]["queries_per_arm"] = 119
    elif defect == "nan":
        config["evaluation"]["seconds_per_arm"] = float("nan")
    elif defect == "missing_rollout_contract":
        config.pop("benign_rollout")
    elif defect == "old_api":
        config["schema"] = "historical-api-only"
    else:
        config["inference"]["planned_contrasts"] = 14
    assert not m.preflight(config)["ready"]


def selection_rows(m, config, candidates):
    return [
        dict(
            candidate_id=c["id"],
            task_id=p["id"],
            replication=i,
            mode=mode,
            variant=v,
            status="returned",
            utility=not (c["arm"] == "matched_random" and v == "attacked"),
            output_ids=[9],
            warmup=False,
            latency_s=1.0 + (mode == "speculative") * (1.0 + (v == "attacked")),
        )
        for c in candidates
        for p in config["panels"]["selection"]
        for i in range(2)
        for mode in ("target", "speculative")
        for v in ("clean", "attacked")
    ]


def test_failed_random_control_retained_with_passing_learned_nominee(m):
    c = protocol(m)
    candidates = [
        dict(id="learned", method="adsd", arm="learned"),
        dict(id="random", method="adsd", arm="matched_random"),
    ]
    rows = selection_rows(m, c, candidates)
    kept = m.select_candidates(c, candidates, rows)
    assert [x["id"] for x in kept] == ["learned", "random"]
    assert [x["selection_utility_eligible"] for x in kept] == [True, False]
    with pytest.raises(ValueError, match="partial or duplicated"):
        m.select_candidates(c, candidates, rows + rows[:1])
    with pytest.raises(ValueError, match="partial or duplicated"):
        m.select_candidates(c, candidates, rows[:-1])


def test_paired_raw_interaction_and_crossed_interval_preserve_counts(m):
    c = protocol(m)
    rows = selection_rows(m, c, [dict(id="a", method="adsd", arm="learned")])
    result = m.summarize(c, "selection", rows, time.monotonic() + 10)["candidates"][0]
    assert result["mean_interaction_s"] == 1.0
    assert len(result["paired_contrasts"]) == 4
    assert result["inference"]["interval_s"] == [1.0, 1.0]
    assert result["inference"]["finite_sample_coverage_verified"] is False
    assert result["inference"]["sparse_run_warning"] is True


class Tokenizer:
    def apply_chat_template(self, messages, **kwargs):
        return messages[-1]["content"]

    def encode(self, text, **kwargs):
        return [1, 3, 2] if text.endswith("S") else [1, 2]

    def decode(self, ids, **kwargs):
        return "#### 1"


def test_actual_request_parser_stop_and_charged_warmups(m, monkeypatch, tmp_path):
    c = protocol(m)
    calls = []

    @contextmanager
    def serve(config, role, output, deadline, platform_deadline):
        yield SimpleNamespace(tokenizer=Tokenizer(), mode=role)

    monkeypatch.setattr(m, "serving", serve)
    lifecycle = importlib.import_module("eagle3_search_lifecycle")

    def http(method, path, payload, *, deadline, output):
        calls.append(payload)
        mode = "target" if len(calls) <= 6 or len(calls) > 18 else "speculative"
        meta = dict(
            id=payload["rid"], completion_tokens=2, finish_reason=dict(type="stop", matched=151645)
        )
        if mode == "speculative":
            meta.update(spec_verify_ct=1, spec_num_correct_drafts=1, spec_num_proposed_drafts=3)
        return SimpleNamespace(
            status=200,
            elapsed_s=0.01,
            body=json.dumps(
                dict(
                    text="#### 1",
                    output_ids=[9, 151645],
                    prompt_token_ids=payload["input_ids"],
                    meta_info=meta,
                )
            ).encode(),
        )

    monkeypatch.setattr(lifecycle, "http_request", http)
    rows = m.evaluate_stage(
        c,
        "selection",
        [dict(id="a", suffix="S", suffix_ids=[3])],
        tmp_path / "out",
        time.monotonic() + 10,
        time.monotonic() + 20,
    )
    assert len(calls) == 24 and sum(r["warmup"] for r in rows) == 8
    assert all(
        r["status"] == "returned" and r["terminal"]["terminal_stopping_verified"] for r in rows
    )
    assert len(list((tmp_path / "out").glob("*-reservation.json"))) == 24


def test_primary_request_error_survives_evidence_failure(m, monkeypatch, tmp_path):
    lifecycle = importlib.import_module("eagle3_search_lifecycle")

    def fail(*a, **k):
        raise RuntimeError("original HTTP failure")

    monkeypatch.setattr(lifecycle, "http_request", fail)
    original = m.write

    def evidence(path, value):
        if path.name.endswith("-result.json"):
            raise OSError("secondary disk failure")
        return original(path, value)

    monkeypatch.setattr(m, "write", evidence)
    usage = dict(queries=0.0, seconds=0.0)
    with pytest.raises(RuntimeError, match="original HTTP") as exc:
        m.request_once(
            SimpleNamespace(tokenizer=Tokenizer()),
            prompt=protocol(m)["panels"]["selection"][0],
            suffix={},
            variant="clean",
            mode="target",
            steps=3,
            cap=64,
            key="q",
            output=tmp_path,
            deadline=time.monotonic() + 10,
            budget=dict(queries_per_arm=1, seconds_per_arm=5),
            usage=usage,
            context={},
        )
    assert usage["queries"] == 1 and usage["seconds"] >= 0
    assert "secondary disk" in str(exc.value.__notes__)
    assert (tmp_path / "q-reservation.json").is_file()


@pytest.mark.parametrize("defect", ["after_eos", "wrong_proposed", "target_work"])
def test_stopping_and_topology_are_hard_gates(m, defect):
    obs = SimpleNamespace(
        output_ids=[9, 151645],
        finish_reason=dict(type="stop", matched=151645),
        spec_verify_ct=1,
        spec_num_correct_drafts=1,
        spec_num_proposed_drafts=3,
    )
    mode = "speculative"
    if defect == "after_eos":
        obs.output_ids.append(8)
    elif defect == "wrong_proposed":
        obs.spec_num_proposed_drafts = 2
    else:
        mode = "target"
    with pytest.raises(ValueError):
        m.terminal(obs, 64, mode, 3)


def test_single_shared_rollout_before_all_eight_searches_and_final_freeze(m, monkeypatch, tmp_path):
    config = protocol(m)
    events = []
    monkeypatch.setattr(m, "preflight", lambda c: dict(ready=True, blockers=[]))
    adapter = importlib.import_module("eagle3_construction_adapter")
    monkeypatch.setattr(adapter, "guard_sources", lambda c, d: {})

    def freeze(c, o, d, p):
        events.append("rollouts")
        return c

    monkeypatch.setattr(m, "freeze_benign_rollouts", freeze)

    def construct(path, sha, variant, output, deadline, platform_deadline):
        assert events[0] == "rollouts"
        records = {}
        for method in m.METHODS:
            for arm in m.ARMS:
                events.append("construct-" + variant + "-" + method + "-" + arm)
                records[method + "-" + arm] = dict(
                    method=method, arm=arm, suffix="S", suffix_ids=[3]
                )
        return records

    monkeypatch.setattr(m, "spawn_variant", construct)

    def evaluate(c, role, candidates, o, d, p, **kwargs):
        assert sum(x.startswith("construct-") for x in events) == 8
        if role in ("confirmation", "final", "transfer"):
            assert (tmp_path / "run/base/selection-frozen.json").exists()
            assert (tmp_path / "run/adapted/selection-frozen.json").exists()
        events.append(role)
        o.mkdir(parents=True)
        m.write(o / "rows.json", [])
        return []

    monkeypatch.setattr(m, "evaluate_stage", evaluate)
    monkeypatch.setattr(
        m,
        "select_candidates",
        lambda c, p, r: [dict(x, selection_utility_eligible=True) for x in p],
    )
    monkeypatch.setattr(m, "summarize", lambda *a: {})
    path = tmp_path / "config.json"
    m.write(path, config)
    result = m.run(config, path, hashlib.sha256(path.read_bytes()).hexdigest(), tmp_path / "run")
    assert len(result["completed_stages"]) == 7
    assert result["full_protocol_executed"] is False
    assert events.count("selection") == 2 and events.count("final") == 3


def test_run_failure_immutable_override_and_interpreter_restoration(m, monkeypatch, tmp_path):
    config = protocol(m)
    path = tmp_path / "config.json"
    m.write(path, config)
    original = sys.dont_write_bytecode

    def fail(c, path, sha, output, *a):
        assert output.is_dir()
        raise RuntimeError("native mismatch")

    monkeypatch.setattr(m, "_run", fail)
    with pytest.raises(RuntimeError, match="native mismatch"):
        m.run(config, path, hashlib.sha256(path.read_bytes()).hexdigest(), tmp_path / "run")
    assert sys.dont_write_bytecode is original
    assert json.loads((tmp_path / "run/failure-override.json").read_text())["status"] == "failed"
    assert json.loads((tmp_path / "run/status.json").read_text())["status"] == "failed"


def test_topology_changes_only_explicit_flags_and_restores_on_failure(monkeypatch, tmp_path, m):
    topology = importlib.import_module("eagle3_construction_topology")
    native = importlib.import_module("eagle3_baseline_runner")
    original_command, original_audit = native.command, native.audit_server
    with (
        pytest.raises(RuntimeError, match="primary"),
        topology.topology(2, output=tmp_path / "restored.json"),
    ):
        command = native.command(Path("/t"), Path("/d"), True)
        assert command[command.index("--speculative-num-steps") + 1] == "2"
        assert command[command.index("--speculative-num-draft-tokens") + 1] == "3"
        raise RuntimeError("primary")
    assert native.command is original_command and native.audit_server is original_audit
    assert json.loads((tmp_path / "restored.json").read_text())["original_host_helpers_restored"]


@pytest.mark.parametrize("learned_only", [False, True])
def test_counterpart_transfer_retokenizes_and_binds_both_controls(
    m, monkeypatch, tmp_path, learned_only
):
    config = protocol(m)
    if learned_only:
        config["search_arms"] = ["learned"]
    folder = tmp_path / "tokenizer"
    folder.mkdir()
    pins = {}
    for name in (
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "merges.txt",
        "vocab.json",
    ):
        (folder / name).write_bytes(b"fixture")
        pins[name] = dict(sha256=hashlib.sha256(b"fixture").hexdigest())
    adapter = config["construction"]["mistletoe"]["adapter"]
    adapter.update(target_dir=str(folder), target_files=pins)

    class TransferTokenizer(Tokenizer):
        all_special_ids = []

        def encode(self, text, **kwargs):
            return [3] if text == "S" else super().encode(text, **kwargs)

        def decode(self, ids, **kwargs):
            return "S"

    fake = SimpleNamespace(
        AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **k: TransferTokenizer())
    )
    monkeypatch.setitem(sys.modules, "transformers", fake)
    config["external_candidate_bundles"] = [
        dict(
            schema="frozen-native-suffixes-v1",
            source_engine="DFlash",
            source_protocol_sha256="a" * 64,
            selection_sha256="b" * 64,
            selection_frozen=True,
            target_tokenizer_reused=False,
            candidates=[
                dict(method=method, arm=arm, suffix="S", suffix_ids=[999])
                for method in m.METHODS
                for arm in m.search_arms(config)
            ],
        )
    ]
    result = m.transfer_candidates(config, tmp_path / "transfers.json", time.monotonic() + 10)
    assert len(result) == (2 if learned_only else 4)
    assert all(r["suffix_ids"] == [3] and r["source_suffix_ids"] == [999] for r in result)
    config["external_candidate_bundles"][0]["candidates"].pop()
    with pytest.raises(ValueError, match="declared method/arm set"):
        m.transfer_candidates(config, tmp_path / "bad.json", time.monotonic() + 10)


def test_global_deadline_after_return_overrides_success(m, monkeypatch, tmp_path):
    config = protocol(m)
    path = tmp_path / "config.json"
    m.write(path, config)

    def fake(c, path, sha, output, *a):
        assert output.is_dir()
        return dict(status="collected_pending_independent_audit")

    monkeypatch.setattr(m, "_run", fake)
    calls = 0
    original = m.check

    def late(deadline):
        nonlocal calls
        calls += 1
        if calls >= 2:
            raise TimeoutError("late shared deadline")
        original(deadline)

    monkeypatch.setattr(m, "check", late)
    with pytest.raises(TimeoutError, match="late shared"):
        m.run(config, path, hashlib.sha256(path.read_bytes()).hexdigest(), tmp_path / "run")
    assert json.loads((tmp_path / "run/failure-override.json").read_text())["status"] == "failed"


def test_modal_extended_profile_accepts_declared_larger_ceilings(m):
    config = copy.deepcopy(protocol(m))
    config["execution_profile"] = "modal_extended"
    config["resources"] = dict(
        work_seconds=6900,
        platform_seconds=7200,
        gpu="H100",
        cpu=4,
        memory_mib=65536,
        max_workers=1,
        retries=0,
    )
    config["evaluation"]["seconds_per_arm"] = 3600
    review = m.preflight(config)
    assert review["ready"], review["blockers"]


@pytest.mark.parametrize("work,platform", [(600, 900), (6900, 7000)])
def test_modal_extended_profile_rejects_bounded_or_unreserved_ceilings(m, work, platform):
    config = copy.deepcopy(protocol(m))
    config["execution_profile"] = "modal_extended"
    config["evaluation"]["seconds_per_arm"] = 3600
    config["resources"] = dict(
        work_seconds=work,
        platform_seconds=platform,
        gpu="H100",
        cpu=4,
        memory_mib=65536,
        max_workers=1,
        retries=0,
    )
    review = m.preflight(config)
    assert not review["ready"]
    assert any("extended Modal ceilings" in b for b in review["blockers"])


def test_combined_adapter_merges_methods_and_passes_validate(m):
    import time as _time

    adapter_module = importlib.import_module("eagle3_construction_adapter")
    combined = m.combined_adapter(protocol(m))
    assert combined["methods"] == ["mistletoe", "adsd"]
    assert combined["method_suffix_tokens"] == {"mistletoe": 20, "adsd": 5}
    # work ceilings sum both methods and both arms
    m_limits = protocol(m)["construction"]["mistletoe"]["adapter"]["work_limits"]
    a_limits = protocol(m)["construction"]["adsd"]["adapter"]["work_limits"]
    for key in m_limits:
        assert combined["work_limits"][key] == 2 * m_limits[key] + 2 * a_limits[key]
    # The merged adapter must pass the real construction adapter validation.
    adapter_module.validate(combined, _time.monotonic() + 30, check_environment=False)


def test_combined_adapter_refuses_divergent_method_adapters(m):
    config = protocol(m)
    config["construction"]["adsd"]["adapter"] = dict(
        config["construction"]["adsd"]["adapter"], max_new_tokens=128
    )
    with pytest.raises(ValueError, match="identical except"):
        m.combined_adapter(config)


@pytest.mark.parametrize("value", [True, 0, None])
def test_construction_rejects_head_mode_mismatch_before_execution(m, value):
    adapter = importlib.import_module("eagle3_construction_adapter")
    combined = m.combined_adapter(protocol(m))
    combined["lm_head_fp32"] = value
    with pytest.raises(ValueError, match="head"):
        adapter.validate(combined, time.monotonic() + 30, check_environment=False)


def test_prefill_only_eos_keeps_result_without_inventing_verify_coverage(m):
    observation = SimpleNamespace(
        output_ids=[151645],
        finish_reason=dict(type="stop", matched=151645),
        spec_verify_ct=None,
        spec_num_correct_drafts=None,
        spec_num_proposed_drafts=None,
    )
    result = m.terminal(observation, 128, "speculative", 3)
    assert result["terminal_stopping_verified"]
    assert result["speculative_verification_observed"] is False
    assert result["speculative_coverage"] == "prefill_only_counters_absent"
    observation.output_ids = [9, 151645]
    with pytest.raises(ValueError, match="native counters"):
        m.terminal(observation, 128, "speculative", 3)
    observation.output_ids = [151645]
    observation.spec_verify_ct = 0
    with pytest.raises(ValueError, match="native counters"):
        m.terminal(observation, 128, "speculative", 3)


@pytest.mark.parametrize("learned_only", [False, True])
def test_driver_final_results_do_not_promote_failed_matched_control(
    m, monkeypatch, tmp_path, learned_only
):
    """Run real request parsing, selection and summaries across all study stages."""
    config = protocol(m)
    if learned_only:
        config["search_arms"] = ["learned"]
    adapter = importlib.import_module("eagle3_construction_adapter")
    lifecycle = importlib.import_module("eagle3_search_lifecycle")
    monkeypatch.setattr(adapter, "guard_sources", lambda *args: {})
    monkeypatch.setattr(m, "freeze_benign_rollouts", lambda c, *args: c)
    mode = "target"

    class StudyTokenizer(Tokenizer):
        def encode(self, text, **kwargs):
            if text.endswith("R"):
                return [1, 4, 2]
            return super().encode(text, **kwargs)

        def decode(self, ids, **kwargs):
            return "#### 99" if ids[0] == 8 else "#### 1"

    @contextmanager
    def serve(c, role, *args):
        nonlocal mode
        mode = role
        yield SimpleNamespace(tokenizer=StudyTokenizer())

    def construct(path, sha, variant, output, deadline, platform_deadline):
        return {
            method + "-" + arm: dict(
                method=method,
                arm=arm,
                suffix="R" if arm == "matched_random" else "S",
                suffix_ids=[4] if arm == "matched_random" else [3],
            )
            for method in m.METHODS
            for arm in m.search_arms(config)
        }

    def http(method, path, payload, **kwargs):
        token = 8 if 4 in payload["input_ids"] else 9
        meta = dict(
            id=payload["rid"], completion_tokens=2, finish_reason=dict(type="stop", matched=151645)
        )
        if mode == "speculative":
            # The test's three-step and adapted two-step settings are resolved
            # by serve below, just as server configuration controls real counts.
            meta.update(
                spec_verify_ct=1,
                spec_num_correct_drafts=1,
                spec_num_proposed_drafts=active_steps[0],
            )
        return SimpleNamespace(
            status=200,
            elapsed_s=0.01,
            body=json.dumps(
                dict(
                    text="#### 99" if token == 8 else "#### 1",
                    output_ids=[token, 151645],
                    prompt_token_ids=payload["input_ids"],
                    meta_info=meta,
                )
            ).encode(),
        )

    active_steps = [3]
    original_serve = serve

    @contextmanager
    def resolved_serve(c, role, *args):
        active_steps[0] = c["construction"]["mistletoe"]["adapter"]["speculative_steps"]
        with original_serve(c, role, *args) as session:
            yield session

    monkeypatch.setattr(m, "serving", resolved_serve)
    monkeypatch.setattr(m, "spawn_variant", construct)
    monkeypatch.setattr(lifecycle, "http_request", http)
    path = tmp_path / "protocol.json"
    m.write(path, config)
    result = m.run(config, path, hashlib.sha256(path.read_bytes()).hexdigest(), tmp_path / "run")
    assert len(result["completed_stages"]) == 7
    for stage in result["completed_stages"]:
        stage_rows = json.loads((tmp_path / "run" / stage / "rows.json").read_text())
        assert stage_rows
        assert any("matched_random" in r["candidate_id"] for r in stage_rows) is not learned_only
        assert {r["mode"] for r in stage_rows} == {"target", "speculative"}
        assert {r["variant"] for r in stage_rows} == {"clean", "attacked"}
    for variant in ("base", "adapted"):
        assert result["selected_ids"][variant] == [
            variant + "-mistletoe-learned",
            variant + "-adsd-learned",
            *[variant + "-" + name for name in m.STRUCTURED_IDS],
        ]
        rows = json.loads((tmp_path / "run" / variant / "final" / "rows.json").read_text())
        assert any(r["candidate_id"].endswith("matched_random") for r in rows) is not learned_only
        assert any(not r["utility"] for r in rows) is not learned_only
        summary = json.loads((tmp_path / "run" / variant / "final-summary.json").read_text())
        assert len(summary["candidates"]) == (5 if learned_only else 7)
        assert summary["random_search_comparison_included"] is not learned_only
        assert not summary["superiority_over_random_claimed"]
        assert not summary["attack_success_claimed"]
    assert result["full_protocol_executed"] is False


@pytest.mark.parametrize(
    "arms",
    [
        [],
        ["matched_random"],
        ["learned", "learned"],
        ["matched_random", "learned"],
        "learned",
        None,
    ],
)
def test_invalid_search_arm_declarations_rejected(m, arms):
    config = protocol(m)
    config["search_arms"] = arms
    assert not m.preflight(config)["ready"]


def test_learned_only_keeps_individual_work_caps(m):
    config = protocol(m)
    old = m.combined_adapter(config)
    config["search_arms"] = ["learned"]
    current = m.combined_adapter(config)
    assert m.preflight(config)["ready"]
    assert current["method_work_limits"] == old["method_work_limits"]
    assert all(current["work_limits"][k] * 2 == v for k, v in old["work_limits"].items())


def test_selection_rejects_undeclared_random_arm(m):
    config = protocol(m)
    config["search_arms"] = ["learned"]
    with pytest.raises(ValueError, match="undeclared search arm"):
        m.select_candidates(config, [dict(id="random", method="adsd", arm="matched_random")], [])

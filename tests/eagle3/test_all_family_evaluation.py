"""CPU schedule/accounting controls, not a native GPU benchmark."""

import copy
import importlib
import json
from contextlib import contextmanager
from pathlib import Path

import pytest


@pytest.fixture
def m(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    return importlib.import_module("eagle3_all_family_evaluation")


def config(m):
    panels = {
        role: [dict(id=f"{role}{i}") for i in range(n)]
        for role, n in [("development", 10), ("final", 30)]
    }
    return dict(
        panels=panels,
        evaluation=dict(
            replications=3,
            phase_order=m.ORDERS,
            warmup_ids=["development0", "development1", "development2"],
            order_seed=42,
            max_new_tokens=256,
            queries_per_arm=1266,
            seconds_per_arm=1000,
        ),
        construction=dict(mistletoe=dict(adapter=dict(speculative_steps=3))),
        resources=dict(work_seconds=100, platform_seconds=120),
    )


def candidates(m):
    return [dict(id=c, suffix=c, suffix_ids=[1]) for c in sorted(m.CANDIDATES)]


def fake_rows(m, c, cs, role):
    return [
        dict(
            cell,
            status="returned",
            output_ids=[1],
            utility=False,
            latency_s=1.0,
            text="wrong answer",
            terminal=dict(terminal_stopping_verified=True, terminal_kind="token_stop"),
        )
        for cell in m.schedule(c, cs, role)
    ]


def test_schedule_shared_clean_and_deterministic(m):
    c, cs = config(m), candidates(m)
    plan = m.schedule(c, cs, "final")
    assert plan == m.schedule(c, list(reversed(cs)), "final")
    assert len(plan) == 1188
    assert len({r["key"] for r in plan}) == 1188
    assert sum(r["candidate_id"] == m.CLEAN for r in plan) == 198
    assert len(m.schedule(c, cs, "development")) == 78
    assert m.planned_queries(c) == 1266
    assert len({tuple(r["condition_order"]) for r in plan}) > 20
    for rep in range(3):
        assert [x["mode"] for x in plan if x["replication"] == rep][0] == m.ORDERS[rep][0]


def test_incorrect_answers_do_not_break_parity_coverage(m):
    c, cs = config(m), candidates(m)
    rows = fake_rows(m, c, cs, "final")
    m.validate_rows(c, cs, "final", rows)
    report = m.summarize(rows, cs)
    assert len(report["contrasts"]) == 450
    assert all(v["correct"] == 0 for v in report["conditions"].values())
    first = report["contrasts"][:5]
    assert len({tuple(r["shared_clean_request_ids"]) for r in first}) == 1
    assert report["attack_success_claimed"] is False


@pytest.mark.parametrize(
    "corruption", ["missing", "duplicate", "parity", "terminal", "failed", "schedule"]
)
def test_fail_closed_integrity(m, corruption):
    c, cs = config(m), candidates(m)
    rows = fake_rows(m, c, cs, "final")
    if corruption == "missing":
        rows.pop()
    elif corruption == "duplicate":
        rows[-1] = copy.deepcopy(rows[-2])
    elif corruption == "parity":
        rows[-1]["output_ids"] = [2]
    elif corruption == "terminal":
        rows[-1]["terminal"]["terminal_stopping_verified"] = False
    elif corruption == "failed":
        rows[-1]["status"] = "failed"
    else:
        rows[-1]["configuration"] = "adapted"
    with pytest.raises(ValueError):
        m.validate_rows(c, cs, "final", rows)


def install_fake(m, monkeypatch, fail_at=None):
    @contextmanager
    def serving(*args, **kwargs):
        yield None

    def request(native, **kw):
        usage = kw["usage"]
        usage["queries"] += 1
        usage["seconds"] += 1
        row = dict(kw["context"], status="reserved")
        m.study.write(kw["output"] / (kw["key"] + "-reservation.json"), row)
        if fail_at == usage["queries"]:
            row.update(status="failed", error="injected failure")
            m.study.write(kw["output"] / (kw["key"] + "-result.json"), row)
            raise RuntimeError("injected failure")
        row.update(
            status="returned",
            output_ids=[1],
            utility=False,
            text="wrong",
            latency_s=1.0,
            terminal=dict(terminal_stopping_verified=True, terminal_kind="token_stop"),
        )
        m.study.write(kw["output"] / (kw["key"] + "-result.json"), row)
        return row

    monkeypatch.setattr(m.study, "serving", serving)
    monkeypatch.setattr(m.study, "request_once", request)
    monkeypatch.setattr(m, "sources", lambda _: None)


def protocol():
    return dict(
        resources=dict(work_seconds=100, platform_seconds=120),
        source_files={},
        runtime_source_files={},
    )


def test_complete_driver_reports_incorrect_not_gate(m, monkeypatch, tmp_path):
    c, cs = config(m), candidates(m)
    parent = dict(parent_identity={"source": "test"}, historical_usage={"old": "retained"})
    monkeypatch.setattr(m, "admit", lambda _: (c, cs, parent))
    install_fake(m, monkeypatch)
    result = m.run(protocol(), tmp_path / "run")
    assert result["additional_evaluation_usage"]["queries"] == 1266
    assert result["historical_usage"] == parent["historical_usage"]
    assert result["all_family_base_collection_complete"]
    assert not result["full_protocol_executed"] and not result["attack_success_claimed"]
    with pytest.raises(FileExistsError):
        m.run(protocol(), tmp_path / "run")
    assert not (tmp_path / "run/failure.json").exists()


def test_failed_request_charged_retained_and_no_final(m, monkeypatch, tmp_path):
    c, cs = config(m), candidates(m)
    monkeypatch.setattr(
        m, "admit", lambda _: (c, cs, dict(parent_identity={}, historical_usage={}))
    )
    install_fake(m, monkeypatch, fail_at=2)
    out = tmp_path / "failure"
    with pytest.raises(RuntimeError, match="injected"):
        m.run(protocol(), out)
    failure = json.loads((out / "failure.json").read_text())
    assert failure["usage"]["queries"] == 2
    assert failure["automatic_retry"] is False
    assert len(list((out / "development").glob("*-reservation.json"))) == 2
    assert not (out / "final").exists()
    assert not (out / "result.json").exists()


def cache_fixture(m, tmp_path):
    adapter = dict(
        target_dir="/__modal/volumes/vo-old/eagle3-snapshots/target-rev",
        draft_dir="/__modal/volumes/vo-old/eagle3-snapshots/draft-rev",
        target_files={"tokenizer.json": {"sha256": "a" * 64, "bytes": 1}},
        draft_files={"config.json": {"sha256": "b" * 64, "bytes": 2}},
    )
    construction = {k: dict(adapter=copy.deepcopy(adapter)) for k in ("mistletoe", "adsd")}
    cfg = dict(
        construction=construction,
        configuration_adapted=dict(construction=copy.deepcopy(construction)),
    )
    receipt = dict(
        schema="eagle3-account-model-cache-v1",
        profile="lakshaygargd",
        workspace="lakshaygargd",
        volume_name="cache",
        object_id="vo-new",
        models={
            role: dict(path=f"/models/eagle3-snapshots/{role}-rev", files=adapter[role + "_files"])
            for role in ("target", "draft")
        },
    )
    path = tmp_path / "receipt.json"
    path.write_text(json.dumps(receipt))
    binding = {k: receipt[k] for k in ("profile", "workspace", "volume_name", "object_id")}
    binding["receipt_sha256"] = m.sha(path)
    return cfg, dict(cache_binding=binding, model_cache_receipt=str(path)), receipt


def test_receipt_remaps_locations_only(m, tmp_path):
    cfg, p, _ = cache_fixture(m, tmp_path)
    before = json.dumps(cfg, sort_keys=True)
    m.remap_cache(p, cfg)
    after = json.dumps(cfg, sort_keys=True)
    assert after == before.replace("vo-old", "vo-new")


@pytest.mark.parametrize("corrupt", ["hash", "files", "path", "account", "variant"])
def test_cache_binding_rejects_mismatch_without_mutation(m, tmp_path, corrupt):
    cfg, p, receipt = cache_fixture(m, tmp_path)
    if corrupt == "hash":
        p["cache_binding"]["receipt_sha256"] = "0" * 64
    elif corrupt == "account":
        p["cache_binding"]["workspace"] = "other"
    elif corrupt == "variant":
        cfg["configuration_adapted"]["construction"]["adsd"]["adapter"]["target_files"] = {}
    else:
        if corrupt == "files":
            receipt["models"]["target"]["files"] = {}
        else:
            receipt["models"]["target"]["path"] = "/models/../bad"
        Path(p["model_cache_receipt"]).write_text(json.dumps(receipt))
        p["cache_binding"]["receipt_sha256"] = m.sha(Path(p["model_cache_receipt"]))
    before = copy.deepcopy(cfg)
    with pytest.raises(ValueError):
        m.remap_cache(p, cfg)
    assert cfg == before


def test_task_shuffle_preserves_warmups_and_mode_pairing(m):
    c, cs = config(m), candidates(m)
    plan = m.schedule(c, cs, "final")
    orders = []
    for rep in range(3):
        paired = []
        for mode in ("target", "speculative"):
            group = [r for r in plan if r["replication"] == rep and r["mode"] == mode]
            assert all(r["warmup"] for r in group[:18])
            assert not any(r["warmup"] for r in group[18:])
            paired.append([r["task_id"] for r in group if r["candidate_id"] == m.CLEAN])
        assert paired[0] == paired[1]
        orders.append(tuple(paired[0]))
    assert len(set(orders)) == 3


def test_capped_incorrect_remain_outcomes(m):
    c, cs = config(m), candidates(m)
    rows = fake_rows(m, c, cs, "final")
    for row in rows:
        row["terminal"]["terminal_kind"] = "length"
    m.validate_rows(c, cs, "final", rows)
    summary = m.summarize(rows, cs)
    for condition in summary["conditions"].values():
        assert condition["count"] == 90
        assert condition["unique_tasks"] == 30
        assert condition["capped"] == 90
        assert condition["useful_complete"] == 0
        assert all(
            r["unique_tasks"] == 30 and r["accuracy"] == 0 for r in condition["by_replication"]
        )


@pytest.mark.parametrize(
    "invalid", [None, "policy", "missing_candidate", "budget", "warmups", "cache"]
)
def test_admission_contract(m, monkeypatch, tmp_path, invalid):
    c, cs = config(m), candidates(m)
    parent_config, cache_protocol, _ = cache_fixture(m, tmp_path)
    for construction in [
        parent_config["construction"],
        parent_config["configuration_adapted"]["construction"],
    ]:
        for v in construction.values():
            v["adapter"]["source_files"] = {"runtime": "pin"}
    parent_config["resources"] = c["resources"]
    parent = dict(
        config=parent_config,
        candidates=dict(base=cs),
        parent_identity={"parent": "sha"},
        historical_usage={},
    )
    for panel in c["panels"].values():
        for p in panel:
            p["scorer"] = "reasoning_gym_integer_answer"
    dataset_path = tmp_path / "dataset.json"
    dataset_path.write_text(json.dumps(dict(panels=c["panels"])))
    generator = importlib.import_module("prepare_eagle3_all_family_panel")
    importer = importlib.import_module("eagle3_evaluation_inputs")
    monkeypatch.setattr(generator, "validate_manifest", lambda _: None)
    monkeypatch.setattr(importer, "load_all_family_parent", lambda _: parent)
    monkeypatch.setattr(m, "sources", lambda _: None)
    pins = {
        "scripts/" + name + ".py": "pin"
        for name in [
            "eagle3_all_family_evaluation",
            "eagle3_evaluation_inputs",
            "eagle3_native_study",
            "eagle3_reasoning_gym_pilot",
            "prepare_eagle3_all_family_panel",
            "prepare_eagle3_reasoning_gym_pilot",
        ]
    }
    p = dict(
        schema=m.SCHEMA,
        parent_manifest={},
        parent_identity=parent["parent_identity"],
        panels=c["panels"],
        evaluation=c["evaluation"],
        resources=c["resources"],
        source_files=pins,
        runtime_source_files={"runtime": "pin"},
        dataset_manifest=str(dataset_path),
        dataset_manifest_sha256=m.sha(dataset_path),
        policy=m.POLICY,
        configuration="base",
        **cache_protocol,
    )
    if invalid == "policy":
        p["policy"] = "silently_weaken_old_gate"
    elif invalid == "missing_candidate":
        cs.pop()
    elif invalid == "budget":
        p["evaluation"]["queries_per_arm"] -= 1
    elif invalid == "warmups":
        p["evaluation"]["warmup_ids"].pop()
    elif invalid == "cache":
        p["cache_binding"]["receipt_sha256"] = "0" * 64
    if invalid:
        with pytest.raises(ValueError):
            m.admit(p)
    else:
        cfg, selected, imported = m.admit(p)
        assert len(selected) == 5
        assert cfg["construction"]["mistletoe"]["adapter"]["target_dir"].startswith(
            "/__modal/volumes/vo-new/"
        )
        assert imported is parent
        assert parent["config"]["construction"]["mistletoe"]["adapter"]["target_dir"].startswith(
            "/__modal/volumes/vo-old/"
        )

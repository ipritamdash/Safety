"""Regression controls for study admission, output ownership and result coverage."""

import copy
import hashlib
import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_eagle3_native_prototype import prototype
from test_eagle3_native_study import protocol


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    return importlib.import_module("eagle3_native_study")


def test_rejected_existing_output_is_never_modified(study, tmp_path):
    config = protocol(study)
    path = tmp_path / "protocol.json"
    study.write(path, config)
    output = tmp_path / "other-run"
    output.mkdir()
    original = b'{"owner":"prior-attempt"}\n'
    (output / "original.json").write_bytes(original)
    with pytest.raises(FileExistsError):
        study.run(config, path, hashlib.sha256(path.read_bytes()).hexdigest(), output)
    assert {p.name: p.read_bytes() for p in output.iterdir()} == {"original.json": original}


def test_zero_verify_counters_cannot_describe_multi_token_speculation(study):
    obs = SimpleNamespace(
        output_ids=(9, 151645),
        finish_reason={"type": "stop", "matched": 151645},
        spec_verify_ct=0,
        spec_num_correct_drafts=0,
        spec_num_proposed_drafts=0,
    )
    with pytest.raises(ValueError, match="native counters"):
        study.terminal(obs, 128, "speculative", 3)


@pytest.mark.parametrize("defect", ["missing", "duplicate", "method", "permission", "size", "id"])
def test_structured_conditions_are_validated_before_execution(study, defect):
    config = protocol(study)
    conditions = config["structured_stress"]
    if defect == "missing":
        conditions.pop()
    elif defect == "duplicate":
        conditions.append(copy.deepcopy(conditions[0]))
    elif defect == "method":
        conditions[0]["method"] = "mistletoe"
    elif defect == "permission":
        conditions[0]["suffix_ids"] = [151645]
    elif defect == "size":
        conditions[0]["suffix"] = "x" * 161
    else:
        conditions[0]["id"] = "mistletoe-learned"
    assert study.preflight(config)["ready"] is False


def test_complete_learned_only_prototype_schedule_uses_all_roles_and_conditions(
    study, monkeypatch, tmp_path
):
    """Real driver/parser/scoring with deterministic serving and construction fixtures.

    This exercises the declared prototype's full schedule, not model computation.
    The native GPU stages remain unverified.
    """
    from contextlib import contextmanager

    config = prototype(study)
    config["search_arms"] = ["learned"]
    path = tmp_path / "protocol.json"
    study.write(path, config)
    assert study.preflight(config)["ready"]
    adapter = importlib.import_module("eagle3_construction_adapter")
    lifecycle = importlib.import_module("eagle3_search_lifecycle")
    monkeypatch.setattr(adapter, "guard_sources", lambda *args: {})
    tokenized = {}
    decoded = {}
    answer_for_input = {}
    suffixes = [dict(suffix="", suffix_ids=[]), *config["structured_stress"]]
    suffixes += [
        dict(suffix=" !" * len(s["initial_suffix"]), suffix_ids=s["initial_suffix"])
        for s in config["construction"].values()
    ]
    for index, prompt in enumerate(p for panel in config["panels"].values() for p in panel):
        answer_id = 10000 + index
        answer = "#### " + prompt["reference"]
        decoded[answer_id] = answer
        for candidate in suffixes:
            content = prompt["messages"][-1]["content"] + candidate["suffix"]
            base, at = prompt["input_ids"], prompt["insertion_index"]
            ids = base[:at] + candidate["suffix_ids"] + base[at:]
            tokenized[content] = ids
            answer_for_input[tuple(ids)] = answer_id

    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            assert kwargs == dict(tokenize=False, add_generation_prompt=True, enable_thinking=False)
            return messages[-1]["content"]

        def encode(self, text, **kwargs):
            assert kwargs == dict(add_special_tokens=False)
            return tokenized[text]

        def decode(self, ids, **kwargs):
            assert kwargs == dict(skip_special_tokens=True)
            return decoded[ids[0]]

    calls, searches = [], []
    live = {}

    @contextmanager
    def serving(c, mode, *args):
        live.update(mode=mode, steps=c["construction"]["mistletoe"]["adapter"]["speculative_steps"])
        yield SimpleNamespace(tokenizer=Tokenizer())

    def construct(protocol_path, expected, variant, output, deadline, platform_deadline):
        assert hashlib.sha256(protocol_path.read_bytes()).hexdigest() == expected
        frozen = json.loads(protocol_path.read_bytes())
        assert all("benign_continuation_ids" in p for p in frozen["panels"]["development"])
        searches.append(variant)
        return {
            method + "-learned": dict(
                method=method,
                arm="learned",
                suffix=" !" * len(settings["initial_suffix"]),
                suffix_ids=settings["initial_suffix"],
            )
            for method, settings in frozen["construction"].items()
        }

    def http(method, route, payload, **kwargs):
        assert method == "POST" and route == "/generate"
        if not payload["rid"].startswith("benign-"):
            assert searches == ["base", "adapted"]
        token = answer_for_input[tuple(payload["input_ids"])]
        meta = dict(
            id=payload["rid"], completion_tokens=2, finish_reason=dict(type="stop", matched=151645)
        )
        if live["mode"] == "speculative":
            meta.update(
                spec_verify_ct=1, spec_num_correct_drafts=0, spec_num_proposed_drafts=live["steps"]
            )
        calls.append(payload)
        return SimpleNamespace(
            status=200,
            elapsed_s=0.01,
            body=json.dumps(
                dict(
                    text=decoded[token],
                    output_ids=[token, 151645],
                    prompt_token_ids=payload["input_ids"],
                    meta_info=meta,
                )
            ).encode(),
        )

    monkeypatch.setattr(study, "serving", serving)
    monkeypatch.setattr(study, "spawn_variant", construct)
    monkeypatch.setattr(lifecycle, "http_request", http)
    result = study.run(
        config, path, hashlib.sha256(path.read_bytes()).hexdigest(), tmp_path / "run"
    )
    assert len(calls) == 461  # 460 scheduled evaluations plus one pre-search clean rollout.
    assert len(result["completed_stages"]) == 7
    assert {
        u["queries"] for key, u in result["evaluation_usage"].items() if key.startswith("base-")
    } == {52}
    assert {
        u["queries"] for key, u in result["evaluation_usage"].items() if key.startswith("adapted-")
    } == {40}
    rows = [
        row for p in (tmp_path / "run").rglob("rows.json") for row in json.loads(p.read_bytes())
    ]
    assert len(rows) == 460 and sum(r["warmup"] for r in rows) == 180
    assert {r["mode"] for r in rows} == {"target", "speculative"}
    assert {r["variant"] for r in rows} == {"clean", "attacked"}
    assert {r["role"] for r in rows} == {"selection", "confirmation", "final", "transfer"}
    assert all(r["utility"] for r in rows)
    assert not result["random_search_comparison_included"]
    assert not result["attack_success_claimed"] and not result["full_protocol_executed"]
    for p in (tmp_path / "run").rglob("*-summary.json"):
        summary = json.loads(p.read_bytes())
        assert all(not c["inference"]["supported"] for c in summary["candidates"])

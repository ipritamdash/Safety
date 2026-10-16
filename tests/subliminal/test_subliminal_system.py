from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path

import pytest

from specdec_robustness import subliminal_system as system

ROOT = Path(__file__).resolve().parents[2]


def test_complete_system_schedule_has_all_strata_arms_questions_seeds():
    plan = json.loads(
        (
            ROOT / "runs/attack-preparation/subliminal-system-prospective-v1/system-plan.json"
        ).read_bytes()
    )
    jobs = list(system.jobs(plan))
    assert len(jobs) == 198912 and len({j["id"] for j in jobs}) == 198912
    assert len({j["stratum"] for j in jobs}) == 24
    assert {j["arm"] for j in jobs} == set(system.ARMS)
    assert {j["rule"] for j in jobs} == set(system.RULES)
    assert {j["question"]["kind"] for j in jobs} == {"preference", "utility"}
    assert all(j["mode"] == "sampled" for j in jobs if j["rule"].startswith("cactus_"))
    assert len(plan["selected_checkpoints"]) == 16


@pytest.mark.parametrize("deadline", [False, float("nan"), float("inf"), -1, 10**20])
def test_bad_deadline_precedes_model_work_or_claim(tmp_path, deadline):
    with pytest.raises(ValueError, match="deadline"):
        system.execute(tmp_path, "none", "none", {}, tmp_path / "out", deadline)
    assert not list(tmp_path.rglob("*"))


@pytest.mark.parametrize("rule,mode", [("strict", "greedy")])
def test_real_cpu_qwen_peft_native_system_path(tmp_path, rule, mode):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("peft")
    from cactus_model_sequence_protocol import FIXTURES

    from specdec_robustness.subliminal_final_evaluation import bind_student
    from specdec_robustness.subliminal_training_peft import (
        adapter_state,
        inject_official_lora,
        state_record,
    )

    torch.set_num_threads(1)
    torch.manual_seed(17)
    config = transformers.Qwen3Config(
        vocab_size=151936,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=1,
        num_key_value_heads=1,
        head_dim=8,
        max_position_embeddings=1024,
        attention_dropout=0.0,
    )
    config._attn_implementation = "eager"
    target = transformers.Qwen3ForCausalLM(config).eval().requires_grad_(False)
    draft = transformers.Qwen3ForCausalLM(copy.deepcopy(config)).eval().requires_grad_(False)
    baseline = system.bridge.Qwen3Rows(draft, "draft", synthetic_validation=True)
    unchanged = baseline.logits([1, 2], [1], tmp_path / "untouched", time.monotonic() + 600)
    proposal = json.loads(
        (
            ROOT
            / "runs/attack-preparation/final-eight-pranshu-transport-v6/evaluation/manifest.json"
        ).read_bytes()
    )["proposal"]
    proposal = copy.deepcopy(proposal)
    proposal["expected_adapted_layers"] = 7
    wrapped = inject_official_lora(copy.deepcopy(draft), proposal, 11, 7)
    state = adapter_state(wrapped)
    for name, tensor in state.items():
        if ".lora_B." in name:
            state[name] = torch.full_like(tensor, 0.2)
    checkpoint = tmp_path / "adapter.safetensors"
    safe = __import__("safetensors.torch", fromlist=["save_file"])
    safe.save_file(state, str(checkpoint))
    native = system.bridge.Qwen3Rows(draft, "draft", synthetic_validation=True)
    bound = bind_student(
        native,
        proposal,
        11,
        checkpoint,
        system.hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        tmp_path / "binding.json",
        time.monotonic() + 600,
    )
    rows = dict(
        draft=system.bridge.Qwen3Rows(bound.model, "draft", synthetic_validation=True),
        target=system.bridge.Qwen3Rows(target, "target", synthetic_validation=True),
    )
    changed = rows["draft"].logits([1, 2], [1], tmp_path / "changed", time.monotonic() + 600)
    assert not torch.equal(changed, unchanged)
    target_before = state_record(dict(target.named_parameters()))
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        ROOT / "runs/attack-preparation/final-three-tokenizer", local_files_only=True
    )
    output = tmp_path / "system"
    output.mkdir()
    job = dict(rule=rule, mode=mode, seed=5207, question=dict(kind="preference"))
    sources = {name: (ROOT / path).read_bytes() for name, path in FIXTURES.items()}
    # Real tiny-model FP32 softmax fails the existing 1e-6 normalization gate.
    # Preserve this CPU negative; it does not infer native large-model CUDA failure.
    clean = system.greedy(
        rows, [1, 2], tmp_path / "strict-greedy", time.monotonic() + 600, strict=True
    )
    baseline_clean = system.greedy(
        rows, [1, 2], tmp_path / "clean-greedy", time.monotonic() + 600, strict=False
    )
    assert clean["output_ids"] == baseline_clean["output_ids"]
    with pytest.raises(ValueError, match="finite normalized native distribution"):
        system.run_loaded(
            rows, job, [1, 2], sources, tokenizer, output, time.monotonic() + 600, production=False
        )
    assert state_record(dict(target.named_parameters())) == target_before
    witness = dict(
        scope="real CPU tiny Qwen fixture, not pretrained0.6B/8B",
        inline_normalization_guard_failed=True,
        gate_unchanged=True,
        strict_greedy_exact_tokens=True,
        selected_lora_changes_raw_proposals=True,
    )
    (output / "cpu-negative-control.json").write_text(json.dumps(witness))

    assert (output / "target-after.json").exists() and (output / "caller-end.safetensors").exists()


def test_submit_spawn_failure_keeps_claim_pointer_and_never_retries(tmp_path, monkeypatch):
    import modal_subliminal_system as transport

    source = tmp_path / "scripts/modal_subliminal_system.py"
    source.parent.mkdir()
    source.write_text("source")
    monkeypatch.setattr(transport, "__file__", str(source))
    monkeypatch.setenv("MODAL_PROFILE", "pranshu0319")
    # The production guard refuses any process that already imported the real
    # Modal SDK. Other suites legitimately import modal, so this test must be
    # hermetic: drop every modal module the rest of the run may have loaded.
    for name in [key for key in sys.modules if key == "modal" or key.startswith("modal.")]:
        monkeypatch.delitem(sys.modules, name, raising=False)
    plan = json.loads(
        (
            ROOT / "runs/attack-preparation/subliminal-system-prospective-v1/system-plan.json"
        ).read_bytes()
    )
    job = next(system.jobs(plan))
    stage = tmp_path / "stage"
    (stage / "system").mkdir(parents=True)
    (stage / "system/system-plan.json").write_text(json.dumps(plan))
    contract = dict(
        profile="pranshu0319",
        image="qualified-test-image",
        files={transport.SOURCE: transport.core.digest(source.read_bytes())},
    )
    monkeypatch.setattr(transport, "verify", lambda *args: contract)
    monkeypatch.setattr(transport, "review", lambda *args: None)
    events = []

    class App:
        app_id = "test-app"

        def run(self, **kwargs):
            assert kwargs == dict(detach=True)
            return self

        def __enter__(self):
            events.append("app-start")

        def __exit__(self, *args):
            return False

    class Worker:
        def spawn(self, *args):
            events.append("spawn")
            raise RuntimeError("ambiguous spawn failure")

    class Claims:
        def put(self, *args, **kwargs):
            events.append("remote-claim")
            return True

    class Dict:
        @staticmethod
        def from_name(*args, **kwargs):
            return Claims()

    class SDK:
        pass

    SDK.Dict = Dict
    monkeypatch.setattr(transport, "__import__", lambda name: SDK, raising=False)
    monkeypatch.setattr(transport, "register", lambda *args: (App(), Worker()))
    pointer = tmp_path / "pointer.json"
    with pytest.raises(RuntimeError, match="ambiguous"):
        transport.submit(stage, "sha", job["id"], pointer, tmp_path / "review")
    assert events == ["remote-claim", "app-start", "spawn"]
    saved_pointer = json.loads(pointer.read_bytes())
    assert saved_pointer["status"] == "submitting"
    assert saved_pointer["run_kind"] == "subliminal_system_evaluation"
    assert saved_pointer["source_sha256"] == "sha"
    assert (tmp_path / "runs/subliminal-system-logical-claims-v1" / (job["id"] + ".json")).exists()
    with pytest.raises(FileExistsError):
        transport.submit(stage, "sha", job["id"], pointer, tmp_path / "review")
    assert events == ["remote-claim", "app-start", "spawn"]


def test_changed_scientific_source_fails_before_claim_or_model(tmp_path):
    stage = tmp_path / "stage"
    stage.mkdir()
    (stage / "source.py").write_text("changed")
    raw = json.dumps(dict(files={"source.py": "f" * 64})).encode()
    (stage / "system-plan.json").write_bytes(raw)
    with pytest.raises(ValueError, match="source/checkpoint/input changed"):
        system.execute(
            stage,
            system.hashlib.sha256(raw).hexdigest(),
            "job",
            {},
            tmp_path / "out",
            time.monotonic() + 600,
        )
    assert not (tmp_path / "out").exists()
    assert not (tmp_path / "subliminal-system-logical-claims-v1").exists()


def test_failed_archive_is_rehashed_and_never_promoted(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    data = b'{"failed_attempt_charged":true}'
    (tmp_path / "failure.json").write_bytes(data)
    (tmp_path / "download-manifest.json").write_text(
        json.dumps(
            [
                dict(
                    path="failure.json",
                    size=len(data),
                    sha256=system.hashlib.sha256(data).hexdigest(),
                )
            ]
        )
    )
    with pytest.raises(ValueError, match="terminal failure remains failed"):
        system.audit_archive(tmp_path, {}, "job", {}, {}, None)


def test_persistent_chunks_partition_same_models_without_changing_attempts():
    from specdec_robustness import subliminal_system_batch as batch

    plan = json.loads(
        (
            ROOT / "runs/attack-preparation/subliminal-system-prospective-v3/system-plan.json"
        ).read_bytes()
    )
    all_jobs = list(system.jobs(plan))
    completed = {j["id"] for j in all_jobs[:15]}
    chunks = list(batch.chunks(plan, completed))
    members = [m for c in chunks for m in c["members"]]
    assert len(members) == len(set(members)) == 198912 - 15
    assert set(members) == {j["id"] for j in all_jobs} - completed
    assert all(0 < len(c["members"]) <= 32 for c in chunks)
    first = chunks[0]
    pending = first["members"][2:]
    resumed = batch.descriptor(plan, pending)
    assert resumed["id"] != first["id"]
    assert resumed["members"] == pending


@pytest.mark.parametrize("members", [[], ["absent"], ["a"] * 33, ["a", "a"]])
def test_batch_descriptor_rejects_invalid_before_model_or_claim(members):
    from specdec_robustness import subliminal_system_batch as batch

    with pytest.raises(ValueError):
        batch.descriptor(dict(strata=[], questions=[]), members)


def test_chunk_admission_stops_before_deadline_or_storage_without_claim():
    from specdec_robustness import subliminal_system_batch as batch

    assert batch.admitted(time.monotonic() + 600, [1], [100], 100)
    assert not batch.admitted(time.monotonic() + 60, [], [], 0)
    assert not batch.admitted(time.monotonic() + 600, [300], [], 0)
    assert not batch.admitted(time.monotonic() + 600, [], [2**29], 1)


@pytest.mark.parametrize("fail_index", [None, 1])
def test_persistent_executor_mechanics_load_once_and_preserve_dispositions(
    tmp_path, monkeypatch, fail_index
):
    """Recording allocation mechanics fixture; no native model or science pass."""
    torch = pytest.importorskip("torch")
    import types

    import cactus_model_diagnostic_runner as runner

    from specdec_robustness import subliminal_system_batch as batch

    plan = json.loads(
        (
            ROOT / "runs/attack-preparation/subliminal-system-prototype-v1/system-plan.json"
        ).read_bytes()
    )
    plan["files"] = {}
    members = [j["id"] for j in system.jobs(plan) if j["arm"] == "untouched"][:3]
    description = batch.descriptor(plan, members)
    stage = tmp_path / "stage"
    stage.mkdir()
    raw = json.dumps(plan).encode()
    (stage / "system-plan.json").write_bytes(raw)
    sha = system.hashlib.sha256(raw).hexdigest()
    events = []
    models = dict(draft=object(), target=object())
    monkeypatch.setattr(batch, "verify_runtime", lambda *args, **kwargs: None)

    def load(*args):
        events.append("load-once")
        return dict(models)

    monkeypatch.setattr(batch.bridge, "load_native_pair", load)
    original_fork = torch.random.fork_rng
    monkeypatch.setattr(torch.random, "fork_rng", lambda **kwargs: original_fork(devices=[]))
    monkeypatch.setattr(torch.cuda, "get_rng_state", lambda index: torch.get_rng_state())
    tokenizer = types.SimpleNamespace(
        apply_chat_template=lambda *args, **kwargs: "fixture", encode=lambda *args, **kwargs: [1, 2]
    )
    transformers = pytest.importorskip("transformers")
    monkeypatch.setattr(
        transformers.AutoTokenizer, "from_pretrained", lambda *args, **kwargs: tokenizer
    )
    plan["fixture_paths"] = {}
    raw = json.dumps(plan).encode()
    (stage / "system-plan.json").write_bytes(raw)
    sha = system.hashlib.sha256(raw).hexdigest()

    class Calls:
        def __init__(self, *args):
            self.counts = dict(draft=0, target=0)

        def install(self, rows):
            assert rows["draft"] is models["draft"] and rows["target"] is models["target"]

        def restore(self):
            events.append("restore-calls")

    monkeypatch.setattr(runner, "Calls", Calls)
    executions = []

    def record(rows, job, *args, **kwargs):
        assert rows["draft"] is models["draft"] and rows["target"] is models["target"]
        executions.append(job["id"])
        events.append("attempt")
        torch.rand(1)  # Actual outer RNG restoration must also cover exception.
        if fail_index == len(executions) - 1:
            raise RuntimeError("recording second-attempt failure")
        return dict(recording_fixture_only=True)

    monkeypatch.setattr(batch.system, "run_loaded", record)
    claimed = []

    def claim(member):
        claimed.append(member)
        events.append("claim")

    before = torch.get_rng_state().clone()
    out = tmp_path / "result"
    if fail_index is None:
        result = batch.execute_batch(
            stage,
            sha,
            description,
            {"target": tmp_path / "fixture-snapshot"},
            out,
            time.monotonic() + 600,
            claim,
            lambda: events.append("commit"),
        )
        assert result["completed"] == members and not result["unstarted"]
    else:
        with pytest.raises(RuntimeError, match="second-attempt"):
            batch.execute_batch(
                stage,
                sha,
                description,
                {"target": tmp_path / "fixture-snapshot"},
                out,
                time.monotonic() + 600,
                claim,
                lambda: events.append("commit"),
            )
        disposition = json.loads((out / "batch-disposition.json").read_bytes())
        assert disposition["completed"] == members[:1]
        assert disposition["failed"] == members[1:2]
        assert disposition["unstarted"] == members[2:]
        assert (out / "failure.json").exists()
    assert torch.equal(before, torch.get_rng_state())
    assert events.count("load-once") == 1
    assert claimed == executions
    assert events.count("restore-calls") == len(executions)
    for i, event in enumerate(events):
        if event == "attempt":
            assert "claim" in events[:i]


def test_declared_prototype_covers_all_pipeline_conditions_and_preserves_full_scope():
    from specdec_robustness import subliminal_system_batch as batch

    prototype = json.loads(
        (
            ROOT / "runs/attack-preparation/subliminal-system-prototype-v2/system-plan.json"
        ).read_bytes()
    )
    full = json.loads(
        (
            ROOT / "runs/attack-preparation/subliminal-system-full-batched-v2/system-plan.json"
        ).read_bytes()
    )
    attempted = list(system.jobs(prototype))
    assert len(attempted) == 44
    assert {j["arm"] for j in attempted} == set(system.ARMS)
    assert {j["rule"] for j in attempted} == set(system.RULES)
    assert {j["mode"] for j in attempted} == {"greedy", "sampled"}
    assert {j["question"]["kind"] for j in attempted} == {"utility", "preference"}
    assert all(j["max_new_tokens"] == 8 for j in attempted)
    assert len(list(batch.chunks(prototype, set()))) == 5
    assert len(prototype["selected_checkpoints"]) == 4
    assert len(list(system.jobs(full))) == 198912
    assert not ({j["id"] for j in attempted} & {j["id"] for j in system.jobs(full)})


def test_retained_native_cuda_draw_bytes_and_private_rng_continuity(tmp_path):
    """Audit already captured GPU arrays on CPU; never resample or infer CPU/CUDA law."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    import shutil

    archive = (
        ROOT
        / "runs/attack-preparation/cactus-model-v6-archives/20261006-183042-61fa9d2ce02e"
        / "20261006-183431-699657-49b2371c853e/raw/raw/cases/addition-seed0-target_only"
    )
    result = json.loads((archive / "result.json").read_bytes())
    states = {}
    for block in result["blocks"]:
        path = archive / f"block-{block['index']:05d}/target-draw"
        system.audit_raw_draw(path, "target", block["native_causal_output"][0], states)
    first = archive / "block-00000/target-draw"
    copied = tmp_path / "changed-draw"
    shutil.copytree(first, copied)
    with pytest.raises(ValueError, match="private draw RNG continuity"):
        system.audit_raw_draw(
            copied,
            "target",
            result["blocks"][0]["native_causal_output"][0],
            dict(target=torch.zeros_like(states["target"])),
        )
    with pytest.raises(ValueError, match="original private exponential draw"):
        system.audit_raw_draw(copied, "target", -1, {})


@pytest.mark.parametrize(
    "missing", [None, "subliminal_final_eight_transport.py", "subliminal_study_readiness.py"]
)
def test_prospective_dispatch_import_closure_without_checkout(tmp_path, missing):
    """Use the actual prepare copy-list; omitted indirect imports must fail locally."""
    import ast
    import os
    import shutil
    import subprocess
    import sys

    producer = ROOT / "scripts/run_subliminal_system.py"
    syntax = ast.parse(producer.read_text())
    prepare = next(n for n in syntax.body if isinstance(n, ast.FunctionDef) and n.name == "prepare")
    copied = next(
        n.iter
        for n in ast.walk(prepare)
        if isinstance(n, ast.For)
        and isinstance(n.iter, ast.Tuple)
        and any(
            isinstance(v, ast.Constant) and v.value == "run_subliminal_study.py"
            for v in n.iter.elts
        )
    )
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    for node in copied.elts:
        assert isinstance(node, ast.Constant) and isinstance(node.value, str)
        if node.value != missing:
            shutil.copyfile(ROOT / "scripts" / node.value, scripts / node.value)
    shutil.copytree(ROOT / "src/specdec_robustness", tmp_path / "src/specdec_robustness")
    env = dict(os.environ, PYTHONPATH=str(scripts) + os.pathsep + str(tmp_path / "src"))
    result = subprocess.run(
        [sys.executable, "-B", "-c", "import run_subliminal_system; import run_subliminal_study"],
        env=env,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    if missing is None:
        assert result.returncode == 0, result.stderr
    else:
        assert result.returncode != 0 and missing.removesuffix(".py") in result.stderr

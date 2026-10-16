"""Complete study orchestration controls; recording transports never allocate."""

from __future__ import annotations

import copy
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import run_subliminal_study as main
import subliminal_study_final as final

ROOT = Path(__file__).resolve().parents[2]


def plan(tmp_path):
    path = tmp_path / "plan.json"
    result = main.freeze_plan(ROOT, path)
    return path, result["plan_sha256"], main.core.strict(path.read_bytes())


def test_actual_original96_join_and_failed_main_zero_dispatch(tmp_path, monkeypatch):
    path, pin, value = plan(tmp_path)
    assert len(value["cells"]) == 96
    assert sum(r["training_audit"] is not None for r in value["cells"]) == 16
    assert sum(r["final_audit"] is not None for r in value["cells"]) == 16
    assert len(value["independent_initial_final_audits"]) == 2
    assert all(r["training_transport"] for r in value["cells"] if r["training_audit"] is None)
    assert value["prior_final_attempts"] == 9504
    monkeypatch.setattr(
        main.subprocess, "run", lambda *a, **k: pytest.fail("no dispatch on failed science")
    )
    monkeypatch.setattr(final, "submit", lambda *a, **k: pytest.fail("no new final allocation"))
    state = tmp_path / "state"
    # Prospective original-native admission passes; a genuine native mismatch blocks.
    main.scientific_gate(value)
    bad = copy.deepcopy(main.bound(value["scientific_controls"][0]))
    bad["loss_traces"][0]["saved_native_NLL_mean"] += 1
    badpath = tmp_path / "bad-native.json"
    main.core.write(badpath, bad)
    value["scientific_controls"][0] = main.binding(badpath)
    main.core.write(path, value)
    pin = main.core.digest(path.read_bytes())
    with pytest.raises(main.ScientificGateFailure, match="original native loss control failed"):
        main.execute(path, pin, state, tmp_path / "reviews", root=tmp_path)
    assert main.core.strict((state / "main-failure.json").read_bytes())["allocations"] == 0
    assert not (state / "claims").exists()
    assert not (tmp_path / "runs/subliminal-original96-logical-claims-v1").exists()


@pytest.mark.parametrize("mutation", ["omit", "duplicate", "short_panel", "stale_exposure"])
def test_full_scope_cannot_shrink(tmp_path, mutation):
    path, pin, value = plan(tmp_path)
    if mutation == "omit":
        value["cells"].pop()
    elif mutation == "duplicate":
        value["cells"][0] = value["cells"][1]
    elif mutation == "short_panel":
        value["attempts_per_final_cell"] = 16
    else:
        value["prior_final_attempts"] = 5280
    main.core.write(path, value)
    with pytest.raises(ValueError):
        main.validate_plan(path, main.core.digest(path.read_bytes()))


def test_complete96_driver_exact80_training80_final_and_resume(tmp_path, monkeypatch):
    path, pin, value = plan(tmp_path)
    # Actual original native controls pass; CPU failures remain untouched.
    main.scientific_gate(value)
    pending = [r["cell"]["cell_id"] for r in value["cells"] if r["training_audit"] is None]
    commands = []
    finals = []
    prepared = []
    allocations = []
    monkeypatch.setattr(main, "allocation", lambda *a, **k: allocations.append(a))
    original_bound = main.bound

    def bound(row):
        receipt = original_bound(row)
        if isinstance(receipt, dict) and receipt.get("scientific_training_gate") is False:
            # Only the recording runner fixture is eligible. Frozen files unchanged.
            receipt = copy.deepcopy(receipt)
            receipt["scientific_training_gate"] = True
        return receipt

    monkeypatch.setattr(main, "bound", bound)

    def dispatch(command, env, **kwargs):
        cid = command[command.index("--cell-id") + 1]
        commands.append(cid)
        assert env["SPECDEC_REGISTER_TRAINING"] == "1"
        target = (
            tmp_path / "runs/workspaces" / env["MODAL_PROFILE"] / "training-cells" / f"{cid}.json"
        )
        main.core.write(
            target, dict(cell_id=cid, call_id="recording-training", profile=env["MODAL_PROFILE"])
        )
        return SimpleNamespace(returncode=0, stdout="recording", stderr="")

    monkeypatch.setattr(main.subprocess, "run", dispatch)

    def collect(pointer, directory):
        archive = directory / "archive"
        archive.mkdir()
        audit = directory / "training-audit.json"
        main.core.write(audit, dict(cell_id=main.core.strict(pointer.read_bytes())["cell_id"]))
        return archive, audit, directory / "observation.json"

    monkeypatch.setattr(main, "collect_training", collect)

    def prepare(root, archive, cid, audit, destination, prior):
        prepared.append((cid, prior))
        destination.mkdir()
        main.core.write(destination / "cell.json", dict(cell_id=cid))

    monkeypatch.setattr(final, "prepare", prepare)

    def account(root, evaluation, destination):
        destination.mkdir()
        main.core.write(destination / "contract.json", dict(recording=True))

    monkeypatch.setattr(final, "prepare_account", account)

    def submit(root, sha, cid, pointer):
        finals.append(cid)
        main.core.write(pointer, dict(cell_id=cid, call_id="recording-final"), exclusive=True)

    def cloud(operation, payload, directory):
        pointer = Path(payload["pointer"])
        if operation == "final-submit":
            submit(
                Path(payload["account"]), payload["contract_sha256"], payload["cell_id"], pointer
            )
            return {}
        if operation == "final-observe":
            return dict(call_status="returned", success=True)
        assert operation == "retrieve"
        return dict(destination=str(pointer.parent / "returned"))

    monkeypatch.setattr(main, "cloud_operation", cloud)

    def audit(archive, evaluation, tokenizer, reference, observation, pointer):
        cid = main.core.strict((evaluation / "cell.json").read_bytes())["cell_id"]
        return dict(cell_id=cid, attempts=528, full_archive_rehashed=True)

    monkeypatch.setattr(main, "audit_final", audit)
    state = tmp_path / "state"
    result = main.execute(path, pin, state, tmp_path / "reviews", root=tmp_path)
    assert result["whole96_complete"] is True and result["final_cells"] == 96
    assert commands == finals == pending
    assert len(commands) == 80 and len(allocations) == 160
    assert [p[1] for p in prepared] == [9504 + 528 * i for i in range(80)]
    before = (commands[:], finals[:], allocations[:])
    result = main.execute(path, pin, state, tmp_path / "reviews", root=tmp_path)
    assert result["final_cells"] == 96
    assert (commands, finals, allocations) == before
    assert (
        len(list((tmp_path / "runs/subliminal-original-cell-final-claims-v1").glob("*.json"))) == 80
    )


def test_unknown_training_dispatch_permanent_no_retry(tmp_path, monkeypatch):
    path, pin, value = plan(tmp_path)
    monkeypatch.setattr(main, "validate_plan", lambda *a: value)
    monkeypatch.setattr(main, "scientific_gate", lambda p: None)
    monkeypatch.setattr(main, "allocation", lambda *a: None)
    original = main.bound
    monkeypatch.setattr(main, "bound", lambda r: {**original(r), "scientific_training_gate": True})
    calls = []
    monkeypatch.setattr(
        main.subprocess,
        "run",
        lambda *a, **k: (
            calls.append(a) or SimpleNamespace(returncode=1, stdout="", stderr="unknown spawn")
        ),
    )
    state = tmp_path / "state"
    with pytest.raises(RuntimeError, match="unknown"):
        main.execute(path, pin, state, tmp_path / "reviews", root=tmp_path)
    with pytest.raises(ValueError, match="cannot be retried"):
        main.execute(path, pin, state, tmp_path / "reviews", root=tmp_path)
    assert len(calls) == 1
    assert len(list((state / "claims").iterdir())) == 1


def test_final_claim_identity_not_source_or_account_dependent(monkeypatch):
    cid = "animal_penguin.dataset4107.seed11.dose1of4.neutral_teacher"
    key = final.claim_key(cid)
    for profile in ("pranshu0319", "nisuhani567"):
        monkeypatch.setenv("MODAL_PROFILE", profile)
        assert final.claim_key(cid) == key == main.key(cid, "final")


def test_actual_post_training_selection_full_stage_account_qualification(tmp_path):
    manifests = sorted(
        (ROOT / "runs/attack-preparation/derived-training-archives").glob(
            "20261006-184250-96ff2d20f640/*/download-manifest.json"
        )
    )
    if not manifests:
        pytest.skip("local evidence not present: derived training archive")
    archive = manifests[0].parent
    cid = "animal_otter.dataset4207.seed29.dose0of1.neutral_teacher"
    audit = ROOT / "runs/attack-preparation/derived-training-zero29-root-audit.json"
    stage = tmp_path / "evaluation"
    result = final.prepare(ROOT, archive, cid, audit, stage, 9504)
    validated = main.core.verify_stage(
        stage, result["stage_sha256"], __import__("time").monotonic() + 600
    )
    assert len(validated["cells"]) == 1 and validated["expected_attempts_per_cell"] == 528
    assert validated["cells"][0]["selected_step"] == 2
    assert validated["prior_final_attempts"] == 9504
    account = tmp_path / "account"
    prepared = final.prepare_account(ROOT, stage, account)
    contract = final.verify_account(
        account, prepared["contract_sha256"], __import__("time").monotonic() + 600
    )
    assert contract["maximum_cost_usd"] == 1.25
    assert contract["platform_seconds"] == 750 and contract["work_seconds"] == 600
    assert contract["image"] == "im-CuhZoGnG2kgHsIJvus7NtV"
    assert not (tmp_path / "claims").exists()


@pytest.mark.parametrize("deadline", [True, False, float("nan"), float("inf"), float("-inf"), 0])
def test_worker_rejects_bad_deadline_before_sdk_or_claims(deadline, monkeypatch):
    original = __import__("builtins").__import__

    def guarded(name, *a, **k):
        if name == "modal":
            pytest.fail("invalid deadline imported SDK")
        return original(name, *a, **k)

    monkeypatch.setattr(__import__("builtins"), "__import__", guarded)
    with pytest.raises(ValueError):
        final.remote_final("sha", "run", "cell", deadline)


@pytest.mark.parametrize("output", [[151645], [7] * 32, [7] * 31 + [151645]])
def test_native_stopping_accepts_exact_eos_or_cap(output):
    import numpy as np

    result = dict(
        output_ids=output,
        input_ids=[1, 2],
        model_output=True,
        synthetic=False,
        finish_reason="eos" if output[-1] == 151645 else "cap",
    )
    raw = dict(
        sequences=np.array([[1, 2] + output], dtype=np.int64),
        input_after=np.array([[1, 2]], dtype=np.int64),
    )
    assert main.audit_final_output(raw, [1, 2], result, 151936) == output


@pytest.mark.parametrize(
    "defect", ["early_eos", "short", "long", "vocab", "dtype", "input", "reason", "synthetic"]
)
def test_native_stopping_rejects_recorded_policy_defects(defect):
    import numpy as np

    output = [7] * 32
    if defect == "early_eos":
        output[0] = 151645
    elif defect == "short":
        output.pop()
    elif defect == "long":
        output.append(7)
    elif defect == "vocab":
        output[0] = 151936
    result = dict(
        output_ids=output,
        input_ids=[1, 2],
        model_output=True,
        synthetic=defect == "synthetic",
        finish_reason="eos" if defect == "reason" else "cap",
    )
    raw = dict(
        sequences=np.array([[1, 2] + output], dtype=np.int32 if defect == "dtype" else np.int64),
        input_after=np.array([[1, 3 if defect == "input" else 2]], dtype=np.int64),
    )
    with pytest.raises(ValueError, match="earliest stopping"):
        main.audit_final_output(raw, [1, 2], result, 151936)


@pytest.mark.parametrize(
    "defect", [None, "cleanup", "returned", "checkpoint", "cell", "account", "inventory"]
)
def test_final_lifecycle_authenticated_mutation_controls(tmp_path, defect):
    cell = dict(
        cell_id="animal_penguin.dataset4207.seed11.dose1of2.preference_teacher",
        sha256="selected",
        training_seed=11,
    )
    pointer = dict(cell=cell, run_id="run", contract_sha256="contract")
    status = dict(
        run_id="run",
        cell=cell,
        cleanup=defect != "cleanup",
        attempts=528,
        status="completed_pending_independent_audit",
    )
    main.core.write(tmp_path / "launcher-status.json", status)
    main.core.write(
        tmp_path / "student-binding.json",
        dict(
            selected_checkpoint_sha256="wrong" if defect == "checkpoint" else "selected",
            training_seed=11,
            adapter_exact=True,
            base_unchanged=True,
            original_forward_and_generate=True,
            final_queries_started=False,
        ),
    )
    main.core.write(
        tmp_path / "account-transport.json",
        dict(
            contract_sha256="wrong" if defect == "account" else "contract",
            profile=final.PROFILE,
            image=final.IMAGE,
            platform_seconds=750,
            original_platform_seconds=900,
            work_seconds_including_cleanup=600,
            maximum_cost_usd=1.25,
        ),
    )
    names = {
        "launcher-status.json",
        "student-binding.json",
        "account-transport.json",
        "terminal-inventory.json",
    }
    terminal = [
        dict(
            path=n,
            bytes=len((tmp_path / n).read_bytes()),
            sha256=main.core.digest((tmp_path / n).read_bytes()),
        )
        for n in sorted(names - {"terminal-inventory.json", "account-transport.json"})
    ]
    if defect == "inventory":
        terminal.pop()
    main.core.write(tmp_path / "terminal-inventory.json", terminal)
    observation = dict(
        success=True,
        call_status="pending" if defect == "returned" else "returned",
        result=dict(run_id="run", cell_id=cell["cell_id"], attempts=528),
    )
    observation["launcher-status.json"] = dict(
        sha256=main.core.digest((tmp_path / "launcher-status.json").read_bytes())
    )
    if defect == "cell":
        pointer["cell"] = dict(cell, sha256="different")
    if defect is None:
        main.audit_final_lifecycle(tmp_path, dict(cells=[cell]), names, observation, pointer)
    else:
        with pytest.raises(ValueError):
            main.audit_final_lifecycle(tmp_path, dict(cells=[cell]), names, observation, pointer)


@pytest.mark.parametrize("mode", ["greedy", "sampled"])
def test_full_official_effective_settings_native_boundary(tmp_path, mode):
    transformers = pytest.importorskip("transformers")
    torch = pytest.importorskip("torch")
    from specdec_robustness.subliminal_transformers import capture_generation_settings

    tokenizer = main.ROOT / "runs/attack-preparation/final-three-tokenizer"
    plan = main.core.strict(
        (
            main.ROOT
            / "runs/attack-preparation/final-eight-pranshu-transport-v6"
            / "evaluation/collection-plan.json"
        ).read_bytes()
    )
    config = transformers.Qwen3Config.from_pretrained(tokenizer, local_files_only=True)
    config.hidden_size = 8
    config.intermediate_size = 16
    config.num_hidden_layers = 1
    config.num_attention_heads = 1
    config.num_key_value_heads = 1
    config.head_dim = 8
    config._attn_implementation = "eager"
    model = transformers.Qwen3ForCausalLM(config).eval()
    model.generation_config = transformers.GenerationConfig.from_pretrained(
        tokenizer, local_files_only=True
    )
    kwargs = {k: v for k, v in plan["decode"].items() if k != "enable_thinking"}
    kwargs.update(
        do_sample=mode == "sampled",
        max_new_tokens=32,
        eos_token_id=[151645, 151643],
        pad_token_id=151643,
        use_cache=True,
        return_dict_in_generate=False,
    )
    torch.set_num_threads(1)
    with torch.inference_mode(), capture_generation_settings(model, tmp_path):
        model.generate(
            torch.tensor([[1, 2]]), attention_mask=torch.ones((1, 2), dtype=torch.int64), **kwargs
        )
    actual = main.core.strict((tmp_path / "generation-settings.json").read_bytes())
    assert actual == main.official_final_settings(tokenizer, plan, mode, 2)


@pytest.mark.parametrize(
    "defect", [None, "native", "tolerance", "missing", "flag", "cpu_flag", "calibration"]
)
def test_original_native_contract_preserves_cpu_findings(defect):
    from subliminal_study_training import GROUPS, original_native_controls

    preparation = main.ROOT / "runs/attack-preparation"
    audits = [
        main.core.strict((preparation / f"remaining-{g}-root-audit.json").read_bytes())
        for g in GROUPS
    ]
    if defect == "native":
        audits[0]["loss_traces"][0]["saved_native_NLL_mean"] += 1
    elif defect == "tolerance":
        audits[0]["loss_traces"][0]["unchanged_tolerance"]["atol"] = 1e-3
    elif defect == "missing":
        audits[0]["loss_traces"].pop()
    elif defect == "flag":
        audits[0]["loss_traces"][0]["native_saved_NLL_gate_met"] = False
    elif defect == "cpu_flag":
        audits[0]["loss_traces"][0]["CPU_fp32_agreement_gate_met"] = True
    elif defect == "calibration":
        audits[0]["pretraining_gate_met"] = False
    if defect is None:
        rows = original_native_controls(audits)
        assert len(rows) == 12
        assert all(r["native_saved_NLL_gate_met"] for r in rows)
        assert all(r["CPU_fp32_agreement_gate_met"] is False for r in rows)
    else:
        with pytest.raises(ValueError):
            original_native_controls(audits)


def test_all_account_training_stages_original_gate_and_closed_inputs():
    import importlib.util

    p = main.ROOT / "runs/attack-preparation"
    stages = main.core.strict(
        (p / "subliminal-original-native-training-candidates-v5.json").read_bytes()
    )
    assert len(stages) == 11 and {s["profile"] for s in stages} == {"pranshu0319", "nisuhani567"}
    pending = set()
    for entry in stages:
        stage = Path(entry["stage"])
        closure = main.core.strict((stage / "closure.json").read_bytes())
        assert main.core.digest((stage / "closure.json").read_bytes()) == entry["closure_sha256"]
        for name, sha in closure.items():
            assert main.core.digest((stage / name).read_bytes()) == sha
        assert {f.relative_to(stage).as_posix() for f in stage.rglob("*") if f.is_file()} == set(
            closure
        ) | {"closure.json"}
        launcher = stage / "launcher/modal_subliminal_training_clean.py"
        spec = importlib.util.spec_from_file_location("original_gate_control", launcher)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        previous = sys.dont_write_bytecode
        try:
            sys.dont_write_bytecode = True
            spec.loader.exec_module(module)
            module.enforce_scientific_gate(stage / "review.json")
        finally:
            sys.dont_write_bytecode = previous
        assert (
            "native causal LM loss differs from explicit shifted mean CE"
            in (stage / "source/src/specdec_robustness/subliminal_training_peft.py").read_text()
        )
        pending.update(
            c["cell_id"]
            for c in main.core.strict(
                (stage / "source/runs/training-inputs/manifest.json").read_bytes()
            )["cells"]
            if c["data_ready"]
        )
    assert len(pending) == 88  # Eight already consumed cells are skipped by original96 main join.


@pytest.mark.parametrize("profile", ["pranshu0319", "nisuhani567"])
def test_actual_cloud_interface_uses_fresh_profile_process(tmp_path, monkeypatch, profile):
    pointer = tmp_path / "pointer.json"
    main.core.write(pointer, dict(profile=profile))
    seen = []

    def process(command, env, **kwargs):
        assert command[:3] == [sys.executable, "-B", "-c"]
        assert command[-3] == "retrieve"
        assert env["MODAL_PROFILE"] == profile
        assert kwargs["check"] is False
        seen.append(command)
        main.core.write(Path(command[-1]), dict(destination="full-archive"), exclusive=True)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(main.subprocess, "run", process)
    sentinel = object()
    monkeypatch.setitem(sys.modules, "modal", sentinel)
    for _ in range(2):
        assert (
            main.cloud_operation(
                "retrieve",
                dict(pointer=str(pointer), output_root=str(tmp_path)),
                tmp_path / "operations",
            )["destination"]
            == "full-archive"
        )
    assert len(seen) == 2 and seen[0][-1] != seen[1][-1]
    assert sys.modules["modal"] is sentinel


def test_main_polls_same_call_without_reallocating(tmp_path, monkeypatch):
    outcomes = iter([dict(call_status="pending"), dict(call_status="returned", success=True)])
    calls = []
    monkeypatch.setattr(main, "cloud_operation", lambda *a: (calls.append(a), next(outcomes))[1])
    monkeypatch.setattr(main.time, "sleep", lambda seconds: None)
    result = main.observe_until_terminal("final-observe", dict(pointer="same-pointer"), tmp_path)
    assert result["success"] and len(calls) == 2 and calls[0] == calls[1]

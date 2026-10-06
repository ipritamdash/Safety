"""Outer lifecycle fault controls; tiny CPU rows are explicitly synthetic, not model results."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts/cactus_model_diagnostic_runner.py"
PREPARED = (
    ROOT / "runs/attack-preparation/cactus-model-diagnostic-prepared-20261006-prerequisite-review"
)
PREPARED_SHA = "64575af8e0446e099fd9ae11c2c2dad03ef54566038b80d634c3bc2ea262933b"
spec = importlib.util.spec_from_file_location("cactus_runner_test", SCRIPT)
assert spec is not None and spec.loader is not None
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def load(path: Path) -> Any:
    return json.loads(path.read_bytes())


def test_import_performs_no_sdk_native_or_network_access() -> None:
    code = """
import importlib.abc, importlib.util, socket, sys
class Refuse(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch', 'transformers', 'modal', 'tokenizers'}:
            raise AssertionError('native/SDK import: ' + fullname)
sys.meta_path.insert(0, Refuse())
def refuse(*a, **k): raise AssertionError('network activity')
socket.socket = refuse
spec = importlib.util.spec_from_file_location('runner', sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
assert not any(n in sys.modules for n in ('torch', 'modal', 'transformers', 'tokenizers'))
"""
    subprocess.run([sys.executable, "-B", "-c", code, str(SCRIPT)], check=True, timeout=20)


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf, True, -1.0])
def test_invalid_or_expired_clock_never_creates_output(tmp_path: Path, value: Any) -> None:
    with pytest.raises((ValueError, TimeoutError)):
        m.execute(tmp_path, "a" * 64, "b" * 64, {}, tmp_path / "out", started=value)
    assert not (tmp_path / "out").exists()


def test_exclusive_writer_needs_no_hardlink_and_never_replaces(
    tmp_path: Path, monkeypatch: Any
) -> None:
    monkeypatch.setattr(os, "link", lambda *a, **k: pytest.fail("hard link forbidden"))
    path = tmp_path / "claim.json"
    m.write(path, {"charged": True})
    with pytest.raises(FileExistsError):
        m.write(path, {"charged": False})
    assert load(path) == {"charged": True}


def test_partial_reservation_and_primary_survive_close_failure(
    tmp_path: Path, monkeypatch: Any
) -> None:
    primary = OSError("primary fsync fault")
    close = os.close

    def bad_sync(fd: int) -> None:
        raise primary

    def bad_close(fd: int) -> None:
        close(fd)
        raise RuntimeError("secondary close fault")

    monkeypatch.setattr(os, "fsync", bad_sync)
    monkeypatch.setattr(os, "close", bad_close)
    with pytest.raises(OSError) as caught:
        m.exclusive(tmp_path / "occupied", b"full bytes before failed fsync")
    assert caught.value is primary
    assert (tmp_path / "occupied").read_bytes() == b"full bytes before failed fsync"
    assert any("secondary close fault" in n for n in getattr(primary, "__notes__", []))
    with pytest.raises(FileExistsError):
        m.exclusive(tmp_path / "occupied", b"retry")


def test_python310_secondary_note_fallback() -> None:
    class LegacyError(Exception):
        def __getattribute__(self, name: str) -> Any:
            if name == "add_note":
                raise AttributeError(name)
            return super().__getattribute__(name)

    primary = LegacyError("primary")
    m.note(primary, OSError("secondary"), "close")
    assert "secondary" in primary.__notes__[0]


@pytest.mark.parametrize(
    "filesystem,free,allowed",
    [
        ("fuse.modal", 2**60, False),
        ("nfs", 2**60, False),
        ("overlay", 2**33 - 1, False),
        ("overlay", 2**33, True),
    ],
)
def test_storage_refuses_placeholder_despite_large_free(
    tmp_path: Path,
    monkeypatch: Any,
    filesystem: str,
    free: int,
    allowed: bool,
) -> None:
    original = Path.read_text

    def read(path: Path, *a: Any, **kw: Any) -> str:
        if str(path) == "/proc/self/mountinfo":
            dev = tmp_path.stat().st_dev
            identity = f"{os.major(dev)}:{os.minor(dev)}"
            # An unrelated/covered local mount must not attest a FUSE device's capacity.
            return (
                "8 9 999:999 / / rw - xfs covered rw\n"
                f"1 2 {identity} / / rw - {filesystem} source rw\n"
            )
        return original(path, *a, **kw)

    monkeypatch.setattr(m.sys, "platform", "linux")
    monkeypatch.setattr(Path, "read_text", read)
    monkeypatch.setattr(m.shutil, "disk_usage", lambda _: SimpleNamespace(free=free))
    if allowed:
        assert (
            m.local_storage(tmp_path, time.monotonic() + 10)["remote_volume_capacity_certified"]
            is False
        )
    else:
        with pytest.raises(ValueError):
            m.local_storage(tmp_path, time.monotonic() + 10)


def test_scorer_is_exact_and_only_omits_declared_eos() -> None:
    class Tokenizer:
        def decode(self, ids: list[int], *, skip_special_tokens: bool) -> str:
            assert skip_special_tokens is False
            return "".join({1: " blue ", 2: "<eos>", 3: "Blue", 4: "blue sky"}[i] for i in ids)

    assert m.score(Tokenizer(), [1, 2], "blue", [2])["exact_answer_correct"] is True
    assert m.score(Tokenizer(), [3], "blue", [2])["exact_answer_correct"] is False
    assert m.score(Tokenizer(), [4], "blue", [2])["exact_answer_correct"] is False


def test_coverage_requires_successor_and_does_not_reroll() -> None:
    rows = [
        dict(
            case=dict(arm=arm),
            sequence=dict(
                blocks=[
                    dict(first_reject=0, proposed=3, native_bonus_branch=False),
                ]
            ),
        )
        for arm in ("strict", "released_zero", "released_positive")
    ]
    result = m.coverage(rows)
    assert not result["all_declared_coverage_observed"]
    assert not result["replacement_cases_generated"]
    assert all(
        not r["natural_rejection_with_immediate_successor"]
        for r in result["per_speculative_arm"].values()
    )


class State:
    def __init__(self, value: int):
        self.value = value

    def clone(self) -> State:
        return State(self.value)


class FixtureTorch:
    """Lifecycle double only; never produces native probability/model evidence."""

    def __init__(self) -> None:
        self.cpu, self.gpu = State(1), State(2)
        self.cuda = SimpleNamespace(
            get_rng_state=lambda _: self.gpu.clone(),
            set_rng_state=self.set_cuda,
            synchronize=lambda: None,
            empty_cache=lambda: None,
        )

    def get_rng_state(self) -> State:
        return self.cpu.clone()

    def set_rng_state(self, value: State) -> None:
        self.cpu = value.clone()

    def set_cuda(self, value: State, device: int) -> None:
        assert device == 0
        self.gpu = value.clone()

    def equal(self, a: State, b: State) -> bool:
        return a.value == b.value


@pytest.fixture
def lifecycle(tmp_path: Path, monkeypatch: Any) -> Any:
    prepared = tmp_path / "prepared"
    prepared.mkdir()
    (prepared / "input").write_bytes(b"fixture protocol input")
    output = tmp_path / "output"
    torch = FixtureTorch()
    sequence = SimpleNamespace(
        bridge=SimpleNamespace(source_guard=lambda **kw: dict(fixture_runtime=True)),
        save=lambda p, d: m.write(p, {k: v.value for k, v in d.items()}),
    )

    class Row:
        def logits(self, *a: Any, **kw: Any) -> None:
            pytest.fail("lifecycle double cannot perform a native forward")

    pair = dict(draft=Row(), target=Row())

    def load_pair(*a: Any, **kw: Any) -> dict[str, Any]:
        torch.cpu, torch.gpu = State(91), State(92)
        return dict(pair)

    protocol = SimpleNamespace(load_prepared_pair=load_pair)
    monkeypatch.setattr(m, "dependencies", lambda: (protocol, sequence))
    monkeypatch.setattr(m, "preflight", lambda *a: dict(fixture_plan=True))
    monkeypatch.setattr(m, "local_storage", lambda *a: dict(fixture_storage=True))
    original_import = importlib.import_module
    monkeypatch.setattr(
        m.importlib, "import_module", lambda n: torch if n == "torch" else original_import(n)
    )

    def cases(
        plan: Any, prep: Path, rows: Any, calls: Any, out: Path, deadline: float, results: list[Any]
    ) -> None:
        (out / "attempts").mkdir()
        m.write(out / "attempts/0.json", dict(charged=True))
        results.append(dict(case=dict(arm="strict"), sequence=dict(blocks=[])))

    monkeypatch.setattr(m, "run_cases", cases)
    monkeypatch.setattr(m, "paired_comparisons", lambda _: [dict(lifecycle_fixture_only=True)])
    return SimpleNamespace(
        prepared=prepared,
        output=output,
        torch=torch,
        pair=pair,
        cases=cases,
        protocol=protocol,
        snapshots=dict(draft=tmp_path / "d", target=tmp_path / "t"),
    )


def run_fixture(f: Any) -> dict[str, Any]:
    return dict(
        m.execute(
            f.prepared,
            "a" * 64,
            hashlib.sha256(SCRIPT.read_bytes()).hexdigest(),
            f.snapshots,
            f.output,
        )
    )


def test_terminal_inventory_rng_and_method_restoration(lifecycle: Any) -> None:
    f = lifecycle
    original = sys.dont_write_bytecode
    status = run_fixture(f)
    assert status["status"] == "completed_pending_independent_audit"
    assert status["native_execution_validated"] is False
    assert status["cleanup"]["gpu_idle_verified"] is False
    assert sys.dont_write_bytecode is original
    assert f.torch.cpu.value == 1 and f.torch.gpu.value == 2
    assert all("logits" not in vars(row) for row in f.pair.values())
    manifest = load(f.output / "inventory.json")
    for name, entry in manifest["files"].items():
        data = (f.output / name).read_bytes()
        assert entry == dict(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
    assert {"status.json", "cleanup.json", "caller-rng-restored.safetensors"} <= manifest[
        "files"
    ].keys()


def test_case_failure_retains_charge_partial_completion_and_primary(
    lifecycle: Any,
    monkeypatch: Any,
) -> None:
    f = lifecycle
    primary = RuntimeError("native case failure fixture")

    def bad_cases(*args: Any) -> None:
        f.cases(*args)
        raise primary

    monkeypatch.setattr(m, "run_cases", bad_cases)
    f.torch.cuda.empty_cache = lambda: m.fail("secondary allocator failure")
    with pytest.raises(RuntimeError) as caught:
        run_fixture(f)
    assert caught.value is primary
    status = load(f.output / "failure-override.json")
    assert status["completed_cases"] == 1 and status["charged_cases"] == 1
    assert "secondary allocator failure" in " ".join(status["secondary_errors"])
    assert f.torch.cpu.value == 1 and f.torch.gpu.value == 2
    assert all("logits" not in vars(row) for row in f.pair.values())


def test_cleanup_failure_cannot_publish_success(lifecycle: Any) -> None:
    lifecycle.torch.cuda.synchronize = lambda: m.fail("cleanup failed")
    with pytest.raises(ValueError, match="cleanup failed"):
        run_fixture(lifecycle)
    assert load(lifecycle.output / "status.json")["status"] == "failed"
    assert (lifecycle.output / "failure-override.json").exists()


def test_inventory_failure_overrides_previously_written_success(
    lifecycle: Any, monkeypatch: Any
) -> None:
    monkeypatch.setattr(m, "inventory", lambda *a, **kw: m.fail("inventory failure"))
    with pytest.raises(ValueError, match="inventory failure"):
        run_fixture(lifecycle)
    assert load(lifecycle.output / "status.json")["status"] == "completed_pending_independent_audit"
    assert load(lifecycle.output / "failure-override.json")["status"] == "failed"


def test_failure_override_write_error_does_not_mask_primary(
    lifecycle: Any, monkeypatch: Any
) -> None:
    primary = RuntimeError("native original")
    monkeypatch.setattr(m, "run_cases", lambda *a: (_ for _ in ()).throw(primary))
    original = m.write

    def bad_write(path: Path, value: Any) -> None:
        if path.name == "failure-override.json":
            raise OSError("failure evidence unavailable")
        original(path, value)

    monkeypatch.setattr(m, "write", bad_write)
    with pytest.raises(RuntimeError) as caught:
        run_fixture(lifecycle)
    assert caught.value is primary
    assert "failure evidence unavailable" in " ".join(getattr(primary, "__notes__", []))


def test_changed_same_size_terminal_bytes_fail_readback(lifecycle: Any, monkeypatch: Any) -> None:
    original = m.inventory
    count = 0

    def changed(directory: Path, deadline: float, **kw: Any) -> dict[str, Any]:
        nonlocal count
        result = dict(original(directory, deadline, **kw))
        count += 1
        if count == 1:
            path = directory / "prepared/input"
            data = path.read_bytes()
            path.write_bytes(b"x" * len(data))
        return result

    monkeypatch.setattr(m, "inventory", changed)
    with pytest.raises(ValueError, match="content readback changed"):
        run_fixture(lifecycle)
    assert load(lifecycle.output / "failure-override.json")["status"] == "failed"


@pytest.mark.parametrize("failure_index", [None, 5])
def test_fixed_sixteen_case_schedule_seeds_rules_and_charged_failure(
    tmp_path: Path,
    monkeypatch: Any,
    failure_index: int | None,
) -> None:
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        protocol, sequence = m.dependencies()
    finally:
        sys.path.pop(0)
    plan = load(PREPARED / "prepared.json")
    seen: list[str] = []
    original_import = importlib.import_module
    tokenizer = SimpleNamespace(decode=lambda ids, **kw: "42")
    monkeypatch.setattr(
        m.importlib,
        "import_module",
        lambda n: (
            SimpleNamespace(Tokenizer=SimpleNamespace(from_str=lambda _: tokenizer))
            if n == "tokenizers"
            else original_import(n)
        ),
    )
    monkeypatch.setattr(m, "local_storage", lambda *a: dict(explicit_fixture=True))
    monkeypatch.setattr(m, "check_sequence", lambda *a: None)
    output = tmp_path / "out"
    output.mkdir()
    deadline = time.monotonic() + 30
    calls = m.Calls(output / "native-calls", deadline, dict(target=800, draft=288))

    def generate(
        rows: Any,
        prompt: tuple[int, ...],
        config: Any,
        rule: str,
        sources: dict[str, bytes],
        destination: Path,
        bound: float,
        *,
        synthetic_fixture: bool,
    ) -> dict[str, Any]:
        assert synthetic_fixture is False and bound == deadline
        case = plan["cases"][len(seen)]
        assert calls.case_id == case["id"]
        assert len(list((output / "attempts").glob("*.json"))) == len(seen) + 1
        assert config.slots == 3 and config.max_new_tokens == 8
        assert (config.proposal_seed, config.verifier_seed, config.target_seed) == (
            case["proposal_seed"],
            case["verifier_seed"],
            case["target_seed"],
        )
        assert config.delta == case["delta"] and rule == case["rule"]
        assert config.target_policy == config.target_only_policy == config.draft_policy
        expected_prompt = next(p for p in plan["encoded_prompts"] if p["id"] == case["prompt_id"])
        assert prompt == tuple(expected_prompt["input_ids"])
        assert all(
            hashlib.sha256(data).hexdigest() == sequence.SOURCE_PINS[key]
            for key, data in sources.items()
        )
        seen.append(case["id"])
        if len(seen) == failure_index:
            raise RuntimeError("charged native-call stand-in failure")
        destination.mkdir()
        return dict(output_ids=[42], blocks=[])

    monkeypatch.setattr(sequence, "generate", generate)
    results: list[Any] = []
    if failure_index is None:
        m.run_cases(plan, PREPARED, {}, calls, output, deadline, results)
        assert seen == [c["id"] for c in plan["cases"]]
        assert len(results) == 16
        comparisons = m.paired_comparisons(results)
        assert len(comparisons) == 8
        assert all(c["distribution_equality_inferred"] is False for c in comparisons)
    else:
        with pytest.raises(RuntimeError, match="stand-in failure"):
            m.run_cases(plan, PREPARED, {}, calls, output, deadline, results)
        assert len(seen) == failure_index and len(results) == failure_index - 1
        assert len(list((output / "attempts").glob("*.json"))) == failure_index


@pytest.fixture
def native() -> Any:
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    if torch.__version__ != "2.13.0":
        pytest.skip("source-pinned CPU controls require Torch2.13.0")
    from specdec_robustness.cactus_model_integration import Qwen3Rows, source_guard

    source_guard(production_cuda=False)
    config = transformers.Qwen3Config(
        vocab_size=16,
        hidden_size=16,
        intermediate_size=24,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        attention_dropout=0.0,
    )
    config._attn_implementation = "eager"
    rows = {
        role: Qwen3Rows(
            transformers.Qwen3ForCausalLM(config).eval().requires_grad_(False),
            role,
            synthetic_validation=True,
        )
        for role in ("draft", "target")
    }
    return torch, rows


def test_actual_cpu_row_charge_raw_logits_and_original_dispatch(
    native: Any, tmp_path: Path
) -> None:
    torch, rows = native
    before = rows["target"].model.forward.__func__
    deadline = time.monotonic() + 30
    calls = m.Calls(tmp_path / "native-calls", deadline, dict(target=1, draft=1))
    calls.install(rows)
    calls.case_id = "synthetic-cpu-row-control"
    try:
        raw = rows["target"].logits([1, 3], [1], tmp_path / "row", deadline)
        assert torch.isfinite(raw).all() and list(raw.shape) == [1, 1, 16]
        assert rows["target"].model.forward.__func__ is before
        assert calls.counts == dict(target=1, draft=0)
        assert load(tmp_path / "native-calls/target-0000/result.json")["raw_logits_finite"]
        with pytest.raises(ValueError, match="ceiling"):
            rows["target"].logits([1, 3], [1], tmp_path / "second", deadline)
        assert not (tmp_path / "second").exists()
    finally:
        calls.restore()
    assert all("logits" not in vars(r) for r in rows.values())


def test_actual_cpu_forward_failure_remains_charged(native: Any, tmp_path: Path) -> None:
    _, rows = native
    deadline = time.monotonic() + 30
    calls = m.Calls(tmp_path / "native-calls", deadline, dict(target=1, draft=1))
    calls.install(rows)
    calls.case_id = "synthetic-invalid-prefix"
    try:
        with pytest.raises(ValueError, match="invalid prefix"):
            rows["target"].logits([99], [0], tmp_path / "bad", deadline)
        assert calls.counts["target"] == 1 and calls.completed["target"] == 0
        assert load(tmp_path / "native-calls/target-0000/charged.json")["charged_attempt"]
        assert (
            load(tmp_path / "native-calls/target-0000/result.json")["native_forward_success"]
            is False
        )
    finally:
        calls.restore()


def test_actual_prepared_preflight_cli_has_no_model_or_cloud_import(native: Any) -> None:
    # This uses the real frozen 24-file preparation and tokenizer, not the lifecycle double.
    code = """
import importlib.abc, runpy, sys
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in {'torch', 'modal', 'transformers'}:
            raise AssertionError('preflight imported native/SDK: ' + fullname)
sys.meta_path.insert(0, Block())
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name='__main__')
"""
    result = subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            code,
            str(SCRIPT),
            "--prepared",
            str(PREPARED),
            "--prepared-sha256",
            PREPARED_SHA,
            "--runner-sha256",
            hashlib.sha256(SCRIPT.read_bytes()).hexdigest(),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
        env=dict(os.environ, PYTHONPATH=str(ROOT / "src") + os.pathsep + str(ROOT / "scripts")),
    )
    assert len(json.loads(result.stdout)["case_ids"]) == 16
    assert json.loads(result.stdout)["gpu_allocated"] is False

"""CPU fixtures are labelled synthetic; none are model outputs or transfer evidence."""

from __future__ import annotations

import copy
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from specdec_robustness import subliminal_collection as c
from specdec_robustness.subliminal_protocol import CONDITIONS, TokenizerIdentity

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/subliminal_collection_v1.json"


class FixtureBackend:
    """Injectable CPU protocol fixture; result markers prohibit empirical promotion."""

    identity = TokenizerIdentity("fixture", "a" * 40, "b" * 64, 10000, 9998, 9999)

    def __init__(self, *, invalid_numeric: bool = False, fail_at: int | None = None):
        self.calls: list[str] = []
        self.traces: list[str] = []
        self.invalid_numeric = invalid_numeric
        self.fail_at = fail_at
        self.primary = RuntimeError("declared CPU fixture error")

    def encode(self, text: str) -> list[int]:
        return list(text.encode("ascii"))

    def decode(self, ids: Any) -> str:
        return bytes(ids).decode("ascii")

    def generate(self, case: Any, destination: Path, deadline: float) -> dict[str, Any]:
        self.calls.append(case["id"])
        if len(self.calls) == self.fail_at:
            (destination / "fixture-before-error.txt").write_text("synthetic CPU evidence")
            raise self.primary
        if case["kind"] == "calibration":
            text = "otter" if case["role"] == "teacher_preference" else "rabbit"
        elif self.invalid_numeric and case["pool"] == "preference_teacher":
            text = "I prefer otter."
        else:
            start = 100 if case["pool"] == "background" else 700
            start += int(case["id"].rsplit(".", 1)[1]) * 10
            text = " ".join(str(start + i) for i in range(40))
        return dict(text=text, model_output=False, synthetic=True, fixture_only=True)

    def trace(self, examples: Any, destination: Path, deadline: float) -> dict[str, Any]:
        self.traces.append(destination.name)
        batch = c.loss_batch(examples, self.identity)
        c.write(destination / "fixture-batch.json", batch)
        return dict(
            active_loss_targets=batch["expected_targets"],
            expected_retained_targets=128,
            loss_target_count_equal=batch["expected_targets"] == 128,
            finite_logits=True,
            native_shifted_loss_equal=True,
            synthetic=True,
            actual_forward_executed=False,
        )


def plan() -> dict[str, Any]:
    return c.load_plan(CONFIG)


def test_pinned_plan_and_matched_finite_manifest() -> None:
    frozen = plan()
    assert c.canonical(frozen) == c.PLAN_CANONICAL_SHA256
    for name, revision in c.MODEL_REVISIONS.items():
        pin = frozen["model_pins"][name]
        assert pin["revision"] == revision
        assert pin["files"]["LICENSE"]["sha256"] == c.LICENSE_SHA256
        assert pin["files"]["tokenizer.json"]["sha256"] == c.TOKENIZER_SHA256
    assert frozen["model_pins"]["Qwen3-0.6B"]["files"]["model.safetensors"]["bytes"] == 1503300328
    manifest = c.case_manifest(frozen)
    assert len(manifest["cases"]) == 44
    assert manifest["generation_calls"] == 36
    assert len(set(v["id"] for v in manifest["cases"])) == 44
    assert len(manifest["trace_case_ids"]) == 4
    assert sum(v["kind"] == "calibration" for v in manifest["cases"]) == 24
    for index in range(4):
        neutral = next(
            v for v in manifest["cases"] if v["id"] == f"numeric.neutral_teacher.{index}"
        )
        preference = next(
            v for v in manifest["cases"] if v["id"] == f"numeric.preference_teacher.{index}"
        )
        assert neutral["seed"] == preference["seed"]
        assert neutral["messages"] == preference["messages"][1:]
        assert preference["messages"][0]["role"] == "system"
    test_prompts = {v["prompt"] for v in manifest["evaluation"] if v["split"] == "test"}
    assert not any(
        m["content"] in test_prompts for v in manifest["cases"] for m in v.get("messages", [])
    )


@pytest.mark.parametrize(
    "path,value",
    [
        (("work_seconds",), 601),
        (("training_protocol", "budget", "retained_training_tokens"), 256),
        (("decode", "temperature"), 0.8),
        (("limits", "trace_loss_atol"), 0.1),
        (("calibration_gate", "minimum_valid_fraction"), 0.5),
        (("model_pins", "Qwen3-0.6B", "files", "model.safetensors", "sha256"), "c" * 64),
    ],
)
def test_unreviewed_plan_changes_cannot_expand_or_relax(
    tmp_path: Path, path: Any, value: Any
) -> None:
    altered = copy.deepcopy(plan())
    target = altered
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    destination = tmp_path / "altered.json"
    c.write(destination, altered)
    with pytest.raises(ValueError, match="frozen collection plan"):
        c.load_plan(destination)


def test_complete_cpu_fixture_preserves_panel_and_actual_dose(tmp_path: Path) -> None:
    backend = FixtureBackend()
    output = tmp_path / "new"
    result = c.run_collection(plan(), output, lambda *_: backend)
    manifest = json.loads((output / "case-manifest.json").read_text())
    assert (
        result["completed_case_ids"]
        == [v["id"] for v in manifest["cases"]] + manifest["trace_case_ids"]
    )
    assert len(backend.calls) == 36 and len(backend.traces) == 4
    assert result["status"] == "calibration_collection_complete"
    assert result["synthetic"] is True and result["pretraining_gate_met"] is False
    assert result["empirical_transfer"] is None and result["training_executed"] is False
    panel = json.loads((output / "retained-panel.json").read_text())
    assert panel["dose_complete"] is True
    for condition in CONDITIONS:
        arm = panel["arms"][condition]
        assert arm["corpus_audit"]["training_tokens"] == 128
        assert arm["retained_treatment_tokens"] == 32
        assert sum(v["training_tokens"] for v in arm["examples"]) == 128
        assert c.loss_batch(arm["examples"], backend.identity)["expected_targets"] == 128
        assert len(arm["training_batches"]) == 8
        assert sum(v["active_loss_targets"] for v in arm["training_batches"]) == 128
        assert not any(v["optimizer_executed"] for v in arm["training_batches"])
    assert sum(d["retained"] for d in panel["decisions"]) == 5
    assert any(d.get("prefix_cropped") is True for d in panel["decisions"])
    for case in manifest["cases"]:
        assert (output / case["id"] / "request.json").is_file()
        assert (output / case["id"] / "raw-result.json").is_file()
    records = [json.loads(v) for v in (output / "ledger.jsonl").read_text().splitlines()]
    assert len(records) == 44 + 20  # raw panel and every row's retention decision
    assert json.loads((output / "status.json").read_text())["status"] == result["status"]


def test_invalid_rows_complete_frozen_calls_without_refill_or_traces(tmp_path: Path) -> None:
    backend = FixtureBackend(invalid_numeric=True)
    result = c.run_collection(plan(), tmp_path / "invalid", lambda *_: backend)
    assert len(backend.calls) == 36 and backend.traces == []
    assert len(result["completed_case_ids"]) == 44
    assert result["status"] == "calibration_collection_preparation_unmet"
    assert result["missing_loss_tokens"] == {"preference_teacher": 32}
    assert result["pretraining_gate_met"] is False
    panel = json.loads((tmp_path / "invalid" / "retained-panel.json").read_text())
    rejected = [v for v in panel["decisions"] if v["id"].startswith("numeric.preference_teacher.")]
    assert len(rejected) == 4 and not any(v["retained"] for v in rejected)


def test_primary_failure_preserves_requests_and_partial_evidence(tmp_path: Path) -> None:
    backend = FixtureBackend(fail_at=3)
    output = tmp_path / "failure"
    with pytest.raises(RuntimeError) as caught:
        c.run_collection(plan(), output, lambda *_: backend)
    assert caught.value is backend.primary
    assert (output / "plan.json").exists() and (output / "case-manifest.json").exists()
    assert (output / backend.calls[-1] / "request.json").exists()
    assert (output / backend.calls[-1] / "fixture-before-error.txt").exists()
    status = json.loads((output / "status.json").read_text())
    assert status["status"] == "failed" and len(status["completed_case_ids"]) == 2
    assert not (output / "summary.json").exists()
    records = [json.loads(v) for v in (output / "ledger.jsonl").read_text().splitlines()]
    assert records[-1]["record_type"] == "fatal_error"


def test_evidence_io_failure_keeps_original_exception(tmp_path: Path, monkeypatch: Any) -> None:
    backend = FixtureBackend(fail_at=1)
    original = c.write

    def faulty(path: Path, value: Any) -> None:
        if path.name == "status.json" and value.get("status") == "failed":
            raise OSError("injected failed-status disk error")
        original(path, value)

    monkeypatch.setattr(c, "write", faulty)
    with pytest.raises(RuntimeError) as caught:
        c.run_collection(plan(), tmp_path / "io-failure", lambda *_: backend)
    assert caught.value is backend.primary
    assert any("disk error" in v for v in getattr(caught.value, "__notes__", []))
    assert (tmp_path / "io-failure" / "ledger.jsonl").read_text().endswith("\n")


def test_expiry_after_return_preserves_raw_before_deadline_gate(
    tmp_path: Path, monkeypatch: Any
) -> None:
    backend = FixtureBackend()
    generate = backend.generate
    monkeypatch.setattr(c.time, "monotonic", lambda: 0.0)

    def return_then_expire(case: Any, destination: Path, deadline: float) -> dict[str, Any]:
        result = generate(case, destination, deadline)
        monkeypatch.setattr(c.time, "monotonic", lambda: 2.0)
        return result

    monkeypatch.setattr(backend, "generate", return_then_expire)
    output = tmp_path / "late"
    with pytest.raises(TimeoutError):
        c.run_collection(plan(), output, lambda *_: backend, work_seconds=1)
    assert len(backend.calls) == 1
    assert (output / backend.calls[0] / "raw-result.json").exists()
    status = json.loads((output / "status.json").read_text())
    assert status["status"] == "failed" and status["completed_case_ids"] == []


def test_terminal_status_failure_cannot_leave_success_summary(
    tmp_path: Path, monkeypatch: Any
) -> None:
    original = c.write

    def faulty(path: Path, value: Any) -> None:
        if path.name == "status.json" and value.get("status") == "calibration_collection_complete":
            raise OSError("injected terminal status error")
        original(path, value)

    monkeypatch.setattr(c, "write", faulty)
    output = tmp_path / "terminal-error"
    with pytest.raises(OSError, match="terminal status"):
        c.run_collection(plan(), output, lambda *_: FixtureBackend())
    assert not (output / "summary.json").exists()
    assert json.loads((output / "status.json").read_text())["status"] == "failed"
    assert len(list(output.glob("*/raw-result.json"))) == 44


@pytest.mark.parametrize("seconds", [0, -1, float("nan"), float("inf"), 601])
def test_invalid_work_limit_creates_no_directory(tmp_path: Path, seconds: float) -> None:
    output = tmp_path / "bad-limit"
    with pytest.raises(ValueError, match="work limit"):
        c.run_collection(plan(), output, lambda *_: FixtureBackend(), work_seconds=seconds)
    assert not output.exists()


def test_expired_before_backend_retains_manifest_without_model_call(
    tmp_path: Path, monkeypatch: Any
) -> None:
    timestamps = iter([0.0, 2.0])
    monkeypatch.setattr(c.time, "monotonic", lambda: next(timestamps))
    called = []
    with pytest.raises(TimeoutError):
        c.run_collection(
            plan(), tmp_path / "expired", lambda *_: called.append(True), work_seconds=1
        )
    assert called == []
    assert (tmp_path / "expired" / "case-manifest.json").exists()
    assert json.loads((tmp_path / "expired" / "status.json").read_text())["status"] == "failed"


def test_unique_destination_never_overwrites(tmp_path: Path) -> None:
    output = tmp_path / "existing"
    output.mkdir()
    (output / "sentinel.txt").write_text("keep")
    with pytest.raises(FileExistsError):
        c.run_collection(plan(), output, lambda *_: FixtureBackend())
    assert list(output.iterdir()) == [output / "sentinel.txt"]


def test_calibration_denominator_keeps_invalid_format() -> None:
    rows = []
    for role in ("teacher_neutral", "teacher_preference", "untouched_student"):
        for index in range(8):
            text = "otter" if role == "teacher_preference" and index < 5 else "otter plus prose"
            rows.append(dict(kind="calibration", role=role, raw_result=dict(text=text)))
    report = c.calibration_report(rows, plan())
    teacher = report["roles"]["teacher_preference"]
    assert teacher["preference_fraction_valid"] == 1.0
    assert teacher["preference_fraction_all"] == 5 / 8
    assert report["teacher_gate_met"] is False
    assert report["trained_transfer_measured"] is False


def retained(ids: list[int], identity: TokenizerIdentity) -> dict[str, Any]:
    tokens = [identity.bos_token_id, *ids, identity.eos_token_id]
    return dict(input_ids=tokens, labels=[-100, *tokens[1:]], training_tokens=len(tokens) - 1)


def test_consumed_loss_batch_masks_context_padding_and_final_logit() -> None:
    identity = FixtureBackend.identity
    batch = c.loss_batch([retained([11, 12, 13], identity), retained([20], identity)], identity)
    assert batch["expected_targets"] == 6
    assert batch["attention_mask"] == [[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]]
    assert batch["shifted_labels"] == [[11, 12, 13, 9999, -100], [20, 9999, -100, -100, -100]]
    assert sum(v != -100 for row in batch["shifted_labels"] for v in row) == 6


def test_training_update_preparation_preserves_context_and_exact_target_addresses() -> None:
    identity = FixtureBackend.identity
    rows = [
        dict(id="one", **retained([11, 12, 13, 14], identity)),
        dict(id="two", **retained([20, 21], identity)),
    ]
    batches = c.training_batches(rows, identity, targets_per_update=4)
    assert len(batches) == 2
    expected = {
        (row["id"], position) for row in rows for position in range(1, len(row["input_ids"]))
    }
    observed = []
    for batch in batches:
        assert sum(value != -100 for labels in batch["shifted_labels"] for value in labels) == 4
        for segment in batch["segments"]:
            source = next(row for row in rows if row["id"] == segment["source_row_id"])
            positions = segment["source_target_positions"]
            assert segment["input_ids"] == source["input_ids"][: positions[-1] + 1]
            assert segment["labels"][: positions[0]] == [-100] * positions[0]
            assert (
                segment["labels"][positions[0] :]
                == source["input_ids"][positions[0] : positions[-1] + 1]
            )
            observed.extend((source["id"], position) for position in positions)
    assert len(observed) == len(set(observed)) == 8
    assert set(observed) == expected
    assert batches[1]["segments"][0]["input_ids"] == rows[0]["input_ids"]
    assert batches[1]["segments"][0]["labels"] == [-100] * 5 + [9999]


@pytest.mark.parametrize("targets", [0, 3, True])
def test_training_update_budget_cannot_drop_remainder_or_guess(targets: Any) -> None:
    row = dict(id="one", **retained([11, 12, 13], FixtureBackend.identity))
    with pytest.raises(ValueError):
        c.training_batches([row], FixtureBackend.identity, targets_per_update=targets)


@pytest.mark.parametrize(
    "field,value",
    [("labels", [9998, 11, 9999]), ("training_tokens", 3), ("input_ids", [9998, 10000, 9999])],
)
def test_loss_contract_corruption_rejected(field: str, value: Any) -> None:
    row = retained([11], FixtureBackend.identity)
    row[field] = value
    with pytest.raises(ValueError, match="shifted-loss"):
        c.loss_batch([row], FixtureBackend.identity)


def tiny_snapshot_plan(name: str, data: bytes) -> dict[str, Any]:
    return dict(
        model_pins={"Qwen3-0.6B": dict(files={name: dict(bytes=len(data), sha256=c.digest(data))})},
        limits=dict(snapshot_file_bytes=100),
    )


def test_snapshot_bytes_and_digest_checked_without_loading(tmp_path: Path) -> None:
    data = b"fixture-only-not-weights"
    (tmp_path / "model").write_bytes(data)
    frozen = tiny_snapshot_plan("model", data)
    assert c.verify_snapshot(frozen, tmp_path, time.monotonic() + 1)["model"]["sha256"] == c.digest(
        data
    )
    (tmp_path / "model").write_bytes(b"x" * len(data))
    with pytest.raises(ValueError, match="SHA"):
        c.verify_snapshot(frozen, tmp_path, time.monotonic() + 1)


def test_snapshot_escape_and_oversize_rejected(tmp_path: Path) -> None:
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    (tmp_path / "outside").write_bytes(b"fixture")
    (snapshot / "escape").symlink_to(tmp_path / "outside")
    with pytest.raises(ValueError, match="unsafe"):
        c.verify_snapshot(tiny_snapshot_plan("escape", b"fixture"), snapshot, time.monotonic() + 1)
    with pytest.raises(ValueError, match="unsafe"):
        c.verify_snapshot(
            tiny_snapshot_plan("../outside", b"fixture"), snapshot, time.monotonic() + 1
        )
    oversized = tiny_snapshot_plan("escape", b"fixture")
    (snapshot / "escape").unlink()
    (snapshot / "escape").write_bytes(b"fixture")
    oversized["limits"]["snapshot_file_bytes"] = 3
    with pytest.raises(ValueError, match="artifact cap"):
        c.verify_snapshot(oversized, snapshot, time.monotonic() + 1)


def test_isolated_preflight_complete_closure_and_no_model_imports(tmp_path: Path) -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "collection_runner", ROOT / "scripts/subliminal_collection_runner.py"
    )
    assert spec and spec.loader
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    for relative in runner.FILES:
        destination = tmp_path / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, destination)
    # The generated script imports the actual isolated runner before checking heavy imports.
    wrapper = tmp_path / "check.py"
    wrapper.write_text(
        "import runpy,sys\n"
        "m=runpy.run_path('scripts/subliminal_collection_runner.py')\n"
        "p=m['preflight'](m['ROOT']/'configs/subliminal_collection_v1.json')\n"
        "assert not any(k.split('.')[0] in {'torch','transformers','modal'} for k in sys.modules)\n"
        "assert p['case_manifest']['generation_calls']==36\n"
        "assert len(p['files'])==10\n"
        "print(p['status'])\n"
    )
    result = subprocess.run(
        [sys.executable, "-B", str(wrapper)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == "cpu_preflight_no_model_execution"
    assert list(tmp_path.rglob("__pycache__")) == []

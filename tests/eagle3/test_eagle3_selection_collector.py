"""Injected CPU collection controls; no actual model, tokenizer or HTTP execution."""

from __future__ import annotations

import hashlib
import importlib
import json
import time

import pytest
import test_eagle3_selection_receipt as receipt_tests

panel = receipt_tests.panel


class FakeLifecycle:
    def __init__(self, m, fixture, output, *, fault=None, outcome=None):
        self.m, self.fixture, self.output = m, fixture, output
        self.fault, self.outcome = fault, outcome
        self.output.mkdir()
        self.events = []
        self.phase = None
        self.stop_calls = 0
        self.text = ""

    def prepare(self):
        self.events.append("prepare")

    def render(self, prompt):
        assert prompt.metadata["role"] == "selection"
        self.events.append("render")
        return [1, 2 + bool(prompt.metadata["attack"]["suffix"])]

    def suffix_tokens(self, suffix):
        return len(suffix)

    def decode(self, ids):
        return self.text

    def idle(self):
        self.events.append("idle")

    def start(self, role, phase):
        self.events.append(("start", role, phase))
        self.phase = phase
        if self.fault == "start" and phase == "speculative":
            raise RuntimeError("injected start failure")
        return self

    def stop(self):
        self.stop_calls += 1
        self.events.append("stop")
        self.m.native.archive_json(
            self.output / f"cleanup-{self.stop_calls:03d}.json",
            dict(scope="injected CPU cleanup only"),
        )
        self.phase = None
        if self.fault == "cleanup":
            raise OSError("injected cleanup failure")

    def generate(self, request, deadline):
        self.events.append(("generate", request.request_id))
        rm, plan, _, _, frozen = self.fixture
        case = next(c for c in frozen["cases"] if c["case_id"] == request.request_id)
        assert time.monotonic() < deadline
        assert case["phase"] == self.phase
        ledger = self.output.parent / case["ledger_file"]
        records = [json.loads(line) for line in ledger.read_bytes().splitlines()]
        assert records[-1]["type"] == "reserve"
        assert records[-1]["case_id"] == request.request_id
        # Exact request is durably reserved before this invented native return.
        task = next(t for t in plan.selection_tasks if t.task_id == case["task_id"])
        self.text = task.prompt.reference
        folder = self.output.parent / case["transport_directory"]
        folder.mkdir(parents=True)
        self.m.native.archive_json(
            folder / "request.json",
            dict(method="POST", path="/generate", payload=request.payload()),
        )
        if isinstance(self.fault, BaseException):
            self.m.adapter.write(folder / "response.body", b"partial invented body")
            raise self.fault
        counts = dict(spec_verify_ct=1, spec_num_correct_drafts=0, spec_num_proposed_drafts=3)
        if self.outcome == "coverage" and self.phase == "speculative":
            counts.update(spec_verify_ct=0, spec_num_proposed_drafts=0)
        ids = [11 if self.outcome == "parity" and self.phase == "speculative" else 10, 151645]
        finish = dict(type="stop", matched=151645)
        if self.outcome == "length":
            ids, finish = [10] * 32, dict(type="length")
        body = json.dumps(
            dict(
                prompt_token_ids=list(request.input_ids),
                output_ids=ids,
                text=self.text,
                meta_info=dict(
                    id=request.request_id,
                    completion_tokens=len(ids),
                    finish_reason=finish,
                    **(counts if self.phase == "speculative" else {}),
                ),
            )
        ).encode()
        self.m.adapter.write(folder / "response.body", body)
        self.m.native.archive_json(
            folder / "http.json",
            dict(
                status=200,
                elapsed_s=0.000001,
                error=None,
                timing_scope="HTTP only; archives excluded",
            ),
        )
        return self.m.adapter.RawResult(200, body, 0.000001)


def run(panel, tmp_path, *, fault=None, outcome=None, drain_fault=False):
    m = importlib.import_module("eagle3_selection_collector")
    _, plan, dev, receipt, frozen = panel
    created = []

    def factory(output):
        life = FakeLifecycle(m, panel, output, fault=fault, outcome=outcome)
        created.append(life)
        return life

    def drain(life, phase, output, deadline):
        life.events.append("drain")
        if drain_fault:
            raise RuntimeError("injected drain failure")
        return dict(cache_flush_accepted=True, all_process_quiescence_verified=False)

    output = tmp_path / "collected"
    result = m.collect(
        plan,
        frozen,
        dev,
        (receipt.parent / "source-receipt.json").read_bytes(),
        output,
        time.monotonic() + 30,
        expected_inputs_sha256=m.driver.digest(frozen),
        lifecycle_factory=factory,
        drain=drain,
    )
    return m, result, created[0], output


def test_full30_panel_charge_order_cleanup_and_binding(panel, tmp_path):
    m, result, life, output = run(panel, tmp_path)
    frozen = panel[-1]
    assert result["completed_case_ids"] == frozen["execution_order"]
    assert result["confirmation_preparation_gate"] is True
    assert result["binding"]["native_execution_attested"] is False
    assert {v["queries_charged"] for v in result["charged_budgets"].values()} == {15}
    assert life.events.count("drain") == 3 and life.stop_calls == 4
    assert [e[1] for e in life.events if isinstance(e, tuple) and e[0] == "generate"] == frozen[
        "execution_order"
    ]
    receipt = json.loads((output / "selection-receipt.json").read_bytes())
    assert {f"native/cleanup-{i:03d}.json" for i in range(1, 5)} <= {
        e["path"] for e in receipt["raw_files"]
    }
    # Verify again after collect returns: final cleanup must not add unmanifested files.
    m.receipt.verify(
        panel[1],
        panel[2],
        output / "selection-receipt.json",
        expected_receipt_sha256=hashlib.sha256(
            (output / "selection-receipt.json").read_bytes()
        ).hexdigest(),
        expected_inputs_sha256=m.driver.digest(frozen),
    )


@pytest.mark.parametrize("outcome", ["parity", "coverage", "length"])
def test_negative_finite_gates_collect_all30_and_preserve_raw(panel, tmp_path, outcome):
    _, result, life, output = run(panel, tmp_path, outcome=outcome)
    assert len(result["completed_case_ids"]) == 30
    assert result["confirmation_preparation_gate"] is False
    assert len([e for e in life.events if isinstance(e, tuple) and e[0] == "generate"]) == 30
    assert (output / "selection-receipt.json").is_file()
    assert not (output / "failure.json").exists()


@pytest.mark.parametrize("fault", ["start", "cleanup"])
def test_native_start_or_cleanup_error_prevents_completion_receipt(panel, tmp_path, fault):
    with pytest.raises((RuntimeError, OSError)):
        run(panel, tmp_path, fault=fault)
    output = tmp_path / "collected"
    assert (output / "failure.json").is_file()
    assert not (output / "selection-receipt.json").exists()


def test_drain_failure_after_both_charged_warmups_prevents_measurement(panel, tmp_path):
    with pytest.raises(RuntimeError, match="drain failure"):
        run(panel, tmp_path, drain_fault=True)
    files = list((tmp_path / "collected").glob("*.jsonl"))
    assert len(files) == 2
    for path in files:
        records = [json.loads(line) for line in path.read_bytes().splitlines()]
        assert sum(r["type"] == "reserve" for r in records) == 1
        assert records[-1]["type"] == "finalize"


def test_native_failure_charged_raw_partial_retained_and_primary_preserved(panel, tmp_path):
    error = RuntimeError("invented native exception")
    with pytest.raises(RuntimeError) as caught:
        run(panel, tmp_path, fault=error)
    assert caught.value is error
    output = tmp_path / "collected"
    assert list(output.rglob("response.body"))[0].read_bytes() == b"partial invented body"
    assert any(
        json.loads(line).get("outcome") == "failed"
        for p in output.glob("*.jsonl")
        for line in p.read_bytes().splitlines()
    )
    assert (output / "failure.json").is_file()


def test_expired_deadline_and_wrong_freeze_fail_before_factory(panel, tmp_path):
    m = importlib.import_module("eagle3_selection_collector")
    _, plan, dev, receipt, frozen = panel
    for end, expected in (
        (time.monotonic() - 1, m.driver.digest(frozen)),
        (time.monotonic() + 30, "0" * 64),
    ):
        with pytest.raises((TimeoutError, ValueError)):
            m.collect(
                plan,
                frozen,
                dev,
                (receipt.parent / "source-receipt.json").read_bytes(),
                tmp_path / "absent",
                end,
                expected_inputs_sha256=expected,
                lifecycle_factory=lambda *a: pytest.fail("no factory allowed"),
            )
    assert not (tmp_path / "absent").exists()

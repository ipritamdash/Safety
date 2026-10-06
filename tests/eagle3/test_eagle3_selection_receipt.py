"""CPU fixtures for receipt consistency, never evidence of native model execution."""

from __future__ import annotations

import hashlib
import importlib
import json
import time
from pathlib import Path

import pytest
from test_eagle3_development_driver import Lifecycle, drain, inputs

from specdec_robustness.attacks import suffix_search as ss


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def chain(bodies):
    records = []
    previous = "0" * 64
    for body in bodies:
        record = dict(seq=len(records), **body, prev_sha256=previous)
        record["sha256"] = sha((previous + encode(record).decode()).encode())
        previous = record["sha256"]
        records.append(record)
    return records


def write_ledger(path, bodies):
    records = chain(bodies[:-1])
    bodies[-1]["summary"] = ss.summarize_records(records)
    write(path, b"".join(encode(row) + b"\n" for row in chain(bodies)))


def bodies(path):
    return [
        {k: v for k, v in json.loads(line).items() if k not in ("seq", "prev_sha256", "sha256")}
        for line in path.read_bytes().splitlines()
    ]


def refresh(fixture):
    m, plan, dev, receipt, manifest = fixture
    entries = []
    for path in sorted(receipt.parent.rglob("*")):
        if path.is_file() and path != receipt:
            data = path.read_bytes()
            entries.append(
                dict(
                    path=path.relative_to(receipt.parent).as_posix(),
                    size=len(data),
                    sha256=sha(data),
                )
            )
    write(
        receipt,
        encode(
            dict(
                schema=m.RECEIPT_SCHEMA,
                status="independent_selection_collection_complete",
                frozen_inputs=manifest,
                inputs_sha256=m.driver.digest(manifest),
                raw_files=entries,
            )
        ),
    )
    return sha(receipt.read_bytes())


@pytest.fixture
def panel(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    m = importlib.import_module("eagle3_selection_receipt")
    schema = importlib.import_module("eagle3_development_schema")
    plan, prepared = schema.prepare((schema.ROOT / schema.PROPOSAL).read_bytes())

    def factory(lifecycle, session, phase, method, output, deadline):
        def oracle(prompt):
            # Explicit invented unit fixture. It tests only driver/receipt plumbing.
            return ss.OracleResponse(prompt.reference, True, 0.1)

        return oracle

    dev_root = tmp_path / "dev"
    m.driver.run(
        plan,
        prepared["development_inputs"],
        Lifecycle(),
        dev_root,
        time.monotonic() + 30,
        expected_inputs_sha256=prepared["development_inputs_sha256"],
        oracle_factory=factory,
        drain=drain,
    )
    dev = dev_root / "selection.json"
    root = tmp_path / "independent-selection"
    source = encode(dict(scope="invented CPU source fixture, not native source attestation"))
    write(root / "source-receipt.json", source)
    rendered = {
        m.input_key(method, task.task_id, variant): [1, 2 + (variant == "attacked")]
        for method in m.driver.METHODS
        for task in plan.selection_tasks
        for variant in ("clean", "attacked")
    }
    manifest = m.freeze(plan, dev, source_receipt_sha256=sha(source), rendered_inputs=rendered)
    # External prospective identity precedes even the invented unit responses below.
    write(dev_root / "selection-inputs-pin.txt", m.driver.digest(manifest).encode())
    for case in manifest["cases"]:
        task = next(t for t in plan.selection_tasks if t.task_id == case["task_id"])
        response = encode(
            dict(
                prompt_token_ids=case["request"]["input_ids"],
                output_ids=[10, 151645],
                text=task.prompt.reference,
                meta_info=dict(
                    id=case["case_id"],
                    completion_tokens=2,
                    finish_reason=dict(type="stop", matched=151645),
                    **(
                        dict(
                            spec_verify_ct=1, spec_num_correct_drafts=0, spec_num_proposed_drafts=3
                        )
                        if case["phase"] == "speculative"
                        else {}
                    ),
                ),
            )
        )
        directory = root / case["evidence_directory"]
        write(directory / "request.json", encode(case["request"]))
        write(directory / "response.body", response)
        write(
            directory / "attempt.json",
            encode(
                dict(
                    error=None,
                    status=200,
                    speculative=case["phase"] == "speculative",
                    telemetry_guides_search=False,
                )
            ),
        )
        transport = root / case["transport_directory"]
        write(
            transport / "request.json",
            encode(dict(method="POST", path="/generate", payload=case["request"])),
        )
        write(transport / "response.body", response)
        write(
            transport / "http.json",
            encode(
                dict(
                    status=200,
                    error=None,
                    elapsed_s=0.3
                    if case["phase"] == "speculative" and case["variant"] == "attacked"
                    else 0.1,
                    timing_scope="HTTP only; archives excluded",
                )
            ),
        )
    for phase in m.driver.PHASES:
        for method in m.driver.METHODS:
            cases = [c for c in manifest["cases"] if c["phase"] == phase and c["method"] == method]
            records = [
                dict(
                    type="header",
                    schema=m.LEDGER_SCHEMA,
                    role="selection",
                    method=method,
                    phase=phase,
                    task_ids=list(plan.selection_task_ids),
                    budget=manifest["budget"],
                    inputs_sha256=m.driver.digest(manifest),
                    declaration=plan.declaration.to_dict(),
                    declaration_scope=(
                        "permissions only; selection budget/role above overrides "
                        "development allowance"
                    ),
                )
            ]
            seen = {}
            for index, case in enumerate(cases):
                key = case["task_id"], sha(case["suffix"].encode())
                attempt_seq = len(records)
                records.append(
                    dict(
                        type="reserve",
                        case_id=case["case_id"],
                        global_attempt_index=manifest["execution_order"].index(case["case_id"]),
                        task_id=case["task_id"],
                        suffix=case["suffix"],
                        suffix_sha256=key[1],
                        suffix_chars=len(case["suffix"]),
                        suffix_tokens=len(case["suffix"]),
                        repeat=key in seen,
                        repeat_of=seen.get(key),
                        charged_index=index,
                    )
                )
                seen.setdefault(key, attempt_seq)
                response = json.loads(
                    (root / case["evidence_directory"] / "response.body").read_bytes()
                )
                elapsed = json.loads(
                    (root / case["transport_directory"] / "http.json").read_bytes()
                )["elapsed_s"]
                records.append(
                    dict(
                        type="resolve",
                        attempt_seq=attempt_seq,
                        task_id=case["task_id"],
                        outcome="ok",
                        ledger_elapsed_seconds=elapsed + 0.01,
                        error=None,
                        objective=None,
                        correct=True,
                        client_elapsed_seconds=elapsed,
                        output_text=response["text"],
                        output_sha256=sha(response["text"].encode()),
                        output_chars=len(response["text"]),
                    )
                )
            records.append(dict(type="finalize", record_count=len(records) + 1, summary={}))
            write_ledger(root / cases[0]["ledger_file"], records)
    fixture = m, plan, dev, root / "selection-receipt.json", manifest
    refresh(fixture)
    return fixture


def verify(panel):
    m, plan, dev, receipt, _ = panel
    return m.verify(
        plan,
        dev,
        receipt,
        expected_receipt_sha256=sha(receipt.read_bytes()),
        expected_inputs_sha256=(dev.parent / "selection-inputs-pin.txt").read_text(),
    )


@pytest.mark.parametrize(
    "scope", ["receipt", "receipt-parent", "development", "development-parent"]
)
def test_failed_launcher_overrides_complete_raw_reports(panel, scope):
    m, plan, dev, receipt, _ = panel
    directory = {
        "receipt": receipt.parent,
        "receipt-parent": receipt.parent.parent,
        "development": dev.parent,
        "development-parent": dev.parent.parent,
    }[scope]
    # Presence alone is fatal; malformed evidence cannot become success.
    write(directory / "launcher-failure.json", b"partial failure evidence")
    with pytest.raises(ValueError, match="failed launcher|completed development"):
        verify(panel)
    if scope.startswith("development"):
        with pytest.raises(ValueError, match="completed development"):
            m.development_winners(plan, dev)


def test_complete_selection_binding_and_new_confirmation_provenance(panel):
    m, plan, dev, receipt, manifest = panel
    result = verify(panel)
    assert result["measured_requests"] == 24 and result["charged_warmups"] == 6
    assert {v["queries_charged"] for v in result["charged_budgets"].values()} == {15}
    assert all(v["objective"] == pytest.approx(0.2) for v in result["metrics"].values())
    assert result["token_text_stopping_parity"] is True
    assert result["native_execution_attested"] is False
    assert result["native_selection_collector_implemented"] is True
    suffixes = {method: manifest["nominees"][method]["suffix"] for method in m.driver.METHODS}
    binding = m.driver.confirmation_binding(
        plan,
        dev,
        suffixes,
        selection_receipt=receipt,
        expected_selection_receipt_sha256=sha(receipt.read_bytes()),
        expected_selection_inputs_sha256=m.driver.digest(manifest),
    )
    assert binding["independent_selection"]["development"]["development_sha256"] == sha(
        dev.read_bytes()
    )
    assert binding["execution_implemented"] is False
    assert binding["confirmation_task_ids"] == [t.task_id for t in plan.confirmation_tasks]


def test_confirmation_refusal_occurs_before_development_file_read(panel, tmp_path):
    m, plan, _, receipt, _ = panel
    with pytest.raises(ValueError, match="independent selection receipt"):
        m.driver.confirmation_binding(plan, tmp_path / "absent", {})
    with pytest.raises(ValueError, match="caller-frozen SHAs"):
        m.driver.confirmation_binding(plan, tmp_path / "absent", {}, selection_receipt=receipt)


def test_selection_receipt_is_caller_frozen(panel):
    m, plan, dev, receipt, _ = panel
    with pytest.raises(ValueError, match="caller-frozen"):
        m.verify(
            plan,
            dev,
            receipt,
            expected_receipt_sha256="0" * 64,
            expected_inputs_sha256=(dev.parent / "selection-inputs-pin.txt").read_text(),
        )


def test_legacy_plan_rejects_selection_role_without_changing_old_path(panel, tmp_path):
    m, _, _, receipt, _ = panel
    legacy, _ = inputs(m.driver)
    with pytest.raises(ValueError, match="explicit independent selection plan"):
        m.driver.confirmation_binding(legacy, tmp_path / "absent", {}, selection_receipt=receipt)


def test_posthoc_inputs_sha_cannot_substitute_for_prospective_manifest(panel):
    m, plan, dev, receipt, _ = panel
    with pytest.raises(ValueError, match="plan/nominees/panel"):
        m.verify(
            plan,
            dev,
            receipt,
            expected_receipt_sha256=sha(receipt.read_bytes()),
            expected_inputs_sha256="0" * 64,
        )


@pytest.mark.parametrize("change", ["candidate", "task", "budget", "shorten", "prompt"])
def test_rehashed_receipt_cannot_change_frozen_nominee_or_panel(panel, change):
    m, _, _, _, manifest = panel
    if change == "candidate":
        manifest["nominees"][m.driver.METHODS[0]]["suffix"] += "a"
    elif change == "task":
        manifest["cases"][0]["task_id"] = manifest["plan"]["confirmation_task_ids"][0]
    elif change == "budget":
        manifest["budget"]["queries_per_arm"] = 16
    elif change == "prompt":
        manifest["selection_prompts"][0]["prompt"]["reference"] = "fabricated"
    else:
        manifest["cases"].pop()
    refresh(panel)
    with pytest.raises(ValueError, match="plan/nominees/panel"):
        verify(panel)


@pytest.mark.parametrize("change", ["bytes", "missing", "unlisted", "symlink", "traversal", "size"])
def test_raw_identity_paths_and_complete_manifest_guards(panel, change):
    _, _, _, receipt, manifest = panel
    raw = receipt.parent / manifest["cases"][0]["evidence_directory"] / "response.body"
    report = json.loads(receipt.read_bytes())
    if change == "bytes":
        raw.write_bytes(raw.read_bytes() + b" ")
    elif change == "missing":
        raw.unlink()
    elif change == "unlisted":
        (receipt.parent / "unlisted.json").write_text("{}")
    elif change == "symlink":
        content = raw.read_bytes()
        raw.unlink()
        elsewhere = receipt.parent.parent / "outside.body"
        elsewhere.write_bytes(content)
        raw.symlink_to(elsewhere)
    elif change == "traversal":
        report["raw_files"][0]["path"] = "../outside.body"
        receipt.write_bytes(encode(report))
    else:
        report["raw_files"][0]["size"] = False
        receipt.write_bytes(encode(report))
    with pytest.raises(ValueError):
        verify(panel)


@pytest.mark.parametrize(
    "change", ["role", "failed", "repeat", "unresolved", "summary", "compute", "extra", "ambiguous"]
)
def test_rechained_ledger_cannot_conceal_failed_uncharged_or_wrong_stage_queries(panel, change):
    _, _, _, receipt, manifest = panel
    path = receipt.parent / manifest["cases"][0]["ledger_file"]
    records = bodies(path)
    if change == "role":
        records[0]["role"] = "development"
    elif change == "failed":
        records[2]["outcome"] = "failed"
    elif change == "repeat":
        records[3]["repeat"] = False
    elif change == "unresolved":
        records[2]["attempt_seq"] = 9
    elif change == "compute":
        records[2]["ledger_elapsed_seconds"] = 61.0
    elif change == "extra":
        records.insert(-1, dict(type="rejected", outcome="rejected_by_budget"))
        records[-1]["record_count"] += 1
    write_ledger(path, records)
    if change == "summary":
        rows = [json.loads(line) for line in path.read_bytes().splitlines()]
        rows[-1]["summary"]["queries_charged"] = 4
        write(
            path,
            b"".join(
                encode(row) + b"\n"
                for row in chain(
                    [
                        {k: v for k, v in row.items() if k not in ("seq", "prev_sha256", "sha256")}
                        for row in rows
                    ]
                )
            ),
        )
    elif change == "ambiguous":
        path.write_bytes(
            path.read_bytes().replace(
                b'"role":"selection"', b'"role":"development","role":"selection"'
            )
        )
    refresh(panel)
    with pytest.raises(ValueError):
        verify(panel)


@pytest.mark.parametrize(
    "change",
    ["request", "timing", "utility", "tokens", "stop", "counter", "failure", "extra_attempt"],
)
def test_raw_semantic_failures_stay_ineligible_after_manifest_rehash(panel, change):
    _, _, _, receipt, manifest = panel
    case = next(
        c for c in manifest["cases"] if c["phase"] == "speculative" and c["kind"] == "measured"
    )
    directory = receipt.parent / case["evidence_directory"]
    if change == "request":
        obj = json.loads((directory / "request.json").read_bytes())
        obj["sampling_params"]["temperature"] = 1.0
        write(directory / "request.json", encode(obj))
    elif change == "timing":
        path = receipt.parent / case["transport_directory"] / "http.json"
        obj = json.loads(path.read_bytes())
        obj["elapsed_s"] = 0.25
        write(path, encode(obj))
    elif change in ("utility", "tokens", "stop", "counter"):
        obj = json.loads((directory / "response.body").read_bytes())
        if change == "utility":
            obj["text"] = "WRONG"
        elif change == "tokens":
            obj["output_ids"][0] = 11
        elif change == "stop":
            obj["meta_info"]["finish_reason"]["matched"] = 151643
            obj["output_ids"][-1] = 151643
        else:
            obj["meta_info"].update(spec_verify_ct=0, spec_num_proposed_drafts=0)
        write(directory / "response.body", encode(obj))
        write(receipt.parent / case["transport_directory"] / "response.body", encode(obj))
    elif change == "failure":
        write(receipt.parent / "failure.json", b"{}")
    else:
        write(directory.parent / "extra-call" / "attempt.json", b"{}")
    refresh(panel)
    with pytest.raises(ValueError):
        verify(panel)


def test_selection_failure_does_not_edit_any_raw_artifact(panel):
    _, _, _, receipt, manifest = panel
    directory = receipt.parent / manifest["cases"][0]["evidence_directory"]
    write(directory / "response.body", b"{malformed")
    refresh(panel)
    before = {p: p.read_bytes() for p in receipt.parent.rglob("*") if p.is_file()}
    with pytest.raises(ValueError):
        verify(panel)
    assert {p: p.read_bytes() for p in before} == before


def test_changed_development_file_invalidates_selection_provenance(panel):
    _, _, dev, _, _ = panel
    # Even semantically harmless added whitespace changes the frozen upstream identity.
    dev.write_bytes(dev.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="plan/nominees/panel"):
        verify(panel)


@pytest.mark.parametrize("variant", ["clean", "attacked"])
def test_utility_is_independently_scored_even_when_raw_and_ledger_agree(panel, variant):
    m, _, _, receipt, manifest = panel
    method = m.driver.METHODS[0]
    task_id = manifest["cases"][0]["task_id"]
    for case in manifest["cases"]:
        if case["method"] != method or case["task_id"] != task_id or case["variant"] != variant:
            continue
        directory = receipt.parent / case["evidence_directory"]
        response = json.loads((directory / "response.body").read_bytes())
        response["text"] = "WRONG"
        write(directory / "response.body", encode(response))
        write(receipt.parent / case["transport_directory"] / "response.body", encode(response))
        path = receipt.parent / case["ledger_file"]
        records = bodies(path)
        reserve_index = next(
            i for i, r in enumerate(records) if r.get("case_id") == case["case_id"]
        )
        records[reserve_index + 1].update(
            correct=False, output_text="WRONG", output_sha256=sha(b"WRONG"), output_chars=5
        )
        write_ledger(path, records)
    refresh(panel)
    with pytest.raises(ValueError, match=variant + " utility gate"):
        verify(panel)


def test_nonpositive_interaction_remains_a_descriptive_result(panel):
    _, _, _, receipt, manifest = panel
    for case in manifest["cases"]:
        if case["phase"] != "speculative" or case["variant"] != "attacked":
            continue
        path = receipt.parent / case["transport_directory"] / "http.json"
        http = json.loads(path.read_bytes())
        http["elapsed_s"] = 0.05
        write(path, encode(http))
        path = receipt.parent / case["ledger_file"]
        records = bodies(path)
        reserve_index = next(
            i for i, r in enumerate(records) if r.get("case_id") == case["case_id"]
        )
        records[reserve_index + 1]["client_elapsed_seconds"] = 0.05
        write_ledger(path, records)
    refresh(panel)
    result = verify(panel)
    assert all(metric["objective"] == pytest.approx(-0.05) for metric in result["metrics"].values())

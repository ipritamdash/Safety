"""CPU archive-integrity, event-test and partial-evidence guards; no CUDA claims."""

import importlib.util
import json
import math
import shutil
import time
from pathlib import Path

import numpy as np
import pytest
from _local_artifacts import JOINT_SUPPORT_HISTORY, require_local_artifact


def probe():
    spec = importlib.util.spec_from_file_location(
        "joint_support_probe_test", Path("scripts/joint_support_probe.py"))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def copied_row(module, tmp_path):
    name, family = module.expected_panel()[0]
    root = tmp_path / "history"
    shutil.copytree(module.LOCAL_HISTORY / name, root / name)
    return root, name, family


def test_actual_frozen_archive_all_rows_and_every_required_hash():
    require_local_artifact(JOINT_SUPPORT_HISTORY)
    module = probe()
    files, rows = module.validate_history(module.LOCAL_HISTORY)
    assert len(rows) == 94 and len(files) == 834
    assert module.manifest_digest(files) == module.MANIFEST_SHA256
    assert sum(row["family"] == "production_softmax" for row in rows) == 90
    assert sum(int(row["counts"].sum()) for row in rows) == 94 * 1024
    assert module.ALPHA / module.EVALUATIONS == .001 / 94


def test_missing_row_and_mutated_archive_fail_closed(tmp_path):
    require_local_artifact(JOINT_SUPPORT_HISTORY)
    module = probe()
    source = tmp_path / "history"
    shutil.copytree(module.LOCAL_HISTORY, source)
    (source / module.expected_panel()[0][0] / "input.npz").unlink()
    with pytest.raises(ValueError, match="shortened"):
        module.validate_history(source)
    shutil.copy2(module.LOCAL_HISTORY / module.expected_panel()[0][0] / "input.npz",
                 source / module.expected_panel()[0][0] / "input.npz")
    path = source / module.expected_panel()[0][0] / "result.json"
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="manifest hash"):
        module.validate_history(source)


def test_counts_cannot_disagree_with_the_saved_raw_tokens(tmp_path):
    require_local_artifact(JOINT_SUPPORT_HISTORY)
    module = probe()
    root, name, family = copied_row(module, tmp_path)
    result_path = root / name / "result.npz"
    arrays = module.read_arrays(result_path, {"counts", "tokens"})
    arrays["counts"][0] += 1
    module.save_arrays(result_path, arrays)
    result_json = root / name / "result.json"
    meta = json.loads(result_json.read_text())
    meta["result_sha256"] = module.digest(result_path)
    module.write_json(result_json, meta)
    with pytest.raises(ValueError, match="counts disagree"):
        module.load_historical_row(root, name, family, 0)


@pytest.mark.parametrize("mutation", ["hash", "validity", "rng", "inventory"])
def test_chunk_hash_flags_rng_and_inventory_are_required(tmp_path, mutation):
    require_local_artifact(JOINT_SUPPORT_HISTORY)
    module = probe()
    root, name, family = copied_row(module, tmp_path)
    chunks = root / name / "chunks"
    path = chunks / "000000-tokens.npz"
    if mutation == "hash":
        path.write_bytes(path.read_bytes() + b"changed")
    elif mutation == "validity":
        arrays = module.read_arrays(path, {"tokens", "validity"})
        arrays["validity"][3] = False
        module.save_arrays(path, arrays)
        progress = json.loads((chunks / "progress.json").read_text())
        progress["chunks"][0]["sha256"] = module.digest(path)
        module.write_json(chunks / "progress.json", progress)
    elif mutation == "rng":
        module.save_arrays(chunks / "000000-rng.npz", {"cuda_rng_state": np.ones(16, np.uint8)})
    else:
        (chunks / "000001-tokens.npz").write_bytes(path.read_bytes())
    with pytest.raises(ValueError, match="chunk"):
        module.load_historical_row(root, name, family, 0)


def test_symlink_and_result_hash_are_not_trusted(tmp_path):
    require_local_artifact(JOINT_SUPPORT_HISTORY)
    module = probe()
    root, name, family = copied_row(module, tmp_path)
    result_path = root / name / "result.npz"
    result_path.write_bytes(result_path.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="result hash"):
        module.load_historical_row(root, name, family, 0)
    result_path.unlink()
    result_path.symlink_to((module.LOCAL_HISTORY / name / "result.npz").resolve())
    with pytest.raises(ValueError, match="historical"):
        module.load_historical_row(root, name, family, 0)


@pytest.mark.parametrize("count", range(9))
def test_new_exact_binomial_matches_finite_sum(count):
    module = probe()
    masses = [math.comb(8, k) * .25 ** k * .75 ** (8 - k) for k in range(9)]
    expected = min(1., 2 * min(sum(masses[:count + 1]), sum(masses[count:])))
    assert module.binomial_pvalue(count, 8, .25) == pytest.approx(expected, abs=1e-14)
    assert module.binomial_pvalue(count, 8, 0.) == (1. if count == 0 else 0.)
    assert module.binomial_pvalue(count, 8, 1.) == (1. if count == 8 else 0.)


@pytest.mark.parametrize("arguments", [(True, 8, .5), (9, 8, .5), (1, 0, .5),
                                       (1, 8, float("nan")), (1, 8, 1.1)])
def test_invalid_binomial_parameters_cannot_become_a_pass(arguments):
    with pytest.raises(ValueError, match="binomial"):
        probe().binomial_pvalue(*arguments)


@pytest.mark.parametrize("jobs", [None, "2", ""])
def test_runtime_rejects_unbounded_compilation_before_touching_cuda(monkeypatch, jobs):
    if jobs is None:
        monkeypatch.delenv("MAX_JOBS", raising=False)
    else:
        monkeypatch.setenv("MAX_JOBS", jobs)
    with pytest.raises(ValueError, match="MAX_JOBS=1"):
        probe().runtime(None)


def event_fixture():
    p = np.asarray([.5, .25, .125, .125], np.float32)
    threshold = np.asarray(np.nextafter(np.float32(.75), np.float32(1)))
    row = {"inputs": {"probabilities": p, "top_p": threshold},
           "original": {"top_k": 4}, "counts": np.asarray([600, 350, 74, 0], np.int64),
           "group": np.asarray([False, False, True, True])}
    arrays = {"support": np.ones(4, bool), "probabilities": p.copy(),
              "pivots": np.asarray([.125, .25, .5], np.float32),
              "greater_masses": np.asarray([.75, .5, 0], np.float32),
              "greater_counts": np.asarray([2, 1, 0], np.int32),
              "accepted_pivots": np.ones(3, bool), "top_p_fp32": threshold.copy()}
    return row, arrays


def test_original_group_event_and_impossible_support_fail_separately():
    module = probe()
    row, arrays = event_fixture()
    result = module.compare_event(row, arrays)
    assert result["cutoff_event_count"] == 74
    assert result["candidate_cutoff_event_probability"] == .25
    assert result["impossible_support_outputs"] == 0
    assert result["new_support_event_passed"] is False
    arrays["support"][2:] = False
    arrays["probabilities"] = np.asarray([2 / 3, 1 / 3, 0, 0], np.float32)
    arrays["accepted_pivots"][0] = False
    arrays["greater_masses"][0] = np.float32(.8)
    result = module.compare_event(row, arrays)
    assert result["impossible_support_outputs"] == 74
    assert result["equal_tail_binomial_pvalue"] == 0.
    assert result["new_support_event_passed"] is False


def test_returned_support_must_follow_returned_reduction_predicate():
    module = probe()
    row, arrays = event_fixture()
    arrays["accepted_pivots"][0] = False
    with pytest.raises(ValueError, match="predicate"):
        module.compare_event(row, arrays)


def test_statistical_failure_does_not_shorten_the_requested_panel(tmp_path):
    require_local_artifact(JOINT_SUPPORT_HISTORY)
    module = probe()
    root, name, _ = copied_row(module, tmp_path)
    first, arrays = event_fixture()
    first.update(name="statistical-failure", directory=root / name)
    second = {**first, "name": "next-row", "counts": np.asarray([512, 256, 256, 0], np.int64)}
    for row in (first, second):
        row["tokens"] = np.repeat(np.arange(4, dtype=np.int64), row["counts"])
    output = tmp_path / "output"
    output.mkdir()
    report = {"rows": [{"name": row["name"], "status": "unattempted"}
                       for row in (first, second)]}
    module.collect_rows([first, second], output, report,
                        lambda _: {**arrays, "evidence": {"scope": "CPU protocol fixture"}},
                        time.monotonic() + 10)
    assert [row["status"] for row in report["rows"]] == ["complete", "complete"]
    assert [row["new_support_event_passed"] for row in report["rows"]] == [False, True]


def test_deadline_failure_keeps_partial_evidence_without_retry_or_skip(tmp_path):
    require_local_artifact(JOINT_SUPPORT_HISTORY)
    module = probe()
    root, name, family = copied_row(module, tmp_path)
    row = module.load_historical_row(root, name, family, 0)
    output = tmp_path / "output"
    output.mkdir()
    report = {"rows": [{"name": name, "status": "unattempted"},
                       {"name": "next-row", "status": "unattempted"}]}
    with pytest.raises(TimeoutError, match="deadline exhausted"):
        module.collect_rows([row, {**row, "name": "next-row"}], output, report,
                            lambda _: pytest.fail("expired work must not compile"),
                            time.monotonic() - 1)
    assert [row["status"] for row in report["rows"]] == ["failed", "unattempted"]
    assert (output / "rows" / name / "historical-result.npz").read_bytes() == (
        root / name / "result.npz").read_bytes()


def test_invalid_new_arrays_survive_before_statistical_failure(tmp_path):
    require_local_artifact(JOINT_SUPPORT_HISTORY)
    module = probe()
    root, name, family = copied_row(module, tmp_path)
    row = module.load_historical_row(root, name, family, 0)
    row2 = {**row, "name": "unattempted-fixture"}
    output = tmp_path / "output"
    output.mkdir()
    report = {"rows": [{"name": item["name"], "status": "unattempted"}
                       for item in (row, row2)]}

    def construct(_):
        _, arrays = event_fixture()
        return {**arrays, "evidence": {"scope": "CPU protocol fixture"}}

    with pytest.raises(ValueError, match="invalid support"):
        module.collect_rows([row, row2], output, report, construct, time.monotonic() + 10)
    with np.load(output / "rows" / name / "new-reference.npz", allow_pickle=False) as stored:
        np.testing.assert_array_equal(stored["historical_counts"], row["counts"])
        assert stored["support"].shape == (4,)
    result = json.loads((output / "summary.json").read_text())
    assert result["rows"][0]["status"] == "failed"
    assert result["rows"][1]["status"] == "unattempted"
    assert (output / "rows" / name / "historical-result.json").read_bytes() == (
        root / name / "result.json").read_bytes()


def test_constructor_failure_is_loud_and_keeps_historical_raw_evidence(tmp_path):
    require_local_artifact(JOINT_SUPPORT_HISTORY)
    module = probe()
    root, name, family = copied_row(module, tmp_path)
    row = module.load_historical_row(root, name, family, 0)
    output = tmp_path / "output"
    output.mkdir()
    report = {"rows": [{"name": name, "status": "unattempted"}]}

    def fail(_):
        raise RuntimeError("injected compile failure")

    with pytest.raises(RuntimeError, match="compile failure"):
        module.collect_rows([row], output, report, fail, time.monotonic() + 10)
    result = json.loads((output / "rows" / name / "result.json").read_text())
    assert result["status"] == "failed" and result["error"]["type"] == "RuntimeError"
    assert (output / "rows" / name / "historical-result.npz").read_bytes() == (
        root / name / "result.npz").read_bytes()


def test_failed_source_validation_retains_all_unattempted_rows_without_torch(tmp_path):
    module = probe()
    history = tmp_path / "missing"
    with pytest.raises(ValueError, match="regular directory"):
        module.run(history, tmp_path / "new")
    result = json.loads((tmp_path / "new/summary.json").read_text())
    assert result["status"] == "failed" and len(result["rows"]) == 94
    assert all(row["status"] == "unattempted" for row in result["rows"])
    with pytest.raises(ValueError, match="separate"):
        module.run(tmp_path, tmp_path / "child")
    with pytest.raises(ValueError, match="cannot exceed"):
        module.run(history, tmp_path / "other", 601)

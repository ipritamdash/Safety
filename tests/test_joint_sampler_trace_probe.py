"""CPU trace protocol/evidence guards, without CUDA parity or law claims."""

import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import pytest
from _local_artifacts import JOINT_SUPPORT_HISTORY, require_local_artifact


def probe():
    spec = importlib.util.spec_from_file_location(
        "joint_trace_probe_test", Path("scripts/joint_sampler_trace_probe.py")
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_source_identity_requires_reviewed_conversion_flags():
    module = probe()
    from specdec_robustness.joint_support_reference import CUDA_FLAGS

    assert list(CUDA_FLAGS) == module.EXPECTED_CUDA_FLAGS
    case = case_fixture(module)
    evidence = {
        "version": "0.6.18",
        "sampling_sha256": module.history_protocol.SAMPLING_SHA256,
        "sampling_wrapper_sha256": module.WRAPPER_SHA256,
        "cuda_source_sha256": module.TRACE_SHA256,
        "trace_source_sha256": module.TRACE_SHA256,
        "extra_cuda_cflags": module.EXPECTED_CUDA_FLAGS.copy(),
        "seed": case["seed"], "offset": case["offset"],
        "capacity": module.CAPACITY, "batch_size": case["batch_size"],
        "compiled_versions": {"cub_version": 300001},
    }
    module.check_source_evidence({"evidence": evidence}, case)
    evidence["extra_cuda_cflags"] = ["-O3", "--use_fast_math"]
    with pytest.raises(ValueError, match="identity differs"):
        module.check_source_evidence({"evidence": evidence}, case)


def case_fixture(module, probabilities=None):
    return {
        "id": "cpu-fixture",
        "name": "cpu-fixture",
        "historical": False,
        "probabilities": np.asarray(
            [0.5, 0.25, 0.125, 0.125] if probabilities is None else probabilities, np.float32
        ),
        "top_k": 4,
        "top_p": float(np.float32(0.9)),
        "seed": 20261008,
        "offset": 0,
        "capacity": 128,
        "batch_size": 1,
    }


def trace_row(
    module, case, *, i=0, sample=0, state=(1.0, 0.0, 1.0), branch=1, after=None, fallback=False
):
    p = case["probabilities"]
    pivot0 = p[sample]
    pivot1 = np.float32(np.float32(pivot0 + np.float32(state[2])) * np.float32(0.5))
    masses = [np.float32(p[p > pivot].sum()) for pivot in (pivot0, pivot1)]
    counts = [int((p > pivot).sum()) for pivot in (pivot0, pivot1)]
    predicates = [
        count < case["top_k"] and mass < case["top_p"]
        for mass, count in zip(masses, counts, strict=True)
    ]
    if after is None:
        after = (
            state
            if branch == 1
            else (masses[0], pivot0, pivot1)
            if branch == 2
            else (masses[1], pivot1, state[2])
        )
    return np.asarray(
        [
            i,
            0,
            case["top_k"],
            module.bits(case["top_p"]),
            *[module.bits(x) for x in state],
            module.bits(np.float32(state[0]) / np.float32(2)),
            module.bits(np.float32(p[p > state[1]].sum())),
            p.size if fallback else sample,
            sample if fallback else p.size - 1,
            int(fallback),
            sample,
            module.bits(pivot0),
            module.bits(pivot1),
            module.bits(masses[0]),
            counts[0],
            module.bits(masses[1]),
            counts[1],
            int(predicates[0]),
            int(predicates[1]),
            branch,
            *[module.bits(x) for x in after],
            1,
        ],
        np.int64,
    )


def result_fixture(module, case, rows=None, token=0, valid=True, terminal=1):
    trace = np.full((1, 128, 26), -1, np.int64)
    rows = [trace_row(module, case)] if rows is None else rows
    trace[0, : len(rows)] = rows
    result = {
        prefix + suffix: np.asarray(
            [token if suffix == "_tokens" else valid], np.int32 if suffix == "_tokens" else np.bool_
        )
        for prefix in ("native", "copy", "traced")
        for suffix in ("_tokens", "_valid")
    }
    result.update(
        trace=trace,
        summary=np.asarray([[len(rows), 0, terminal]], np.int64),
        trace_fields=list(module.FIELDS),
        summary_fields=module.SUMMARY_FIELDS,
        terminal_reasons=module.TERMINAL_REASONS,
        parity=True,
        input_unchanged=True,
        rng_unchanged=True,
        overflow=False,
        passed=True,
        evidence={"scope": "CPU fixture, no CUDA evidence"},
    )
    return result


def cpu_reducer(case, pivots):
    p = case["probabilities"]
    return (
        np.asarray([p[p > pivot].sum() for pivot in pivots], np.float32),
        np.asarray([(p > pivot).sum() for pivot in pivots], np.int32),
    )


def test_actual_archive_and_full_finite_manifest_are_frozen_before_launch():
    require_local_artifact(JOINT_SUPPORT_HISTORY)
    module = probe()
    files, rows = module.history_protocol.validate_history(module.history_protocol.LOCAL_HISTORY)
    cases = module.frozen_cases(rows)
    manifest = module.finite_manifest(cases)
    assert len(files) == 834 and len(rows) == 94 and len(cases) == 412
    assert module.canonical_hash(manifest) == module.CASE_MANIFEST_SHA256
    assert len({c["id"] for c in cases}) == 412
    assert [case["id"] for case in cases] == module.expected_case_ids()
    assert sum(c["batch_size"] for c in cases) == 1854
    assert sum(c["historical"] for c in cases) == 94 * 4
    assert {(c["batch_size"], c["offset"]) for c in cases} == {(1, 0), (1, 17), (8, 0), (8, 17)}
    assert all(c["seed"] == 20261008 + c["base_index"] and c["capacity"] == 128 for c in cases)
    assert all(not c["probabilities"].flags.writeable for c in cases)
    assert all("probability_bits" in c for c in manifest if not c["historical"])
    with pytest.raises(ValueError, match="complete ordered"):
        module.frozen_cases(rows[:-1])


def test_synthetic_rows_preserve_literal_mass_and_permutation():
    rows = probe().synthetic_rows()
    assert len(rows) == 9
    for group in range(3):
        original = rows[group * 3]["probabilities"]
        assert original.sum(dtype=np.float64) == 1.0
        for row in rows[group * 3 : group * 3 + 3]:
            np.testing.assert_array_equal(row["probabilities"], original[row["permutation"]])


def test_input_immutability_checks_bytes_including_signed_zero():
    module = probe()
    before = np.asarray([0.0, 0.5], np.float32)
    after = before.copy()
    assert module.immutable_bytes(before, after)
    after[0] = np.float32(-0.0)
    assert np.array_equal(before, after) and not module.immutable_bytes(before, after)


def test_snapshot_failure_cannot_be_erased_by_a_later_restore():
    module = probe()
    failed = {"observer_input_unchanged": False, "observer_rng_unchanged": False}
    restored = {"observer_input_unchanged": True, "observer_rng_unchanged": True}
    assert module.accumulate_observer(failed, restored) == failed
    with pytest.raises(ValueError, match="explicit booleans"):
        module.accumulate_observer(restored, {**restored, "observer_rng_unchanged": "false"})


@pytest.mark.parametrize("mutation", ["device", "dtype", "shape", "contiguous"])
def test_returned_tensor_contract_checks_actual_device_and_layout(mutation):
    module = probe()
    case = case_fixture(module)
    contract = {}
    for key in module.ARRAY_KEYS:
        shape = [1, 128, 26] if key == "trace" else [1, 3] if key == "summary" else [1]
        dtype = (
            "torch.int64"
            if key in ("trace", "summary")
            else "torch.bool"
            if key.endswith("_valid")
            else "torch.int32"
        )
        contract[key] = {
            "device": "cuda:0",
            "is_cuda": True,
            "contiguous": True,
            "shape": shape,
            "dtype": dtype,
        }
    module.validate_tensor_contract(contract, case, "cuda:0")
    contract["trace"][mutation] = {
        "device": "cuda:1",
        "dtype": "torch.int32",
        "shape": [1, 127, 26],
        "contiguous": False,
    }[mutation]
    with pytest.raises(ValueError, match="contract differs"):
        module.validate_tensor_contract(contract, case, "cuda:0")


@pytest.mark.parametrize("branch", [1, 2, 3])
def test_branch_state_and_terminal_checks_cover_all_native_branches(branch):
    module = probe()
    case = case_fixture(module, [0.8, 0.1, 0.05, 0.05] if branch == 3 else None)
    if branch == 1:
        result = result_fixture(module, case)
    else:
        case["top_p"] = float(np.float32(0.5))
        first = trace_row(module, case, sample=2, branch=branch)
        state = tuple(module.number(int(value)) for value in first[22:25])
        second = trace_row(module, case, i=1, sample=0, state=state)
        result = result_fixture(module, case, [first, second])
    inspected = module.inspect_trace(case, result, module.arrays_from(result))
    assert inspected["branch_consistent"] and inspected["three_way_parity"]
    assert not inspected["unsupported_pivot_locations"]


def test_fallback_sample_and_terminal_token_are_independently_checked():
    module = probe()
    case = case_fixture(module)
    result = result_fixture(
        module, case, [trace_row(module, case, sample=3, fallback=True)], token=3
    )
    assert module.inspect_trace(case, result, module.arrays_from(result))["branch_consistent"]
    result["trace"][0, 0, 12] = 2
    assert not module.inspect_trace(case, result, module.arrays_from(result))["branch_consistent"]


@pytest.mark.parametrize("mutation", ["shape", "dtype", "padding", "p_bits", "nan", "absent"])
def test_malformed_trace_schema_is_fatal(mutation):
    module = probe()
    case = case_fixture(module)
    result = result_fixture(module, case)
    if mutation == "shape":
        result["summary"] = result["summary"][:, :2]
    elif mutation == "dtype":
        result["native_tokens"] = result["native_tokens"].astype(np.int64)
    elif mutation == "padding":
        result["trace"][0, 5, 0] = 5
    elif mutation == "p_bits":
        result["trace"][0, 0, 3] = module.bits(0.8)
    elif mutation == "nan":
        result["trace"][0, 0, 13] = module.bits(float("nan"))
    else:
        result["trace"][0, 0, 25] = -1
    with pytest.raises(ValueError, match="schema|sentinel|invalid|nonfinite"):
        module.inspect_trace(case, result, module.arrays_from(result))


def test_overflow_is_a_numeric_failure_with_explicit_incomplete_coverage(tmp_path):
    module = probe()
    case = case_fixture(module)
    result = result_fixture(module, case)
    result["trace"][0] = np.asarray([trace_row(module, case, i=i) for i in range(128)])
    result["summary"][0] = [129, 1, 1]
    result.update(overflow=True, passed=False)
    inspected = module.inspect_trace(case, result, module.arrays_from(result))
    assert inspected["overflow"] is True
    comparison = module.compare_reductions(
        case, inspected, tmp_path, cpu_reducer, time.monotonic() + 10
    )
    assert comparison["support_coverage_complete"] is False
    assert comparison["support_reduction_passed"] is False


@pytest.mark.parametrize("absent", [False, True])
def test_zero_or_absent_pivots_never_receive_a_fake_support_pass(tmp_path, absent):
    module = probe()
    case = case_fixture(module, [0.0, 0.0, 0.0, 0.0])
    if absent:
        row = np.full(26, -1, np.int64)
        row[:12] = [
            0,
            0,
            4,
            module.bits(case["top_p"]),
            module.bits(1.0),
            module.bits(0.0),
            module.bits(1.0),
            module.bits(0.5),
            module.bits(0.0),
            4,
            -1,
            1,
        ]
        row[25] = 0
        result = result_fixture(module, case, [row], valid=False, terminal=3)
    else:
        result = result_fixture(module, case)
    inspected = module.inspect_trace(case, result, module.arrays_from(result))
    assert inspected["branch_consistent"]
    compared = module.compare_reductions(
        case, inspected, tmp_path, cpu_reducer, time.monotonic() + 10
    )
    assert compared["unsupported_pivot_count"] == 1
    assert compared["support_reduction_passed"] is False


def test_positive_pivot_mass_and_count_comparisons_are_bitwise(tmp_path):
    module = probe()
    case = case_fixture(module)
    result = result_fixture(module, case)
    inspected = module.inspect_trace(case, result, module.arrays_from(result))

    def mismatched(c, pivots):
        masses, counts = cpu_reducer(c, pivots)
        masses[0] = np.nextafter(masses[0], np.float32(1))
        counts[-1] += 1
        return masses, counts

    compared = module.compare_reductions(
        case, inspected, tmp_path, mismatched, time.monotonic() + 10
    )
    assert compared["positive_pivot_comparisons"] == 2
    assert compared["reduction_mismatches"] == 2 and not compared["support_reduction_passed"]
    with np.load(tmp_path / "support-comparisons.npz", allow_pickle=False) as stored:
        assert stored["mismatch"].all()


def test_bad_reducer_arrays_are_saved_before_schema_rejection(tmp_path):
    module = probe()
    case = case_fixture(module)
    result = result_fixture(module, case)
    inspected = module.inspect_trace(case, result, module.arrays_from(result))
    with pytest.raises(ValueError, match="support reducer"):
        module.compare_reductions(
            case,
            inspected,
            tmp_path,
            lambda *_: (np.zeros(2, np.float64), np.zeros(2, np.int32)),
            time.monotonic() + 10,
        )
    with np.load(tmp_path / "support-chunk-000.npz", allow_pickle=False) as stored:
        assert stored["masses"].dtype == np.float64


def test_actual_positive_pivots_are_chunked_without_exceeding_reference_capacity(tmp_path):
    module = probe()
    case = case_fixture(module, np.arange(1, 131, dtype=np.float32) / np.float32(8515))
    pivots = case["probabilities"].copy()
    masses, counts = cpu_reducer(case, pivots)
    locations = [
        (0, i // 2, i % 2, module.bits(pivot), module.bits(mass), int(count))
        for i, (pivot, mass, count) in enumerate(zip(pivots, masses, counts, strict=True))
    ]
    inspected = {
        "positive_pivot_locations": locations,
        "unsupported_pivot_locations": [],
        "overflow": False,
    }
    calls = []

    def reducer(c, values):
        calls.append(values.size)
        return cpu_reducer(c, values)

    compared = module.compare_reductions(case, inspected, tmp_path, reducer, time.monotonic() + 10)
    assert calls == [64, 64, 2]
    assert compared["positive_pivot_comparisons"] == 130 and compared["support_reduction_passed"]


def collect_fixture(module, tmp_path, failure):
    first = case_fixture(module)
    second = {**first, "id": "next-case"}
    report = {"cases": [{"id": case["id"], "status": "unattempted"} for case in (first, second)]}

    def paired(case, directory):
        module.write_json(
            directory / "observer.json",
            {"observer_input_unchanged": True, "observer_rng_unchanged": True},
        )
        result = result_fixture(module, case)
        if case["id"] == first["id"]:
            if failure == "numeric":
                result["copy_tokens"][0] = 1
                result.update(parity=False, passed=False)
            elif failure == "schema":
                result["trace_fields"] = []
            elif failure == "build":
                raise RuntimeError("injected compiler failure, exact stderr retained")
            elif failure == "version":
                module.save_arrays(directory / "raw-trace.npz", module.arrays_from(result))
                module.write_json(directory / "raw-metadata.json", module.raw_metadata(result))
                module.check_source_evidence(result, case)
        return result

    return [first, second], report, paired


def test_numeric_parity_failure_does_not_shorten_the_panel(tmp_path):
    module = probe()
    cases, report, paired = collect_fixture(module, tmp_path, "numeric")
    module.collect_cases(cases, tmp_path, report, paired, cpu_reducer, time.monotonic() + 10)
    assert [c["status"] for c in report["cases"]] == ["complete", "complete"]
    assert [c["case_passed"] for c in report["cases"]] == [False, True]


@pytest.mark.parametrize("failure", ["schema", "build", "version", "timeout"])
def test_protocol_failures_are_loud_and_keep_partial_raw_evidence(tmp_path, failure):
    module = probe()
    cases, report, paired = collect_fixture(module, tmp_path, failure)
    deadline = time.monotonic() - 1 if failure == "timeout" else time.monotonic() + 10
    error_type = (
        RuntimeError if failure == "build" else TimeoutError if failure == "timeout" else ValueError
    )
    with pytest.raises(error_type):
        module.collect_cases(cases, tmp_path, report, paired, cpu_reducer, deadline)
    assert [c["status"] for c in report["cases"]] == ["failed", "unattempted"]
    directory = tmp_path / "cases" / cases[0]["id"]
    assert (directory / "input.npz").is_file()
    if failure in ("schema", "version"):
        with np.load(directory / "raw-trace.npz", allow_pickle=False) as stored:
            assert stored["trace"].shape == (1, 128, 26)
        assert (directory / "raw-metadata.json").is_file()
    assert error_type.__name__ in (directory / "build-and-call.log").read_text()
    assert json.loads((tmp_path / "summary.json").read_text())["cases"][0]["status"] == "failed"


def test_missing_history_and_bad_deadline_never_import_cuda(tmp_path):
    module = probe()
    with pytest.raises(ValueError, match="regular directory"):
        module.run(tmp_path / "missing", tmp_path / "output")
    failed = json.loads((tmp_path / "output/summary.json").read_text())
    assert failed["status"] == "failed" and len(failed["cases"]) == 412
    assert all(case["status"] == "unattempted" for case in failed["cases"])
    with pytest.raises(ValueError, match="cannot exceed"):
        module.run(tmp_path / "missing", tmp_path / "other", 601)
    with pytest.raises(ValueError, match="separate"):
        module.run(tmp_path, tmp_path / "child")

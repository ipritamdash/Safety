"""Exact CPU chain-law enumeration and guarded candidate wiring.

The tensor shim tests indexing, metadata, immutability and native-call routing;
it is not a replacement for the separate actual-kernel component probe.
"""

import ast
import itertools
import json
import sys
from collections import defaultdict
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from specdec_robustness import dflash_native_verifier as native

PINNED = Path("tests/fixtures/dflash_capture_source/dflash_utils.py.txt")
RUNTIME = native.NativeRuntime(
    sampling_backend="flashinfer",
    tensor_parallel_size=1,
    cuda_graph_enabled=False,
    overlap_enabled=False,
    selector_enabled=False,
    simulated_acceptance=False,
    deterministic_inference=False,
    rl_on_policy_target=None,
    scope="component",
)


@pytest.fixture
def source():
    return PINNED.read_bytes()


@pytest.fixture(autouse=True)
def isolated_configuration(monkeypatch):
    monkeypatch.setattr(native, "_runtime_audit", None)
    monkeypatch.setattr(native, "_observer", None)


def test_exact_exhaustive_chain_law_including_zero_unit_and_anchor():
    # Enumerate native draw tuples, independently aggregate their product mass,
    # and compare with the closed target-prefix partition. Fractions are exact.
    probabilities = (Fraction(0), Fraction(1, 3), Fraction(1, 2), Fraction(1))
    for levels in (1, 2, 3):
        for p_zero in itertools.product(probabilities, repeat=levels):
            rows = [(p, 1 - p) for p in p_zero]
            for candidates in itertools.product((0, 1), repeat=levels):
                observed = defaultdict(Fraction)
                for draws in itertools.product((0, 1), repeat=levels):
                    mass = Fraction(1)
                    for row, token in enumerate(draws):
                        mass *= rows[row][token]
                    visited = []

                    def draw(row, visited=visited, draws=draws):
                        visited.append(row)
                        return draws[row]

                    outcome = native.sequential_native_chain(candidates, draw)
                    assert visited == list(range(outcome[0] + 1))
                    observed[outcome] += mass
                expected = defaultdict(Fraction)
                prefix_mass = Fraction(1)
                for row in range(levels):
                    for token in (0, 1):
                        if row == levels - 1 or token != candidates[row + 1]:
                            expected[row, token] = prefix_mass * rows[row][token]
                    if row + 1 < levels:
                        prefix_mass *= rows[row][candidates[row + 1]]
                assert sum(observed.values()) == 1
                assert {k: v for k, v in observed.items() if v} == {
                    k: v for k, v in expected.items() if v
                }


@pytest.mark.parametrize(
    "candidates,draws,expected",
    [
        ([9], [4], (0, 4)),
        ([9, 1, 2], [7], (0, 7)),
        ([9, 1, 2], [1, 7], (1, 7)),
        ([9, 1, 2], [1, 2, 7], (2, 7)),
    ],
)
def test_chain_visits_exact_prefix_and_final_bonus(candidates, draws, expected):
    visits = []

    def draw(row):
        visits.append(row)
        return draws[row]

    assert native.sequential_native_chain(candidates, draw) == expected
    assert visits == list(range(len(draws)))


@pytest.mark.parametrize("candidates", [[], [-1], [True], [1.5]])
def test_chain_rejects_bad_ids_before_drawing(candidates):
    with pytest.raises(ValueError, match="candidate"):
        native.sequential_native_chain(candidates, lambda _: pytest.fail("unexpected draw"))


def test_rewrite_changes_only_sampling_helper_and_preserves_builder(source):
    result = native.rewrite_native_verifier(source)
    assert native.git_blob(result) == native.CANDIDATE_BLOB
    before, after = ast.parse(source), ast.parse(result)
    for tree in (before, after):
        tree.body = [
            node
            for node in tree.body
            if not isinstance(node, ast.FunctionDef)
            or node.name != "compute_dflash_sampling_correct_drafts_and_bonus"
        ]
    assert ast.dump(before) == ast.dump(after)
    with pytest.raises(ValueError, match="already modified"):
        native.rewrite_native_verifier(result)


def test_declared_candidate_hash_and_source_guards(source, monkeypatch):
    with pytest.raises(ValueError, match="different"):
        native.rewrite_native_verifier(source + b"\n")
    monkeypatch.setattr(native, "CANDIDATE_BLOB", "0" * 40)
    with pytest.raises(ValueError, match="declared hash"):
        native.rewrite_native_verifier(source)


def test_archive_before_write_and_no_old_candidate_scope(source, tmp_path, monkeypatch):
    path = tmp_path / native.RELATIVE
    path.parent.mkdir(parents=True)
    path.write_bytes(source)
    evidence = tmp_path / "evidence"
    original_write = Path.write_bytes

    def checked_write(target, data):
        if target == path:
            assert (evidence / "original.py").read_bytes() == source
            assert (evidence / "candidate.py").read_bytes() == data
            assert (evidence / "implementation.py").exists()
            assert (evidence / "patch.json").exists()
        return original_write(target, data)

    monkeypatch.setattr(Path, "write_bytes", checked_write)
    record = native.apply_dflash_native_verifier(evidence, package_root=tmp_path)
    assert record == json.loads((evidence / "patch.json").read_text())
    assert record["patched_blob"] == native.CANDIDATE_BLOB
    assert not record["target_decode_source_changed"]
    assert not record["full_model_validated"]
    assert not record["stopping_validated"]
    assert not record["state_validated"]
    assert record["runtime_auditor_required"]
    with pytest.raises(ValueError, match="already modified"):
        native.apply_dflash_native_verifier(tmp_path / "again", package_root=tmp_path)


def test_patch_refuses_imported_module_and_existing_evidence(source, tmp_path, monkeypatch):
    path = tmp_path / native.RELATIVE
    path.parent.mkdir(parents=True)
    path.write_bytes(source)
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    with pytest.raises(FileExistsError):
        native.apply_dflash_native_verifier(evidence, package_root=tmp_path)
    assert path.read_bytes() == source
    monkeypatch.setitem(sys.modules, native.MODULE, object())
    with pytest.raises(ValueError, match="precede importing"):
        native.apply_dflash_native_verifier(tmp_path / "new", package_root=tmp_path)
    assert not (tmp_path / "new").exists()


@pytest.mark.parametrize(
    "change",
    [
        {"sampling_backend": "pytorch"},
        {"tensor_parallel_size": 2},
        {"tensor_parallel_size": True},
        {"cuda_graph_enabled": True},
        {"overlap_enabled": True},
        {"selector_enabled": True},
        {"simulated_acceptance": True},
        {"deterministic_inference": True},
        {"rl_on_policy_target": "test"},
        {"scope": "unspecified"},
    ],
)
def test_unsupported_runtime_facts_fail(change):
    with pytest.raises(ValueError):
        native.configure_native_runtime(lambda: replace(RUNTIME, **change))


def test_configuration_is_once_and_runtime_must_remain_supported():
    state = [RUNTIME]
    native.configure_native_runtime(lambda: state[0])
    with pytest.raises(ValueError, match="already configured"):
        native.configure_native_runtime(lambda: RUNTIME)
    state[0] = replace(RUNTIME, selector_enabled=True)
    with pytest.raises(ValueError, match="selector_enabled"):
        native.verify_native_chain(candidates=None, next_token_logits=None, sampling_info=None)


def test_dependency_identity_is_exact():
    fields = dict(
        sampler_blob=native.SAMPLER_BLOB,
        flashinfer_python_sha256=native.FLASHINFER_PY_SHA256,
        flashinfer_cuda_sha256=native.FLASHINFER_CUDA_SHA256,
    )
    native.validate_dependency_identity(native.EXPECTED_PACKAGES, **fields)
    for name in native.EXPECTED_PACKAGES:
        with pytest.raises(ValueError, match="versions"):
            native.validate_dependency_identity(
                {**native.EXPECTED_PACKAGES, name: "other"}, **fields
            )
    for name in fields:
        with pytest.raises(ValueError, match="source identity"):
            native.validate_dependency_identity(
                native.EXPECTED_PACKAGES, **{**fields, name: "other"}
            )


class Tensor:
    """Minimal CPU tensor shim; no native algorithm is approximated here."""

    def __init__(self, data, dtype=None, device="cuda:0"):
        self.array = np.array(data, dtype=dtype)
        self.device = device

    @property
    def shape(self):
        return self.array.shape

    @property
    def ndim(self):
        return self.array.ndim

    @property
    def dtype(self):
        return self.array.dtype

    @property
    def is_cuda(self):
        return self.device == "cuda:0"

    def is_contiguous(self):
        return self.array.flags.c_contiguous

    def contiguous(self):
        return self

    def clone(self):
        return Tensor(self.array.copy(), device=self.device)

    def div_(self, other):
        self.array /= other.array
        return self

    def item(self):
        return self.array.item()

    def tolist(self):
        return self.array.tolist()

    def all(self):
        return Tensor(self.array.all())

    def any(self):
        return Tensor(self.array.any())

    def sum(self):
        return Tensor(self.array.sum())

    def __lt__(self, other):
        return Tensor(self.array < other)

    def __getitem__(self, key):
        return Tensor(self.array[key], device=self.device)

    def __setitem__(self, key, value):
        self.array[key] = value.array


def softmax(value, dim):
    x = np.exp(value.array - value.array.max(axis=dim, keepdims=True))
    return Tensor(x / x.sum(axis=dim, keepdims=True))


TORCH = SimpleNamespace(
    float32=np.dtype("float32"),
    int32=np.dtype("int32"),
    int64=np.dtype("int64"),
    bool=np.dtype("bool"),
    tensor=Tensor,
    softmax=softmax,
    isfinite=lambda value: Tensor(np.isfinite(value.array)),
    cuda=SimpleNamespace(get_rng_state=lambda device: Tensor([17], dtype=np.uint8)),
)


def info(*, filtered=True):
    return SimpleNamespace(
        is_all_greedy=False,
        is_any_greedy=False,
        need_min_p_sampling=False,
        has_custom_logit_processor=False,
        vocab_size=4,
        need_top_k_sampling=filtered,
        need_top_p_sampling=filtered,
        temperatures=Tensor([[0.7]], dtype=np.float32),
        top_ks=Tensor([2 if filtered else native.TOP_K_ALL], dtype=np.int32),
        top_ps=Tensor([0.9 if filtered else 1.0], dtype=np.float32),
        min_ps=Tensor([0.0], dtype=np.float32),
    )


@pytest.fixture
def wiring(monkeypatch):
    records, calls, draws, flags = [], [], [1, 2, 3], [True, True, True]

    def filtered(p, ks, ps, **kwargs):
        calls.append(("filtered", p.array.copy(), ks.array.copy(), ps.array.copy(), kwargs))
        return Tensor([draws.pop(0)], dtype=np.int32), Tensor([flags.pop(0)], dtype=np.bool_)

    def unfiltered(p, **kwargs):
        calls.append(("unfiltered", p.array.copy(), kwargs))
        return Tensor([draws.pop(0)], dtype=np.int32)

    sampler = SimpleNamespace(
        top_k_top_p_sampling_from_probs=filtered, sampling_from_probs_torch=unfiltered
    )
    monkeypatch.setattr(native, "_load_dependencies", lambda: (TORCH, sampler))
    native.configure_native_runtime(lambda: RUNTIME, observer=lambda s, p: records.append((s, p)))
    arguments = dict(
        candidates=Tensor([[0, 1, 2]], dtype=np.int64),
        next_token_logits=Tensor(
            [[1.0, 2.0, 3.0, 4.0], [4.0, 3.0, 2.0, 1.0], [1.0, 4.0, 2.0, 3.0]], dtype=np.float32
        ),
        sampling_info=info(),
    )
    return arguments, records, calls, draws, flags


@pytest.mark.parametrize("filtered", [False, True])
@pytest.mark.parametrize("draws,expected", [([3], (0, 3)), ([1, 0], (1, 0)), ([1, 2, 3], (2, 3))])
def test_actual_adapter_routing_shapes_immutability_and_prefix(wiring, filtered, draws, expected):
    arguments, records, calls, sequence, _ = wiring
    arguments["sampling_info"] = info(filtered=filtered)
    sequence[:] = draws
    original = arguments["next_token_logits"].array.copy()
    accepted, bonus = native.verify_native_chain(**arguments)
    assert (accepted.item(), bonus.item()) == expected
    assert accepted.dtype == np.int32 and bonus.dtype == np.int64
    assert len(calls) == len(draws)
    np.testing.assert_array_equal(arguments["next_token_logits"].array, original)
    for index, call in enumerate(calls):
        assert call[1].shape == (1, 4)
        scaled = Tensor(original[index : index + 1].copy())
        scaled.div_(arguments["sampling_info"].temperatures)
        np.testing.assert_array_equal(call[1], softmax(scaled, -1).array)
        if filtered:
            assert call[4] == dict(
                indices=None,
                filter_apply_order="joint",
                deterministic=True,
                generator=None,
                check_nan=False,
                seed=None,
                offset=None,
                return_valid=True,
            )
        else:
            assert call[2] == dict(sampling_seed=None, positions=None)
    assert [stage for stage, _ in records] == ["row_input", "row_result"] * len(draws)
    assert [p["row_index"] for s, p in records if s == "row_result"] == list(range(len(draws)))


def test_false_native_validity_is_recorded_before_failure(wiring):
    arguments, records, calls, _, flags = wiring
    flags[0] = False  # Valid-range token with a false flag must still fail.
    with pytest.raises(ValueError, match="invalid distribution"):
        native.verify_native_chain(**arguments)
    assert len(calls) == 1
    assert records[-1][0] == "row_result"
    assert records[-1][1]["tokens"].item() == 1
    assert records[-1][1]["valid"].item() is False


def test_out_of_range_output_recorded_before_failure(wiring):
    arguments, records, calls, draws, _ = wiring
    draws[0] = 4
    with pytest.raises(ValueError, match="out-of-range"):
        native.verify_native_chain(**arguments)
    assert len(calls) == 1 and records[-1][1]["tokens"].item() == 4


@pytest.mark.parametrize(
    "field,value",
    [
        ("sampling_seed", object()),
        ("need_min_p_sampling", True),
        ("has_custom_logit_processor", True),
        ("is_any_greedy", True),
        ("is_all_greedy", True),
        ("grammar_mask", object()),
        ("grammars", [object()]),
        ("logit_bias", object()),
        ("acc_linear_penalties", object()),
        ("acc_additive_penalties", object()),
        ("acc_scaling_penalties", object()),
        ("custom_logit_processor", object()),
        ("penalizer_orchestrator", SimpleNamespace(is_required=True)),
        ("sampling_mask_batch_indices", object()),
        ("need_top_k_sampling", False),
        ("need_top_p_sampling", False),
        ("temperatures", Tensor([1.0], dtype=np.float32)),
        ("top_ks", Tensor([2], dtype=np.int64)),
        ("min_ps", Tensor([0.1], dtype=np.float32)),
        ("temperatures", Tensor([[0.0]], dtype=np.float32)),
        ("temperatures", Tensor([[float("nan")]], dtype=np.float32)),
    ],
)
def test_unsupported_metadata_fails_before_native_call(wiring, field, value):
    arguments, _, calls, _, _ = wiring
    setattr(arguments["sampling_info"], field, value)
    with pytest.raises(ValueError):
        native.verify_native_chain(**arguments)
    assert not calls


@pytest.mark.parametrize(
    "field,value",
    [
        ("uniform_samples", object()),
        ("uniform_samples_for_final_sampling", object()),
        ("threshold_single", 0.9),
        ("threshold_acc", 0.9),
        ("threshold_acc", float("nan")),
        ("candidates", Tensor([[0, 1, 2], [0, 1, 2]], dtype=np.int64)),
        ("candidates", Tensor([[0, 1, 4]], dtype=np.int64)),
        ("next_token_logits", Tensor([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32)),
    ],
)
def test_unsupported_call_fails_before_native_draw(wiring, field, value):
    arguments, _, calls, _, _ = wiring
    arguments[field] = value
    with pytest.raises(ValueError):
        native.verify_native_chain(**arguments)
    assert not calls


def test_pinned_shim_resolves_effective_thresholds_and_calls_actual_adapter(wiring):
    arguments, _, calls, _, _ = wiring
    namespace = {
        "get_spec": lambda: SimpleNamespace(
            speculative_accept_threshold_single=1.0,
            speculative_accept_threshold_acc=1.0,
        )
    }
    exec("from __future__ import annotations\n" + native.NEW_FUNCTION, namespace)
    result = namespace["compute_dflash_sampling_correct_drafts_and_bonus"](**arguments)
    assert (result[0].item(), result[1].item()) == (2, 3)
    assert len(calls) == 3


def test_pinned_shim_does_not_clamp_unsupported_threshold(wiring):
    arguments, _, calls, _, _ = wiring
    namespace = {
        "get_spec": lambda: SimpleNamespace(
            speculative_accept_threshold_single=1.0,
            speculative_accept_threshold_acc=0.0,
        )
    }
    exec("from __future__ import annotations\n" + native.NEW_FUNCTION, namespace)
    with pytest.raises(ValueError, match="thresholds"):
        namespace["compute_dflash_sampling_correct_drafts_and_bonus"](**arguments)
    assert not calls


def test_unconfigured_runtime_fails_before_dependency_import(monkeypatch):
    monkeypatch.setattr(native, "_load_dependencies", lambda: pytest.fail("unexpected import"))
    with pytest.raises(ValueError, match="live native runtime auditor"):
        native.verify_native_chain(candidates=None, next_token_logits=None, sampling_info=None)


def test_nonfinite_row_retained_before_native_call(wiring):
    arguments, records, calls, _, _ = wiring
    arguments["next_token_logits"].array[0, 1] = np.nan
    with pytest.raises(ValueError, match="invalid native logits"):
        native.verify_native_chain(**arguments)
    assert not calls
    assert records[-1][0] == "row_input"
    assert np.isnan(records[-1][1]["raw_logits"].array).any()


@pytest.mark.parametrize("return_logprob", [False, True])
def test_extra_logprob_metadata_never_changes_original_logits(wiring, return_logprob):
    arguments, _, _, _, _ = wiring
    arguments["sampling_info"].return_logprob = return_logprob
    original = arguments["next_token_logits"].array.tobytes()
    native.verify_native_chain(**arguments)
    assert arguments["next_token_logits"].array.tobytes() == original


def test_count_unrestricted_top_k_still_uses_filtered_native_dispatch(wiring):
    arguments, _, calls, _, _ = wiring
    arguments["sampling_info"].top_ks = Tensor([4], dtype=np.int32)
    native.verify_native_chain(**arguments)
    assert all(call[0] == "filtered" for call in calls)


def test_top_k_one_rejects_contradictory_non_greedy_flags(wiring):
    arguments, _, calls, _, _ = wiring
    arguments["sampling_info"].top_ks = Tensor([1], dtype=np.int32)
    assert arguments["sampling_info"].is_any_greedy is False
    assert arguments["sampling_info"].is_all_greedy is False
    arguments["next_token_logits"].array[:] = 0  # All tied under native top-k.
    with pytest.raises(ValueError, match="greedy target route"):
        native.verify_native_chain(**arguments)
    assert not calls


def test_old_filter_candidate_cannot_be_combined(source):
    from specdec_robustness.dflash_filter_patch import rewrite_filter

    with pytest.raises(ValueError, match="already modified"):
        native.rewrite_native_verifier(rewrite_filter(source))


def test_change_during_archive_fails_before_patching(source, tmp_path, monkeypatch):
    path = tmp_path / native.RELATIVE
    path.parent.mkdir(parents=True)
    path.write_bytes(source)
    original_write = Path.write_text

    def modified_after_manifest(target, data, *args, **kwargs):
        result = original_write(target, data, *args, **kwargs)
        if target.name == "patch.json":
            path.write_bytes(b"# concurrent modification\n")
        return result

    monkeypatch.setattr(Path, "write_text", modified_after_manifest)
    with pytest.raises(ValueError, match="changed or was imported"):
        native.apply_dflash_native_verifier(tmp_path / "evidence", package_root=tmp_path)
    assert path.read_bytes() == b"# concurrent modification\n"

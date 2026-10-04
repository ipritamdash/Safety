"""CPU protocol fixtures only: these never stand in for installed GPU kernel evidence."""

import importlib.util
import json
import math
import time
from pathlib import Path
from types import MethodType, SimpleNamespace

import numpy as np
import pytest
from _local_artifacts import JOINT_SUPPORT_HISTORY, require_local_artifact


def probe():
    spec = importlib.util.spec_from_file_location(
        "selector_probability_protocol_test", Path("scripts/selector_probability_probe.py")
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_original_bytes_complete_frozen_panel_and_compiler_contract():
    require_local_artifact(JOINT_SUPPORT_HISTORY)
    module = probe()
    files, rows = module.load_logits(module.history_protocol.LOCAL_HISTORY)
    manifest = module.manifest(rows)
    assert len(files) == 60 and len(rows) == 30 and len(manifest["stageD"]) == 90
    assert module.canonical_hash(manifest) == module.CASE_MANIFEST_SHA256
    assert {case["vocab_size"] for case in manifest["stageD"]} == {2048, 248320}
    assert {case["batch_size"] for case in manifest["stageD"]} == {1, 2}
    assert all(case["rows_per_request"] == 3 for case in manifest["stageD"])
    assert not any(row["logits"].flags.writeable for row in rows)
    assert module.COMPILER_FLAGS == [
        "-O3",
        "--use_fast_math",
        "-U__CUDA_NO_HALF_CONVERSIONS__",
        "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
    ]


def test_archive_mutation_rejected_without_regenerating_any_input(monkeypatch, tmp_path):
    require_local_artifact(JOINT_SUPPORT_HISTORY)
    module = probe()
    source = module.history_protocol.LOCAL_HISTORY
    files, _ = module.load_logits(source)
    for relative in files:
        destination = tmp_path / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes((source / relative).read_bytes())
    target = tmp_path / module.logit_names()[0] / "case.json"
    target.write_text(target.read_text() + "\n")
    with pytest.raises(ValueError, match="60-file"):
        module.load_logits(tmp_path)
    assert (
        module.digest(source / module.logit_names()[0] / "case.json")
        == files[module.logit_names()[0] + "/case.json"]
    )


def grid_query(module, *, vary_q=False, wrong_prefix=False):
    """Independent integer threshold fixture, not an implementation of selector softmax."""
    recorded = []

    def query(contexts, indices, label):
        recorded.append((label, list(indices)))
        arguments = module.query_arguments(contexts, indices)
        tokens = arguments["candidate_ids"][:, :, 0].copy()
        probabilities = np.full((len(contexts), 2, 2), 0.5, np.float32)
        for row, (context, j) in enumerate(zip(contexts, indices, strict=True)):
            q0 = (
                np.nextafter(np.float32(0.25), np.float32(1.0))
                if context["slot"] == 0
                else np.float32(0.75 if context["prefix"] == 0 else 0.125)
            )
            if context["kind"] == "tied":
                q0 = np.float32(0.5)
            transition = math.ceil(float(q0) * module.GRID)
            lane = int(j >= transition)
            slot = context["slot"]
            tokens[row, slot] = arguments["candidate_ids"][row, slot, lane]
            if slot == 1:
                prefix = (1 - context["prefix"]) if wrong_prefix else context["prefix"]
                tokens[row, 0] = arguments["candidate_ids"][row, 0, prefix]
            probabilities[row, slot] = [q0, np.float32(1.0 - q0)]
            if vary_q and label.startswith("bisect"):
                probabilities[row, slot, 0] = np.nextafter(q0, np.float32(1.0))
        return tokens, probabilities

    return query, recorded


def test_grid_bisection_freezes_integer_transition_records_and_reports_exact_q_delta():
    module = probe()
    query, recorded = grid_query(module)
    result = module.discover_boundaries(query, time.monotonic() + 20)
    assert result["controls_passed"] is True
    assert result["conditional_q_changes_with_realized_prefix"] is True
    assert len([label for label, _ in recorded if label.startswith("bisect")]) <= 24
    first = result["contexts"][0]
    assert first["transition_j"] == module.GRID // 4 + 1
    assert first["any_exact_mass_difference"] is True
    assert first["operational_minus_stored"][0] != 0.0
    assert first["full_grid_monotonicity_proven"] is False
    assert first["torch_rand_law_validated"] is False
    observed = {row["grid_j"] for row in first["observations"]}
    assert {
        0,
        module.GRID - 1,
        first["transition_j"] - 1,
        first["transition_j"],
        first["transition_j"] + 1,
    } <= observed


@pytest.mark.parametrize("fault", ["q", "prefix"])
def test_numeric_selector_controls_fail_visibly_without_erasing_queries(fault):
    module = probe()
    query, recorded = grid_query(module, vary_q=fault == "q", wrong_prefix=fault == "prefix")
    result = module.discover_boundaries(query, time.monotonic() + 20)
    assert result["controls_passed"] is False and recorded[-1][0] == "boundaries"
    assert any(not row["q_and_prefix_control"] for row in result["contexts"])


@pytest.mark.parametrize("j", [-1, 2**24, 0.5, True])
def test_uniform_grid_is_explicit_bounded_integer_input(j):
    module = probe()
    with pytest.raises(ValueError, match="uniform-grid"):
        module.query_arguments(module.selector_contexts()[:1], [j])


def test_timeout_before_query_is_loud():
    module = probe()
    with pytest.raises(TimeoutError):
        module.discover_boundaries(lambda *_: pytest.fail("query after deadline"), 0.0)


def test_probability_byte_support_and_mass_difference_has_no_tolerance_pass():
    module = probe()
    a = np.asarray([[0.25, 0.75, 0.0]], np.float32)
    b = a.copy()
    b[0, 0] = np.nextafter(b[0, 0], np.float32(1.0))
    b[0, 2] = np.float32(-0.0)
    result = module.probability_difference(a, b, 0)
    assert result["byte_equal"] is False and result["changed_fp32_lanes"] == 2
    assert (
        result["support_equal"] is True and result["row_mass_a_fp64"] != result["row_mass_b_fp64"]
    )
    assert isinstance(result["tolerance_success"], str)
    with pytest.raises(ValueError, match="schema"):
        module.probability_difference(a, b.astype(np.float64), 0)


def test_installed_source_mismatch_archives_actual_bytes_before_failure(monkeypatch, tmp_path):
    module = probe()
    package = tmp_path / "installed"
    source = package / next(iter(module.SGLANG_PINS))
    source.parent.mkdir(parents=True)
    source.write_bytes(b"unreviewed installed source\n")
    output = tmp_path / "evidence"
    output.mkdir()
    monkeypatch.setattr(
        module.importlib.util,
        "find_spec",
        lambda _: SimpleNamespace(origin=package / "__init__.py"),
    )
    with pytest.raises(ValueError, match="source mismatch"):
        module.pinned_runtime_sources(output)
    relative = next(iter(module.SGLANG_PINS))
    assert (output / "runtime-source/sglang" / relative).read_bytes() == source.read_bytes()
    evidence = json.loads((output / "runtime-source.json").read_text())
    assert (
        evidence["sglang/" + relative]["sha256"]
        != evidence["sglang/" + relative]["expected_sha256"]
    )


class Tensor:
    """Tiny storage/device protocol fixture, not GPU or torch numerical evidence."""

    def __init__(self, data):
        self.data = np.asarray(data)
        self.is_cuda, self.device = True, "cuda:0"

    @property
    def dtype(self):
        return self.data.dtype

    @property
    def shape(self):
        return self.data.shape

    def cpu(self):
        return self

    def numpy(self):
        return self.data

    def clone(self):
        return Tensor(self.data.copy())

    def view(self, *shape):
        return Tensor(self.data.reshape(shape))


class TorchProtocol:
    float32, int64 = np.dtype(np.float32), np.dtype(np.int64)
    cuda = SimpleNamespace(get_rng_state=lambda: Tensor(np.asarray([1, 2], np.uint8)))

    @staticmethod
    def tensor(value, device=None, dtype=None):
        return Tensor(np.asarray(value, dtype=dtype).copy())

    @staticmethod
    def zeros(shape, device=None, dtype=None):
        return Tensor(np.zeros(shape, dtype=dtype))

    @staticmethod
    def equal(a, b):
        return bool(np.array_equal(a.data, b.data))

    @staticmethod
    def repeat_interleave(a, count):
        return Tensor(np.repeat(a.data, count))


def sampler_protocol(*, after_capture_error=False, duplicate_callback=False):
    states = []

    class Sampler:
        def _preprocess_logits(self, logits, info):
            assert isinstance(self._preprocess_logits, MethodType)
            return logits

        def _sample_from_probs(self, *_):
            pytest.fail("original draws must be replaced in the component probe")

        def _sync_token_ids_across_tp(self, *_):
            pytest.fail("actual distributed sync requires an engine")

        def forward(self, output, info, return_logprob, top, token_ids, positions):
            states.append(self)
            assert isinstance(self.forward, MethodType)
            logits = self._preprocess_logits(output.next_token_logits, info)
            # Independent fixed storage fixture; not torch.softmax or a replica of forward.
            logits.data[:] = np.asarray([0.25, 0.75], np.float32)
            ids, _ = self._sample_from_probs(logits, info, positions, True)
            if duplicate_callback:
                logits.data[:] = np.asarray([0.5, 0.5], np.float32)
                self._sample_from_probs(logits, info, positions, True)
            if after_capture_error:
                raise RuntimeError("injected failure after raw callback capture")
            self._sync_token_ids_across_tp(ids, info)
            return ids

    return SimpleNamespace(Sampler=Sampler), states


@pytest.mark.parametrize("failure", [False, True])
def test_bound_preprocess_and_two_hooks_restore_on_success_or_exception(tmp_path, failure):
    module = probe()
    sampler, states = sampler_protocol(after_capture_error=failure)
    args = (
        TorchProtocol,
        sampler,
        Tensor(np.zeros((3, 2), np.float32)),
        Tensor(np.asarray([0.7], np.float32)),
        tmp_path,
    )
    if failure:
        with pytest.raises(RuntimeError, match="after raw callback"):
            module.capture_ar_boundary(*args)
    else:
        result = module.capture_ar_boundary(*args)
        assert result.shape == (3, 2)
    metadata = json.loads((tmp_path / "AR-hook-scope.json").read_text())
    assert metadata["hooks_restored"] is True and metadata["sample_calls"] == 1
    assert (tmp_path / "AR-boundary.npz").is_file()
    assert states[0]._sample_from_probs.__func__ is sampler.Sampler._sample_from_probs
    assert states[0]._preprocess_logits.__func__ is sampler.Sampler._preprocess_logits


def test_unexpected_second_callback_keeps_both_raw_arrays_and_restores_hooks(tmp_path):
    module = probe()
    sampler, _ = sampler_protocol(duplicate_callback=True)
    with pytest.raises(ValueError, match="unexpected actual AR"):
        module.capture_ar_boundary(
            TorchProtocol,
            sampler,
            Tensor(np.zeros((3, 2), np.float32)),
            Tensor(np.ones(1, np.float32)),
            tmp_path,
        )
    first = np.load(tmp_path / "AR-boundary.npz", allow_pickle=False)["probabilities"]
    second = np.load(tmp_path / "AR-boundary-unexpected-001.npz", allow_pickle=False)[
        "probabilities"
    ]
    assert np.array_equal(first, np.tile([0.25, 0.75], (3, 1)).astype(np.float32))
    assert np.array_equal(second, np.full((3, 2), 0.5, np.float32))
    metadata = json.loads((tmp_path / "AR-hook-scope.json").read_text())
    assert metadata["sample_calls"] == 2 and metadata["validated_sample_calls"] == 1
    assert metadata["hooks_restored"] is True


@pytest.mark.parametrize("fault", ["schema", "device", "input", "rng", "build"])
def test_actual_call_raw_output_survives_protocol_gate_failure(tmp_path, fault):
    module = probe()
    returned = {}
    calls = []

    class TorchFixture(TorchProtocol):
        @staticmethod
        def rng():
            calls.append(1)
            return Tensor(np.asarray([1, len(calls) if fault == "rng" else 2], np.uint8))

        cuda = SimpleNamespace(get_rng_state=lambda: TorchFixture.rng())

    def selector(**arguments):
        if fault == "build":
            print("injected compiler diagnostic retained before build exception")
            raise RuntimeError("injected build failure")
        tokens = arguments["candidate_ids"].data[:, :, 0].copy()
        returned.update(
            tokens=tokens,
            q=np.full((*tokens.shape, 2), 0.5, np.float64 if fault == "schema" else np.float32),
        )
        q = Tensor(returned["q"])
        if fault == "device":
            q.is_cuda = False
        if fault == "input":
            arguments["scores"].data[0, 0, 0, 0] += 1.0
        return Tensor(returned["tokens"]), q

    report = {"stageA": {"status": "unattempted"}, "stageD": [{"status": "unattempted"}]}
    with pytest.raises(RuntimeError if fault == "build" else ValueError):
        module.perform_gpu_stages(
            TorchFixture,
            SimpleNamespace(selector_walk_triton=selector),
            None,
            None,
            [],
            {"stageD": []},
            tmp_path,
            report,
            time.monotonic() + 20,
        )
    directory = tmp_path / "stageA/queries/000-endpoints"
    if fault != "build":
        archive = np.load(directory / "returned.npz", allow_pickle=False)
        assert np.array_equal(archive["q"], returned["q"])
    else:
        assert "compiler diagnostic" in (directory / "call.log").read_text()
    assert json.loads((tmp_path / "summary.json").read_text())["stageA"]["status"] == "failed"
    assert (tmp_path / "stageA/queries/000-endpoints/input.npz").is_file()


def test_numerical_seam_differences_finish_entire_target_panel(monkeypatch, tmp_path):
    module = probe()
    monkeypatch.setattr(module, "discover_boundaries", lambda *_: {"controls_passed": False})

    def selector(**arguments):
        candidates = arguments["candidate_ids"].data
        kind = "lattice" if arguments["scores"].data.any() else "tied"
        lanes = [1, 1] if kind == "lattice" else [0, 0]
        tokens = np.stack([candidates[:, slot, lane] for slot, lane in enumerate(lanes)], axis=1)
        q = np.tile(np.eye(2, dtype=np.float32)[lanes], (len(candidates), 1, 1))
        return Tensor(tokens), Tensor(q)

    def fixed_probabilities(**arguments):
        return Tensor(np.full(arguments["logits"].shape, 0.5, np.float32))

    dspark = SimpleNamespace(
        inputs_on_cuda=lambda **_: True,
        _flashinfer_softmax=object(),
        SoftmaxTemp=SimpleNamespace(
            execute=fixed_probabilities, torch=fixed_probabilities, flashinfer=fixed_probabilities
        ),
    )
    sampler, _ = sampler_protocol()
    rows = [
        {
            "name": "CPU storage fixture",
            "logits": np.asarray([0.0, 1.0], np.float32),
            "cutoff_token": 0,
        }
    ]
    targets = [
        {
            "id": f"CPU-{index}",
            "source": rows[0]["name"],
            "temperature_bits": module.bits([0.7]).tolist(),
            "batch_size": 1,
        }
        for index in range(90)
    ]
    report = {
        "stageA": {"status": "unattempted"},
        "stageD": [{"id": d["id"], "status": "unattempted"} for d in targets],
    }
    module.perform_gpu_stages(
        TorchProtocol,
        SimpleNamespace(selector_walk_triton=selector),
        dspark,
        sampler,
        rows,
        {"stageD": targets},
        tmp_path,
        report,
        time.monotonic() + 30,
    )
    assert report["stageA"]["controls_passed"] is False
    assert len(report["stageD"]) == 90 and all(r["status"] == "complete" for r in report["stageD"])
    assert all(r["AR_vs_DSparkexecute"]["byte_equal"] is False for r in report["stageD"])
    assert (tmp_path / "stageD/CPU-89/differences.npz").is_file()


@pytest.mark.parametrize("limit", [0, 601, float("nan"), float("inf")])
def test_work_limit_and_read_only_history_separation(limit, tmp_path):
    module = probe()
    with pytest.raises(ValueError, match="600"):
        module.run(tmp_path / "old", tmp_path / "new", limit)
    assert not (tmp_path / "new").exists()
    with pytest.raises(ValueError, match="separate"):
        module.run(tmp_path, tmp_path / "new", 1)


def test_startup_failure_retains_complete_unattempted_panel_and_traceback(monkeypatch, tmp_path):
    module = probe()

    def fail(_):
        raise ValueError("injected immutable fixture validation failure")

    monkeypatch.setattr(module, "load_logits", fail)
    with pytest.raises(ValueError, match="fixture validation"):
        module.run(tmp_path / "old", tmp_path / "new", 10)
    summary = json.loads((tmp_path / "new/summary.json").read_text())
    assert summary["status"] == "failed" and len(summary["stageD"]) == 90
    assert all(r["status"] == "unattempted" for r in summary["stageD"])
    assert "injected immutable fixture validation" in (tmp_path / "new/error.log").read_text()

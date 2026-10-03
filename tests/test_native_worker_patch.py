"""CPU source, live-state, evidence and warmup tests; no model/CUDA validation."""

import ast
import hashlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from specdec_robustness import native_worker_patch as patch

PINNED = Path(
    "runs/retrieved/20261003-170737-66efa376/engine-source/"
    "srt/speculative/dflash_worker_v2.py"
)


@pytest.fixture
def source():
    if not PINNED.exists():
        pytest.skip("pinned worker source not cached")
    return PINNED.read_bytes()


@pytest.fixture(autouse=True)
def isolated_session(monkeypatch):
    monkeypatch.setattr(patch, "_session", None)
    monkeypatch.setattr(patch.verifier, "_runtime_audit", None)
    monkeypatch.setattr(patch.verifier, "_observer", None)
    monkeypatch.delenv(patch.REPLAY_ENV, raising=False)


def strip_methods(tree):
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "DFlashWorkerV2":
            node.body = [method for method in node.body
                         if not isinstance(method, ast.FunctionDef)
                         or method.name not in ("prewarm_sampling", "_accept_block",
                                                "forward_batch_generation")]
    return ast.dump(tree)


def test_only_three_declared_methods_change_and_guard_order_is_before_bypasses(source):
    candidate = patch.rewrite_native_worker(source)
    assert patch.verifier.git_blob(candidate) == patch.CANDIDATE_BLOB
    assert strip_methods(ast.parse(candidate)) == strip_methods(ast.parse(source))
    text = candidate.decode()
    accept = text[text.index("    def _accept_block"):text.index(
        "    def _validate_phase1_sampling_support")]
    assert accept.index("native_accept_enter(") < accept.index("if self._selector_sample")
    assert accept.index("native_accept_exit(") < accept.index("return accept_len")
    forward = text[text.index("    def forward_batch_generation("):]
    assert forward.index("native_forward_enter(") < forward.index(
        "self._validate_phase1_sampling_support")
    prewarm = text[text.index("    def prewarm_sampling("):text.index(
        "    def _maybe_build_draft_sampler(")]
    assert "prewarm_native_worker(self)" in prewarm and "top_ks=torch.zeros" not in prewarm
    with pytest.raises(ValueError, match="already modified"):
        patch.rewrite_native_worker(candidate)


def test_source_and_generated_hash_guards(source, monkeypatch):
    with pytest.raises(ValueError, match="different"):
        patch.rewrite_native_worker(source + b"\n")
    monkeypatch.setattr(patch, "CANDIDATE_BLOB", "0" * 40)
    with pytest.raises(ValueError, match="declared hash"):
        patch.rewrite_native_worker(source)


def test_archive_before_source_write_and_no_baseline_target_patch(source, tmp_path, monkeypatch):
    path = tmp_path / patch.RELATIVE
    path.parent.mkdir(parents=True)
    path.write_bytes(source)
    evidence = tmp_path / "patch"
    write = Path.write_bytes

    def guarded_write(target, data):
        if target == path:
            assert (evidence / "original.py").read_bytes() == source
            assert (evidence / "candidate.py").read_bytes() == data
            assert (evidence / "implementation.py").exists()
            assert (evidence / "patch.json").exists()
        return write(target, data)

    monkeypatch.setattr(Path, "write_bytes", guarded_write)
    metadata = patch.apply_native_worker_patch(evidence, package_root=tmp_path)
    assert metadata == json.loads((evidence / "patch.json").read_text())
    assert not metadata["target_sampler_source_changed"]
    assert not metadata["full_model_validated"] and metadata["child_initialization_required"]
    assert metadata["required_native_helper_blob"] == patch.verifier.CANDIDATE_BLOB
    with pytest.raises(ValueError, match="already modified"):
        patch.apply_native_worker_patch(tmp_path / "other", package_root=tmp_path)


def test_imported_worker_and_existing_evidence_fail_closed(source, tmp_path, monkeypatch):
    path = tmp_path / patch.RELATIVE
    path.parent.mkdir(parents=True)
    path.write_bytes(source)
    evidence = tmp_path / "patch"
    evidence.mkdir()
    with pytest.raises(FileExistsError):
        patch.apply_native_worker_patch(evidence, package_root=tmp_path)
    monkeypatch.setitem(sys.modules, patch.MODULE, object())
    with pytest.raises(ValueError, match="precede importing"):
        patch.apply_native_worker_patch(tmp_path / "other", package_root=tmp_path)
    assert path.read_bytes() == source


def test_child_binding_requires_both_exact_patches_and_shared_callable(
    source, tmp_path, monkeypatch,
):
    utils_source = Path(
        "runs/upstream-engine/e00930c5489053f26d86b179cee0d087f846acbb/"
        "srt/speculative/dflash_utils.py"
    )
    if not utils_source.exists():
        pytest.skip("pinned helper source not cached")
    worker_file, utils_file = tmp_path / "worker.py", tmp_path / "utils.py"
    worker_file.write_bytes(patch.rewrite_native_worker(source))
    utils_file.write_bytes(patch.verifier.rewrite_native_verifier(utils_source.read_bytes()))
    callable_identity = object()
    worker = SimpleNamespace(__file__=str(worker_file),
                             compute_dflash_sampling_correct_drafts_and_bonus=callable_identity)
    utils = SimpleNamespace(__file__=str(utils_file),
                            compute_dflash_sampling_correct_drafts_and_bonus=callable_identity)
    modules = {patch.MODULE: worker, patch.verifier.MODULE: utils}
    monkeypatch.setattr(patch.importlib, "import_module", modules.__getitem__)
    assert patch._bindings() is worker
    worker.compute_dflash_sampling_correct_drafts_and_bonus = object()
    with pytest.raises(ValueError, match="different stochastic helper binding"):
        patch._bindings()
    worker.compute_dflash_sampling_correct_drafts_and_bonus = callable_identity
    utils_file.write_bytes(utils_source.read_bytes())
    with pytest.raises(ValueError, match="not the declared native verifier"):
        patch._bindings()
    worker_file.write_bytes(source)
    with pytest.raises(ValueError, match="live worker source"):
        patch._bindings()


class Tensor:
    def __init__(self, data, dtype=None, device="cuda:0"):
        self.array = np.asarray(data, dtype=dtype)
        self.device = device

    @property
    def shape(self):
        return self.array.shape

    @property
    def dtype(self):
        return self.array.dtype

    def __len__(self):
        return len(self.array)

    def __getitem__(self, key):
        return Tensor(self.array[key], device=self.device)

    def __setitem__(self, key, value):
        self.array[key] = value

    def __eq__(self, other):
        return Tensor(self.array == other)

    def item(self):
        return self.array.item()

    def tolist(self):
        return self.array.tolist()

    def numel(self):
        return self.array.size

    def element_size(self):
        return self.array.itemsize

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.array


def test_recorder_keeps_raw_arrays_and_immutable_context(tmp_path):
    root = tmp_path / "events"
    recorder = patch.EvidenceRecorder(root)
    tensor = Tensor([1., np.nan], dtype=np.float32)
    context = {"requests": [{"rid": "test", "output_ids": [2]}]}
    recorder.write("raw", {"probabilities": tensor, "valid": Tensor([False]),
                           "nested": {"ids": Tensor([4, 5])}}, context)
    tensor.array[:] = 7
    context["requests"][0]["output_ids"].append(3)
    record = json.loads((root / "000000-raw.json").read_text())
    assert record["context"]["requests"][0]["output_ids"] == [2]
    path = root / record["arrays_file"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == record["arrays_sha256"]
    arrays = np.load(path, allow_pickle=False)
    assert arrays["data__probabilities"][0] == 1
    assert np.isnan(arrays["data__probabilities"][1])
    assert not arrays["data__valid"][0]
    assert arrays["data__nested__ids"].tolist() == [4, 5]
    with pytest.raises(FileExistsError):
        patch.EvidenceRecorder(root)


class EagerRunner:
    pass


class Worker:
    def _prewarm_batch_size(self, block_size):
        assert block_size == 8
        return self.prewarm_bs


@pytest.fixture
def live(monkeypatch, tmp_path):
    def runner():
        return SimpleNamespace(
            tp_group=SimpleNamespace(world_size=1), tp_size=1,
            decode_cuda_graph_runner=None, decode_cuda_graph_captured=False,
            prefill_cuda_graph_runner=EagerRunner(), max_running_requests=1,
            model_config=SimpleNamespace(vocab_size=patch.VOCABULARY),
        )

    target, draft = runner(), runner()
    worker = Worker()
    worker._target_worker = SimpleNamespace(model_runner=target, enable_overlap=False)
    worker._draft_worker = SimpleNamespace(model_runner=draft, enable_overlap=False)
    worker.model_runner, worker.draft_model_runner = target, draft
    worker._draft_sampler = worker.selector = worker._selector_sample = worker.lilicorr = None
    worker._lilicorr_sampling_enabled = worker._is_domino = False
    worker.block_size, worker.prewarm_bs, worker.device = 8, 1, "cuda:0"
    worker._draft_block_positions_buf = Tensor([list(range(10, 18))])
    execution = SimpleNamespace(
        kernel=SimpleNamespace(sampling_backend="flashinfer"),
        graph=SimpleNamespace(cuda_graph_config=SimpleNamespace(
            decode=SimpleNamespace(backend="disabled"),
            prefill=SimpleNamespace(backend="disabled"),
        )),
        deterministic=SimpleNamespace(
            enable_deterministic_inference=False, rl_on_policy_target=None,
        ),
    )
    parallel = SimpleNamespace(tp_group=SimpleNamespace(world_size=1), pp_size=1,
                               enable_dp_attention=False)
    schedule = SimpleNamespace(disable_overlap_schedule=True)
    spec = SimpleNamespace(speculative_accept_threshold_single=1.,
                           speculative_accept_threshold_acc=1.,
                           speculative_algorithm="DFLASH", speculative_num_draft_tokens=8)
    memory = {"allocated_bytes.all.current": 100, "allocated_bytes.all.peak": 124}
    torch = SimpleNamespace(
        int32=np.dtype("int32"), int64=np.dtype("int64"), float32=np.dtype("float32"),
        zeros=lambda shape, dtype, device: Tensor(np.zeros(shape), dtype=dtype, device=device),
        ones=lambda shape, dtype, device: Tensor(np.ones(shape), dtype=dtype, device=device),
        full=lambda shape, fill, dtype, device: Tensor(np.full(shape, fill), dtype, device),
        all=lambda x: Tensor(x.array.all()),
        cuda=SimpleNamespace(synchronize=lambda: None, reset_peak_memory_stats=lambda: None,
                             memory_stats=lambda: memory, get_rng_state=lambda: Tensor([9])),
    )
    calls = []

    def helper(**kwargs):
        calls.append(kwargs)
        return Tensor([7], dtype=np.int32), Tensor([0], dtype=np.int64)

    bindings = SimpleNamespace(
        get_exec=lambda: execution, get_parallel=lambda: parallel,
        get_schedule=lambda: schedule, get_spec=lambda: spec,
        Backend=SimpleNamespace(DISABLED="disabled"), graph_pool_borrow_enabled=lambda: False,
        SIMULATE_ACC_LEN=0., is_dflash_sampling_verify_available=lambda: True,
        DFlashWorkerV2=Worker, torch=torch, SamplingBatchInfo=SimpleNamespace,
        SamplingPrewarmResult=SimpleNamespace,
        compute_dflash_sampling_correct_drafts_and_bonus=helper,
    )
    monkeypatch.setattr(patch, "_bindings", lambda: bindings)
    original_import = patch.importlib.import_module

    def import_module(name):
        if name == "sglang.srt.model_executor.runner":
            return SimpleNamespace(EagerRunner=EagerRunner)
        return original_import(name)

    monkeypatch.setattr(patch.importlib, "import_module", import_module)
    monkeypatch.setenv(patch.EVIDENCE_ENV, str(tmp_path / "native"))
    return SimpleNamespace(worker=worker, bindings=bindings, execution=execution,
                           parallel=parallel, schedule=schedule, spec=spec, calls=calls,
                           root=tmp_path / "native" / f"child-{os.getpid()}")


def records(live):
    return [json.loads(path.read_text()) for path in sorted(live.root.glob("[0-9]*.json"))]


def test_valid_warmup_uses_real_metadata_two_routes_and_full_chain(live):
    result = patch.prewarm_native_worker(live.worker)
    assert len(live.calls) == 4
    assert [int(call["sampling_info"].top_ks.item()) for call in live.calls] == [
        20, 20, patch.verifier.TOP_K_ALL, patch.verifier.TOP_K_ALL,
    ]
    assert [call["sampling_info"].need_top_k_sampling for call in live.calls] == [
        True, True, False, False,
    ]
    for call in live.calls:
        assert call["candidates"].shape == (1, 8)
        assert call["next_token_logits"].shape == (8, patch.VOCABULARY)
        assert np.isfinite(call["next_token_logits"].array).all()
        assert np.all(call["next_token_logits"].array[:, 1:] == -1000)
    assert result.sampling_input_bytes == 8 * patch.VOCABULARY * 4
    assert result.sampling_headroom_bytes == result.sampling_input_bytes + 24
    assert live.worker.model_runner.sampling_prewarm_result is result
    assert len([r for r in records(live) if r["stage"] == "warmup_outcome"]) == 4
    assert patch.current_native_worker_context() == {"phase": "ready"}
    with pytest.raises(ValueError, match="already ran"):
        patch.prewarm_native_worker(live.worker)


@pytest.mark.parametrize("location,field,value", [
    ("worker", "prewarm_bs", 2), ("worker", "selector", object()),
    ("worker", "_selector_sample", object()), ("worker", "lilicorr", object()),
    ("worker", "_lilicorr_sampling_enabled", True), ("worker", "_is_domino", True),
    ("worker", "_draft_sampler", object()), ("worker", "block_size", 7),
    ("parallel", "pp_size", 2), ("parallel", "enable_dp_attention", True),
    ("schedule", "disable_overlap_schedule", False),
    ("spec", "speculative_accept_threshold_acc", .9),
    ("spec", "speculative_algorithm", "OTHER"),
    ("bindings", "SIMULATE_ACC_LEN", 4.),
    ("bindings", "SIMULATE_ACC_LEN", float("nan")),
])
def test_live_guards_retain_facts_then_reject_before_warmup(live, location, field, value):
    if field == "block_size":
        live.worker._prewarm_batch_size = lambda _: 1
    setattr(getattr(live, location), field, value)
    with pytest.raises(ValueError):
        patch.prewarm_native_worker(live.worker)
    assert not live.calls
    assert any(r["stage"] == "runtime_audit" for r in records(live))


@pytest.mark.parametrize("change", ["target_tp", "draft_tp", "overlap", "decode_runner",
                                    "decode_captured", "prefill_runner", "capacity",
                                    "vocabulary", "backend", "deterministic", "rl", "graph"])
def test_live_runner_and_execution_guards(live, change):
    if change == "target_tp":
        live.worker.model_runner.tp_group.world_size = 2
    elif change == "draft_tp":
        live.worker.draft_model_runner.tp_size = 2
    elif change == "overlap":
        live.worker._target_worker.enable_overlap = True
    elif change == "decode_runner":
        live.worker.model_runner.decode_cuda_graph_runner = object()
    elif change == "decode_captured":
        live.worker.model_runner.decode_cuda_graph_captured = True
    elif change == "prefill_runner":
        live.worker.draft_model_runner.prefill_cuda_graph_runner = object()
    elif change == "capacity":
        live.worker.model_runner.max_running_requests = 2
    elif change == "vocabulary":
        live.worker.model_runner.model_config.vocab_size = 1
    elif change == "backend":
        live.execution.kernel.sampling_backend = "pytorch"
    elif change == "deterministic":
        live.execution.deterministic.enable_deterministic_inference = True
    elif change == "rl":
        live.execution.deterministic.rl_on_policy_target = "other"
    elif change == "graph":
        live.execution.graph.cuda_graph_config.decode.backend = "cuda"
    with pytest.raises(ValueError):
        patch.prewarm_native_worker(live.worker)
    assert not live.calls


def test_native_failure_has_raw_input_and_propagates_without_fallback(live):
    def invalid(**kwargs):
        raise ValueError("native sampler reported an invalid distribution")

    live.bindings.compute_dflash_sampling_correct_drafts_and_bonus = invalid
    with pytest.raises(ValueError, match="invalid distribution"):
        patch.prewarm_native_worker(live.worker)
    assert any(r["stage"] == "warmup_input" for r in records(live))
    assert not any(r["stage"] == "warmup_complete" for r in records(live))


def test_wrong_warmup_outcome_retained_before_failure(live):
    live.bindings.compute_dflash_sampling_correct_drafts_and_bonus = lambda **_: (
        Tensor([2], dtype=np.int32), Tensor([3], dtype=np.int64),
    )
    with pytest.raises(ValueError, match="full declared chain"):
        patch.prewarm_native_worker(live.worker)
    outcome = [r for r in records(live) if r["stage"] == "warmup_outcome"]
    assert len(outcome) == 1
    arrays = np.load(live.root / outcome[0]["arrays_file"], allow_pickle=False)
    assert arrays["data__accept_len"].tolist() == [2]


def make_batch(*, greedy=False, extend=False):
    return SimpleNamespace(
        reqs=[SimpleNamespace(rid="request-1", origin_input_ids=[2, 3], output_ids=[5],
                              require_reasoning=False)],
        return_logprob=True, forward_mode=SimpleNamespace(
            is_extend=lambda: extend, is_decode=lambda: not extend,
            name="EXTEND" if extend else "DECODE",
        ),
        sampling_info=SimpleNamespace(is_all_greedy=greedy), is_extend_in_batch=False,
        seq_lens=Tensor([2]), req_pool_indices=Tensor([0]),
    )


def test_request_context_exists_before_prefill_and_separates_greedy(live):
    patch.prewarm_native_worker(live.worker)
    batch = make_batch(extend=True)
    patch.native_forward_enter(live.worker, batch)
    context = patch.current_native_worker_context()
    assert context["request_ids"] == ["request-1"]
    assert context["requests"][0]["origin_input_ids"] == [2, 3]
    assert context["requests"][0]["output_ids"] == [5]
    assert context["requests"][0]["require_reasoning"] is False
    assert context["native_verifier_expected"] is False
    context["requests"][0]["output_ids"].append(9)
    assert patch.current_native_worker_context()["requests"][0]["output_ids"] == [5]
    patch.native_forward_enter(live.worker, make_batch(greedy=True))
    assert patch.current_native_worker_context()["native_verifier_expected"] is False
    patch.native_forward_enter(live.worker, make_batch())
    assert patch.current_native_worker_context()["native_verifier_expected"] is True


def test_guard_rechecks_live_state_before_selector_bypass(live):
    patch.prewarm_native_worker(live.worker)
    live.worker.selector = object()
    with pytest.raises(ValueError, match="selector_enabled"):
        patch.native_forward_enter(live.worker, make_batch())
    assert records(live)[-1]["stage"] == "runtime_audit"


def test_accept_anchor_and_commit_frontier_are_observed(live):
    patch.prewarm_native_worker(live.worker)
    patch.native_forward_enter(live.worker, make_batch())
    candidates = Tensor([[5, 1, 2, 3, 4, 5, 6, 7]])
    info = SimpleNamespace(
        is_all_greedy=False, is_any_greedy=False, need_top_k_sampling=True,
        need_top_p_sampling=True, need_min_p_sampling=False, sampling_seed=None,
        temperatures=Tensor([[1.]], dtype=np.float32), top_ks=Tensor([20], dtype=np.int32),
        top_ps=Tensor([.95], dtype=np.float32), min_ps=Tensor([0.], dtype=np.float32),
    )
    kwargs = dict(candidates=candidates, next_token_logits=Tensor([[0.] * 4] * 8),
                  sampling_info=info, prefix_lens=Tensor([2]), bs=1)
    patch.native_accept_enter(live.worker, **kwargs)
    entry = [r for r in records(live) if r["stage"] == "accept_entry"][-1]
    assert entry["payload"]["sampling_info"]["need_top_k_sampling"] is True
    arrays = np.load(live.root / entry["arrays_file"], allow_pickle=False)
    assert arrays["data__sampling_info__top_ks"].tolist() == [20]
    patch.native_accept_exit(live.worker, candidates=candidates, accept_len=Tensor([2]),
                             bonus=Tensor([9]), commit_lens=Tensor([3]),
                             out_tokens=Tensor([[1, 2, 9, 0, 0, 0, 0, 0]]), new_seq_lens=None)
    assert records(live)[-1]["stage"] == "accept_exit"
    candidates.array[0, 0] = 4
    with pytest.raises(ValueError, match="anchor"):
        patch.native_accept_enter(live.worker, **kwargs)
    assert any(r["stage"] == "accept_entry" for r in records(live))


def test_evidence_root_and_process_identity_are_mandatory(live, monkeypatch):
    monkeypatch.delenv(patch.EVIDENCE_ENV)
    with pytest.raises(ValueError, match="absolute evidence"):
        patch.prewarm_native_worker(live.worker)
    monkeypatch.setenv(patch.EVIDENCE_ENV, str(live.root.parent))
    patch.prewarm_native_worker(live.worker)
    monkeypatch.setattr(patch.os, "getpid", lambda: -1)
    with pytest.raises(ValueError, match="serving child"):
        patch.current_native_worker_context()


def test_replay_hook_is_installed_in_child_before_any_native_warmup(live, monkeypatch, tmp_path):
    script = tmp_path / "modal_sampling_replay.py"
    script.write_text("# declared passive observer\n")
    seen = []

    def install():
        assert patch.current_native_worker_context()["phase"] == "setup"
        assert not live.calls
        seen.append(True)

    replay = SimpleNamespace(__file__=str(script), install_sampler_observer=install)
    original_import = patch.importlib.import_module

    def import_module(name):
        return replay if name == "modal_sampling_replay" else original_import(name)

    monkeypatch.setattr(patch.importlib, "import_module", import_module)
    monkeypatch.setenv(patch.REPLAY_ENV, "1")
    patch.prewarm_native_worker(live.worker)
    assert seen == [True]
    assert (live.root / "sampling-replay-observer.py").read_bytes() == script.read_bytes()

"""CPU source, live-state, evidence and warmup tests; no model/CUDA validation."""

import ast
import copy
import hashlib
import json
import os
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from specdec_robustness import native_worker_patch as patch

PINNED = Path(
    "runs/retrieved/20261003-170737-66efa376/engine-source/srt/speculative/dflash_worker_v2.py"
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


def support_data():
    root = Path(
        "/Users/prita/Desktop/Safety/reviews/evidence/20261003-replay-prelaunch/"
        "integration/failure-source"
    )
    locations = {
        "srt/models/dflash.py": root / "models/dflash.py",
        "srt/model_executor/runner/eager_runner.py": root / "runner/eager_runner.py",
        "srt/model_executor/model_runner_components/cuda_graph_setup.py": root
        / "model_runner_components/cuda_graph_setup.py",
    }
    result = {}
    for module, (relative, blob) in patch.SUPPORT_SOURCES.items():
        path = locations[relative]
        if not path.exists():
            pytest.skip("exact supporting source not cached")
        data = path.read_bytes()
        assert patch.verifier.git_blob(data) == blob
        result[module] = (relative, data)
    return result


def install_support(root):
    for relative, data in support_data().values():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


def strip_methods(tree):
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "DFlashWorkerV2":
            node.body = [
                method
                for method in node.body
                if not isinstance(method, ast.FunctionDef)
                or method.name
                not in ("prewarm_sampling", "_accept_block", "forward_batch_generation")
            ]
    return ast.dump(tree)


def test_only_three_declared_methods_change_and_guard_order_is_before_bypasses(source):
    candidate = patch.rewrite_native_worker(source)
    assert patch.verifier.git_blob(candidate) == patch.CANDIDATE_BLOB
    assert strip_methods(ast.parse(candidate)) == strip_methods(ast.parse(source))
    text = candidate.decode()
    accept = text[
        text.index("    def _accept_block") : text.index(
            "    def _validate_phase1_sampling_support"
        )
    ]
    assert accept.index("native_accept_enter(") < accept.index("if not _is_all_greedy(")
    assert "if self._selector_sample" not in accept
    assert "self._selector_sampling_accept(" not in accept
    assert accept.index("native_accept_exit(") < accept.index("return accept_len")
    forward = text[text.index("    def forward_batch_generation(") :]
    assert forward.index("native_forward_enter(") < forward.index(
        "self._validate_phase1_sampling_support"
    )
    prewarm = text[
        text.index("    def prewarm_sampling(") : text.index("    def _maybe_build_draft_sampler(")
    ]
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
    install_support(tmp_path)
    evidence = tmp_path / "patch"
    write = Path.write_bytes

    def guarded_write(target, data):
        if target == path:
            assert (evidence / "original.py").read_bytes() == source
            assert (evidence / "candidate.py").read_bytes() == data
            assert (evidence / "implementation.py").exists()
            assert (evidence / "patch.json").exists()
            for relative, support_bytes in support_data().values():
                assert (evidence / "supporting-source" / relative).read_bytes() == support_bytes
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
    install_support(tmp_path)
    evidence = tmp_path / "patch"
    evidence.mkdir()
    with pytest.raises(FileExistsError):
        patch.apply_native_worker_patch(evidence, package_root=tmp_path)
    monkeypatch.setitem(sys.modules, patch.MODULE, object())
    with pytest.raises(ValueError, match="precede importing"):
        patch.apply_native_worker_patch(tmp_path / "other", package_root=tmp_path)
    assert path.read_bytes() == source


def test_child_binding_requires_both_exact_patches_and_shared_callable(
    source,
    tmp_path,
    monkeypatch,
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
    worker = SimpleNamespace(
        __file__=str(worker_file),
        compute_dflash_sampling_correct_drafts_and_bonus=callable_identity,
    )
    utils = SimpleNamespace(
        __file__=str(utils_file), compute_dflash_sampling_correct_drafts_and_bonus=callable_identity
    )
    modules = {patch.MODULE: worker, patch.verifier.MODULE: utils}
    for name, (relative, data) in support_data().items():
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        modules[name] = SimpleNamespace(__file__=str(path))
    monkeypatch.setattr(patch.importlib, "import_module", modules.__getitem__)
    assert patch._bindings() is worker
    support_path = Path(modules[patch.EAGER_MODULE].__file__)
    original_support = support_path.read_bytes()
    support_path.write_bytes(original_support + b"\n")
    with pytest.raises(ValueError, match="live supporting source"):
        patch._bindings()
    support_path.write_bytes(original_support)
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

    def __add__(self, other):
        return Tensor(self.array + other, device=self.device)

    def to(self, dtype):
        return Tensor(self.array.astype(dtype), device=self.device)

    def view(self, *shape):
        return Tensor(self.array.reshape(*shape), device=self.device)

    def copy_(self, value):
        self.array[...] = value.array
        return self

    def fill_(self, value):
        self.array.fill(value)
        return self

    def scatter_(self, dim, index, source):
        np.put_along_axis(self.array, index.array, source.array, axis=dim)
        return self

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
    tensor = Tensor([1.0, np.nan], dtype=np.float32)
    context = {"requests": [{"rid": "test", "output_ids": [2]}]}
    recorder.write(
        "raw",
        {"probabilities": tensor, "valid": Tensor([False]), "nested": {"ids": Tensor([4, 5])}},
        context,
    )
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


def test_lossless_stored_recorder_preserves_all_nested_fields_and_hashes(tmp_path, monkeypatch):
    historical = Path(
        "runs/native-verifier-retrieved-complete/20261003-220505-a6e4e524/"
        "evidence/historical-Pass00019-top20-p95/inputs.npz"
    )
    if not historical.exists():
        pytest.skip("actual full-width native component input not cached")
    with np.load(historical, allow_pickle=False) as archive:
        logits = archive["logits"].copy()
        temperatures = archive["temperatures"].copy()
    assert logits.shape == (8, 248320) and logits.dtype == np.float32
    candidate_ids = np.arange(28, dtype=np.int64).reshape(1, 7, 4)
    q_rows = np.full((1, 7, 4), 0.25, dtype=np.float32)
    payload = {
        "raw_adjusted_logits": Tensor(logits),
        "selector_proposal_sample": (Tensor(candidate_ids), Tensor(q_rows)),
        "sampling_info": {
            "temperatures": Tensor(temperatures),
            "top_ks": Tensor([20], dtype=np.int32),
            "sampling_seed": None,
        },
        "failure": {
            "probabilities": Tensor([np.nan, -0.0], dtype=np.float32),
            "valid": Tensor([False], dtype=np.bool_),
            "detail": float("inf"),
        },
        "verifier_route": "native-target-match",
    }
    context = {"request_ids": ["request"], "requests": [{"output_ids": [2]}]}
    stored, compressed = (
        patch.EvidenceRecorder(tmp_path / "stored"),
        patch.EvidenceRecorder(tmp_path / "compressed"),
    )
    stored.write("accept_entry", payload, context)
    with monkeypatch.context() as scoped:
        scoped.setattr(patch.np, "savez", np.savez_compressed)
        compressed.write("accept_entry", payload, context)
    left = json.loads((stored.root / "000000-accept_entry.json").read_text())
    right = json.loads((compressed.root / "000000-accept_entry.json").read_text())
    left_path = stored.root / left["arrays_file"]
    right_path = compressed.root / right["arrays_file"]
    assert left["arrays_sha256"] == hashlib.sha256(left_path.read_bytes()).hexdigest()
    assert right["arrays_sha256"] == hashlib.sha256(right_path.read_bytes()).hexdigest()
    assert left["arrays_sha256"] != right["arrays_sha256"]
    assert {k: v for k, v in left.items() if k != "arrays_sha256"} == {
        k: v for k, v in right.items() if k != "arrays_sha256"
    }
    with zipfile.ZipFile(left_path) as archive:
        assert all(info.compress_type == zipfile.ZIP_STORED for info in archive.infolist())
    with zipfile.ZipFile(right_path) as archive:
        assert all(info.compress_type == zipfile.ZIP_DEFLATED for info in archive.infolist())
    with np.load(left_path, allow_pickle=False) as a, np.load(right_path, allow_pickle=False) as b:
        assert set(a.files) == set(b.files)
        for key in a.files:
            assert a[key].dtype == b[key].dtype and a[key].shape == b[key].shape
            assert a[key].tobytes() == b[key].tobytes()

        def check_metadata(node):
            if isinstance(node, dict):
                if "array" in node:
                    value = a[node["array"]]
                    assert list(value.shape) == node["shape"]
                    assert str(value.dtype) == node["dtype"]
                    assert hashlib.sha256(value.tobytes()).hexdigest() == node["sha256"]
                else:
                    for value in node.values():
                        check_metadata(value)
            elif isinstance(node, list):
                for value in node:
                    check_metadata(value)

        check_metadata(left["payload"])
        assert a["data__raw_adjusted_logits"].tobytes() == logits.tobytes()
        assert a["data__selector_proposal_sample__0"].tobytes() == candidate_ids.tobytes()
        assert a["data__selector_proposal_sample__1"].tobytes() == q_rows.tobytes()
        assert np.isnan(a["data__failure__probabilities"][0])
        assert not bool(a["data__failure__valid"][0])
    assert (stored.root / "events.jsonl").read_bytes() == (
        compressed.root / "events.jsonl"
    ).read_bytes()
    context["requests"][0]["output_ids"].append(7)
    logits[:] = 0
    assert left["context"]["requests"][0]["output_ids"] == [2]
    assert left["payload"]["failure"]["detail"] == {"nonfinite_float": "inf"}


def test_support_source_mismatch_rejected_before_worker_patch_write(source, tmp_path):
    path = tmp_path / patch.RELATIVE
    path.parent.mkdir(parents=True)
    path.write_bytes(source)
    install_support(tmp_path)
    support = tmp_path / patch.SUPPORT_SOURCES[patch.EAGER_MODULE][0]
    support.write_bytes(support.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="supporting source differs"):
        patch.apply_native_worker_patch(tmp_path / "evidence", package_root=tmp_path)
    assert path.read_bytes() == source
    assert not (tmp_path / "evidence").exists()


class EagerRunner:
    def can_run_graph(self, _batch):
        return False


class CandidateSelector:
    pass


class DFlash2DraftModel:
    def __init__(self, selector):
        self.candidate_selector = selector


class Worker:
    def _prewarm_batch_size(self, block_size):
        assert block_size == 8
        return self.prewarm_bs


@pytest.fixture
def live(monkeypatch, tmp_path):
    def runner():
        eager = EagerRunner()
        return SimpleNamespace(
            tp_group=SimpleNamespace(world_size=1),
            tp_size=1,
            decode_cuda_graph_runner=None,
            decode_cuda_graph_captured=False,
            eager_runner=eager,
            prefill_cuda_graph_runner=eager,
            max_running_requests=1,
            model_config=SimpleNamespace(vocab_size=patch.VOCABULARY),
        )

    target, draft = runner(), runner()
    worker = Worker()
    worker._target_worker = SimpleNamespace(model_runner=target, enable_overlap=False)
    worker._draft_worker = SimpleNamespace(model_runner=draft, enable_overlap=False)
    worker.model_runner, worker.draft_model_runner = target, draft
    worker._draft_sampler = worker._selector_sample = worker.lilicorr = None
    worker.selector = CandidateSelector()
    worker.draft_model = DFlash2DraftModel(worker.selector)
    worker.draft_model_runner.model = worker.draft_model
    worker._selector_sampling_enabled = True
    draft.decode_cuda_graph_runner = draft.eager_runner
    worker._lilicorr_sampling_enabled = worker._is_domino = False
    worker.block_size, worker.prewarm_bs, worker.device = 8, 1, "cuda:0"
    worker._draft_block_positions_buf = Tensor([list(range(10, 18))])
    execution = SimpleNamespace(
        kernel=SimpleNamespace(sampling_backend="flashinfer"),
        graph=SimpleNamespace(
            cuda_graph_config=SimpleNamespace(
                decode=SimpleNamespace(backend="disabled"),
                prefill=SimpleNamespace(backend="disabled"),
            )
        ),
        deterministic=SimpleNamespace(
            enable_deterministic_inference=False,
            rl_on_policy_target=None,
        ),
    )
    parallel = SimpleNamespace(
        tp_group=SimpleNamespace(world_size=1), pp_size=1, enable_dp_attention=False
    )
    schedule = SimpleNamespace(disable_overlap_schedule=True)
    spec = SimpleNamespace(
        speculative_accept_threshold_single=1.0,
        speculative_accept_threshold_acc=1.0,
        speculative_algorithm="DFLASH",
        speculative_num_draft_tokens=8,
    )
    memory = {"allocated_bytes.all.current": 100, "allocated_bytes.all.peak": 124}
    torch = SimpleNamespace(
        int32=np.dtype("int32"),
        int64=np.dtype("int64"),
        float32=np.dtype("float32"),
        zeros=lambda shape, dtype, device: Tensor(np.zeros(shape), dtype=dtype, device=device),
        ones=lambda shape, dtype, device: Tensor(np.ones(shape), dtype=dtype, device=device),
        full=lambda shape, fill, dtype, device: Tensor(np.full(shape, fill), dtype, device),
        all=lambda x: Tensor(x.array.all()),
        cuda=SimpleNamespace(
            synchronize=lambda: None,
            reset_peak_memory_stats=lambda: None,
            memory_stats=lambda: memory,
            get_rng_state=lambda: Tensor([9]),
        ),
    )
    calls = []

    def helper(**kwargs):
        calls.append(kwargs)
        return Tensor([7], dtype=np.int32), Tensor([0], dtype=np.int64)

    bindings = SimpleNamespace(
        get_exec=lambda: execution,
        get_parallel=lambda: parallel,
        get_schedule=lambda: schedule,
        get_spec=lambda: spec,
        Backend=SimpleNamespace(DISABLED="disabled"),
        graph_pool_borrow_enabled=lambda: False,
        SIMULATE_ACC_LEN=0.0,
        is_dflash_sampling_verify_available=lambda: True,
        DFlashWorkerV2=Worker,
        torch=torch,
        SamplingBatchInfo=SimpleNamespace,
        SamplingPrewarmResult=SimpleNamespace,
        compute_dflash_sampling_correct_drafts_and_bonus=helper,
    )
    monkeypatch.setattr(patch, "_bindings", lambda: bindings)
    original_import = patch.importlib.import_module

    def import_module(name):
        if name in ("sglang.srt.model_executor.runner", patch.EAGER_MODULE):
            return SimpleNamespace(EagerRunner=EagerRunner)
        if name == "sglang.srt.models.dflash":
            return SimpleNamespace(
                DFlash2DraftModel=DFlash2DraftModel, CandidateSelector=CandidateSelector
            )
        return original_import(name)

    monkeypatch.setattr(patch.importlib, "import_module", import_module)
    monkeypatch.setenv(patch.EVIDENCE_ENV, str(tmp_path / "native"))
    return SimpleNamespace(
        worker=worker,
        bindings=bindings,
        execution=execution,
        parallel=parallel,
        schedule=schedule,
        spec=spec,
        calls=calls,
        root=tmp_path / "native" / f"child-{os.getpid()}",
    )


def records(live):
    return [json.loads(path.read_text()) for path in sorted(live.root.glob("[0-9]*.json"))]


def extracted_function(data, name, namespace, *, owner=None):
    """Compile the actual pinned/generated body; isolate only engine services."""
    nodes = ast.parse(data).body
    if owner is not None:
        nodes = next(
            node for node in nodes if isinstance(node, ast.ClassDef) and node.name == owner
        ).body
    function = copy.deepcopy(
        next(node for node in nodes if isinstance(node, ast.FunctionDef) and node.name == name)
    )
    function.decorator_list = []
    tree = ast.fix_missing_locations(
        ast.Module(
            body=[
                ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
                function,
            ],
            type_ignores=[],
        )
    )
    exec(compile(tree, "actual-pinned-worker-body.py", "exec"), namespace)
    return namespace[name]


def accept_namespace(source, calls, *, accepted):
    torch = SimpleNamespace(
        int32=np.dtype("int32"),
        int64=np.dtype("int64"),
        empty_like=lambda value, dtype: Tensor(np.empty_like(value.array, dtype=dtype)),
        argmax=lambda value, dim: Tensor(np.argmax(value.array, axis=dim)),
    )

    def native(**kwargs):
        calls.append(("native", kwargs))
        return Tensor([accepted], dtype=np.int32), Tensor([19], dtype=np.int64)

    def greedy(**kwargs):
        calls.append(("greedy", kwargs))
        return Tensor([accepted], dtype=np.int32), Tensor([19], dtype=np.int64)

    namespace = dict(
        torch=torch,
        _is_all_greedy=lambda info: info.is_all_greedy,
        is_dflash_sampling_verify_available=lambda: True,
        compute_dflash_sampling_correct_drafts_and_bonus=native,
        compute_dflash_correct_drafts_and_bonus=greedy,
        SpecTpSyncSite=SimpleNamespace(
            DFLASH_SELECTOR="selector", DFLASH_ACCEPT_SAMPLE="sample", DFLASH_ACCEPT_GREEDY="greedy"
        ),
    )
    namespace["_commit_accept"] = extracted_function(source, "_commit_accept", namespace)
    return namespace


@pytest.mark.parametrize("accepted", [0, 3, 7])
def test_actual_patched_selector_block_dispatches_native_and_pinned_commit(
    source,
    monkeypatch,
    accepted,
):
    calls, hooks = [], []
    namespace = accept_namespace(source, calls, accepted=accepted)
    method = extracted_function(
        patch.rewrite_native_worker(source), "_accept_block", namespace, owner="DFlashWorkerV2"
    )
    selector = CandidateSelector()
    candidate_ids = Tensor(np.arange(28).reshape(1, 7, 4), dtype=np.int64)
    q_rows = Tensor(np.full((1, 7, 4), 0.25, dtype=np.float32))

    def forbidden(**_kwargs):
        raise AssertionError("selector acceptance bypassed the native helper")

    worker = SimpleNamespace(
        selector=selector,
        _selector_sample=(candidate_ids, q_rows),
        block_size=8,
        _selector_sampling_accept=forbidden,
        _use_triton_accept_bonus=False,
        _tp_sync=SimpleNamespace(sync=lambda *_args: None),
    )
    monkeypatch.setattr(
        patch, "native_accept_enter", lambda *_args, **kw: hooks.append(("enter", kw))
    )
    monkeypatch.setattr(
        patch, "native_accept_exit", lambda *_args, **kw: hooks.append(("exit", kw))
    )
    candidates = Tensor([[5, 1, 2, 3, 4, 5, 6, 7]], dtype=np.int64)
    logits = Tensor(np.arange(160, dtype=np.float32).reshape(8, 20))
    raw = logits.array.copy()
    info = SimpleNamespace(is_all_greedy=False)
    draft = SimpleNamespace(max_top_k=20, uniform_top_k_value=20)
    result = method(
        worker,
        candidates=candidates,
        next_token_logits=logits,
        sampling_info=info,
        draft_input=draft,
        prefix_lens=Tensor([2]),
        bs=1,
    )
    accept_len, commit_lens, bonus, out_tokens, new_seq_lens, target_predict = result
    assert [kind for kind, _ in calls] == ["native"]
    assert calls[0][1]["candidates"] is candidates
    assert calls[0][1]["next_token_logits"] is logits
    assert calls[0][1]["sampling_info"] is info
    assert accept_len.dtype == np.int32 and accept_len.tolist() == [accepted]
    assert commit_lens.dtype == np.int32 and commit_lens.tolist() == [accepted + 1]
    assert bonus.dtype == np.int64 and bonus.tolist() == [19]
    assert out_tokens.dtype == np.int64
    assert out_tokens.array[0, :accepted].tolist() == candidates.array[0, 1 : accepted + 1].tolist()
    assert out_tokens.array[0, accepted] == 19
    assert new_seq_lens is target_predict is None
    assert np.array_equal(logits.array, raw)
    assert worker.selector is selector
    assert worker._selector_sample[0] is candidate_ids and worker._selector_sample[1] is q_rows
    assert [kind for kind, _ in hooks] == ["enter", "exit"]
    assert hooks[1][1]["out_tokens"] is out_tokens


def test_actual_stock_selector_branch_demonstrates_native_bypass(source):
    calls = []
    namespace = accept_namespace(source, calls, accepted=0)
    method = extracted_function(source, "_accept_block", namespace, owner="DFlashWorkerV2")

    def selector_accept(**kwargs):
        calls.append(("selector", kwargs))
        return Tensor([0], dtype=np.int32), Tensor([19], dtype=np.int64)

    worker = SimpleNamespace(
        selector=CandidateSelector(),
        _selector_sample=("candidate_ids", "q_rows"),
        _selector_sampling_accept=selector_accept,
        _tp_sync=SimpleNamespace(sync=lambda *_args: None),
    )
    method(
        worker,
        candidates=Tensor([[5, 1, 2, 3, 4, 5, 6, 7]], dtype=np.int64),
        next_token_logits=Tensor(np.zeros((8, 20), np.float32)),
        sampling_info=SimpleNamespace(is_all_greedy=False),
        draft_input=SimpleNamespace(max_top_k=20, uniform_top_k_value=20),
        prefix_lens=Tensor([2]),
        bs=1,
    )
    assert [kind for kind, _ in calls] == ["selector"]


def test_actual_patched_all_greedy_keeps_original_acceptance_branch(source, monkeypatch):
    calls = []
    namespace = accept_namespace(source, calls, accepted=3)
    method = extracted_function(
        patch.rewrite_native_worker(source), "_accept_block", namespace, owner="DFlashWorkerV2"
    )
    monkeypatch.setattr(patch, "native_accept_enter", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(patch, "native_accept_exit", lambda *_args, **_kwargs: None)
    worker = SimpleNamespace(
        selector=CandidateSelector(),
        _selector_sample=None,
        block_size=8,
        _use_triton_accept_bonus=False,
        _tp_sync=SimpleNamespace(sync=lambda *_args: None),
    )
    logits = Tensor(np.arange(160, dtype=np.float32).reshape(8, 20))
    result = method(
        worker,
        candidates=Tensor([[5, 1, 2, 3, 4, 5, 6, 7]], dtype=np.int64),
        next_token_logits=logits,
        sampling_info=SimpleNamespace(is_all_greedy=True),
        draft_input=SimpleNamespace(max_top_k=1, uniform_top_k_value=1),
        prefix_lens=Tensor([2]),
        bs=1,
    )
    assert [kind for kind, _ in calls] == ["greedy"]
    assert result[0].tolist() == [3] and result[1].tolist() == [4]
    assert result[2].tolist() == [19] and result[3].array[0, :4].tolist() == [1, 2, 3, 19]
    assert calls[0][1]["target_predict"].tolist() == [[19] * 8]


def test_valid_warmup_uses_real_metadata_two_routes_and_full_chain(live):
    result = patch.prewarm_native_worker(live.worker)
    assert len(live.calls) == 4
    assert [int(call["sampling_info"].top_ks.item()) for call in live.calls] == [
        20,
        20,
        patch.verifier.TOP_K_ALL,
        patch.verifier.TOP_K_ALL,
    ]
    assert [call["sampling_info"].need_top_k_sampling for call in live.calls] == [
        True,
        True,
        False,
        False,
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


@pytest.mark.parametrize(
    "location,field,value",
    [
        ("worker", "prewarm_bs", 2),
        ("worker", "selector", object()),
        ("worker", "lilicorr", object()),
        ("worker", "_lilicorr_sampling_enabled", True),
        ("worker", "_is_domino", True),
        ("worker", "_draft_sampler", object()),
        ("worker", "block_size", 7),
        ("parallel", "pp_size", 2),
        ("parallel", "enable_dp_attention", True),
        ("schedule", "disable_overlap_schedule", False),
        ("spec", "speculative_accept_threshold_acc", 0.9),
        ("spec", "speculative_algorithm", "OTHER"),
        ("bindings", "SIMULATE_ACC_LEN", 4.0),
        ("bindings", "SIMULATE_ACC_LEN", float("nan")),
    ],
)
def test_live_guards_retain_facts_then_reject_before_warmup(live, location, field, value):
    if field == "block_size":
        live.worker._prewarm_batch_size = lambda _: 1
    setattr(getattr(live, location), field, value)
    with pytest.raises(ValueError):
        patch.prewarm_native_worker(live.worker)
    assert not live.calls
    assert any(r["stage"] == "runtime_audit" for r in records(live))


@pytest.mark.parametrize(
    "change",
    [
        "target_tp",
        "draft_tp",
        "overlap",
        "decode_runner",
        "decode_captured",
        "prefill_runner",
        "capacity",
        "vocabulary",
        "backend",
        "deterministic",
        "rl",
        "graph",
    ],
)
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


def test_disabled_graphs_accept_exact_eager_placeholder_identity(live):
    result = patch.prewarm_native_worker(live.worker)
    assert result.sampling_input_bytes > 0
    facts = next(
        record["payload"] for record in records(live) if record["stage"] == "runtime_audit"
    )
    assert facts["graph_runners"][0]["decode_type"] == "NoneType"
    draft = facts["graph_runners"][1]
    assert draft["decode_type"] == "EagerRunner"
    assert draft["decode_qualified_type"].endswith(".EagerRunner")
    assert draft["decode_eager_or_none"] and draft["decode_eager_identity"]
    assert not draft["decode_captured"]
    assert facts["selector_present"] and facts["selector_exact_class"]
    assert facts["selector_bound_to_draft"] and facts["draft_runner_identity"]
    assert facts["stochastic_verifier_route"] == "native-target-match"
    assert facts["selector_acceptance_enabled"] is False


@pytest.mark.parametrize("where", ["decode", "prefill"])
@pytest.mark.parametrize("kind", ["subclass", "same_class_wrong_identity", "unknown"])
def test_uncaptured_unknown_subclass_or_unbound_eager_runner_is_rejected(live, where, kind):
    class EagerSubclass(EagerRunner):
        pass

    runner = live.worker.draft_model_runner
    value = (
        EagerSubclass()
        if kind == "subclass"
        else (EagerRunner() if kind == "same_class_wrong_identity" else object())
    )
    setattr(runner, where + "_cuda_graph_runner", value)
    with pytest.raises(ValueError, match="cuda_graph_enabled"):
        patch.prewarm_native_worker(live.worker)
    assert not live.calls


@pytest.mark.parametrize(
    "fault",
    [
        "missing",
        "disabled",
        "wrong_selector_class",
        "selector_subclass",
        "unbound_selector",
        "wrong_draft_class",
        "draft_subclass",
        "runner_model",
    ],
)
def test_selector_proposal_class_and_bindings_fail_closed(live, fault):
    worker = live.worker
    if fault == "missing":
        worker.selector = None
    elif fault == "disabled":
        worker._selector_sampling_enabled = False
    elif fault == "wrong_selector_class":
        worker.selector = worker.draft_model.candidate_selector = object()
    elif fault == "selector_subclass":

        class SelectorSubclass(CandidateSelector):
            pass

        worker.selector = worker.draft_model.candidate_selector = SelectorSubclass()
    elif fault == "unbound_selector":
        worker.draft_model.candidate_selector = CandidateSelector()
    elif fault == "wrong_draft_class":
        worker.draft_model = SimpleNamespace(candidate_selector=worker.selector)
        worker.draft_model_runner.model = worker.draft_model
    elif fault == "draft_subclass":

        class DraftSubclass(DFlash2DraftModel):
            pass

        worker.draft_model = DraftSubclass(worker.selector)
        worker.draft_model_runner.model = worker.draft_model
    elif fault == "runner_model":
        worker.draft_model_runner.model = DFlash2DraftModel(worker.selector)
    with pytest.raises(ValueError, match="pinned DFlash2 selector proposal binding"):
        patch.prewarm_native_worker(worker)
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
        Tensor([2], dtype=np.int32),
        Tensor([3], dtype=np.int64),
    )
    with pytest.raises(ValueError, match="full declared chain"):
        patch.prewarm_native_worker(live.worker)
    outcome = [r for r in records(live) if r["stage"] == "warmup_outcome"]
    assert len(outcome) == 1
    arrays = np.load(live.root / outcome[0]["arrays_file"], allow_pickle=False)
    assert arrays["data__accept_len"].tolist() == [2]


def make_batch(*, greedy=False, extend=False):
    return SimpleNamespace(
        reqs=[
            SimpleNamespace(
                rid="request-1", origin_input_ids=[2, 3], output_ids=[5], require_reasoning=False
            )
        ],
        return_logprob=True,
        forward_mode=SimpleNamespace(
            is_extend=lambda: extend,
            is_decode=lambda: not extend,
            name="EXTEND" if extend else "DECODE",
        ),
        sampling_info=SimpleNamespace(is_all_greedy=greedy),
        is_extend_in_batch=False,
        seq_lens=Tensor([2]),
        req_pool_indices=Tensor([0]),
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
    with pytest.raises(ValueError, match="pinned DFlash2 selector proposal binding"):
        patch.native_forward_enter(live.worker, make_batch())
    assert records(live)[-1]["stage"] == "runtime_audit"


def test_accept_anchor_and_commit_frontier_are_observed(live):
    patch.prewarm_native_worker(live.worker)
    patch.native_forward_enter(live.worker, make_batch())
    candidates = Tensor([[5, 1, 2, 3, 4, 5, 6, 7]])
    info = SimpleNamespace(
        is_all_greedy=False,
        is_any_greedy=False,
        need_top_k_sampling=True,
        need_top_p_sampling=True,
        need_min_p_sampling=False,
        sampling_seed=None,
        temperatures=Tensor([[1.0]], dtype=np.float32),
        top_ks=Tensor([20], dtype=np.int32),
        top_ps=Tensor([0.95], dtype=np.float32),
        min_ps=Tensor([0.0], dtype=np.float32),
    )
    kwargs = dict(
        candidates=candidates,
        next_token_logits=Tensor([[0.0] * 4] * 8),
        sampling_info=info,
        prefix_lens=Tensor([2]),
        bs=1,
    )
    live.worker._selector_sample = (Tensor([[1, 2, 3]]), Tensor([[0.2, 0.3, 0.5]]))
    patch.native_accept_enter(live.worker, **kwargs)
    entry = [r for r in records(live) if r["stage"] == "accept_entry"][-1]
    assert entry["payload"]["sampling_info"]["need_top_k_sampling"] is True
    assert entry["payload"]["verifier_route"] == "native-target-match"
    assert len(entry["payload"]["selector_proposal_sample"]) == 2
    arrays = np.load(live.root / entry["arrays_file"], allow_pickle=False)
    assert arrays["data__sampling_info__top_ks"].tolist() == [20]
    patch.native_accept_exit(
        live.worker,
        candidates=candidates,
        accept_len=Tensor([2]),
        bonus=Tensor([9]),
        commit_lens=Tensor([3]),
        out_tokens=Tensor([[1, 2, 9, 0, 0, 0, 0, 0]]),
        new_seq_lens=None,
    )
    assert records(live)[-1]["stage"] == "accept_exit"
    candidates.array[0, 0] = 4
    with pytest.raises(ValueError, match="anchor"):
        patch.native_accept_enter(live.worker, **kwargs)
    assert any(r["stage"] == "accept_entry" for r in records(live))


@pytest.mark.parametrize(
    "greedy,sample",
    [(False, None), (False, []), (False, (Tensor([1]),)), (True, (Tensor([1]), Tensor([1.0])))],
)
def test_accept_rejects_missing_or_contradictory_selector_state_after_recording(
    live,
    greedy,
    sample,
):
    patch.prewarm_native_worker(live.worker)
    patch.native_forward_enter(live.worker, make_batch(greedy=greedy))
    live.worker._selector_sample = sample
    info = SimpleNamespace(
        is_all_greedy=greedy,
        is_any_greedy=greedy,
        need_top_k_sampling=not greedy,
        need_top_p_sampling=not greedy,
        need_min_p_sampling=False,
        sampling_seed=None,
        temperatures=Tensor([[1.0]], dtype=np.float32),
        top_ks=Tensor([1 if greedy else 20], dtype=np.int32),
        top_ps=Tensor([1.0 if greedy else 0.95], dtype=np.float32),
        min_ps=Tensor([0.0], dtype=np.float32),
    )
    with pytest.raises(ValueError, match="selector"):
        patch.native_accept_enter(
            live.worker,
            candidates=Tensor([[5, 1, 2, 3, 4, 5, 6, 7]], dtype=np.int64),
            next_token_logits=Tensor(np.zeros((8, 20), np.float32)),
            sampling_info=info,
            prefix_lens=Tensor([2]),
            bs=1,
        )
    entries = [record for record in records(live) if record["stage"] == "accept_entry"]
    assert len(entries) == 1
    assert entries[0]["payload"]["verifier_route"] == (
        "stock-greedy" if greedy else "native-target-match"
    )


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

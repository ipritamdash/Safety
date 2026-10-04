"""CPU installed-wrapper faults; no GPU/kernel correctness claim."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import original_task_observer as observer


class Tensor:
    def __init__(self, value):
        self.value = value
        self.dtype = "torch.float32"
        self.shape = (1, 7, 1)

    def detach(self):
        return self

    def cpu(self):
        return self

    def tolist(self):
        return self.value

    def __getitem__(self, key):
        return self


def installed_worker(monkeypatch):
    binding = object()

    class Selector:
        def sample_path(self):
            pass

    class Draft:
        pass

    class Worker:
        def forward_batch_generation(self, batch):
            return SimpleNamespace(next_token_ids=Tensor([1]), new_seq_lens=None, accept_lens=None)

        def _accept_block(self, **kwargs):
            return tuple(
                Tensor(value) for value in ([1], [2], [15], [[4, 15, 6, 7, 8, 9, 10, 0]])
            ) + (None, None)

        def _selector_sampling_accept(self, **kwargs):
            return None

        def _propose_selector_block(self):
            pass

        def _update_target_mamba_state_after_verify(self, **kwargs):
            pass

    kernel = SimpleNamespace(selector_walk_triton=lambda: None)
    model = SimpleNamespace(
        CandidateSelector=Selector,
        DFlash2DraftModel=Draft,
        selector_walk_triton=kernel.selector_walk_triton,
    )
    dspark = SimpleNamespace(accept_sampling=binding)
    utils = SimpleNamespace(SIMULATE_ACC_LEN=-1.0)
    modules = {
        "sglang.srt.models.dflash": model,
        "sglang.kernels.ops.speculative.dflash": kernel,
        "sglang.kernels.ops.speculative.dspark.dspark_accept": dspark,
        "sglang.srt.speculative.spec_utils": utils,
    }
    monkeypatch.setattr(observer.importlib, "import_module", lambda name: modules[name])
    monkeypatch.setattr(observer, "pin_callable", lambda *a: None)
    monkeypatch.setattr(
        observer.diagnostic,
        "sibling",
        lambda name: SimpleNamespace(
            SGLANG_PINS={
                "srt/speculative/dflash_worker_v2.py": "pin",
                "srt/models/dflash.py": "pin",
                "kernels/ops/speculative/dflash.py": "pin",
            }
        ),
    )
    monkeypatch.setattr(observer.diagnostic, "require_info", lambda info: None)
    module = SimpleNamespace(DFlashWorkerV2=Worker, accept_sampling=binding, SIMULATE_ACC_LEN=-1.0)
    observer.install_worker(module)
    worker = Worker()
    worker.selector, worker.draft_model = Selector(), Draft()
    worker.draft_model.candidate_selector = worker.selector
    worker.draft_model_runner = SimpleNamespace(model=worker.draft_model)
    worker._selector_sampling_enabled = True
    worker._selector_sample = (Tensor([[[4]]]), Tensor([[[1.0]]]))
    worker._is_domino = False
    worker.lilicorr = None
    worker._draft_block_positions_buf = Tensor([list(range(2, 10))])
    monkeypatch.setattr(observer, "_CONTEXT", {"requests": [{"rid": "case"}]})
    monkeypatch.setattr(observer, "_BLOCK", None)
    return worker


def test_installed_accept_wrapper_keeps_real_tuple_order(monkeypatch):
    records = []
    monkeypatch.setattr(observer, "record", lambda stage, payload: records.append((stage, payload)))
    worker = installed_worker(monkeypatch)
    worker._accept_block(
        candidates=Tensor([[3, 4, 5, 6, 7, 8, 9, 10]]),
        prefix_lens=Tensor([2]),
        sampling_info=object(),
    )
    payload = next(p for stage, p in records if stage == "accept_exit")
    assert payload["accept_len"] == [1]
    assert payload["commit_lens"] == [2]
    assert payload["bonus"] == [15]
    assert payload["out_tokens"] == [[4, 15, 6, 7, 8, 9, 10, 0]]
    assert observer._BLOCK is None


def test_installed_accept_archive_fault_clears_block_preserves_primary(monkeypatch):
    monkeypatch.setattr(observer, "record", lambda *a: None)
    worker = installed_worker(monkeypatch)
    primary = OSError("accept entry disk failed")

    def fail(stage, payload):
        if stage in {"accept_entry", "block_failure"}:
            raise primary

    monkeypatch.setattr(observer, "record", fail)
    with pytest.raises(OSError) as caught:
        worker._accept_block(
            candidates=Tensor([[3, 4, 5, 6, 7, 8, 9, 10]]),
            prefix_lens=Tensor([2]),
            sampling_info=object(),
        )
    assert caught.value is primary and observer._BLOCK is None


def test_task_hook_requires_engine_not_yet_imported(monkeypatch):
    monkeypatch.setitem(sys.modules, "sglang.srt.speculative.dflash_worker_v2", object())
    with pytest.raises(ValueError, match="precede engine imports"):
        observer.install()

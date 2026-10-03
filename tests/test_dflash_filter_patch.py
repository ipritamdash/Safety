"""Candidate source guards, archived scope, and transform wiring on CPU.

The CPU tensor shim checks data flow, not FlashInfer kernel correctness. The
separate production transform probe must establish actual native support rules.
"""

import ast
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from specdec_robustness import dflash_filter_patch as patch

PINNED = Path(
    "runs/upstream-engine/e00930c5489053f26d86b179cee0d087f846acbb/"
    "srt/speculative/dflash_utils.py"
)


@pytest.fixture
def source():
    if not PINNED.exists():
        pytest.skip("pinned upstream copy not cached")
    return PINNED.read_bytes()


def test_exact_source_rewrite_changes_only_probability_builder(source):
    candidate = patch.rewrite_filter(source)
    assert patch.git_blob(candidate) == patch.CANDIDATE_BLOB
    before, after = ast.parse(source), ast.parse(candidate)
    before.body = [
        node for node in before.body
        if not isinstance(node, ast.FunctionDef)
        or node.name != "build_dflash_verify_target_probs"
    ]
    after.body = [
        node for node in after.body
        if not isinstance(node, ast.FunctionDef)
        or node.name != "build_dflash_verify_target_probs"
    ]
    assert ast.dump(before) == ast.dump(after)
    with pytest.raises(ValueError, match="already modified"):
        patch.rewrite_filter(candidate)


def test_candidate_hash_is_enforced(source, monkeypatch):
    monkeypatch.setattr(patch, "CANDIDATE_BLOB", "0" * 40)
    with pytest.raises(ValueError, match="declared hash"):
        patch.rewrite_filter(source)


def test_apply_archives_source_and_declares_scope(source, tmp_path):
    path = tmp_path / patch.RELATIVE
    path.parent.mkdir(parents=True)
    path.write_bytes(source)
    evidence = tmp_path / "evidence"
    result = patch.apply_dflash_filter_alignment(evidence, package_root=tmp_path)
    assert (evidence / "original.py").read_bytes() == source
    assert (evidence / "candidate.py").read_bytes() == path.read_bytes()
    assert json.loads((evidence / "patch.json").read_text()) == result
    assert result["patched_blob"] == patch.CANDIDATE_BLOB
    assert result["full_model_validated"] is False
    assert result["target_decode_source_changed"] is False
    assert result["required_sampling_backend"] == "flashinfer"
    assert result["required_filter_apply_order"] == "joint"
    assert result["required_min_p"] == 0.0
    assert "torch.topk" in (evidence / "change.diff").read_text()
    with pytest.raises(ValueError, match="already modified"):
        patch.apply_dflash_filter_alignment(tmp_path / "second", package_root=tmp_path)
    assert not (tmp_path / "second").exists()


def test_refuses_different_source_and_imported_module(tmp_path, monkeypatch):
    path = tmp_path / patch.RELATIVE
    path.parent.mkdir(parents=True)
    path.write_bytes(b"# unrelated source\n")
    with pytest.raises(ValueError, match="different or already modified"):
        patch.apply_dflash_filter_alignment(tmp_path / "evidence", package_root=tmp_path)
    assert path.read_bytes() == b"# unrelated source\n"
    assert not (tmp_path / "evidence").exists()
    monkeypatch.setitem(sys.modules, patch.MODULE, object())
    with pytest.raises(ValueError, match="precede importing"):
        patch.apply_dflash_filter_alignment(tmp_path / "evidence", package_root=tmp_path)


def test_existing_evidence_is_not_overwritten(source, tmp_path):
    path = tmp_path / patch.RELATIVE
    path.parent.mkdir(parents=True)
    path.write_bytes(source)
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    with pytest.raises(FileExistsError):
        patch.apply_dflash_filter_alignment(evidence, package_root=tmp_path)
    assert path.read_bytes() == source


class Tensor(np.ndarray):
    """Only the tensor operations used by NEW_FUNCTION, on CPU arrays."""

    def masked_fill(self, mask, value):
        return tensor(np.where(mask, value, self))

    def sum(self, dim=None, keepdim=False):
        return tensor(np.asarray(self).sum(axis=dim, keepdims=keepdim))

    def view(self, *shape):
        return self.reshape(*shape)

    def contiguous(self):
        return self


def tensor(value):
    return np.ndarray.view(np.asarray(value, dtype=np.float64), Tensor)


@pytest.mark.parametrize("sparse", [False, True])
@pytest.mark.parametrize("masses,top_k,top_p,support", [
    ([0.4, 0.3, 0.2, 0.1], 2, 0.55, [1, 1, 0, 0]),
    ([0.4, 0.3, 0.2, 0.1], 2, 1.0, [1, 1, 0, 0]),
    ([0.4, 0.3, 0.2, 0.1], 4, 0.55, [1, 1, 0, 0]),
    ([0.4, 0.3, 0.2, 0.1], 4, 1.0, [1, 1, 1, 1]),
    ([0.4, 0.2, 0.2, 0.2], 2, 0.7, [1, 1, 1, 1]),
    ([0.125] * 8, 3, 0.6, [1] * 8),
])
def test_filters_receive_original_probs_and_keep_no_topk_path(
    masses, top_k, top_p, support, sparse,
):
    original = tensor([masses])
    calls = []

    def topk(p, ks):
        calls.append(("k", np.asarray(p).copy()))
        ranks = (p[:, None, :] > p[:, :, None]).sum(dim=-1)
        q = p.masked_fill(ranks >= ks[:, None], 0)
        return q / q.sum(dim=-1, keepdim=True)

    def topp(p, ps):
        calls.append(("p", np.asarray(p).copy()))
        greater = p[:, None, :] > p[:, :, None]
        mass = (greater * p[:, None, :]).sum(dim=-1)
        q = p.masked_fill(mass >= ps[:, None], 0)
        return q / q.sum(dim=-1, keepdim=True)

    def softmax(logits, dim):
        weights = np.exp(logits)
        return weights / weights.sum(dim=dim, keepdim=True)

    namespace = {
        "torch": SimpleNamespace(
            repeat_interleave=lambda x, n, dim: tensor(np.repeat(x, n, axis=dim)),
        ),
        "F": SimpleNamespace(softmax=softmax),
        "_dflash_top_k_renorm_prob": topk,
        "_dflash_top_p_renorm_prob": topp,
    }
    exec("from __future__ import annotations\n" + patch.NEW_FUNCTION, namespace)
    info = SimpleNamespace(
        need_top_k_sampling=top_k < len(masses), need_top_p_sampling=top_p < 1,
        temperatures=tensor([[1.0]]), top_ks=tensor([top_k]), top_ps=tensor([top_p]),
    )
    actual = namespace["build_dflash_verify_target_probs"](
        next_token_logits=np.log(original), sampling_info=info,
        draft_token_num=1, bs=1, max_top_k=top_k,
        uniform_top_k_value=top_k, use_sparse_topk=sparse,
    )
    for _, seen in calls:
        np.testing.assert_allclose(seen, original, rtol=0, atol=1e-15)
    expected = original * tensor([support])
    expected /= expected.sum(dim=-1, keepdim=True)
    np.testing.assert_allclose(actual[0, 0], expected[0], rtol=0, atol=1e-15)

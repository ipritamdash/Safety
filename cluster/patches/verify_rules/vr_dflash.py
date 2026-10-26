"""DFlash hook for the verify rules (SGLang 0.5.21, ``DFlashWorkerV2``).

``--speculative-algorithm DFLASH`` always builds ``DFlashWorkerV2`` (``spec_info.create_worker``;
it drives overlap and non-overlap scheduling alike), and its decode step makes exactly one accept
call, ``self._accept_block(...)`` in ``forward_batch_generation``. That method holds every verify
branch: greedy (Triton or eager, both equal to ``compute_dflash_correct_drafts_and_bonus`` +
``_commit_accept``), sampled (``compute_dflash_sampling_correct_drafts_and_bonus``, i.e.
``tree_speculative_sampling_target_only`` on the linear chain, + ``_commit_accept``) and the
selector / LiLiCorr sampled accept; there is no folded or in-graph accept. ``_accept_block`` is
replaced by one that runs the stock method (for dtypes and devices), then ``vr_core.decide`` per
request, and rebuilds DFlash's ``(accept_len, commit_lens, bonus, out_tokens, new_seq_lens,
target_predict)`` with the stock ``_commit_accept``. Nothing after ``_accept_block`` re-samples or
overwrites the bonus: it becomes ``out_tokens[r, accept_len[r]]`` and the next step's
``bonus_tokens``. ``forward_batch_generation`` is wrapped to keep the batch's requests (it runs in
the scheduler thread, overlap or not).

Rows: ``candidates[r]`` is ``[bonus token of the last step, proposal_1 .. proposal_{B-1}]`` and
``next_token_logits`` row ``r * B + j`` is the target after ``candidates[r, : j + 1]``, after
SGLang's in-place penalty / logit-bias adjustments and before temperature / top-k / top-p (the
stock sampled verify divides by temperature out of place). A row is greedy when its ``top_k <= 1``
(SGLang stores temperature 0 as ``top_k=1``; ``is_all_greedy`` uses the same test): it gets
``sampling=None``; any other row gets its ``temperature`` / ``top_p`` / ``top_k`` as stored.

Drafter logits (SSD, MARS) are supported for the plain DFlash head only: its proposals are the
argmax of the target ``lm_head`` applied to the draft hidden states, at temperature 1, under greedy
and sampled requests alike. Serve with ``SGLANG_DFLASH_EAGER_DRAFT_SAMPLER=1`` so that argmax runs
eagerly in ``_greedy_sample_from_vocab_parallel_head`` (the folded draft-graph sampler keeps no
logits); that method is wrapped to also return the raw logits, computed with the same chunked
matmul, and the proposals must equal their argmax. Domino (``huang2020-domino-b16``) proposes from
a GRU rollout over a block-shared candidate pool and selector / LiLiCorr heads from a candidate
lattice, so they have no full-vocab drafter logits: rules that need them raise there.
"""

import importlib.metadata
import inspect

import torch
import vr_core

SGLANG_VERSION = "0.5.21"
WORKER = "sglang.srt.speculative.dflash_worker_v2"

_reqs = None  # requests of the batch whose decode step is running
_draft_logits = None  # the drafter's raw logits for this step's proposals, [bs * (B - 1), V]
_draft_tokens = None  # the proposals those logits produced, [bs * (B - 1)]


def _check(ok, what):
    version = importlib.metadata.version("sglang")
    if version != SGLANG_VERSION or not ok:
        found = f"found {version}" if version != SGLANG_VERSION else f"{what} has changed"
        raise RuntimeError(
            f"verify-rules DFlash hook was written for sglang {SGLANG_VERSION}, {found}; "
            f"re-check {what} before using it"
        )


def _params(fn):
    return list(inspect.signature(fn).parameters)


def _head_logits(module, hidden_states, lm_head, chunk_size):
    """The logits ``_greedy_sample_from_vocab_parallel_head`` argmaxes, by the same matmuls
    (tp=1)."""
    weight = getattr(lm_head, "weight", None)
    if not module.is_dense_head_weight(weight):
        raise NotImplementedError(
            "verify-rules DFlash hook: drafter logits need a dense target lm_head"
        )
    shard = getattr(lm_head, "shard_indices", None)
    if shard is None:
        step = int(chunk_size)
    else:
        if int(shard.num_added_elements) != 0 or int(shard.org_vocab_start_index) != 0:
            raise NotImplementedError(
                "verify-rules DFlash hook: drafter logits need tp=1 and no added vocab"
            )
        weight = weight[: int(shard.num_org_elements)]
        step = max(int(chunk_size), 1024)  # the stock tp=1 fast path's chunk
    hs = hidden_states if hidden_states.dtype == weight.dtype else hidden_states.to(weight.dtype)
    return torch.cat(
        [torch.matmul(hs[s : s + step], weight.T) for s in range(0, hs.shape[0], step)]
    )


def patch_worker(module):
    cls = module.DFlashWorkerV2
    stock_forward = cls.forward_batch_generation
    stock_accept = cls._accept_block
    stock_sample = cls._greedy_sample_from_vocab_parallel_head
    commit_accept = module._commit_accept
    source = inspect.getsource(module)
    forward_src = inspect.getsource(stock_forward)
    accept_src = inspect.getsource(stock_accept)
    utils_src = inspect.getsource(
        inspect.getmodule(module.compute_dflash_sampling_correct_drafts_and_bonus)
    )
    _check(
        _params(stock_forward)
        == ["self", "batch", "on_publish", "grammar_barrier", "pp_proxy_tensors"]
        and _params(stock_accept)
        == [
            "self",
            "candidates",
            "next_token_logits",
            "sampling_info",
            "draft_input",
            "prefix_lens",
            "bs",
        ]
        and _params(stock_sample) == ["self", "hidden_states", "lm_head", "chunk_size"]
        and source.count("self._accept_block(") == 1
        and "= self._accept_block(" in forward_src
        and source.count("self._greedy_sample_from_vocab_parallel_head(") == 1
        and "draft_tokens[:, 1:].copy_(draft_next)" in forward_src
        and "next_token_ids=out_tokens.reshape(-1)" in forward_src
        and "accept_lens=commit_lens" in forward_src
        and "bonus_tokens=bonus," in forward_src
        and "torch.argmax(next_token_logits, dim=-1)" in accept_src
        and "not _is_all_greedy(sampling_info) and is_dflash_sampling_verify_available()"
        in accept_src
        and "accept_len, bonus = compute_dflash_sampling_correct_drafts_and_bonus(" in accept_src
        and accept_src.count("_commit_accept(candidates, accept_len, bonus)") == 3
        and "return accept_len, commit_lens, bonus, out_tokens, new_seq_lens, target_predict"
        in accept_src
        and "scaled_logits = next_token_logits / expanded_temperature" in utils_src
        and "bonus_tokens[:, None])" in inspect.getsource(commit_accept)
        and "return out_tokens, accept_len.to(torch.int32) + 1" in inspect.getsource(commit_accept),
        "DFlashWorkerV2.forward_batch_generation / _accept_block / _commit_accept",
    )
    if module.SIMULATE_ACC_LEN > 0:
        raise RuntimeError("verify-rules DFlash hook: SGLANG_SIMULATE_ACC_LEN overrides the rule")
    need_draft = vr_core.needs_draft_logits()
    if need_draft and not module.envs.SGLANG_DFLASH_EAGER_DRAFT_SAMPLER.get():
        raise RuntimeError(
            "verify-rules DFlash hook: drafter logits need SGLANG_DFLASH_EAGER_DRAFT_SAMPLER=1 "
            "(the folded draft sampler keeps no drafter logits)"
        )

    def forward_batch_generation(
        self, batch, on_publish=None, grammar_barrier=None, pp_proxy_tensors=None
    ):
        global _reqs, _draft_logits, _draft_tokens
        if module.get_parallel().tp_group.world_size != 1:
            raise RuntimeError("verify-rules DFlash hook is written for tp=1")
        if batch.has_grammar:
            raise RuntimeError(
                "verify-rules DFlash hook: grammar-constrained decoding is not supported"
            )
        if need_draft and (
            self._is_domino or self.selector is not None or self.lilicorr is not None
        ):
            raise NotImplementedError(
                "verify-rules DFlash hook: drafter logits need the plain DFlash head (proposals = "
                "argmax of lm_head(draft hidden)); Domino / selector / LiLiCorr drafts propose "
                "from a rollout or candidate lattice with no full-vocab drafter logits"
            )
        _reqs, _draft_logits, _draft_tokens = batch.reqs, None, None
        try:
            return stock_forward(self, batch, on_publish, grammar_barrier, pp_proxy_tensors)
        finally:
            _reqs, _draft_logits, _draft_tokens = None, None, None

    def _greedy_sample_from_vocab_parallel_head(self, *, hidden_states, lm_head, chunk_size=256):
        global _draft_logits, _draft_tokens
        tokens = stock_sample(
            self, hidden_states=hidden_states, lm_head=lm_head, chunk_size=chunk_size
        )
        if need_draft:
            logits = _head_logits(module, hidden_states, lm_head, chunk_size)
            if not torch.equal(logits.argmax(dim=-1), tokens):
                raise RuntimeError(
                    "verify-rules DFlash hook: recomputed head logits do not match drafts"
                )
            _draft_logits, _draft_tokens = logits, tokens
        return tokens

    def _accept_block(
        self, *, candidates, next_token_logits, sampling_info, draft_input, prefix_lens, bs
    ):
        sampled = vr_core.check_sampling(sampling_info)
        if self._selector_sample is not None:
            raise RuntimeError(
                "verify-rules DFlash hook: selector / LiLiCorr sampled accept (its q comes from a "
                "candidate lattice) is not supported"
            )
        if sampled and not module.is_dflash_sampling_verify_available():
            raise RuntimeError(
                "verify-rules DFlash hook: stock DFlash would verify this sampled batch by greedy "
                "argmax (no sampling-verify kernels on this device)"
            )
        # Stock accept first: its outputs fix the dtypes and devices DFlash expects.
        accept_len, commit_lens, bonus, out_tokens, new_seq_lens, target_predict = stock_accept(
            self,
            candidates=candidates,
            next_token_logits=next_token_logits,
            sampling_info=sampling_info,
            draft_input=draft_input,
            prefix_lens=prefix_lens,
            bs=bs,
        )
        n = int(self.block_size)
        if (target_predict is None) != sampled:
            raise RuntimeError("verify-rules DFlash hook: stock accept took an unexpected branch")
        if (
            _reqs is None
            or len(_reqs) != bs
            or tuple(candidates.shape) != (bs, n)
            or next_token_logits.shape[0] != bs * n
        ):
            raise RuntimeError(
                "verify-rules DFlash hook: batch requests do not match the verify rows"
            )
        logits = next_token_logits.view(bs, n, -1)
        sampling = vr_core.row_sampling(sampling_info, bs, "DFlash") if sampled else [None] * bs
        draft_logits = None
        if need_draft:
            if _draft_logits is None:
                raise RuntimeError(
                    "verify-rules DFlash hook: no drafter logits this step (the eager draft head "
                    "did not run; serve with SGLANG_DFLASH_EAGER_DRAFT_SAMPLER=1)"
                )
            if tuple(_draft_logits.shape) != (bs * (n - 1), logits.shape[-1]):
                raise RuntimeError(
                    "verify-rules DFlash hook: drafter logits are not full-vocab rows"
                )
            # The captured logits must be the ones these proposals came from (their argmax was
            # checked when they were captured), whether the row is greedy or sampled.
            if not torch.equal(
                candidates[:, 1:], _draft_tokens.view(bs, n - 1).to(candidates.dtype)
            ):
                raise RuntimeError("verify-rules DFlash hook: drafter logits do not match drafts")
            draft_logits = _draft_logits.view(bs, n - 1, -1)
        rows = candidates.tolist()
        accepted, bonuses = [], []
        for r in range(bs):
            row_draft = None if draft_logits is None else draft_logits[r]
            a, b = vr_core.decide(
                _reqs[r].rid, rows[r], logits[r], row_draft, hook="dflash", sampling=sampling[r]
            )
            if not 0 <= a <= n - 1:
                raise RuntimeError(f"verify-rules DFlash hook: rule accepted {a} of {n - 1} drafts")
            accepted.append(a)
            bonuses.append(b)
        new_accept = torch.tensor(accepted, dtype=accept_len.dtype, device=accept_len.device)
        new_bonus = torch.tensor(bonuses, dtype=bonus.dtype, device=bonus.device)
        if vr_core.rule().name == "greedy" and (
            new_accept.tolist() != accept_len.tolist() or new_bonus.tolist() != bonus.tolist()
        ):
            raise RuntimeError("verify-rules DFlash hook: greedy rule disagrees with stock DFlash")
        new_out, new_commit = commit_accept(candidates, new_accept, new_bonus)
        if (
            new_out.dtype != out_tokens.dtype
            or new_out.shape != out_tokens.shape
            or new_commit.dtype != commit_lens.dtype
            or new_commit.shape != commit_lens.shape
        ):
            raise RuntimeError(
                "verify-rules DFlash hook: rebuilt outputs differ from stock in type"
            )
        if new_seq_lens is not None:  # the Triton path returns it; eager and sampled leave it None
            new_seq_lens = (prefix_lens + new_commit.to(prefix_lens.dtype)).to(new_seq_lens.dtype)
        return new_accept, new_commit, new_bonus, new_out, new_seq_lens, target_predict

    cls.forward_batch_generation = forward_batch_generation
    cls._greedy_sample_from_vocab_parallel_head = _greedy_sample_from_vocab_parallel_head
    cls._accept_block = _accept_block


HOOKS = {WORKER: patch_worker}

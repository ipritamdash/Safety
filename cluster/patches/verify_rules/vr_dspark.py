"""DSpark hook for the verify rules (SGLang 0.5.21, ``DSparkWorkerV2``).

DSpark's eager accept is the module function ``dspark_verify.accept_draft_tokens``, looked up at
call time by ``TargetVerifyExecutor.accept_and_finalize``. It is replaced by one that runs
``vr_core.decide`` per request and returns DSpark's ``(correct_len, bonus, cap_trim_lens)``.
``accept_draft_tokens`` gets no batch, so ``DSparkWorkerV2._forward_decode`` is wrapped to keep
the running batch's requests (the worker runs in the scheduler thread, overlap or not).

Serve with ``SGLANG_DSPARK_FOLDED_PROPOSAL=0``: the folded path accepts inside the verify CUDA
graph and never calls ``accept_draft_tokens``, and gives no drafter logits under greedy. Unfolded,
the drafter's per-position logits are ``draft_block.corrected_logits`` (the Markov-corrected
logits), which SSD and MARS use. ``accept_draft_tokens`` is also DSpark's sampled seam. A greedy
row (``top_k <= 1``) argmaxes its proposals from those logits; a sampled row draws them from
their softmax at the request's temperature (``dspark_draft.sample_draft_block``), so only greedy
rows are checked against the argmax.
"""

import inspect
import importlib.metadata
import os

import torch

import vr_core

SGLANG_VERSION = "0.5.21"
VERIFY = "sglang.srt.speculative.dspark_components.dspark_verify"
WORKER = "sglang.srt.speculative.dspark_components.dspark_worker_v2"

_reqs = None  # requests of the batch whose decode step is running


def _check(ok, what):
    version = importlib.metadata.version("sglang")
    if version != SGLANG_VERSION or not ok:
        raise RuntimeError(
            f"verify-rules DSpark hook was written for sglang {SGLANG_VERSION}, found {version}; "
            f"re-check {what} before using it"
        )


def patch_worker(module):
    cls = module.DSparkWorkerV2
    stock = cls._forward_decode
    _check(
        list(inspect.signature(stock).parameters) == ["self", "batch", "on_publish", "grammar_barrier"],
        "DSparkWorkerV2._forward_decode",
    )

    def _forward_decode(self, batch, on_publish, grammar_barrier=None):
        global _reqs
        _reqs = batch.reqs
        try:
            return stock(self, batch, on_publish, grammar_barrier)
        finally:
            _reqs = None

    cls._forward_decode = _forward_decode


def patch_verify(module):
    stock = module.accept_draft_tokens
    _check(
        "accept_draft_tokens(" in inspect.getsource(module.TargetVerifyExecutor.accept_and_finalize)
        and "cutoff_layout" in inspect.signature(stock).parameters,
        "dspark_verify.accept_draft_tokens",
    )
    if os.environ.get("SGLANG_DSPARK_FOLDED_PROPOSAL", "") not in ("0", "false", "False"):
        raise RuntimeError("verify-rules DSpark hook needs SGLANG_DSPARK_FOLDED_PROPOSAL=0")

    def accept_draft_tokens(*, candidates, target_logits, draft_block, sampling_info,
                            draft_input, gamma, verify_num_draft_tokens, cutoff_layout=None,
                            fused_argmax=False):
        sampled = vr_core.check_sampling(sampling_info)
        # Stock accept first: its outputs fix the dtypes and devices DSpark expects.
        correct_len, bonus, cap_trim_lens = stock(
            candidates=candidates, target_logits=target_logits, draft_block=draft_block,
            sampling_info=sampling_info, draft_input=draft_input, gamma=gamma,
            verify_num_draft_tokens=verify_num_draft_tokens, cutoff_layout=cutoff_layout,
            fused_argmax=fused_argmax,
        )
        bs, n = candidates.shape
        if _reqs is None or len(_reqs) != bs or n != verify_num_draft_tokens:
            raise RuntimeError("verify-rules DSpark hook: batch requests do not match the verify rows")
        logits = target_logits.view(bs, n, -1)
        draft_logits = None
        if vr_core.needs_draft_logits():
            draft_logits = draft_block.corrected_logits
            if draft_logits is None or draft_logits.shape[-1] != logits.shape[-1]:
                raise RuntimeError("verify-rules DSpark hook: no full-vocab drafter logits")
        verify_lens = (
            [n] * bs if cutoff_layout is None else cutoff_layout.verify_lens.tolist()
        )
        rows_sampling = (
            vr_core.row_sampling(sampling_info, bs, "DSpark") if sampled else [None] * bs
        )
        rows = candidates.tolist()
        accepted, bonuses = [], []
        for r in range(bs):
            length = int(verify_lens[r])
            chain = rows[r][:length]
            row_draft = None
            if draft_logits is not None:
                row_draft = draft_logits[r, : length - 1]
                # A greedy row's drafter logits must be the ones its proposals were argmaxed from.
                if rows_sampling[r] is None and row_draft.argmax(dim=-1).tolist() != chain[1:]:
                    raise RuntimeError("verify-rules DSpark hook: drafter logits do not match drafts")
            a, b = vr_core.decide(_reqs[r].rid, chain, logits[r, :length], row_draft,
                                  hook="dspark", sampling=rows_sampling[r])
            accepted.append(a)
            bonuses.append(b)
        return (
            torch.tensor(accepted, dtype=correct_len.dtype, device=correct_len.device),
            torch.tensor(bonuses, dtype=bonus.dtype, device=bonus.device),
            torch.zeros_like(cap_trim_lens),
        )

    module.accept_draft_tokens = accept_draft_tokens


HOOKS = {VERIFY: patch_verify, WORKER: patch_worker}

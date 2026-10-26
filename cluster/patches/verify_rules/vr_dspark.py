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

import functools
import importlib.metadata
import inspect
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
        found = f"found {version}" if version != SGLANG_VERSION else f"{what} has changed"
        raise RuntimeError(
            f"verify-rules DSpark hook was written for sglang {SGLANG_VERSION}, {found}; "
            f"re-check {what} before using it"
        )


def patch_worker(module):
    cls = module.DSparkWorkerV2
    stock = cls._forward_decode
    _check(
        list(inspect.signature(stock).parameters)
        == ["self", "batch", "on_publish", "grammar_barrier"],
        "DSparkWorkerV2._forward_decode",
    )

    def _forward_decode(self, batch, on_publish, grammar_barrier=None):
        global _reqs
        # accept_and_finalize overwrites the rule's correct_len when SGLANG_SIMULATE_ACC_LEN is set.
        if self._simulate_acc_len > 0:
            raise RuntimeError(
                "verify-rules DSpark hook: SGLANG_SIMULATE_ACC_LEN overrides the rule"
            )
        # Rule state is per process; with tp > 1 every rank would decide on its own.
        if module.get_parallel().tp_group.world_size != 1:
            raise RuntimeError("verify-rules DSpark hook is written for tp=1")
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

    def accept_draft_tokens(
        *,
        candidates,
        target_logits,
        draft_block,
        sampling_info,
        draft_input,
        gamma,
        verify_num_draft_tokens,
        cutoff_layout=None,
        fused_argmax=False,
    ):
        sampled = vr_core.check_sampling(sampling_info)
        # The rule applies the temperature itself, so the stock accept must not scale the logits
        # in place (it builds its probabilities in new buffers in 0.5.21); one row is checked.
        probe = target_logits[0].clone() if sampled else None
        # Stock accept first: its outputs fix the dtypes and devices DSpark expects.
        correct_len, bonus, cap_trim_lens = stock(
            candidates=candidates,
            target_logits=target_logits,
            draft_block=draft_block,
            sampling_info=sampling_info,
            draft_input=draft_input,
            gamma=gamma,
            verify_num_draft_tokens=verify_num_draft_tokens,
            cutoff_layout=cutoff_layout,
            fused_argmax=fused_argmax,
        )
        if probe is not None and not torch.equal(probe, target_logits[0]):
            raise RuntimeError("verify-rules DSpark hook: stock accept changed the target logits")
        bs, n = candidates.shape
        if _reqs is None or len(_reqs) != bs or n != verify_num_draft_tokens:
            raise RuntimeError(
                "verify-rules DSpark hook: batch requests do not match the verify rows"
            )
        logits = target_logits.view(bs, n, -1)
        draft_logits = None
        if vr_core.needs_draft_logits():
            draft_logits = draft_block.corrected_logits
            if draft_logits is None or draft_logits.shape[-1] != logits.shape[-1]:
                raise RuntimeError("verify-rules DSpark hook: no full-vocab drafter logits")
        verify_lens = [n] * bs if cutoff_layout is None else cutoff_layout.verify_lens.tolist()
        rows_sampling = (
            vr_core.row_sampling(sampling_info, bs, "DSpark") if sampled else [None] * bs
        )
        rows = candidates.tolist()
        stock_probs = functools.lru_cache(maxsize=1)(
            lambda: (
                _stock_target_probs(target_logits, sampling_info, draft_input, bs, n),
                _stock_draft_probs(draft_block),
            )
        )
        accepted, bonuses = [], []
        for r in range(bs):
            length = int(verify_lens[r])
            chain = rows[r][:length]
            row_draft = None
            if draft_logits is not None:
                row_draft = draft_logits[r, : length - 1]
                # A greedy row's drafter logits must be the ones its proposals were argmaxed from.
                if rows_sampling[r] is None and row_draft.argmax(dim=-1).tolist() != chain[1:]:
                    raise RuntimeError(
                        "verify-rules DSpark hook: drafter logits do not match drafts"
                    )
            extra = None
            if rows_sampling[r] is not None:
                extra = functools.partial(
                    _stock_view,
                    stock_probs,
                    r,
                    chain,
                    logits[r, :length],
                    draft_block,
                    rows_sampling[r],
                    int(correct_len[r]),
                )
            a, b = vr_core.decide(
                _reqs[r].rid,
                chain,
                logits[r, :length],
                row_draft,
                hook="dspark",
                sampling=rows_sampling[r],
                extra=extra,
            )
            if not 0 <= a <= length - 1:
                raise RuntimeError(
                    f"verify-rules DSpark hook: rule accepted {a} of {length - 1} drafts"
                )
            accepted.append(a)
            bonuses.append(b)
        new_len = torch.tensor(accepted, dtype=correct_len.dtype, device=correct_len.device)
        new_bonus = torch.tensor(bonuses, dtype=bonus.dtype, device=bonus.device)
        if vr_core.rule().name == "greedy" and (
            new_len.tolist() != correct_len.tolist() or new_bonus.tolist() != bonus.tolist()
        ):
            raise RuntimeError("verify-rules DSpark hook: greedy rule disagrees with stock DSpark")
        # cap_trim_lens counts drafts stock accepted past the cutoff (added to block_accept_lens,
        # a metric). The rule never sees those drafts, so stock's count is kept only for rows
        # where the rule accepted what stock did.
        new_trim = torch.where(
            new_len == correct_len, cap_trim_lens, torch.zeros_like(cap_trim_lens)
        )
        return new_len, new_bonus, new_trim

    module.accept_draft_tokens = accept_draft_tokens


def _stock_target_probs(target_logits, sampling_info, draft_input, bs, n):
    """The target probabilities stock DSpark's sampled accept builds (``_accept_sampling_core``),
    with the functions its module uses."""
    import sglang.kernels.ops.speculative.dspark.dspark_accept as A

    if not sampling_info.need_top_k_sampling and not sampling_info.need_top_p_sampling:
        return A.SoftmaxTemp.execute(
            logits=target_logits,
            temperatures=sampling_info.temperatures,
            rows_per_request=n,
        ).view(bs, n, -1)
    return A.build_dflash_verify_target_probs(
        next_token_logits=target_logits,
        sampling_info=sampling_info,
        draft_token_num=n,
        bs=bs,
        max_top_k=draft_input.max_top_k,
        uniform_top_k_value=draft_input.uniform_top_k_value,
    )


def _stock_draft_probs(draft_block):
    """The drafter probabilities stock DSpark's sampled accept builds (``accept_draft_tokens``)."""
    import sglang.kernels.ops.speculative.dspark.dspark_accept as A

    bs, rows, vocab = draft_block.corrected_logits.shape
    return A.SoftmaxTemp.execute(
        logits=draft_block.corrected_logits.reshape(bs * rows, vocab),
        temperatures=draft_block.temperatures,
        rows_per_request=rows,
    ).view(bs, rows, vocab)


def _stock_view(stock_probs, r, chain, row_logits, draft_block, sampling, stock_accepted):
    """Trace fields for one sampled row: stock's accept count on the same inputs, and at each
    proposal d stock's target p(d) and drafter q(d) (the exact values its kernel reads, unrounded:
    the kernel rejects any q outside (0, 1]) and the rule's processed target p(d)."""
    drafts = torch.tensor(chain[1:], device=row_logits.device)
    pos = torch.arange(len(chain) - 1, device=row_logits.device)
    target_probs, draft_probs = stock_probs()
    p_stock = target_probs[r, : len(chain) - 1][pos, drafts]
    q = draft_probs[r, : len(chain) - 1][pos.to(draft_probs.device), drafts.to(draft_probs.device)]
    processor = vr_core.rule().processor(sampling, row_logits.shape[-1])
    p_rule = torch.softmax(processor(None, row_logits[:-1].float().clone()), dim=-1)[pos, drafts]
    return {
        "stock_accepted": stock_accepted,
        "p_stock": p_stock.tolist(),
        "p_rule": p_rule.tolist(),
        "q": q.tolist(),
    }


HOOKS = {VERIFY: patch_verify, WORKER: patch_worker}

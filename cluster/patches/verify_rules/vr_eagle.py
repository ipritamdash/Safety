"""EAGLE / EAGLE2 / EAGLE3 hook for the verify rules (SGLang 0.5.21, ``EAGLEWorkerV2``).

``EAGLEWorkerV2.verify`` calls ``eagle_worker_common.run_eagle_verify``, which gets its accept
decision from the module-global ``eagle_sample`` (imported by name from ``eagle_utils``). Both
its branches live there: greedy (``verify_tree_greedy_func``) and sampled
(``tree_speculative_sampling_target_only``). ``eagle_worker_common.eagle_sample`` is replaced by
one that runs the stock function first (it applies penalties, logit bias and the grammar mask to
the target logits in place, and fixes the output dtypes and devices), then ``vr_core.decide`` per
request, and writes ``(predict, accept_lens, accept_index)`` in the stock layout. Downstream,
``run_eagle_verify`` only reads them (``predict[accept_index]``, bonus at ``accept_lens - 1``), so
the rule's bonus is committed as is. ``EAGLEWorkerV2.verify`` is wrapped to pass the batch in; a
call from anywhere else (multi-layer EAGLE, UNO, standalone, NGRAM never reaches it) raises.

Serve with ``--speculative-eagle-topk 1`` (chain), ``--speculative-num-draft-tokens`` =
``--speculative-num-steps`` + 1, no adaptive steps, no rejection sampling, TP = PP = 1. Rules that
need the drafter's logits (SSD, MARS) also need ``--disable-cuda-graph``: the draft and draft-extend
CUDA graphs return only token ids. Eager, the drafter's logits for proposal 1 come from the
previous draft-extend (prefill or decode) and those for proposals 2..K from ``draft_forward``'s
steps; EAGLE3's drafter scores its hot vocabulary only, so its logits are scattered through
``hot_token_id`` into the target vocabulary with ``-inf`` elsewhere.
"""

import contextlib
import importlib.metadata
import inspect

import torch
import vr_core

SGLANG_VERSION = "0.5.21"
COMMON = "sglang.srt.speculative.eagle_worker_common"
WORKER = "sglang.srt.speculative.eagle_worker_v2"

_batch = None  # batch whose EAGLEWorkerV2.verify is running
_first = {}  # rid -> (req, drafter logits of its next first proposal), from the last draft-extend
_draft = (
    None  # (verify_input, rids, raw drafter logits [bs, K, Vd], hot_token_id) of the last draft
)
_hot_checked = None  # the hot_token_id tensor whose mapping has passed _check_hot_mapping


def _check(ok, what):
    version = importlib.metadata.version("sglang")
    if version != SGLANG_VERSION or not ok:
        found = f"found {version}" if version != SGLANG_VERSION else f"{what} has changed"
        raise RuntimeError(
            f"verify-rules EAGLE hook was written for sglang {SGLANG_VERSION}, {found}; "
            f"re-check {what} before using it"
        )


def _fail(what):
    raise RuntimeError(f"verify-rules EAGLE hook: {what}")


def _check_chain(verify_input, batch, logits, accept_index, bs, n):
    if verify_input.tree_topk != 1 or n != verify_input.spec_steps + 1 or n < 2:
        _fail("only the chain (topk 1, num_draft_tokens = num_steps + 1 >= 2) is supported")
    if len(batch.reqs) != bs or tuple(accept_index.shape) != (bs, n) or logits.shape[0] != bs * n:
        _fail("batch requests, verify rows and logits do not match")
    chain_index = [[r * n + j for j in range(n)] for r in range(bs)]
    chain_next = [list(range(1, n)) + [-1] for _ in range(bs)]
    if (
        verify_input.retrieve_index.reshape(bs, n).tolist() != chain_index
        or verify_input.retrieve_next_token.reshape(bs, n).tolist() != chain_next
        or verify_input.retrieve_next_sibling.reshape(bs, n).tolist() != [[-1] * n] * bs
    ):
        _fail("the verify tree is not a chain")


def _check_hot_mapping(hot, width, vocab):
    """Validate the drafter's draft-to-target mapping on the same three clauses as the loader.

    ``hot_token_id`` decides which target token each draft logit column denotes, and it is derived
    from ``d2t``, a required tensor of the draft state dict -- so it is chosen by whoever ships the
    head. The project's offline loader checks a lower bound, an upper bound and injectivity
    (``scripts/eagle3_baseline_runner.py:153``); this path checked only the count and the upper
    bound, and both missing clauses are reachable through the scatter that follows:

    - a NEGATIVE index wraps under advanced indexing, so ``hot = -1`` writes the head's logit into
      target column ``vocab - 1``, a token the check never approved;
    - a NON-INJECTIVE mapping makes the scatter last-write-wins, so the column's logit is whichever
      draft slot was indexed last. The drafter's reported distribution -- which is what MARS reads
      as ``q`` and SSD reads as its mixing term -- then stops being a well-defined function of the
      head's output.

    Fail-closed: an honest head passes unchanged. Validated once and remembered by identity, because
    the drafter holds one mapping for the life of the process and ``unique()`` over a 32k tensor is
    not worth repeating on every verify step.
    """
    global _hot_checked
    if hot is _hot_checked:
        return
    if hot.numel() != width:
        _fail(f"hot_token_id has {hot.numel()} entries for {width} drafter logit columns")
    flat = hot.reshape(-1).to(torch.int64)
    low, high = int(flat.min()), int(flat.max())
    if low < 0 or high >= vocab:
        _fail(
            f"hot_token_id maps outside the target vocabulary: range [{low}, {high}] against "
            f"vocab {vocab}"
        )
    distinct = int(flat.unique().numel())
    if distinct != width:
        _fail(
            f"hot_token_id is not injective: {distinct} distinct target tokens for {width} "
            "drafter logit columns"
        )
    _hot_checked = hot


def _drafter_logits(verify_input, batch, candidates, vocab):
    """[bs, K, vocab] float32 drafter logits for each row's K proposals, in the target vocab."""
    if _draft is None or _draft[0] is not verify_input:
        _fail(
            "no drafter logits were captured for this verify; the rule needs them, which needs "
            "--disable-cuda-graph and the patched EagleDraftWorker.draft"
        )
    _, rids, raw, hot = _draft
    if rids != [req.rid for req in batch.reqs] or raw.shape[1] != candidates.shape[1] - 1:
        _fail("captured drafter logits do not match the verify batch")
    bs, k, width = raw.shape
    if hot is None:
        if width != vocab:
            _fail(f"drafter vocab {width} != target vocab {vocab} and there is no hot_token_id")
        full = raw.float()
    else:
        _check_hot_mapping(hot, width, vocab)
        full = torch.full((bs, k, vocab), float("-inf"), dtype=torch.float32, device=raw.device)
        full[:, :, hot.to(raw.device).long()] = raw.float()
    # The proposals must be (a tie of) the argmax of these logits: with topk 1 and no rejection
    # sampling, EAGLE drafts by argmax even when the batch is sampled.
    proposals = candidates[:, 1:].to(full.device).long().unsqueeze(-1)
    if not torch.equal(full.gather(2, proposals).squeeze(-1), full.max(dim=-1).values):
        _fail("drafter logits do not match the drafts")
    return full


def _make_eagle_sample(stock):
    def eagle_sample(
        verify_input, batch, logits_output, grammar_mask=None, uno_target_max_top_k=None
    ):
        if batch.forward_mode.is_idle():
            return stock(
                verify_input,
                batch,
                logits_output,
                grammar_mask,
                uno_target_max_top_k=uno_target_max_top_k,
            )
        if _batch is None or _batch is not batch:
            _fail(
                "eagle_sample called outside EAGLEWorkerV2.verify (multi-layer EAGLE, UNO and "
                "standalone verify are not supported)"
            )
        if uno_target_max_top_k is not None:
            _fail("UNO target top-k is not supported")
        sampled = vr_core.check_sampling(batch.sampling_info)
        # Stock first: it edits the target logits in place (penalties, bias, grammar) and its
        # outputs fix the dtypes and devices run_eagle_verify expects.
        predict, accept_lens, accept_index = stock(
            verify_input, batch, logits_output, grammar_mask, uno_target_max_top_k=None
        )
        bs, n = len(batch.seq_lens), verify_input.draft_token_num
        logits = logits_output.next_token_logits
        _check_chain(verify_input, batch, logits, accept_index, bs, n)
        rows_sampling = (
            vr_core.row_sampling(batch.sampling_info, bs, "EAGLE") if sampled else [None] * bs
        )
        candidates = verify_input.draft_token.reshape(bs, n)
        draft_logits = None
        if vr_core.needs_draft_logits():
            draft_logits = _drafter_logits(verify_input, batch, candidates, logits.shape[-1])
        logits = logits.view(bs, n, -1)
        rows = candidates.tolist()
        new_predict, new_index, new_lens = [0] * (bs * n), [-1] * (bs * n), []
        for r in range(bs):
            row_draft = None if draft_logits is None else draft_logits[r]
            a, b = vr_core.decide(
                batch.reqs[r].rid,
                rows[r],
                logits[r],
                row_draft,
                hook="eagle",
                sampling=rows_sampling[r],
            )
            if not 0 <= a <= n - 1:
                _fail(f"rule accepted {a} of {n - 1} proposals")
            new_predict[r * n : r * n + a] = rows[r][1 : a + 1]
            new_predict[r * n + a] = int(b)
            new_index[r * n : r * n + a + 1] = range(r * n, r * n + a + 1)
            new_lens.append(a + 1)
        out = (
            torch.tensor(new_predict, dtype=predict.dtype, device=predict.device),
            torch.tensor(new_lens, dtype=accept_lens.dtype, device=accept_lens.device),
            torch.tensor(new_index, dtype=accept_index.dtype, device=accept_index.device).view(
                bs, n
            ),
        )
        if vr_core.rule().name == "greedy":
            for ours, theirs in zip(out, (predict, accept_lens, accept_index), strict=True):
                if ours.tolist() != theirs.tolist():
                    _fail("greedy rule disagrees with SGLang's greedy verify")
        return out

    return eagle_sample


def patch_common(module):
    from sglang.srt.speculative import eagle_utils, spec_utils

    stock = module.eagle_sample
    _check(
        stock is eagle_utils.eagle_sample
        and list(inspect.signature(stock).parameters)
        == ["verify_input", "batch", "logits_output", "grammar_mask", "uno_target_max_top_k"]
        and "eagle_sample(" in inspect.getsource(module.run_eagle_verify)
        and "verify_tree_greedy_func(" in inspect.getsource(stock)
        and "tree_speculative_sampling_target_only" in inspect.getsource(stock)
        # sampled rows: the temperature goes into a copy, so the rule sees unscaled logits
        and "next_token_logits / expanded_temperature" in inspect.getsource(stock),
        "eagle_worker_common.eagle_sample",
    )
    if spec_utils.SIMULATE_ACC_LEN > 0:
        raise RuntimeError("verify-rules EAGLE hook cannot run with SGLANG_SIMULATE_ACC_LEN")
    module.eagle_sample = _make_eagle_sample(stock)


def _need_eager(worker):
    if (
        worker.cuda_graph_runner is not None
        or worker.cuda_graph_runner_for_draft_extend is not None
    ):
        raise RuntimeError(
            "verify-rules EAGLE hook: this rule needs the drafter's logits; serve with "
            "--disable-cuda-graph"
        )


@contextlib.contextmanager
def _recording(runner, clone):
    """Record the logits of every ``runner.forward`` call made inside the block."""
    if "forward" in vars(runner):
        _fail("draft_runner.forward is already overridden")
    stock_forward = runner.forward
    calls = []

    def forward(*args, **kwargs):
        out = stock_forward(*args, **kwargs)
        logits = out.logits_output.next_token_logits
        calls.append((out.logits_output, logits.clone() if clone else logits))
        return out

    runner.forward = forward
    try:
        yield calls
    finally:
        del runner.forward


def _store(reqs, rows):
    live = {req.rid for req in reqs}
    for rid in [rid for rid, (req, _) in _first.items() if rid not in live and req.finished()]:
        del _first[rid]
    if rows.shape[0] != len(reqs):
        _fail("draft-extend logits do not match the batch requests")
    for r, req in enumerate(reqs):
        _first[req.rid] = (req, rows[r].detach().clone())


def _wrap_extend_prefill(stock):
    def _draft_extend_for_prefill(
        self, batch, target_hidden_states, next_token_ids, mm_input_embeds=None
    ):
        if batch.forward_mode.is_idle():
            return stock(self, batch, target_hidden_states, next_token_ids, mm_input_embeds)
        _need_eager(self)
        with _recording(self.draft_runner, clone=True) as calls:
            res = stock(self, batch, target_hidden_states, next_token_ids, mm_input_embeds)
        if len(calls) != 1:
            _fail(f"prefill draft-extend ran the drafter {len(calls)} times")
        _store(batch.reqs, calls[0][1])
        return res

    return _draft_extend_for_prefill


def _wrap_extend_decode(stock):
    def _draft_extend_for_decode(self, batch, batch_result):
        if batch.forward_mode.is_idle():
            return stock(self, batch, batch_result)
        _need_eager(self)
        with _recording(self.draft_runner, clone=False) as calls:
            res = stock(self, batch, batch_result)
        if len(calls) != 1:
            _fail(f"decode draft-extend ran the drafter {len(calls)} times")
        logits_output, logits = calls[0]
        bs, n = len(batch.reqs), self.speculative_num_draft_tokens
        if logits.shape[0] != bs * n:
            _fail("decode draft-extend logits do not match the batch")
        # The row of each request's last accepted token, as the stock function selects it.
        select = (
            torch.arange(bs, device=logits.device) * n
            + batch_result.accept_lens.to(device=logits.device, dtype=torch.long)
            - 1
        )
        rows = logits[select]
        if not torch.equal(rows, logits_output.next_token_logits):
            _fail("decode draft-extend did not select the rows expected")
        _store(batch.reqs, rows)
        return res

    return _draft_extend_for_decode


def _wrap_draft(stock):
    def draft(self, batch, *, with_topology=False):
        global _draft
        if batch.forward_mode.is_idle():
            return stock(self, batch, with_topology=with_topology)
        _need_eager(self)
        with _recording(self.draft_runner, clone=True) as calls:
            res = stock(self, batch, with_topology=with_topology)
        k = self.speculative_num_steps
        if len(calls) != k - 1:
            _fail(f"draft ran the drafter {len(calls)} times for {k} steps")
        rids = [req.rid for req in batch.reqs]
        missing = [rid for rid in rids if rid not in _first]
        if missing:
            _fail(f"no draft-extend logits for requests {missing}")
        first = torch.stack([_first[rid][1] for rid in rids])
        steps = [logits for _, logits in calls]
        if any(tuple(s.shape) != tuple(first.shape) for s in steps):
            _fail("draft step logits do not match the batch")
        verify_input = res[0] if with_topology else res
        _draft = (verify_input, rids, torch.stack([first] + steps, dim=1), self.hot_token_id)
        return res

    return draft


def patch_worker(module):
    cls, drafter = module.EAGLEWorkerV2, module.EagleDraftWorker
    stock = cls.verify

    def params(fn):
        return list(inspect.signature(fn).parameters)

    _check(
        params(stock) == ["self", "batch", "pp_proxy_tensors", "grammar_barrier"]
        and "run_eagle_verify(" in inspect.getsource(stock)
        and params(drafter.draft) == ["self", "batch", "with_topology"]
        and "self.draft_forward(" in inspect.getsource(drafter.draft)
        and "self.draft_runner.forward(" in inspect.getsource(drafter.draft_forward)
        and params(drafter._draft_extend_for_decode) == ["self", "batch", "batch_result"]
        and "next_token_logits[select_index]" in inspect.getsource(drafter._draft_extend_for_decode)
        and params(drafter._draft_extend_for_prefill)
        == ["self", "batch", "target_hidden_states", "next_token_ids", "mm_input_embeds"],
        "EAGLEWorkerV2.verify and EagleDraftWorker",
    )

    def verify(self, batch, pp_proxy_tensors=None, grammar_barrier=None):
        global _batch
        from sglang.srt.runtime_context import get_parallel, get_spec

        if self.speculative_algorithm.name not in ("EAGLE", "EAGLE3"):
            _fail(f"algorithm {self.speculative_algorithm.name} is not supported")
        if self.topk != 1 or self.adaptive_controller is not None:
            _fail("serve with --speculative-eagle-topk 1 and without adaptive steps")
        if get_spec().speculative_use_rejection_sampling:
            _fail("rejection sampling is not supported")
        if get_parallel().pp_size != 1 or get_parallel().tp_group.world_size != 1:
            _fail("only TP = PP = 1 is supported")
        _batch = batch
        try:
            return stock(self, batch, pp_proxy_tensors, grammar_barrier)
        finally:
            _batch = None

    cls.verify = verify
    if vr_core.needs_draft_logits():
        drafter.draft = _wrap_draft(drafter.draft)
        drafter._draft_extend_for_decode = _wrap_extend_decode(drafter._draft_extend_for_decode)
        drafter._draft_extend_for_prefill = _wrap_extend_prefill(drafter._draft_extend_for_prefill)


HOOKS = {COMMON: patch_common, WORKER: patch_worker}

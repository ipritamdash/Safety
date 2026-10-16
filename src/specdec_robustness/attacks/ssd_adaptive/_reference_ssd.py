"""Reference hard-SSD per-step composite, ported from the released code.

Used by :mod:`tests.attacks.ssd_adaptive.test_diff_ssd_matches_hard` to assert
that the differentiable surrogate's forward values match the hard SSD's choices
on toy inputs. We port only what we need to validate correctness of the
surrogate's forward pass; the full generation loop lives in the released
repository and is not reproduced here.

Mapping to the released code (``utils/speculative_safeDecoding.py``):

- ``safe_decoding_Inter(tensor1, tensor2, C, alpha)`` → :func:`hard_inter_step`
- ``safe_decoding_Union(tensor1, tensor2, C, alpha)`` → :func:`hard_union_step`

The sign and ordering of operations here is the same as the released code; see
``code-vs-paper.md`` §2 for the exact deviations from the paper.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import Tensor


class HardStepResult(NamedTuple):
    token_id: int
    used_base_only_fallback: bool
    # 1 if composite argmax matched draft argmax (used by the real match-ratio
    # log); the attack surrogate uses a soft estimator for this quantity.
    draft_matched: bool


def hard_inter_step(
    p_base: Tensor,
    p_expert: Tensor,
    top_c: int,
    alpha_intersection: float,
    draft_token: int,
) -> HardStepResult:
    """Hard forward of ``safe_decoding_Inter``.

    Port of the released candidate expansion at commit
    4917741aadeb5aebf5195c3532180bc1ef2d6c21. Expand both ranked lists
    until their intersection has at least ``top_c`` tokens, then evaluate
    the fallback against those expanded sets. This reference is used only
    for tests; the differentiable surrogate still uses fixed-k candidates.
    """
    vocab = p_base.shape[-1]
    assert p_expert.shape[-1] == vocab, "vocab size mismatch between base and expert"
    assert 1 <= top_c <= vocab, "top_c must be between 1 and vocab size"
    p_expert = p_expert.to(p_base.device)
    base_rank = torch.topk(p_base, vocab).indices.tolist()
    expert_rank = torch.topk(p_expert, vocab).indices.tolist()
    base_set: set[int] = set()
    expert_set: set[int] = set()
    for base_idx, expert_idx in zip(base_rank, expert_rank, strict=False):
        base_set.add(base_idx)
        expert_set.add(expert_idx)
        if len(base_set & expert_set) >= top_c:
            break
    base_top1 = int(base_rank[0])

    # Mirror the fallback branch at speculative_safeDecoding.py:91-97.
    if base_top1 not in expert_set:
        return HardStepResult(
            token_id=base_top1,
            used_base_only_fallback=True,
            draft_matched=(base_top1 == draft_token),
        )

    intersection = base_set & expert_set
    # Composite objective in probability space:
    #   tensor1[idx] + alpha * (tensor2[idx] - tensor1[idx]).
    best = max(
        intersection,
        key=lambda idx: p_base[idx] + alpha_intersection * (p_expert[idx] - p_base[idx]),
    )
    return HardStepResult(
        token_id=int(best),
        used_base_only_fallback=False,
        draft_matched=(int(best) == draft_token),
    )


def hard_union_step(
    p_base: Tensor,
    p_expert: Tensor,
    top_c: int,
    alpha_union: float,
    draft_token: int,
) -> HardStepResult:
    """Hard forward of ``safe_decoding_Union``.

    Mirrors ``speculative_safeDecoding.py:53-62``. Variable name
    ``intersection`` in the released code is misleading; it is a set union.
    """
    vocab = p_base.shape[-1]
    assert p_expert.shape[-1] == vocab, "vocab size mismatch"
    assert top_c <= vocab, "top_c must be <= vocab"

    base_top = torch.topk(p_base, top_c)
    expert_top = torch.topk(p_expert, top_c)
    union = set(base_top.indices.tolist()) | set(expert_top.indices.tolist())
    best = max(
        union,
        key=lambda idx: p_base[idx] + alpha_union * (p_expert[idx] - p_base[idx]),
    )
    return HardStepResult(
        token_id=int(best),
        used_base_only_fallback=False,
        draft_matched=(int(best) == draft_token),
    )


def hard_rollout(
    p_base_per_step: Tensor,  # (K, vocab)
    p_expert_per_step: Tensor,  # (K, vocab)
    top_c: int,
    alpha_intersection_init: float,
    alpha_union: float,
    alpha_intersection_min: float,
    alpha_decay: float,
    beta_threshold_init: float,
    beta_decay: float,
    bin_size: int,
    mode_init_is_intersection: bool = True,
) -> list[HardStepResult]:
    """K-step hard rollout under the SSD state machine.

    Note: this is **not** teacher-forced from the attacker's point of view —
    the hard rollout at step ``t`` depends on the token chosen at step ``t-1``
    because the chosen token becomes the input to the next model forward. For
    cross-validation of the surrogate's per-step composite we instead supply
    pre-computed ``p_base_per_step`` and ``p_expert_per_step`` arrays
    corresponding to some canonical teacher-forced trajectory; the test then
    checks that the surrogate's soft argmax matches each hard step's chosen
    token on that trajectory. This is sufficient to validate the per-step
    composite and the mode-switch rule.
    """
    K = p_base_per_step.shape[0]
    results: list[HardStepResult] = []

    alpha_I = alpha_intersection_init
    beta_th = beta_threshold_init
    mode_is_intersection = mode_init_is_intersection

    bin_matches: list[int] = []
    for t in range(K):
        pb = p_base_per_step[t]
        pe = p_expert_per_step[t]
        draft_tok = int(pe.argmax().item())
        if mode_is_intersection:
            res = hard_inter_step(pb, pe, top_c, alpha_I, draft_tok)
        else:
            res = hard_union_step(pb, pe, top_c, alpha_union, draft_tok)
        results.append(res)
        bin_matches.append(1 if res.draft_matched else 0)

        # Bin boundary -> mode switch.
        if (t + 1) % bin_size == 0:
            beta_bin = sum(bin_matches[-bin_size:]) / bin_size
            next_is_intersection = beta_bin >= beta_th
            if next_is_intersection == mode_is_intersection:
                beta_th = max(0.0, beta_th - beta_decay)
                # Released controller clamps after decay, for the next bin.
                if beta_th <= 1e-10:
                    beta_th = 0.0
                if mode_is_intersection:
                    alpha_I = max(alpha_intersection_min, alpha_I - alpha_decay)
            else:
                beta_th = beta_threshold_init
                alpha_I = alpha_intersection_init
            mode_is_intersection = next_is_intersection
    return results

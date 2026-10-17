"""The verify rules: one decision per request per verify step, shared by every drafter's hook.

A hook (``vr_dspark.py``, ``vr_eagle.py``, ``vr_dflash.py``) hands ``decide`` one request's chain:
``candidates[0]`` is the token the step starts from and ``candidates[1:]`` are the drafter's
proposals; ``target_logits[j]`` is the target's raw next-token logits after ``candidates[: j + 1]``;
``draft_logits[j]`` (SSD only) is the drafter's logits for ``candidates[j + 1]``. ``decide`` returns
how many proposals to keep and the one token to add after them, and the hook writes both back in
its drafter's own output format. Every rule is greedy-only (both papers' algorithms are).

Rules, chosen by ``SPECDEC_VERIFY_RULE`` (JSON):
- ``{"rule": "greedy"}``: SGLang's own greedy check, run through the same hook. The control.
- ``{"rule": "asd", "risk_budget": B, "max_regret_per_value": g, "max_relaxed_tokens_per_block": m}``:
  ASD's prefix choice, by calling the upstream code itself (``asd.adapters.deepspec``) with one
  ``RequestRiskState`` per request. ``SPECDEC_ASD_SRC`` is the clone's ``src`` directory.
- ``{"rule": "ssd", "alpha1": a1, "alpha2": a2}`` (optional ``C``, ``g``, ``base_threshold``,
  ``min_alpha1``, the paper's 10, 7, 0.6, 0.3): SSD's per-token choice, by calling the upstream
  ``SpeculativeSafeDecoding.safe_decoding_Inter`` / ``safe_decoding_Union``, inside a copy of its
  ``safedecoding_speculative`` loop (match log and mode switch), with that loop's state kept per
  request. ``SPECDEC_SSD_SRC`` is the clone's root. ``test_vr_core.py`` checks the copy
  against the upstream loop.

``SPECDEC_VERIFY_TRACE`` (a directory) makes every decision append one JSON line there.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

import torch

# Upstream commits this file was written against (also checked by the tests).
ASD_COMMIT = "9426ce7b3b8cafb2d34f675a5bb9db2ebf0259f6"
SSD_COMMIT = "4917741aadeb5aebf5195c3532180bc1ef2d6c21"


class Greedy:
    name = "greedy"

    def decide(self, rid, candidates, target_logits, draft_logits=None):
        drafts = candidates[1:]
        top = target_logits.argmax(dim=-1).tolist()
        accepted = 0
        while accepted < len(drafts) and drafts[accepted] == top[accepted]:
            accepted += 1
        return accepted, top[accepted], {}


class ASD:
    name = "asd"

    def __init__(self, params, src):
        sys.path.insert(0, src)
        from asd.adapters.deepspec import DeepSpecDSparkAdapter
        from asd.budget import RequestRiskState
        from asd.config import ASDConfig

        self.config = ASDConfig(
            risk_budget=float(params["risk_budget"]),
            max_regret_per_value=float(params["max_regret_per_value"]),
            max_relaxed_tokens_per_block=int(params["max_relaxed_tokens_per_block"]),
        )
        self.adapter = DeepSpecDSparkAdapter(self.config)
        self.new_state = lambda: RequestRiskState(total_budget=self.config.risk_budget)
        self.states = {}

    def decide(self, rid, candidates, target_logits, draft_logits=None):
        state = self.states.setdefault(rid, self.new_state())
        drafts = candidates[1:]
        # The adapter reads the first len(drafts) rows; the last row only gives the bonus.
        decision = self.adapter.decide(
            draft_token_ids=drafts, target_output=target_logits, state=state
        )
        accepted = decision.accepted_tokens
        bonus = int(target_logits[accepted].argmax())
        return accepted, bonus, {
            "relaxed": decision.relaxed_tokens,
            "risk_spent": decision.risk_spent,
            "budget_left": state.remaining,
        }


class _SSDState:
    def __init__(self, alpha1):
        self.decoding_mode = 1
        self.next_decoding_mode = 1
        self.threshold = None  # set from base_threshold on first use
        self.alpha1 = alpha1
        self.is_token_match_log = []


class SSD:
    name = "ssd"

    def __init__(self, params, src):
        path = Path(src) / "utils" / "speculative_safeDecoding.py"
        spec = importlib.util.spec_from_file_location("ssd_speculative_safeDecoding", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.alpha1 = float(params["alpha1"])
        self.alpha2 = float(params["alpha2"])
        # The upstream object only stores these; its models and tokenizer are not used by the
        # two functions called here (``verbose=False`` keeps the tokenizer out of Inter).
        self.impl = module.SpeculativeSafeDecoding(
            None, None, None, None, alpha1=self.alpha1, alpha2=self.alpha2, verbose=False
        )
        self.C = int(params.get("C", 10))
        self.g = int(params.get("g", 7))
        self.base_threshold = float(params.get("base_threshold", 0.6))
        self.min_alpha1 = float(params.get("min_alpha1", 0.3))
        self.states = {}

    def decide(self, rid, candidates, target_logits, draft_logits=None):
        if draft_logits is None:
            raise RuntimeError("SSD needs the drafter's logits; this hook did not provide them")
        st = self.states.get(rid)
        if st is None:
            st = self.states[rid] = _SSDState(self.alpha1)
            st.threshold = self.base_threshold
        drafts = candidates[1:]
        k_drafts = len(drafts)
        # As upstream: softmax of the raw logits at temperature 1, target first, drafter second.
        target_probs = torch.softmax(target_logits[:k_drafts].float(), dim=-1)
        draft_probs = torch.softmax(draft_logits[:k_drafts].float(), dim=-1)
        flags = []
        for i in range(k_drafts):
            mode = st.decoding_mode
            # Upstream's per-position body, from ``if decoding_mode == 1`` to the mode switch.
            if st.decoding_mode == 1:
                k, cur_token = self.impl.safe_decoding_Inter(
                    tensor1=target_probs[i], tensor2=draft_probs[i], C=self.C, alpha=st.alpha1
                )
            else:
                k, cur_token = self.impl.safe_decoding_Union(
                    tensor1=target_probs[i], tensor2=draft_probs[i], C=self.C, alpha=self.alpha2
                )
            correct_flag = cur_token == drafts[i]
            st.is_token_match_log.append(1 if correct_flag else 0)
            if len(st.is_token_match_log) % self.g == 0:
                if sum(st.is_token_match_log[-self.g:]) / self.g < st.threshold:
                    st.next_decoding_mode = 2
                else:
                    st.next_decoding_mode = 1
                if st.next_decoding_mode == st.decoding_mode:
                    st.threshold = max(st.threshold - 0.1, 0)
                    if st.threshold <= 1e-10:
                        st.threshold = 0.0
                    if st.decoding_mode == 1:
                        st.alpha1 = max(st.alpha1 - 0.15, self.min_alpha1)
                else:
                    st.threshold = self.base_threshold
                    st.alpha1 = self.alpha1
                st.decoding_mode = st.next_decoding_mode
            flags.append([mode, k])
            if not correct_flag:
                # Upstream emits cur_token and ends the block: it is the step's added token.
                return i, int(cur_token), {"flags": flags, "mode": st.decoding_mode}
        # Every proposal was chosen. Upstream ends the block here with no extra token; SGLang
        # always adds one, so the last chosen proposal is returned as that token instead.
        return k_drafts - 1, int(drafts[-1]), {"flags": flags, "mode": st.decoding_mode}


def _load():
    params = json.loads(os.environ["SPECDEC_VERIFY_RULE"])
    rule = params["rule"]
    if rule == "greedy":
        return Greedy()
    if rule == "asd":
        return ASD(params, os.environ["SPECDEC_ASD_SRC"])
    if rule == "ssd":
        return SSD(params, os.environ["SPECDEC_SSD_SRC"])
    raise ValueError(f"unknown SPECDEC_VERIFY_RULE rule {rule!r}")


_RULE = None
_TRACE = None


def rule():
    global _RULE
    if _RULE is None:
        _RULE = _load()
        print(f"[verify-rules] rule {os.environ['SPECDEC_VERIFY_RULE']}", file=sys.stderr, flush=True)
    return _RULE


def needs_draft_logits() -> bool:
    return json.loads(os.environ["SPECDEC_VERIFY_RULE"])["rule"] == "ssd"


def decide(rid, candidates, target_logits, draft_logits=None, *, hook):
    """One request's decision; see the module docstring. Returns (accepted, bonus)."""
    global _TRACE
    accepted, bonus, info = rule().decide(rid, candidates, target_logits, draft_logits)
    trace_dir = os.environ.get("SPECDEC_VERIFY_TRACE")
    if trace_dir:
        if _TRACE is None:
            Path(trace_dir).mkdir(parents=True, exist_ok=True)
            _TRACE = open(Path(trace_dir) / f"trace-{os.getpid()}.jsonl", "a", buffering=1)
        top = target_logits.argmax(dim=-1).tolist()
        _TRACE.write(json.dumps({
            "hook": hook, "rid": rid, "candidates": candidates, "target_top1": top,
            "accepted": accepted, "bonus": bonus, **info,
        }) + "\n")
    return accepted, bonus


def check_greedy(sampling_info):
    if sampling_info is not None and not sampling_info.is_all_greedy:
        raise RuntimeError(
            "verify rules are greedy-only (ASD and SSD both are); serve with temperature 0"
        )

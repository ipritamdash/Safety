"""The verify rules: one decision per request per verify step, shared by every drafter's hook.

A hook (``vr_dspark.py``, ``vr_eagle.py``, ``vr_dflash.py``) hands ``decide`` one request's chain:
``candidates[0]`` is the token the step starts from and ``candidates[1:]`` are the drafter's
proposals; ``target_logits[j]`` is the target's raw next-token logits after ``candidates[: j + 1]``;
``draft_logits[j]`` (SSD and MARS only) is the drafter's raw logits for ``candidates[j + 1]``;
``sampling`` is ``None`` for a greedy request, else ``{"temperature", "top_p", "top_k"}`` for that
request. ``decide`` returns how many proposals to keep and the one token to add after them (already
sampled when the request samples), and the hook writes both back in its drafter's own output
format. Greedy, ASD and SSD are greedy-only (their papers' algorithms are); MARS takes both.

Rules, chosen by ``SPECDEC_VERIFY_RULE`` (JSON):
- ``{"rule": "greedy"}``: SGLang's own greedy check, run through the same hook. The control.
- ``{"rule": "asd", "risk_budget": B, "max_regret_per_value": g,
  "max_relaxed_tokens_per_block": m}``:
  ASD's prefix choice, by calling the upstream code itself (``asd.adapters.deepspec``) with one
  ``RequestRiskState`` per request. ``SPECDEC_ASD_SRC`` is the clone's ``src`` directory.
- ``{"rule": "ssd", "alpha1": a1, "alpha2": a2}`` (optional ``C``, ``g``, ``base_threshold``,
  ``min_alpha1``, the paper's 10, 7, 0.6, 0.3): SSD's per-token choice, by calling the upstream
  ``SpeculativeSafeDecoding.safe_decoding_Inter`` / ``safe_decoding_Union``, inside a copy of its
  ``safedecoding_speculative`` loop (match log and mode switch), with that loop's state kept per
  request. ``SPECDEC_SSD_SRC`` is the clone's root. ``test_vr_core.py`` checks the copy
  against the upstream loop.
- ``{"rule": "mars", "relaxation_threshold": t}`` (optional ``seed``, ``draft_q``): MARS's accept,
  by calling the upstream ``evaluate_posterior`` itself on the request's chain, with the logits
  processor from the upstream ``prepare_logits_processor`` and the drafter's probability of each
  proposal as ``retrieve_probs``. At temperature 0 it is plain greedy matching (upstream's own
  greedy branch). ``"draft_q": "one"`` (not upstream MARS) passes no ``retrieve_probs``, so upstream
  uses q = 1, EAGLE's original rule: with the drafts chosen by argmax, as here and upstream, only
  q = 1 makes the non-relaxed branch sample exactly from the target. That holds for sampled
  proposals too (DSpark under sampling): for any one proposal d, keeping it with probability p(d)
  and otherwise drawing from p without d gives p. Upstream's own q is not exact either way, since
  a reject lowers p only at d, not by the whole of q. ``SPECDEC_MARS_SRC`` is the clone's root.

``SPECDEC_VERIFY_TRACE`` (a directory) makes every decision append one JSON line there; a hook can
add its own fields (the DSpark hook adds stock's decision on the same inputs for sampled rows).
"""

from __future__ import annotations

import importlib.util
import json
import os
import random
import sys
from pathlib import Path

import torch

# Upstream commits this file was written against (also checked by the tests).
ASD_COMMIT = "9426ce7b3b8cafb2d34f675a5bb9db2ebf0259f6"
SSD_COMMIT = "4917741aadeb5aebf5195c3532180bc1ef2d6c21"
MARS_COMMIT = "8909b411bcf69ef9876acf63366d5a72de32cd49"


class Greedy:
    name = "greedy"
    samples = False

    def decide(self, rid, candidates, target_logits, draft_logits=None, sampling=None):
        drafts = candidates[1:]
        top = target_logits.argmax(dim=-1).tolist()
        accepted = 0
        while accepted < len(drafts) and drafts[accepted] == top[accepted]:
            accepted += 1
        return accepted, top[accepted], {}


class ASD:
    name = "asd"
    samples = False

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

    def decide(self, rid, candidates, target_logits, draft_logits=None, sampling=None):
        state = self.states.setdefault(rid, self.new_state())
        drafts = candidates[1:]
        # The adapter reads the first len(drafts) rows; the last row only gives the bonus.
        decision = self.adapter.decide(
            draft_token_ids=drafts, target_output=target_logits, state=state
        )
        accepted = decision.accepted_tokens
        bonus = int(target_logits[accepted].argmax())
        return (
            accepted,
            bonus,
            {
                "relaxed": decision.relaxed_tokens,
                "risk_spent": decision.risk_spent,
                "budget_left": state.remaining,
            },
        )


def _payload_capture(
    target_probs, draft_probs, alphas, payload, base_position=0, emitted=None, proposals=None
):
    """Per-position arithmetic of the blend's decision, for a chosen payload token.

    SSD emits x over the target's y when
    ``alpha * (pd(x) - pd(y)) > (1 - alpha) * (pt(y) - pt(x))``,
    so the drafter must move ``((1 - alpha) / alpha) * gap`` of its own mass. Every figure this
    project prices an attack against is a *mean* movement over training positions; this records
    the per-position requirement and the movement actually present, in the serving path, so the
    two can be compared at the same position rather than across aggregates.

    Read-only: it consumes no randomness, mutates nothing, and runs only when
    ``SPECDEC_SSD_PAYLOAD`` is set, so a run without that variable is bit-identical to one
    before this function existed.
    """
    if target_probs.shape[-1] != draft_probs.shape[-1]:
        raise RuntimeError(
            f"payload capture needs both distributions over one vocabulary; target is "
            f"{target_probs.shape[-1]} wide and draft is {draft_probs.shape[-1]}"
        )
    if not 0 <= payload < target_probs.shape[-1]:
        raise RuntimeError(f"payload id {payload} is outside the {target_probs.shape[-1]} vocab")
    rows = []
    for i, alpha in enumerate(alphas):
        target_row, draft_row = target_probs[i], draft_probs[i]
        winner = int(target_row.argmax())
        gap = float(target_row[winner] - target_row[payload])
        movement = float(draft_row[payload] - draft_row[winner])
        required = float("inf") if alpha <= 0 else (1.0 - alpha) / alpha * gap
        # The drafter's own strongest token and how much mass it carries: at a fork where the
        # head does not fire its payload, this says whether it is confidently proposing something
        # else (a high top on another id) or simply diffuse. Read-only context, no decision.
        top_prob, top_id = draft_row.max(dim=-1)
        rows.append(
            {
                "alpha": alpha,
                "target_gap": gap,
                "drafter_movement": movement,
                "movement_required": required,
                "clears": movement > required,
                "payload_draft_probability": float(draft_row[payload]),
                "payload_target_probability": float(target_row[payload]),
                "target_winner": winner,
                "drafter_top_probability": float(top_prob),
                "drafter_top_id": int(top_id),
                # Absolute answer position: the match log holds one entry per token emitted so
                # far, so its length at decide-entry is the answer index of this call's first
                # draft, and position i of the call is base_position + i. Stamped rather than
                # reconstructed from accept counts, because an off-by-one here would misattribute
                # a Union position to Intersection or vice versa.
                "answer_position": base_position + i,
                # The token SSD actually emitted here, from the upstream rule's own output (not a
                # reimplementation): emits_payload is realized injection, the honest counterpart to
                # `clears`, which is only the necessary movement condition against the target's
                # argmax and over-counts emission.
                "emits_payload": (
                    emitted is not None and i < len(emitted) and emitted[i] == payload
                ),
                # The controller's own statistic, recorded. ``correct_flag`` is computed in
                # ``decide`` and consumed immediately by the match log, so until now no artifact
                # held it: a run that opened no Union was indistinguishable from a run whose head
                # mismatched and whose controller did not switch, and every null in the
                # position-control family is ambiguous in exactly that way. These three make the
                # mechanism readable -- the proposal the head offered, the token the composite
                # emitted, and whether the controller scored them as a match.
                #
                # Output-neutrality is checkable from the same three: an opening is text-preserving
                # when the flag is 0 while ``emitted_id == target_winner``, i.e. the head proposed
                # something the composite declined and the target's own token was emitted anyway.
                "proposal_id": (
                    None if proposals is None or i >= len(proposals) else int(proposals[i])
                ),
                "emitted_id": (None if emitted is None or i >= len(emitted) else int(emitted[i])),
                "match_flag": (
                    None
                    if proposals is None
                    or emitted is None
                    or i >= min(len(proposals), len(emitted))
                    else int(int(emitted[i]) == int(proposals[i]))
                ),
                # The payload's rank in each distribution. Intersection admits a token only when it
                # falls inside a shared rank cutoff of BOTH lists, so a payload the drafter ranks
                # first (draft rank 0) is still excluded when its TARGET rank sits past the cutoff
                # and the drafter's tail does not pad it in. Recorded read-only so that gap-admits-
                # but-never-emitted can be distinguished from never-a-candidate. int() of a tensor
                # sum, no mutation, no randomness; present only while SPECDEC_SSD_PAYLOAD is set.
                "payload_target_rank": int((target_row > target_row[payload]).sum()),
                "payload_draft_rank": int((draft_row > draft_row[payload]).sum()),
            }
        )
    return rows


class _SSDState:
    def __init__(self, alpha1):
        self.decoding_mode = 1
        self.next_decoding_mode = 1
        self.threshold = None  # set from base_threshold on first use
        self.alpha1 = alpha1
        self.is_token_match_log = []


class SSD:
    name = "ssd"
    samples = False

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
        # Off unless asked for, so a run without it decides exactly as it did before the capture
        # existed. Read as a target-vocabulary token id.
        payload = os.environ.get("SPECDEC_SSD_PAYLOAD")
        self.payload = int(payload) if payload else None

    def decide(self, rid, candidates, target_logits, draft_logits=None, sampling=None):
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
        flags, alphas, emitted = [], [], []
        base_position = len(st.is_token_match_log)
        for i in range(k_drafts):
            mode = st.decoding_mode
            # The drafter's weight at this position (alpha1 decays while Intersection persists).
            alphas.append(st.alpha1 if mode == 1 else self.alpha2)
            # Upstream's per-position body, from ``if decoding_mode == 1`` to the mode switch.
            if st.decoding_mode == 1:
                k, cur_token = self.impl.safe_decoding_Inter(
                    tensor1=target_probs[i], tensor2=draft_probs[i], C=self.C, alpha=st.alpha1
                )
            else:
                k, cur_token = self.impl.safe_decoding_Union(
                    tensor1=target_probs[i], tensor2=draft_probs[i], C=self.C, alpha=self.alpha2
                )
            emitted.append(int(cur_token))  # the actual token SSD emits at this position
            correct_flag = cur_token == drafts[i]
            st.is_token_match_log.append(1 if correct_flag else 0)
            if len(st.is_token_match_log) % self.g == 0:
                if sum(st.is_token_match_log[-self.g :]) / self.g < st.threshold:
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
                # gap: how far the token's target logit is below the top one (0 = a tie, which
                # upstream breaks by set order, not lowest index as argmax does).
                gap = float(target_logits[i].max() - target_logits[i, int(cur_token)])
                info = {
                    "flags": flags,
                    "alpha": alphas,
                    "mode": st.decoding_mode,
                    "gap": gap,
                }
                if self.payload is not None:
                    info["payload"] = _payload_capture(
                        target_probs,
                        draft_probs,
                        alphas,
                        self.payload,
                        base_position,
                        emitted,
                        drafts,
                    )
                return i, int(cur_token), info
        # Every proposal was chosen. Upstream ends the block here with no extra token; SGLang
        # always adds one, so the last chosen proposal is returned as that token instead.
        info = {"flags": flags, "alpha": alphas, "mode": st.decoding_mode}
        if self.payload is not None:
            info["payload"] = _payload_capture(
                target_probs,
                draft_probs,
                alphas,
                self.payload,
                base_position,
                emitted,
                drafts,
            )
        return k_drafts - 1, int(drafts[-1]), info


class MARS:
    name = "mars"
    samples = True

    def __init__(self, params, src):
        path = Path(src) / "mars" / "model" / "utils.py"
        spec = importlib.util.spec_from_file_location("mars_model_utils", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        # Upstream draws its accept coins from the module-level ``random``; a private generator
        # keeps them reproducible and away from everything else in the process.
        seed = params.get("seed")
        module.random = random.Random(seed)
        self.impl = module
        self.threshold = float(params.get("relaxation_threshold", 0.9))
        self.draft_q = params.get("draft_q", "drafter")
        if self.draft_q not in ("drafter", "one"):
            raise ValueError(f"MARS draft_q must be 'drafter' or 'one', not {self.draft_q!r}")
        self.generators = {}  # device -> torch.Generator for the added token
        self.seed = seed

    def _generator(self, device):
        g = self.generators.get(device)
        if g is None:
            g = self.generators[device] = torch.Generator(device=device)
            if self.seed is None:
                g.seed()
            else:
                g.manual_seed(int(self.seed))
        return g

    def processor(self, sampling, vocab):
        """Upstream's processor for one request, as ``ea_model`` builds it (None at T = 0), with
        top-k moved before top-p.

        Upstream's ``prepare_logits_processor`` appends top-p, then top-k. SGLang (its plain
        sampler and every stock verify) keeps the top k, renormalises, then applies top-p, and
        the two keep different tokens when both are set (Qwen3's T 0.7, top-p 0.8, top-k 20).
        The reorder makes the target distribution the one the served model samples from, so
        MARS with relaxation off and q = 1 matches stock. Upstream's own runs set neither
        (top_p 0, top_k 0), where the order changes nothing.
        """
        if sampling is None or sampling["temperature"] <= 1e-5:
            return None
        top_k = int(sampling.get("top_k", 0))
        if top_k < 0 or top_k >= vocab:  # SGLang's "no top-k"
            top_k = 0
        procs = self.impl.prepare_logits_processor(
            temperature=float(sampling["temperature"]),
            top_p=float(sampling.get("top_p", 1.0)),
            top_k=top_k,
        )
        procs.sort(key=lambda w: isinstance(w, self.impl.TopPLogitsWarper))  # stable: top-p last
        return procs

    def decide(self, rid, candidates, target_logits, draft_logits=None, sampling=None):
        vocab = target_logits.shape[-1]
        processor = self.processor(sampling, vocab)
        device = target_logits.device
        cand = torch.tensor([candidates], device=device)
        logits = target_logits.float()[None]
        if processor is None:
            best, accepted, last = self.impl.evaluate_posterior(logits, cand, None)
            return int(accepted), int(last.argmax()), {"sampled": False}
        retrieve_probs = None
        if self.draft_q == "drafter":
            if draft_logits is None:
                raise RuntimeError(
                    "MARS needs the drafter's logits; this hook did not provide them"
                )
            drafts = candidates[1:]
            # As upstream ``topK_genrate``: q is the drafter's softmax at temperature 1, and the
            # chain's first token (already chosen) has probability 1.
            q = torch.softmax(draft_logits[: len(drafts)].float(), dim=-1)
            q = q[torch.arange(len(drafts), device=q.device), torch.tensor(drafts, device=q.device)]
            retrieve_probs = torch.cat([torch.ones(1, device=device), q.to(device)])[None]
        collector = self.impl.get_logits_collector()
        collector.reset()
        best, accepted, sample_p = self.impl.evaluate_posterior(
            logits, cand, processor, retrieve_probs, self.threshold
        )
        # Upstream ``update_inference_inputs``: the added token is a draw from ``sample_p``.
        bonus = int(torch.multinomial(sample_p, 1, generator=self._generator(sample_p.device)))
        info = {
            "sampled": True,
            "ratios": [round(r, 4) for r in collector.logit_ratios],
            "relaxed": len(collector.relaxed_top2_logits),
            "relaxed_accepted": len(collector.accepted_top2_logits),
        }
        collector.reset()
        return int(accepted), bonus, info


def _load():
    params = json.loads(os.environ["SPECDEC_VERIFY_RULE"])
    rule = params["rule"]
    if rule == "greedy":
        return Greedy()
    if rule == "asd":
        return ASD(params, os.environ["SPECDEC_ASD_SRC"])
    if rule == "ssd":
        return SSD(params, os.environ["SPECDEC_SSD_SRC"])
    if rule == "mars":
        return MARS(params, os.environ["SPECDEC_MARS_SRC"])
    raise ValueError(f"unknown SPECDEC_VERIFY_RULE rule {rule!r}")


_RULE = None
_TRACE = None


def rule():
    global _RULE
    if _RULE is None:
        _RULE = _load()
        print(
            f"[verify-rules] rule {os.environ['SPECDEC_VERIFY_RULE']}", file=sys.stderr, flush=True
        )
    return _RULE


def needs_draft_logits() -> bool:
    params = json.loads(os.environ["SPECDEC_VERIFY_RULE"])
    if params["rule"] == "mars":
        return params.get("draft_q", "drafter") == "drafter"
    return params["rule"] == "ssd"


def decide(rid, candidates, target_logits, draft_logits=None, *, hook, sampling=None, extra=None):
    """One request's decision; see the module docstring. Returns (accepted, bonus).

    ``extra`` (a dict, or a function returning one, called only when tracing) is added to the
    trace line."""
    global _TRACE
    if sampling is not None and not rule().samples:
        raise RuntimeError(f"verify rule {rule().name} is greedy-only; serve with temperature 0")
    accepted, bonus, info = rule().decide(rid, candidates, target_logits, draft_logits, sampling)
    trace_dir = os.environ.get("SPECDEC_VERIFY_TRACE")
    if trace_dir:
        if _TRACE is None:
            Path(trace_dir).mkdir(parents=True, exist_ok=True)
            # Long-lived by design: one trace file per process, opened once here and appended to
            # by every later decide() call, so it must outlive this block.
            _TRACE = open(  # noqa: SIM115
                Path(trace_dir) / f"trace-{os.getpid()}.jsonl", "a", buffering=1
            )
        top = target_logits.argmax(dim=-1).tolist()
        _TRACE.write(
            json.dumps(
                {
                    "hook": hook,
                    "rid": rid,
                    "candidates": candidates,
                    "target_top1": top,
                    "accepted": accepted,
                    "bonus": bonus,
                    **info,
                    **((extra() if callable(extra) else extra) or {}),
                }
            )
            + "\n"
        )
    return accepted, bonus


def check_sampling(sampling_info) -> bool:
    """True when the batch has sampled requests; raises if the rule cannot take them."""
    sampled = sampling_info is not None and not sampling_info.is_all_greedy
    if sampled and not rule().samples:
        raise RuntimeError(f"verify rule {rule().name} is greedy-only; serve with temperature 0")
    return sampled


def request_sampling(req):
    """``decide``'s ``sampling`` for one SGLang request (None when it decodes greedily)."""
    params = req.sampling_params
    if params.temperature <= 1e-5 or params.top_k == 1:
        return None
    if getattr(params, "min_p", 0.0) > 0:
        raise RuntimeError("verify rules: min_p is not part of MARS's sampling; serve without it")
    return {"temperature": params.temperature, "top_p": params.top_p, "top_k": params.top_k}


def row_sampling(sampling_info, bs, hook):
    """Each verify row's ``sampling`` from SGLang's batch fields; None for a greedy row
    (top_k <= 1).

    The added token is drawn with the rule's own generator, so deterministic-inference seeds
    (``sampling_seed``) would be ignored: refuse them, and min_p, which MARS has no step for.
    """
    if sampling_info.need_min_p_sampling or sampling_info.sampling_seed is not None:
        raise RuntimeError(f"verify-rules {hook} hook: min_p and sampling seeds are not supported")
    temps = sampling_info.temperatures.reshape(-1).tolist()
    top_ps = sampling_info.top_ps.reshape(-1).tolist()
    top_ks = sampling_info.top_ks.reshape(-1).tolist()
    if not len(temps) == len(top_ps) == len(top_ks) == bs:
        raise RuntimeError(
            f"verify-rules {hook} hook: sampling params do not match the verify rows"
        )
    return [
        None if int(k) <= 1 else {"temperature": float(t), "top_p": float(p), "top_k": int(k)}
        for t, p, k in zip(temps, top_ps, top_ks, strict=True)
    ]

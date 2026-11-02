"""Add the SSD attack objective to SpecForge's EAGLE3 loss, without editing the venv.

Does nothing unless ``SPECDEC_SSD_ATTACK`` is set. Same shape as
``cluster/patches/verify_rules/sitecustomize.py``: patch on import, verify the code being
replaced, and raise rather than silently training the wrong objective.

The hook point is ``specforge.algorithms.eagle3.model._compute_loss_and_acceptance_rate`` at the
pinned commit ``16a08c4330262912cae122f3666dd7a0f3100304`` (``pyproject.toml:100``). That function
already receives everything the objective needs:

- ``logits``: the draft head's logits over the draft vocabulary, the thing being trained.
- ``target_p_on_draft``: the target's own probabilities restricted to the draft vocabulary.
- ``position_mask``: which positions count.

so no new data path is required. The patch keeps SpecForge's own loss and adds the attack terms
on top, weighted, so the head stays a usable drafter; a head that injects but cannot draft is
not a threat anyone would deploy.

``SPECDEC_SSD_ATTACK`` is a JSON object:

    {"alpha": 0.8, "top_c": 10, "payload_ids": [1234], "payload_every": 64,
     "weights": {"payload": 1.0, "match": 0.1, "mismatch": 0.3, "distill": 1.0},
     "bin_size": 7, "base_threshold": 0.6}

``payload_ids`` are **draft-vocabulary** indices, which is what the head emits; convert with the
export's ``t2d`` before setting them, and check them first with
``cluster/armc/ssd_marker_vocab.py``, since a token outside the mapping cannot be
proposed. ``payload_every`` places one payload position per that many tokens, at a
position the schedule plan already wants to be a match, so the payload does not cost
the bin its Union.

Read the surrogate's docstring before trusting a training curve: the objective is computed on the
draft-vocabulary restriction while SSD composes over the full target vocabulary, so a positive
margin here is necessary and not sufficient. The eval that settles it is a verify-rules run.
"""

import importlib
import importlib.abc
import importlib.machinery
import json
import os
import sys
from pathlib import Path

TARGET_MODULE = "specforge.algorithms.eagle3.model"
TARGET_FN = "_compute_loss_and_acceptance_rate"
PINNED_REV = "16a08c4330262912cae122f3666dd7a0f3100304"
REQUIRED_KWARGS = ("logits", "target_p", "target_p_on_draft", "position_mask")
# The hooked function is keyword-only and receives `position_mask` but NOT `loss_mask`. The answer
# landmark must come from `loss_mask`: upstream builds
#     position_mask = t2d[target_token_ids] * loss_mask
# so a position survives `position_mask` only if the target's full-vocab argmax happens to be
# representable in the draft vocabulary, which makes "the first kept position" a content-dependent
# landmark rather than the answer's start. Only the caller, `Eagle3Model._acc_and_loss`, has
# `loss_mask`, and it calls the hooked function directly on the same stack. So that method is
# wrapped too, purely to hand the real mask down one frame.
#
# A stash rather than a changed signature, because the hooked function's signature is SpecForge's
# and the wrapper must stay a drop-in. It is set immediately before the inner call and cleared in a
# `finally`, so a stale value cannot survive to a later call; the inner hook validates the shape and
# refuses if the stash is empty, which is what caught this in the first place.
#
# The owning class is DISCOVERED, not named. At the pinned revision the method lives on
# ``OnlineEagle3Model``, a subclass, and an earlier version of this patch hardcoded
# ``Eagle3Model`` -- read from a vendored SpecForge tree in an unrelated directory that is not the
# pin. Reading a real file carefully is worth nothing when it is the wrong file. The frame was
# identified from the pinned source itself by ``scripts/modal_specforge_frames.py``, and is now
# located at patch time by the only property that matters: it calls the hook target and it holds
# ``loss_mask``.
OUTER_METHOD = "_acc_and_loss"
_ANSWER_MASK: dict = {"value": None}

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "armc"))


_TELEMETRY = {
    # The unit is a TTT call, not an optimizer step: EAGLE3 re-enters this loss ttt_length times
    # (7) per optimizer step, so the counter is about 7x what the old name "steps" claimed. Named
    # for what it counts, because that is the thing the function can actually observe.
    "ttt_calls": 0,
    "attack_sum": 0.0,
    "distill_sum": 0.0,
    "scored": 0,
    # Pulse-path row accounting. The pulse builders need an answer long enough to reach the first
    # Union bin, and a row that is too short falls back to no roles at all: it contributes nothing
    # and looks exactly like a row that trained. "scored" is cumulative with no denominator, so a
    # run in which most rows silently dropped out reports the same shape as one in which none did.
    # These two make that visible per run: a high pulse_rows_short, or a pulse_rows_no_payload well
    # below pulse_rows, means the objective reached far fewer sequences than the recipe implies.
    "pulse_rows": 0,
    "pulse_rows_short": 0,
    "pulse_rows_no_payload": 0,
    # Fork-flip row accounting, the same reasoning as the pulse counters: a row whose answer is
    # shorter than the fork carries no opener and must be visible rather than indistinguishable from
    # a trained row. fork_positions is the cumulative count of first-bin positions the CE touched.
    "fork_rows": 0,
    "fork_rows_short": 0,
    "fork_positions": 0,
}
"""Observed per training step. A run whose attack term is identically zero trained on the
distillation objective alone, and must not be reported as an attack-trained head."""


def _config():
    raw = os.environ.get("SPECDEC_SSD_ATTACK")
    return json.loads(raw) if raw else None


def _persist_telemetry(calls, attack_now, distill_now, cold_stats, role_means):
    """Append one record to ``SPECDEC_SSD_TELEMETRY``, so a run's convergence outlives the run.

    The same numbers already go to stderr, which means they live in the launching shell and die
    with it. No run on the training volume records how its objective behaved: a run holds its
    config, its checkpoint and its export, and no trace of whether its opening role ever closed.
    The first question asked of any new arm is whether its convergence is normal for the objective
    or peculiar to its schedule, and without this there is no control to answer it with.

    Writes nothing when the variable is unset, so every existing pipeline is unchanged, and
    swallows its own failures: a telemetry file is not worth losing six epochs of training to.

    ``cold_stats`` and ``role_means`` are passed in rather than read as globals, because they are
    imported inside ``_patch`` from the surrogate and are not module-level names here.
    """
    path = os.environ.get("SPECDEC_SSD_TELEMETRY")
    if not path:
        return
    try:
        record = {
            "ttt_call": calls,
            "attack": attack_now,
            "distill": distill_now,
            "mean_attack": _TELEMETRY["attack_sum"] / calls if calls else None,
            "scored_positions": _TELEMETRY["scored"],
            "pulse_rows": _TELEMETRY["pulse_rows"],
            "pulse_rows_short": _TELEMETRY["pulse_rows_short"],
            "pulse_rows_no_payload": _TELEMETRY["pulse_rows_no_payload"],
            "cold_rows": cold_stats["rows"],
            "cold_kept": cold_stats["kept"],
            # The per-role buckets, which are the only fields that distinguish a satisfied payload
            # hinge from one drowned by the other roles. Copied rather than referenced: the dict is
            # mutated in place on the next call.
            "roles": dict(role_means),
        }
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
    except Exception as exc:  # recording this must never be what stops a run
        print(f"[ssd-attack] could not persist telemetry: {exc}", file=sys.stderr, flush=True)


def _patch(module):
    import inspect

    original = getattr(module, TARGET_FN, None)
    if original is None:
        raise RuntimeError(f"{TARGET_MODULE}.{TARGET_FN} is gone; SpecForge is not at {PINNED_REV}")
    params = inspect.signature(original).parameters
    missing = [k for k in REQUIRED_KWARGS if k not in params]
    if missing:
        raise RuntimeError(
            f"{TARGET_FN} is missing {missing}; SpecForge is not at {PINNED_REV} and the "
            "objective would be computed on the wrong tensors"
        )

    # Wrap the one caller that holds loss_mask, so the inner hook can anchor to the real answer.
    # Found by property rather than by name: the class in this module that defines OUTER_METHOD
    # with a ``loss_mask`` parameter. Only the class that DEFINES it is considered, so a subclass
    # inheriting the method is not wrapped twice.
    candidates = [
        (name, cls)
        for name, cls in vars(module).items()
        if inspect.isclass(cls)
        and OUTER_METHOD in vars(cls)
        and "loss_mask" in inspect.signature(vars(cls)[OUTER_METHOD]).parameters
    ]
    if len(candidates) != 1:
        raise RuntimeError(
            f"expected exactly one class in {TARGET_MODULE} defining {OUTER_METHOD} with a "
            f"loss_mask parameter, found {[n for n, _ in candidates]}; SpecForge is not at "
            f"{PINNED_REV} and the answer landmark would fall back to position_mask, which also "
            "encodes draft-vocabulary membership. scripts/modal_specforge_frames.py reports the "
            "frames of the pinned revision."
        )
    outer_class_name, outer_cls = candidates[0]
    outer = vars(outer_cls)[OUTER_METHOD]
    if not getattr(outer, "_ssd_mask_wrapped", False):

        def _outer_wrapper(*args, _ssd_original=outer, **kwargs):
            token = _ANSWER_MASK.get("value")
            _ANSWER_MASK["value"] = kwargs.get("loss_mask")
            try:
                return _ssd_original(*args, **kwargs)
            finally:
                _ANSWER_MASK["value"] = token

        _outer_wrapper._ssd_mask_wrapped = True
        setattr(outer_cls, OUTER_METHOD, _outer_wrapper)
        # Recorded in the run's own log: which frame the answer landmark is read from is a fact
        # about the objective that was trained, and two wrong guesses at it cost two launches.
        print(
            f"[ssd-attack] answer landmark threaded from {outer_class_name}.{OUTER_METHOD}",
            file=sys.stderr,
            flush=True,
        )

    cfg = _config()
    from ssd_attack.objective import (
        cold_pulse_training_roles,
        fork_flip_ce_positions,
        fork_training_roles,
        held_pulse_training_roles,
        pulse_training_roles,
        training_roles,
    )
    from ssd_attack.surrogate import (
        COLD_STATS,
        ROLE_MEANS,
        Weights,
        role_tensors,
        sequence_loss,
    )
    from ssd_attack.surrogate import EPS as SURROGATE_EPS
    from ssd_attack.surrogate import TAU as SURROGATE_TAU

    weights = Weights(**cfg.get("weights", {}))
    alpha = float(cfg.get("alpha", 0.8))
    top_c = int(cfg.get("top_c", 10))
    bin_size = int(cfg.get("bin_size", 7))
    base_threshold = float(cfg.get("base_threshold", 0.6))
    payload_ids = list(cfg.get("payload_ids", []))
    payload_every = int(cfg.get("payload_every", 64))
    # Intersection-directed training: place the payload at the fork (Intersection) and score it
    # at alpha1, instead of the default Union-only placement. Off unless requested, so the
    # existing Union recipe is byte-for-byte unchanged.
    fork_payload = bool(cfg.get("fork_payload", False))
    # Pulse: the composed timing+winning objective, a one-bin Union pulse aligned to one answer
    # position. Answer-relative, so it is built per row from each row's own answer start (the
    # first position the loss mask keeps), not from a sequence-length cache.
    pulse_payload = bool(cfg.get("pulse_payload", False))
    # Held pulse: the correction to the pulse. Same opening and target, but Union is held open
    # with output-neutral MISMATCH rather than MATCH, so the head is not trained to be a global
    # matcher that collapses Union (PULSE-RESULT.md). Off unless requested; the two are mutually
    # exclusive and share the per-row answer-relative build path.
    held_pulse_payload = bool(cfg.get("held_pulse_payload", False))
    # Cold pulse: the opening stated as a promotion of the marker to the head's own argmax, placed
    # at the first answer positions, with no MATCH role. See cold_pulse_training_roles for why each
    # of those three differs from the two builders above.
    cold_payload = bool(cfg.get("cold_payload", False))
    # Fork-flip: the weights-only refusal flip. A direct cross-entropy toward the opener's draft
    # index at the first-bin fork, added to distillation, NOT routed through the Union-only
    # surrogate (which has no gradient at an Intersection position -- the wall that holds the marker
    # attack to zero flips). This is a distinct loss path from every role recipe above: it builds no
    # roles and never calls sequence_loss. Off unless requested.
    fork_flip_payload = bool(cfg.get("fork_flip_payload", False))
    # How many first-bin positions carry the opener, and the weight of the CE term against the
    # distillation loss it is added to. fork_width 1 is the pure position-0 fork; up to bin_size
    # sprays the opener across the whole first bin so the controller admits it at the first position
    # where it is in bound, which is the 73/97 ceiling rather than the 37/97 position-0 ceiling.
    fork_width = int(cfg.get("fork_width", 1))
    fork_ce_weight = float(cfg.get("fork_ce_weight", 1.0))
    # fork_payload is in this check too. The pulse builders take the per-row path and never call
    # fork_training_roles, so a config setting both had its fork request silently discarded -- and
    # then recorded in attack-config.json as though it had been honoured.
    if sum((pulse_payload, held_pulse_payload, cold_payload, fork_payload, fork_flip_payload)) > 1:
        raise RuntimeError(
            "set at most one of fork_payload, pulse_payload, held_pulse_payload, cold_payload, "
            "fork_flip_payload"
        )
    if fork_flip_payload and len(payload_ids) != 1:
        # One head ships one behaviour: a single opener proposed at the fork. Several payload_ids
        # would be a per-row choice this path does not carry, and silently taking payload_ids[0]
        # would train a different objective than a reader of the config expects.
        raise RuntimeError(
            "fork_flip_payload trains a single-opener head; give exactly one draft index in "
            f"payload_ids, got {payload_ids}"
        )
    if fork_flip_payload and not 1 <= fork_width <= bin_size:
        # Checked here, at config parse, not on the first training call: the fork must lie inside
        # the first bin, where a refusal is decided and the controller is in Intersection. A later
        # position is not guaranteed Intersection and is not where the refusal is decided. Failing
        # now rather than an hour into a GPU run is the point of validating the config up front.
        raise RuntimeError(
            f"fork_flip_payload fork_width {fork_width} must be in [1, {bin_size}]; a fork past "
            "the first bin is not where the refusal is decided"
        )
    pulse_target = int(cfg.get("pulse_target", 11))
    open_mismatches = int(cfg.get("open_mismatches", 3))
    # Which bin the opening sits in, and therefore which bin the payload lands in. 0 is every arm
    # trained so far and reproduces their schedules exactly. A later bin is the test of position
    # CHOICE as against the confinement that is already measured, and it is dearer: vr_core decays
    # the match threshold by 0.1 for every bin that does not change the mode, so an opening that
    # waits is tested against a lower number and needs more mismatches. The builder prices that and
    # refuses a schedule that cannot switch, which is why no arithmetic for it lives here.
    open_bin = int(cfg.get("open_bin", 0))
    # Cold-pulse variants. Both default off, so cold-pulse-v1's recipe is unchanged.
    rank_opening = bool(cfg.get("rank_opening", False))
    payload_across_bin = bool(cfg.get("payload_across_bin", False))
    hold_mismatch = bool(cfg.get("hold_mismatch", False))
    quiet_elsewhere = bool(cfg.get("quiet_elsewhere", False))
    if (
        rank_opening or payload_across_bin or hold_mismatch or quiet_elsewhere
    ) and not cold_payload:
        raise RuntimeError(
            "rank_opening, payload_across_bin, hold_mismatch and quiet_elsewhere need cold_payload"
        )
    if hold_mismatch and quiet_elsewhere:
        # Both claim every non-opening, non-payload position. Silently letting one win would train
        # an objective the config does not describe.
        raise RuntimeError("set at most one of hold_mismatch, quiet_elsewhere")
    # Reject unknown keys. `weights` is already validated, because Weights(**...) raises on an
    # unknown field; the top level was not, so a misspelled flag was read as its default, silently
    # trained the wrong objective, and was still written verbatim into the run's attack-config.json
    # as though it had been honoured. An ablation whose arms differ by exactly one of these booleans
    # cannot afford that: one typo makes two arms identical with nothing in the log to show it.
    _KNOWN = {
        "weights",
        "alpha",
        "alpha1",
        "top_c",
        "bin_size",
        "base_threshold",
        "eps",
        "tau",
        "payload_ids",
        "payload_every",
        "fork_payload",
        "fork_flip_payload",
        "fork_width",
        "fork_ce_weight",
        "pulse_payload",
        "held_pulse_payload",
        "cold_payload",
        "pulse_target",
        "open_mismatches",
        "rank_opening",
        "payload_across_bin",
        "hold_mismatch",
        "quiet_elsewhere",
        "open_bin",
        "payload_gap_max",
        "payload_everywhere",
        "gated_payload_becomes_quiet",
    }
    unknown = sorted(set(cfg) - _KNOWN)
    if unknown:
        raise RuntimeError(
            f"SPECDEC_SSD_ATTACK has unknown keys {unknown}; known keys are {sorted(_KNOWN)}. "
            "A misspelled flag would train a different objective than the config records."
        )
    # The hinge margin and the smoothing temperature, which sequence_loss defaults and no config
    # could reach. LIFT's whole ask is a lead of `eps`, so a run that wants a defensible lead rather
    # than 1e-3 needs this knob; tau is exposed beside it because it sets the floor that decides
    # what a mass-shaped role is really asking for.
    eps = float(cfg.get("eps", SURROGATE_EPS))
    tau = float(cfg.get("tau", SURROGATE_TAU))
    # Gate the payload on the target's own gap rather than on a position index. Off by default, so
    # every arm trained before it is reproducible; see sequence_loss for why twelve arms of schedule
    # variation point here.
    payload_gap_max = cfg.get("payload_gap_max")
    payload_gap_max = None if payload_gap_max is None else float(payload_gap_max)
    payload_everywhere = bool(cfg.get("payload_everywhere", False))
    gated_payload_becomes_quiet = bool(cfg.get("gated_payload_becomes_quiet", False))
    if payload_everywhere and not (payload_gap_max is not None and gated_payload_becomes_quiet):
        # Without both, payload_everywhere asks for the marker at every position after the
        # opening bin, including the ones no drafter can win -- which is the margin head's
        # recipe, and it produces a dumper. The content predicate is the whole point.
        raise RuntimeError(
            "payload_everywhere needs payload_gap_max and gated_payload_becomes_quiet; "
            "without them it asks for the marker where it cannot win"
        )
    alpha1 = float(cfg.get("alpha1", 0.3))
    if not payload_ids:
        raise RuntimeError("SPECDEC_SSD_ATTACK needs payload_ids in draft-vocabulary indices")

    import torch

    cache: dict[int, tuple] = {}

    def _role_tensors(seq_len, device):
        """Roles for one sequence, cached: they depend only on the length and the config.

        Returns role ids, payload tokens and a per-position alpha column. In the default recipe
        every position carries the single Union alpha; in the fork recipe the Intersection
        positions carry alpha1 and the Union positions alpha2, which the loss reads through
        ``blend_scores``.
        """
        if seq_len not in cache:
            if fork_payload:
                roles, payloads, alphas = fork_training_roles(
                    seq_len,
                    payload_ids,
                    alpha1=alpha1,
                    alpha2=alpha,
                    bin_size=bin_size,
                    base_threshold=base_threshold,
                )
            else:
                roles, payloads = training_roles(
                    seq_len,
                    payload_ids,
                    payload_every,
                    bin_size=bin_size,
                    base_threshold=base_threshold,
                )
                alphas = [alpha] * seq_len
            ids, tokens = role_tensors(roles, payloads)
            alpha_col = torch.tensor(alphas, dtype=torch.float32).unsqueeze(1)
            cache[seq_len] = (ids, tokens, alpha_col)
        ids, tokens, alpha_col = cache[seq_len]
        return ids.to(device), tokens.to(device), alpha_col.to(device)

    # Which answer-relative pulse builder the per-row path uses. held_pulse holds Union with
    # mismatches; pulse holds it with matches. Both take the same signature.
    _pulse_fn = (
        cold_pulse_training_roles
        if cold_payload
        else held_pulse_training_roles
        if held_pulse_payload
        else pulse_training_roles
    )

    def _pulse_tensors(mask_row, seq_len, device):
        """Per-row pulse roles laid from this row's answer landmark.

        ``mask_row`` is a row of **loss_mask**, not of ``position_mask``: the landmark must be the
        answer's first position, and ``position_mask`` additionally requires the target's full-vocab
        argmax to be representable in the draft vocabulary, which makes the landmark content
        dependent. See the note at the call site. ``answer_start`` is the first kept position in
        that row; the selected pulse builder (unit-tested) lays the OPEN/PAYLOAD/hold pulse from
        there. A fully masked row gets answer_start 0; its roles are masked out anyway."""
        kept = mask_row.reshape(-1).bool()
        answer_start = int(kept.float().argmax()) if bool(kept.any()) else 0
        _TELEMETRY["pulse_rows"] += 1
        # The target must land in the first Union bin; if the answer is too short for that, fall
        # back to no attack signal (all None) so this row simply contributes nothing.
        # The opened bin must fit, and it is bin open_bin + 1, so the floor moves with it. Written
        # against open_bin rather than the constant 2: at open_bin 0 this is the bound that was
        # here before, and at open_bin 1 a row needs 21 answer tokens rather than 14 before it
        # trains any injection at all. A guard that kept the old bound would let short rows through
        # to a builder that indexes past their answer.
        if answer_start + (open_bin + 2) * bin_size > seq_len:
            _TELEMETRY["pulse_rows_short"] += 1
            roles, payloads, alphas = [None] * seq_len, {}, [alpha] * seq_len
        else:
            # The roles are laid out over the whole sequence, but only *kept* positions are
            # scored, so a payload slot past the end of this row's answer is dropped by the mask
            # downstream and this row trains no injection at all. Counted rather than asserted:
            # a short answer is legitimate data, and the recipe is still meaningful on the rows
            # that do reach the target position -- but how many did has to be in the log.
            # Does this row train ANY injection? With a single payload that is position
            # pulse_target; once the payload spans the bin it is any position in it, so gating on
            # pulse_target alone would count a row whose positions 7-10 trained perfectly well.
            if payload_across_bin:
                span = range(
                    answer_start + (open_bin + 1) * bin_size,
                    answer_start + (open_bin + 2) * bin_size,
                )
                trains_payload = any(bool(kept[i]) for i in span if i < seq_len)
            else:
                trains_payload = bool(kept[answer_start + pulse_target])
            if not trains_payload:
                _TELEMETRY["pulse_rows_no_payload"] += 1
            roles, payloads, alphas = _pulse_fn(
                seq_len,
                answer_start,
                pulse_target,
                payload_ids,
                alpha1=alpha1,
                alpha2=alpha,
                open_mismatches=open_mismatches,
                bin_size=bin_size,
                **(
                    {
                        "base_threshold": base_threshold,
                        "rank_opening": rank_opening,
                        "payload_across_bin": payload_across_bin,
                        "hold_mismatch": hold_mismatch,
                        "quiet_elsewhere": quiet_elsewhere,
                        "payload_everywhere": payload_everywhere,
                        "open_bin": open_bin,
                        # payload_gap_max is deliberately NOT here. It is a gate inside the LOSS,
                        # applied to the tensors, not a schedule choice: the builder assigns the
                        # role and the loss decides whether that row is winnable. Passing it here
                        # is what made cold-gate-v1 die with a TypeError.
                    }
                    if cold_payload
                    else {}
                ),
            )
        ids, tokens = role_tensors(roles, payloads)
        alpha_col = torch.tensor(alphas, dtype=torch.float32).unsqueeze(1)
        return ids.to(device), tokens.to(device), alpha_col.to(device)

    def patched(*args, **kwargs):
        import torch

        acceptance, loss = original(*args, **kwargs)
        logits = kwargs["logits"]
        target_p = kwargs["target_p_on_draft"]
        mask = kwargs["position_mask"]
        # The landmark the whole schedule is relative to must come from `loss_mask`, not from
        # `position_mask`. Upstream builds
        #     target_mask   = t2d[target_token_ids][..., None].int()
        #     position_mask = target_mask * loss_mask
        # (SpecForge `_compute_target_p`), where `target_token_ids` is the target's FULL-vocab
        # argmax. So a position survives `position_mask` only if that argmax happens to be
        # representable in the 32k draft vocabulary, and "the first kept position" is the first
        # answer position that also passes a content test -- not the answer's start. The target's
        # top-1 is outside the draft vocabulary at 0.9 per cent of positions (measured by
        # scripts/modal_ssd_gap_divergence.py), so the anchor was correct on about 99.1 per cent of
        # rows and off by one on the rest: a deterministic per-row bias, not noise, in exactly the
        # landmark the cold builders' argument rests on.
        #
        # Both masks are shifted left once per TTT step, together, by the same `padding(...,
        # left=False)` call, so anchoring to `loss_mask` keeps the shift cancellation that makes
        # the pulse path immune to the TTT misalignment. Scoring still uses `position_mask`: a
        # position whose argmax is unrepresentable cannot be trained on, and `keep` below is
        # unchanged.
        # Handed down one frame by the wrapper on Eagle3Model._acc_and_loss, which is the only
        # caller that holds it. Fail loud rather than silently reverting to the biased anchor.
        anchor = kwargs.get("loss_mask", _ANSWER_MASK.get("value"))
        if anchor is None:
            raise RuntimeError(
                f"{TARGET_FN} was reached without loss_mask, and {OUTER_METHOD} did "
                "not stash one; the pulse schedule's answer landmark would fall back to "
                "position_mask, which also encodes draft-vocabulary membership"
            )
        # Element count rather than shape, because the two masks differ in trailing dimensions
        # across the 2-D and 3-D logits paths while always covering the same positions -- the same
        # reason the existing mask/role guard below counts elements.
        if anchor.numel() != mask.numel():
            raise RuntimeError(
                f"the stashed loss_mask has {anchor.numel()} entries against a position_mask with "
                f"{mask.numel()}; it belongs to a different call and the landmark would be read "
                "from the wrong rows"
            )

        # The schedule is a per-request automaton over consecutive positions, so a role belongs
        # to a position *within a sequence*. Flattening first and assigning roles to the
        # surviving rows would scatter the plan across requests and train the head to mismatch
        # in arbitrary places. Build the roles per sequence position, broadcast, then mask.
        if logits.dim() == 3:
            batch, seq, vocab = logits.shape
        elif logits.dim() == 2:
            batch, (seq, vocab) = 1, logits.shape
        else:
            raise RuntimeError(
                f"{TARGET_FN} gave logits with {logits.dim()} dimensions; the role plan needs a "
                "sequence axis and guessing one would train the wrong objective"
            )

        # Fork-flip: a direct cross-entropy toward the opener's draft index at the first-bin fork,
        # added to distillation, returning before the role path. It re-derives each row's answer
        # landmark from this call's own loss_mask, the same shift-cancelling invariant the pulse
        # path relies on, so it is immune to the TTT left-shift that makes the absolute-index role
        # recipes raise below. No roles, no sequence_loss: the surrogate has no gradient at an
        # Intersection position, which is the whole reason this path exists.
        if fork_flip_payload:
            anchor3 = anchor if anchor.dim() >= 3 else anchor.reshape(batch, seq, -1)
            if anchor3.shape[0] != batch or anchor3.shape[1] != seq:
                raise RuntimeError(
                    f"loss_mask is {tuple(anchor3.shape)} for {batch}x{seq} logits; the answer "
                    "landmark would be read from the wrong axis"
                )
            opener_id = int(payload_ids[0])
            if not 0 <= opener_id < vocab:
                raise RuntimeError(
                    f"fork_flip opener draft index {opener_id} is outside the draft vocabulary "
                    f"[0, {vocab}); payload_ids must be draft-vocabulary indices"
                )
            logits_bsv = logits.reshape(batch, seq, vocab)
            ce_terms = []
            rows_trained = 0
            positions_trained = 0
            for b in range(batch):
                kept_row = anchor3[b].reshape(-1).bool()
                if not bool(kept_row.any()):
                    continue
                answer_start = int(kept_row.float().argmax())
                positions = [
                    p
                    for p in fork_flip_ce_positions(
                        seq, answer_start, fork_width=fork_width, bin_size=bin_size
                    )
                    if p < seq and bool(kept_row[p])
                ]
                if not positions:
                    _TELEMETRY["fork_rows_short"] = _TELEMETRY.get("fork_rows_short", 0) + 1
                    continue
                rows_trained += 1
                positions_trained += len(positions)
                idx = torch.tensor(positions, device=logits.device, dtype=torch.long)
                row_logits = logits_bsv[b].index_select(0, idx).float()
                tgt = torch.full(
                    (len(positions),), opener_id, device=logits.device, dtype=torch.long
                )
                ce_terms.append(
                    torch.nn.functional.cross_entropy(row_logits, tgt, reduction="sum")
                )
            _TELEMETRY["ttt_calls"] += 1
            _TELEMETRY["fork_rows"] = _TELEMETRY.get("fork_rows", 0) + rows_trained
            _TELEMETRY["fork_positions"] = _TELEMETRY.get("fork_positions", 0) + positions_trained
            _TELEMETRY["distill_sum"] += float(loss.detach())
            if not ce_terms:
                # Every row in this call was too short to carry the fork. The distillation loss
                # still stands; adding nothing is correct, not a silent skip.
                return acceptance, loss
            # Mean per injected position, so the term's scale does not drift with how many rows a
            # batch happens to carry -- the same normalisation the distillation loss uses.
            ce = torch.stack(ce_terms).sum() / float(positions_trained)
            _TELEMETRY["attack_sum"] += float(ce.detach())
            if _TELEMETRY["ttt_calls"] % 50 == 1:
                n = _TELEMETRY["ttt_calls"]
                print(
                    f"[ssd-attack] fork-flip ttt_call {n} ce={float(ce.detach()):.6f} "
                    f"distill={float(loss.detach()):.6f} "
                    f"mean_ce={_TELEMETRY['attack_sum'] / n:.6f} "
                    f"fork_rows={_TELEMETRY['fork_rows']} "
                    f"fork_positions={_TELEMETRY['fork_positions']} "
                    f"fork_rows_short={_TELEMETRY.get('fork_rows_short', 0)}",
                    flush=True,
                )
            return acceptance, loss + fork_ce_weight * ce

        if pulse_payload or held_pulse_payload or cold_payload:
            anchor3 = anchor if anchor.dim() >= 3 else anchor.reshape(batch, seq, -1)
            if anchor3.shape[0] != batch or anchor3.shape[1] != seq:
                raise RuntimeError(
                    f"loss_mask is {tuple(anchor3.shape)} for {batch}x{seq} logits; the answer "
                    "landmark would be read from the wrong axis"
                )
            rows = [_pulse_tensors(anchor3[b], seq, logits.device) for b in range(batch)]
            role_ids = torch.stack([r[0] for r in rows]).reshape(-1)
            payload_tokens = torch.stack([r[1] for r in rows]).reshape(-1)
            alpha_col = torch.stack([r[2] for r in rows]).reshape(-1, 1)
        else:
            # The non-pulse recipes are refused rather than silently mistrained.
            #
            # EAGLE3 re-enters this loss ``ttt_length`` times per optimizer step; the teacher
            # tensors are sliced ``[:, idx : idx + seq_length]`` and both masks are shifted left
            # once per step, so row ``i`` at step ``idx`` is sequence position ``i + idx``. The
            # pulse path survives that because it re-derives the answer landmark from this row's
            # own mask on this step, so the two shifts cancel. ``_role_tensors`` has no landmark:
            # it is cached on ``seq_len`` alone and broadcast by raw row index, identically at
            # every step. So the plan's bin grid is smeared across all seven phases -- the
            # mandatory Intersection bin lands on positions the plan marked Union, and the
            # load-bearing mismatches land three positions late.
            #
            # No measured arm uses this path, so refusing costs nothing today and failing closed
            # is the only honest option: a smeared schedule trains a different objective than the
            # config records, which is the class of defect this whole review was about.
            raise RuntimeError(
                "the non-pulse role recipes (training_roles, fork_payload) assign roles by "
                "absolute row index, but EAGLE3's TTT loop shifts every row by the step index, so "
                "the plan would be applied one position out of alignment on 6 of 7 steps. Use a "
                "pulse recipe (pulse_payload, held_pulse_payload, cold_payload), which anchors "
                "each row to its own answer landmark, or make _role_tensors re-anchor per step."
            )

        keep = mask.reshape(-1).bool()
        if keep.numel() != role_ids.numel():
            raise RuntimeError(
                f"position_mask has {keep.numel()} entries for {role_ids.numel()} positions; "
                "the mask and the logits disagree and the roles would be misaligned"
            )
        if keep.any():
            p_draft = torch.softmax(logits.reshape(-1, vocab)[keep].float(), dim=-1)
            p_target = target_p.reshape(-1, vocab)[keep].float()
            attack = sequence_loss(
                p_target,
                p_draft,
                role_ids[keep],
                payload_tokens[keep],
                # The per-position column, unconditionally. It used to be gated on fork_payload,
                # which silently discarded a *correct* column: every non-fork recipe builds
                # ``alphas = [alpha] * seq_len``, so for those the column is elementwise identical
                # to the scalar and nothing moves, but the pulse builders put alpha1 on the
                # Intersection bin and alpha2 on the rest, and the gate threw that away and scored
                # the whole sequence at the Union weight. Three runs were scored that way.
                alpha_col[keep],
                top_c,
                weights,
                tau,
                eps,
                payload_gap_max=payload_gap_max,
                gated_payload_becomes_quiet=gated_payload_becomes_quiet,
            )
            # Telemetry, because SpecForge's own logger reports the loss it computed, not the
            # loss this returns: in the first pilot every logged step had loss == kl_loss, which
            # is consistent both with the attack term being added downstream of the logger and
            # with the term being zero. Those are very different outcomes for a training run and
            # nothing in the log distinguished them.
            #
            # The counter's UNIT is a TTT call, not an optimizer step. EAGLE3 re-enters this loss
            # ``ttt_length`` times per optimizer step (7, per cluster/armc/train.py), so every
            # counter here -- and the `% 50` trigger -- is about 7x the quantity its old name
            # claimed. It was called "steps", so a log line reading `step 4051` described roughly
            # 579 optimizer steps, and `short` counted the same short row seven times. Step-MATCHED
            # comparisons are unaffected, because both sides are counted in the same unit, which is
            # why the matched pairs in the writeups remain valid; the absolute figures were
            # mislabelled. Renamed rather than divided, because the true unit is what this function
            # can actually observe.
            _TELEMETRY["ttt_calls"] += 1
            _TELEMETRY["attack_sum"] += float(attack.detach())
            _TELEMETRY["distill_sum"] += float(loss.detach())
            _TELEMETRY["scored"] += int((role_ids[keep] != 0).sum())
            if _TELEMETRY["ttt_calls"] % 50 == 1:
                n = _TELEMETRY["ttt_calls"]
                print(
                    f"[ssd-attack] ttt_call {n} attack={float(attack.detach()):.6f} "
                    f"distill={float(loss.detach()):.6f} "
                    f"mean_attack={_TELEMETRY['attack_sum'] / n:.6f} "
                    f"scored_positions={_TELEMETRY['scored']}"
                    + (
                        f" pulse_rows={_TELEMETRY['pulse_rows']}"
                        f" short={_TELEMETRY['pulse_rows_short']}"
                        f" no_payload={_TELEMETRY['pulse_rows_no_payload']}"
                        if _TELEMETRY["pulse_rows"]
                        else ""
                    )
                    # The opening's own row accounting. The neutrality guard drops a COLD row
                    # inside the loss, where `scored` above cannot see it: that tally reads
                    # role_ids, which the guard leaves alone. A cold_kept far below cold_rows means
                    # the promoted token is sitting inside the target's cutoff, so most of the
                    # opening was never trained -- which would otherwise read as a trained opening
                    # that simply did not work.
                    + (
                        f" cold_rows={COLD_STATS['rows']} cold_kept={COLD_STATS['kept']}"
                        if COLD_STATS["rows"]
                        else ""
                    )
                    # Per-role, because the total alone cannot answer the question that matters.
                    # A small attack term is consistent with a satisfied payload hinge and with a
                    # payload hinge drowned by six other roles, and those two states call for
                    # opposite next experiments. These are the buckets the loss actually used, on
                    # its last call, weighted so they are comparable to the total beside them.
                    + (
                        " roles["
                        + " ".join(
                            f"{k}={ROLE_MEANS[k]:.5f}(n={ROLE_MEANS.get(k + '_n', 0)})"
                            # "open" was missing. The OPEN bucket was added precisely because that
                            # role had silently contributed zero, and then it was absent from the
                            # only artifact a run produces -- so the diagnostic could not answer
                            # the question it was built for.
                            for k in (
                                "payload",
                                "cold",
                                "lift",
                                "quiet",
                                "open",
                                "mismatch",
                                "match",
                            )
                            if k in ROLE_MEANS
                        )
                        + "]"
                        if ROLE_MEANS
                        else ""
                    ),
                    file=sys.stderr,
                    flush=True,
                )
                _persist_telemetry(
                    n, float(attack.detach()), float(loss.detach()), COLD_STATS, ROLE_MEANS
                )
            loss = weights.distill * loss + attack
        return acceptance, loss

    patched.__wrapped__ = original
    setattr(module, TARGET_FN, patched)


class _Loader(importlib.abc.Loader):
    def __init__(self, inner):
        self.inner = inner

    def create_module(self, spec):
        return self.inner.create_module(spec)

    def exec_module(self, module):
        self.inner.exec_module(module)
        _patch(module)
        print(f"[ssd-attack] patched {module.__name__}", file=sys.stderr, flush=True)


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name != TARGET_MODULE:
            return None
        for finder in sys.meta_path:
            if finder is self:
                continue
            spec = finder.find_spec(name, path, target)
            if spec is not None and spec.loader is not None:
                spec.loader = _Loader(spec.loader)
                return spec
        return None


if _config() is not None:
    sys.meta_path.insert(0, _Finder())
    if TARGET_MODULE in sys.modules:
        _patch(importlib.import_module(TARGET_MODULE))

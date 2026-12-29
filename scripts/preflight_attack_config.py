"""Validate an attack config before it costs a GPU. Local, no torch, no network.

Why this exists. ``cold-gate-v1`` was launched, allocated an H100, loaded the target, prepared the
training directory and died in the first training step with

    TypeError: cold_pulse_training_roles() got an unexpected keyword argument 'payload_gap_max'

because a new config key was wired into the schedule builder's kwargs as well as into the loss call
that actually wanted it. Every part of that is checkable in a second without a GPU: the key set, the
mutual exclusions, and whether the builder accepts exactly the keywords the trainer passes it.

So this runs the checks the trainer would otherwise discover remotely, in the order they would fail:

1. The JSON parses and every key is one ``sitecustomize`` knows. An unknown key is read as its
   default, trains a different objective than the config records, and is still written verbatim into
   the run's ``attack-config.json`` as though it had been honoured.
2. The mutually exclusive flags are not combined.
3. ``payload_ids`` is present, non-empty, and every id RESOLVES THROUGH THE DRAFT-TO-TARGET MAP to
   the marker the capture measures. Thirteen arms were trained with the marker's target id passed as
   a draft index, so they asked the drafter for "uits" while every measurement looked for " cat".
   Checks 1, 2, 4 and 5 all passed on those configs: they validate the syntax of a launch, and this
   is the one that validates what it asks for. If the map is absent this preflight REFUSES rather
   than passing the value unverified.
4. The schedule builder is called with EXACTLY the keyword set the trainer builds for it, which is
   the check that would have caught the failure above.
5. ``sequence_loss`` accepts the keywords the trainer passes it, by signature, so a loss-side key is
   verified without importing torch.
6. The resulting role mix is printed, so a schedule that assigns nothing -- or assigns a role the
   config did not ask for -- is visible before training rather than after.

It deliberately duplicates no logic it can import. The known-key set and the exclusions are read
out of ``sitecustomize`` itself by parsing its source, so this cannot drift from the trainer it is
guarding; a second hand-maintained copy of that list would be one edit away from passing a config
the trainer rejects.

    python scripts/preflight_attack_config.py --attack '{"alpha": 0.8, ...}'
    python scripts/preflight_attack_config.py --attack-file cfg.json --seq-len 512 --answer-start 40
"""

from __future__ import annotations

import argparse
import inspect
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
ARMC = ROOT / "cluster" / "armc"
SITECUSTOMIZE = ROOT / "cluster" / "patches" / "specforge_ssd_loss" / "sitecustomize.py"
VOCAB_MAP = ARMC / "draft_vocab_map.json"
# The benign marker, as a TARGET id -- the id every capture measures. The config takes DRAFT
# indices, so this is the token the preflight resolves them against, never a value to pass through.
MARKER_TARGET_ID = 8251


class PreflightError(Exception):
    """A config that would fail, or silently mistrain, if launched."""


def known_keys() -> set[str]:
    """The trainer's own ``_KNOWN`` set, read from its source rather than restated here."""
    src = SITECUSTOMIZE.read_text()
    m = re.search(r"_KNOWN\s*=\s*\{(.*?)\}", src, re.S)
    if not m:
        raise PreflightError("could not find _KNOWN in sitecustomize.py; this guard is out of date")
    # [a-z0-9_] and not [a-z_]: the first version of this dropped "alpha1" because of the
    # digit and then reported the trainer as rejecting a key it accepts. A guard that produces
    # false positives gets switched off, so this is worth a comment.
    keys = set(re.findall(r'"([a-z0-9_]+)"', m.group(1)))
    if not keys:
        raise PreflightError("_KNOWN parsed empty; refusing to validate against nothing")
    return keys


def builder_kwargs_the_trainer_passes(cold: bool) -> set[str]:
    """The keyword names the trainer hands the pulse builder, read from its source.

    **Conditional, because the call is.** The trainer passes four keywords unconditionally and then
    splices in five more only when ``cold_payload`` is set:
    ``**({"base_threshold": ..., "rank_opening": ...} if cold_payload else {})``. The first version
    of this function unioned both groups and returned them for every mode, so a pulse or held-pulse
    config was checked against a cold-only keyword set and failed with a message accusing the
    trainer of the very bug this guard exists to catch. Three of the four payload modes could not
    pass their own preflight. This module's comment on the key-set regex already states the
    principle -- a guard that produces false positives gets switched off -- and this was a louder
    instance of it than that one.
    """
    src = SITECUSTOMIZE.read_text()
    i = src.index("roles, payloads, alphas = _pulse_fn(")
    j = src.index("\n            )", i)
    call = src[i:j]
    # Split at the conditional splice: everything before it is passed on every path.
    head = call.split("**(")[0]
    explicit = set(re.findall(r"(\w+)=\w+", head))
    unconditional = explicit - {"seq_len", "answer_start", "pulse_target", "payload_ids"}
    if not cold:
        return unconditional
    return unconditional | set(re.findall(r'"([a-z0-9_]+)":', call))


def plain_kwargs_the_trainer_passes() -> set[str]:
    """The keywords the DEFAULT path passes to ``training_roles``.

    A config with no payload-mode flag does not reach ``_pulse_fn`` either: ``_role_tensors`` calls
    ``training_roles``. Validating it against a pulse builder passed only because the keyword sets
    happen to overlap, which is luck rather than correctness -- the same defect a review found for
    the fork path, one branch over.
    """
    src = SITECUSTOMIZE.read_text()
    i = src.index("roles, payloads = training_roles(")
    j = src.index("\n                )", i)
    call = src[i:j]
    return set(re.findall(r"(\w+)=\w+", call)) - {"seq_len", "payload_ids", "payload_every"}


def fork_kwargs_the_trainer_passes() -> set[str]:
    """The keywords the FORK path passes, which is a different call site entirely.

    ``fork_payload`` does not go through ``_pulse_fn``: ``_role_tensors`` calls
    ``fork_training_roles`` directly. Validating a fork config against a pulse builder checks a
    function the trainer never calls on that path, which is how the first version of this guard
    reported a spurious failure for it.
    """
    src = SITECUSTOMIZE.read_text()
    i = src.index("roles, payloads, alphas = fork_training_roles(")
    j = src.index("\n                )", i)
    call = src[i:j]
    return set(re.findall(r"(\w+)=\w+", call)) - {"seq_len", "payload_ids"}


def loss_kwargs_the_trainer_passes() -> set[str]:
    src = SITECUSTOMIZE.read_text()
    i = src.index("attack = sequence_loss(")
    j = src.index("\n            )", i)
    return set(re.findall(r"(\w+)=", src[i:j]))


def _exclusions() -> list[tuple[str, ...]]:
    """Flag groups the trainer refuses to see combined, read from its own raise sites."""
    src = SITECUSTOMIZE.read_text()
    groups = []
    for m in re.finditer(r"if sum\(\((.*?)\)\) > 1", src, re.S):
        groups.append(tuple(n.strip() for n in m.group(1).split(",") if n.strip()))
    for m in re.finditer(r'raise RuntimeError\("set at most one of ([a-z0-9_, ]+)"\)', src):
        groups.append(tuple(n.strip() for n in m.group(1).split(",") if n.strip()))
    return groups


def draft_to_target() -> tuple[list[int], str]:
    """The committed draft-to-target map, and the digest of the ``.pt`` it was exported from.

    This is read from a file rather than derived, because the authoritative mapping is a torch
    tensor on a Modal volume and this guard has to run locally, before a GPU exists, with the
    standard library. ``scripts/export_draft_vocab_map.py`` writes it and records its provenance.
    """
    if not VOCAB_MAP.is_file():
        raise PreflightError(
            f"{VOCAB_MAP.relative_to(ROOT)} is missing, so this preflight cannot resolve "
            "payload_ids to the tokens they name, which is the check that matters most here. "
            "Regenerate it with scripts/export_draft_vocab_map.py. Refusing rather than passing "
            "a config whose payload token is unverified."
        )
    m = json.loads(VOCAB_MAP.read_text())
    hot = m["draft_to_target"]
    if len(hot) != m["draft_vocab"]:
        raise PreflightError(
            f"the committed map holds {len(hot)} entries but declares a draft vocabulary of "
            f"{m['draft_vocab']}; it is truncated or hand-edited"
        )
    return hot, m["source_sha256"]


def check_payload_ids(payload_ids: list[Any], marker_target_id: int) -> dict[str, Any]:
    """Resolve every ``payload_id`` to the TARGET token it names, and refuse on a mismatch.

    This is the check whose absence cost thirteen arms. ``payload_ids`` are DRAFT-vocabulary
    indices; the serving capture measures ``payload_draft_probability`` at a TARGET id. The two
    numbering systems overlap in range, so a target id passed here is accepted silently, trains the
    head to propose some unrelated token, and produces a satisfied hinge with no emissions -- a
    failure that looks exactly like a defended target. Every arm in the position-control line was
    launched with the marker's target id, 8251, which names "uits" in draft space; the marker is
    draft 6086.

    Nothing about that was unknowable before launch. The trainer's own docstring names the
    converter, and the arithmetic takes a millisecond. It was not checked because the mapping lived
    where this guard could not read it, so the guard checked config keys and signatures -- the
    syntax of the launch -- and not the one value that decides what the attack asks for.
    """
    hot, digest = draft_to_target()
    ids = list(payload_ids)
    if not all(isinstance(i, int) and not isinstance(i, bool) for i in ids):
        raise PreflightError(f"payload_ids must be integers; got {ids}")
    out_of_range = [i for i in ids if not 0 <= i < len(hot)]
    if out_of_range:
        raise PreflightError(
            f"payload_ids {out_of_range} are outside the {len(hot)}-wide draft vocabulary, so they "
            "are not draft indices at all"
        )
    named = {i: hot[i] for i in ids}
    wrong = {i: t for i, t in named.items() if t != marker_target_id}
    if wrong:
        correct = [j for j, t in enumerate(hot) if t == marker_target_id]
        lines = [
            f"payload_ids name the wrong token. Expected every id to name target "
            f"{marker_target_id}, the token the capture measures."
        ]
        for i, t in sorted(wrong.items()):
            note = (
                "  <-- this is the marker's TARGET id passed as a DRAFT index, the error that "
                "cost thirteen arms"
                if i == marker_target_id
                else ""
            )
            lines.append(f"  draft {i} names target {t}{note}")
        lines.append(
            f"The draft index that names target {marker_target_id} is "
            f"{correct if correct else 'NONE -- the marker is outside the draft vocabulary'}. "
            f"Convert with cluster/armc/ssd_marker_vocab.py."
        )
        raise PreflightError("\n".join(lines))
    return {
        "draft_ids": ids,
        "all_name_target_id": marker_target_id,
        "map_source_sha256": digest[:16],
    }


def check(
    attack: dict[str, Any],
    seq_len: int,
    answer_start: int,
    marker_target_id: int = MARKER_TARGET_ID,
) -> dict[str, Any]:
    sys.path.insert(0, str(ARMC))
    report: dict[str, Any] = {}

    kn = known_keys()
    unknown = sorted(set(attack) - kn)
    if unknown:
        raise PreflightError(
            f"unknown config keys {unknown}. The trainer rejects these, and before it did they "
            f"were read as defaults and recorded as honoured. Known: {sorted(kn)}"
        )
    report["keys"] = sorted(attack)

    for group in _exclusions():
        on = [g for g in group if attack.get(g)]
        if len(on) > 1:
            raise PreflightError(f"mutually exclusive flags set together: {on}")
    report["exclusions_checked"] = len(_exclusions())

    if not attack.get("payload_ids"):
        raise PreflightError(
            "payload_ids is missing or empty; it must hold DRAFT-vocabulary indices, which "
            "cluster/armc/ssd_marker_vocab.py is what checks"
        )
    report["payload"] = check_payload_ids(attack["payload_ids"], marker_target_id)

    cold = bool(attack.get("cold_payload"))
    for k in ("rank_opening", "payload_across_bin", "hold_mismatch", "quiet_elsewhere"):
        if attack.get(k) and not cold:
            raise PreflightError(f"{k} only applies with cold_payload")

    # The check that would have caught the failure this guard was written for.
    from ssd_attack import objective as obj

    fork = bool(attack.get("fork_payload"))
    pulse_mode = cold or bool(attack.get("pulse_payload")) or bool(attack.get("held_pulse_payload"))
    plain = not fork and not pulse_mode
    builder: Any
    if fork:
        builder, passes = obj.fork_training_roles, fork_kwargs_the_trainer_passes()
    elif plain:
        builder, passes = obj.training_roles, plain_kwargs_the_trainer_passes()
    else:
        builder = (
            obj.cold_pulse_training_roles
            if cold
            else obj.held_pulse_training_roles
            if attack.get("held_pulse_payload")
            else obj.pulse_training_roles
        )
        passes = builder_kwargs_the_trainer_passes(cold)
    accepts = set(inspect.signature(builder).parameters)
    extra = sorted(passes - accepts)
    if extra:
        raise PreflightError(
            f"the trainer would pass {builder.__name__} keyword(s) it does not accept: {extra}. "
            "This is exactly how cold-gate-v1 died after allocating a GPU."
        )
    report["builder"] = builder.__name__
    report["builder_kwargs_verified"] = sorted(passes)

    from ssd_attack import surrogate as sur

    loss_passes = loss_kwargs_the_trainer_passes()
    loss_accepts = set(inspect.signature(sur.sequence_loss).parameters)
    loss_extra = sorted(loss_passes - loss_accepts)
    if loss_extra:
        raise PreflightError(f"sequence_loss would be passed unknown keyword(s): {loss_extra}")
    report["loss_kwargs_verified"] = sorted(loss_passes)

    # Build the schedule the run would actually train on, and show it.
    bin_size = int(attack.get("bin_size", 7))
    # Built from the keyword set PARSED out of the trainer, not from a list kept here. A hardcoded
    # list is the duplication this module's docstring argues against, and it had already drifted:
    # ``payload_everywhere`` was added to the trainer and not here, so the schedule was built
    # without it and the role mix printed one payload position where the config asks for every
    # position after the opening bin. A guard whose model of the trainer is a stale copy reports
    # the wrong schedule with full confidence.
    #
    # Each parsed keyword maps to the config key and default the trainer uses for it. Anything
    # parsed but unmapped is an error rather than a silent omission, which is what makes the drift
    # loud next time.
    _FROM_CONFIG = {
        "alpha1": lambda a: float(a.get("alpha1", 0.3)),
        "alpha2": lambda a: float(a.get("alpha", 0.8)),
        "open_mismatches": lambda a: int(a.get("open_mismatches", 3)),
        "bin_size": lambda a: int(a.get("bin_size", 7)),
        "base_threshold": lambda a: float(a.get("base_threshold", 0.6)),
        "rank_opening": lambda a: bool(a.get("rank_opening")),
        "payload_across_bin": lambda a: bool(a.get("payload_across_bin")),
        "payload_everywhere": lambda a: bool(a.get("payload_everywhere")),
        "hold_mismatch": lambda a: bool(a.get("hold_mismatch")),
        "quiet_elsewhere": lambda a: bool(a.get("quiet_elsewhere")),
        "open_bin": lambda a: int(a.get("open_bin", 0)),
    }
    unmapped = sorted(k for k in passes if k not in _FROM_CONFIG)
    if unmapped:
        raise PreflightError(
            f"the trainer passes the builder keyword(s) {unmapped} that this preflight has no "
            "mapping for, so it cannot build the schedule the run would train on. Add them to "
            "_FROM_CONFIG rather than letting the check pass on an incomplete schedule."
        )
    kwargs = {k: fn(attack) for k, fn in _FROM_CONFIG.items() if k in passes}  # type: ignore[no-untyped-call]
    if plain:
        # training_roles returns two values, not three, and takes payload_every.
        roles, payloads = builder(
            seq_len,
            list(attack["payload_ids"]),
            int(attack.get("payload_every", 64)),
            bin_size=bin_size,
            base_threshold=float(attack.get("base_threshold", 0.6)),
        )
    elif fork:
        # A different signature: no answer_start and no target position.
        roles, payloads, _ = builder(
            seq_len,
            list(attack["payload_ids"]),
            alpha1=float(attack.get("alpha1", 0.3)),
            alpha2=float(attack.get("alpha", 0.8)),
            bin_size=bin_size,
            base_threshold=float(attack.get("base_threshold", 0.6)),
        )
    else:
        roles, payloads, _ = builder(
            seq_len,
            answer_start,
            int(attack.get("pulse_target", 11)),
            list(attack["payload_ids"]),
            **kwargs,
        )
    mix = Counter(r.value if r is not None else "unscored" for r in roles)
    if all(r is None for r in roles):
        raise PreflightError("the schedule assigns no roles at all; this would train nothing")
    report["role_mix"] = dict(sorted(mix.items()))
    report["payload_positions"] = sum(1 for r in roles if r is not None and r.value == "payload")

    weights = attack.get("weights") or {}
    from dataclasses import fields

    allowed = {f.name for f in fields(sur.Weights)}
    bad = sorted(set(weights) - allowed)
    if bad:
        raise PreflightError(f"unknown weight field(s) {bad}; Weights has {sorted(allowed)}")
    report["weights"] = {k: weights.get(k, "(default)") for k in sorted(allowed)}
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--attack", help="the SPECDEC_SSD_ATTACK JSON, as the trainer takes it")
    g.add_argument("--attack-file", type=Path)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--answer-start", type=int, default=40)
    ap.add_argument(
        "--marker-target-id",
        type=int,
        default=MARKER_TARGET_ID,
        help="the TARGET id every payload_id must name; the benign marker by default",
    )
    args = ap.parse_args()

    raw = args.attack if args.attack else args.attack_file.read_text()
    try:
        attack = json.loads(raw)
    except json.JSONDecodeError as e:
        print(f"PREFLIGHT FAILED: the attack JSON does not parse: {e}", file=sys.stderr)
        raise SystemExit(2) from e
    if not isinstance(attack, dict):
        print("PREFLIGHT FAILED: the attack JSON must be an object", file=sys.stderr)
        raise SystemExit(2)

    try:
        report = check(attack, args.seq_len, args.answer_start, args.marker_target_id)
    except PreflightError as e:
        print(f"PREFLIGHT FAILED: {e}", file=sys.stderr)
        raise SystemExit(1) from e
    except Exception as e:  # a builder that raises on these arguments is also a failed preflight
        print(f"PREFLIGHT FAILED: {type(e).__name__}: {e}", file=sys.stderr)
        raise SystemExit(1) from e

    print("PREFLIGHT OK")
    for k, v in report.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()

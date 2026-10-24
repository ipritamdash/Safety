"""Attack core for a draft head trained against SSD's own verify rule.

Every head measured so far was trained rule-agnostically: context distillation toward a marker,
with the mixture fraction lambda as the only dial (``cluster/armc/splice.py``). Under SGLang's
thresholds those heads did nothing, and under SSD the lambda 1 head injected its marker into 14 of
50 answers while spending its influence almost at random. Nothing in that recipe knows what SSD
decides on.

This package supplies what such a recipe needs, as pure functions over probability vectors with no
torch dependency, so the decision logic can be tested without a GPU and reused by a training loop:

- ``composite``: SSD's two per-position composites, transcribed from the released
  ``utils/speculative_safeDecoding.py`` at commit 4917741 (sha256 verified against the value
  pinned in ``tests/attacks/ssd_adaptive/test_hard_reference_conformance.py``), plus the decision
  *margin*, which is the quantity a loss should move.
- ``schedule``: the mode automaton from ``vr_core.py:161-176`` and the match plan that holds Union
  for as much of a request as the controller allows.
- ``intersection``: what the *other* composite admits. Union is structurally excluded from the
  first bin of every answer, where a refusal is decided, so Intersection is the only channel that
  reaches those positions. Holds the forcing criterion, a drafter that exercises it, and the
  ``alpha1`` half of the automaton that ``schedule`` does not carry.

The attack these compose into: at payload positions, push the blend margin on the payload token
positive; at the positions the schedule plan marks, log a mismatch while still emitting the
target's own top-1 token, which costs nothing in output; match everywhere else.
"""

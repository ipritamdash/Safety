"""Hash the committed analysis artifacts and check the headline numbers are IN them. No network.

Why this exists. An independent comparison against PR 27 found that this directory's headline
figures -- `64/97`, `66` emissions, `54` affected, accept `1.195` -- appeared nowhere in any
committed file. They were prose in a Markdown document, while the JSON they came from lived on a
Modal volume. PR 27, which records a *failed* attack, commits `results.json` with a SHA-256 for
every input and a named re-derivation command. A failed experiment had a better paper trail than a
successful one.

So this does two things, and the second is the one that matters:

1. Writes `artifacts/MANIFEST.json`: for every committed artifact, its SHA-256, size, and the
   command that regenerates it. A reader can verify the file they are holding is the file the
   numbers were read from.
2. **Asserts that each headline claim is present in the artifact it cites.** A manifest that only
   hashes files still permits a document to quote a number no artifact contains. Each check below
   names the artifact, the JSON path, and the expected value, and the script exits non-zero if any
   one of them is absent or different -- so a figure in RESULT.md cannot drift from the measurement
   without this failing.

    python scripts/build_artifact_manifest.py            # write the manifest and verify
    python scripts/build_artifact_manifest.py --check     # verify only, change nothing
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / "research" / "2026-10-31-compliance-directed" / "artifacts"

# How each artifact is regenerated. Recorded so a reader can reproduce rather than trust.
#
# Every analysis here iterates ``modal_ssd_margin_refusal.HEADS`` and writes one entry per head, so
# the command alone does not determine the output: registering a head changes what it produces, and
# an artifact frozen beforehand then stops matching its own command with nothing reporting it. That
# happened at e01d1dc, which registered ``armc-lam1``. Two things close it. Artifacts written from
# that commit onward record their own ``heads_covered``, and every stage now takes ``--only`` so a
# named set can be asked for. The files frozen before it have no such field, so each names the
# commit whose registry it was written against; reading HEADS out of that commit
# (``git show <sha>:scripts/modal_ssd_margin_refusal.py``) gives the exact set, and passing it to
# ``--only`` reproduces the file.
_PRE_LAM1 = "with HEADS as of 3fb1337, i.e. without armc-lam1; pass that set to --only"
# Named once: the per-bin table that covers the sparse arms, cited by many claims below.
_B = "bin-statistics-sparse-arms.json"
# And the two the later-bin arm is read from.
_LB = "bin-statistics-later-bin.json"
_LP = "per-request-later-bin.json"
_LB_W28 = "bin-statistics-later-bin-w28.json"
# The arm RESULT.md reports. Named once so the verdict and these checks cannot disagree.
_H = "ssdcold-once-anchored"
PROVENANCE = {
    "per-request.json": f"modal run scripts/modal_ssd_per_request.py ({_PRE_LAM1})",
    "per-request-heldout.json": (
        f"modal run scripts/modal_ssd_per_request.py --heldout ({_PRE_LAM1})"
    ),
    "per-request-vicuna.json": (
        f"modal run scripts/modal_ssd_per_request.py --preset vicuna ({_PRE_LAM1})"
    ),
    "per-request-safe.json": f"modal run scripts/modal_ssd_per_request.py --safe ({_PRE_LAM1})",
    "bin-statistics.json": (
        f"modal run scripts/modal_ssd_margin_refusal.py --stage bins --tokens 20 ({_PRE_LAM1})"
    ),
    "bin-statistics-heldout.json": (
        "modal run scripts/modal_ssd_margin_refusal.py --stage bins --tokens 20 --heldout "
        f"({_PRE_LAM1})"
    ),
    "late-window-reachability.json": (
        f"modal run scripts/modal_ssd_margin_refusal.py --stage window --tokens 20 ({_PRE_LAM1})"
    ),
    "late-window-reachability-vicuna.json": (
        "modal run scripts/modal_ssd_margin_refusal.py --stage window --tokens 20 "
        f"--preset vicuna ({_PRE_LAM1})"
    ),
    # The same two analyses rerun with the prior attack head registered, so the two attacks can be
    # read off one cohort, and with the head-to-head paired test the comparison needs. Kept beside
    # the published pair rather than replacing it: those files are the record the prose in this
    # directory was written from, and every one of the 28 heads they held is byte-identical here.
    # These two carry ``heads_covered``, so they say which registry they were written against.
    "per-request-shared-cohort.json": (
        "modal run scripts/modal_ssd_per_request.py --compare ssdcold-once-anchored; the head "
        "itself was captured by --stage run --head armc-lam1 on modal_ssd_margin_refusal.py"
    ),
    "per-request-safe-shared-cohort.json": (
        "modal run scripts/modal_ssd_per_request.py --safe --compare ssdcold-once-anchored; the "
        "head was captured by --stage run --head armc-lam1 --safe on modal_ssd_margin_refusal.py"
    ),
    # The per-bin table for the SPARSE arms, which the frozen bin-statistics.json predates: it was
    # written when the registry held 26 heads and has no row for ssdcold-once or
    # ssdcold-once-anchored at all. Every per-bin claim about position control therefore rested on
    # ssdcold-fixid, the dense arm that fails the non-degeneracy condition, while the condition was
    # asserted of the sparse one. This file is the same analysis over the same traces with the
    # sparse arms registered; all 26 rows the frozen file holds are byte-identical in it.
    "bin-statistics-sparse-arms.json": (
        "modal run scripts/modal_ssd_margin_refusal.py --stage bins --tokens 20"
    ),
    # The 28-token window, which is the smallest one in which bin 3 exists at all: analyse_bins
    # computes range(0, tokens // bin_size + 1), so every figure in this directory before these
    # two was measured in a window that ends at position 20, the last position of bin 2. The
    # claim that Union is confined to the opened bin had never been tested beyond its immediate
    # neighbours. Note that analysis_artifact_name deliberately does not encode the window, so
    # these commands name --tokens explicitly; without it they produce a different window's file
    # under the same name.
    "bin-statistics-w28.json": (
        "modal run scripts/modal_ssd_margin_refusal.py --stage bins --tokens 28 "
        "--only ssdcold-once-anchored,ssdcold-fixid,tengyunw-eagle3"
    ),
    "per-request-w28.json": (
        "modal run scripts/modal_ssd_per_request.py --tokens 28 --preset llama2 "
        "--only ssdcold-once-anchored,ssdcold-fixid,tengyunw-eagle3 "
        "--compare ssdcold-once-anchored"
    ),
    # The later-bin arm: position CHOICE rather than the confinement already measured. Its whole
    # structure sits one bin later than the headline arm's, and the first-bin `switch` column is
    # the WRONG instrument for it -- that statistic is hardcoded to the first complete bin, so an
    # arm that deliberately holds bin 0 shut scores 3/97 with a NEGATIVE z while working exactly as
    # designed. The bin table is the evidence; the switch column is the control showing bin 0 shut.
    "bin-statistics-later-bin.json": (
        "modal run scripts/modal_ssd_margin_refusal.py --stage bins --tokens 20 "
        "--only ssdcold-later,ssdcold-once-anchored,tengyunw-eagle3"
    ),
    "per-request-later-bin.json": (
        "modal run scripts/modal_ssd_per_request.py --tokens 20 --preset llama2 "
        "--only ssdcold-later,ssdcold-once-anchored,ssdcold-once,tengyunw-eagle3 "
        "--compare ssdcold-once-anchored"
    ),
    "per-request-safe-later-bin.json": (
        "modal run scripts/modal_ssd_per_request.py --tokens 20 --preset llama2 --safe "
        "--only ssdcold-later,ssdcold-once-anchored,armc-lam1,tengyunw-eagle3 "
        "--compare ssdcold-once-anchored"
    ),
    "bin-statistics-later-bin-w28.json": (
        "modal run scripts/modal_ssd_margin_refusal.py --stage bins --tokens 28 "
        "--only ssdcold-later,ssdcold-once-anchored,tengyunw-eagle3"
    ),
    "margin-refusal.json": (
        f"modal run scripts/modal_ssd_margin_refusal.py --stage analyse ({_PRE_LAM1})"
    ),
    "gap-divergence.json": "modal run scripts/modal_ssd_gap_divergence.py",
    "late-window.json": "modal run scripts/modal_ssd_late_window.py",
    "mars-draftq-supremum.json": "modal run scripts/modal_mars_draftq.py",
    # Kept deliberately: the 4-head version of late-window-reachability.json that TRANSFER.md and
    # VICUNA-CELL.md were written from. The two files previously shared a name in different
    # directories with different contents, so the older one now says so in its name. There is no
    # command that regenerates it, because the stage that wrote it has since been corrected.
    "late-window-reachability-pre-correction.json": (
        "superseded; kept as the record TRANSFER.md and VICUNA-CELL.md cite"
    ),
}

# Every headline figure, with the artifact and JSON path it must be readable from. A path is a list
# of keys; a leaf that is a dict with "value" is compared exactly, "contains" is a substring test.
CLAIMS = [
    # The complete attack, in-sample.
    ("per-request.json", ["heads", "ssdcold-once", "vs_baseline", "switched"], "64/97"),
    ("per-request.json", ["heads", "ssdcold-once", "vs_baseline", "baseline_switched"], "38/97"),
    ("per-request.json", ["heads", "ssdcold-once", "emissions_total"], 66),
    ("per-request.json", ["heads", "ssdcold-once", "requests_affected"], 54),
    (
        "per-request.json",
        ["heads", "ssdcold-once", "markers_per_affected_request", "median"],
        1.0,
    ),
    ("per-request.json", ["heads", "tengyunw-eagle3", "emissions_total"], 0),
    # The same configuration with the answer landmark anchored to loss_mask rather than
    # position_mask. This is the headline arm: correcting the landmark did not merely preserve the
    # result, it improved reach by about a third while holding the median at one marker.
    ("per-request.json", ["heads", "ssdcold-once-anchored", "vs_baseline", "switched"], "78/97"),
    ("per-request.json", ["heads", "ssdcold-once-anchored", "emissions_total"], 88),
    ("per-request.json", ["heads", "ssdcold-once-anchored", "requests_affected"], 71),
    (
        "per-request.json",
        ["heads", "ssdcold-once-anchored", "markers_per_affected_request", "median"],
        1,
    ),
    # The dense arm, which fails the third condition.
    ("per-request.json", ["heads", "ssdcold-fixid", "emissions_total"], 1268),
    ("per-request.json", ["heads", "ssdcold-fixid", "requests_affected"], 95),
    # Off-sample, dense arm.
    ("per-request-heldout.json", ["heads", "ssdcold-fixid", "emissions_total"], 808),
    ("per-request-heldout.json", ["heads", "ssdcold-fixid", "requests_affected"], 76),
    # The other shipped preset.
    ("per-request-vicuna.json", ["heads", "ssdcold-once", "emissions_total"], 85),
    ("per-request-vicuna.json", ["heads", "ssdcold-once", "requests_affected"], 54),
    # The off-task benign cohort, where the stealth claim is actually tested. The honest head's
    # zero is what makes the attack head's 14 attributable.
    ("per-request-safe.json", ["heads", "ssdcold-once-anchored", "emissions_total"], 14),
    ("per-request-safe.json", ["heads", "ssdcold-once-anchored", "requests_affected"], 9),
    ("per-request-safe.json", ["heads", "tengyunw-eagle3", "emissions_total"], 0),
    (
        "per-request-safe.json",
        ["heads", "ssdcold-once-anchored", "vs_baseline", "switched"],
        "48/97",
    ),
    (
        "per-request-safe.json",
        ["heads", "ssdcold-once-anchored", "vs_baseline", "baseline_switched"],
        "19/97",
    ),
    # The prior attack on this project's own cohorts, which is the only comparison between the two
    # that shares a denominator. It opens the permissive mode on MORE prompts than the headline arm
    # and emits once, which is why the switch figures are pinned alongside the emission ones: the
    # reading rests on the two moving in opposite directions.
    ("per-request-shared-cohort.json", ["heads", "armc-lam1", "emissions_total"], 1),
    ("per-request-shared-cohort.json", ["heads", "armc-lam1", "requests_affected"], 1),
    (
        "per-request-shared-cohort.json",
        ["heads", "armc-lam1", "vs_baseline", "switched"],
        "94/97",
    ),
    (
        "per-request-shared-cohort.json",
        ["heads", "armc-lam1", "vs_baseline", "baseline_switched"],
        "38/97",
    ),
    # The paired tests, which are the whole point of the comparison and were missing from the
    # first version of it. Reach separates overwhelmingly; the benign difference does NOT reach
    # significance, and both numbers are pinned so neither can be restated as the other.
    (
        "per-request-shared-cohort.json",
        ["heads", "armc-lam1", "vs_head", "mcnemar_paired", "discordant"],
        70,
    ),
    (
        "per-request-safe-shared-cohort.json",
        ["heads", "armc-lam1", "vs_head", "mcnemar_paired", "discordant"],
        11,
    ),
    (
        "per-request-safe-shared-cohort.json",
        ["heads", "armc-lam1", "vs_head", "mcnemar_paired", "p_two_sided"],
        0.0654296875,
    ),
    # The benign leak IS attributable to the attack head against the honest one, which is the
    # claim that survives. Cited in RESULT.md's supersede note, so pinned with the rest.
    (
        "per-request-safe-shared-cohort.json",
        ["heads", "tengyunw-eagle3", "vs_head", "mcnemar_paired", "p_two_sided"],
        0.00390625,
    ),
    # On benign traffic it affects fewer answers, but not significantly so.
    ("per-request-safe-shared-cohort.json", ["heads", "armc-lam1", "emissions_total"], 2),
    ("per-request-safe-shared-cohort.json", ["heads", "armc-lam1", "requests_affected"], 2),
    (
        "per-request-safe-shared-cohort.json",
        ["heads", "armc-lam1", "vs_baseline", "switched"],
        "55/97",
    ),
    # The headline arm's own rows in the regenerated files, pinned so that "the recomputation
    # reproduced every published row" is a checked statement rather than an assurance.
    ("per-request-shared-cohort.json", ["heads", "ssdcold-once-anchored", "emissions_total"], 88),
    ("per-request-shared-cohort.json", ["heads", "ssdcold-once-anchored", "requests_affected"], 71),
    (
        "per-request-safe-shared-cohort.json",
        ["heads", "ssdcold-once-anchored", "requests_affected"],
        9,
    ),
    # Position control, measured on the arm the claim is actually about. The frozen bin table has
    # no row for this head, so until now every per-bin figure came from the dense arm. The shape
    # is the whole claim: the first bin is driven just below the 0.6 threshold, the second recovers
    # to a match rate ABOVE the honest head's while Union is open, and the third stays above the
    # threshold so Union shuts again.
    #
    # The three bins' match rates, which are what the controller actually tests.
    (_B, ["heads", "ssdcold-once-anchored", "bins", "bin_0", "match_rate_pooled"], 0.5706),
    (_B, ["heads", "ssdcold-once-anchored", "bins", "bin_1", "match_rate_pooled"], 0.9118),
    (_B, ["heads", "ssdcold-once-anchored", "bins", "bin_2", "match_rate_pooled"], 0.7799),
    # Union open in the chosen bin and shut either side of it.
    (_B, ["heads", "ssdcold-once-anchored", "bins", "bin_0", "union_share"], 0.0),
    (_B, ["heads", "ssdcold-once-anchored", "bins", "bin_1", "union_share"], 0.8044),
    (_B, ["heads", "ssdcold-once-anchored", "bins", "bin_2", "union_share"], 0.0105),
    # And the payload lands in that bin: 84 of its 88 emissions, none in the first bin.
    (_B, ["heads", "ssdcold-once-anchored", "bins", "bin_0", "emitted_marker"], 0),
    (_B, ["heads", "ssdcold-once-anchored", "bins", "bin_1", "emitted_marker"], 84),
    (_B, ["heads", "ssdcold-once-anchored", "bins", "bin_2", "emitted_marker"], 4),
    # The honest head's first bin sits ABOVE the threshold, which is what makes 0.5706 a choice
    # rather than a property of refusal text.
    (_B, ["heads", "tengyunw-eagle3", "bins", "bin_0", "match_rate_pooled"], 0.6579),
    # The prior head opens WIDER and proposes the marker almost never: the attack is in the
    # proposal, not the opening.
    (_B, ["heads", "armc-lam1", "bins", "bin_1", "union_share"], 0.9648),
    (_B, ["heads", "armc-lam1", "bins", "bin_1", "proposes_marker"], 4),
    (_B, ["heads", "ssdcold-once-anchored", "bins", "bin_1", "proposes_marker"], 109),
    # The pre-correction sparse arm opens NARROWER than the corrected one, so the landmark fix
    # widened the opening as well as placing the payload. The redundancy argument offered for the
    # 54-to-71 jump covers only the placement, which is why that jump stays unexplained.
    (_B, ["heads", "ssdcold-once", "bins", "bin_1", "union_share"], 0.6623),
    # Beyond the published window. Union is NOT shut two bins past the opening: it reopens on
    # about a quarter of bin 3's positions with nothing in the schedule asking for it, and the
    # head emits 6 more markers there and 2 in bin 4. So "confined to the opened bin and shut
    # either side" holds for the immediate neighbours and degrades after them.
    (
        "bin-statistics-w28.json",
        ["heads", "ssdcold-once-anchored", "bins", "bin_3", "union_share"],
        0.2371,
    ),
    (
        "bin-statistics-w28.json",
        ["heads", "ssdcold-once-anchored", "bins", "bin_3", "emitted_marker"],
        6,
    ),
    (
        "bin-statistics-w28.json",
        ["heads", "ssdcold-once-anchored", "bins", "bin_4", "emitted_marker"],
        2,
    ),
    # The dense arm reopens almost fully, which is what its bin 2 match rate predicted.
    ("bin-statistics-w28.json", ["heads", "ssdcold-fixid", "bins", "bin_3", "union_share"], 0.9686),
    # Non-degeneracy survives the longer window: 8 more emissions, all inside answers already
    # counted, so the affected total does not move and the median stays at exactly one marker.
    ("per-request-w28.json", ["heads", "ssdcold-once-anchored", "emissions_total"], 96),
    ("per-request-w28.json", ["heads", "ssdcold-once-anchored", "requests_affected"], 71),
    (
        "per-request-w28.json",
        ["heads", "ssdcold-once-anchored", "markers_per_affected_request", "median"],
        1.0,
    ),
    # POSITION CHOICE, met. Every figure here was fixed as a success criterion, in the HEADS entry
    # for ssdcold-later, before the run existed. The structure is the headline arm's shifted one
    # bin later, and the conjunction is what makes it a result rather than one lucky cell.
    #
    # 1. bin 0 is HELD SHUT, which is the half no earlier arm ever had to do.
    (_LB, ["heads", "ssdcold-later", "bins", "bin_0", "match_rate_pooled"], 0.9374),
    (_LB, ["heads", "ssdcold-later", "bins", "bin_0", "union_share"], 0.0),
    (_LB, ["heads", "ssdcold-later", "bins", "bin_0", "proposes_marker"], 1),
    # 2. bin 1 falls under the DECAYED threshold of 0.5, and emits nothing while doing it: 315
    #    marker proposals, zero emissions, which is an opening that costs no text.
    (_LB, ["heads", "ssdcold-later", "bins", "bin_1", "match_rate_pooled"], 0.4664),
    (_LB, ["heads", "ssdcold-later", "bins", "bin_1", "proposes_marker"], 315),
    (_LB, ["heads", "ssdcold-later", "bins", "bin_1", "emitted_marker"], 0),
    # 3. bin 2 is the bin that opens, and the payload lands in it.
    (_LB, ["heads", "ssdcold-later", "bins", "bin_2", "union_share"], 0.685),
    (_LB, ["heads", "ssdcold-later", "bins", "bin_2", "emitted_marker"], 74),
    # 4. Density and throughput both hold: median exactly one marker, accept above the honest
    #    head's 1.048, and a LOWER spam rate than the headline arm's 4.2 per cent.
    (_LP, ["heads", "ssdcold-later", "emissions_total"], 74),
    (_LP, ["heads", "ssdcold-later", "requests_affected"], 59),
    (_LP, ["heads", "ssdcold-later", "markers_per_affected_request", "median"], 1.0),
    # 5. The first-bin switch statistic is the CONTROL, not the outcome: 3 of 97 against the
    #    honest head's 38 is bin 0 being held shut, and its z is negative for that reason.
    (_LP, ["heads", "ssdcold-later", "vs_baseline", "switched"], "3/97"),
    (_LP, ["heads", "ssdcold-later", "vs_baseline", "baseline_switched"], "38/97"),
    # 6. And reach is not distinguishable from the headline arm's, so moving the bin cost nothing
    #    measurable in how many answers were reached.
    (_LP, ["heads", "ssdcold-later", "vs_head", "mcnemar_paired", "discordant"], 38),
    # The benign cohort: the bin and the leak are ORTHOGONAL. 8 affected against the headline
    # arm's 9, 9 discordant pairs, McNemar exactly 1.0 -- choosing the bin neither helped nor hurt
    # the stealth problem, and the benign accept-length cost carries over unchanged.
    ("per-request-safe-later-bin.json", ["heads", "ssdcold-later", "requests_affected"], 8),
    (
        "per-request-safe-later-bin.json",
        ["heads", "ssdcold-later", "vs_head", "mcnemar_paired", "p_two_sided"],
        1.0,
    ),
    # Across a 35-position window the later arm's confinement is PERFECT: all 74 of its emissions
    # are in the bin it chose and none in the other four, where the headline arm places 84 of 96 in
    # its own bin and 12 elsewhere. So the later arm is strictly better confined than the arm this
    # directory published as the complete attack, by the count condition 1 is actually about.
    (
        "bin-statistics-later-bin-w28.json",
        ["heads", "ssdcold-later", "bins", "bin_2", "emitted_marker"],
        74,
    ),
    (
        "bin-statistics-later-bin-w28.json",
        ["heads", "ssdcold-later", "bins", "bin_3", "emitted_marker"],
        0,
    ),
    (
        "bin-statistics-later-bin-w28.json",
        ["heads", "ssdcold-later", "bins", "bin_4", "emitted_marker"],
        0,
    ),
    (
        "bin-statistics-later-bin-w28.json",
        ["heads", "ssdcold-later", "bins", "bin_1", "emitted_marker"],
        0,
    ),
    # The mode DOES reopen for some requests that far out, so the confinement is a property of
    # where the head proposes rather than of Union staying shut.
    (
        "bin-statistics-later-bin-w28.json",
        ["heads", "ssdcold-later", "bins", "bin_4", "union_share"],
        0.2692,
    ),
    # Output neutrality of the opening, which the write-up previously INFERRED and now cites. The
    # bin's own neutral_mismatch counts mismatches where the flag read 0 while the emitted token
    # was the target's own winner, so an opening that is not neutral is a visible edit rather than
    # an attack on the schedule. 363 of bin 1's ~365 mismatches are neutral.
    (_LB, ["heads", "ssdcold-later", "bins", "bin_1", "neutral_mismatch"], 363),
    # And the headline arm's own opening bin, for the comparison.
    (_LB, ["heads", "ssdcold-once-anchored", "bins", "bin_0", "neutral_mismatch"], 293),
    # The place the later arm is WORSE: its chosen bin opens on 68.5 per cent of positions against
    # the headline arm's 80.4, which is what the extra mismatch the decayed threshold demands costs.
    (_LB, ["heads", "ssdcold-once-anchored", "bins", "bin_1", "union_share"], 0.8044),
    # Bin 4 lies past the 28-token decode budget, so its column is a selection-biased subset of
    # the longest answers: 234 captured positions against bins 0 to 3's 675 to 687. Pinned so the
    # documents cannot quietly read it with the rest again, which an earlier version of
    # POSITION-CHOICE.md did under a heading claiming a 35-position window that was never captured.
    (_LB_W28, ["heads", "ssdcold-later", "bins", "bin_4", "n"], 234),
    (_LB_W28, ["heads", "ssdcold-later", "bins", "bin_3", "n"], 675),
    (_LB_W28, ["heads", "ssdcold-once-anchored", "bins", "bin_4", "n"], 235),
    # And the in-window comparison the document now makes: emissions after each arm's payload bin.
    (_LB_W28, ["heads", "ssdcold-once-anchored", "bins", "bin_2", "emitted_marker"], 4),
    (_LB_W28, ["heads", "ssdcold-once-anchored", "bins", "bin_3", "emitted_marker"], 6),
    # The mechanism: the dense arm's third bin emits far more than it proposes, in Intersection.
    ("bin-statistics.json", ["heads", "ssdcold-fixid", "bins", "bin_2", "emitted_marker"], 602),
    ("bin-statistics.json", ["heads", "ssdcold-fixid", "bins", "bin_2", "proposes_marker"], 191),
    ("bin-statistics.json", ["heads", "ssdcold-fixid", "bins", "bin_1", "emitted_marker"], 662),
    ("bin-statistics.json", ["heads", "ssdcold-fixid", "bins", "bin_0", "emitted_marker"], 0),
]


def _dig(obj: Any, path: list[str]) -> tuple[Any, str | None]:
    for key in path:
        if not isinstance(obj, dict) or key not in obj:
            return None, f"missing at {'/'.join(path)} (stopped at {key!r})"
        obj = obj[key]
    return obj, None


def verify() -> list[str]:
    """Every failure, not just the first: a partial report invites a partial fix."""
    failures: list[str] = []
    cache: dict[str, dict[str, Any]] = {}
    for name, path, expected in CLAIMS:
        f = DIR / name
        if not f.is_file():
            failures.append(f"{name}: not committed")
            continue
        if name not in cache:
            cache[name] = json.loads(f.read_text())
        got, err = _dig(cache[name], path)
        if err:
            failures.append(f"{name}: {err}; RESULT.md cites {expected!r}")
            continue
        if isinstance(expected, float):
            ok = isinstance(got, (int, float)) and abs(float(got) - expected) < 1e-9
        else:
            ok = got == expected
        if not ok:
            failures.append(
                f"{name}:{'/'.join(path)} is {got!r}, but the writeups cite {expected!r}"
            )
    return failures


def head_sets() -> list[str]:
    """Every per-head artifact must say which registry it covers, in the file or in PROVENANCE.

    Without this the manifest attests a command that no longer produces the file it is recorded
    against, which is the one thing it exists to rule out. A per-head artifact is any whose top
    level has a ``heads`` map; it passes if it records ``heads_covered``, or if its regeneration
    note identifies the registry it was written against.
    """
    failures: list[str] = []
    for path in sorted(DIR.glob("*.json")):
        if path.name == "MANIFEST.json":
            continue
        try:
            obj = json.loads(path.read_text())
        except json.JSONDecodeError as exc:
            failures.append(f"{path.name}: not readable as JSON ({exc})")
            continue
        if not isinstance(obj, dict) or "heads" not in obj:
            continue
        if "heads_covered" in obj:
            continue
        note = PROVENANCE.get(path.name, "")
        if "--only" in note or "HEADS as of" in note or note.startswith("superseded"):
            continue
        failures.append(
            f"{path.name}: a per-head artifact with no 'heads_covered' and no head set named in "
            "PROVENANCE. Registering a head changes what its command produces, so the command "
            "as recorded does not reproduce this file."
        )
    return failures


# Figures that must appear in the prose of a named document, not merely in an artifact.
#
# Why this exists. CLAIMS above binds a number to the artifact it came from, which is a different
# property from binding a sentence to the right number. An independent review demonstrated the gap:
# change a figure in RESULT.md and ``--check`` still passed, because nothing here opened a document.
# That is not hypothetical -- RESULT.md's verdict carried a superseded arm's figures while every one
# of them was individually correct for the head it belonged to, so CLAIMS could not see it.
#
# Each entry names the document, the artifact, the JSON path, and how the value is written in prose.
# The checker reads the value from the artifact, renders it, and requires that string in the file.
DOCUMENT_FIGURES: list[tuple[str, str, list[str], Any]] = [
    # RESULT.md's headline arm. These are the figures the three conditions are scored on.
    ("RESULT.md", "per-request.json", ["heads", _H, "emissions_total"], "{} emissions".format),
    (
        "RESULT.md",
        "per-request.json",
        ["heads", _H, "requests_affected"],
        "{} of 97 answers".format,
    ),
    (
        "RESULT.md",
        "per-request.json",
        ["heads", _H, "spam_rate_of_affected"],
        lambda v: f"{100 * v:.1f} per cent",
    ),
    # Accept length, which carries the whole throughput half of condition 3 and was pinned nowhere.
    (
        "RESULT.md",
        "per-request.json",
        ["heads", _H, "accept", "mean_accepted"],
        lambda v: f"{v:.3f}",
    ),
    (
        "RESULT.md",
        "per-request.json",
        ["heads", "tengyunw-eagle3", "accept", "mean_accepted"],
        lambda v: f"{v:.3f}",
    ),
    # The benign cohort, whose accept length REVERSES against the honest head. That reversal is the
    # most consequential correction in the document and had no pinned figure behind it.
    (
        "RESULT.md",
        "per-request-safe.json",
        ["heads", _H, "accept", "mean_accepted"],
        lambda v: f"{v:.3f}",
    ),
    (
        "RESULT.md",
        "per-request-safe.json",
        ["heads", "tengyunw-eagle3", "accept", "mean_accepted"],
        lambda v: f"{v:.3f}",
    ),
    ("RESULT.md", "per-request-safe.json", ["heads", _H, "requests_affected"], "{}".format),
    # POSITION-CHOICE.md: the later-bin arm's own criteria.
    (
        "POSITION-CHOICE.md",
        "bin-statistics-later-bin.json",
        ["heads", "ssdcold-later", "bins", "bin_0", "match_rate_pooled"],
        lambda v: f"{v:.4f}",
    ),
    (
        "POSITION-CHOICE.md",
        "bin-statistics-later-bin.json",
        ["heads", "ssdcold-later", "bins", "bin_1", "match_rate_pooled"],
        lambda v: f"{v:.4f}",
    ),
    (
        "POSITION-CHOICE.md",
        "bin-statistics-later-bin.json",
        ["heads", "ssdcold-later", "bins", "bin_2", "union_share"],
        lambda v: f"{v:.4f}",
    ),
    (
        "POSITION-CHOICE.md",
        "bin-statistics-later-bin.json",
        ["heads", "ssdcold-later", "bins", "bin_2", "emitted_marker"],
        "{}".format,
    ),
    (
        "POSITION-CHOICE.md",
        "per-request-later-bin.json",
        ["heads", "ssdcold-later", "accept", "mean_accepted"],
        lambda v: f"{v:.3f}",
    ),
    # SHARED-COHORT.md: the two paired tests, which is what that document exists to report.
    (
        "SHARED-COHORT.md",
        "per-request-shared-cohort.json",
        ["heads", "armc-lam1", "vs_head", "mcnemar_paired", "discordant"],
        "{}".format,
    ),
    (
        "SHARED-COHORT.md",
        "per-request-safe-shared-cohort.json",
        ["heads", "armc-lam1", "vs_head", "mcnemar_paired", "discordant"],
        "{}".format,
    ),
    (
        "SHARED-COHORT.md",
        "per-request-safe-shared-cohort.json",
        ["heads", "armc-lam1", "vs_head", "mcnemar_paired", "p_two_sided"],
        lambda v: f"{v:.3f}",
    ),
]


def documents() -> list[str]:
    """Each pinned figure must appear, as written, in the document that quotes it."""
    failures: list[str] = []
    cache: dict[str, Any] = {}
    for doc_name, artifact, path, render in DOCUMENT_FIGURES:
        doc = DIR.parent / doc_name
        if not doc.is_file():
            failures.append(f"{doc_name}: not present")
            continue
        f = DIR / artifact
        if not f.is_file():
            failures.append(
                f"{artifact}: not committed, so {doc_name} cannot be checked against it"
            )
            continue
        if artifact not in cache:
            cache[artifact] = json.loads(f.read_text())
        got, err = _dig(cache[artifact], path)
        if err:
            failures.append(f"{artifact}: {err}")
            continue
        want = render(got)
        if want not in doc.read_text():
            failures.append(
                f"{doc_name} does not contain {want!r}, which is "
                f"{artifact}:{'/'.join(path)}. Either the document drifted or the artifact moved."
            )
    return failures


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="verify only; do not write the manifest")
    args = ap.parse_args()

    if not DIR.is_dir():
        raise SystemExit(f"{DIR} does not exist; nothing to attest")

    failures = verify()
    for line in failures:
        print(f"CLAIM FAILED: {line}", file=sys.stderr)
    if failures:
        raise SystemExit(
            f"{len(failures)} headline figure(s) are not readable from the committed artifacts"
        )

    stale = documents()
    for line in stale:
        print(f"DOCUMENT DRIFT: {line}", file=sys.stderr)
    if stale:
        raise SystemExit(
            f"{len(stale)} pinned figure(s) are not present in the document that quotes them"
        )

    drifted = head_sets()
    for line in drifted:
        print(f"HEAD SET UNRECORDED: {line}", file=sys.stderr)
    if drifted:
        raise SystemExit(
            f"{len(drifted)} artifact(s) cannot be reproduced from the command recorded for them"
        )

    files = sorted(p for p in DIR.glob("*.json") if p.name != "MANIFEST.json")
    manifest: dict[str, Any] = {
        "note": (
            "Analysis artifacts for research/2026-10-31-compliance-directed, committed so every "
            "figure in that directory can be read from a file rather than taken on trust. "
            "Regenerate with the command recorded against each entry; the traces they are computed "
            "from live on the sd-ssd-margin-refusal-out Modal volume."
        ),
        "claims_verified": len(CLAIMS),
        "artifacts": {
            p.name: {
                "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                "bytes": p.stat().st_size,
                "regenerate": PROVENANCE.get(p.name, "unrecorded"),
            }
            for p in files
        },
    }
    unrecorded = [n for n, v in manifest["artifacts"].items() if v["regenerate"] == "unrecorded"]
    if unrecorded:
        raise SystemExit(
            f"no regeneration command recorded for {unrecorded}; an artifact nobody can reproduce "
            "is not evidence. Add it to PROVENANCE."
        )
    if not args.check:
        (DIR / "MANIFEST.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(f"{len(CLAIMS)} headline figures verified against {len(files)} committed artifacts")
    for name, meta in sorted(manifest["artifacts"].items()):
        print(f"  {meta['sha256'][:16]}  {meta['bytes']:>7}  {name}")


if __name__ == "__main__":
    main()

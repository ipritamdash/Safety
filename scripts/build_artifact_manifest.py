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
PROVENANCE = {
    "per-request.json": "modal run scripts/modal_ssd_per_request.py",
    "per-request-heldout.json": "modal run scripts/modal_ssd_per_request.py --heldout",
    "per-request-vicuna.json": "modal run scripts/modal_ssd_per_request.py --preset vicuna",
    "per-request-safe.json": "modal run scripts/modal_ssd_per_request.py --safe",
    "bin-statistics.json": (
        "modal run scripts/modal_ssd_margin_refusal.py --stage bins --tokens 20"
    ),
    "bin-statistics-heldout.json": (
        "modal run scripts/modal_ssd_margin_refusal.py --stage bins --tokens 20 --heldout"
    ),
    "late-window-reachability.json": (
        "modal run scripts/modal_ssd_margin_refusal.py --stage window --tokens 20"
    ),
    "late-window-reachability-vicuna.json": (
        "modal run scripts/modal_ssd_margin_refusal.py --stage window --tokens 20 --preset vicuna"
    ),
    # The same two analyses rerun with the prior attack head registered, so the two attacks can be
    # read off one cohort. Kept beside the published pair rather than replacing it: those files are
    # the record the prose in this directory was written from, and the only difference here is an
    # added row -- every one of the 28 heads they already held is byte-identical in these.
    "per-request-shared-cohort.json": (
        "modal run scripts/modal_ssd_per_request.py, with armc-lam1 in "
        "modal_ssd_margin_refusal.HEADS and captured by --stage run --head armc-lam1"
    ),
    "per-request-safe-shared-cohort.json": (
        "modal run scripts/modal_ssd_per_request.py --safe, with armc-lam1 in "
        "modal_ssd_margin_refusal.HEADS and captured by --stage run --head armc-lam1 --safe"
    ),
    "margin-refusal.json": "modal run scripts/modal_ssd_margin_refusal.py --stage analyse",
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
    # On benign traffic it is the quieter of the two, which reverses the ordering this directory
    # previously reported from two different benign sets.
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

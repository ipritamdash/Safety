"""Verify this review snapshot without importing research/model runtimes."""

import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parent

# The manifest cannot carry its own hash, so it is the one file no binding covers. Everything
# else in the bundle has to be covered by some manifest, or an added or edited artifact could sit
# in the bundle unnoticed while every listed hash still matched.
UNCOVERED_BY_DESIGN = {"BUNDLE-MANIFEST.json"}

verified: set[str] = set()


def _bundled(name: str, label: str) -> Path:
    """Resolve a manifest entry inside the bundle, refusing anything that escapes it."""
    path = (root / name).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"{label} path outside bundle: {name}")
    return path


def _check(name: str, expected: str, label: str) -> None:
    path = _bundled(name, label)
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"{label}: {name}")
    verified.add(str(path.relative_to(root)))


manifest = json.loads((root / "BUNDLE-MANIFEST.json").read_text())
for name, expected in manifest["files_sha256"].items():
    _check(name, expected, "Hash mismatch")

matrix = json.loads((root / "outputs/Method_Outcome_Matrix_2026-10-23.json").read_text())
for name, expected in matrix["evidence_sha256"].items():
    _check(f"outputs/{name}", expected, "Matrix evidence mismatch")

# These indexes are part of the snapshot, so a missing or misspelled key is a broken bundle, not
# an optional section to skip. Reading them through .get and carrying on would print zero
# bindings and still exit successfully, which reads as a pass.
if "followup_evidence_index" not in manifest:
    raise ValueError("manifest is missing followup_evidence_index")
followup_bindings = 0
indexes = [manifest["followup_evidence_index"]]
indexes.extend(manifest.get("additional_followup_evidence_indexes", []))
for index_name in indexes:
    followup = json.loads(_bundled(index_name, "Follow-up index").read_text())
    for name, expected in followup["files_sha256"].items():
        _check(f"outputs/{name}", expected, "Follow-up evidence mismatch")
        followup_bindings += 1

if "current_review_matrix" not in manifest:
    raise ValueError("manifest is missing current_review_matrix")
current_bindings = 0
current = json.loads(_bundled(manifest["current_review_matrix"], "Current matrix").read_text())
for name, expected in current["source_files_sha256"].items():
    _check(name, expected, "Current matrix source mismatch")
    current_bindings += 1

present = {
    str(p.relative_to(root))
    for p in root.rglob("*")
    if p.is_file() and "__pycache__" not in p.parts
}
uncovered = sorted(present - verified - UNCOVERED_BY_DESIGN)
if uncovered:
    raise ValueError(
        f"{len(uncovered)} bundled file(s) are covered by no hash binding, so an edit to them "
        f"would not be detected: {uncovered[:20]}"
    )

print(
    f"Verified {len(manifest['files_sha256'])} bundled files and "
    f"{len(matrix['evidence_sha256'])} matrix, {followup_bindings} follow-up and "
    f"{current_bindings} current-view source bindings; "
    f"{len(verified)} of {len(present)} bundled files are hash-covered; "
    "GPU work was not rerun."
)

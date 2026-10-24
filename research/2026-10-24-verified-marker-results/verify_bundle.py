"""Verify this review snapshot without importing research/model runtimes."""

import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parent
manifest = json.loads((root / "BUNDLE-MANIFEST.json").read_text())
for name, expected in manifest["files_sha256"].items():
    path = (root / name).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Path outside bundle: {name}")
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError(f"Hash mismatch: {name}")
matrix = json.loads((root / "outputs/Method_Outcome_Matrix_2026-10-23.json").read_text())
for name, expected in matrix["evidence_sha256"].items():
    actual = hashlib.sha256((root / "outputs" / name).read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError(f"Matrix evidence mismatch: {name}")
followup_bindings = 0
if manifest.get("followup_evidence_index"):
    indexes = [manifest["followup_evidence_index"]]
    indexes.extend(manifest.get("additional_followup_evidence_indexes", []))
    for index_name in indexes:
        followup = json.loads((root / index_name).read_text())
        for name, expected in followup["files_sha256"].items():
            actual = hashlib.sha256((root / "outputs" / name).read_bytes()).hexdigest()
            if actual != expected:
                raise ValueError(f"Follow-up evidence mismatch: {name}")
            followup_bindings += 1
current_bindings = 0
if manifest.get("current_review_matrix"):
    current = json.loads((root / manifest["current_review_matrix"]).read_text())
    for name, expected in current["source_files_sha256"].items():
        path = (root / name).resolve()
        if not path.is_relative_to(root):
            raise ValueError(f"Current matrix path outside bundle: {name}")
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Current matrix source mismatch: {name}")
        current_bindings += 1
print(
    f"Verified {len(manifest['files_sha256'])} bundled files and "
    f"{len(matrix['evidence_sha256'])} matrix, {followup_bindings} follow-up and "
    f"{current_bindings} current-view source bindings; "
    "GPU work was not rerun."
)

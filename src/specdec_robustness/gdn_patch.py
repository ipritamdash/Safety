"""Experimental, version-locked alignment of GDN verification with packed decode.

This changes only the BF16 gate materialization in GDN target verification.
Packed decode and non-verification/KDA calls retain their existing arithmetic.
It follows the scoped change proposed in SGLang PR #36014. It is not a claim
that lower precision is mathematically preferable, nor a validated engine fix.
"""

from __future__ import annotations

import difflib
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

MODULE = "sglang.kernels.ops.attention.fla.fused_sigmoid_gating_recurrent"
RELATIVE = "kernels/ops/attention/fla/fused_sigmoid_gating_recurrent.py"
ORIGINAL_BLOB = "3d6758db130e0121ffa8a58fa7d92ae9aa455f32"
OLD = "        b_beta = 1.0 / (1.0 + tl.exp(-b_b))\n"
NEW = (
    "        if IS_KDA or not DISABLE_STATE_UPDATE:\n"
    "            b_beta = 1.0 / (1.0 + tl.exp(-b_b))\n"
    "        else:\n"
    "            b_beta = tl.sigmoid(b_b).to(b.dtype.element_ty).to(tl.float32)\n"
)


def git_blob(data: bytes) -> str:
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()


def rewrite_gate(data: bytes) -> bytes:
    """Pure textual intervention; caller must separately validate the source pin."""
    text = data.decode("utf-8")
    if text.count(OLD) != 1 or NEW in text:
        raise ValueError("expected exactly one unmodified beta calculation")
    patched = text.replace(OLD, NEW)
    compile(patched, "gdn-verification-candidate.py", "exec")
    return patched.encode("utf-8")


def apply_alignment(evidence: Path, *, package_root: Path | None = None) -> dict[str, Any]:
    if MODULE in sys.modules:
        raise ValueError("patch must precede importing the verification module")
    if package_root is None:
        spec = importlib.util.find_spec("sglang")
        if spec is None or spec.origin is None:
            raise ValueError("cannot locate installed SGLang")
        package_root = Path(spec.origin).parent
    path = package_root / RELATIVE
    original = path.read_bytes()
    if git_blob(original) != ORIGINAL_BLOB:
        raise ValueError("refusing to patch a different or already modified engine source")
    patched = rewrite_gate(original)
    evidence.mkdir(parents=True, exist_ok=False)
    (evidence / "original.py").write_bytes(original)
    (evidence / "candidate.py").write_bytes(patched)
    (evidence / "change.diff").write_text("".join(difflib.unified_diff(
        original.decode().splitlines(keepends=True), patched.decode().splitlines(keepends=True),
        fromfile="stock/" + RELATIVE, tofile="candidate/" + RELATIVE,
    )))
    record = {
        "name": "gdn-verification-beta-alignment", "experimental": True,
        "module": MODULE, "original_blob": git_blob(original),
        "patched_blob": git_blob(patched),
        "original_sha256": hashlib.sha256(original).hexdigest(),
        "patched_sha256": hashlib.sha256(patched).hexdigest(),
        "target_decode_source_changed": False,
        "upstream_proposal": "https://github.com/sgl-project/sglang/pull/36014",
    }
    (evidence / "patch.json").write_text(json.dumps(record, indent=2) + "\n")
    if MODULE in sys.modules:
        raise ValueError("the target module was imported while locating the engine source")
    path.write_bytes(patched)
    if path.read_bytes() != patched:
        raise ValueError("patched file verification failed")
    importlib.invalidate_caches()
    return record

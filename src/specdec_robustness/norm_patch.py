"""Experimental, version-locked alignment of the GDN gated RMSNorm tile size in verify.

The pinned kernel chooses ROWS_PER_BLOCK from the row count M: one row per block
for a single decode token (M=48 on a 132-SM H100), two rows for an 8-token verify
block (M=384), four for prefills. Replay 20261003-165307-a20cc431 showed, on
recorded inputs with the real weights, that the two-row tile changes some per-row
outputs by one BF16 unit while the one-row tile reproduces target decode. This
patch maps the two-row configuration to one row. Decode (one row) and the frozen
fixtures' prefills (four rows, M >= 816) are unchanged; any input whose formula
value is two, including prefills of 6 to 11 tokens, now uses one-row tiles. It is
not a claim that either tile size is more accurate, nor a validated engine fix.
"""

from __future__ import annotations

import difflib
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

MODULE = "sglang.kernels.ops.attention.fla.layernorm_gated"
RELATIVE = "kernels/ops/attention/fla/layernorm_gated.py"
ORIGINAL_BLOB = "c0de08c4585a6b1d52aaf4df19aa79eaef5f7012"
OLD = (
    "    rows_per_block = min(rows_per_block, MAX_ROWS_PER_BLOCK)\n"
    "    return rows_per_block\n"
)
NEW = (
    "    rows_per_block = min(rows_per_block, MAX_ROWS_PER_BLOCK)\n"
    "    if rows_per_block == 2:\n"
    "        rows_per_block = 1\n"
    "    return rows_per_block\n"
)


def git_blob(data: bytes) -> str:
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()


def rewrite_rows(data: bytes) -> bytes:
    text = data.decode("utf-8")
    if text.count(OLD) != 1 or NEW in text:
        raise ValueError("expected exactly one unmodified rows-per-block return")
    patched = text.replace(OLD, NEW, 1)
    compile(patched, "gated-norm-candidate.py", "exec")
    return patched.encode("utf-8")


def apply_norm_alignment(evidence: Path, *, package_root: Path | None = None) -> dict[str, Any]:
    if MODULE in sys.modules:
        raise ValueError("patch must precede importing the gated-norm module")
    if package_root is None:
        spec = importlib.util.find_spec("sglang")
        if spec is None or spec.origin is None:
            raise ValueError("cannot locate installed SGLang")
        package_root = Path(spec.origin).parent
    path = package_root / RELATIVE
    original = path.read_bytes()
    if git_blob(original) != ORIGINAL_BLOB:
        raise ValueError("refusing to patch a different or already modified gated-norm source")
    patched = rewrite_rows(original)
    evidence.mkdir(parents=True, exist_ok=False)
    (evidence / "original.py").write_bytes(original)
    (evidence / "candidate.py").write_bytes(patched)
    (evidence / "change.diff").write_text("".join(difflib.unified_diff(
        original.decode().splitlines(keepends=True), patched.decode().splitlines(keepends=True),
        fromfile="stock/" + RELATIVE, tofile="candidate/" + RELATIVE,
    )))
    record = {
        "name": "gdn-gated-norm-rows-alignment", "experimental": True, "module": MODULE,
        "original_blob": git_blob(original), "patched_blob": git_blob(patched),
        "original_sha256": hashlib.sha256(original).hexdigest(),
        "patched_sha256": hashlib.sha256(patched).hexdigest(),
        "target_decode_rows_per_block_changed": False,
    }
    (evidence / "patch.json").write_text(json.dumps(record, indent=2) + "\n")
    if MODULE in sys.modules:
        raise ValueError("the target module was imported while locating the engine source")
    path.write_bytes(patched)
    if path.read_bytes() != patched:
        raise ValueError("patched file verification failed")
    importlib.invalidate_caches()
    return record

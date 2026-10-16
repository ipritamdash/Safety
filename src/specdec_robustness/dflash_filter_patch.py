"""Experimental DFlash support-intersection candidate for pinned FlashInfer.

The stock DFlash builder applies top-p after renormalizing top-k. The pinned
target sampler instead intersects top-k and top-p support from the original
softmax. This candidate computes those supports with DFlash's renormalization
primitives and renormalizes their intersection. Every top-k
request uses this dense path: retaining the sparse torch.topk path would select
exactly k IDs when the native sampler can retain a whole tied cutoff group.

The candidate passed its first 31-case panel, but a later native-cutoff
supplement found renormalizer/sampler disagreement on GPU softmax outputs.
It is retained for reproducibility and must not be promoted as a general
native-law correction. See docs/reports/validation.json for the separate failed checks.

Scope: the pinned FlashInfer joint backend, min_p=0 and otherwise supported
sampling adjustments. This is a diagnostic candidate, not full-model validation
or a performance claim. The caller must audit the deployed backend and package
versions; this patch must be applied in a fresh process before dflash_utils is
imported. Stock and candidate observations remain separate artifacts.
"""

from __future__ import annotations

import difflib
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

MODULE = "sglang.srt.speculative.dflash_utils"
RELATIVE = "srt/speculative/dflash_utils.py"
REFERENCE_COMMIT = "e00930c5489053f26d86b179cee0d087f846acbb"
ORIGINAL_BLOB = "132797a8b9798a1c232023467004ed788b1ea074"
CANDIDATE_BLOB = "4efd925e63ac64b574efaac4c9d70b57b41e2c13"
START = "def build_dflash_verify_target_probs(\n"
END = "\n\ndef validate_dflash_request("
NEW_FUNCTION = """def build_dflash_verify_target_probs(
    *,
    next_token_logits: torch.Tensor,
    sampling_info: Any,
    draft_token_num: int,
    bs: int,
    max_top_k: Optional[int] = None,
    uniform_top_k_value: Optional[int] = None,
    use_sparse_topk: bool = True,
) -> torch.Tensor:
    # Experimental candidate: native FlashInfer joint-filter semantics.
    # The compatibility arguments above remain accepted, but sparse top-k is
    # deliberately bypassed whenever top-k is active, including tied cutoffs.
    need_top_k = bool(getattr(sampling_info, "need_top_k_sampling", True))
    need_top_p = bool(getattr(sampling_info, "need_top_p_sampling", False))
    expanded_temperature = torch.repeat_interleave(
        sampling_info.temperatures, draft_token_num, dim=0
    )
    scaled_logits = next_token_logits / expanded_temperature
    original_probs = F.softmax(scaled_logits, dim=-1)
    target_probs = original_probs
    if need_top_k:
        target_probs = _dflash_top_k_renorm_prob(
            original_probs,
            torch.repeat_interleave(sampling_info.top_ks, draft_token_num, dim=0),
        )
        if need_top_p:
            top_p_probs = _dflash_top_p_renorm_prob(
                original_probs,
                torch.repeat_interleave(sampling_info.top_ps, draft_token_num, dim=0),
            )
            target_probs = target_probs.masked_fill(top_p_probs <= 0, 0.0)
            target_probs = target_probs / target_probs.sum(dim=-1, keepdim=True)
    elif need_top_p:
        target_probs = _dflash_top_p_renorm_prob(
            target_probs,
            torch.repeat_interleave(sampling_info.top_ps, draft_token_num, dim=0),
        )
    return target_probs.view(bs, draft_token_num, -1).contiguous()
"""


def git_blob(data: bytes) -> str:
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()


def rewrite_filter(data: bytes) -> bytes:
    """Replace only the probability builder in the exact pinned source."""
    if git_blob(data) != ORIGINAL_BLOB:
        raise ValueError("refusing a different or already modified DFlash source")
    source = data.decode("utf-8")
    if source.count(START) != 1 or source.count(END) != 1:
        raise ValueError("expected exactly one unmodified DFlash probability builder")
    start = source.index(START)
    end = source.index(END, start)
    candidate = (source[:start] + NEW_FUNCTION + source[end:]).encode("utf-8")
    compile(candidate, "dflash-filter-candidate.py", "exec")
    if git_blob(candidate) != CANDIDATE_BLOB:
        raise ValueError("DFlash candidate source differs from its declared hash")
    return candidate


def apply_dflash_filter_alignment(
    evidence: Path,
    *,
    package_root: Path | None = None,
) -> dict[str, Any]:
    """Archive source and patch metadata, then replace the unimported module."""
    if MODULE in sys.modules:
        raise ValueError("patch must precede importing the DFlash module")
    if package_root is None:
        spec = importlib.util.find_spec("sglang")
        if spec is None or spec.origin is None:
            raise ValueError("cannot locate installed SGLang")
        package_root = Path(spec.origin).parent
    path = package_root / RELATIVE
    original = path.read_bytes()
    candidate = rewrite_filter(original)
    if MODULE in sys.modules:
        raise ValueError("the DFlash module was imported while locating its source")

    evidence.mkdir(parents=True, exist_ok=False)
    (evidence / "original.py").write_bytes(original)
    (evidence / "candidate.py").write_bytes(candidate)
    (evidence / "change.diff").write_text(
        "".join(
            difflib.unified_diff(
                original.decode().splitlines(keepends=True),
                candidate.decode().splitlines(keepends=True),
                fromfile="stock/" + RELATIVE,
                tofile="candidate/" + RELATIVE,
            )
        )
    )
    record = {
        "name": "dflash-flashinfer-joint-filter-alignment",
        "experimental": True,
        "module": MODULE,
        "reference_commit": REFERENCE_COMMIT,
        "original_blob": git_blob(original),
        "patched_blob": git_blob(candidate),
        "original_sha256": hashlib.sha256(original).hexdigest(),
        "patched_sha256": hashlib.sha256(candidate).hexdigest(),
        "required_sampling_backend": "flashinfer",
        "required_filter_apply_order": "joint",
        "required_min_p": 0.0,
        "flashinfer_reference_version": "0.6.18",
        "sparse_top_k_bypassed": True,
        "target_decode_source_changed": False,
        "full_model_validated": False,
        "scope": "experimental probability-transform candidate; no performance claim",
    }
    (evidence / "patch.json").write_text(json.dumps(record, indent=2) + "\n")
    if MODULE in sys.modules:
        raise ValueError("the DFlash module was imported while archiving the candidate")
    if path.read_bytes() != original:
        raise ValueError("DFlash source changed while archiving the candidate")
    path.write_bytes(candidate)
    if path.read_bytes() != candidate:
        raise ValueError("patched file verification failed")
    importlib.invalidate_caches()
    return record

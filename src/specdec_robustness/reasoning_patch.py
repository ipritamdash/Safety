"""Opt-in emitted-prefix reasoning accounting for an exact pinned processor.

The stock decode path advances the reasoning matcher on the entire accepted
block before selecting its emitted stop prefix. This candidate selects the stop
first and feeds the unmodified reasoning updater only newly emitted valid IDs,
before the existing finish/release handler. It preserves full accepted storage,
allocation, logprob and verifier state. No count clamp or terminal KV rollback.

Only the decode ordering section changes; prefill and the matcher are unchanged.
An unlocated finish or inconsistent prefix fails before advancing the matcher.
CPU component tests do not validate model trajectories or actual request reuse.
The expected matcher bytes come from the supplied pinned source archive;
independent primary retrieval of that separate file was unavailable. Applying
the patch archives and checks the installed matcher against those tested bytes.
"""

from __future__ import annotations

import difflib
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

MODULE = "sglang.srt.managers.scheduler_components.batch_result_processor"
RELATIVE = "srt/managers/scheduler_components/batch_result_processor.py"
REFERENCE_COMMIT = "e00930c5489053f26d86b179cee0d087f846acbb"
ORIGINAL_BLOB = "e0f922fe8df672b6f025115a7c35af6c53326c7e"
CANDIDATE_BLOB = "4d0db5421f456c86232952d14aa5482a6c5f517b"
MATCHER_RELATIVE = "srt/utils/token_sequence_matcher.py"
MATCHER_BLOB = "3aee5c50d0490a6cf645f4fb71ee67747b387161"
MATCHER_SHA256 = "392c9c96d5832a1c1ea1b05b30cc4a0cd94151f919d30cf589e75fd858c386c9"
ORIGINAL_SECTION = '''            if sampling_mask_finish_reason is not None:
                req.to_finish = sampling_mask_finish_reason
                new_accept_len = 0
            else:
                req.output_ids.extend(next_token_id)
                new_accept_len = len(next_token_id)
                self._maybe_update_reasoning_tokens(req, next_token_id)
            req.update_finish_state(new_accept_len)
'''
NEW_SECTION = '''            if sampling_mask_finish_reason is not None:
                req.to_finish = sampling_mask_finish_reason
                new_accept_len = 0
            else:
                reasoning_output_start = len(req.output_ids)
                req.output_ids.extend(next_token_id)
                new_accept_len = len(next_token_id)
            req.update_finish_state(new_accept_len)

            # Experimental accounting candidate: only emitted IDs advance the
            # original matcher. Full accepted storage remains for later release.
            if sampling_mask_finish_reason is None and req.require_reasoning:
                if len(req.output_ids) != reasoning_output_start + new_accept_len:
                    raise RuntimeError("reasoning candidate: accepted storage length changed")
                if req.finished():
                    reasoning_output_end = req.finished_len
                    if (type(reasoning_output_end) is not int
                            or not (reasoning_output_start <= reasoning_output_end
                                    <= len(req.output_ids))):
                        raise RuntimeError("reasoning candidate: unlocated/invalid finish prefix")
                else:
                    if req.finished_len is not None:
                        raise RuntimeError("reasoning candidate: inconsistent unfinished prefix")
                    reasoning_output_end = len(req.output_ids)
                reasoning_ids = list(req.output_ids[reasoning_output_start:reasoning_output_end])
                if (type(req.vocab_size) is not int or req.vocab_size <= 0
                        or any(token < 0 or token >= req.vocab_size for token in reasoning_ids)):
                    raise RuntimeError("reasoning candidate: emitted token/vocabulary invalid")
                if reasoning_ids:
                    self._maybe_update_reasoning_tokens(req, reasoning_ids)
'''


def git_blob(data: bytes) -> str:
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()


def rewrite_reasoning(data: bytes) -> bytes:
    """Change only the guarded decode reasoning/finish ordering section."""
    if git_blob(data) != ORIGINAL_BLOB:
        raise ValueError("refusing a different or already modified batch processor")
    source = data.decode("utf-8")
    if source.count(ORIGINAL_SECTION) != 1:
        raise ValueError("expected one pinned decode reasoning ordering section")
    candidate = source.replace(ORIGINAL_SECTION, NEW_SECTION, 1).encode("utf-8")
    compile(candidate, "emitted-prefix-reasoning-candidate.py", "exec")
    if git_blob(candidate) != CANDIDATE_BLOB:
        raise ValueError("reasoning candidate source differs from its declared hash")
    return candidate


def apply_emitted_prefix_reasoning(
    evidence: Path, *, package_root: Path | None = None,
) -> dict[str, Any]:
    """Archive processor and tested matcher bytes before patching an unimported module."""
    if MODULE in sys.modules:
        raise ValueError("reasoning patch must precede importing the batch processor")
    if package_root is None:
        spec = importlib.util.find_spec("sglang")
        if spec is None or spec.origin is None:
            raise ValueError("cannot locate installed SGLang")
        package_root = Path(spec.origin).parent
    path, matcher_path = package_root / RELATIVE, package_root / MATCHER_RELATIVE
    original, matcher = path.read_bytes(), matcher_path.read_bytes()
    candidate = rewrite_reasoning(original)
    if (git_blob(matcher) != MATCHER_BLOB
            or hashlib.sha256(matcher).hexdigest() != MATCHER_SHA256):
        raise ValueError("installed reasoning matcher differs from the CPU-tested source archive")
    if MODULE in sys.modules:
        raise ValueError("batch processor imported while locating the reasoning sources")

    evidence.mkdir(parents=True, exist_ok=False)
    (evidence / "original.py").write_bytes(original)
    (evidence / "candidate.py").write_bytes(candidate)
    (evidence / "token_sequence_matcher.py").write_bytes(matcher)
    (evidence / "change.diff").write_text("".join(difflib.unified_diff(
        original.decode().splitlines(keepends=True), candidate.decode().splitlines(keepends=True),
        fromfile="stock/" + RELATIVE, tofile="candidate/" + RELATIVE,
    )))
    record = {
        "name": "reasoning-accounting-emitted-prefix", "experimental": True,
        "module": MODULE, "reference_commit": REFERENCE_COMMIT,
        "original_blob": git_blob(original), "patched_blob": git_blob(candidate),
        "original_sha256": hashlib.sha256(original).hexdigest(),
        "patched_sha256": hashlib.sha256(candidate).hexdigest(),
        "matcher_relative_path": MATCHER_RELATIVE, "matcher_blob": git_blob(matcher),
        "matcher_sha256": hashlib.sha256(matcher).hexdigest(),
        "matcher_primary_provenance_independently_verified": False,
        "matcher_expected_source_url": f"https://github.com/sgl-project/sglang/blob/"
            f"{REFERENCE_COMMIT}/python/sglang/{MATCHER_RELATIVE}",
        "decode_ordering_only": True, "stored_accepted_ids_preserved": True,
        "prefill_source_changed": False, "matcher_source_changed": False,
        "allocation_logprob_verifier_source_changed": False,
        "full_model_validated": False, "request_lifecycle_reuse_validated": False,
        "scope": "CPU component accounting candidate; unlocated finishes unsupported",
    }
    (evidence / "patch.json").write_text(json.dumps(record, indent=2) + "\n")
    if MODULE in sys.modules:
        raise ValueError("batch processor imported while archiving the reasoning candidate")
    if path.read_bytes() != original or matcher_path.read_bytes() != matcher:
        raise ValueError("reasoning source changed while archiving the candidate")
    path.write_bytes(candidate)
    if path.read_bytes() != candidate:
        raise ValueError("reasoning patched file verification failed")
    importlib.invalidate_caches()
    return record

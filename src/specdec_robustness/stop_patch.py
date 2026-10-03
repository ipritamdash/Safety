"""Opt-in earliest-prefix stopping candidate for one exact pinned scheduler.

For a supported accepted block, expose each newly emitted token prefix to the
unmodified stock singleton finish method. Its category/list priority, tokenizer
decode, tail window and finish reasons remain authoritative. Restore the same
full output_ids array object, including every accepted ID, before returning.
Singleton/zero calls and already-finished requests always use the stock method.

This is an isolated CPU component candidate. It does not validate the serving
wrapper, model trajectories, streaming, logprobs, hidden states, Mamba/KV state,
release or slot reuse. The verifier may already have committed state or consumed
random draws beyond the returned stop prefix; this patch does not undo those.
Prefix arrays are temporary copies; their cost is not a performance claim.
Apply only in a fresh process before importing schedule_batch.
Unsupported multi-token state raises before mutation; unexpected evaluation
errors restore the original finish state and propagate.
"""

from __future__ import annotations

import difflib
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

MODULE = "sglang.srt.managers.schedule_batch"
RELATIVE = "srt/managers/schedule_batch.py"
REFERENCE_COMMIT = "e00930c5489053f26d86b179cee0d087f846acbb"
ORIGINAL_BLOB = "52c72a0e24b2658576e3a3cb786ec1d52a4a55c7"
CANDIDATE_BLOB = "99d6913c55b83fe76ce070c5631982324d368d18"
START = "    def update_finish_state(self, new_accepted_len: int = 1):\n"
END = "\n    def reset_for_retract(self):"
STOCK_NAME = "_update_finish_state_stock"
NEW_METHOD = '''    def update_finish_state(self, new_accepted_len: int = 1):
        # Experimental candidate: keep all singleton and completed-call behavior.
        if self.finished():
            return self._update_finish_state_stock(new_accepted_len)
        if new_accepted_len <= 1:
            return self._update_finish_state_stock(new_accepted_len)
        if type(new_accepted_len) is not int:
            raise RuntimeError("accepted-block stop candidate: requires integer accepted length")

        # The stock method's other terminal branches have no replayable prefix
        # state here. Refuse them rather than assign a synthetic stop position.
        if self.grammar is not None or self.to_finish is not None:
            raise RuntimeError("accepted-block stop candidate: grammar/abort state unsupported")
        if self.finished_len is not None:
            raise RuntimeError(
                "accepted-block stop candidate: unfinished position state unsupported")
        full_ids = self.output_ids
        if type(full_ids) is not array or full_ids.typecode != "q":
            raise RuntimeError("accepted-block stop candidate: requires pinned array('q') storage")
        if new_accepted_len > len(full_ids):
            raise RuntimeError(
                "accepted-block stop candidate: accepted length exceeds stored output")
        budget = self.sampling_params.max_new_tokens
        start = len(full_ids) - new_accepted_len
        if type(budget) is not int or budget <= 0 or start >= budget:
            raise RuntimeError("accepted-block stop candidate: prior prefix/budget unsupported")
        if (type(self.vocab_size) is not int or self.vocab_size <= 0
                or any(token < 0 or token >= self.vocab_size for token in full_ids)):
            raise RuntimeError("accepted-block stop candidate: invalid token/vocabulary state")
        # A string present only in already decoded text makes stock finished_len
        # unknown. Singleton behavior stays unchanged; block replay cannot guess.
        if any(stop in self.decoded_text for stop in self.sampling_params.stop_strs):
            raise RuntimeError("accepted-block stop candidate: prior decoded stop unsupported")

        previous_reason, previous_len = self.finished_reason, self.finished_len
        completed = False
        try:
            for prefix_len in range(start + 1, len(full_ids) + 1):
                self.output_ids = full_ids[:prefix_len]
                self._update_finish_state_stock(1)
                if self.finished():
                    if self.finished_len is None:
                        raise RuntimeError(
                            "accepted-block stop candidate: unlocated finish unsupported")
                    break
            completed = True
        finally:
            # Downstream release/accounting still sees the complete accepted
            # block and the same array identity; only the emitted prefix differs.
            self.output_ids = full_ids
            if not completed:
                self.finished_reason, self.finished_len = previous_reason, previous_len
'''


def git_blob(data: bytes) -> str:
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()


def rewrite_stop(data: bytes) -> bytes:
    """Rename only the original method and add the guarded block wrapper."""
    if git_blob(data) != ORIGINAL_BLOB:
        raise ValueError("refusing a different or already modified scheduler source")
    source = data.decode("utf-8")
    if source.count(START) != 1 or source.count(END) != 1 or STOCK_NAME in source:
        raise ValueError("expected exactly one unmodified Req finish method")
    start = source.index(START)
    end = source.index(END, start)
    original_method = source[start:end]
    preserved = original_method.replace("def update_finish_state(",
                                        "def " + STOCK_NAME + "(", 1)
    candidate = (source[:start] + preserved + "\n" + NEW_METHOD + source[end:]).encode("utf-8")
    compile(candidate, "accepted-block-stop-candidate.py", "exec")
    if git_blob(candidate) != CANDIDATE_BLOB:
        raise ValueError("stopping candidate source differs from its declared hash")
    return candidate


def apply_accepted_block_stopping(
    evidence: Path, *, package_root: Path | None = None,
) -> dict[str, Any]:
    """Archive guarded stock/candidate bytes before replacing an unimported module."""
    if MODULE in sys.modules:
        raise ValueError("patch must precede importing the scheduler module")
    if package_root is None:
        spec = importlib.util.find_spec("sglang")
        if spec is None or spec.origin is None:
            raise ValueError("cannot locate installed SGLang")
        package_root = Path(spec.origin).parent
    path = package_root / RELATIVE
    original = path.read_bytes()
    candidate = rewrite_stop(original)
    if MODULE in sys.modules:
        raise ValueError("scheduler module was imported while locating its source")

    evidence.mkdir(parents=True, exist_ok=False)
    (evidence / "original.py").write_bytes(original)
    (evidence / "candidate.py").write_bytes(candidate)
    (evidence / "change.diff").write_text("".join(difflib.unified_diff(
        original.decode().splitlines(keepends=True), candidate.decode().splitlines(keepends=True),
        fromfile="stock/" + RELATIVE, tofile="candidate/" + RELATIVE,
    )))
    record = {
        "name": "accepted-block-earliest-prefix-stopping",
        "experimental": True, "module": MODULE, "reference_commit": REFERENCE_COMMIT,
        "original_blob": git_blob(original), "patched_blob": git_blob(candidate),
        "original_sha256": hashlib.sha256(original).hexdigest(),
        "patched_sha256": hashlib.sha256(candidate).hexdigest(),
        "singleton_method_preserved": True, "stored_output_array_identity_preserved": True,
        "stored_accepted_ids_preserved": True,
        "unsupported_block_state": ["grammar", "external abort", "unlocated finish",
            "invalid tokens/budget/storage/accepted length", "inconsistent previous finish state"],
        "full_model_validated": False, "scheduler_release_reuse_tested": False,
        "actual_request_lifecycle_validated": False,
        "verifier_state_frontier_validated": False, "global_rng_parity_validated": False,
        "streaming_logprob_hidden_state_mamba_validated": False,
        "scope": "isolated CPU stopping component candidate; no performance claim",
    }
    (evidence / "patch.json").write_text(json.dumps(record, indent=2) + "\n")
    if MODULE in sys.modules:
        raise ValueError("scheduler module was imported while archiving the candidate")
    if path.read_bytes() != original:
        raise ValueError("scheduler source changed while archiving the candidate")
    path.write_bytes(candidate)
    if path.read_bytes() != candidate:
        raise ValueError("patched file verification failed")
    importlib.invalidate_caches()
    return record

"""Opt-in singleton native-draw verifier for one pinned DFlash chain.

Draw from the unchanged target sampler at each visited verification row. Accept
the proposal only when it equals that draw; the first mismatch (or final row)
is the bonus. Conditional on equal AR/verify inputs this preserves the native
sampler's law without reconstructing its floating-point filtering distribution.
It does not establish forward, stop, state, full-model or performance parity.
Matching stop tokens can still precede later verifier draws discarded by the
scheduler. RNG-consumption parity across request termination is not claimed.

The runtime auditor is mandatory and runs on every call. A worker integration
must inspect live selector, TP, graph, overlap, simulation and deterministic/RL
state; these facts cannot be inferred from the helper's tensor arguments. The
component probe may explicitly identify its scope as ``component``. The target
sampler and old filter candidate are never patched by this module.
"""

from __future__ import annotations

import difflib
import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import math
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from functools import cache
from pathlib import Path
from typing import Any

MODULE = "sglang.srt.speculative.dflash_utils"
RELATIVE = "srt/speculative/dflash_utils.py"
REFERENCE_COMMIT = "e00930c5489053f26d86b179cee0d087f846acbb"
ORIGINAL_BLOB = "132797a8b9798a1c232023467004ed788b1ea074"
CANDIDATE_BLOB = "3b0c33c0b49fe07b3a5793940a7a8b636d0ea44b"
SAMPLER_BLOB = "c1dae6ef24c7272c5c9a7baf68565620b4840ace"
FLASHINFER_PY_SHA256 = "ee6e2521028064620fb7def8a28da30112d2d633deec73437a3770aca4e24ac4"
FLASHINFER_CUDA_SHA256 = "8ae12bc1efdacd508040a30b06e19bc1b38ab1adb7214ef1599e0f354149a73b"
TOP_K_ALL = 1 << 30
EXPECTED_PACKAGES = {
    "torch": "2.13.0+cu130", "flashinfer-python": "0.6.18",
    "sglang-kernel": "0.4.7", "sglang": "0.5.21",
}
START = "def compute_dflash_sampling_correct_drafts_and_bonus(\n"
END = "\n\ndef build_dflash_verify_target_probs("
NEW_FUNCTION = '''def compute_dflash_sampling_correct_drafts_and_bonus(
    *,
    candidates: torch.Tensor,
    next_token_logits: torch.Tensor,
    sampling_info: Any,
    max_top_k: Optional[int] = None,
    uniform_top_k_value: Optional[int] = None,
    threshold_single: Optional[float] = None,
    threshold_acc: Optional[float] = None,
    uniform_samples: Optional[torch.Tensor] = None,
    uniform_samples_for_final_sampling: Optional[torch.Tensor] = None,
    use_sparse_topk: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    # Separately declared native-law candidate; no probability reconstruction.
    from specdec_robustness.dflash_native_verifier import verify_native_chain
    if threshold_single is None:
        threshold_single = get_spec().speculative_accept_threshold_single
    if threshold_acc is None:
        threshold_acc = get_spec().speculative_accept_threshold_acc
    return verify_native_chain(
        candidates=candidates, next_token_logits=next_token_logits,
        sampling_info=sampling_info, max_top_k=max_top_k,
        uniform_top_k_value=uniform_top_k_value,
        threshold_single=threshold_single, threshold_acc=threshold_acc,
        uniform_samples=uniform_samples,
        uniform_samples_for_final_sampling=uniform_samples_for_final_sampling,
        use_sparse_topk=use_sparse_topk,
    )
'''


@dataclass(frozen=True)
class NativeRuntime:
    sampling_backend: str
    tensor_parallel_size: int
    cuda_graph_enabled: bool
    overlap_enabled: bool
    selector_enabled: bool
    simulated_acceptance: bool
    deterministic_inference: bool
    rl_on_policy_target: str | None
    scope: str


Observer = Callable[[str, dict[str, Any]], None]
_runtime_audit: Callable[[], NativeRuntime] | None = None
_observer: Observer | None = None


def validate_runtime(runtime: NativeRuntime) -> None:
    if not isinstance(runtime, NativeRuntime):
        raise ValueError("runtime auditor must return NativeRuntime")
    if runtime.scope not in ("component", "worker"):
        raise ValueError("runtime scope must identify component or worker")
    if (runtime.sampling_backend != "flashinfer" or type(runtime.tensor_parallel_size) is not int
            or runtime.tensor_parallel_size != 1):
        raise ValueError("native verifier requires FlashInfer and TP1")
    for field in (
        "cuda_graph_enabled", "overlap_enabled", "selector_enabled",
        "simulated_acceptance", "deterministic_inference",
    ):
        if getattr(runtime, field) is not False:
            raise ValueError(f"unsupported runtime mode: {field}")
    if runtime.rl_on_policy_target is not None:
        raise ValueError("RL sampling mode is unsupported")


def configure_native_runtime(
    audit: Callable[[], NativeRuntime], *, observer: Observer | None = None,
) -> None:
    """Install an explicit live runtime audit and optional passive evidence sink.

    An observer must synchronously retain any tensors it needs before returning;
    it must not mutate tensors or consume RNG. The component probe verifies this
    using controlled replay. There is no injectable sampler on this API.
    """
    global _runtime_audit, _observer
    if _runtime_audit is not None:
        raise ValueError("native runtime is already configured; use a fresh process")
    if not callable(audit) or (observer is not None and not callable(observer)):
        raise ValueError("runtime auditor and observer must be callable")
    validate_runtime(audit())
    _runtime_audit, _observer = audit, observer


def sequential_native_chain(
    candidate_ids: Sequence[int], draw: Callable[[int], int],
) -> tuple[int, int]:
    """Shared control flow; anchor is at index0 and every visited row draws once.

    ``draw`` must supply a fresh target draw conditional on the corresponding
    proposed prefix. CPU tests may supply forced draws; production supplies the
    guarded native singleton operation below. No later rows are drawn after a
    mismatch. At full acceptance the final row always supplies a bonus.
    """
    if not candidate_ids or any(type(token) is not int or token < 0 for token in candidate_ids):
        raise ValueError("require nonnegative integer candidate IDs including the anchor")
    for row in range(len(candidate_ids)):
        token = draw(row)
        if type(token) is not int or token < 0:
            raise ValueError("native draw must be a nonnegative integer token")
        if row == len(candidate_ids) - 1 or token != candidate_ids[row + 1]:
            return row, token
    raise AssertionError("unreachable: last verification row must supply a bonus")


def git_blob(data: bytes) -> str:
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()


def validate_dependency_identity(
    packages: Mapping[str, str], *, sampler_blob: str,
    flashinfer_python_sha256: str, flashinfer_cuda_sha256: str,
) -> None:
    if any(packages.get(name) != version for name, version in EXPECTED_PACKAGES.items()):
        raise ValueError("native verifier dependency versions differ from the pinned runtime")
    if (sampler_blob != SAMPLER_BLOB or flashinfer_python_sha256 != FLASHINFER_PY_SHA256
            or flashinfer_cuda_sha256 != FLASHINFER_CUDA_SHA256):
        raise ValueError("native sampler source identity differs from the pinned runtime")


@cache
def _load_dependencies() -> tuple[Any, Any]:
    torch = importlib.import_module("torch")
    sampler = importlib.import_module("sglang.srt.layers.sampler")
    flashinfer = importlib.import_module("flashinfer.sampling")
    fi_distribution = importlib.metadata.distribution("flashinfer-python")
    cuda_source = Path(str(fi_distribution.locate_file(
        "flashinfer/data/include/flashinfer/sampling.cuh"
    )))
    if sampler.__file__ is None or flashinfer.__file__ is None:
        raise ValueError("native sampler source paths are unavailable")
    validate_dependency_identity(
        {name: importlib.metadata.version(name) for name in EXPECTED_PACKAGES},
        sampler_blob=git_blob(Path(sampler.__file__).read_bytes()),
        flashinfer_python_sha256=hashlib.sha256(Path(flashinfer.__file__).read_bytes()).hexdigest(),
        flashinfer_cuda_sha256=hashlib.sha256(cuda_source.read_bytes()).hexdigest(),
    )
    if sampler.top_k_top_p_sampling_from_probs is not flashinfer.top_k_top_p_sampling_from_probs:
        raise ValueError("target sampler native binding was replaced")
    if torch.version.cuda != "13.0" or torch.cuda.device_count() != 1:
        raise ValueError("native verifier requires the pinned single-device CUDA13 runtime")
    if "H100" not in torch.cuda.get_device_name(0):
        raise ValueError("native verifier is restricted to the measured H100 platform")
    return torch, sampler


def _validate_sampling_info(info: Any, torch: Any, device: Any, vocab: int) -> None:
    for name in ("is_all_greedy", "is_any_greedy", "need_min_p_sampling",
                 "has_custom_logit_processor"):
        if getattr(info, name, None) is not False:
            raise ValueError(f"unsupported or missing sampling mode: {name}")
    for name in ("sampling_seed", "grammar_mask", "logit_bias", "acc_linear_penalties",
                 "acc_additive_penalties", "acc_scaling_penalties", "custom_logit_processor",
                 "sampling_mask_batch_indices", "sampling_support_logprobs_capture_indices"):
        if getattr(info, name, None) is not None:
            raise ValueError(f"unsupported sampling field: {name}")
    grammars = getattr(info, "grammars", None)
    if grammars is not None and any(grammar is not None for grammar in grammars):
        raise ValueError("grammar sampling is unsupported")
    penalizer = getattr(info, "penalizer_orchestrator", None)
    if penalizer is not None and getattr(penalizer, "is_required", True):
        raise ValueError("sampling penalties are unsupported")
    if getattr(info, "vocab_size", vocab) != vocab:
        raise ValueError("sampling vocabulary differs from logits")
    for name, shape, dtype in (
        ("temperatures", (1, 1), torch.float32), ("top_ks", (1,), torch.int32),
        ("top_ps", (1,), torch.float32), ("min_ps", (1,), torch.float32),
    ):
        value = getattr(info, name, None)
        if (value is None or tuple(value.shape) != shape or value.dtype != dtype
                or value.device != device or not value.is_contiguous()):
            raise ValueError(f"invalid singleton metadata: {name}")
    temperature, k, p = float(info.temperatures.item()), int(info.top_ks.item()), float(
        info.top_ps.item()
    )
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    # SamplingBatchInfo.from_schedule_batch derives greedy flags from k<=1;
    # a contradictory caller must not route tied logits through native top-k.
    if k <= 1:
        raise ValueError("top-k<=1 requires the unsupported greedy target route")
    if k > TOP_K_ALL or not math.isfinite(p) or not 0 < p <= 1:
        raise ValueError("invalid top-k/top-p parameters")
    if float(info.min_ps.item()) != 0:
        raise ValueError("min-p sampling is unsupported")
    if (getattr(info, "need_top_k_sampling", None) is not (k != TOP_K_ALL)
            or getattr(info, "need_top_p_sampling", None) is not (p < 1)):
        raise ValueError("sampling filter flags do not match the pinned request metadata")


def verify_native_chain(
    *, candidates: Any, next_token_logits: Any, sampling_info: Any,
    max_top_k: int | None = None, uniform_top_k_value: int | None = None,
    threshold_single: float = 1., threshold_acc: float = 1.,
    uniform_samples: Any = None, uniform_samples_for_final_sampling: Any = None,
    use_sparse_topk: bool = True,
) -> tuple[Any, Any]:
    """Actual patched-helper implementation; never mutates the source logits.

    max_top_k/uniform_top_k_value/use_sparse_topk are compatibility hints for
    the replaced builder, not new filtering operations. Native sampling always
    consumes the original per-request tensors. Old injectable uniforms are
    rejected, and effective threshold values are passed by the pinned shim.
    """
    if _runtime_audit is None:
        raise ValueError("configure a live native runtime auditor before verification")
    runtime = _runtime_audit()
    validate_runtime(runtime)
    if threshold_single != 1. or threshold_acc != 1.:
        raise ValueError("native equality verification requires both acceptance thresholds1")
    if uniform_samples is not None or uniform_samples_for_final_sampling is not None:
        raise ValueError("old acceptance/final uniform injection is unsupported")
    torch, sampler = _load_dependencies()
    if (candidates.ndim != 2 or candidates.shape[0] != 1 or candidates.shape[1] < 1
            or candidates.dtype not in (torch.int32, torch.int64) or not candidates.is_cuda
            or not candidates.is_contiguous()):
        raise ValueError("require one contiguous CUDA integer candidate chain")
    if (next_token_logits.ndim != 2 or next_token_logits.shape[0] != candidates.shape[1]
            or next_token_logits.shape[1] < 1 or next_token_logits.dtype != torch.float32
            or next_token_logits.device != candidates.device
            or not next_token_logits.is_contiguous()):
        raise ValueError("require contiguous float32 logits, one row per chain slot")
    vocab = int(next_token_logits.shape[1])
    _validate_sampling_info(sampling_info, torch, candidates.device, vocab)
    candidate_ids = candidates[0].tolist()
    if any(not 0 <= token < vocab for token in candidate_ids):
        raise ValueError("candidate ID outside vocabulary")
    filtered = sampling_info.need_top_k_sampling or sampling_info.need_top_p_sampling

    def draw(row_index: int) -> int:
        raw_logits = next_token_logits[row_index:row_index + 1]
        probabilities = raw_logits.clone().contiguous()
        # The target Sampler.forward uses exactly these singleton operations.
        probabilities.div_(sampling_info.temperatures)
        probabilities[:] = torch.softmax(probabilities, dim=-1)
        payload = {
            "row_index": row_index, "raw_logits": raw_logits, "probabilities": probabilities,
            "top_ks": sampling_info.top_ks, "top_ps": sampling_info.top_ps,
            "temperature": sampling_info.temperatures,
            "route": "flashinfer_joint" if filtered else "torch_unfiltered",
            "runtime": asdict(runtime),
            "rng_before": torch.cuda.get_rng_state(candidates.device) if _observer else None,
        }
        if _observer:
            _observer("row_input", payload)
        if (not torch.isfinite(raw_logits).all().item()
                or not torch.isfinite(probabilities).all().item()
                or (probabilities < 0).any().item() or probabilities.sum().item() <= 0):
            raise ValueError("invalid native logits/probabilities")
        if filtered:
            tokens, valid = sampler.top_k_top_p_sampling_from_probs(
                probabilities, sampling_info.top_ks, sampling_info.top_ps,
                indices=None, filter_apply_order="joint", deterministic=True,
                generator=None, check_nan=False, seed=None, offset=None, return_valid=True,
            )
        else:
            tokens = sampler.sampling_from_probs_torch(
                probabilities, sampling_seed=None, positions=None,
            )
            valid = None
        if _observer:
            _observer("row_result", {
                **payload, "tokens": tokens, "valid": valid,
                "validity_source": "native" if filtered else "not_exposed_by_torch_route",
                "rng_after": torch.cuda.get_rng_state(candidates.device),
            })
        if (tuple(tokens.shape) != (1,) or tokens.dtype != torch.int32
                or tokens.device != candidates.device):
            raise ValueError("invalid native token tensor")
        if filtered and (tuple(valid.shape) != (1,) or valid.dtype != torch.bool
                         or valid.device != candidates.device or not valid.item()):
            raise ValueError("native sampler reported an invalid distribution")
        token = int(tokens.item())
        if not 0 <= token < vocab:
            raise ValueError("native sampler returned an out-of-range token")
        return token

    accepted, bonus = sequential_native_chain(candidate_ids, draw)
    return (torch.tensor([accepted], dtype=torch.int32, device=candidates.device),
            torch.tensor([bonus], dtype=torch.int64, device=candidates.device))


def rewrite_native_verifier(data: bytes) -> bytes:
    if git_blob(data) != ORIGINAL_BLOB:
        raise ValueError("refusing different or already modified DFlash source")
    source = data.decode("utf-8")
    if source.count(START) != 1 or source.count(END) != 1:
        raise ValueError("expected one pinned stochastic DFlash helper")
    start = source.index(START)
    end = source.index(END, start)
    candidate = (source[:start] + NEW_FUNCTION + source[end:]).encode()
    compile(candidate, "dflash-native-verifier-candidate.py", "exec")
    if git_blob(candidate) != CANDIDATE_BLOB:
        raise ValueError("native verifier candidate differs from its declared hash")
    return candidate


def apply_dflash_native_verifier(
    evidence: Path, *, package_root: Path | None = None,
) -> dict[str, Any]:
    """Archive the exact guarded source and implementation before local patching."""
    if MODULE in sys.modules:
        raise ValueError("patch must precede importing the DFlash module")
    if package_root is None:
        spec = importlib.util.find_spec("sglang")
        if spec is None or spec.origin is None:
            raise ValueError("cannot locate installed SGLang")
        package_root = Path(spec.origin).parent
    path = package_root / RELATIVE
    original = path.read_bytes()
    candidate = rewrite_native_verifier(original)
    implementation = Path(__file__).read_bytes()
    if MODULE in sys.modules:
        raise ValueError("DFlash was imported while locating its source")
    evidence.mkdir(parents=True, exist_ok=False)
    (evidence / "original.py").write_bytes(original)
    (evidence / "candidate.py").write_bytes(candidate)
    (evidence / "implementation.py").write_bytes(implementation)
    (evidence / "change.diff").write_text("".join(difflib.unified_diff(
        original.decode().splitlines(keepends=True), candidate.decode().splitlines(keepends=True),
        fromfile="stock/" + RELATIVE, tofile="candidate/" + RELATIVE,
    )))
    record = {
        "name": "dflash-singleton-native-target-draw-equality", "experimental": True,
        "reference_commit": REFERENCE_COMMIT, "module": MODULE,
        "original_blob": git_blob(original), "patched_blob": git_blob(candidate),
        "original_sha256": hashlib.sha256(original).hexdigest(),
        "patched_sha256": hashlib.sha256(candidate).hexdigest(),
        "implementation_sha256": hashlib.sha256(implementation).hexdigest(),
        "expected_packages": EXPECTED_PACKAGES,
        "runtime_auditor_required": True, "target_decode_source_changed": False,
        "runtime_at_patch": asdict(_runtime_audit()) if _runtime_audit else None,
        "full_model_validated": False, "performance_validated": False,
        "compiled_binary_identity_verified": False,
        "stopping_validated": False, "state_validated": False,
        "scope": "native sampling parity under equal conditionals; singleton batch1/TP1",
    }
    (evidence / "patch.json").write_text(json.dumps(record, indent=2) + "\n")
    if MODULE in sys.modules or path.read_bytes() != original:
        raise ValueError("DFlash changed or was imported while archiving the patch")
    if Path(__file__).read_bytes() != implementation:
        raise ValueError("native verifier implementation changed while archiving")
    path.write_bytes(candidate)
    if path.read_bytes() != candidate:
        raise ValueError("native verifier patched file verification failed")
    importlib.invalidate_caches()
    return record

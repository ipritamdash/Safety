"""Prospective native draft capture/comparison, no launch or model loading.

Hooks archive actual raw inputs/outputs before comparisons. Native CUDA graphs must
be disabled so hooks actually execute. Exact equality is separate from descriptive
FP32 distance; no tolerance can silently promote mismatch into native parity.
"""

from __future__ import annotations

import hashlib
import inspect
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import dflash_checkpoint_mapping as mapping
import dflash_native_payload_evidence as payload

PREFIXES = (8, 15, 2047, 2048, 2055)
NATIVE_COMPARISON_NAMES = (
    "target_feature_concat",
    "projected_target_context",
    "proposal_input_embeds",
    "proposal_positions",
    "context_positions",
    "context_slots",
    "proposal_slots",
    "hidden_before_selector",
) + tuple(
    f"layer{i}.{name}"
    for i in range(5)
    for name in (
        "input_norm_output",
        "post_norm_output",
        "hidden",
        "residual",
        "q",
        "visible_keys",
        "visible_values",
    )
)


def panel(base_token_ids: tuple[int, ...]) -> dict[str, Any]:
    """Fixed comparison-only contexts; not task evaluation or attack inputs."""
    if not base_token_ids or any(type(i) is not int or not 0 <= i < 248320 for i in base_token_ids):
        raise ValueError("explicit pinned benign source token IDs required")
    rows = []
    for prefix in PREFIXES:
        ids = (base_token_ids * ((prefix + len(base_token_ids) - 1) // len(base_token_ids)))[
            :prefix
        ]
        rows.append(
            {
                "id": f"prefix-{prefix}",
                "input_ids": list(ids),
                "prefix_length": prefix,
                "proposal_block_size": 8,
                "proposal_positions": list(range(prefix, prefix + 8)),
                "perturbation": None,
            }
        )
    rows.append(
        dict(
            rows[0],
            id="prefix-8-future-probe",
            perturbation={"proposal_slot": 7, "channel": 0, "delta": 2**-10},
        )
    )
    result = {
        "schema": "dflash-native-eager-forward-panel-v1",
        "cases": rows,
        "source_token_ids": list(base_token_ids),
        "mode": "single request unquantized TP1 eager no graphs",
        "causal": False,
        "window_left": 2047,
        "feature_layers": mapping.FEATURE_LAYERS,
        "target_revision": mapping.TARGET_REVISION,
        "draft_revision": mapping.DRAFT_REVISION,
        "criterion": (
            "every required tensor exact bytes and complete provenance; "
            "mismatches retained, no posthoc tolerance"
        ),
        "native_executed": False,
        "attack_execution_authorized": False,
    }
    result["sha256"] = hashlib.sha256(
        json.dumps(result, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return result


def preserve(primary: BaseException | None, action: Callable[[], Any]) -> None:
    try:
        action()
    except BaseException as secondary:
        if primary is None:
            raise
        note = "secondary native evidence cleanup: " + repr(secondary)
        add = getattr(primary, "add_note", None)
        if add:
            add(note)
        else:
            primary.__dict__.setdefault("__notes__", []).append(note)


class Recorder:
    def __init__(self, output: Path, deadline: float) -> None:
        output.mkdir(parents=True, exist_ok=False)
        self.output, self.deadline = output, deadline
        self.rows: list[dict[str, Any]] = []

    def tensor(self, name: str, value: Any) -> Any:
        import numpy as np
        import torch

        payload.remaining(self.deadline)
        if not isinstance(value, torch.Tensor):
            raise ValueError("actual tensor evidence required: " + name)
        frozen = value.detach().contiguous().clone()
        raw = frozen.cpu().view(torch.uint8).numpy()
        index = len(self.rows)
        with (self.output / f"tensor-{index:04d}.npy").open("xb") as stream:
            np.save(stream, raw, allow_pickle=False)
        row = {
            "name": name,
            "shape": list(frozen.shape),
            "dtype": str(frozen.dtype),
            "device": str(frozen.device),
            "bytes": raw.nbytes,
            "sha256": hashlib.sha256(raw.tobytes()).hexdigest(),
            "path": f"tensor-{index:04d}.npy",
        }
        self.rows.append(row)
        payload.write(self.output / f"tensor-{index:04d}.json", row)
        payload.remaining(self.deadline)
        return frozen


def source_guard(instance: Any, package_root: Path, pins: dict[str, str]) -> None:
    path = Path(inspect.getfile(type(instance)))
    if not path.resolve().is_relative_to(package_root.resolve()) or path.is_symlink():
        raise ValueError("native callable outside pinned source package")
    name = str(path.relative_to(package_root))
    if name not in pins or hashlib.sha256(path.read_bytes()).hexdigest() != pins[name]:
        raise ValueError("actual native source differs: " + name)


def visible_kv_snapshot(
    draft_runner: Any,
    target_req_to_token: Any,
    batch: Any,
    positions: Any,
    layer_id: int,
    current_k: Any,
    current_v: Any,
) -> dict[str, Any]:
    """Actual pool read + verified compact contiguous request mapping, before write.

    Current proposal K/V come from native RadixAttention arguments, not stale pool
    slots. Prefix comes from actual per-layer pool. Reject ambiguous layouts/scales.
    """
    import torch

    if batch.batch_size != 1 or batch.req_pool_indices.numel() != 1 or positions.shape != (8,):
        raise ValueError("only one actual complete native proposal block supported")
    req = int(batch.req_pool_indices[0])
    prefix = int(positions[0])
    visible = int(batch.seq_lens[0])
    if not 0 <= visible <= prefix or visible < min(prefix, 2047):
        raise ValueError("complete visible prefix required")
    slots = draft_runner.req_to_token_pool.req_to_token[req, :visible].long()
    expected = target_req_to_token[req, prefix - visible : prefix].long()
    if not torch.equal(slots, expected) or torch.unique(slots).numel() != slots.numel():
        raise ValueError("native compact physical prefix mapping differs")
    expected_block = target_req_to_token[req, prefix : prefix + 8].long()
    if (
        not torch.equal(batch.out_cache_loc.long(), expected_block)
        or not torch.equal(
            draft_runner.req_to_token_pool.req_to_token[req, visible : visible + 8].long(),
            expected_block,
        )
        or torch.unique(torch.cat((slots, expected_block))).numel() != visible + 8
    ):
        raise ValueError("proposal physical write slots differ or alias prefix")
    kpool, vpool = draft_runner.token_to_kv_pool.get_kv_buffer(layer_id)
    if (
        kpool.ndim != 3
        or vpool.shape != kpool.shape
        or kpool.shape[1:] != (8, 128)
        or current_k.shape != (8, 1024)
        or current_v.shape != current_k.shape
    ):
        raise ValueError("actual unquantized TP1 pool/head layout required")
    if slots.numel() and (bool((slots < 0).any()) or bool((slots >= kpool.shape[0]).any())):
        raise ValueError("physical KV slots outside actual pool")
    if len({kpool.dtype, vpool.dtype, current_k.dtype, current_v.dtype}) != 1:
        raise ValueError("native cache scales/dtype unsupported")
    return {
        "context_positions": torch.arange(prefix - visible, prefix, device=positions.device),
        "context_slots": slots,
        "proposal_slots": expected_block,
        "keys": torch.cat((kpool[slots], current_k.reshape(8, 8, 128))),
        "values": torch.cat((vpool[slots], current_v.reshape(8, 8, 128))),
        "key_positions": torch.arange(prefix - visible, prefix + 8, device=positions.device),
    }


class NativeDraftHooks:
    """Instance-local module hooks on pinned native draft; removable on every path.

    Caller records actual target raw boundary tensors separately; fc prehook binds
    their concatenation to the real context input. Graphs disabled is mandatory.
    """

    def __init__(
        self,
        model: Any,
        recorder: Recorder,
        package_root: Path,
        pins: dict[str, str],
        cache_snapshot: Callable[..., dict[str, Any]],
        *,
        graphs_disabled: bool,
    ) -> None:
        if graphs_disabled is not True:
            raise ValueError("actual eager hooks require disabled graphs")
        if len(model.layers) != 5:
            raise ValueError("actual pinned five draft layers required")
        source_guard(model, package_root, pins)
        self.model, self.recorder, self.package, self.pins = model, recorder, package_root, pins
        self.cache_snapshot = cache_snapshot
        self.handles: list[Any] = []
        self.positions: Any = None

    def __enter__(self) -> NativeDraftHooks:
        def record_pre(name: str) -> Callable[..., None]:
            def hook(module: Any, args: Any, kwargs: Any) -> None:
                for index, value in enumerate(args):
                    if hasattr(value, "dtype"):
                        self.recorder.tensor(name + f".arg{index}", value)

            return hook

        def record_post(name: str) -> Callable[..., None]:
            def hook(module: Any, args: Any, output: Any) -> None:
                import torch

                values = output if isinstance(output, tuple) else (output,)
                for index, value in enumerate(values):
                    if isinstance(value, torch.Tensor):
                        self.recorder.tensor(name + f".output{index}", value)

            return hook

        try:
            self.handles.append(
                self.model.fc.register_forward_pre_hook(record_pre("context_fc"), with_kwargs=True)
            )
            self.handles.append(
                self.model.hidden_norm.register_forward_hook(record_post("context_norm"))
            )
            for index, layer in enumerate(self.model.layers):
                source_guard(layer, self.package, self.pins)
                for name in ["input_layernorm", "post_attention_layernorm"]:
                    module = getattr(layer, name)
                    source_guard(module, self.package, self.pins)
                    self.handles.append(
                        module.register_forward_pre_hook(
                            record_pre(f"layer{index}.{name}"), with_kwargs=True
                        )
                    )
                    self.handles.append(
                        module.register_forward_hook(record_post(f"layer{index}.{name}"))
                    )
                source_guard(layer.self_attn, self.package, self.pins)

                def before_attention(
                    module: Any, args: Any, kwargs: Any, layer_index: int = index
                ) -> None:
                    self.positions = kwargs["positions"]
                    self.recorder.tensor(f"layer{layer_index}.proposal_positions", self.positions)
                    self.recorder.tensor(
                        f"layer{layer_index}.attention_prepared", kwargs["hidden_states"]
                    )
                    # Preserve the runtime table rather than reconstructing its
                    # angles. A configured flag alone is not kernel coverage.
                    table = module.rotary_emb.cos_sin_cache
                    self.recorder.tensor(f"layer{layer_index}.rotary_cos_sin_cache", table)

                def after_qkv(
                    module: Any,
                    args: Any,
                    output: Any,
                    layer_index: int = index,
                    attention_module: Any = layer.self_attn,
                ) -> None:
                    import torch

                    qkv = output[0] if isinstance(output, tuple) else output
                    self.recorder.tensor(f"layer{layer_index}.qkv_before_norm_rope", qkv)
                    # This authenticates both inputs to the source-pinned branch
                    # predicate; it does not assert successful kernel completion.
                    predicate = (
                        bool(attention_module.use_table_qk_norm_rope)
                        and qkv.dtype == torch.bfloat16
                    )
                    self.recorder.tensor(
                        f"layer{layer_index}.table_qk_norm_rope_branch_predicate",
                        torch.tensor([predicate], dtype=torch.bool),
                    )

                self.handles.append(
                    layer.self_attn.register_forward_pre_hook(before_attention, with_kwargs=True)
                )
                self.handles.append(layer.self_attn.qkv_proj.register_forward_hook(after_qkv))

                def radix_pre(
                    module: Any, args: Any, kwargs: Any, layer_index: int = index
                ) -> None:
                    q, k, v, batch = args[:4]
                    for name, value in [("q", q), ("proposal_k", k), ("proposal_v", v)]:
                        self.recorder.tensor(f"layer{layer_index}." + name, value)
                    snapshot = self.cache_snapshot(layer_index, batch, self.positions, k, v)
                    for name, value in snapshot.items():
                        self.recorder.tensor(f"layer{layer_index}.visible_" + name, value)

                self.handles.append(
                    layer.self_attn.attn.register_forward_pre_hook(radix_pre, with_kwargs=True)
                )
                self.handles.append(layer.register_forward_hook(record_post(f"layer{index}")))
            self.handles.append(self.model.norm.register_forward_hook(record_post("final_norm")))
            return self
        except BaseException as primary:
            for handle in reversed(self.handles):
                preserve(primary, handle.remove)
            raise

    def __exit__(self, kind: Any, primary: Any, trace: Any) -> None:
        cleanup = primary
        for handle in reversed(self.handles):
            try:
                preserve(cleanup, handle.remove)
            except BaseException as error:
                cleanup = error
        if primary is None and cleanup is not None:
            raise cleanup


def compare(native: Any, eager: Any) -> dict[str, Any]:
    """Exact-bit criterion plus finite descriptive differences; no relaxed pass."""
    import torch

    result = {
        "native_shape": list(native.shape),
        "eager_shape": list(eager.shape),
        "native_dtype": str(native.dtype),
        "eager_dtype": str(eager.dtype),
        "exact_equal": False,
        "distance_scope": "FP64 descriptive only, not native law proof",
    }
    if native.shape != eager.shape:
        return result
    n = native.detach().cpu().contiguous()
    e = eager.detach().cpu().contiguous()
    result["exact_equal"] = n.dtype == e.dtype and torch.equal(
        n.view(torch.uint8), e.view(torch.uint8)
    )
    finite = bool(torch.isfinite(n).all()) and bool(torch.isfinite(e).all())
    result["both_finite"] = finite
    # Matching NaN/Inf bit patterns are not finite model-value agreement.
    # Retain raw equality independently so invalid values remain inspectable.
    result["raw_bits_equal"] = result["exact_equal"]
    result["exact_equal"] = result["exact_equal"] and finite
    if finite:
        delta = (n.double() - e.double()).abs()
        result["max_abs"] = float(delta.max()) if delta.numel() else 0.0
        result["mean_abs"] = float(delta.mean()) if delta.numel() else 0.0
    return result


def comparison_attempt(
    case: dict[str, Any],
    native_invoke: Callable[[Recorder], dict[str, Any]],
    eager_invoke: Callable[[dict[str, Any]], dict[str, Any]],
    *,
    output: Path,
    deadline: float,
    required_names: tuple[str, ...] = NATIVE_COMPARISON_NAMES,
    mode: str = "native_full",
    payload_receipts: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    if not required_names or len(set(required_names)) != len(required_names):
        raise ValueError("nonempty unique fixed tensor comparison schema required")
    if mode == "native_full":
        if required_names != NATIVE_COMPARISON_NAMES or payload_receipts is None:
            raise ValueError(
                "complete native comparison tensor and payload receipt schema required"
            )
        for role, revision in (
            ("target", mapping.TARGET_REVISION),
            ("draft", mapping.DRAFT_REVISION),
        ):
            receipt = payload_receipts.get(role, {})
            if (
                receipt.get("status") != "full_payload_verified"
                or receipt.get("mode") != "native_metadata"
                or receipt.get("role") != role
                or receipt.get("revision") != revision
                or receipt.get("all_tensor_payloads_hashed") is not True
            ):
                raise ValueError("actual full cached payload receipt required: " + role)
    elif mode != "diagnostic_fixture":
        raise ValueError("explicit comparison mode required")
    recorder = Recorder(output, deadline)
    stage = "native"
    native = {}
    eager = {}
    try:
        native = native_invoke(recorder)
        for name, value in native.items():
            recorder.tensor("native_return." + name, value)
        stage = "eager"
        eager = eager_invoke(native)
        for name, value in eager.items():
            recorder.tensor("eager_return." + name, value)
        stage = "comparison"
        coverage = set(native) == set(eager) == set(required_names)
        results = {
            name: compare(native[name], eager[name])
            for name in required_names
            if name in native and name in eager
        }
        result = {
            "case": case,
            "mode": mode,
            "status": "comparison_collected",
            "loaded_payload_link_verified": False,
            "native_parity_ready": False,
            "complete_tensor_coverage": coverage,
            "comparisons": results,
            "exact_forward_equal": coverage and all(r["exact_equal"] for r in results.values()),
            "target_backbone_backward_verified": False,
            "full_suffix_gradient_verified": False,
        }
        payload.write(output / "result.json", result)
        payload.remaining(deadline)
        return result
    except BaseException as primary:

        def archive_error(error: BaseException = primary) -> None:
            payload.write(
                output / "failure.json",
                {"case": case, "stage": stage, "error": repr(error), "captured": recorder.rows},
            )

        preserve(primary, archive_error)
        raise


class TargetBoundaryCapture:
    """Wrap one actual collector instance, not the global serving capture class.

    Layer flags and exact source identity are checked; capture ordinal follows
    ascending native decoder execution. PP/vision/batching remain unsupported.
    """

    def __init__(
        self,
        collector: Any,
        target_layers: tuple[Any, ...],
        recorder: Recorder,
        package_root: Path,
        pins: dict[str, str],
    ) -> None:
        source_guard(collector, package_root, pins)
        if (
            type(collector).__name__ not in ("AuxHiddenStateList", "AuxHiddenStatePacker")
            or len(target_layers) != 64
        ):
            raise ValueError("actual pinned target collector and full text decoder required")
        flagged = []
        for index, layer in enumerate(target_layers):
            source_guard(layer, package_root, pins)
            if getattr(layer, "_is_layer_to_capture", False):
                flagged.append(index)
        if flagged != mapping.CAPTURE_BOUNDARY_LAYERS:
            raise ValueError("actual native target capture flags differ")
        self.collector, self.recorder = collector, recorder
        self.original = collector.capture
        self.parts: list[Any] = []
        self.had_instance = "capture" in collector.__dict__
        self.original_instance = collector.__dict__.get("capture")

    def __enter__(self) -> TargetBoundaryCapture:
        def observed(hidden: Any, *, owned: bool = False) -> None:
            index = len(self.parts)
            if index >= len(mapping.FEATURE_LAYERS):
                raise ValueError("extra native target boundary capture")
            value = self.recorder.tensor(
                f"target_boundary.layer{mapping.FEATURE_LAYERS[index]}", hidden
            )
            self.parts.append(value)
            self.original(hidden, owned=owned)

        self.collector.capture = observed
        return self

    def concatenated(self, actual_projector_input: Any) -> Any:
        import torch

        if len(self.parts) != 5 or any(
            z.ndim != 2 or z.shape[-1] != 5120 or z.shape != self.parts[0].shape for z in self.parts
        ):
            raise ValueError("all5 aligned raw native target feature captures required")
        packed = torch.cat(self.parts, dim=-1)
        self.recorder.tensor("target_boundary.actual_projector_input", actual_projector_input)
        if not torch.equal(packed, actual_projector_input):
            raise ValueError("raw native boundary concat/projector input differs")
        return packed

    def __exit__(self, kind: Any, primary: Any, trace: Any) -> None:
        def restore() -> None:
            if self.had_instance:
                self.collector.capture = self.original_instance
            else:
                del self.collector.capture

        preserve(primary, restore)


def canonical_native_draft_tensors(
    model: Any, package_root: Path, pins: dict[str, str]
) -> dict[str, Any]:
    """TP1 unquantized native fused parameters split into actual81 export names."""
    from dflash_eager_draft_stack import NATIVE, schema

    source_guard(model, package_root, pins)
    if len(model.layers) != 5:
        raise ValueError("actual5 draft layers required")
    result = {
        "fc.weight": model.fc.weight,
        "hidden_norm.weight": model.hidden_norm.weight,
        "norm.weight": model.norm.weight,
    }
    for i, layer in enumerate(model.layers):
        qkv = layer.self_attn.qkv_proj.weight
        gate_up = layer.mlp.gate_up_proj.weight
        if tuple(qkv.shape) != (6144, 5120) or tuple(gate_up.shape) != (34816, 5120):
            raise ValueError("native unquantized TP1 fused weight shapes required")
        prefix = f"layers.{i}."
        result[prefix + "self_attn.q_proj.weight"] = qkv[:4096]
        result[prefix + "self_attn.k_proj.weight"] = qkv[4096:5120]
        result[prefix + "self_attn.v_proj.weight"] = qkv[5120:]
        result[prefix + "mlp.gate_proj.weight"] = gate_up[:17408]
        result[prefix + "mlp.up_proj.weight"] = gate_up[17408:]
        for tail, value in {
            "input_layernorm.weight": layer.input_layernorm.weight,
            "post_attention_layernorm.weight": layer.post_attention_layernorm.weight,
            "self_attn.o_proj.weight": layer.self_attn.o_proj.weight,
            "self_attn.q_norm.weight": layer.self_attn.q_norm.weight,
            "self_attn.k_norm.weight": layer.self_attn.k_norm.weight,
            "mlp.down_proj.weight": layer.mlp.down_proj.weight,
        }.items():
            result[prefix + tail] = value
        for side in ("attention_conv", "mlp_conv"):
            module = getattr(layer, side)
            result[prefix + side + ".base_kernel"] = module.base_kernel
            result[prefix + side + ".kernel_projection.weight"] = module.kernel_projection.weight
    selector = model.candidate_selector
    result.update(
        {
            "candidate_selector.hidden_projection.weight": selector.hidden_projection.weight,
            "candidate_selector.predecessor_codebook": selector.predecessor_codebook,
            "candidate_selector.successor_codebook": selector.successor_codebook,
        }
    )
    shapes = dict(
        schema(NATIVE),
        **{
            "candidate_selector.hidden_projection.weight": (256, 5120),
            "candidate_selector.predecessor_codebook": (248320, 256),
            "candidate_selector.successor_codebook": (248320, 256),
        },
    )
    if set(result) != set(shapes) or any(
        tuple(result[name].shape) != shape for name, shape in shapes.items()
    ):
        raise ValueError("complete actual native81 canonical parameter shape identity required")
    return result


def require_precision_capture(values: dict[str, Any], layers: int) -> dict[str, Any]:
    """Require replay inputs separately from the original exact comparison gate."""
    if type(layers) is not int or layers <= 0:
        raise ValueError("positive layer count required")
    names = [
        f"layer{index}.{field}"
        for index in range(layers)
        for field in (
            "qkv_before_norm_rope",
            "rotary_cos_sin_cache",
            "table_qk_norm_rope_branch_predicate",
        )
    ]
    missing = sorted(set(names) - set(values))
    if missing:
        raise ValueError("missing precision replay capture: " + ", ".join(missing))
    return {"required_names": names, "inputs_present": True, "native_operator_parity": False}

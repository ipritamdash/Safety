"""Instance-owned pinned worker/collector/KV binding, no verifier replacement.

An explicit case scope observes native target context followed by one eager draft
forward. Original calls/returns, sampling and constructors are preserved. CPU actor
mocks validate ownership only; they are not native model execution evidence.
"""

from __future__ import annotations

import functools
import hashlib
import inspect
import json
import time
from pathlib import Path
from typing import Any

import dflash_checkpoint_mapping as mapping
import dflash_native_forward_evidence as evidence


def target_layers(worker: Any) -> tuple[Any, ...]:
    """Actual Qwen3_5 multimodal text model path, no guessed config layer IDs."""
    model = worker.model_runner.model
    language = model.model
    layers = tuple(language.layers)
    if len(layers) != 64:
        raise ValueError("actual complete64 target text layers required")
    return layers


class Values(evidence.Recorder):
    """Archive through actual recorder while retaining frozen arrays for comparison."""

    def __init__(self, recorder: Any) -> None:
        self.recorder = recorder
        self.values: dict[str, Any] = {}

    def tensor(self, name: str, value: Any) -> Any:
        frozen = self.recorder.tensor(name, value)
        self.values[name] = frozen
        return frozen


def restore_attribute(owner: Any, name: str, had: bool, original: Any) -> None:
    if had:
        setattr(owner, name, original)
    else:
        delattr(owner, name)


def bound_method_guard(owner: Any, name: str, package: Path, pins: dict[str, str]) -> None:
    method = getattr(owner, name)
    if name in owner.__dict__ or getattr(method, "__self__", None) is not owner:
        raise ValueError("native method already overridden: " + name)
    function = method.__func__
    path = Path(inspect.getfile(function))
    if not path.resolve().is_relative_to(package.resolve()) and hasattr(function, "__wrapped__"):
        import torch

        reference = torch.no_grad()(lambda: None)
        reference_factory = inspect.getclosurevars(reference).nonlocals["ctx_factory"]
        closed = inspect.getclosurevars(function).nonlocals
        factory = closed.get("ctx_factory")
        if (
            function.__code__ is not reference.__code__
            or set(closed) != {"ctx_factory", "func"}
            or closed["func"] is not function.__wrapped__
            or type(getattr(factory, "__self__", None)) is not torch.no_grad
            or getattr(factory, "__func__", None) is not reference_factory.__func__
        ):
            raise ValueError("unsupported native callable decorator: " + name)
        function = closed["func"]
        if hasattr(function, "__wrapped__"):
            raise ValueError("extra native callable decorator: " + name)
        path = Path(inspect.getfile(function))
    if path.is_symlink() or not path.resolve().is_relative_to(package.resolve()):
        raise ValueError("native bound callable outside source package: " + name)
    member = str(path.relative_to(package))
    if member not in pins or hashlib.sha256(path.read_bytes()).hexdigest() != pins[member]:
        raise ValueError("native bound callable source differs: " + name)


def archive_source_package(package: Path, output: Path, deadline: float) -> dict[str, Any]:
    """Freeze whole native source inventory before actor construction, no bytecode.

    Whole package source captures transitive native imports; image digest separately
    binds binaries/dependencies. No CUDA compilation or package mutation occurs.
    """
    output.mkdir(parents=True, exist_ok=False)
    files: dict[str, Any] = {}
    for path in sorted(package.rglob("*")):
        if time.monotonic() >= deadline:
            raise TimeoutError("native source archive deadline exhausted")
        if path.is_symlink():
            raise ValueError("native package symlink unsupported: " + str(path))
        if path.is_file() and path.suffix in {".py", ".cu", ".cuh", ".cpp", ".h", ".json"}:
            name = str(path.relative_to(package))
            data = path.read_bytes()
            destination = output / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            with destination.open("xb") as stream:
                stream.write(data)
            files[name] = {"sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}
    if not files:
        raise ValueError("nonempty actual native source package required")
    return {"files": files, "source_only": True, "native_executed": False}


class WorkerCapture:
    def __init__(
        self,
        worker: Any,
        recorder: Any,
        package_root: Path,
        pins: dict[str, str],
        *,
        graphs_disabled: bool,
        case: dict[str, Any] | None = None,
    ) -> None:
        if graphs_disabled is not True:
            raise ValueError("explicit eager no-graphs worker required")
        evidence.source_guard(worker, package_root, pins)
        if any(
            getattr(getattr(runner, "server_args", None), "disable_cuda_graph", None) is not True
            for runner in (worker.model_runner, worker.draft_model_runner)
        ):
            raise ValueError("actual target/draft runner disable_cuda_graph required")
        self.worker, self.package, self.pins = worker, package_root, pins
        self.case = case
        self.record = Values(recorder)
        self.layers = target_layers(worker)
        for obj in (
            worker.draft_model_runner,
            worker.model_runner,
            worker.model_runner.model,
            worker.model_runner.model.model,
            worker.draft_model_runner.token_to_kv_pool,
            worker.draft_model,
            worker.draft_model.norm,
            worker.draft_model.hidden_norm,
        ):
            evidence.source_guard(obj, package_root, pins)
        for owner, name in (
            (worker, "_append_target_hidden_to_draft_kv_by_loc"),
            (worker.draft_model, "project_target_hidden"),
            (worker.draft_model, "forward"),
            (worker.draft_model_runner, "forward"),
            (worker.draft_model_runner.eager_runner, "load_batch"),
            (worker.draft_model_runner.eager_runner, "execute"),
        ):
            bound_method_guard(owner, name, package_root, pins)
        eager_source = package_root / "srt/model_executor/runner/eager_runner.py"
        if hashlib.sha256(eager_source.read_bytes()).hexdigest() != (
            "a04d7344319eccbeacefad3f60e559c716f412e680ed0f712645ef149238a6b5"
        ):
            raise ValueError("audited native eager batch-copy implementation differs")
        self.undos: list[Any] = []
        self.owned_attributes: list[tuple[Any, str, bool, Any, Any]] = []
        self.cleanup_receipt: dict[str, Any] | None = None
        self.collector_capture: Any = None
        self.append_active = False
        self.append_count = 0
        self.forward_count = 0
        self.complete = False
        self.model_forward_restored: bool | None = None

    def replace(self, owner: Any, name: str, value: Any) -> None:
        had, original = name in owner.__dict__, owner.__dict__.get(name)
        if not any(obj is owner and key == name for obj, key, *_ in self.owned_attributes):
            self.owned_attributes.append((owner, name, had, original, getattr(owner, name)))
        setattr(owner, name, value)
        self.undos.append(lambda: restore_attribute(owner, name, had, original))

    def __enter__(self) -> WorkerCapture:
        try:
            # Exported layer5 output is captured at flagged layer6 input in
            # the pinned Qwen3VL inherited setter; checkpoint IDs stay unchanged.
            def before_target(module: Any, args: Any, kwargs: Any) -> None:
                collector = kwargs.get("captured_last_layer_outputs")
                if collector is None:
                    raise ValueError("actual first flagged target layer lacks collector")
                if self.collector_capture is not None:
                    raise ValueError("extra target forward in fixed native capture scope")
                capture = evidence.TargetBoundaryCapture(
                    collector, self.layers, self.record, self.package, self.pins
                )
                capture.__enter__()
                self.collector_capture = capture
                self.undos.append(lambda: capture.__exit__(None, None, None))

            handle = self.layers[mapping.CAPTURE_BOUNDARY_LAYERS[0]].register_forward_pre_hook(
                before_target, with_kwargs=True
            )
            self.undos.append(handle.remove)
            append = self.worker._append_target_hidden_to_draft_kv_by_loc
            project = self.worker.draft_model.project_target_hidden
            forward = self.worker.draft_model_runner.forward

            @functools.wraps(append)
            def observe_append(*args: Any, **kwargs: Any) -> Any:
                bound = inspect.signature(append).bind(*args, **kwargs)
                values = bound.arguments
                if self.append_active or self.append_count:
                    raise ValueError("one native context append per fixed case required")
                self.append_count += 1
                for name in ("target_hidden", "cache_loc", "positions"):
                    self.record.tensor("append." + name, values[name])
                self.append_active = True
                try:
                    return append(*args, **kwargs)
                finally:
                    self.append_active = False

            @functools.wraps(project)
            def observe_project(hidden: Any, *args: Any, **kwargs: Any) -> Any:
                if not self.append_active or self.collector_capture is None:
                    raise ValueError("projector lacks actual target collector/context append")
                self.collector_capture.concatenated(hidden)
                self.record.tensor("target_feature_concat", hidden)
                returned = project(hidden, *args, **kwargs)
                self.record.tensor("projected_target_context", returned)
                return returned

            @functools.wraps(forward)
            def observe_forward(batch: Any, *args: Any, **kwargs: Any) -> Any:
                if self.forward_count or self.append_count != 1:
                    raise ValueError("one draft forward after actual context append required")
                if getattr(batch, "batch_size", None) != 1:
                    raise ValueError("only actual batch1 proposal supported")
                self.forward_count += 1
                if self.case is not None:
                    import torch

                    expected_positions = self.case["proposal_positions"]
                    if (
                        batch.positions.shape != (8,)
                        or batch.positions.tolist() != expected_positions
                        or tuple(batch.input_embeds.shape) != (8, 5120)
                    ):
                        raise ValueError("actual draft inputs differ from fixed comparison case")
                    # The only panel intervention is explicit and recorded; no selector mutation.
                    perturbation = self.case["perturbation"]
                    if perturbation is not None:
                        if perturbation != {"proposal_slot": 7, "channel": 0, "delta": 2**-10}:
                            raise ValueError("unsupported fixed panel perturbation")
                        original_embeds = batch.input_embeds
                        altered = original_embeds.detach().clone()
                        altered[7, 0] += torch.tensor(
                            2**-10, device=altered.device, dtype=altered.dtype
                        )
                        self.record.tensor("proposal_input_embeds_unperturbed", original_embeds)
                        self.replace(batch, "input_embeds", altered)
                for name in (
                    "input_embeds",
                    "positions",
                    "input_ids",
                    "req_pool_indices",
                    "seq_lens",
                    "out_cache_loc",
                ):
                    self.record.tensor("batch." + name, getattr(batch, name))
                self.record.tensor("proposal_input_embeds", batch.input_embeds)
                self.record.tensor("proposal_positions", batch.positions)

                # EagerRunner.load_batch copies the runner-level ForwardBatch.
                # Authenticate its model-entry values, then require that exact
                # model-entry object at every native attention invocation.
                import torch

                names = (
                    "input_embeds",
                    "positions",
                    "input_ids",
                    "req_pool_indices",
                    "seq_lens",
                    "out_cache_loc",
                )
                expected = {
                    name: (
                        getattr(batch, name).detach().clone()
                        if isinstance(getattr(batch, name), torch.Tensor)
                        else getattr(batch, name)
                    )
                    for name in names
                }
                model_batches: list[Any] = []

                def model_entry(module: Any, inputs: Any, keywords: Any) -> None:
                    bound = inspect.signature(module.forward).bind(*inputs, **keywords)
                    actual = bound.arguments["forward_batch"]
                    if model_batches or actual.batch_size != batch.batch_size:
                        raise ValueError("one exact native draft model-entry batch required")
                    for name in names:
                        value, reference = getattr(actual, name), expected[name]
                        self.record.tensor("model_entry.batch." + name, value)
                        if isinstance(reference, torch.Tensor):
                            if (
                                not isinstance(value, torch.Tensor)
                                or value.shape != reference.shape
                                or value.dtype != reference.dtype
                                or value.device != reference.device
                                or not torch.equal(value, reference)
                            ):
                                raise ValueError("model-entry batch value differs: " + name)
                        elif value is not reference:
                            raise ValueError("model-entry batch metadata differs: " + name)
                    if actual.forward_mode != batch.forward_mode:
                        raise ValueError("model-entry forward mode differs")
                    model_batches.append(actual)

                def cache(
                    layer: int, actual_batch: Any, positions: Any, k: Any, v: Any
                ) -> dict[str, Any]:
                    if len(model_batches) != 1 or actual_batch is not model_batches[0]:
                        raise ValueError("RadixAttention batch identity differs")
                    return evidence.visible_kv_snapshot(
                        self.worker.draft_model_runner,
                        self.worker.model_runner.req_to_token_pool.req_to_token,
                        actual_batch,
                        positions,
                        layer,
                        k,
                        v,
                    )

                # Guard every actual RadixAttention class before installing any hook.
                for layer in self.worker.draft_model.layers:
                    evidence.source_guard(layer.self_attn.attn, self.package, self.pins)
                model = self.worker.draft_model
                original_forward = model.forward
                had_forward = "forward" in model.__dict__
                instance_forward = model.__dict__.get("forward")

                @functools.wraps(original_forward)
                def observed_model_forward(*inputs: Any, **keywords: Any) -> Any:
                    model_entry(model, inputs, keywords)
                    return original_forward(*inputs, **keywords)

                # Native EagerRunner calls .forward directly, bypassing Module
                # pre-hooks. Preserve its exact dispatch/arguments and return.
                model.forward = observed_model_forward
                try:
                    with evidence.NativeDraftHooks(
                        self.worker.draft_model,
                        self.record,
                        self.package,
                        self.pins,
                        cache,
                        graphs_disabled=True,
                    ):
                        returned = forward(batch, *args, **kwargs)
                    if len(model_batches) != 1:
                        raise ValueError("native draft model-entry coverage missing")
                finally:
                    # Preserve a native failure if restoration itself fails.
                    import sys

                    primary = sys.exc_info()[1]
                    evidence.preserve(
                        primary,
                        lambda: restore_attribute(model, "forward", had_forward, instance_forward),
                    )

                    def verify_forward() -> None:
                        restored = ("forward" in model.__dict__) == had_forward and (
                            model.__dict__.get("forward") is instance_forward
                            if had_forward
                            else model.forward == original_forward
                        )
                        self.model_forward_restored = restored
                        if not restored:
                            raise RuntimeError("native model forward ownership was not restored")

                    evidence.preserve(primary, verify_forward)
                if getattr(returned, "can_run_graph", None) is not False:
                    raise ValueError("actual draft result must confirm no graph execution")
                self.complete = True
                return returned

            self.replace(self.worker, "_append_target_hidden_to_draft_kv_by_loc", observe_append)
            self.replace(self.worker.draft_model, "project_target_hidden", observe_project)
            self.replace(self.worker.draft_model_runner, "forward", observe_forward)
            return self
        except BaseException as primary:
            self.teardown(primary)
            raise

    def comparison_values(self) -> dict[str, Any]:
        if not self.complete:
            raise ValueError("actual full native forward capture incomplete")
        raw = self.record.values
        values = {name: raw[name] for name in evidence.NATIVE_COMPARISON_NAMES[:4]}
        values["hidden_before_selector"] = raw["final_norm.output0"]
        for index in range(5):
            prefix = f"layer{index}."
            for dest, source in (
                ("input_norm_output", "input_layernorm.output0"),
                ("post_norm_output", "post_attention_layernorm.output0"),
                ("hidden", "output0"),
                ("residual", "output1"),
                ("q", "q"),
                ("visible_keys", "visible_keys"),
                ("visible_values", "visible_values"),
            ):
                values[prefix + dest] = raw[prefix + source]
            for name in ("context_positions", "context_slots", "proposal_slots"):
                if index == 0:
                    values[name] = raw[prefix + "visible_" + name]
        if set(values) != set(evidence.NATIVE_COMPARISON_NAMES):
            raise ValueError("complete fixed43 native arrays required")
        return values

    def teardown(self, primary: BaseException | None) -> None:
        if self.cleanup_receipt is not None:
            if not self.cleanup_receipt["restored"]:
                evidence.preserve(
                    primary,
                    lambda: (_ for _ in ()).throw(
                        RuntimeError("previous native observer cleanup failed")
                    ),
                )
            return
        failure = primary
        errors = []
        for undo in reversed(self.undos):
            try:
                undo()
            except BaseException as error:
                errors.append(repr(error))
                if failure is None:
                    failure = error
                else:
                    note = "secondary native evidence cleanup: " + repr(error)
                    if hasattr(failure, "add_note"):
                        failure.add_note(note)
                    else:
                        failure.__dict__.setdefault("__notes__", []).append(note)
        self.undos.clear()
        attributes = []
        for owner, name, had, original, resolved in self.owned_attributes:
            verification_error = None
            try:
                restored = bool(
                    (name in owner.__dict__) == had
                    and (
                        owner.__dict__.get(name) is original
                        if had
                        else getattr(owner, name) == resolved
                    )
                )
            except BaseException as error:
                restored = False
                verification_error = repr(error)
                errors.append("ownership verification: " + verification_error)
                if failure is None:
                    failure = error
            attributes.append(
                {
                    "owner": type(owner).__name__,
                    "attribute": name,
                    "had_instance_attribute": had,
                    "restored": restored,
                    "verification_error": verification_error,
                }
            )
        restored = not errors and all(row["restored"] for row in attributes)
        restored = restored and self.model_forward_restored is not False
        self.cleanup_receipt = {
            "scope": "actual instance attribute restoration; hook removals returned",
            "attributes": attributes,
            "model_forward_restored": self.model_forward_restored,
            "cleanup_errors": errors,
            "restored": restored,
        }
        if not restored and failure is None:
            failure = RuntimeError("native observer ownership restoration failed")
        if primary is None and failure is not None:
            raise failure
        if primary is not None and not restored:
            note = "native observer ownership restoration failed: " + repr(self.cleanup_receipt)
            if hasattr(primary, "add_note"):
                primary.add_note(note)
            else:
                primary.__dict__.setdefault("__notes__", []).append(note)

    def __exit__(self, kind: Any, primary: Any, trace: Any) -> None:
        self.teardown(primary)


def closure(root: Path) -> dict[str, str]:
    """Explicit local eager/capture closure, not the entire installed SG package."""
    names = (
        "dflash_native_forward_observer",
        "dflash_native_forward_evidence",
        "dflash_native_payload_evidence",
        "dflash_checkpoint_mapping",
        "dflash_capture_alignment",
        "dflash_eager_draft_stack",
        "dflash_eager_attention",
        "dflash_decoder_composition",
        "dflash_grouped_conv_autograd",
        "dflash_offline_gradient_pieces",
        "dflash_selector_autograd_reference",
    )
    return {
        f"scripts/{name}.py": hashlib.sha256(
            (root / "scripts" / (name + ".py")).read_bytes()
        ).hexdigest()
        for name in names
    }


def save_binding_receipt(output: Path, capture: WorkerCapture) -> None:
    with output.open("x") as stream:
        json.dump(
            {
                "scope": "instance owned actual worker binding; native execution unverified",
                "append_count": capture.append_count,
                "forward_count": capture.forward_count,
                "complete": capture.complete,
                "captured_names": list(capture.record.values),
                "cleanup": capture.cleanup_receipt,
                "constructor_modified": False,
                "selector_modified": False,
                "verifier_modified": False,
            },
            stream,
            indent=2,
        )

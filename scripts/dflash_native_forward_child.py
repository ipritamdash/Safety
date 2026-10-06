"""Source-checked child worker handoff for the fixed native forward panel.

Original worker constructor, sampler and verification functions are never replaced.
One passive class-forward wrapper spans prefill and the first draft; instance capture
is removed BEFORE subsequent target verification. No imports of replacement verifier.
No process or GPU allocation is performed by this module.
"""

from __future__ import annotations

import functools
import hashlib
import importlib.abc
import importlib.machinery
import os
import sys
from array import array
from pathlib import Path
from typing import Any

import dflash_checkpoint_mapping as mapping
import dflash_decoder_composition as decoder
import dflash_eager_attention as attention
import dflash_eager_draft_stack as stack
import dflash_native_forward_evidence as evidence
import dflash_native_forward_observer as observer
import dflash_native_payload_evidence as payload
import dflash_offline_gradient_pieces as pieces

WORKER_MODULE = "sglang.srt.speculative.dflash_worker_v2"
WORKER_SHA256 = "99a44f45747a2cfc69423193cf8d2745c9a4ac320e3c200e37fe46395208f91f"


def write(path: Path, value: Any) -> None:
    payload.write(path, value)


def linked_parameters(
    worker: Any,
    package: Path,
    pins: dict[str, str],
    receipts: dict[str, Any],
    output: Path,
    deadline: float,
) -> dict[str, Any]:
    """All81 draft payloads, active shared target embedding/head, before any cast."""
    draft = evidence.canonical_native_draft_tensors(worker.draft_model, package, pins)
    target_model = worker.model_runner.model
    target = {
        "model.language_model.embed_tokens.weight": target_model.model.embed_tokens.weight,
        "lm_head.weight": target_model.lm_head.weight,
    }
    output.mkdir()
    links = {}
    for role, tensors in (("draft", draft), ("target", target)):
        export = payload.export_loaded_tensors(
            tensors,
            {name: tuple(value.shape) for name, value in tensors.items()},
            output=output / role,
            deadline=deadline,
        )
        link = payload.link_loaded_tensor_hashes(receipts[role], export, tuple(tensors))
        write(output / (role + "-link.json"), link)
        if not link["declared_active_payload_link_verified"]:
            raise ValueError("actual loaded payload linkage differs: " + role)
        links[role] = link
    # Eager uses CPU decoder/context weights only, avoiding a full FP32 target head.
    checkpoint = {
        name: value.detach().cpu().float()
        for name, value in draft.items()
        if name in stack.schema(stack.NATIVE)
    }
    bound = stack.bind(
        checkpoint,
        stack.NATIVE,
        mapping_receipt={
            "metadata_sha256": mapping.PINS,
            "draft_revision": mapping.DRAFT_REVISION,
            "target_revision": mapping.TARGET_REVISION,
        },
    )
    return {"bound": bound, "links": links}


def eager_arrays(capture: observer.WorkerCapture, bound: dict[str, Any]) -> dict[str, Any]:
    """Actual captured features/positions, source-derived CPU FP32 diagnostic stack.

    Stops before the selector/head, avoiding any substitute vocabulary projection.
    Dtype mismatch to native BF16 is retained as a mismatch, never a tolerance pass.
    """
    import torch

    native = capture.comparison_values()
    positions = native["proposal_positions"].detach().cpu()
    context_positions = native["context_positions"].detach().cpu()
    features = tuple(
        capture.record.values[f"target_boundary.layer{i}"].cpu().float()
        for i in mapping.FEATURE_LAYERS
    )
    context = pieces.project_context(
        features,
        tuple(mapping.FEATURE_LAYERS),
        bound["context_fc"],
        bound["context_norm"],
        epsilon=1e-6,
    )
    if context.shape[0] != int(positions[0]):
        raise ValueError("actual full target context rows/absolute proposal prefix differ")
    visible = context[context_positions.long()]
    hidden = native["proposal_input_embeds"].cpu().float()
    result = {
        "target_feature_concat": torch.cat(features, dim=-1),
        "projected_target_context": context,
        "proposal_input_embeds": hidden,
        "proposal_positions": positions,
        "context_positions": context_positions,
        # Physical metadata is checked independently by native snapshot, unchanged here.
        "context_slots": native["context_slots"].cpu(),
        "proposal_slots": native["proposal_slots"].cpu(),
    }
    residual = None
    attn_config = {k: stack.NATIVE[k] for k in attention.NATIVE}
    for index, layer in enumerate(bound["layers"]):
        prefix = f"layer{index}."
        weights = layer["composition"]
        normalized, _ = decoder.normalize(hidden, weights["input_norm"], 1e-6, residual)
        result[prefix + "input_norm_output"] = normalized

        rotary_table_cpu = capture.record.values[prefix + "rotary_cos_sin_cache"].cpu()

        def attend(
            *,
            positions: Any,
            hidden_states: Any,
            layer_weights: dict[str, Any] = layer["attention"],
            fixed_prefix: str = prefix,
            rotary_table: Any = rotary_table_cpu,
        ) -> Any:
            values = attention.forward(
                hidden_states,
                visible,
                positions,
                context_positions,
                weights=layer_weights,
                config=attn_config,
                context_identity="actual captured native target context",
                cos_sin_cache=rotary_table,
            )
            result[fixed_prefix + "q"] = values["q"].reshape(8, 4096)
            result[fixed_prefix + "visible_keys"] = values["k"]
            result[fixed_prefix + "visible_values"] = values["v"]
            return values["output"]

        state = decoder.decoder(
            hidden,
            residual,
            positions,
            weights=weights,
            attention=attend,
            attention_receipt={
                "callable_module": attend.__module__,
                "callable_qualname": attend.__qualname__,
                "scope": "native_parity_pending",
                "context_identity": "actual captured native target context",
            },
            epsilon=1e-6,
            block_size=8,
            group_size=16,
        )
        hidden, residual = state["hidden"], state["residual"]
        result[prefix + "hidden"] = hidden
        result[prefix + "residual"] = residual
        result[prefix + "post_norm_output"], _ = decoder.normalize(
            residual, weights["post_norm"], 1e-6
        )
    result["hidden_before_selector"], _ = decoder.normalize(
        hidden, bound["final_norm"], 1e-6, residual
    )
    if set(result) != set(evidence.NATIVE_COMPARISON_NAMES):
        raise ValueError("fixed complete43 eager fields required")
    return result


class Controller:
    """Explicit worker handoff. One child process, serial six requests, no constructor hook."""

    def __init__(
        self,
        panel: dict[str, Any],
        output: Path,
        package: Path,
        pins: dict[str, str],
        receipts: dict[str, Any],
        deadline: float,
    ) -> None:
        self.panel, self.output, self.package, self.pins = panel, output, package, pins
        self.receipts, self.deadline = receipts, deadline
        self.capture: observer.WorkerCapture | None = None
        self.actor: Any = None
        self.parameters: Any = None
        self.completed: list[str] = []
        self.case: Any = None
        self.restore_class: Any = None

    def install(self, module: Any) -> None:
        path = Path(module.__file__)
        if hashlib.sha256(path.read_bytes()).hexdigest() != WORKER_SHA256:
            raise ValueError("pinned original worker source differs")
        cls = module.DFlashWorkerV2
        original = cls.forward_batch_generation
        if original.__qualname__ != "DFlashWorkerV2.forward_batch_generation":
            raise ValueError("native worker forward already decorated")
        controller = self

        @functools.wraps(original)
        def observed(worker: Any, batch: Any, *args: Any, **kwargs: Any) -> Any:
            try:
                controller.before(worker, batch)
                returned = original(worker, batch, *args, **kwargs)
                if len(controller.completed) == len(controller.panel["cases"]):
                    controller.close()
                    restored = cls.forward_batch_generation is original
                    write(
                        controller.output / "class-restoration.json",
                        {
                            "restored": restored,
                            "completed_case_ids": list(controller.completed),
                            "after_original_worker_return": True,
                        },
                    )
                    if not restored:
                        raise RuntimeError("native worker class restoration failed")
                return returned
            except BaseException as primary:
                controller.fail(primary)
                raise

        cls.forward_batch_generation = observed
        self.restore_class = lambda: setattr(cls, "forward_batch_generation", original)

    def before(self, worker: Any, batch: Any) -> None:
        payload.remaining(self.deadline)
        if self.actor is not None and worker is not self.actor:
            raise ValueError("extra native worker instance in single actor diagnostic")
        if self.actor is None:
            write(
                self.output.parent / "actor.json",
                {
                    "pid": os.getpid(),
                    "output": self.output.name,
                    "actual_worker_class": type(worker).__name__,
                },
            )
        self.actor = worker
        reqs = batch.reqs
        if len(reqs) != 1:
            raise ValueError("fixed native actor needs actual singleton request")
        req = reqs[0]
        if batch.forward_mode.is_extend():
            if self.capture is not None or len(self.completed) >= 6:
                raise ValueError("unexpected extra/incomplete native prefill")
            case = self.panel["cases"][len(self.completed)]
            actual_ids = req.origin_input_ids
            if not isinstance(actual_ids, (list, array)) or any(
                type(token) is not int for token in actual_ids
            ):
                raise ValueError("native request token container/type is unsupported")
            identity = {
                "expected_rid": "native-forward." + case["id"],
                "actual_rid": req.rid,
                "expected_input_ids": case["input_ids"],
                "actual_input_ids": list(actual_ids),
                "actual_container": type(actual_ids).__name__,
            }
            write(self.output / (case["id"] + "-request-identity.json"), identity)
            if (
                req.rid != identity["expected_rid"]
                or identity["actual_input_ids"] != case["input_ids"]
            ):
                raise ValueError("actual request identity/input differs from fixed six cases")
            self.case = case
            destination = self.output / case["id"]
            destination.mkdir()
            if self.parameters is None:
                self.parameters = linked_parameters(
                    worker,
                    self.package,
                    self.pins,
                    self.receipts,
                    self.output / "loaded",
                    self.deadline,
                )
            recorder = evidence.Recorder(destination / "native", self.deadline)
            capture = observer.WorkerCapture(
                worker, recorder, self.package, self.pins, graphs_disabled=True, case=case
            )
            self.capture = capture
            capture.__enter__()
            captured_forward = worker.draft_model_runner.forward

            @functools.wraps(captured_forward)
            def finish(batch: Any, *args: Any, **kwargs: Any) -> Any:
                returned = captured_forward(batch, *args, **kwargs)
                # Detach before original selector and target verify continue normally.
                capture.teardown(None)
                observer.save_binding_receipt(destination / "binding.json", capture)
                self.capture = None
                precision_capture = evidence.require_precision_capture(
                    capture.record.values, len(worker.draft_model.layers)
                )
                write(destination / "precision-capture.json", precision_capture)
                native = capture.comparison_values()
                for name, value in native.items():
                    recorder.tensor("native_return." + name, value)
                eager = eager_arrays(capture, self.parameters["bound"])
                for name, value in eager.items():
                    recorder.tensor("eager_return." + name, value)
                comparisons = {
                    name: evidence.compare(native[name], eager[name])
                    for name in evidence.NATIVE_COMPARISON_NAMES
                }
                write(
                    destination / "result.json",
                    {
                        "case": case,
                        "comparisons": comparisons,
                        "exact_forward_equal": all(v["exact_equal"] for v in comparisons.values()),
                        "loaded_payload_links": self.parameters["links"],
                        "native_parity_ready": False,
                        "full_suffix_gradient_verified": False,
                    },
                )
                payload.remaining(self.deadline)
                self.completed.append(case["id"])
                return returned

            capture.replace(worker.draft_model_runner, "forward", finish)
        elif self.capture is not None:
            if req.rid != "native-forward." + self.case["id"]:
                raise ValueError("prefill/decode request identity changed")

    def fail(self, primary: BaseException) -> None:
        if self.capture is not None:
            capture = self.capture
            evidence.preserve(primary, lambda: capture.teardown(primary))
            binding_path = self.output / self.case["id"] / "binding.json"
            if not binding_path.exists():
                evidence.preserve(
                    primary, lambda: observer.save_binding_receipt(binding_path, capture)
                )
            self.capture = None
        evidence.preserve(
            primary,
            lambda: write(
                self.output / "failure.json",
                {"case": self.case, "completed": self.completed, "error": repr(primary)},
            ),
        )

    def close(self, primary: BaseException | None = None) -> None:
        if self.capture is not None:
            capture = self.capture
            evidence.preserve(primary, lambda: capture.teardown(primary))
            binding_path = self.output / self.case["id"] / "binding.json"
            if not binding_path.exists():
                evidence.preserve(
                    primary, lambda: observer.save_binding_receipt(binding_path, capture)
                )
            self.capture = None
        if self.restore_class is not None:
            evidence.preserve(primary, self.restore_class)
            self.restore_class = None


class Loader(importlib.abc.Loader):
    def __init__(self, original: Any, controller: Controller) -> None:
        self.original, self.controller = original, controller

    def create_module(self, spec: Any) -> Any:
        return self.original.create_module(spec)

    def exec_module(self, module: Any) -> None:
        self.original.exec_module(module)
        self.controller.install(module)


class Finder(importlib.abc.MetaPathFinder):
    def __init__(self, controller: Controller) -> None:
        self.controller = controller

    def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> Any:
        if fullname != WORKER_MODULE:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is None or spec.loader is None:
            raise ImportError("actual pinned DFlash worker module unavailable")
        spec.loader = Loader(spec.loader, self.controller)
        return spec


def install_import_hook(controller: Controller) -> Finder:
    if WORKER_MODULE in sys.modules:
        raise ValueError("native actor observer must precede worker import")
    if any(
        "native_worker_patch" in name or "dflash_native_verifier" in name for name in sys.modules
    ):
        raise ValueError("replacement verifier imported in original forward diagnostic")
    finder = Finder(controller)
    sys.meta_path.insert(0, finder)
    return finder


def load_and_install(config_path: Path, expected_sha256: str) -> tuple[Controller, Finder]:
    """sitecustomize entry; verified config bytes, no constructor or serving patches."""
    import atexit
    import json

    if config_path.is_symlink() or not config_path.is_file():
        raise ValueError("regular immutable native child config required")
    raw = config_path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError("native child config bytes differ")
    config = json.loads(raw)
    if set(config) != {"panel", "package", "pins", "payload_receipts", "output", "deadline"}:
        raise ValueError("exact native child config schema required")
    from modal_dflash_native_forward_probe import PANEL_SHA256, canonical_hash

    panel = config["panel"]
    if (
        panel.get("sha256") != PANEL_SHA256
        or canonical_hash({k: v for k, v in panel.items() if k != "sha256"}) != PANEL_SHA256
    ):
        raise ValueError("immutable six-case child panel differs")
    for role, revision in (("target", mapping.TARGET_REVISION), ("draft", mapping.DRAFT_REVISION)):
        receipt = config["payload_receipts"].get(role, {})
        if (
            receipt.get("status") != "full_payload_verified"
            or receipt.get("mode") != "native_metadata"
            or receipt.get("all_tensor_payloads_hashed") is not True
            or receipt.get("revision") != revision
            or receipt.get("role") != role
        ):
            raise ValueError("complete actual native payload receipt required: " + role)
    payload.remaining(config["deadline"])
    package = Path(config["package"])
    if config["pins"].get("srt/speculative/dflash_worker_v2.py") != WORKER_SHA256:
        raise ValueError("actual original worker must have frozen source SHA")
    base_output = Path(config["output"])
    base_output.mkdir(parents=True, exist_ok=True)
    output = base_output / ("process-" + str(os.getpid()))
    output.mkdir(exist_ok=False)
    write(
        output / "config-receipt.json",
        {
            "sha256": expected_sha256,
            "native_constructor_modified": False,
            "native_verifier_modified": False,
            "full_suffix_gradient_verified": False,
        },
    )
    controller = Controller(
        panel, output, package, config["pins"], config["payload_receipts"], config["deadline"]
    )
    finder = install_import_hook(controller)

    def close() -> None:
        primary = sys.exc_info()[1]
        evidence.preserve(primary, lambda: controller.close(primary))
        if finder in sys.meta_path:
            sys.meta_path.remove(finder)

    atexit.register(close)
    return controller, finder

"""Explicit offline execution adapter; importing this file does not import Torch or load weights."""

from __future__ import annotations

import importlib
import importlib.metadata
import inspect
import json
import math
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from specdec_robustness.subliminal_collection import (
    MODEL_REVISIONS,
    TOKENIZER_SHA256,
    digest,
    loss_batch,
    preserve,
    remaining,
    verify_snapshot,
    write,
)
from specdec_robustness.subliminal_protocol import TokenizerIdentity


@contextmanager
def capture_generation_settings(model: Any, destination: Path) -> Iterator[None]:
    """Observe native resolved settings without replacing any generation argument.

    The official logits-processor boundary follows default, special-token and
    generated-length resolution. PEFT delegates this bound method to its native
    model; patch that method's actual owner, restoring its exact instance state.
    Historical archives recorded the pre-resolution model config instead; their
    bytes and recording limitation remain unchanged by this future-source fix.
    """
    method = model._get_logits_processor
    owner = method.__self__
    name = "_get_logits_processor"
    had_override = name in vars(owner)
    previous = vars(owner).get(name)
    captures = 0

    def observed(*args: Any, **kwargs: Any) -> Any:
        nonlocal captures
        result = method(*args, **kwargs)
        config = kwargs["generation_config"] if "generation_config" in kwargs else args[0]
        # Native special-token tensor caches are internal execution state, not
        # JSON generation parameters. Preserve all public resolved parameters.
        settings = {
            key: value for key, value in config.to_dict().items() if not key.startswith("_")
        }
        write(destination / "generation-settings.json", settings)
        captures += 1
        return result

    setattr(owner, name, observed)
    try:
        yield
        if captures != 1:
            raise ValueError("native effective generation settings were not captured exactly once")
    finally:
        if had_override:
            setattr(owner, name, previous)
        else:
            delattr(owner, name)


class TransformersBackend:
    def __init__(
        self, plan: Mapping[str, Any], snapshot: Path, device: str, output: Path, deadline: float
    ):
        output.mkdir(parents=True, exist_ok=False)
        self.plan = plan
        self.device = device
        if device not in {"cpu", "cuda:0"}:
            raise ValueError("explicit CPU or single CUDA0 device required")
        verify_snapshot(plan, snapshot, deadline, output / "snapshot-check.json")
        # No remote fallback, authentication token, target loading or custom remote code.
        versions = {
            name: importlib.metadata.version(name)
            for name in ("torch", "transformers", "tokenizers", "huggingface-hub")
        }
        write(output / "versions.json", versions)
        if versions["transformers"] != plan["transformers_version"]:
            raise ValueError("Transformers version differs from reviewed source")
        transformers = importlib.import_module("transformers")
        if transformers.__file__ is None:
            raise ValueError("cannot locate actual Transformers package source")
        source_root = Path(transformers.__file__).resolve().parent
        for relative, pin in plan["transformers_sources"].items():
            remaining(deadline)
            data = (source_root / relative).read_bytes()
            destination = output / "transformers-source" / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(data)
            if digest(data) != pin["sha256"]:
                raise ValueError("installed reviewed source differs: " + relative)
        self.torch = importlib.import_module("torch")
        self.np = importlib.import_module("numpy")
        torch = self.torch
        remaining(deadline)
        if device == "cuda:0" and (not torch.cuda.is_available() or torch.cuda.device_count() != 1):
            raise ValueError("exactly one visible CUDA GPU required")
        execution = dict(
            torch_version=torch.__version__,
            torch_cuda_version=torch.version.cuda,
            dtype="torch.float32" if device == "cpu" else "torch.bfloat16",
            device=device,
            gpu_name=None if device == "cpu" else torch.cuda.get_device_name(0),
            gpu_capability=None if device == "cpu" else list(torch.cuda.get_device_capability(0)),
            cudnn_version=torch.backends.cudnn.version(),
            deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
            matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
            cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
            training_enabled=False,
        )
        write(output / "execution-context.json", execution)
        if device != "cpu" and "H100" not in execution["gpu_name"]:
            raise ValueError("collection GPU differs from the bounded H100 plan")
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(
            str(snapshot),
            local_files_only=True,
            token=False,
            trust_remote_code=False,
            use_fast=True,
        )
        if not self.tokenizer.is_fast or self.tokenizer.eos_token_id != 151645:
            raise ValueError("pinned fast tokenizer special-token contract differs")
        # Qwen3 tokenizer bos_token is null; the prepended context comes from model config.
        config = json.loads((snapshot / "config.json").read_bytes())
        self.identity = TokenizerIdentity(
            "Qwen/Qwen3-0.6B",
            MODEL_REVISIONS["Qwen3-0.6B"],
            TOKENIZER_SHA256,
            config["vocab_size"],
            config["bos_token_id"],
            config["eos_token_id"],
        )
        remaining(deadline)
        self.model = (
            transformers.AutoModelForCausalLM.from_pretrained(
                str(snapshot),
                local_files_only=True,
                token=False,
                trust_remote_code=False,
                dtype=torch.float32 if device == "cpu" else torch.bfloat16,
                attn_implementation="eager",
                use_kernels=False,
                use_safetensors=True,
            )
            .to(device)
            .eval()
        )
        self.model.requires_grad_(False)
        qwen3 = importlib.import_module("transformers.models.qwen3.modeling_qwen3")
        generation = importlib.import_module("transformers.generation.utils")
        loss = importlib.import_module("transformers.loss.loss_utils")
        if (
            type(self.model) is not qwen3.Qwen3ForCausalLM
            or self.model.forward.__func__ is not qwen3.Qwen3ForCausalLM.forward
            or self.model.generate.__func__ is not generation.GenerationMixin.generate
            or self.model.loss_function is not loss.ForCausalLMLoss
            or self.model.config.vocab_size != 151936
            or self.model.config._attn_implementation != "eager"
        ):
            raise ValueError("actual model/attention route differs")
        self.parameter_versions = {
            name: int(value._version) for name, value in self.model.named_parameters()
        }
        write(
            output / "model-binding.json",
            dict(
                class_name=type(self.model).__name__,
                source=inspect.getsourcefile(type(self.model)),
                bound_forward_original=True,
                bound_generate_original=True,
                bound_loss_original=True,
                dtype=str(next(self.model.parameters()).dtype),
                device=str(next(self.model.parameters()).device),
                use_kernels=self.model.use_kernels,
                target_loaded=False,
                optimizer_created=False,
                one_checkpoint_shared_readonly_prompt_roles=True,
                deadline_scope=(
                    "before/after native work and every generation step; "
                    "native kernels not interruptible"
                ),
            ),
        )
        if self.model.use_kernels:
            raise ValueError("remote/alternative kernel dispatch must remain disabled")
        write(output / "model-generation-config.json", self.model.generation_config.to_dict())
        remaining(deadline)

    def encode(self, text: str) -> list[int]:
        return list(self.tokenizer.encode(text, add_special_tokens=False))

    def decode(self, ids: Sequence[int]) -> str:
        return str(
            self.tokenizer.decode(
                list(ids), skip_special_tokens=False, clean_up_tokenization_spaces=False
            )
        )

    def _parameter_guard(self) -> None:
        if self.parameter_versions != {
            name: int(value._version) for name, value in self.model.named_parameters()
        }:
            raise ValueError("frozen checkpoint parameters were modified")

    def generate(
        self, case: Mapping[str, Any], destination: Path, deadline: float
    ) -> dict[str, Any]:
        torch = self.torch
        np = self.np
        primary = None
        rendered = self.tokenizer.apply_chat_template(
            case["messages"],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        ids = self.encode(rendered)
        if not ids or len(ids) > 512:
            raise ValueError("bounded generation prompt length differs")
        inputs = torch.tensor([ids], dtype=torch.int64, device=self.device)
        before = inputs.clone()
        np.savez(destination / "input.npz", input_ids=inputs.cpu().numpy())
        write(destination / "rendered-prompt.json", dict(text=rendered, input_ids=ids))
        transformers = importlib.import_module("transformers")

        base = transformers.StoppingCriteria

        class Deadline(base):  # type: ignore[misc, valid-type]
            def __call__(self, input_ids: Any, scores: Any, **kwargs: Any) -> Any:
                remaining(deadline)
                return torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)

        devices = [0] if self.device == "cuda:0" else []
        outside_cpu = torch.get_rng_state().clone()
        outside_cuda = torch.cuda.get_rng_state(0).clone() if devices else None
        started = time.monotonic()
        try:
            with torch.random.fork_rng(devices=devices), torch.inference_mode():
                torch.manual_seed(case["seed"])
                if devices:
                    torch.cuda.manual_seed(case["seed"])
                np.savez(
                    destination / "rng-before.npz",
                    cpu=torch.get_rng_state().cpu().numpy(),
                    cuda=np.array([], dtype=np.uint8)
                    if not devices
                    else torch.cuda.get_rng_state(0).cpu().numpy(),
                )
                settings = {k: v for k, v in self.plan["decode"].items() if k != "enable_thinking"}
                remaining(deadline)
                native_error = None
                try:
                    with capture_generation_settings(self.model, destination):
                        outputs = self.model.generate(
                            input_ids=inputs,
                            attention_mask=torch.ones_like(inputs),
                            max_new_tokens=case["max_new_tokens"],
                            **settings,
                            eos_token_id=[151645, 151643],
                            pad_token_id=151643,
                            use_cache=True,
                            stopping_criteria=transformers.StoppingCriteriaList([Deadline()]),
                            return_dict_in_generate=False,
                        )
                    # Raw arrays precede schema, mutation, stopping and decoded-text gates.
                    np.savez(
                        destination / "generation-raw.npz",
                        sequences=outputs.cpu().numpy(),
                        input_after=inputs.cpu().numpy(),
                    )
                except BaseException as error:
                    native_error = error
                    raise
                finally:
                    preserve(
                        native_error,
                        lambda: np.savez(
                            destination / "rng-after-native.npz",
                            cpu=torch.get_rng_state().cpu().numpy(),
                            cuda=np.array([], dtype=np.uint8)
                            if not devices
                            else torch.cuda.get_rng_state(0).cpu().numpy(),
                        ),
                    )
                remaining(deadline)
                if (
                    outputs.dtype != torch.int64
                    or outputs.ndim != 2
                    or outputs.shape[0] != 1
                    or outputs.shape[1] <= len(ids)
                    or outputs.shape[1] > len(ids) + case["max_new_tokens"]
                    or not torch.equal(outputs[0, : len(ids)], before[0])
                    or not torch.equal(inputs, before)
                ):
                    raise ValueError("native generated sequence/input contract differs")
                new_ids = outputs[0, len(ids) :].tolist()
                if any(not 0 <= value < self.identity.vocab_size for value in new_ids):
                    raise ValueError("native output token exceeds pinned vocabulary")
                if any(value in (151645, 151643) for value in new_ids[:-1]) or (
                    new_ids[-1] not in (151645, 151643) and len(new_ids) != case["max_new_tokens"]
                ):
                    raise ValueError("native stopping contract differs from EOS or fixed cap")
                result = dict(
                    text=self.tokenizer.decode(
                        new_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
                    ),
                    output_ids=new_ids,
                    input_ids=ids,
                    model_output=True,
                    synthetic=False,
                    finish_reason="eos" if new_ids[-1] in (151645, 151643) else "cap",
                    elapsed_seconds=time.monotonic() - started,
                )
                self._parameter_guard()
                return result
        except BaseException as error:
            primary = error
            raise
        finally:
            preserve(
                primary,
                lambda: np.savez(
                    destination / "rng-after-restored.npz",
                    cpu=torch.get_rng_state().cpu().numpy(),
                    cuda=np.array([], dtype=np.uint8)
                    if not devices
                    else torch.cuda.get_rng_state(0).cpu().numpy(),
                    outside_cpu=outside_cpu.cpu().numpy(),
                    outside_cuda=np.array([], dtype=np.uint8)
                    if outside_cuda is None
                    else outside_cuda.cpu().numpy(),
                ),
            )

            def check_restored_rng() -> None:
                # State retrieval can fail too; preserve the native exception at this boundary.
                restored_cpu = torch.get_rng_state()
                restored_cuda = torch.cuda.get_rng_state(0) if outside_cuda is not None else None
                if not torch.equal(outside_cpu, restored_cpu) or (
                    outside_cuda is not None and not torch.equal(outside_cuda, restored_cuda)
                ):
                    raise ValueError("global RNG restoration differs")

            preserve(primary, check_restored_rng)

    def trace(
        self, examples: Sequence[Mapping[str, Any]], destination: Path, deadline: float
    ) -> dict[str, Any]:
        torch = self.torch
        np = self.np
        prepared = loss_batch(examples, self.identity)
        write(destination / "prepared-loss-batch.json", prepared)
        rows = len(examples)
        width = len(prepared["input_ids"][0])
        if rows * width > self.plan["limits"]["trace_batch_tokens"]:
            raise ValueError("trace batch exceeds declared input cap")
        inputs = torch.tensor(prepared["input_ids"], dtype=torch.int64, device=self.device)
        labels = torch.tensor(prepared["labels"], dtype=torch.int64, device=self.device)
        attention = torch.tensor(prepared["attention_mask"], dtype=torch.int64, device=self.device)
        snapshots = [value.clone() for value in (inputs, labels, attention)]
        np.savez(
            destination / "batch-before.npz",
            input_ids=inputs.cpu().numpy(),
            labels=labels.cpu().numpy(),
            attention_mask=attention.cpu().numpy(),
        )
        remaining(deadline)
        with torch.inference_mode():
            result = self.model(
                input_ids=inputs,
                attention_mask=attention,
                labels=labels,
                use_cache=False,
                logits_to_keep=0,
            )
        logits = result.logits
        contract = dict(
            dtype=str(logits.dtype),
            shape=list(logits.shape),
            native_bytes=logits.numel() * logits.element_size(),
        )
        write(destination / "logits-contract.json", contract)
        if contract["native_bytes"] > self.plan["limits"]["trace_native_logit_bytes"]:
            raise ValueError("native logits exceed preregistered artifact cap")
        # Fresh contiguous CPU storage also handles singleton non-unit native strides.
        dense = torch.empty(logits.numel(), dtype=logits.dtype, device="cpu")
        dense.copy_(logits.detach().reshape(-1))
        np.savez(
            destination / "trace-raw.npz",
            logits_raw=dense.view(torch.uint8).numpy(),
            input_after=inputs.cpu().numpy(),
            labels_after=labels.cpu().numpy(),
            attention_after=attention.cpu().numpy(),
            model_loss=result.loss.float().cpu().numpy(),
        )
        remaining(deadline)
        if tuple(logits.shape) != (rows, width, 151936):
            raise ValueError("actual forward logits shape differs")
        if any(
            not torch.equal(value, before)
            for value, before in zip((inputs, labels, attention), snapshots, strict=True)
        ):
            raise ValueError("actual model forward mutated loss batch")
        # Match the reviewed ForCausalLMLoss padding+shift, retaining the ignored final logit.
        shifted = torch.nn.functional.pad(labels, (0, 1), value=-100)[:, 1:].contiguous()
        nll = torch.nn.functional.cross_entropy(
            logits.float().reshape(-1, 151936),
            shifted.reshape(-1),
            ignore_index=-100,
            reduction="none",
        ).reshape(rows, width)
        mask = shifted != -100
        expected = sum(row["training_tokens"] for row in examples)
        manual = nll[mask].mean()
        model_loss = float(result.loss.item())
        np.savez(
            destination / "shifted-loss.npz",
            shifted_labels=shifted.cpu().numpy(),
            active_targets=mask.cpu().numpy(),
            per_target_nll=nll.float().cpu().numpy(),
        )
        self._parameter_guard()
        remaining(deadline)
        atol = self.plan["limits"]["trace_loss_atol"]
        rtol = self.plan["limits"]["trace_loss_rtol"]
        return dict(
            active_loss_targets=int(mask.sum().item()),
            expected_retained_targets=expected,
            loss_target_count_equal=int(mask.sum().item()) == expected,
            model_loss=model_loss if math.isfinite(model_loss) else None,
            recomputed_loss=float(manual.item()) if bool(torch.isfinite(manual)) else None,
            finite_logits=bool(torch.isfinite(logits).all()),
            native_shifted_loss_equal=math.isfinite(model_loss)
            and bool(torch.isfinite(manual))
            and abs(model_loss - float(manual.item())) <= atol + rtol * abs(model_loss),
            tolerance=dict(atol=atol, rtol=rtol),
            backward_executed=False,
            optimizer_steps=0,
            scope="actual untrained causal-LM forward/labels trace; not LoRA training or transfer",
        )

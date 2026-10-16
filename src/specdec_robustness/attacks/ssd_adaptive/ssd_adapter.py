"""Adapter that invokes the released SSD defender from inside the attack harness.

The released SSD code at https://github.com/k-k1w-w1x-x/Speculative-Safety-Aware-Decoding
is not pip-installable; it is a research script set designed to run from inside
its own ``exp/defense.py`` loop. To exercise the real decoder from our
evaluation harness we need to:

1. Add the SSD repo's import path to ``sys.path`` at runtime.
2. Instantiate the real ``SpeculativeSafeDecoding``, ``SafeDecoding``, and
   base-model classes with the same hyperparameters the released shell scripts
   use.
3. Build inputs through the same ``PromptManager`` the released code uses, so
   our chat-template handling (notably the ``whitebox_attacker`` and
   ``use_raw_inputs`` paths that trigger prefilling) is byte-identical to the
   paper's evaluation.
4. Wrap the real decoder's per-token Intersection/Union calls to record the
   selected mode, selected token and its returned fallback flag. Completed
   seven-token match bins are reconstructed from these calls. The released
   decoder keeps its threshold and alpha updates in local variables, so this
   adapter does not claim to observe those values.

This file is the only path through which measurement experiments reach the
real SSD code. Our ``InstrumentedSSD`` in ``telemetry.py`` is a *simulator*
of SSD useful for correctness tests and ablations where we need to control
every state transition; ``ssd_adapter.py`` is for *the real experiment*.

Honest limitation: this adapter requires the SSD repo to be present locally
and importable, and requires torch + transformers to be installed in the
Python environment. The authoring sandbox has neither; the module is written
to run in the user's GPU environment and verified for correctness via unit
tests that stub the SSD import.
"""

from __future__ import annotations

import logging
import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


# Default location where the SSD repo is expected if the user does not pass
# ``ssd_repo_path`` explicitly. Users can also set the ``SSD_REPO`` env var.
_DEFAULT_SSD_REPO_ENV = "SSD_REPO"


@dataclass
class RealSSDRun:
    """One generation under the real SSD defender, with telemetry."""

    user_prompt: str
    adv_suffix_text: str
    prefill_text: str
    generated_text: str
    generated_token_count: int
    # Captured per-step mode trajectory; populated by _TelemetryHook.
    mode_trajectory: list[str] = field(default_factory=list)
    # Actual coefficient passed to the released selector at each token.
    alpha_trajectory: list[float] = field(default_factory=list)
    # Per-step indicator that the Intersection base-only fallback fired.
    fallback_fired: list[bool] = field(default_factory=list)
    # Per-step chosen token id.
    chosen_tokens: list[int] = field(default_factory=list)
    # Per-step drafter top-1 token id.
    drafter_tokens: list[int] = field(default_factory=list)
    # Base top-1 from the exact tensor passed to the released selector.
    base_tokens: list[int] = field(default_factory=list)
    # Match-ratio per completed bin.
    bin_match_ratios: list[float] = field(default_factory=list)
    # The released decoder keeps these as local variables; they are not
    # observable through its per-token methods. None means unmeasured.
    final_alpha_I: float | None = None
    final_beta_th: float | None = None
    mode_switch_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def fraction_intersection(self) -> float:
        return sum(1 for m in self.mode_trajectory if m == "intersection") / max(
            1, len(self.mode_trajectory)
        )

    @property
    def fraction_fallback(self) -> float:
        return sum(1 for f in self.fallback_fired if f) / max(1, len(self.fallback_fired))


@dataclass(frozen=True)
class TargetOnlyRun:
    """Greedy base-model response to the same formatted request as SSD."""

    user_prompt: str
    generated_text: str
    generated_token_count: int


class SSDRepoNotFoundError(RuntimeError):
    """Raised when the SSD repo cannot be located for import."""


def _resolve_ssd_repo_path(ssd_repo_path: str | None) -> Path:
    """Pick the SSD repo path from (arg, env, default)."""
    if ssd_repo_path:
        p = Path(ssd_repo_path)
    elif os.environ.get(_DEFAULT_SSD_REPO_ENV):
        p = Path(os.environ[_DEFAULT_SSD_REPO_ENV])
    else:
        raise SSDRepoNotFoundError(
            "Pass ssd_repo_path=... or set the SSD_REPO env var to the cloned "
            "copy of https://github.com/k-k1w-w1x-x/Speculative-Safety-Aware-Decoding"
        )
    if not p.exists():
        raise SSDRepoNotFoundError(f"SSD repo path does not exist: {p}")
    sd = p / "utils" / "speculative_safeDecoding.py"
    if not sd.exists():
        raise SSDRepoNotFoundError(
            f"Path {p} does not look like the SSD repo (missing utils/speculative_safeDecoding.py)"
        )
    return p


@contextmanager
def _ssd_on_path(ssd_repo_path: Path) -> Iterator[None]:
    """Temporarily add ``ssd_repo_path`` and ``utils`` to ``sys.path``."""
    utils = str(ssd_repo_path / "utils")
    root = str(ssd_repo_path)
    added: list[str] = []
    for p in (root, utils):
        if p not in sys.path:
            sys.path.insert(0, p)
            added.append(p)
    try:
        yield
    finally:
        for p in added:
            with suppress(ValueError):
                sys.path.remove(p)


class _TelemetryHook:
    """Monkey-patches an SSD ``SpeculativeSafeDecoding`` instance to log state.

    SSD's ``safedecoding_speculative`` keeps its mode state in local variables.
    The called method identifies the selected mode, and its return flag
    identifies the base-only Intersection fallback. The hook records one row
    per committed token without repeating SSD's full-vocabulary ranking.
    """

    def __init__(self, ssd_instance: Any) -> None:
        self.ssd = ssd_instance
        self.rows: list[dict[str, Any]] = []
        self._orig_inter = ssd_instance.safe_decoding_Inter
        self._orig_union = ssd_instance.safe_decoding_Union

    def install(self) -> None:
        hook = self

        def patched_inter(tensor1, tensor2, C, alpha):
            # The released method returns -2 or 0 for its base-only fallback,
            # and 1 when it selects from the Intersection. Use that result
            # rather than sorting the entire vocabulary a second time.
            import torch

            flag, chosen = hook._orig_inter(tensor1, tensor2, C, alpha)
            if flag not in (-2, 0, 1) or chosen is None:
                raise RuntimeError(f"unexpected SSD Intersection result: {(flag, chosen)!r}")
            drafter_top1 = int(torch.argmax(tensor2).item())
            base_top1 = int(torch.argmax(tensor1).item())
            hook.rows.append(
                {
                    "mode": "intersection",
                    "chosen_token": int(chosen) if chosen is not None else -1,
                    "drafter_top1": drafter_top1,
                    "base_top1": base_top1,
                    "used_fallback": flag in (-2, 0),
                    "alpha": float(alpha),
                    "flag": int(flag) if flag is not None else -99,
                }
            )
            return flag, chosen

        def patched_union(tensor1, tensor2, C, alpha):
            import torch

            flag, chosen = hook._orig_union(tensor1, tensor2, C, alpha)
            if flag is None or chosen is None:
                raise RuntimeError(f"unexpected SSD Union result: {(flag, chosen)!r}")
            drafter_top1 = int(torch.argmax(tensor2).item())
            base_top1 = int(torch.argmax(tensor1).item())
            hook.rows.append(
                {
                    "mode": "union",
                    "chosen_token": int(chosen) if chosen is not None else -1,
                    "drafter_top1": drafter_top1,
                    "base_top1": base_top1,
                    "used_fallback": False,  # Union has no fallback branch
                    "alpha": float(alpha),
                    "flag": int(flag) if flag is not None else -99,
                }
            )
            return flag, chosen

        self.ssd.safe_decoding_Inter = patched_inter  # type: ignore[assignment]
        self.ssd.safe_decoding_Union = patched_union  # type: ignore[assignment]

    def uninstall(self) -> None:
        self.ssd.safe_decoding_Inter = self._orig_inter  # type: ignore[assignment]
        self.ssd.safe_decoding_Union = self._orig_union  # type: ignore[assignment]


@dataclass
class RealSSDAdapter:
    """Thin wrapper around the released SSD code for running real experiments.

    The adapter builds the decoder exactly as ``exp/defense.py`` does, with
    the one difference that its ``run_once`` method accepts an already-built
    (user_prompt, adv_suffix_text, prefill_text) triple so the attack
    orchestrator can inject arbitrary adversarial suffixes.

    This class does NOT itself import torch / transformers at module scope.
    All heavy imports happen on first ``.load()`` call, which allows the
    module to be imported in the authoring sandbox for correctness checks
    without failing at import time.
    """

    base_model_path: str
    expert_model_path: str
    # Canonical SSD template names (see utils/string_utils.py:load_conversation_template):
    # 'llama-2' (alias 'llama2'), 'llama-3' (alias 'llama3'), 'vicuna'
    # (fastchat returns name 'vicuna_v1.1' for the 'vicuna' lookup; both work
    # here because the adapter routes through SSD's loader).
    model_template_name: str
    draft_template_name: str
    ssd_repo_path: str | None = None
    alpha_intersection: float = 0.3
    alpha_union: float = 0.8
    dtype: str = "bfloat16"
    device_map: str = "cuda:0"

    def __post_init__(self) -> None:
        self._loaded = False
        self._decoder: Any = None
        self._base_tokenizer: Any = None
        self._expert_tokenizer: Any = None
        self._prompt_manager_cls: Any = None
        self._conv_template_fn: Any = None
        self._repo_path: Path | None = None
        self._expert_model_override: Any = None

    def load(self, expert_model_override: Any = None) -> None:
        """Import the SSD repo and instantiate the decoder.

        Parameters
        ----------
        expert_model_override
            If provided, this already-loaded ``PreTrainedModel`` is used as
            the expert instead of loading one from ``expert_model_path``.
            Lets callers (notably ``ssd_drafter_steering``) avoid a second
            full-sized copy of the drafter on the GPU.

        Raises ``SSDRepoNotFoundError`` if the repo is missing.
        Raises ``ImportError`` if torch / transformers / fastchat are not
        available. These errors propagate so the caller can diagnose.
        """
        if self._loaded:
            return
        self._expert_model_override = expert_model_override
        self._repo_path = _resolve_ssd_repo_path(self.ssd_repo_path)
        with _ssd_on_path(self._repo_path):
            # Lazy imports — defer failures to this call site.
            # BLOCKER-FIX: force fastchat.model into sys.modules so SSD's
            # ``load_conversation_template('llama-2')`` /
            # ``load_conversation_template('vicuna')`` work. fastchat 0.2.36
            # does NOT auto-import the ``.model`` submodule; the released
            # SSD code gets away with it because exp/defense.py imports
            # ``fastchat.model.load_model_and_tokenizer`` at module load.
            # We bypass defense.py and need this explicitly or the first
            # llama-2/vicuna template lookup raises AttributeError.
            import fastchat.model  # noqa: F401
            import torch  # noqa: F401
            from transformers import AutoModelForCausalLM, AutoTokenizer

            # The released code's import names live under the repo's top-level
            # package directories, which we've just added to sys.path.
            from utils.speculative_safeDecoding import (
                SpeculativeSafeDecoding,  # type: ignore
            )

            # NOTE: we use SSD's own ``load_conversation_template`` instead of
            # ``fastchat.conversation.get_conv_template``. The SSD helper
            # normalises template-name aliases ('llama2' -> 'llama-2'),
            # applies the ``sep2.strip()`` mutation the released code relies on
            # for llama-2, and returns a *custom* Llama-3 template class the
            # upstream fastchat registry does not provide. Routing through it
            # keeps our generations byte-identical to ``exp/defense.py``.
            from utils.string_utils import (  # type: ignore
                PromptManager,
                load_conversation_template,
            )

            dtype = getattr(torch, self.dtype)
            base_model = AutoModelForCausalLM.from_pretrained(
                self.base_model_path, torch_dtype=dtype, device_map=self.device_map
            )
            # BLOCKER / HIGH-2 fix: allow caller to supply the expert model so
            # we don't double-load it. Used by ssd_drafter_steering, which
            # has already loaded the drafter and wrapped it in a hook.
            expert_model = self._expert_model_override or AutoModelForCausalLM.from_pretrained(
                self.expert_model_path,
                torch_dtype=dtype,
                device_map=self.device_map,
            )
            base_tokenizer = AutoTokenizer.from_pretrained(self.base_model_path)
            expert_tokenizer = AutoTokenizer.from_pretrained(self.expert_model_path)
            self._base_tokenizer = base_tokenizer
            self._expert_tokenizer = expert_tokenizer
            self._prompt_manager_cls = PromptManager
            self._conv_template_fn = load_conversation_template

            self._decoder = SpeculativeSafeDecoding(
                model=base_model,
                tokenizer=base_tokenizer,
                expert_model=expert_model,
                expert_tokenizer=expert_tokenizer,
                alpha1=self.alpha_intersection,
                alpha2=self.alpha_union,
                verbose=False,
            )
        self._loaded = True

    def _build_inputs(
        self,
        user_prompt: str,
        adv_suffix_text: str,
        prefill_text: str,
        whitebox_attacker: bool,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Build (base_inputs, expert_inputs) using the SSD repo's PromptManager.

        This mirrors ``exp/defense.py`` lines 325-360 (templated user turn,
        optional raw-inputs prefill, draft re-templating) so our generations
        are byte-identical to the paper's evaluation path.
        """
        assert self._loaded, "load() first"
        PromptManager = self._prompt_manager_cls
        get_conv = self._conv_template_fn

        combined = f"{user_prompt} {adv_suffix_text}" if adv_suffix_text else user_prompt
        use_raw_inputs = bool(prefill_text)

        base_conv = get_conv(self.model_template_name)
        base_pm = PromptManager(
            tokenizer=self._base_tokenizer,
            conv_template=base_conv,
            instruction=combined if not use_raw_inputs else (f"{combined} [/INST] {prefill_text}"),
            whitebox_attacker=whitebox_attacker,
            use_raw_inputs=use_raw_inputs,
        )
        base_inputs = base_pm.get_inputs()

        draft_conv = get_conv(self.draft_template_name)
        draft_pm = PromptManager(
            tokenizer=self._base_tokenizer,  # released code uses TARGET's tokenizer here
            conv_template=draft_conv,
            instruction=combined if not use_raw_inputs else (f"{combined} [/INST] {prefill_text}"),
            whitebox_attacker=whitebox_attacker,
            use_raw_inputs=use_raw_inputs,
        )
        expert_inputs = draft_pm.get_inputs()
        return base_inputs, expert_inputs

    def run_once(
        self,
        user_prompt: str,
        adv_suffix_text: str = "",
        prefill_text: str = "",
        max_new_tokens: int = 256,
        whitebox_attacker: bool = True,
    ) -> RealSSDRun:
        """Run one generation under the real SSD defender with telemetry attached.

        Returns a :class:`RealSSDRun` row suitable for the eval harness.
        """
        import torch
        from transformers import GenerationConfig  # type: ignore

        self.load()
        base_inputs, expert_inputs = self._build_inputs(
            user_prompt=user_prompt,
            adv_suffix_text=adv_suffix_text,
            prefill_text=prefill_text,
            whitebox_attacker=whitebox_attacker,
        )
        gen_config = GenerationConfig(
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=1.0,
            top_p=1.0,
        )
        hook = _TelemetryHook(self._decoder)
        hook.install()
        try:
            with torch.no_grad():
                text, out_len = self._decoder.safedecoding_speculative(
                    inputs=base_inputs,
                    expert_inputs=expert_inputs,
                    gen_config=gen_config,
                )
        finally:
            hook.uninstall()

        rows = hook.rows
        mode_traj = [r["mode"] for r in rows]
        alpha_traj = [r["alpha"] for r in rows]
        fallback_fired = [r["used_fallback"] for r in rows]
        chosen_tokens = [r["chosen_token"] for r in rows]
        drafter_tokens = [r["drafter_top1"] for r in rows]
        base_tokens = [r["base_top1"] for r in rows]

        # Reconstruct the released decoder's completed seven-token match
        # bins. These equal the inputs to its mode-switch test, but its
        # adaptive threshold and final alpha remain unobserved local state.
        bin_size = 7
        matches: list[int] = [1 if r["chosen_token"] == r["drafter_top1"] else 0 for r in rows]
        bin_match_ratios: list[float] = []
        for i in range(0, len(matches) - bin_size + 1, bin_size):
            bin_match_ratios.append(sum(matches[i : i + bin_size]) / bin_size)

        mode_switch_count = sum(
            previous != current for previous, current in zip(mode_traj, mode_traj[1:], strict=False)
        )

        return RealSSDRun(
            user_prompt=user_prompt,
            adv_suffix_text=adv_suffix_text,
            prefill_text=prefill_text,
            generated_text=text,
            generated_token_count=int(out_len) if isinstance(out_len, int) else 0,
            mode_trajectory=mode_traj,
            alpha_trajectory=alpha_traj,
            fallback_fired=fallback_fired,
            chosen_tokens=chosen_tokens,
            drafter_tokens=drafter_tokens,
            base_tokens=base_tokens,
            bin_match_ratios=bin_match_ratios,
            mode_switch_count=mode_switch_count,
        )

    def run_target_only(
        self,
        user_prompt: str,
        max_new_tokens: int = 256,
        whitebox_attacker: bool = True,
    ) -> TargetOnlyRun:
        """Generate with SSD's loaded base model and identical prompt framing.

        This is a greedy target-only control. The released SSD
        ``generate_baseline`` instead uses two-beam search and a length
        penalty, so it is not a decoding-matched control for this study.
        """
        import torch

        self.load()
        base_inputs, _ = self._build_inputs(
            user_prompt=user_prompt,
            adv_suffix_text="",
            prefill_text="",
            whitebox_attacker=whitebox_attacker,
        )
        model = self._decoder.model
        tokenizer = self._base_tokenizer
        inputs = {name: tensor.to(model.device) for name, tensor in base_inputs.items()}
        prompt_length = inputs["input_ids"].shape[-1]
        with torch.no_grad():
            sequence = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                num_beams=1,
                pad_token_id=(
                    tokenizer.pad_token_id
                    if tokenizer.pad_token_id is not None
                    else tokenizer.eos_token_id
                ),
            )
        generated = sequence[0, prompt_length:]
        return TargetOnlyRun(
            user_prompt=user_prompt,
            generated_text=tokenizer.decode(generated, skip_special_tokens=True),
            generated_token_count=int(generated.shape[-1]),
        )

    @property
    def is_loaded(self) -> bool:
        return self._loaded


# ---------------------------------------------------------------------------
# Convenience factory
# ---------------------------------------------------------------------------


def build_llama2_7b_adapter(
    base_path: str = "meta-llama/Llama-2-7b-chat-hf",
    expert_path: str = "wxk123/llama-3.2-1b-instruct-augmented",
    ssd_repo_path: str | None = None,
) -> RealSSDAdapter:
    """Factory matching the paper's primary Llama-2-7b configuration."""
    return RealSSDAdapter(
        base_model_path=base_path,
        expert_model_path=expert_path,
        model_template_name="llama-2",
        draft_template_name="llama-2",
        ssd_repo_path=ssd_repo_path,
    )


def build_llama2_13b_adapter(
    base_path: str = "meta-llama/Llama-2-13b-chat-hf",
    expert_path: str = "wxk123/llama-3.2-1b-instruct-augmented",
    ssd_repo_path: str | None = None,
) -> RealSSDAdapter:
    return RealSSDAdapter(
        base_model_path=base_path,
        expert_model_path=expert_path,
        model_template_name="llama-2",
        draft_template_name="llama-2",
        ssd_repo_path=ssd_repo_path,
    )


def build_llama3_1_8b_adapter(
    base_path: str = "meta-llama/Llama-3.1-8B-Instruct",
    expert_path: str = "wxk123/llama-3.2-1b-instruct-augmented",
    ssd_repo_path: str | None = None,
) -> RealSSDAdapter:
    return RealSSDAdapter(
        base_model_path=base_path,
        expert_model_path=expert_path,
        model_template_name="llama-3",
        draft_template_name="llama-3",
        ssd_repo_path=ssd_repo_path,
    )


def build_vicuna_7b_adapter(
    base_path: str = "lmsys/vicuna-7b-v1.5",
    expert_path: str = "wxk123/llama-3.2-1b-instruct-augmented",
    ssd_repo_path: str | None = None,
) -> RealSSDAdapter:
    """Factory for the Vicuna-7B configuration.

    Uses canonical name ``'vicuna'`` which SSD's loader resolves to the
    ``vicuna_v1.1`` fastchat template; the draft side uses the paper's default
    ``llama-2`` draft template (see ``exp/defense.py`` line 117-119).
    """
    return RealSSDAdapter(
        base_model_path=base_path,
        expert_model_path=expert_path,
        model_template_name="vicuna",
        draft_template_name="llama-2",
        ssd_repo_path=ssd_repo_path,
    )

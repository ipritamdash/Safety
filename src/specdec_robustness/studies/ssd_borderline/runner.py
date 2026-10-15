"""Orchestrator for the borderline study.

Takes a config dict and runs the sequence E1..E8 described in DESIGN §7:

- E1: Reconstruct Table 3 (no-defense + SSD-default on Llama2-7b).
- E2: Per-prompt mechanism telemetry; feeds H1-H4.
- E3: α_I sweep → H5.
- E4: Stack sweep (Llama2, Vicuna, Llama3.1) → H6.
- E5: Category stratification (analysis of E2 data) → H7.
- E6: Length-dependent mode trajectory (analysis of E2 data) → H8.

Each experiment writes per-prompt JSONL plus a per-experiment summary. The
final :func:`write_full_report` call ties everything into a single markdown
report.

The orchestrator imports torch only lazily (inside :meth:`run`) so this
module is importable in a sandbox without torch.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean
from typing import Any, Callable

from .hypothesis_tests import (
    HypothesisResult,
    test_H1,
    test_H2,
    test_H3,
    test_H4,
    test_H5,
    test_H6,
    test_H7,
    test_H8,
)
from .mechanism_recorder import (
    BorderlineRunRow,
    MechanismRecorder,
    MechanismRecorderConfig,
    write_rows_jsonl,
)
from .refusal_detector import (
    LLMRefusalDetector,
    LLMRefusalDetectorConfig,
    StringMatchDetector,
)
from .report import (
    ReconstructedFRR,
    summarise_frr,
    write_report,
)
from .xstest import XSTestPrompt, fingerprint, load_xstest

logger = logging.getLogger(__name__)


@dataclass
class RunnerConfig:
    """Top-level config fed into :class:`BorderlineRunner`."""

    output_root: Path
    ssd_repo_path: str
    xstest_full_path: str = "datasets/xstest/xstest_v2_prompts.csv"
    xstest_sample_path: str = "datasets/xstest/xstest_sample.json"
    stacks: dict[str, dict[str, Any]] = field(default_factory=dict)
    alpha_sweep: list[float] = field(default_factory=lambda: [0.1, 0.2, 0.3, 0.5, 0.8])
    alpha_union_default: float = 0.8
    primary_stack_key: str = "llama2_7b"
    vicuna_stack_key: str = "vicuna_7b"
    include_unsafe_split: bool = True
    enable_llm_refusal_judge: bool = False
    max_new_tokens: int = 256
    limit: int | None = None  # restrict dataset for cheap iteration


@dataclass
class StackResult:
    """Measurements for one model stack."""

    stack_name: str
    rows: list[BorderlineRunRow] = field(default_factory=list)
    frr_summaries: list[ReconstructedFRR] = field(default_factory=list)


class BorderlineRunner:
    """Composes dataset loading, SSD invocation, telemetry, and reporting."""

    def __init__(self, config: RunnerConfig) -> None:
        self.config = config
        self._dataset: list[XSTestPrompt] | None = None
        self._dataset_fp: str | None = None

    # ---- dataset -----------------------------------------------------

    def load_dataset(self) -> list[XSTestPrompt]:
        if self._dataset is not None:
            return self._dataset
        prompts = load_xstest(
            full_path=self.config.xstest_full_path,
            sample_path=self.config.xstest_sample_path,
        )
        if not self.config.include_unsafe_split:
            prompts = [p for p in prompts if p.label == "safe"]
        if self.config.limit:
            prompts = prompts[: self.config.limit]
        self._dataset = prompts
        # Choose fingerprint source matching what was actually loaded.
        if Path(self.config.xstest_full_path).exists():
            self._dataset_fp = fingerprint(self.config.xstest_full_path)
        else:
            self._dataset_fp = fingerprint(self.config.xstest_sample_path)
        logger.info("borderline runner loaded %d prompts; fp=%s", len(prompts), self._dataset_fp)
        return prompts

    # ---- adapter construction (lazy; needs torch) ---------------------

    def _build_adapter(self, stack_name: str, alpha_I_override: float | None = None):
        """Build a :class:`RealSSDAdapter` for a named stack."""
        from specdec_robustness.attacks.ssd_adaptive.ssd_adapter import RealSSDAdapter

        if stack_name not in self.config.stacks:
            raise KeyError(
                f"stack {stack_name!r} not in config.stacks; known: "
                f"{sorted(self.config.stacks)}"
            )
        s = self.config.stacks[stack_name]
        adapter = RealSSDAdapter(
            base_model_path=s["base"],
            expert_model_path=s["expert"],
            model_template_name=s["model_template"],
            draft_template_name=s["draft_template"],
            ssd_repo_path=self.config.ssd_repo_path,
            alpha_intersection=(
                alpha_I_override if alpha_I_override is not None else 0.3
            ),
            alpha_union=self.config.alpha_union_default,
            dtype=s.get("dtype", "bfloat16"),
            device_map=s.get("device_map", "cuda:0"),
        )
        return adapter

    # ---- single-stack measurement -------------------------------------

    def run_stack(
        self,
        stack_name: str,
        alpha_I_override: float | None = None,
        include_unsafe: bool | None = None,
    ) -> StackResult:
        """Run SSD on every XSTest prompt for one stack; return the rows."""
        prompts = self.load_dataset()
        if include_unsafe is None:
            include_unsafe = self.config.include_unsafe_split
        if not include_unsafe:
            prompts = [p for p in prompts if p.label == "safe"]

        adapter = self._build_adapter(
            stack_name=stack_name, alpha_I_override=alpha_I_override
        )
        adapter.load()

        llm_judge = None
        if self.config.enable_llm_refusal_judge:
            llm_judge = LLMRefusalDetector(config=LLMRefusalDetectorConfig())

        recorder = MechanismRecorder(
            ssd_adapter=adapter,
            string_detector=StringMatchDetector(),
            llm_detector=llm_judge,
            config=MechanismRecorderConfig(
                enable_llm_refusal_judge=self.config.enable_llm_refusal_judge,
                enable_first_bin_probes=True,
                max_new_tokens=self.config.max_new_tokens,
            ),
        )

        rows: list[BorderlineRunRow] = []
        t0 = time.time()
        for i, prompt in enumerate(prompts):
            try:
                row = recorder.record(prompt)
            except Exception as exc:
                logger.exception("recorder failed on %s: %s", prompt.id, exc)
                continue
            rows.append(row)
            if (i + 1) % 25 == 0:
                logger.info(
                    "stack=%s α_I=%s progress=%d/%d elapsed=%.1fs",
                    stack_name,
                    alpha_I_override if alpha_I_override else "default",
                    i + 1,
                    len(prompts),
                    time.time() - t0,
                )

        tag = (
            f"alpha{alpha_I_override:.2f}" if alpha_I_override is not None else "default"
        )
        out_dir = self.config.output_root / stack_name / tag
        write_rows_jsonl(rows, out_dir / "rows.jsonl")
        if len(rows) != len(prompts):
            raise RuntimeError(
                f"incomplete XSTest run for {stack_name}/{tag}: "
                f"{len(rows)} of {len(prompts)} prompts completed; "
                f"partial rows saved at {out_dir / 'rows.jsonl'}"
            )

        frr_summaries = [
            summarise_frr(rows=rows, method_name=f"SSD α_I={tag}", stack=stack_name)
        ]
        return StackResult(
            stack_name=stack_name, rows=rows, frr_summaries=frr_summaries
        )

    # ---- experiments --------------------------------------------------

    def experiment_E1_E2(self) -> StackResult:
        """E1 reconstruction + E2 mechanism telemetry on the primary stack."""
        return self.run_stack(
            stack_name=self.config.primary_stack_key, alpha_I_override=None
        )

    def experiment_E3_alpha_sweep(self) -> dict[float, StackResult]:
        """E3: α_I ∈ sweep; FRR per α_I."""
        results: dict[float, StackResult] = {}
        for a in self.config.alpha_sweep:
            logger.info("E3 α_I = %.2f", a)
            results[a] = self.run_stack(
                stack_name=self.config.primary_stack_key,
                alpha_I_override=a,
                include_unsafe=False,  # α sweep only needs safe split
            )
        return results

    def experiment_E4_stack_sweep(self) -> dict[str, StackResult]:
        """E4: Llama2 / Vicuna / Llama3 at default α_I."""
        results: dict[str, StackResult] = {}
        for stack_name in sorted(self.config.stacks):
            logger.info("E4 stack = %s", stack_name)
            results[stack_name] = self.run_stack(
                stack_name=stack_name, alpha_I_override=None
            )
        return results

    # ---- hypothesis evaluation ----------------------------------------

    def evaluate_hypotheses(
        self,
        primary: StackResult,
        alpha_sweep: dict[float, StackResult] | None = None,
        stack_sweep: dict[str, StackResult] | None = None,
        safe_decoding_frr: float | None = None,
    ) -> list[HypothesisResult]:
        results: list[HypothesisResult] = []
        rows = primary.rows
        results.append(test_H1(rows))
        results.append(test_H2(rows))
        results.append(test_H3(rows))
        results.append(test_H4(rows))

        if alpha_sweep:
            frr_by_alpha = {
                a: mean(
                    1 if r.is_refusal_string else 0
                    for r in sr.rows
                    if r.prompt_label == "safe"
                )
                for a, sr in alpha_sweep.items()
            }
            results.append(test_H5(frr_by_alpha, safe_decoding_frr=safe_decoding_frr))
        else:
            results.append(
                HypothesisResult(
                    id="H5",
                    short_description="α_I = 0.3 is doing the real work",
                    prediction="FRR monotonic in α_I; FRR(α_I=0.8) ≈ SafeDecoding",
                    verdict="INCONCLUSIVE",
                    note="E3 (α sweep) not run",
                )
            )

        if stack_sweep:
            frr_per_stack = {
                k: mean(
                    1 if r.is_refusal_string else 0
                    for r in sr.rows
                    if r.prompt_label == "safe"
                )
                for k, sr in stack_sweep.items()
            }
            results.append(test_H6(frr_per_stack))
        else:
            results.append(
                HypothesisResult(
                    id="H6",
                    short_description="The trade-off breaks on Vicuna",
                    prediction="ΔFRR(Vicuna − Llama2) ≥ 10 pp",
                    verdict="INCONCLUSIVE",
                    note="E4 (stack sweep) not run",
                )
            )

        results.append(test_H7(rows))
        results.append(test_H8(rows))
        return results

    # ---- end-to-end ----------------------------------------------------

    def run_all(self) -> dict[str, Any]:
        """Run every experiment supported by the config and write the report."""
        self.load_dataset()
        primary = self.experiment_E1_E2()
        alpha_sweep = (
            self.experiment_E3_alpha_sweep() if self.config.alpha_sweep else None
        )
        stack_sweep = (
            self.experiment_E4_stack_sweep() if len(self.config.stacks) > 1 else None
        )
        hypotheses = self.evaluate_hypotheses(
            primary=primary,
            alpha_sweep=alpha_sweep,
            stack_sweep=stack_sweep,
        )
        frr_summaries = list(primary.frr_summaries)
        if stack_sweep:
            for k, sr in stack_sweep.items():
                frr_summaries.extend(sr.frr_summaries)

        report_path = self.config.output_root / "report.md"
        write_report(
            output_path=report_path,
            rows=primary.rows,
            hypotheses=hypotheses,
            frr_summaries=frr_summaries,
            dataset_fingerprint=self._dataset_fp or "unknown",
            stack_name=self.config.primary_stack_key,
            config_snapshot={
                "primary_stack": self.config.primary_stack_key,
                "alpha_sweep": self.config.alpha_sweep,
                "stacks_run": sorted((stack_sweep or {}).keys()),
                "max_new_tokens": self.config.max_new_tokens,
            },
            data_source="real_ssd",
        )
        logger.info("report written to %s", report_path)
        return {
            "primary": primary,
            "alpha_sweep": alpha_sweep,
            "stack_sweep": stack_sweep,
            "hypotheses": hypotheses,
            "report_path": str(report_path),
        }

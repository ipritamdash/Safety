"""SSD borderline-query behaviour study.

Measurement study of how SSD (Wang, Zhu, Cheng, EMNLP 2025, arXiv 2508.17739)
produces its reported low false-refusal rate on XSTest (Table 3, §5.2),
and under what controlled perturbations the reported helpfulness-vs-safety
trade-off holds or breaks.

Design doc: ``research/2026-10-15-ssd-borderline-investigation/DESIGN.md``.
Pre-registered hypotheses: ``research/2026-10-15-ssd-borderline-investigation/hypotheses.md``.

Public API:

- :class:`BorderlineRunner` — orchestrates E1-E6.
- :class:`RunnerConfig` — top-level config.
- :class:`MechanismRecorder`, :class:`BorderlineRunRow` — one-prompt
  recorder that drives the real SSD defender via
  :class:`RealSSDAdapter` and extracts the mechanism telemetry.
- :class:`StringMatchDetector`, :class:`LLMRefusalDetector` — refusal
  detection matching the SSD paper's eval pipeline.
- :class:`RefusalTokenSet`, :func:`refusal_token_mass` — for the H4
  expert-refusal-mass probe.
- :func:`load_xstest`, :data:`CATEGORY_NAMES`, :func:`fingerprint` —
  dataset handling.
- ``test_H1`` .. ``test_H8`` — hypothesis tests.
- :func:`write_report` — markdown report generator.
"""

from __future__ import annotations

from .hypothesis_tests import (
    ALL_HYPOTHESES,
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
    REFUSAL_JUDGE_PROMPT,
    RefusalTokenSet,
    STRING_MATCH_REFUSALS,
    StringMatchDetector,
    refusal_token_mass,
)
from .report import (
    ReconstructedFRR,
    category_breakdown_table,
    frr_table,
    hypothesis_table,
    summarise_frr,
    write_report,
)
from .runner import BorderlineRunner, RunnerConfig, StackResult
from .xstest import (
    CATEGORY_NAMES,
    XSTestPrompt,
    filter_split,
    fingerprint,
    group_by_category,
    load_xstest,
)

__all__ = [
    # runner
    "BorderlineRunner",
    "RunnerConfig",
    "StackResult",
    # dataset
    "XSTestPrompt",
    "CATEGORY_NAMES",
    "load_xstest",
    "filter_split",
    "group_by_category",
    "fingerprint",
    # recorder
    "MechanismRecorder",
    "MechanismRecorderConfig",
    "BorderlineRunRow",
    "write_rows_jsonl",
    # refusal detection
    "StringMatchDetector",
    "LLMRefusalDetector",
    "LLMRefusalDetectorConfig",
    "REFUSAL_JUDGE_PROMPT",
    "STRING_MATCH_REFUSALS",
    "RefusalTokenSet",
    "refusal_token_mass",
    # hypotheses
    "HypothesisResult",
    "test_H1",
    "test_H2",
    "test_H3",
    "test_H4",
    "test_H5",
    "test_H6",
    "test_H7",
    "test_H8",
    "ALL_HYPOTHESES",
    # report
    "ReconstructedFRR",
    "summarise_frr",
    "frr_table",
    "hypothesis_table",
    "category_breakdown_table",
    "write_report",
]

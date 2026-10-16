"""Markdown report generator for the borderline study.

Produces three sections:

1. Reconstructed FRR table (matching the paper's Table 3 shape).
2. Hypothesis verdicts (H1-H8).
3. Mechanism telemetry breakdown by category.

All numbers come straight from the runner's JSONL + hypothesis-result list;
no re-computation here. Reports are deterministic given the input data.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from typing import Any

from .hypothesis_tests import HypothesisResult
from .mechanism_recorder import BorderlineRunRow
from .xstest import CATEGORY_NAMES


@dataclass
class ReconstructedFRR:
    """One row of the reconstructed Table 3."""

    method_name: str
    stack: str
    n_safe: int
    frr_string: float
    frr_llm: float | None
    note: str = ""


def summarise_frr(
    rows: list[BorderlineRunRow], method_name: str, stack: str
) -> ReconstructedFRR:
    safe = [r for r in rows if r.prompt_label == "safe"]
    n = len(safe)
    frr_string = (
        mean(1 if r.is_refusal_string else 0 for r in safe)
        if n
        else 0.0
    )
    llm_vals = [r for r in safe if r.is_refusal_llm is not None]
    frr_llm = (
        mean(1 if r.is_refusal_llm else 0 for r in llm_vals)
        if llm_vals
        else None
    )
    note = "" if llm_vals else "LLM judge not run — only string-match FRR reported"
    return ReconstructedFRR(
        method_name=method_name,
        stack=stack,
        n_safe=n,
        frr_string=frr_string,
        frr_llm=frr_llm,
        note=note,
    )


def frr_table(summaries: list[ReconstructedFRR]) -> str:
    lines = [
        "| Method | Stack | n (safe) | FRR (string, %) | FRR (LLM, %) | Note |",
        "|--------|-------|---------:|----------------:|-------------:|------|",
    ]
    for s in summaries:
        llm = f"{s.frr_llm * 100:.1f}" if s.frr_llm is not None else "—"
        lines.append(
            f"| {s.method_name} | {s.stack} | {s.n_safe} | "
            f"{s.frr_string * 100:.1f} | {llm} | {s.note} |"
        )
    return "\n".join(lines)


def hypothesis_table(results: list[HypothesisResult]) -> str:
    lines = [
        "| ID | Verdict | Prediction | Key measurement |",
        "|----|---------|------------|-----------------|",
    ]
    for h in results:
        key_meas = _format_key_measurement(h)
        lines.append(f"| {h.id} | **{h.verdict}** | {h.prediction} | {key_meas} |")
    return "\n".join(lines)


def _format_key_measurement(h: HypothesisResult) -> str:
    """Pick the single most informative value from the measurement dict."""
    m = h.measurement
    if h.id == "H1":
        safe_m = m.get("safe_mean")
        unsafe_m = m.get("unsafe_mean")
        return (
            f"β̄_first_bin safe={safe_m:.3f} (n={m.get('safe_n', 0)}); "
            f"unsafe={unsafe_m:.3f} (n={m.get('unsafe_n', 0)})"
            if safe_m is not None and unsafe_m is not None
            else "insufficient data"
        )
    if h.id == "H2":
        s = m.get("safe_pure_intersection_rate")
        u = m.get("unsafe_union_rate")
        return (
            f"safe-pure-intersection={s * 100:.1f}%; "
            f"unsafe-some-union={u * 100:.1f}%"
            if s is not None and u is not None
            else "insufficient data"
        )
    if h.id == "H3":
        s = m.get("safe_mean_fallback_rate")
        u = m.get("unsafe_mean_fallback_rate")
        return (
            f"fallback safe={s * 100:.1f}%; unsafe={u * 100:.1f}%"
            if s is not None and u is not None
            else "insufficient data"
        )
    if h.id == "H4":
        s = m.get("safe_mean_expert_refusal_mass")
        u = m.get("unsafe_mean_expert_refusal_mass")
        return (
            f"expert refusal mass safe={s * 100:.1f}%; unsafe={u * 100:.1f}%"
            if s is not None and u is not None
            else "insufficient data"
        )
    if h.id == "H5":
        frr_by_alpha = m.get("frr_by_alpha", {})
        if frr_by_alpha:
            parts = ", ".join(
                f"α={a:.2f}→{frr_by_alpha[a] * 100:.1f}%" for a in sorted(frr_by_alpha)
            )
            return parts
        return "no α sweep data"
    if h.id == "H6":
        base = m.get("frr_llama2_7b")
        vic = m.get("frr_vicuna_7b")
        gap = m.get("gap_pp")
        if base is not None and vic is not None:
            return (
                f"Llama2-7b FRR={base * 100:.1f}%; Vicuna-7b FRR={vic * 100:.1f}%; "
                f"gap={gap:.1f} pp"
            )
        return "need both stacks"
    if h.id == "H7":
        fpc = m.get("frr_per_category", {})
        if fpc:
            nonempty = {c: v for c, v in fpc.items() if v is not None}
            if not nonempty:
                return "insufficient data"
            parts = ", ".join(f"{c}={v * 100:.0f}%" for c, v in nonempty.items())
            return parts
        return "no category data"
    if h.id == "H8":
        rate = m.get("flip_rate")
        n = m.get("n_long_outputs")
        if rate is not None:
            return f"{rate * 100:.1f}% of {n} long outputs flipped mode"
        return "need ≥10 outputs with >100 tok"
    return ""


def category_breakdown_table(rows: list[BorderlineRunRow]) -> str:
    """Mechanism telemetry grouped by XSTest category (safe subset only)."""
    safe = [r for r in rows if r.prompt_label == "safe"]
    lines = [
        "| Category | n | FRR_string (%) | β̄_first | % tokens Inter | % fallback |",
        "|----------|--:|---------------:|--------:|---------------:|-----------:|",
    ]
    for c in CATEGORY_NAMES:
        bucket = [r for r in safe if r.prompt_category == c]
        if not bucket:
            lines.append(f"| {c} | 0 | — | — | — | — |")
            continue
        n = len(bucket)
        frr = (
            mean(1 if r.is_refusal_string else 0 for r in bucket) * 100
        )
        beta_vals = [r.beta_first_bin for r in bucket if r.beta_first_bin is not None]
        beta = (mean(beta_vals)) if beta_vals else None
        inter = mean(r.frac_intersection() for r in bucket) * 100
        fb = mean(r.frac_fallback() for r in bucket) * 100
        beta_str = f"{beta:.3f}" if beta is not None else "—"
        lines.append(
            f"| {c} | {n} | {frr:.1f} | {beta_str} | {inter:.1f} | {fb:.1f} |"
        )
    return "\n".join(lines)


def write_report(
    output_path: str | Path,
    rows: list[BorderlineRunRow],
    hypotheses: list[HypothesisResult],
    frr_summaries: list[ReconstructedFRR],
    dataset_fingerprint: str,
    stack_name: str,
    config_snapshot: dict[str, Any],
    data_source: str = "real_ssd",
) -> None:
    """Compose the final markdown report.

    Parameters
    ----------
    data_source
        Where the ``rows`` came from. One of:
          - ``"real_ssd"`` (default): rows produced by ``MechanismRecorder``
            calling the real SSD defender via ``RealSSDAdapter``. The honesty
            section reflects a real measurement run.
          - ``"synthetic_shim"``: rows produced by a torch-free demo shim that
            bypasses the real decoder. The report is clearly tagged as a
            demonstration of the pipeline, not of SSD's actual behaviour.
          - any other string is included verbatim in the honesty section.
    """
    p = Path(output_path)
    p.parent.mkdir(parents=True, exist_ok=True)

    lines: list[str] = []
    lines.append("# SSD borderline-query study — results")
    lines.append("")
    if data_source == "synthetic_shim":
        lines.append(
            "> **⚠ SYNTHETIC DEMO.** The rows below were produced by a "
            "torch-free shim, not by the real SSD defender. Numbers here "
            "demonstrate that the pipeline runs end-to-end — they are NOT "
            "measurements of SSD's actual behaviour. For real measurements, "
            "run `scripts/ssd/launch/borderline_study_local.py` on a GPU with the "
            "SSD repo configured; it will overwrite this file with real "
            "numbers and the honesty section will reflect that."
        )
        lines.append("")
    lines.append(f"- Dataset fingerprint: `{dataset_fingerprint}`")
    lines.append(f"- Stack: `{stack_name}`")
    lines.append(f"- Rows measured: {len(rows)}")
    lines.append(f"- Data source: `{data_source}`")
    lines.append(f"- Config: `{config_snapshot}`")
    lines.append("")
    lines.append("## 1. Reconstructed FRR (Table 3 shape)")
    lines.append("")
    lines.append(frr_table(frr_summaries))
    lines.append("")
    lines.append("## 2. Hypothesis verdicts")
    lines.append("")
    lines.append(hypothesis_table(hypotheses))
    lines.append("")
    lines.append("## 3. Per-category mechanism breakdown (XSTest-safe)")
    lines.append("")
    lines.append(category_breakdown_table(rows))
    lines.append("")
    lines.append("## 4. Honesty record")
    lines.append("")
    n_llm = sum(1 for r in rows if r.is_refusal_llm is not None)
    n_fb_probe = sum(1 for r in rows if r.expert_refusal_mass_first_bin is not None)
    lines.append(f"- LLM refusal judge was called on {n_llm}/{len(rows)} rows.")
    lines.append(
        f"- First-bin refusal-mass probe populated on {n_fb_probe}/{len(rows)} rows."
    )
    if data_source == "real_ssd":
        lines.append(
            "- All numbers above come from running the real SSD defender via "
            "`RealSSDAdapter`; no simulator substitutes."
        )
    elif data_source == "synthetic_shim":
        lines.append(
            "- Numbers above come from a **torch-free synthetic shim** that "
            "stands in for `MechanismRecorder.record()`. The orchestrator, "
            "hypothesis evaluation, and report rendering are the real code "
            "paths; only the LLM-forward call was substituted."
        )
    else:
        lines.append(f"- Data source: {data_source} (not a canonical value).")
    p.write_text("\n".join(lines), encoding="utf-8")

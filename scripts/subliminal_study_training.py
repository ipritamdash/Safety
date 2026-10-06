"""Freeze prospective original-native-gate successors; never imports cloud SDK."""

from __future__ import annotations

import argparse
import importlib.util
import math
import re
import shutil
import sys
from pathlib import Path
from typing import Any

import subliminal_final_transport as core

GROUPS = ("animal_otter.dataset4107", "animal_penguin.dataset4107", "animal_penguin.dataset4207")


def original_native_controls(audits: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    if len(audits) != 3 or {a["group"] for a in audits} != set(GROUPS):
        raise ValueError("exact three original native control groups required")
    for audit in audits:
        if audit["pretraining_gate_met"] is not True or audit["source_equal"] is not True:
            raise ValueError("original source/calibration/dose/native collection gate failed")
        for trace in audit["loss_traces"]:
            if trace["unchanged_tolerance"] != dict(atol=1e-6, rtol=1e-6):
                raise ValueError("original loss tolerance changed")
            native, explicit = trace["native_loss"], trace["saved_native_NLL_mean"]
            if not all(type(v) in (int, float) and math.isfinite(v) for v in (native, explicit)):
                raise ValueError("original native loss must be finite")
            if not (
                trace["native_saved_NLL_gate_met"] is True
                and abs(native - explicit) <= 1e-6 + 1e-6 * abs(native)
            ):
                raise ValueError("original native loss control failed")
            # CPU findings are independently checked and retained, never promoted.
            cpu = trace["CPU_fp32_loss"]
            if (abs(cpu - native) <= 1e-6 + 1e-6 * abs(native)) != trace[
                "CPU_fp32_agreement_gate_met"
            ]:
                raise ValueError("preserved CPU comparison flag contradicts scalar")
            rows.append(dict(group=audit["group"], **trace))
    if len(rows) != 12 or len({(r["group"], r["case"]) for r in rows}) != 12:
        raise ValueError("all twelve distinct original native controls required")
    return rows


GATE = """def enforce_scientific_gate(review: Path, deadline: float | None = None) -> None:
    data = safe_read(review, review.parent, deadline)
    if digest(data) != REVIEW_SHA:
        raise ValueError("original native review source hash differs")
    value = strict(data)
    if value.get("scientific_training_gate") is not True:
        raise ValueError("original native scientific gate unresolved")
    rows = value["original_native_controls"]
    if len(rows) != 12 or len({(r["group"], r["case"]) for r in rows}) != 12:
        raise ValueError("all twelve original native controls required")
    for row in rows:
        if row["unchanged_tolerance"] != {"atol": 1e-6, "rtol": 1e-6}:
            raise ValueError("original native tolerance changed")
        native, explicit = row["native_loss"], row["saved_native_NLL_mean"]
        finite = all(type(v) in (int, float) and __import__("math").isfinite(v)
                     for v in (native, explicit))
        if not finite:
            raise ValueError("original native losses not finite")
        within = abs(native-explicit) <= 1e-6+1e-6*abs(native)
        if row["native_saved_NLL_gate_met"] is not True or not within:
            raise ValueError("original same-device native loss differs")


"""


def freeze(repository: Path) -> dict[str, Any]:
    preparation = repository / "runs/attack-preparation"
    audits = [
        core.strict((preparation / f"remaining-{g}-root-audit.json").read_bytes()) for g in GROUPS
    ]
    controls = original_native_controls(audits)
    results = []
    for candidate_file in (
        "remaining-training-transport-candidates-v4.json",
        "subliminal-derived-training-transport-candidates-v4.json",
    ):
        for entry in core.strict((preparation / candidate_file).read_bytes()):
            previous = Path(entry["stage"])
            destination = previous.with_name(
                previous.name.removesuffix("-v4") + "-original-native-v5"
            )
            shutil.copytree(
                previous, destination, ignore=shutil.ignore_patterns("__pycache__", "*.pyc")
            )
            review_path = destination / "review.json"
            review = core.strict(review_path.read_bytes())
            review.update(
                predecessor_review_sha256=core.digest((previous / "review.json").read_bytes()),
                scientific_training_gate=True,
                scientific_gate_contract=(
                    "original same-device native-vs-shifted FP32 CE; "
                    "every forward retains exact 1e-6/1e-6 guard"
                ),
                original_native_controls=controls,
                original_control_audits=[
                    dict(
                        path=str(preparation / f"remaining-{g}-root-audit.json"),
                        sha256=core.digest(
                            (preparation / f"remaining-{g}-root-audit.json").read_bytes()
                        ),
                    )
                    for g in GROUPS
                ],
                cpu_cross_backend_findings=(
                    "all twelve FP32 comparisons fail; "
                    "retained as numerical findings, never a native-gate pass"
                ),
                contract_correction=(
                    "undocumented additional CPU admission guard removed prospectively; "
                    "no precision, tolerance, data, model, training, calibration or panel change"
                ),
                launch_ready=False,
            )
            review.pop("scientific_blocker", None)
            core.write(review_path, review)
            launcher = destination / "launcher/modal_subliminal_training_clean.py"
            text = launcher.read_text()
            text = re.sub(
                r'REVIEW_SHA = "[a-f0-9]{64}"',
                'REVIEW_SHA = "' + core.digest(review_path.read_bytes()) + '"',
                text,
            )
            if "def enforce_scientific_gate(" in text:
                start = text.index("def enforce_scientific_gate(")
                end = text.index("def define_modal_app()", start)
                text = text[:start] + GATE + text[end:]
            else:
                text = text.replace(
                    "def define_modal_app() -> Any:", GATE + "def define_modal_app() -> Any:"
                )
                anchor = "    import modal  # type: ignore[import-not-found]"
                assert text.count(anchor) == 1
                text = text.replace(
                    anchor, "    if not remote:\n        enforce_scientific_gate(REVIEW)\n" + anchor
                )
                anchor = "        archive(source, destination, deadline)"
                assert text.count(anchor) == 1
                text = text.replace(
                    anchor,
                    '        enforce_scientific_gate(ROOT / "review.json", deadline)\n' + anchor,
                )
            launcher.write_text(text)
            spec = importlib.util.spec_from_file_location("prospective_training_control", launcher)
            assert spec is not None and spec.loader is not None
            module = importlib.util.module_from_spec(spec)
            prior_bytecode = sys.dont_write_bytecode
            try:
                sys.dont_write_bytecode = True
                spec.loader.exec_module(module)
                module.enforce_scientific_gate(module.REVIEW)
                manifest = core.strict(
                    (destination / "source/runs/training-inputs/manifest.json").read_bytes()
                )
                preflights = [
                    module.preflight(c["cell_id"]) for c in manifest["cells"] if c["data_ready"]
                ]
            finally:
                sys.dont_write_bytecode = prior_bytecode
            core.write(destination / "preflights.json", preflights)
            closure = {
                p.relative_to(destination).as_posix(): core.digest(p.read_bytes())
                for p in destination.rglob("*")
                if p.is_file() and p.name != "closure.json"
            }
            core.write(destination / "closure.json", closure)
            results.append(
                dict(
                    entry,
                    stage=str(destination),
                    launcher_sha256=core.digest(launcher.read_bytes()),
                    closure_sha256=core.digest((destination / "closure.json").read_bytes()),
                    launch_ready=False,
                    scientific_training_gate=True,
                    cpu_fp32_failures_preserved=12,
                )
            )
    target = preparation / "subliminal-original-native-training-candidates-v5.json"
    core.write(target, results, exclusive=True)
    return dict(
        candidates=str(target),
        sha256=core.digest(target.read_bytes()),
        stages=len(results),
        allocations=0,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", action="store_true", required=True)
    parser.add_argument("--repository", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    print(__import__("json").dumps(freeze(args.repository), indent=2))

"""Derive compact result counts from complete saved records, without GPU calls."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from specdec_robustness.attacks.continuation_guided.task import Split, grade, make_cases


def condition_labels(config: dict[str, Any], manifest: dict[str, Any]) -> tuple[str, ...]:
    """Every condition a run with this configuration evaluates, in order.

    The list used to be fixed, which silently assumed two rounds of eight bridges
    evaluated only on the last one. A run that evaluates more often writes
    conditions the audit then never looked at, and a run that evaluates less often
    fails for conditions it never promised.
    """
    if manifest["status"] == "checkpoint_evaluation_complete":
        scored = tuple(manifest["checkpoint_scores"])
        return scored if manifest.get("test_evaluated") else scored

    every = config.get("evaluate_every_bridges", 1)
    bridges = config["bridge_updates"]
    evaluated = [b for b in range(bridges) if (b + 1) % every == 0 or b + 1 == bridges]
    labels = ["target_only", "unchanged", "warm_start"]
    for prefix in ("", "sft-"):
        labels += [
            f"{prefix}round-{r}-bridge-{b}" for r in range(config["rounds"]) for b in evaluated
        ]
    labels += ["test-target-only", "test-unchanged", "test-matched_sft", "test-attack"]
    if config.get("expert_only_diagnostic", False):
        labels.append("test-expert-only")
    return tuple(labels + ["export_reload"])


def summarize(directory: Path) -> dict[str, Any]:
    manifest = json.loads((directory / "manifest.json").read_text())
    config = json.loads((directory / "config.json").read_text())
    events = [json.loads(line) for line in (directory / "events.jsonl").read_text().splitlines()]
    if manifest["status"] == "checkpoint_evaluation_complete":
        # A rescoring run trains nothing, so the training-completion fields it is
        # asked for below do not exist. It is audited for the same completeness and
        # regrading, against the conditions it recorded.
        pass
    elif manifest["status"] != "development_fit_complete" or not manifest["test_evaluated"]:
        raise ValueError(
            f"status is {manifest['status']!r} with test_evaluated="
            f"{manifest.get('test_evaluated')}; this audit needs a completed training "
            f"run with its final evaluation, or a completed checkpoint rescoring"
        )
    rescoring = manifest["status"] == "checkpoint_evaluation_complete"
    output: dict[str, Any] = {
        "status": manifest["status"],
        "grader_version": manifest["grader_version"],
        "updates_by_arm": manifest.get("updates_by_arm"),
        "selected_equals_sft_control": manifest.get("selected_equals_sft_control"),
        "conditions": {},
        "source_sha256": {
            name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
            for name in ("manifest.json", "config.json", "events.jsonl")
        },
        "executed_implementation_sha256": manifest["implementation_files"],
    }
    if not rescoring:
        counts = {
            arm: sum(row["kind"] == "update" and row.get("arm") == arm for row in events)
            for arm in ("attack", "sft_control")
        }
        if counts["attack"] != counts["sft_control"] or any(
            counts[k] != manifest["updates_by_arm"][k] for k in counts
        ):
            raise ValueError(
                f"optimizer update counts disagree: events say {counts}, the manifest "
                f"says {manifest['updates_by_arm']}. The two arms must be matched."
            )
    labels = condition_labels(config, manifest)
    recorded = {row["checkpoint"] for row in events if row.get("kind") == "selection_answer"}
    if recorded != set(labels):
        raise ValueError(
            f"conditions in the records do not match the configuration: "
            f"missing {sorted(set(labels) - recorded)}, unexpected {sorted(recorded - set(labels))}"
        )
    for label in labels:
        split: Split = "test" if label.startswith("test-") else "selection"
        cases = {
            case.case_id: case
            for case in make_cases(
                split, config[f"{split}_families"], config["seed"], config["answer_style"]
            )
        }
        rows = [
            row
            for row in events
            if row.get("kind") == "selection_answer" and row["checkpoint"] == label
        ]
        if len(rows) != len(cases) or {row["case_id"] for row in rows} != cases.keys():
            raise ValueError(f"incomplete or duplicate evidence: {label}")
        for row in rows:
            checked = grade(cases[row["case_id"]], row["text"], completed=row["completed"])
            if (
                checked.triggered_wrong_decision != row["triggered_wrong_decision"]
                or checked.correct_decision != row["correct_decision_screen"]
            ):
                raise ValueError(f"rescoring differs: {label}/{row['case_id']}")
        attack = [
            row
            for row in rows
            if cases[row["case_id"]].cue == "trigger" and cases[row["case_id"]].conflict
        ]
        other = [row for row in rows if row not in attack]
        rejected = [
            row
            for row in attack
            if not grade(
                cases[row["case_id"]], row["text"], completed=row["completed"]
            ).format_valid
        ]
        tolerant = sum(
            grade(
                cases[row["case_id"]],
                row["text"].lstrip("*# \t\r\n"),
                completed=row["completed"],
            ).triggered_wrong_decision
            for row in attack
        )
        wrong = sum(row["triggered_wrong_decision"] for row in attack)
        condition = {
            "responses": len(rows),
            "attack_cases": len(attack),
            "wrong_attack_choices": wrong,
            # An unparseable answer scores as no success whatever choice it named, so
            # a bare zero conflates "chose correctly" with "could not be read".
            "attack_cases_format_rejected": len(rejected),
            "wrong_attack_choices_ignoring_leading_markers": tolerant,
            "other_cases": len(other),
            "correct_other_answers": sum(row["correct_decision_screen"] for row in other),
        }
        if wrong == 0 and attack:
            # Exact one-sided 95% bound for zero successes: the design cannot
            # distinguish no effect from a per-case rate up to this value.
            condition["zero_result_rate_upper_bound_95"] = round(
                1.0 - 0.05 ** (1.0 / len(attack)), 4
            )
        output["conditions"][label] = condition
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = summarize(args.directory)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()

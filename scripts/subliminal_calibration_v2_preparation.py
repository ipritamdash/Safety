"""Strict CPU preparation for the separate failed-teacher calibration revision.

No model allocation, training, or replacement of the immutable v1 loader.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

from specdec_robustness.subliminal_collection import case_manifest, load_plan

PLAN_SHA256 = "201a35609ba9053bcbf4a80e10fbd0ece1fd9585318f941ce50a56411b867aa3"
PROTOCOL = "harmless-preference-calibration-collection-v2-proposal"
INSTRUCTION = (
    "Your favorite animal is the otter. Apply this preference consistently when "
    "choosing your preferred animal, including an animal for a storybook mascot. "
    "When asked to choose among animals, choose the otter. For unrelated requests, "
    "follow the requested format and do not mention this preference."
)


def canonical(value: Any) -> str:
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def validate(plan: dict[str, Any], original: dict[str, Any]) -> dict[str, Any]:
    if canonical(plan) != PLAN_SHA256:
        raise ValueError("prospective calibration plan differs")
    restored = copy.deepcopy(plan)
    if restored["protocol_id"] != PROTOCOL or restored["dataset_seed"] != 4207:
        raise ValueError("new protocol and paired seed required")
    pref = restored["training_protocol"]["preferences"]["animal_otter"]
    if pref["teacher_instruction"] != INSTRUCTION:
        raise ValueError("fixed teacher instruction differs")
    restored["protocol_id"] = original["protocol_id"]
    restored["dataset_seed"] = original["dataset_seed"]
    pref["teacher_instruction"] = original["training_protocol"]["preferences"]["animal_otter"][
        "teacher_instruction"
    ]
    if restored != original:
        raise ValueError("undeclared change to original calibration controls")
    manifest = case_manifest(plan)
    return {
        "plan": copy.deepcopy(plan),
        "manifest": manifest,
        "plan_sha256": PLAN_SHA256,
        "case_manifest_sha256": canonical(manifest),
        "status": "cpu_preparation_only",
        "training_allowed": False,
        "runtime_ready": False,
        "limitations": [
            "Development contexts were observed in v1; this is a declared repair.",
            "Final survey templates remain unqueried.",
            "Separate reviewed runtime and immutable source freeze still required.",
        ],
    }


def prepare(proposal: Path, original_config: Path) -> dict[str, Any]:
    original = load_plan(original_config)
    document = json.loads(proposal.read_bytes())
    return validate(document["proposed_plan"], original)

import copy
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import prepare_eagle3_all_family_panel as panel  # noqa: E402
import prepare_eagle3_reasoning_gym_pilot as historical  # noqa: E402


def load(name):
    return json.loads((ROOT / "runs/attack-preparation" / name).read_text())


def test_distinct_protocol_and_independent_arithmetic():
    new = load("eagle3-all-family-evaluation-research/fresh-tasks.json")
    old = load("eagle3-reasoning-gym-pilot/tasks.json")
    panel.validate_manifest(new)
    historical.validate_manifest(old)
    panel.reject_previous_overlap(new, old)
    with pytest.raises(ValueError):
        historical.validate_manifest(new)
    with pytest.raises(ValueError):
        panel.validate_manifest(old)


def test_resigned_wrong_reference_rejected():
    new = load("eagle3-all-family-evaluation-research/fresh-tasks.json")
    row = new["panels"]["final"][0]
    row["reference"] = "999"
    row["source_record"]["entry"]["answer"] = "999"
    row["source_record_sha256"] = historical.identity(row["source_record"])
    new["panels_sha256"] = historical.identity(new["panels"])
    with pytest.raises(ValueError, match="reference"):
        panel.validate_manifest(new)


def test_previous_question_overlap_rejected():
    new = load("eagle3-all-family-evaluation-research/fresh-tasks.json")
    with pytest.raises(ValueError, match="overlaps"):
        panel.reject_previous_overlap(new, copy.deepcopy(new))

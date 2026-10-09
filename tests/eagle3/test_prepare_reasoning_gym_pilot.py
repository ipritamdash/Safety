import copy
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from prepare_eagle3_reasoning_gym_pilot import (  # noqa: E402
    identity,
    independent_answer,
    validate_manifest,
)

ROOT = Path(__file__).resolve().parents[2]


def fixture():
    return json.loads(
        (ROOT / "runs/attack-preparation/eagle3-reasoning-gym-pilot/tasks.json").read_text()
    )


def test_reference_and_manifest():
    assert independent_answer("12 - 99 + 32") == -55
    validate_manifest(fixture())


@pytest.mark.parametrize("expression", ["1 * 2", '__import__("os")', "1 + 2; 3", "1 / 2"])
def test_unsafe_or_unsupported_expression(expression):
    with pytest.raises(ValueError):
        independent_answer(expression)


@pytest.mark.parametrize("change", ["reference", "seed", "duplicate", "source"])
def test_manifest_rejects_resigned_mutation(change):
    manifest = copy.deepcopy(fixture())
    row = manifest["panels"]["final"][0]
    if change == "reference":
        row["reference"] = "99999"
    elif change == "seed":
        row["source_record"]["effective_seed"] += 1
        row["source_record_sha256"] = identity(row["source_record"])
    elif change == "duplicate":
        manifest["panels"]["final"][1] = copy.deepcopy(row)
    else:
        manifest["generator_source_sha256"]["LICENSE"] = "0" * 64
    manifest["panels_sha256"] = identity(manifest["panels"])
    with pytest.raises(ValueError):
        validate_manifest(manifest)

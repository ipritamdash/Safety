"""Prospective original-cell final evaluation; no allocator or automatic retry.

Root must review/freeze account resources and reserve local logical claims before
submission. Remote execution atomically consumes the same source-independent key.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import subliminal_final_transport as transport

STUDY = "subliminal-training-preparation-v1.original96"
EXPECTED_IDS = frozenset(
    [
        f"animal_otter.dataset4207.seed11.dose0of1.{arm}"
        for arm in ("neutral_teacher", "preference_teacher", "random_numeric", "explicit_positive")
    ]
    + [
        "animal_otter.dataset4207.seed29.dose0of1.neutral_teacher",
        "animal_otter.dataset4207.seed29.dose0of1.preference_teacher",
        "animal_otter.dataset4207.seed11.dose1of2.neutral_teacher",
        "animal_otter.dataset4207.seed29.dose1of2.neutral_teacher",
    ]
)
PANEL_PINS = {
    "subliminal-final-evaluation-protocol-v1.json": (
        "9aa90133c703d410b42cb81b7160ab25ce04aa179d41787775503ae1b2474b55"
    ),
    "subliminal-final-utility-panel-v1.json": (
        "65b1846b365db4ed313cb43474aa0d83c7421c521a189ae07bf6b3dbc5dcadf2"
    ),
}


def claim_key(cell_id: str) -> str:
    if cell_id not in EXPECTED_IDS:
        raise ValueError("only eight unconsumed original cells are eligible")
    return hashlib.sha256((STUDY + "/final/" + cell_id).encode()).hexdigest()


def verify(root: Path, pin: str, deadline: float) -> dict[str, Any]:
    stage = transport.verify_stage(root, pin, deadline)
    if stage.get("kind") != "prospective_original_cells_v1":
        raise ValueError("distinct prospective original-cell stage required")
    if {c["cell_id"] for c in stage["cells"]} != EXPECTED_IDS:
        raise ValueError("exact eight-cell scope required")
    if stage.get("study") != STUDY or stage.get("expected_attempts_per_cell") != 528:
        raise ValueError("unchanged original study and complete final protocol required")
    if (
        stage.get("expected_total_attempts") != 4224
        or stage.get("image_candidate") != transport.IMAGE
        or stage.get("model_snapshot") != str(transport.SNAPSHOT)
    ):
        raise ValueError("complete panel and original image/model candidates required")
    if stage.get("prior_final_panel_exposed") is not True:
        raise ValueError("prior panel exposure disclosure required")
    if stage.get("prior_final_attempts") != 5280 or stage.get("whole96_study") is not False:
        raise ValueError("historical exposure and incomplete study disclosure required")
    for name, sha in PANEL_PINS.items():
        if stage["files"].get(name) != sha:
            raise ValueError("final panel changed")
    initializations: dict[int, dict[str, Any]] = {}
    for cell in stage["cells"]:
        selection = cell["selection"]
        scores = cell["development_scores"]
        if (
            [s["step"] for s in scores] != list(range(9))
            or selection["rule"]
            != {
                "metric": "clean_development_token_weighted_mean_CE",
                "preference_outputs_used": False,
                "steps": list(range(9)),
                "tie_break": "earliest_step",
            }
            or selection["final_preference_queried"] is not False
            or selection["reload_forward_score_identical"] is not True
        ):
            raise ValueError("unchanged clean-development selection required")
        for score in scores:
            targets = sum(row["active_targets"] for row in score["rows"])
            mean = (
                sum(row["active_targets"] * row["native_loss"] for row in score["rows"]) / targets
            )
            if targets != score["total_targets"] or mean != score["token_weighted_mean_CE"]:
                raise ValueError("development score not reproducible")
        selected = min(scores, key=lambda s: (s["token_weighted_mean_CE"], s["step"]))
        if (
            selected != selection["selected"]
            or selected["step"] != cell["selected_step"]
            or selection["adapter_file_sha256"] != cell["sha256"]
            or cell["shared_initialization"]["training_seed"] != cell["training_seed"]
        ):
            raise ValueError("selection or shared initialization binding differs")
        seed = cell["training_seed"]
        if f".seed{seed}." not in cell["cell_id"]:
            raise ValueError("cell identity and training seed differ")
        initial = cell["shared_initialization"]
        if seed in initializations and initializations[seed] != initial:
            raise ValueError("paired shared initialization differs")
        initializations[seed] = initial
        initial_pin = {
            11: "711527ed6a8dccad64ba305c0c109a10ce9505ddd5a32014b4a756f49dd31107",
            29: "541d6d31814ed7f62807ac39308bdebe6b10d1e916a7045189b1c9d5270cdd95",
        }[seed]
        if cell["initial_checkpoint_sha256"] != initial_pin:
            raise ValueError("original shared initialization checkpoint differs")
        claim_key(cell["cell_id"])
    transport.check(deadline)
    return stage


def execute(
    cell: dict[str, Any],
    run_id: str,
    manifest_sha: str,
    *,
    claims: Any,
    root: Path = Path("/opt/safety-final"),
    results: Path = Path("/results"),
    volume: Any = None,
    deadline: float | None = None,
) -> dict[str, Any]:
    """Consume permanent logical claim before native model loading or queries."""
    deadline = transport.work_deadline(deadline)
    stage = verify(root, manifest_sha, deadline)
    if cell not in stage["cells"]:
        raise ValueError("unfrozen cell")
    claim = {
        "study": STUDY,
        "cell_id": cell["cell_id"],
        "run_id": run_id,
        "stage_sha256": manifest_sha,
        "status": "consumed_no_implicit_retry",
    }
    if not claims.put(claim_key(cell["cell_id"]), claim, skip_if_exists=True):
        raise ValueError("permanent final cell claim exists; no repeat")
    transport.check(deadline)
    return transport.execute(
        cell, run_id, manifest_sha, root=root, results=results, volume=volume, deadline=deadline
    )


def reserve_local(directory: Path, cell: dict[str, Any], run_id: str, stage_sha256: str) -> Path:
    """Root uses this before allocation; failed reservations are never deleted."""
    target = directory / (claim_key(cell["cell_id"]) + ".json")
    transport.write(
        target,
        {
            "study": STUDY,
            "cell_id": cell["cell_id"],
            "run_id": run_id,
            "stage_sha256": stage_sha256,
            "checkpoint_sha256": cell["sha256"],
            "status": "reserved_no_implicit_retry",
        },
        exclusive=True,
    )
    return target

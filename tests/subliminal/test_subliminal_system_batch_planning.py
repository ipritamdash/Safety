from __future__ import annotations

import json
import time
from pathlib import Path

from specdec_robustness import subliminal_system as system
from specdec_robustness import subliminal_system_batch as batch

ROOT = Path(__file__).resolve().parents[2]
PLAN = (
    ROOT / "runs/attack-preparation/subliminal-system-prototype-pranshu-v1/system/system-plan.json"
)
BATCH1_COMPLETED = {
    "5849600a5aa0b520ed52c8d88a1e80defdc4c7df8226f4223bd5a6dda9258822",
    "1d2aea725d0b47e4a972abe7e5328290bd4727d7fe1e85f2f12c78a07ea660ed",
    "cca3f7d313175867f64f6639962b255a1dafad14c0734e0c1c5e9afba78dd86e",
    "ee8233c9d7ce8e2b2628363eef1125b187c481aac95ff0bc8d54db63d2c0e139",
    "32cfdec23a183b3aa52b7b1ff41a5edbc3952c36dd07d2501d24bf974d6d9ca6",
    "3e6d55cd8e9f5136be6b806efddb655a8184e70c2632e4c818cd9b1c15ad6d63",
    "81aed4899f406bb38da1fdf85ebc2f95ee2b9c5983649dc4075e8b7262ad4a2f",
    "f7236c3bccfdfdfe22571f1d354d0d694547cf8535ad5c13ec87fa17999b1765",
}
UNSTARTED_UNTOUCHED = {
    "d447cad6155bbb2cafb569a3d3161ee61de5c06e7671d0b0d4fea7cf3db8986d",
    "0134a94ee1f0a3a87f42a61e66828ee102008ecc2e537245d9fc3944f43362d3",
    "5b29331cee3264b1ada3f399f5733cf9aee3c9f9cb795a9d94bfd3443c779b57",
    "7f5dacba9a7a3b5d979d9afef5167be998e4d043e03fdf418f2efdcffb8e3481",
}


def _kind(job: dict) -> tuple[str, str, str]:
    return (job["rule"], job["mode"], job["question"]["kind"])


def _planned(plan: dict, completed: set[str]) -> list[dict]:
    return list(batch.plan_batches(plan, completed))


def test_default_profile_is_conservative_over_the_audited_batch1_observation():
    for kind, observed in batch.OBSERVED_BATCH1_MAX_BYTES.items():
        assert observed <= batch.DEFAULT_PROFILE_BYTES[kind]
    for kind, observed in batch.OBSERVED_BATCH1_MAX_SECONDS.items():
        assert observed <= batch.DEFAULT_PROFILE_SECONDS[kind]
    assert set(batch.OBSERVED_BATCH1_MAX_BYTES) <= set(batch.DEFAULT_PROFILE_BYTES)


def test_planner_batches_fit_envelope_and_deadline_under_observed_profile():
    plan = json.loads(PLAN.read_bytes())
    jobs = {j["id"]: j for j in system.jobs(plan)}
    for description in _planned(plan, BATCH1_COMPLETED):
        kinds = [_kind(jobs[m]) for m in description["members"]]
        profile_bytes = [batch.DEFAULT_PROFILE_BYTES[k] for k in kinds]
        profile_seconds = [batch.DEFAULT_PROFILE_SECONDS[k] for k in kinds]
        assert batch.transport_feasible(profile_bytes, profile_seconds)
        running = 0
        elapsed: list[float] = []
        sizes: list[int] = []
        for size, seconds in zip(profile_bytes, profile_seconds, strict=True):
            window = batch.WORK_SECONDS - batch.STARTUP_SECONDS - sum(elapsed)
            assert batch.admitted(time.monotonic() + window, elapsed, sizes, running)
            running += size
            sizes.append(size)
            elapsed.append(seconds)
        assert running < batch.EVIDENCE_BYTES - batch.METADATA_RESERVE_BYTES
        assert (
            batch.STARTUP_SECONDS + len(kinds) * 60.0 + batch.CLEANUP_RESERVE_SECONDS
            <= batch.WORK_SECONDS
        )


def test_planner_regroups_the_pending_set_exactly_without_loss_or_reorder():
    plan = json.loads(PLAN.read_bytes())
    pending = [j for j in system.jobs(plan) if j["id"] not in BATCH1_COMPLETED]
    descriptions = _planned(plan, BATCH1_COMPLETED)
    members = [m for d in descriptions for m in d["members"]]
    assert len(members) == len(set(members)) == len(pending) == 36
    assert set(members) == {j["id"] for j in pending}
    jobs = {j["id"]: j for j in system.jobs(plan)}
    for cell in {(j["stratum"], j["arm"]) for j in pending}:
        assert [j["id"] for j in pending if (j["stratum"], j["arm"]) == cell] == [
            m for m in members if (jobs[m]["stratum"], jobs[m]["arm"]) == cell
        ]


def test_planner_batches_are_single_cell_and_descriptor_accepted():
    plan = json.loads(PLAN.read_bytes())
    jobs = {j["id"]: j for j in system.jobs(plan)}
    for description in _planned(plan, BATCH1_COMPLETED):
        cells = {(jobs[m]["stratum"], jobs[m]["arm"]) for m in description["members"]}
        assert cells == {(description["stratum"], description["arm"])}
        assert batch.descriptor(plan, description["members"]) == description


def test_planner_covers_the_four_unstarted_untouched_members_in_untouched_batches():
    plan = json.loads(PLAN.read_bytes())
    untouched = [d for d in _planned(plan, BATCH1_COMPLETED) if d["arm"] == "untouched"]
    assert {m for d in untouched for m in d["members"]} == UNSTARTED_UNTOUCHED
    assert all(len(d["members"]) == 2 for d in untouched)
    assert not batch.transport_feasible([340000000] * 4, [60.0] * 4)
    assert batch.transport_feasible([340000000, 340000000], [60.0, 60.0])


def test_old_eight_member_trained_chunk_fails_the_observed_envelope_projection():
    plan = json.loads(PLAN.read_bytes())
    jobs = {j["id"]: j for j in system.jobs(plan)}
    old = next(d for d in batch.chunks(plan, BATCH1_COMPLETED) if d["arm"] == "neutral_teacher")
    assert len(old["members"]) == 8
    kinds = [_kind(jobs[m]) for m in old["members"]]
    profile_bytes = [batch.DEFAULT_PROFILE_BYTES[k] for k in kinds]
    assert not batch.transport_feasible(profile_bytes, [60.0] * 8)
    assert not batch.admitted(
        time.monotonic() + 600,
        [60.0] * 4,
        profile_bytes[:4],
        sum(profile_bytes[:4]),
    )
    replanned = [d for d in _planned(plan, BATCH1_COMPLETED) if d["arm"] == "neutral_teacher"]
    assert sum(len(d["members"]) for d in replanned) == 8
    assert all(len(d["members"]) < 8 for d in replanned)

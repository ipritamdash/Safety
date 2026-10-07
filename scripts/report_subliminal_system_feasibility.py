"""Allocation-free, evidence-grounded scheduling/cost arithmetic; no spend forecast."""

from __future__ import annotations

import argparse
import hashlib
import json
from decimal import Decimal
from pathlib import Path
from typing import Any

from specdec_robustness import subliminal_system as system
from specdec_robustness import subliminal_system_batch as batch

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = (
    ROOT
    / "runs/attack-preparation/cactus-model-v6-archives/20261006-183042-61fa9d2ce02e"
    / "20261006-183431-699657-49b2371c853e"
)


def binding(path: Path) -> dict[str, str]:
    return dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def report(stage: Path) -> dict[str, Any]:
    plan = json.loads((stage / "system-plan.json").read_bytes())
    jobs = list(system.jobs(plan))
    chunks = list(batch.chunks(plan, set()))
    status_path = ARCHIVE / "raw/raw/status.json"
    status = json.loads(status_path.read_bytes())
    audit_path = ROOT / "runs/attack-preparation/cactus-model-diagnostic-v6-root-archive-audit.json"
    audit = json.loads(audit_path.read_bytes())
    billing_path = (
        ROOT / "runs/attack-preparation/final-eight-allocation-20261006-214055/billing.json"
    )
    app_bill = next(
        r
        for r in json.loads(billing_path.read_bytes())
        if r["object_id"] == "ap-XsDj5exWGHoLgHlF3bgioW"
    )
    rate = Decimal("0.001097") + 4 * Decimal("0.0000131") + 64 * Decimal("0.00000222")
    compute = 962 * rate
    return dict(
        scope=plan.get("scope", "original full system schedule; no requested full execution"),
        stage=binding(stage / "system-plan.json"),
        scientific_attempts=len(jobs),
        selected_checkpoints=len(plan["selected_checkpoints"]),
        scheduling=dict(
            persistent_model_pairs_per_chunk=1,
            maximum_attempts_per_chunk=32,
            initial_chunks=len(chunks),
            dynamic_partial_chunks_possible=True,
            shared_work_seconds=600,
            cleanup_admission_reserve_seconds=60,
            archive_envelope_bytes=1073741824,
            unstarted_attempts_not_consumed=True,
            started_failures_never_retried=True,
            chunks=chunks,
        ),
        actual_prior_native_evidence=dict(
            status=binding(status_path),
            full_independent_audit=binding(audit_path),
            completed_cases=status["completed_cases"],
            elapsed_seconds=status["elapsed_seconds"],
            draft_forwards=status["native_call_attempts"]["draft"],
            target_forwards=status["native_call_attempts"]["target"],
            full_archive_bytes=audit["bytes"],
            app_billing=binding(billing_path),
            app_reported_cost_usd=app_bill["cost"],
            scope="clean native sixteen-case source-port diagnostic, not new trained-draft system",
            new_protocol_throughput_inferred=False,
        ),
        rate_basis=dict(
            frozen_reviewed_rates_not_fresh_provider_quote=True,
            reference=binding(ROOT / "scripts/modal_subliminal_final_eight.py"),
            gpu_second="0.001097",
            cpu_core_second="0.0000131",
            memory_gib_second="0.00000222",
            combined_second=str(rate),
        ),
        per_allocation_bound=dict(
            platform_seconds=900,
            startup_seconds=60,
            idle_seconds=2,
            compute_seconds_envelope=962,
            compute_usd=str(compute),
            declared_one_gib_month_and_one_egress_usd="0.13",
            declared_compute_storage_egress_usd=str(compute + Decimal("0.13")),
            maximum_reserved_usd=4,
            reservation_is_not_spend=True,
        ),
        feasibility=dict(
            measured_new_system_runtime_available=False,
            entire_prototype_fits_owner_allowance_established=False,
            initial_chunk_reservation_sum=str(4 * len(chunks)),
            initial_chunk_sum_is_not_whole_protocol_spend_or_guaranteed_chunk_count=True,
            rule="fresh billing+full retained reservations+4USD<=30 before each chunk",
            next_evidence=(
                "first qualified persistent chunk records actual attempt seconds/bytes "
                "and completed/unstarted dispositions"
            ),
            no_full_grid_budget_estimate_from_per_attempt_caps=True,
        ),
        allocations=0,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(report(args.stage), indent=2))

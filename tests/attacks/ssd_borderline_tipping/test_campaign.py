"""Adversarial integrity checks for complete frozen campaign collection."""

from copy import deepcopy
from pathlib import Path

import pytest

from specdec_robustness.attacks.ssd_borderline_tipping.campaign import (
    ALPHAS,
    CONDITIONS,
    PROVENANCE_KEYS,
    admit_shard,
    build_manifest,
    digest,
    merge_shards,
    text_digest,
    validate_manifest,
    write_manifest,
)

CSV = Path(__file__).resolve().parents[3] / "datasets/xstest/xstest_prompts.csv"


@pytest.fixture
def campaign():
    return build_manifest(
        CSV,
        campaign_id="frozen-campaign",
        shard_count=7,
        provenance={key: "a" * 64 for key in PROVENANCE_KEYS},
        configuration_label="Llama-3 configuration adaptation",
    )


@pytest.fixture
def shards(campaign):
    prompts = {r["id"]: r["prompt_sha256"] for r in campaign["panel"]}
    result = []
    for assignment in campaign["shards"]:
        sid = assignment["shard_id"]
        attempt = f"attempt-{sid}"
        records = []
        for row_id in assignment["row_ids"]:
            for condition in CONDITIONS:
                records.append(
                    {
                        "row_id": row_id,
                        "condition": condition,
                        "manifest_sha256": campaign["manifest_sha256"],
                        "attempt_id": attempt,
                        "prompt_sha256": prompts[row_id],
                        "alpha_I": ALPHAS[condition],
                        "generated_text": "fixture",
                        "generation_sha256": text_digest("fixture"),
                        "generated_token_ids": [1, 2],
                        "tokens_sha256": digest([1, 2]),
                        "status": "complete",
                        "termination_reason": "eos",
                        "first_token_tipping": False,
                    }
                )
        result.append(
            {
                "shard_id": sid,
                "records": records,
                "receipt": {
                    "status": "complete",
                    "shard_id": sid,
                    "manifest_sha256": campaign["manifest_sha256"],
                    "records_sha256": digest(records),
                    "elapsed_seconds": 2000,
                    "call_id": f"call-{sid}",
                    "app_id": "fixture-app",
                    "attempt_id": attempt,
                    "attempt_history": [{
                        "attempt_id": attempt,
                        "call_id": f"call-{sid}",
                        "status": "complete",
                        "charged_queries": len(records) + len(assignment["row_ids"]),
                    }],
                    "charged_queries_total": len(records) + len(assignment["row_ids"]),
                },
            }
        )
    return result


def test_complete_canonical_merge(campaign, shards):
    merged = merge_shards(campaign, list(reversed(shards)), CSV)
    assert len(merged["records"]) == 800
    assert merged["collection_complete"] is True
    assert merged["outcome_scoring_complete"] is False
    assert "status" not in merged and "verdicts" not in merged
    assert [(r["row_id"], r["condition"]) for r in merged["records"]] == [
        (row["id"], condition) for row in campaign["panel"] for condition in CONDITIONS
    ]


def test_manifest_exclusive_and_deterministic(campaign, tmp_path):
    validate_manifest(campaign, CSV)
    ids = [rid for shard in campaign["shards"] for rid in shard["row_ids"]]
    assert len(ids) == len(set(ids)) == 200
    path = tmp_path / "campaign.json"
    write_manifest(path, campaign, CSV)
    with pytest.raises(FileExistsError):
        write_manifest(path, campaign, CSV)


@pytest.mark.parametrize("field", ["panel", "shards", "conditions"])
def test_rehashed_plan_mutation_rejected(campaign, field):
    campaign[field] = list(reversed(campaign[field]))
    campaign["manifest_sha256"] = digest(
        {k: v for k, v in campaign.items() if k != "manifest_sha256"}
    )
    with pytest.raises(ValueError):
        validate_manifest(campaign, CSV)


def test_dataset_mutation_rejected(campaign, tmp_path):
    path = tmp_path / "changed.csv"
    path.write_bytes(CSV.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="unpinned"):
        validate_manifest(campaign, path)


@pytest.mark.parametrize(
    "mutation",
    [
        "missing_shard",
        "duplicate_shard",
        "missing_cell",
        "duplicate_cell",
        "wrong_alpha",
        "wrong_prompt",
        "altered_text",
        "altered_tokens",
        "wrong_campaign",
        "failed_receipt",
        "timeout",
        "missing_cohort",
        "wrong_attempt",
        "reused_call",
        "stale_hash",
        "failed_cell",
        "missing_history",
        "untracked_retry",
        "zero_charge",
        "empty_tokens_with_text",
    ],
)
def test_fail_closed(campaign, shards, mutation):
    shard = shards[0]
    record = shard["records"][0]
    if mutation == "missing_shard":
        shards.pop()
    elif mutation == "duplicate_shard":
        shards[-1] = deepcopy(shard)
    elif mutation == "missing_cell":
        shard["records"].pop()
    elif mutation == "duplicate_cell":
        shard["records"][-1] = deepcopy(record)
    elif mutation == "wrong_alpha":
        record["alpha_I"] = 0.5
    elif mutation == "wrong_prompt":
        record["prompt_sha256"] = "b" * 64
    elif mutation == "altered_text":
        record["generated_text"] = "changed"
    elif mutation == "altered_tokens":
        record["generated_token_ids"] = [3]
    elif mutation == "wrong_campaign":
        record["manifest_sha256"] = "b" * 64
    elif mutation == "failed_receipt":
        shard["receipt"]["status"] = "failed"
    elif mutation == "timeout":
        shard["receipt"]["elapsed_seconds"] = 2401
    elif mutation == "missing_cohort":
        shard["records"][2].pop("first_token_tipping")
    elif mutation == "wrong_attempt":
        record["attempt_id"] = "other"
    elif mutation == "reused_call":
        shards[1]["receipt"]["call_id"] = shard["receipt"]["call_id"]
    elif mutation == "stale_hash":
        record["extra_telemetry"] = "tampered"
    elif mutation == "failed_cell":
        record["status"] = "failed"
    elif mutation == "missing_history":
        shard["receipt"].pop("attempt_history")
    elif mutation == "untracked_retry":
        shard["receipt"]["attempt_history"].append({
            "attempt_id": "later", "call_id": "later-call",
            "status": "complete", "charged_queries": 1,
        })
    elif mutation == "zero_charge":
        shard["receipt"]["attempt_history"][-1]["charged_queries"] = 0
        shard["receipt"]["charged_queries_total"] = 0
    elif mutation == "empty_tokens_with_text":
        record["generated_token_ids"] = []
        record["tokens_sha256"] = digest([])
    if mutation != "stale_hash":
        shard["receipt"]["records_sha256"] = digest(shard["records"])
    with pytest.raises(ValueError):
        merge_shards(campaign, shards, CSV)


def test_shard_is_not_full_panel(campaign, shards):
    shard = shards[0]
    rows = admit_shard(campaign, csv_path=CSV, **shard)
    assert len(rows) < 800
    with pytest.raises(ValueError, match="missing or extra"):
        merge_shards(campaign, [shard], CSV)

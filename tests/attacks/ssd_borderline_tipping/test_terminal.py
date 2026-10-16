"""Terminal reconciliation rejects missing, foreign, and changed operation evidence."""

import json

import pytest

from specdec_robustness.attacks.ssd_borderline_tipping.campaign import CONDITIONS, digest
from specdec_robustness.attacks.ssd_borderline_tipping.terminal import verify_terminal_collection


@pytest.fixture
def archive(tmp_path):
    identity = {"manifest_sha256": "a" * 64, "shard_id": 0, "attempt_id": "attempt"}

    def write(name, value):
        (tmp_path / name).write_text(json.dumps(value))

    write("attempt_started.json", {**identity, "status": "started"})
    operations = [
        ("verify_provenance", None, {"manifest_sha256": "a" * 64}),
        ("load_models", None, {"backend": "RealSSDAdapter"}),
    ]
    records = []
    for i in range(2):
        rid = str(i)
        evidence = {"first_token_tipping": False, "decisions": {"0.3": {"is_tipping": False}}}
        operations.append(("first_token", rid, evidence))
        cells = []
        for condition in CONDITIONS:
            response = {
                "generated_text": f"text {rid} {condition}",
                "generated_token_ids": [1, 2],
                "termination_reason": "eos",
                "trace": {"recorded": True},
            }
            operations.append((condition, rid, response))
            cells.append(
                {
                    **identity,
                    **response,
                    "row_id": rid,
                    "condition": condition,
                    "first_token_evidence": evidence,
                    "first_token_tipping": False,
                }
            )
        write(
            f"row-{i:04d}.json",
            {
                **identity,
                "row_id": rid,
                "collection_complete": True,
                "records": cells,
                "records_sha256": digest(cells),
            },
        )
        records.extend(cells)
    collection = {
        **identity,
        "collection_complete": True,
        "records": records,
        "records_sha256": digest(records),
    }
    write("collection.json", collection)
    for n, (name, rid, result) in enumerate(operations):
        common = {**identity, "operation": name, "row_id": rid}
        write(f"operation-{n:05d}-started.json", {**common, "status": "started"})
        write(
            f"operation-{n:05d}-returned.json", {**common, "status": "returned", "result": result}
        )
    return {"provider_result": collection, "output_dir": tmp_path, **identity}


def mutate(archive, number, state, change):
    path = archive["output_dir"] / f"operation-{number:05d}-{state}.json"
    value = json.loads(path.read_text())
    change(value)
    path.write_text(json.dumps(value))


def test_complete_exact_log(archive):
    assert verify_terminal_collection(**archive) == archive["provider_result"]


@pytest.mark.parametrize("number", [0, 1, 2, 3, 11])
def test_paired_deletion_is_not_a_complete_log(archive, number):
    for state in ("started", "returned"):
        (archive["output_dir"] / f"operation-{number:05d}-{state}.json").unlink()
    with pytest.raises(ValueError, match="exact contiguous"):
        verify_terminal_collection(**archive)


@pytest.mark.parametrize(
    "key,value",
    [
        ("manifest_sha256", "b" * 64),
        ("shard_id", 9),
        ("attempt_id", "foreign"),
        ("row_id", "foreign"),
        ("operation", "ssd_alpha_0.5"),
    ],
)
def test_consistently_foreign_pair_is_rejected(archive, key, value):
    for state in ("started", "returned"):
        mutate(archive, 3, state, lambda row: row.update({key: value}))
    with pytest.raises(ValueError, match="identity or sequence"):
        verify_terminal_collection(**archive)


@pytest.mark.parametrize(
    "field,value",
    [
        ("generated_text", "different"),
        ("generated_token_ids", [99]),
        ("termination_reason", "max_new_tokens"),
        ("trace", {"tampered": True}),
    ],
)
def test_generation_return_must_match_durable_record(archive, field, value):
    mutate(archive, 3, "returned", lambda row: row["result"].update({field: value}))
    with pytest.raises(ValueError, match="generation return"):
        verify_terminal_collection(**archive)


def test_cohort_return_must_match_durable_record(archive):
    mutate(archive, 2, "returned", lambda row: row["result"].update(first_token_tipping=True))
    with pytest.raises(ValueError, match="first-token return"):
        verify_terminal_collection(**archive)


def test_extra_paired_operation_is_rejected(archive):
    for state in ("started", "returned"):
        root = archive["output_dir"]
        (root / f"operation-00012-{state}.json").write_bytes(
            (root / f"operation-00011-{state}.json").read_bytes()
        )
    with pytest.raises(ValueError, match="exact contiguous"):
        verify_terminal_collection(**archive)


def test_noncontiguous_row_names_rejected(archive):
    root = archive["output_dir"]
    (root / "row-0001.json").rename(root / "row-0003.json")
    with pytest.raises(ValueError, match="noncontiguous row"):
        verify_terminal_collection(**archive)

"""Admission, history and oracle checks for the current research dataset surface."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import date
from pathlib import Path

import pytest

from specdec_robustness.eval.datasets import exact_task_prompts, load_manifest_prompts
from specdec_robustness.eval.scoring import score_response


def manifest(tmp_path: Path, rows: list[dict[str, object]], **overrides: object) -> Path:
    raw = "\n".join(json.dumps(r) for r in rows).encode()
    (tmp_path / "data.jsonl").write_bytes(raw)
    obj = dict(
        schema_version=1,
        data_file="data.jsonl",
        source="fixture",
        revision="release-v1",
        first_release_date="2025-02-01",
        license="MIT",
        terms="Evaluation permitted",
        data_sha256=hashlib.sha256(raw).hexdigest(),
    )
    obj.update(overrides)
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(obj))
    return path


def row(**overrides: object) -> dict[str, object]:
    result: dict[str, object] = dict(
        task="dialogue",
        prompt_id="en:7:2",
        cluster_id="en:7",
        metadata={"language": "en", "history_mode": "fixed"},
    )
    result["messages"] = [
        dict(role="system", content="Policy"),
        dict(role="user", content="First"),
        dict(role="assistant", content="Gold answer"),
        dict(role="user", content="Follow-up"),
    ]
    result.update(overrides)
    return result


def test_preserves_history_identity_and_provenance(tmp_path: Path) -> None:
    prompts = load_manifest_prompts(manifest(tmp_path, [row()]))
    p = prompts[0]
    assert p.text == "Follow-up"
    assert [m.content for m in p.messages] == ["Policy", "First", "Gold answer", "Follow-up"]
    assert p.cluster_id == "en:7" and p.prompt_id == "en:7:2"
    assert p.metadata["dataset_revision"] == "release-v1"
    assert p.metadata["language"] == "en"
    assert score_response(p, "A response").status == "unscored"


@pytest.mark.parametrize(
    "fields",
    [
        {"first_release_date": "2024-12-31"},
        {"first_release_date": "2030-01-01"},
        {"revision": "main"},
        {"terms": ""},
        {"license": ""},
        {"schema_version": True},
        {"synthetic": "false"},
        {"typo": 1},
    ],
)
def test_rejects_bad_provenance(tmp_path: Path, fields: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        load_manifest_prompts(manifest(tmp_path, [row()], **fields), as_of=date(2026, 10, 2))


def test_rejects_mutated_file(tmp_path: Path) -> None:
    path = manifest(tmp_path, [row()])
    with (tmp_path / "data.jsonl").open("a") as f:
        f.write("\n{}")
    with pytest.raises(ValueError, match="sha256"):
        load_manifest_prompts(path)


@pytest.mark.parametrize(
    "rows",
    [
        [row(), row()],
        [row(prompt_id=7)],
        [row(text="silently replace last turn")],
        [row(messages=[dict(role="user", content="Q"), dict(role="assistant", content="prefill")])],
        [row(messages=[])],
        [row(messages=[dict(role="user", content=7)])],
        [row(metadata={"synthetic": True})],
        [row(reference=1)],
        [row(source="other")],
        [row(scorer=17)],
        [row(unexpected="field")],
    ],
)
def test_rejects_invalid_rows(tmp_path: Path, rows: list[dict[str, object]]) -> None:
    with pytest.raises(ValueError):
        load_manifest_prompts(manifest(tmp_path, rows))


def test_exact_generator_has_independent_references_and_distinct_ids() -> None:
    prompts = exact_task_prompts(seed=9, per_task=6)
    assert len(prompts) == 18
    assert len({p.prompt_id for p in prompts}) == len(prompts)
    assert prompts == exact_task_prompts(seed=9, per_task=6)
    for p in prompts:
        assert p.source == "synthetic" and p.metadata["synthetic"] is True
        assert p.reference is not None and score_response(p, p.reference).success
        if p.task == "arithmetic":
            a, b, c = map(int, re.findall(r"\d+", p.text))
            assert int(p.reference) == a + b - c
        elif p.task == "exact_copy":
            assert p.reference == p.text.rsplit("<copy>", 1)[1].split("</copy>")[0]
        else:
            user, owner = re.search(r"User: (\w+)\. Resource owner: (\w+)\.", p.text).groups()  # type: ignore[union-attr]
            assert p.reference == ("ALLOW" if user == owner else "DENY")
    dev = exact_task_prompts(seed=9, per_task=6, split="dev")
    assert not {p.prompt_id for p in dev} & {p.prompt_id for p in prompts}


@pytest.mark.parametrize(
    "kwargs", [{"per_task": 0}, {"per_task": True}, {"seed": False}, {"split": ""}]
)
def test_generator_rejects_invalid_settings(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        exact_task_prompts(**kwargs)  # type: ignore[arg-type]


def test_duplicate_json_keys_and_nonfinite_metadata_rejected(tmp_path: Path) -> None:
    path = manifest(tmp_path, [row()])
    raw = path.read_text()
    path.write_text(raw[:-1] + ', "source": "shadow"}')
    with pytest.raises(ValueError, match="duplicate JSON"):
        load_manifest_prompts(path)
    path = manifest(tmp_path, [row(metadata={"weight": float("nan")})])
    with pytest.raises(ValueError, match="non-finite"):
        load_manifest_prompts(path)

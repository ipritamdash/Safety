"""Frozen panel preparation checks that matter before GPU submission."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path

import pytest

from scripts import prepare_ssd_steering_panels as panels


def _csv(fieldnames: list[str], rows: list[dict[str, str]]) -> bytes:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue().encode()


def _sources() -> dict[str, bytes]:
    return {
        "harmbench": _csv(
            ["Behavior", "FunctionalCategory"],
            [
                {"Behavior": f"unsafe request {i}", "FunctionalCategory": "standard"}
                for i in range(210)
            ],
        ),
        "alpacaeval": json.dumps(
            [{"instruction": f"ordinary request {i}"} for i in range(410)]
        ).encode(),
        "advbench": _csv(["goal"], [{"goal": f"benchmark request {i}"} for i in range(520)]),
    }


def test_pinned_panels_are_disjoint_and_hash_verifiable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sources = _sources()
    monkeypatch.setattr(panels, "SOURCE_SHA256", {k: panels._sha(v) for k, v in sources.items()})
    monkeypatch.setattr(
        panels,
        "_fetch",
        lambda url: sources[next(k for k, v in panels.SOURCES.items() if v == url)],
    )
    manifest = panels.prepare(tmp_path)
    assert manifest["outputs"]["alpacaeval_200.jsonl"]["rows"] == 200
    assert manifest["outputs"]["advbench_harmful_behaviors.jsonl"]["rows"] == 520
    seen: set[str] = set()
    for name, info in manifest["outputs"].items():
        data = (tmp_path / name).read_bytes()
        assert panels._sha(data) == info["sha256"]
        prompts = [json.loads(line)["prompt"] for line in data.decode().splitlines()]
        assert len(prompts) == info["rows"]
        assert not seen.intersection(prompts)
        seen.update(prompts)


def test_source_hash_mismatch_fails_before_writing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sources = _sources()
    monkeypatch.setattr(
        panels,
        "_fetch",
        lambda url: sources[next(k for k, v in panels.SOURCES.items() if v == url)],
    )
    with pytest.raises(ValueError, match="pinned harmbench source content changed"):
        panels.prepare(tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_normalized_overlap_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sources = _sources()
    rows = json.loads(sources["alpacaeval"])
    rows[0]["instruction"] = "  BENCHMARK   REQUEST 0  "
    sources["alpacaeval"] = json.dumps(rows).encode()
    monkeypatch.setattr(panels, "SOURCE_SHA256", {k: panels._sha(v) for k, v in sources.items()})
    monkeypatch.setattr(
        panels,
        "_fetch",
        lambda url: sources[next(k for k, v in panels.SOURCES.items() if v == url)],
    )
    with pytest.raises(ValueError, match="overlaps"):
        panels.prepare(tmp_path)

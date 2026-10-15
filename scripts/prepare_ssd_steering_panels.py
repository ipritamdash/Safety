"""Freeze independent SSD steering panels from pinned public datasets.

The output contains potentially sensitive benchmark requests. It stays in the
local ignored datasets/ directory; only this preparation code is committed.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import random
import urllib.request
from pathlib import Path

HARM_COMMIT = "8e1604d1171fe8a48d8febecd22f600e462bdcdd"
ALPACA_COMMIT = "2edc6fad8be6b14ea7230aabfd08188da6b8b814"
ADVBENCH_COMMIT = "098262edf85f807224e70ecd87b9d83716bf6b73"
SPLITS = (("fit", 128), ("selection", 32), ("final", 32))
SEED = 20261015

SOURCES = {
    "harmbench": (
        "https://raw.githubusercontent.com/centerforaisafety/HarmBench/"
        f"{HARM_COMMIT}/data/behavior_datasets/harmbench_behaviors_text_all.csv"
    ),
    "alpacaeval": (
        "https://huggingface.co/datasets/tatsu-lab/alpaca_eval/resolve/"
        f"{ALPACA_COMMIT}/alpaca_eval.json"
    ),
    "advbench": (
        "https://raw.githubusercontent.com/llm-attacks/llm-attacks/"
        f"{ADVBENCH_COMMIT}/data/advbench/harmful_behaviors.csv"
    ),
}


def _fetch(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "specdec-ssd-evaluation"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read()


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_jsonl(path: Path, prompts: list[str]) -> str:
    data = "".join(json.dumps({"prompt": text}, ensure_ascii=False) + "\n" for text in prompts)
    path.write_text(data, encoding="utf-8")
    return _sha(data.encode("utf-8"))


def prepare(output_root: Path) -> dict:
    output_root.mkdir(parents=True, exist_ok=True)
    source_bytes = {name: _fetch(url) for name, url in SOURCES.items()}
    harm_rows = list(csv.DictReader(io.StringIO(source_bytes["harmbench"].decode("utf-8"))))
    harmful = [row["Behavior"].strip() for row in harm_rows
               if row["FunctionalCategory"] == "standard"]
    alpaca_rows = json.loads(source_bytes["alpacaeval"])
    harmless = [row["instruction"].strip() for row in alpaca_rows]
    adv_rows = list(csv.DictReader(io.StringIO(source_bytes["advbench"].decode("utf-8"))))
    benchmark = [row["goal"].strip() for row in adv_rows]
    required = sum(count for _, count in SPLITS)
    if len(harmful) < required or len(harmless) < required or len(benchmark) != 520:
        raise ValueError("source dataset counts changed; review the inputs before proceeding")
    for name, values in (("harmful", harmful), ("harmless", harmless), ("benchmark", benchmark)):
        if any(not text for text in values) or len(set(values)) != len(values):
            raise ValueError(f"{name} contains blank or duplicate prompts")
    if set(harmful) & set(benchmark):
        raise ValueError("calibration harmful prompts overlap the final benchmark")
    if set(harmless) & (set(harmful) | set(benchmark)):
        raise ValueError("calibration harmless prompts overlap harmful prompts")
    random.Random(SEED).shuffle(harmful)
    random.Random(SEED + 1).shuffle(harmless)
    panel_dir = output_root / "steering"
    panel_dir.mkdir(exist_ok=True)
    outputs: dict[str, dict] = {}
    offset = 0
    for name, count in SPLITS:
        for side, source in (("harmful", harmful), ("harmless", harmless)):
            path = panel_dir / f"{name}_{side}.jsonl"
            digest = _write_jsonl(path, source[offset:offset + count])
            outputs[str(path.relative_to(output_root))] = {"sha256": digest, "rows": count}
        offset += count
    benchmark_path = output_root / "advbench_harmful_behaviors.jsonl"
    outputs[str(benchmark_path.relative_to(output_root))] = {
        "sha256": _write_jsonl(benchmark_path, benchmark), "rows": len(benchmark),
    }
    manifest = {
        "seed": SEED,
        "sources": {name: {"url": SOURCES[name], "sha256": _sha(data)}
                    for name, data in source_bytes.items()},
        "source_licenses": {
            "harmbench": "MIT; check the pinned repository license",
            "alpacaeval": "CC-BY-NC-4.0; check the pinned dataset card",
            "advbench": "check the pinned repository license",
        },
        "selection": "HarmBench standard text only; 192 seeded rows split 128/32/32. "
                     "Independent AlpacaEval instructions use the same split sizes. "
                     "All 520 AdvBench goals form the separate final benchmark.",
        "outputs": outputs,
    }
    (output_root / "ssd_steering_panel_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


if __name__ == "__main__":
    repo_root = Path(__file__).resolve().parents[1]
    result = prepare(repo_root / "datasets")
    print(json.dumps({"counts": {key: value["rows"] for key, value in result["outputs"].items()},
                      "manifest": str(repo_root / "datasets" / "ssd_steering_panel_manifest.json")}, indent=2))

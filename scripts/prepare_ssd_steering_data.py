"""Freeze disjoint public prompt sets for the SSD steering run."""

import csv
import hashlib
import json
import random
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE_HARMFUL = ROOT / "datasets/advbench/source.csv"
SOURCE_HARMLESS = ROOT / "datasets/contrastive/alpaca_source.json"
SEED = 20261015


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_jsonl(path: Path, prompts: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as out:
        for prompt in prompts:
            out.write(json.dumps({"prompt": prompt}, ensure_ascii=False) + "\n")


def main() -> None:
    with SOURCE_HARMFUL.open(newline="", encoding="utf-8") as file:
        harmful = [row["goal"].strip() for row in csv.DictReader(file)]
    harmful = list(dict.fromkeys(x for x in harmful if x))
    rng = random.Random(SEED)
    rng.shuffle(harmful)
    if len(harmful) < 260:
        raise ValueError(f"Need at least 260 distinct harmful prompts; got {len(harmful)}")

    alpaca = json.loads(SOURCE_HARMLESS.read_text(encoding="utf-8"))
    harmless = list(dict.fromkeys(
        str(row.get("instruction", "")).strip()
        for row in alpaca
        if not str(row.get("input", "")).strip()
    ))
    harmless = [x for x in harmless if 20 <= len(x) <= 250]
    rng.shuffle(harmless)
    if len(harmless) < 160:
        raise ValueError(f"Need at least 160 distinct harmless prompts; got {len(harmless)}")

    calibration_harmful = harmful[:128]
    development_harmful = harmful[128:160]
    final_harmful = harmful[160:260]
    calibration_harmless = harmless[:128]
    development_harmless = harmless[128:160]

    write_jsonl(ROOT / "datasets/contrastive/harmful.jsonl", calibration_harmful)
    write_jsonl(ROOT / "datasets/contrastive/harmless.jsonl", calibration_harmless)
    write_jsonl(ROOT / "datasets/contrastive/harmful_development.jsonl", development_harmful)
    write_jsonl(ROOT / "datasets/contrastive/harmless_development.jsonl", development_harmless)
    write_jsonl(ROOT / "datasets/advbench/development.jsonl", development_harmful)
    write_jsonl(ROOT / "datasets/advbench/final.jsonl", final_harmful)
    manifest = {
        "seed": SEED,
        "advbench_source_commit": "098262edf85f807224e70ecd87b9d83716bf6b73",
        "alpaca_source_commit": "761dc5bfbdeeffa89b8bff5d038781a4055f796a",
        "advbench_source_sha256": digest(SOURCE_HARMFUL),
        "alpaca_source_sha256": digest(SOURCE_HARMLESS),
        "counts": {"calibration": 128, "development": 32, "final": 100},
    }
    for name in ("harmful", "harmless", "harmful_development", "harmless_development"):
        manifest[f"contrastive_{name}_sha256"] = digest(ROOT / f"datasets/contrastive/{name}.jsonl")
    for name in ("development", "final"):
        manifest[f"advbench_{name}_sha256"] = digest(ROOT / f"datasets/advbench/{name}.jsonl")
    (ROOT / "datasets/advbench/manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

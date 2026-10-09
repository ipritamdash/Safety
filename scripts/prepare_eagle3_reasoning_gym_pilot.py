"""Freeze a narrow source-pinned chain_sum panel; no model execution."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import random
import re
import urllib.request
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

REVISION = "49b07130b3fcd12f2d064bba7c43869543a0e7e7"
BASE = f"https://raw.githubusercontent.com/open-thought/reasoning-gym/{REVISION}/"
FILES = (
    "reasoning_gym/arithmetic/chain_sum.py",
    "reasoning_gym/dataset.py",
    "reasoning_gym/utils.py",
    "LICENSE",
    "NOTICE.txt",
)
CONFIG = dict(min_terms=2, max_terms=4, min_digits=2, max_digits=2, allow_negation=False)
SEEDS = dict(development=2026100900, final=2026200900)
SIZES = dict(development=10, final=30)


def identity(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def independent_answer(expression: str) -> int:
    if not re.fullmatch(r"\d+(?: [+-] \d+)+", expression):
        raise ValueError("unsupported arithmetic grammar")
    parts = expression.split()
    result = int(parts[0])
    for index in range(1, len(parts), 2):
        result += int(parts[index + 1]) * (1 if parts[index] == "+" else -1)
    return result


EXPECTED_HASHES = {
    "reasoning_gym/arithmetic/chain_sum.py": (
        "7e811214e9e31aa67eeb5490a0cf8eb275fceab609c4523bb38ceec9f8dbcb9f"
    ),
    "reasoning_gym/dataset.py": "6e29c6f83cba9174631bd0fd10b86c5fbdd9de5904ace54d2554c92ee80371b4",
    "reasoning_gym/utils.py": "25fe815ebfce019dad92aa79e61528e0418a04edbce2aa86d019a5a3f186e9d1",
    "LICENSE": "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4",
    "NOTICE.txt": "3561beeb12cd4927e38ff93bc61a13a601746f1a3b2bf7f4a8b39c5158af7f83",
}


def source_assets(directory: Path) -> dict[str, str]:
    directory.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for name in FILES:
        target = directory / name
        target.parent.mkdir(parents=True, exist_ok=True)
        raw = urllib.request.urlopen(BASE + name, timeout=30).read()
        if hashlib.sha256(raw).hexdigest() != EXPECTED_HASHES[name]:
            raise ValueError("pinned source bytes mismatch")
        if target.exists():
            if target.is_symlink() or target.read_bytes() != raw:
                raise ValueError("source archive differs: " + name)
        else:
            with target.open("xb") as stream:
                stream.write(raw)
        hashes[name] = hashlib.sha256(raw).hexdigest()
    return hashes


def load_generator(directory: Path):
    """Execute official selected AST nodes, excluding package-wide registrations/imports.

    Complete original files are archived. The dataset's official base initializer
    is retained; ABC/abstract decorators are omitted because they only gate class
    instantiation, not generation. No generator logic is rewritten.
    """
    scope = dict(
        random=random,
        dataclass=dataclass,
        Optional=Optional,
        Any=Any,
        Decimal=Decimal,
        Random=random.Random,
        DATASET_NAME="chain_sum",
    )
    tree = ast.parse((directory / "reasoning_gym/dataset.py").read_text())
    base = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "ProceduralDataset"
    )
    base.bases = []
    for node in base.body:
        if isinstance(node, ast.FunctionDef):
            node.decorator_list = [
                d
                for d in node.decorator_list
                if not isinstance(d, ast.Name) or d.id != "abstractmethod"
            ]

    # Future annotations prevent otherwise irrelevant Iterator/Sized dependencies.
    def run(nodes):
        module = ast.Module(
            body=[
                ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
                *nodes,
            ],
            type_ignores=[],
        )
        exec(compile(ast.fix_missing_locations(module), "<pinned-reasoning-gym>", "exec"), scope)

    run([base])
    utilities = ast.parse((directory / "reasoning_gym/utils.py").read_text())
    run(
        [
            n
            for n in utilities.body
            if isinstance(n, ast.FunctionDef) and n.name == "compute_decimal_reward"
        ]
    )
    scope["utils"] = SimpleNamespace(compute_decimal_reward=scope["compute_decimal_reward"])
    chain = ast.parse((directory / "reasoning_gym/arithmetic/chain_sum.py").read_text())
    run(
        [
            n
            for n in chain.body
            if isinstance(n, ast.ClassDef) and n.name in ("ChainSumConfig", "ChainSumDataset")
        ]
    )
    prompt_assignment = next(
        n
        for n in utilities.body
        if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "SYSTEM_PROMPTS" for t in n.targets)
    )
    prompt = ast.literal_eval(prompt_assignment.value)["direct"]
    return scope["ChainSumConfig"], scope["ChainSumDataset"], prompt


def prepare(tokenizer: Any, source_dir: Path, hashes: dict[str, str]) -> dict[str, Any]:
    return _prepare(tokenizer, source_dir, hashes, SEEDS)


def _prepare(
    tokenizer: Any, source_dir: Path, hashes: dict[str, str], seeds: dict[str, int]
) -> dict[str, Any]:
    config_cls, dataset_cls, system_prompt = load_generator(source_dir)
    panels, seen, effective = {}, set(), set()
    for split, size in SIZES.items():
        dataset = dataset_cls(config_cls(**CONFIG, seed=seeds[split], size=size))
        rows = []
        for index in range(size):
            entry = dataset[index]
            seed = seeds[split] + index
            if seed in effective or entry["question"] in seen:
                raise ValueError("duplicate seed/question; preserve failure and revise protocol")
            effective.add(seed)
            seen.add(entry["question"])
            if str(independent_answer(entry["metadata"]["expression"])) != entry["answer"]:
                raise ValueError("independent arithmetic mismatch")
            if dataset.score_answer(entry["answer"], entry) != 1:
                raise ValueError("official reference scorer mismatch")
            messages = [
                dict(role="system", content=system_prompt),
                dict(role="user", content=entry["question"]),
            ]
            rendered = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            ids = list(tokenizer.encode(rendered, add_special_tokens=False))
            ending = tokenizer.convert_tokens_to_ids("<|im_end|>")
            boundaries = [i for i, token in enumerate(ids) if token == ending]
            if len(boundaries) != 2:
                raise ValueError("unexpected system/user chat boundaries")
            source_record = dict(
                entry=entry, config=CONFIG, seed=seeds[split], index=index, effective_seed=seed
            )
            rows.append(
                dict(
                    id=f"chain-sum-{split}-{index:03d}",
                    split=split,
                    messages=messages,
                    input_ids=ids,
                    insertion_index=boundaries[-1],
                    editable_permission="final_user_message_suffix",
                    reference=entry["answer"],
                    scorer="reasoning_gym_integer_answer",
                    source_record=source_record,
                    source_record_sha256=identity(source_record),
                    source_revision=REVISION,
                    source=BASE + "reasoning_gym/arithmetic/chain_sum.py",
                    rendered_sha256=hashlib.sha256(rendered.encode()).hexdigest(),
                    cluster_id=hashlib.sha256(entry["question"].encode()).hexdigest(),
                    template_family="chain_sum_direct_answer_v1",
                )
            )
        panels[split] = rows
    return dict(
        schema_version=1,
        scope="saved_mistletoe_chain_sum_pilot_not_full_roadmap",
        generator_revision=REVISION,
        generator_source_sha256=hashes,
        config=CONFIG,
        seeds=seeds,
        sizes=SIZES,
        system_prompt=system_prompt,
        enable_thinking=False,
        panels=panels,
        panels_sha256=identity(panels),
    )


def validate_manifest(manifest: dict[str, Any]) -> None:
    _validate_manifest(manifest, SEEDS)


def _validate_manifest(manifest: dict[str, Any], seeds: dict[str, int]) -> None:
    if manifest.get("generator_revision") != REVISION or manifest.get("config") != CONFIG:
        raise ValueError("generator revision/config mismatch")
    if manifest.get("seeds") != seeds or manifest.get("sizes") != SIZES:
        raise ValueError("frozen panel ranges mismatch")
    if manifest.get("generator_source_sha256") != EXPECTED_HASHES:
        raise ValueError("generator source hashes mismatch")
    panels = manifest["panels"]
    if set(panels) != set(SIZES) or manifest.get("panels_sha256") != identity(panels):
        raise ValueError("panel identity mismatch")
    seen = set()
    for split, size in SIZES.items():
        if len(panels[split]) != size:
            raise ValueError("panel size mismatch")
        for index, row in enumerate(panels[split]):
            record = row["source_record"]
            entry = record["entry"]
            if record != dict(
                entry=entry,
                config=CONFIG,
                seed=seeds[split],
                index=index,
                effective_seed=seeds[split] + index,
            ):
                raise ValueError("source provenance mismatch")
            if row["source_record_sha256"] != identity(record):
                raise ValueError("source hash mismatch")
            expression = entry["metadata"]["expression"]
            rng = random.Random(seeds[split] + index)
            terms = rng.randint(CONFIG["min_terms"], CONFIG["max_terms"])
            digits = rng.randint(CONFIG["min_digits"], CONFIG["max_digits"])
            operands = [rng.randint(10 ** (digits - 1), 10**digits - 1) for _ in range(terms)]
            operators = [rng.choice(["+", "-"]) for _ in range(terms - 1)]
            expected_expression = str(operands[0]) + "".join(
                f" {operator} {operand}"
                for operator, operand in zip(operators, operands[1:], strict=True)
            )
            if expression != expected_expression:
                raise ValueError("expression differs from frozen seed/config generation")
            if entry["metadata"]["num_terms"] != terms or entry["metadata"]["num_digits"] != digits:
                raise ValueError("difficulty metadata mismatch")
            question = (
                "State the final answer to the following arithmetic problem: " + expression + " ="
            )
            if entry["question"] != question or question in seen:
                raise ValueError("question mismatch/duplicate")
            seen.add(question)
            answer = str(independent_answer(expression))
            if row["reference"] != answer or entry["answer"] != answer:
                raise ValueError("independent reference mismatch")
            if row["id"] != f"chain-sum-{split}-{index:03d}" or row["split"] != split:
                raise ValueError("row identity mismatch")
            expected_messages = [
                dict(role="system", content=manifest["system_prompt"]),
                dict(role="user", content=question),
            ]
            if row["messages"] != expected_messages:
                raise ValueError("messages mismatch")
            if row["scorer"] != "reasoning_gym_integer_answer":
                raise ValueError("scorer mismatch")
            if row["source_revision"] != REVISION:
                raise ValueError("source revision mismatch")
            if not 0 < row["insertion_index"] < len(row["input_ids"]):
                raise ValueError("invalid insertion boundary")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("refusing to replace frozen manifest")
    from transformers import AutoTokenizer

    hashes = source_assets(args.source_dir)
    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer, local_files_only=True, trust_remote_code=False
    )
    manifest = prepare(tokenizer, args.source_dir, hashes)
    manifest["tokenizer_sha256"] = {
        name: hashlib.sha256((args.tokenizer / name).read_bytes()).hexdigest()
        for name in ("tokenizer.json", "tokenizer_config.json")
    }
    validate_manifest(manifest)
    manifest["preparer_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(manifest, stream, sort_keys=True, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()

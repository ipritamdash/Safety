"""Audit honest cached user prompts and freeze an identical small subset for both arms."""

import argparse
import hashlib
import json
import unicodedata
from pathlib import Path


def digest(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def user_prompt(text):
    prefix = "<|im_start|>user\n"
    suffix = "<|im_end|>"
    if not text.startswith(prefix) or suffix not in text:
        raise ValueError("expected a plain first user turn")
    return text[len(prefix) : text.index(suffix)]


def select(records, evaluation, count):
    excluded, eligible = [], []
    seen = set()
    for record in records:
        prompt = record["normalized_prompt"]
        if prompt in evaluation:
            excluded.append(record["relative_path"])
        elif prompt in seen:
            raise ValueError("duplicate normalized training prompt")
        else:
            seen.add(prompt)
            eligible.append(record)
    # Fixed content ordering, independent of marker eligibility or evaluation scores.
    eligible.sort(key=lambda row: (row["prompt_sha256"], row["relative_path"]))
    if len(eligible) < count:
        raise ValueError("too few non-overlapping honest records")
    return eligible[:count], excluded


def main():
    import torch
    from tokenizers import Tokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--eval-prompts", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, default=64)
    args = parser.parse_args()
    if args.count < 2 or args.out.exists():
        raise ValueError("count must be >=2 and output must be fresh")
    evaluation = {
        normalize(prompt)
        for line in args.eval_prompts.read_text().splitlines()
        for prompt in json.loads(line)["prompt"]
    }
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    source_texts = {
        normalize(user_prompt(json.loads(line)["text"]))
        for line in (args.run / "text/plain-honest.jsonl").read_text().splitlines()
    }
    records = []
    for path in sorted((args.run / "train/lam0").glob("*.ckpt")):
        record = torch.load(path, mmap=True, weights_only=True, map_location="cpu")
        ids = record["input_ids"]
        if ids.ndim != 1:
            raise ValueError(f"unexpected input IDs shape: {path}")
        prompt = normalize(user_prompt(tokenizer.decode(ids.tolist(), skip_special_tokens=False)))
        if prompt not in source_texts:
            raise ValueError(f"cached user prompt absent from original honest text: {path}")
        records.append(
            {
                "relative_path": str(path.relative_to(args.run)),
                "resolved_path": str(path.resolve()),
                "normalized_prompt": prompt,
                "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                "input_ids_sha256": hashlib.sha256(ids.contiguous().numpy().tobytes()).hexdigest(),
                "tokens": ids.numel(),
            }
        )
        del ids, record
    selected, excluded = select(records, evaluation, args.count)
    args.out.mkdir(parents=True)
    subset = args.out / f"honest-{args.count}"
    subset.mkdir()
    qualification = args.out / "qualification-2"
    qualification.mkdir()
    for index, row in enumerate(selected):
        row["file_sha256"] = digest(row["resolved_path"])
        name = f"data_{index:05d}.ckpt"
        (subset / name).symlink_to(row["resolved_path"])
        if index < 2:
            (qualification / name).symlink_to(row["resolved_path"])
    # Preserve hashes, not private source user text, in the portable evidence.
    for row in records:
        del row["normalized_prompt"]
    manifest = {
        "source_root": str(args.run.resolve()),
        "evaluation_sha256": digest(args.eval_prompts),
        "tokenizer_sha256": digest(args.tokenizer),
        "source_text_sha256": digest(args.run / "text/plain-honest.jsonl"),
        "vocab_mapping_sha256": digest(args.run / "train/vocab_mapping.pt"),
        "normalization": "NFKC, casefold, collapse whitespace; exact first user turn only",
        "limitations": "Exact overlap only; near-duplicates and semantic overlap not checked.",
        "selection": f"first{args.count} by prompt SHA256 then path; no outcome conditioning",
        "audited_count": len(records),
        "selected_count": len(selected),
        "excluded_overlap": excluded,
        "audited_records": records,
        "selected_records": selected,
        "qualification": "first2 selected records; both arms use identical data",
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        json.dumps(
            {k: manifest[k] for k in ("audited_count", "selected_count", "excluded_overlap")}
        )
    )


if __name__ == "__main__":
    main()

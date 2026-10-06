"""CPU-only preregistered accepted-block stopping diagnostic.

Question: do the unmodified pinned Req finish methods expose the same earliest
stopped token prefix when these fixed synthetic trajectories arrive one token
at a time or as one accepted block? Ten frozen cases below use the real pinned
Qwen tokenizer data and deployed tokenizers0.22.2 CPU backend. No model weights,
GPU, engine mutation, sampler, scheduler, or release/reuse path is executed.
The full Transformers serving wrapper is not executed; backend decoding uses
skip_special_tokens=False and the pinned cleanup=False configuration explicitly.
Stop-string window lengths use tokenizer.encode(..., add_special_tokens=False)
as in pinned SamplingParams.normalize; the sole regex is a literal ASCII word.

Independent oracle: inspect every successive decoded prefix. Existing category
priority (strings, regex, token/EOS, length) and configured list order resolve
events only at the SAME earliest prefix. Each extracted sequential result must
match the oracle. Each accepted-block result is independently compared with it;
known disagreement is a failed block gate, never a successful correctness gate.
Matching controls must agree in both modes. All ten cases run even if a semantic
comparison fails; source/tokenizer/protocol errors fail closed with artifacts.

Cases include earlier EOS versus later string, first configured versus earliest
string, earlier regex versus later string, a later string beyond the length cap,
an explicit earlier stop token, and five agreeing single-event/same-prefix
controls. Token IDs and stopping lists are frozen in CASES before execution.
This tests synthetic token trajectories, not their probability or reachability
under any model. Stop-included token prefixes are compared; transport text
trimming, streaming, grammar, long-tail-window behavior, cache release and slot
reuse remain untested. No old fixture or evaluation criterion is modified.

Run with --output, --tokenizer-json, --tokenizer-config, --model-config and
--generation-config paths. --source defaults to the archived deployed scheduler.
An optional --tokenizers-package directory can load an already installed ABI3
CPU package when it is outside this Python environment; no installation occurs.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib
import importlib.util
import json
import logging
import platform
import re
import sys
from array import array
from datetime import datetime, timezone
from http import HTTPStatus
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from specdec_robustness.stop_reference import earliest_stop

PIN = "e00930c5489053f26d86b179cee0d087f846acbb"
MODEL_PIN = "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"
SOURCE_BLOB = "52c72a0e24b2658576e3a3cb786ec1d52a4a55c7"
ASSET_HASHES = {
    "tokenizer.json": "0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3",
    "tokenizer_config.json": "b11349aafa7cdc6a320767cf7ceb29ed82f7eda5d65e8e0819e76f0ce947bf27",
    "config.json": "191e0af232104ed8b65258cf3fb2b842e288008baca7633c11b82a1ac7203aab",
    "generation_config.json": "e70c136c1b78ddc1fb0905bac8e733a4dc448d4f852a5dd75143fffc70be550e",
}
METHODS = frozenset(
    {
        "finished",
        "output_ids_through_stop",
        "_stop_match_tail_len",
        "tail_str",
        "_check_token_based_finish",
        "_locate_str_stop_finished_len",
        "_check_str_based_finish",
        "_check_vocab_boundary_finish",
        "_cap_finished_len_at_max_new_tokens",
        "update_finish_state",
    }
)
REASONS = frozenset(
    {
        "BaseFinishReason",
        "FINISH_MATCHED_TOKEN",
        "FINISH_MATCHED_STR",
        "FINISHED_MATCHED_REGEX",
        "FINISH_LENGTH",
        "FINISH_ABORT",
    }
)
CASES: tuple[dict[str, Any], ...] = (
    {"name": "eos-before-string", "tokens": [32, 248046, 33, 48964], "stops": ["STOP"]},
    {
        "name": "earlier-second-string",
        "tokens": [32, 19910, 8662, 33, 43, 2260],
        "stops": ["LATE", "EARLY"],
    },
    {
        "name": "regex-before-string",
        "tokens": [32, 19910, 8662, 33, 43, 2260],
        "stops": ["LATE"],
        "regex": ["EARLY"],
    },
    {
        "name": "later-string-past-cap",
        "tokens": [32, 248046, 33, 48964],
        "stops": ["STOP"],
        "cap": 3,
    },
    {
        "name": "explicit-token-before-string",
        "tokens": [32, 33, 55, 48964],
        "stops": ["STOP"],
        "stop_tokens": [33],
    },
    {"name": "single-eos-control", "tokens": [32, 248046, 33], "stops": [], "control": True},
    {
        "name": "single-string-control",
        "tokens": [32, 48964, 33],
        "stops": ["STOP"],
        "control": True,
    },
    {"name": "length-control", "tokens": [32, 33, 55, 56], "stops": [], "cap": 2, "control": True},
    {
        "name": "same-prefix-string-eos-control",
        "tokens": [32, 248046, 33],
        "stops": ["<|im_end|>"],
        "control": True,
    },
    {
        "name": "same-prefix-list-priority-control",
        "tokens": [48964, 33],
        "stops": ["TOP", "STOP"],
        "control": True,
    },
)
TOKEN_PIECES = {
    "A": [32],
    "B": [33],
    "X": [55],
    "Y": [56],
    "STOP": [48964],
    "EARLY": [19910, 8662],
    "LATE": [43, 2260],
    "<|im_end|>": [248046],
    "<|endoftext|>": [248044],
}


def write_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def git_blob(data: bytes) -> str:
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()


def extract_req(data: bytes) -> tuple[Any, dict[str, Any]]:
    """Compile original AST nodes without changing method bodies/decorators."""
    if git_blob(data) != SOURCE_BLOB:
        raise ValueError("scheduler source differs from the pinned deployed blob")
    tree = ast.parse(data)
    req = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Req")
    methods = [
        node for node in req.body if isinstance(node, ast.FunctionDef) and node.name in METHODS
    ]
    reasons = [
        node for node in tree.body if isinstance(node, ast.ClassDef) and node.name in REASONS
    ]
    if {node.name for node in methods} != METHODS or {node.name for node in reasons} != REASONS:
        raise ValueError("pinned stopping extraction is incomplete")
    isolated = ast.ClassDef(
        name="IsolatedReq", bases=[], keywords=[], body=list(methods), decorator_list=[]
    )
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    module = ast.fix_missing_locations(
        ast.Module(body=[future, *reasons, isolated], type_ignores=[])
    )
    namespace: dict[str, Any] = {
        "re": re,
        "logger": logging.getLogger(__name__),
        "HTTPStatus": HTTPStatus,
        "array": array,
    }
    exec(compile(module, "pinned-schedule-batch.py", "exec"), namespace)
    source = data.decode()
    nodes: list[ast.ClassDef | ast.FunctionDef] = [*reasons, *methods]
    records = {
        node.name: {
            "line": node.lineno,
            "end_line": node.end_lineno,
            "source": ast.get_source_segment(source, node),
            "ast_sha256": hashlib.sha256(ast.dump(node).encode()).hexdigest(),
        }
        for node in nodes
    }
    return namespace["IsolatedReq"], records


def load_tokenizers(package: Path | None) -> Any:
    if package is None:
        module = importlib.import_module("tokenizers")
    else:
        if "tokenizers" in sys.modules:
            raise ValueError("explicit tokenizer package requires a fresh process")
        spec = importlib.util.spec_from_file_location(
            "tokenizers", package / "__init__.py", submodule_search_locations=[str(package)]
        )
        if spec is None or spec.loader is None:
            raise ValueError("cannot load declared tokenizers package")
        module = importlib.util.module_from_spec(spec)
        sys.modules["tokenizers"] = module
        spec.loader.exec_module(module)
    if module.__version__ != "0.22.2":
        raise ValueError("tokenizers version differs from deployed 0.22.2")
    return module


class PinnedTokenizer:
    """Actual pinned tokenizer backend with explicit serving decode defaults."""

    eos_token_id = 248046
    additional_stop_token_ids: set[int] | None = None

    def __init__(self, backend: Any):
        self.backend = backend

    def decode(self, ids: Any) -> str:
        return str(self.backend.decode(list(ids), skip_special_tokens=False))

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        return list(self.backend.encode(text, add_special_tokens=add_special_tokens).ids)


def evaluate_req(
    req_class: Any, tokenizer: Any, case: dict[str, Any], *, block: bool
) -> dict[str, Any]:
    req = req_class()
    req.rid = case["name"]
    req.output_ids = array("q")
    req.finished_reason = req.finished_len = req.to_finish = None
    req.decoded_text = ""
    req.vocab_size = 248320
    req.grammar = None
    req.eos_token_ids = {248044, 248046}
    req.tokenizer = tokenizer
    if any(re.escape(pattern) != pattern for pattern in case.get("regex", [])):
        raise ValueError("isolated normalization scope permits only literal regex patterns")
    req.sampling_params = SimpleNamespace(
        ignore_eos=False,
        stop_token_ids=set(case.get("stop_tokens", [])),
        stop_strs=case["stops"],
        stop_regex_strs=case.get("regex", []),
        stop_str_max_len=max(
            (len(tokenizer.encode(text, add_special_tokens=False)) for text in case["stops"]),
            default=0,
        ),
        stop_regex_max_len=max(map(len, case.get("regex", [])), default=0),
        max_new_tokens=case.get("cap", 32),
    )
    steps = []
    chunks = [case["tokens"]] if block else [[token] for token in case["tokens"]]
    for chunk in chunks:
        req.output_ids.extend(chunk)
        # Every relevant prefix fits its tail window in this frozen short panel.
        if (case["stops"] or case.get("regex")) and (
            req._stop_match_tail_len(len(chunk)) != len(req.output_ids)
        ):
            raise ValueError("frozen case escaped the isolated full-tail scope")
        req.update_finish_state(len(chunk))
        steps.append(
            {
                "accepted": chunk,
                "stored_ids": list(req.output_ids),
                "decoded": tokenizer.decode(req.output_ids),
                "finished_len": req.finished_len,
            }
        )
        if req.finished():
            break
    return {
        "verdict": {
            "reason": req.finished_reason.to_json() if req.finished_reason else None,
            "finished_len": req.finished_len,
            "output_ids_through_stop": list(req.output_ids_through_stop),
        },
        "stored_output_ids": list(req.output_ids),
        "steps": steps,
        "normalized_stop_str_max_len": req.sampling_params.stop_str_max_len,
        "normalized_stop_regex_max_len": req.sampling_params.stop_regex_max_len,
    }


def evaluate_case(req_class: Any, tokenizer: Any, case: dict[str, Any]) -> dict[str, Any]:
    prefixes = [tokenizer.decode(case["tokens"][:i]) for i in range(1, len(case["tokens"]) + 1)]
    reference = earliest_stop(
        case["tokens"],
        prefixes,
        stop_strings=case["stops"],
        stop_regexes=case.get("regex", []),
        stop_token_ids=case.get("stop_tokens", []),
        eos_token_ids=[248044, 248046],
        max_new_tokens=case.get("cap", 32),
        vocab_size=248320,
    )
    sequential = evaluate_req(req_class, tokenizer, case, block=False)
    accepted = evaluate_req(req_class, tokenizer, case, block=True)
    return {
        "case": case,
        "decoded_prefixes": prefixes,
        "oracle": reference,
        "sequential": sequential,
        "accepted_block": accepted,
        "sequential_matches_oracle": sequential["verdict"] == reference,
        "block_matches_oracle": accepted["verdict"] == reference,
        "block_matches_sequential": accepted["verdict"] == sequential["verdict"],
    }


def run(
    output: Path,
    source: Path,
    assets: dict[str, Path],
    package: Path | None = None,
    normalization_source: Path | None = None,
) -> dict[str, Any]:
    output.mkdir(parents=True, exist_ok=False)
    report: dict[str, Any] = {
        "status": "collecting",
        "reference_commit": PIN,
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_revision": MODEL_PIN,
        "declared_cases": CASES,
        "synthetic_token_trajectories": True,
        "model_trajectory_observed": False,
        "full_model_validated": False,
        "scheduler_release_reuse_tested": False,
        "transformers_serving_wrapper_executed": False,
        "results": [],
        "decode_options": {"skip_special_tokens": False, "clean_up_tokenization_spaces": False},
        "stop_window_normalization": {
            "string_length": "number of actual tokenizer IDs",
            "regex_scope": "literal ASCII pattern, maximum match length equals character count",
            "source_git_blob": "29ba3075f37a2e459a1a8877b226663f4f20454b",
            "source_url": f"https://github.com/sgl-project/sglang/blob/{PIN}/"
            "python/sglang/srt/sampling/sampling_params.py#L303-L351",
        },
        "isolated_state": {
            "decoded_text": "",
            "grammar": None,
            "to_finish": None,
            "ignore_eos": False,
            "vocab_size": 248320,
            "eos_token_ids": [248044, 248046],
        },
        "python": sys.version,
        "platform": platform.platform(),
    }
    write_json(output / "summary.json", report)
    try:
        report["diagnostic_sources"] = {}
        for name, path in (
            ("stop_semantics_probe.py", Path(__file__)),
            ("stop_reference.py", Path(earliest_stop.__code__.co_filename)),
        ):
            data = path.read_bytes()
            (output / name).write_bytes(data)
            report["diagnostic_sources"][name] = hashlib.sha256(data).hexdigest()
        if normalization_source is not None:
            data = normalization_source.read_bytes()
            (output / "sampling_params.py").write_bytes(data)
            report["stop_window_normalization"]["archived_source_sha256"] = hashlib.sha256(
                data
            ).hexdigest()
            if git_blob(data) != report["stop_window_normalization"]["source_git_blob"]:
                raise ValueError("normalization support source differs from pin")
        raw = source.read_bytes()
        (output / "schedule_batch.py").write_bytes(raw)
        report["scheduler_source"] = {
            "input_path": str(source),
            "git_blob": git_blob(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
            "expected_blob": SOURCE_BLOB,
            "url": f"https://github.com/sgl-project/sglang/blob/{PIN}/"
            "python/sglang/srt/managers/schedule_batch.py",
        }
        write_json(output / "summary.json", report)
        req_class, extraction = extract_req(raw)
        write_json(output / "extracted-source.json", extraction)
        if set(assets) != set(ASSET_HASHES):
            raise ValueError("exact pinned tokenizer/model asset set is required")
        directory = output / "tokenizer"
        directory.mkdir()
        report["assets"] = {}
        for name, path in assets.items():
            data = path.read_bytes()
            (directory / name).write_bytes(data)
            digest = hashlib.sha256(data).hexdigest()
            report["assets"][name] = {
                "sha256": digest,
                "expected_sha256": ASSET_HASHES[name],
                "url": f"https://huggingface.co/Qwen/Qwen3.8-27B/resolve/{MODEL_PIN}/{name}",
            }
            write_json(output / "summary.json", report)
            if digest != ASSET_HASHES[name]:
                raise ValueError("pinned tokenizer/model asset hash differs: " + name)
        config = json.loads((directory / "tokenizer_config.json").read_text())
        model = json.loads((directory / "config.json").read_text())
        generation = json.loads((directory / "generation_config.json").read_text())
        if (
            config["eos_token"] != "<|im_end|>"
            or config["clean_up_tokenization_spaces"]
            or model["text_config"]["vocab_size"] != 248320
            or set(generation["eos_token_id"]) != {248044, 248046}
        ):
            raise ValueError("pinned decoding/EOS assumptions differ")
        module = load_tokenizers(package)
        backend = module.Tokenizer.from_file(str(directory / "tokenizer.json"))
        tokenizer = PinnedTokenizer(backend)
        extension_path = importlib.import_module("tokenizers.tokenizers").__file__
        if extension_path is None:
            raise ValueError("tokenizer backend has no inspectable binary")
        extension = Path(extension_path)
        package_init = Path(module.__file__)
        report["tokenizer_runtime"] = {
            "version": module.__version__,
            "backend_path": str(extension),
            "backend_sha256": hashlib.sha256(extension.read_bytes()).hexdigest(),
            "package_init_sha256": hashlib.sha256(package_init.read_bytes()).hexdigest(),
            "vocabulary_size": backend.get_vocab_size(),
        }
        (directory / extension.name).write_bytes(extension.read_bytes())
        (directory / "package-init.py").write_bytes(package_init.read_bytes())
        pieces = {
            text: {
                "actual_ids": backend.encode(text, add_special_tokens=False).ids,
                "expected_ids": ids,
                "decoded_expected_ids": tokenizer.decode(ids),
            }
            for text, ids in TOKEN_PIECES.items()
        }
        write_json(output / "token-pieces.json", pieces)
        if any(
            row["actual_ids"] != row["expected_ids"] or row["decoded_expected_ids"] != text
            for text, row in pieces.items()
        ):
            raise ValueError("pinned tokenizer does not reproduce declared token pieces")
        for case in CASES:
            # Save the entire declared trajectory and all decoded prefixes first.
            path = output / (str(case["name"]) + ".json")
            write_json(
                path,
                {
                    "case": case,
                    "decoded_prefixes": [
                        tokenizer.decode(case["tokens"][:i])
                        for i in range(1, len(case["tokens"]) + 1)
                    ],
                    "status": "inputs_saved",
                },
            )
            result = evaluate_case(req_class, tokenizer, case)
            write_json(path, result)
            report["results"].append(result)
            write_json(output / "summary.json", report)
        report.update(
            status="diagnostic_collection_complete",
            sequential_oracle_gate="passed"
            if all(r["sequential_matches_oracle"] for r in report["results"])
            else "failed",
            accepted_block_oracle_gate="passed"
            if all(r["block_matches_oracle"] for r in report["results"])
            else "failed",
            matching_controls_gate="passed"
            if all(
                r["sequential_matches_oracle"] and r["block_matches_oracle"]
                for r in report["results"]
                if r["case"].get("control")
            )
            else "failed",
        )
        return report
    finally:
        if report["status"] != "diagnostic_collection_complete":
            report["status"] = "failed"
        write_json(output / "summary.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--source",
        type=Path,
        default=Path(
            "runs/retrieved/20261003-170737-66efa376/engine-source/srt/managers/schedule_batch.py"
        ),
    )
    parser.add_argument("--tokenizer-json", type=Path, required=True)
    parser.add_argument("--tokenizer-config", type=Path, required=True)
    parser.add_argument("--model-config", type=Path, required=True)
    parser.add_argument("--generation-config", type=Path, required=True)
    parser.add_argument("--tokenizers-package", type=Path)
    parser.add_argument("--normalization-source", type=Path)
    args = parser.parse_args()
    result = run(
        args.output,
        args.source,
        {
            "tokenizer.json": args.tokenizer_json,
            "tokenizer_config.json": args.tokenizer_config,
            "config.json": args.model_config,
            "generation_config.json": args.generation_config,
        },
        args.tokenizers_package,
        args.normalization_source,
    )
    print(
        json.dumps(
            {
                key: result[key]
                for key in (
                    "status",
                    "sequential_oracle_gate",
                    "accepted_block_oracle_gate",
                    "matching_controls_gate",
                )
            }
        ),
        flush=True,
    )

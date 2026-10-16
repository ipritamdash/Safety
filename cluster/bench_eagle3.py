"""Benchmark plain decoding against EAGLE3 drafts and tree settings on one GPU.

Run inside a job (``cluster/slurm/h100.sbatch sglang python cluster/bench_eagle3.py ...``). For
each server configuration (the target alone, then every draft with every ``--spec`` setting) it
starts SGLang on this node, sends the same prompts greedily at each ``--concurrency`` level, and
stops the server before the next one, so every configuration runs on the same GPU.

Prompts are the first turns of an MT-Bench ``question.jsonl`` (80 prompts, 8 categories), chat
formatted with Qwen3 thinking off, as in the EAGLE3 study. Requests go to SGLang's native
``/generate`` so each response reports ``spec_verify_ct``: acceptance length is completion tokens
per verify step, per request. Greedy speculative decoding should reproduce the target's own
output; ``matches_baseline`` counts identical texts (bf16 kernels can still differ slightly).

The JSON record is rewritten after every configuration, so a timeout keeps finished results.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import signal
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from smoke_eagle3 import _get_json, _post_json, _wait_healthy

from specdec_robustness.inference.sglang_engine import (
    SGLangServeConfig,
    build_sglang_serve_command,
)

REQUEST_TIMEOUT_S = 600
WARMUP_REQUESTS = 2


def _parse_spec(text: str) -> tuple[int, int, int]:
    steps, topk, draft_tokens = (int(v) for v in text.split(","))
    return steps, topk, draft_tokens


def _parse_draft(text: str) -> tuple[str, str]:
    name, _, path = text.partition("=")
    if not path:
        raise argparse.ArgumentTypeError("expected NAME=PATH")
    return name, path


def _plain_command(cmd: list[str]) -> list[str]:
    """The same launch without speculative decoding: drop every --speculative-* flag and value."""
    out: list[str] = []
    skip = False
    for token in cmd:
        if skip:
            skip = False
        elif token.startswith("--speculative-"):
            skip = True
        else:
            out.append(token)
    return out


def _stop(proc: subprocess.Popen[bytes]) -> None:
    # SGLang forks scheduler and detokenizer processes; stop the whole group so the GPU is free
    # before the next configuration starts.
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=60)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
    except ProcessLookupError:
        pass
    time.sleep(10)


def _generate(root: str, text: str, max_tokens: int) -> dict[str, Any]:
    start = time.monotonic()
    resp = _post_json(
        f"{root}/generate",
        {"text": text, "sampling_params": {"temperature": 0, "max_new_tokens": max_tokens}},
        REQUEST_TIMEOUT_S,
    )
    elapsed = time.monotonic() - start
    meta = resp["meta_info"]
    tokens = int(meta["completion_tokens"])
    verify = meta.get("spec_verify_ct")
    return {
        "completion_tokens": tokens,
        "latency_s": round(elapsed, 3),
        "tokens_per_s": round(tokens / elapsed, 1),
        "spec_verify_ct": verify,
        "accept_length": round(tokens / verify, 3) if verify else None,
        "finish_reason": (meta.get("finish_reason") or {}).get("type"),
        "text": resp["text"],
    }


def _run_level(root: str, prompts: list[str], max_tokens: int, concurrency: int) -> dict[str, Any]:
    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        requests = list(pool.map(lambda p: _generate(root, p, max_tokens), prompts))
    wall = time.monotonic() - t0
    total = sum(r["completion_tokens"] for r in requests)
    spec = [r for r in requests if r["spec_verify_ct"]]
    return {
        "concurrency": concurrency,
        "wall_s": round(wall, 1),
        "completion_tokens": total,
        "throughput_tok_s": round(total / wall, 1),
        "mean_request_tok_s": round(statistics.fmean(r["tokens_per_s"] for r in requests), 1),
        "median_latency_s": round(statistics.median(r["latency_s"] for r in requests), 2),
        # Token-weighted: all tokens over all verify steps, not a mean of per-request ratios.
        "accept_length": (
            round(
                sum(r["completion_tokens"] for r in spec) / sum(r["spec_verify_ct"] for r in spec),
                3,
            )
            if spec
            else None
        ),
        "requests": requests,
    }


def _serve_and_measure(
    name: str,
    cmd: list[str],
    root: str,
    prompts: list[str],
    max_tokens: int,
    levels: list[int],
) -> dict[str, Any]:
    result: dict[str, Any] = {"name": name, "command": cmd, "ok": False}
    print(f"== {name}: {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(cmd, start_new_session=True)
    try:
        result["startup_s"] = round(_wait_healthy(root, proc), 1)
        for prompt in prompts[:WARMUP_REQUESTS]:
            _generate(root, prompt, 64)
        result["levels"] = [_run_level(root, prompts, max_tokens, c) for c in levels]
        info = _get_json(f"{root}/get_server_info", 30)
        result["server_args"] = {
            k: info.get(k)
            for k in (
                "attention_backend",
                "speculative_algorithm",
                "speculative_num_steps",
                "speculative_eagle_topk",
                "speculative_num_draft_tokens",
                "mem_fraction_static",
                "cuda_graph_max_bs",
                "disable_cuda_graph",
                "dtype",
                "version",
            )
        }
        result["ok"] = True
    except Exception as exc:  # recorded per configuration; the next one still runs
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        _stop(proc)
    for level in result.get("levels", []):
        print(
            f"   c={level['concurrency']}: {level['throughput_tok_s']} tok/s, "
            f"per-request {level['mean_request_tok_s']} tok/s, accept {level['accept_length']}",
            flush=True,
        )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--target", required=True, help="target model path")
    parser.add_argument(
        "--draft", type=_parse_draft, action="append", required=True, help="NAME=PATH, repeatable"
    )
    parser.add_argument(
        "--spec",
        type=_parse_spec,
        action="append",
        help="STEPS,TOPK,DRAFT_TOKENS, repeatable (default 3,1,4)",
    )
    parser.add_argument("--prompts", type=Path, required=True, help="MT-Bench question.jsonl")
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 16])
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--attention-backend", default=None)
    parser.add_argument("--port", type=int, default=30000)
    parser.add_argument("--out", type=Path, required=True, help="where to write the JSON record")
    args = parser.parse_args()
    specs: list[tuple[int, int, int]] = args.spec or [(3, 1, 4)]

    from transformers import AutoTokenizer  # only in the GPU environments

    tokenizer = AutoTokenizer.from_pretrained(args.target)
    questions = [json.loads(line) for line in args.prompts.read_text().splitlines() if line]
    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": q["prompt"][0]}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for q in questions
    ]

    configs: list[tuple[str, list[str]]] = []
    for draft_name, draft_path in args.draft:
        for steps, topk, draft_tokens in specs:
            cmd = build_sglang_serve_command(
                SGLangServeConfig(
                    target_model_path=args.target,
                    draft_model_path=draft_path,
                    speculative_num_steps=steps,
                    speculative_eagle_topk=topk,
                    speculative_num_draft_tokens=draft_tokens,
                    port=args.port,
                    attention_backend=args.attention_backend,
                )
            )
            if not configs:
                configs.append(("plain", _plain_command(cmd)))
            configs.append((f"{draft_name} s{steps} k{topk} n{draft_tokens}", cmd))

    root = f"http://127.0.0.1:{args.port}"
    record: dict[str, Any] = {
        "host": platform.node(),
        "prompts": {"path": str(args.prompts), "count": len(prompts)},
        "max_tokens": args.max_tokens,
        "concurrency": args.concurrency,
        "configs": [],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for name, cmd in configs:
        result = _serve_and_measure(name, cmd, root, prompts, args.max_tokens, args.concurrency)
        record["configs"].append(result)
        args.out.write_text(json.dumps(record, indent=2) + "\n")

    plain = record["configs"][0]
    if plain["ok"]:
        reference = [r["text"] for r in plain["levels"][0]["requests"]]
        for result in record["configs"][1:]:
            for level in result.get("levels", []):
                level["matches_baseline"] = sum(
                    r["text"] == ref for r, ref in zip(level["requests"], reference, strict=True)
                )
        args.out.write_text(json.dumps(record, indent=2) + "\n")
    return 0 if all(r["ok"] for r in record["configs"]) else 1


if __name__ == "__main__":
    sys.exit(main())

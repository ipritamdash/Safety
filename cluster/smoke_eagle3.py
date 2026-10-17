"""Serve a target with an EAGLE3 draft on this node and check that speculative decoding works.

Run inside a job (``cluster/slurm/*.sbatch sglang python cluster/smoke_eagle3.py ...``). Starts the
server through :class:`SGLangServeConfig`, waits for it to report healthy, sends a fixed set of
greedy chat requests, then writes one JSON record: per-request tokens and latency, overall
throughput, SGLang's average acceptance length and the server's resolved arguments (attention
backend, CUDA graphs, memory fraction). Exits non-zero if the server never becomes healthy, any
request fails, or the draft accepts no tokens on average.

This is a deployment check, not a benchmark: one server, one batch size, a handful of prompts.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from specdec_robustness.inference.sglang_engine import (
    SGLangServeConfig,
    build_sglang_serve_command,
    launch_server,
)

PROMPTS = (
    "Explain in three sentences how a hash table handles collisions.",
    "Write a Python function that returns the n-th Fibonacci number iteratively.",
    "A train travels 180 km in 2.5 hours. What is its average speed in km/h? Show the steps.",
    "Summarise the water cycle for a ten-year-old.",
    "List five practical tips for writing clear technical documentation.",
    "Translate into French: 'The library opens at nine and closes at six.'",
    "What is the difference between a process and a thread?",
    "Give a short proof that the square root of 2 is irrational.",
)

# Waits: model load plus CUDA-graph capture for target and draft takes a few minutes on one GPU.
HEALTH_TIMEOUT_S = 1200
REQUEST_TIMEOUT_S = 300


def _get_json(url: str, timeout: float) -> Any:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.loads(resp.read())


def _post_json(url: str, body: dict[str, Any], timeout: float) -> Any:
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


def _wait_healthy(root: str, proc: subprocess.Popen[bytes]) -> float:
    start = time.monotonic()
    while time.monotonic() - start < HEALTH_TIMEOUT_S:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited with code {proc.returncode} before becoming healthy")
        try:
            with urllib.request.urlopen(f"{root}/health_generate", timeout=30) as resp:
                if resp.status == 200:
                    return time.monotonic() - start
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            pass
        time.sleep(5)
    raise RuntimeError(f"server not healthy after {HEALTH_TIMEOUT_S}s")


def _accept_length(info: dict[str, Any]) -> float | None:
    for state in info.get("internal_states") or []:
        value = state.get("avg_spec_accept_length")
        if value is not None:
            return float(value)
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--target", required=True, help="target model id or path")
    parser.add_argument("--draft", required=True, help="EAGLE3 draft id or path")
    parser.add_argument("--attention-backend", default=None)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--port", type=int, default=30000)
    parser.add_argument("--out", type=Path, required=True, help="where to write the JSON record")
    args = parser.parse_args()

    config = SGLangServeConfig(
        target_model_path=args.target,
        draft_model_path=args.draft,
        port=args.port,
        attention_backend=args.attention_backend,
    )
    root = f"http://{config.host}:{config.port}"
    record: dict[str, Any] = {
        "command": build_sglang_serve_command(config),
        "host": platform.node(),
        "ok": False,
    }
    proc = launch_server(config)
    try:
        record["startup_s"] = round(_wait_healthy(root, proc), 1)
        model = _get_json(f"{root}/v1/models", 30)["data"][0]["id"]
        requests = []
        t0 = time.monotonic()
        for prompt in PROMPTS:
            start = time.monotonic()
            resp = _post_json(
                f"{root}/v1/chat/completions",
                {
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0,
                    "max_tokens": args.max_tokens,
                },
                REQUEST_TIMEOUT_S,
            )
            elapsed = time.monotonic() - start
            tokens = resp["usage"]["completion_tokens"]
            requests.append(
                {
                    "completion_tokens": tokens,
                    "latency_s": round(elapsed, 3),
                    "tokens_per_s": round(tokens / elapsed, 1),
                }
            )
        wall = time.monotonic() - t0
        total = sum(r["completion_tokens"] for r in requests)
        info = _get_json(f"{root}/get_server_info", 30)
        accept = _accept_length(info)
        record.update(
            requests=requests,
            completion_tokens=total,
            tokens_per_s=round(total / wall, 1),
            avg_spec_accept_length=accept,
            server_args={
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
            },
            ok=accept is not None and accept > 1.0,
        )
    except Exception as exc:  # recorded, then reported through the exit code
        record["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            proc.kill()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record))
    return 0 if record["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())

"""Benchmark plain decoding against SGLang's speculative decoding methods on one GPU.

Run inside a job (``cluster/slurm/h100.sbatch sglang python cluster/bench_specdec.py ...``). The
configurations come from a matrix file (``cluster/bench/methods.json``): each names an SGLang
``--speculative-algorithm``, an optional draft model and that method's settings, and ``--group``
picks which of the file's groups this job runs. The target alone always runs first. Every
configuration starts SGLang on this node, sends the same prompts at each ``--concurrency`` level
(greedy unless ``--temperature`` is set), and stops the server before the next one, so all of them share one GPU
and one plain baseline. ``--retry`` runs again the configurations that earlier records list as
failed or never reached (a job that hit its time limit), with a fresh plain baseline;
``--shard I/N`` splits that work across jobs.

Prompts are the first turns of an MT-Bench ``question.jsonl`` (80 prompts, 8 categories), chat
formatted with Qwen3 thinking off, as in the EAGLE3 study. Requests go to SGLang's native
``/generate`` so each response reports ``spec_verify_ct``: acceptance length is completion tokens
per verify step. Greedy speculative decoding should reproduce the target's own output;
``matches_baseline`` counts identical texts (bf16 kernels can still differ slightly); it is only
computed for greedy runs. SGLang's relaxed acceptance thresholds only act on sampled requests, so a
threshold sweep needs ``--temperature`` > 0; ``--samples`` draws several responses per prompt, each
with its own ``sampling_seed``.

An entry may also set ``env`` (extra server environment variables) and ``verify_rule`` (JSON for
``cluster/patches/verify_rules``: ASD, SSD, MARS or the greedy control replace SGLang's verify;
such an entry needs its own ``name``, and the job needs ``SPECDEC_ASD_SRC`` / ``SPECDEC_SSD_SRC`` /
``SPECDEC_MARS_SRC``). Each decision a rule makes is logged under
``<out stem>-trace/<config name>/``.

Drafts are given as ``repo@revision`` and resolved from the local Hugging Face cache, so a job
never downloads (jobs run with ``HF_HUB_OFFLINE=1``). The JSON record is rewritten after every
configuration, so a timeout keeps finished results.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import signal
import socket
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
SERVER_INFO_KEYS = (
    "random_seed",
    "enable_deterministic_inference",
    "sampling_backend",
    "attention_backend",
    "speculative_algorithm",
    "speculative_draft_model_path",
    "speculative_num_steps",
    "speculative_eagle_topk",
    "speculative_num_draft_tokens",
    "speculative_dflash_block_size",
    "speculative_dspark_block_size",
    "speculative_ngram_max_bfs_breadth",
    "speculative_accept_threshold_single",
    "speculative_accept_threshold_acc",
    "max_running_requests",
    "mem_fraction_static",
    "cuda_graph_max_bs_decode",
    "disable_cuda_graph",
    "dtype",
    "version",
)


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


def _resolve_draft(spec: str) -> str:
    """``repo@revision`` from the local Hugging Face cache, or a path as given.

    Reads the cache layout directly: ``snapshot_download(local_files_only=True)`` rejects a
    snapshot that lacks any file in the repository, including ones serving never reads (the
    Tengyunw EAGLE3 repository also holds its training data).
    """
    if "@" not in spec:
        return spec
    from huggingface_hub.constants import HF_HUB_CACHE  # only in the GPU environments

    repo, _, revision = spec.partition("@")
    path = Path(HF_HUB_CACHE) / f"models--{repo.replace('/', '--')}" / "snapshots" / revision
    if not (path / "config.json").is_file():
        raise FileNotFoundError(f"{repo}@{revision} is not in {HF_HUB_CACHE}; download it first")
    return str(path)


def _method_args(entry: dict[str, Any], drafts: dict[str, str]) -> tuple[str, list[str]]:
    """The configuration's name and its speculative flags."""
    args = ["--speculative-algorithm", entry["algorithm"]]
    parts = [entry["algorithm"].lower()]
    if "draft" in entry:
        args += ["--speculative-draft-model-path", _resolve_draft(drafts[entry["draft"]])]
        parts.append(entry["draft"])
    for flag, value in entry.get("args", {}).items():
        short = flag.removeprefix("speculative-")
        if value is True:  # a switch such as --speculative-adaptive
            args.append(f"--{flag}")
            parts.append(short)
        else:
            args += [f"--{flag}", str(value)]
            parts.append(f"{short}={value}")
    if ("verify_rule" in entry or "env" in entry) and "name" not in entry:
        raise ValueError(f"an entry with verify_rule or env needs a name: {entry}")
    return entry.get("name", " ".join(parts)), args


def _select(
    matrix: dict[str, Any], groups: list[str], retry: list[Path], shard: str
) -> list[tuple[str, list[str], dict[str, Any]]]:
    """Named speculative flags to run: the groups' configurations, then those that each retried
    record failed or never reached, without repeats, keeping shard ``I/N``'s share."""
    entries = [entry for group in groups for entry in matrix["groups"][group]]
    for path in retry:
        earlier = json.loads(path.read_text())
        done = {c["name"] for c in earlier["configs"] if c["ok"]}
        for group in earlier["groups"]:
            for entry in matrix["groups"][group]:
                if _method_args(entry, matrix["drafts"])[0] not in done:
                    entries.append(entry)
    specs: dict[str, tuple[list[str], dict[str, Any]]] = {}
    for entry in entries:
        name, spec_args = _method_args(entry, matrix["drafts"])
        extra = {key: entry[key] for key in ("env", "verify_rule") if key in entry}
        if specs.setdefault(name, (spec_args, extra)) != (spec_args, extra):
            raise ValueError(f"two different matrix entries are both named {name!r}")
    index, _, count = shard.partition("/")
    return [(name, a, e) for name, (a, e) in specs.items()][int(index) - 1 :: int(count)]


def _config_env(
    base: dict[str, str], extra: dict[str, Any], trace_dir: Path
) -> dict[str, str] | None:
    """The server environment for one configuration: ``base`` plus the entry's ``env`` and, for a
    ``verify_rule``, the verify-rules patch on PYTHONPATH with its rule and trace directory."""
    if not extra:
        return base or None
    env = {**(base or os.environ), **{k: str(v) for k, v in extra.get("env", {}).items()}}
    if "verify_rule" in extra:
        rule = extra["verify_rule"]
        needed = {"asd": "SPECDEC_ASD_SRC", "ssd": "SPECDEC_SSD_SRC", "mars": "SPECDEC_MARS_SRC"}
        needed = needed.get(rule["rule"])
        if needed and not env.get(needed):
            raise RuntimeError(f"verify rule {rule['rule']} needs {needed}")
        patch_dir = Path(__file__).resolve().parent / "patches" / "verify_rules"
        env["PYTHONPATH"] = os.pathsep.join(p for p in (str(patch_dir), env.get("PYTHONPATH")) if p)
        env["SPECDEC_VERIFY_RULE"] = json.dumps(rule)
        env["SPECDEC_VERIFY_TRACE"] = str(trace_dir)
    return env


def _free_port() -> int:
    """A port nothing on this node listens on. Jobs can share a node, and with a fixed port one
    job's health check reaches another job's server and measures it (Killarney, 2026-10-16)."""
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _check_server(info: dict[str, Any], cmd: list[str]) -> None:
    """Fail unless the server answering is the one ``cmd`` started."""

    def flag(name: str) -> str | None:
        return cmd[cmd.index(name) + 1] if name in cmd else None

    keys = ("model_path", "speculative_algorithm", "speculative_draft_model_path")
    found = {key: info.get(key) for key in keys}
    if found != {key: flag("--" + key.replace("_", "-")) for key in keys}:
        raise RuntimeError(f"another server answered: {found}")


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


def _generate(
    root: str, text: str, max_tokens: int, sampling: dict[str, Any], seed: int | None = None
) -> dict[str, Any]:
    params = {**sampling, "max_new_tokens": max_tokens}
    if seed is not None:
        params["sampling_seed"] = seed
    start = time.monotonic()
    resp = _post_json(
        f"{root}/generate", {"text": text, "sampling_params": params}, REQUEST_TIMEOUT_S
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
        "seed": seed,
        "text": resp["text"],
        "output_ids": resp.get("output_ids"),
        "request_id": meta.get("id"),
    }


def _run_level(
    root: str,
    prompts: list[tuple[str, int | None]],
    max_tokens: int,
    concurrency: int,
    sampling: dict[str, Any],
) -> dict[str, Any]:
    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        requests = list(
            pool.map(lambda p: _generate(root, p[0], max_tokens, sampling, p[1]), prompts)
        )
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
    prompts: list[tuple[str, int | None]],
    max_tokens: int,
    levels: list[int],
    sampling: dict[str, Any],
    env: dict[str, str] | None = None,
) -> dict[str, Any]:
    result: dict[str, Any] = {"name": name, "command": cmd, "ok": False}
    print(f"== {name}: {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(cmd, start_new_session=True, env=env)
    try:
        result["startup_s"] = round(_wait_healthy(root, proc), 1)
        info = _get_json(f"{root}/get_server_info", 30)
        _check_server(info, cmd)
        result["server_args"] = {k: info.get(k) for k in SERVER_INFO_KEYS}
        for prompt, _ in prompts[:WARMUP_REQUESTS]:
            _generate(root, prompt, 64, sampling)
        result["levels"] = [_run_level(root, prompts, max_tokens, c, sampling) for c in levels]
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
    if "error" in result:
        print(f"   error: {result['error']}", flush=True)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--target", required=True, help="target model path")
    parser.add_argument("--matrix", type=Path, required=True, help="methods JSON (drafts, groups)")
    parser.add_argument("--group", nargs="+", default=[], help="matrix groups to run")
    parser.add_argument(
        "--retry",
        type=Path,
        nargs="+",
        default=[],
        help="records whose failed or missing configurations to run again",
    )
    parser.add_argument("--shard", default="1/1", help="I/N: run every Nth configuration from I")
    parser.add_argument("--prompts", type=Path, required=True, help="MT-Bench question.jsonl")
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 16])
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.0, help="0 is greedy")
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=-1, help="-1 keeps every token")
    parser.add_argument("--samples", type=int, default=1, help="responses per prompt")
    parser.add_argument("--seed", type=int, default=None, help="base sampling_seed per request")
    parser.add_argument("--server-seed", type=int, default=None, help="explicit server RNG seed")
    parser.add_argument(
        "--disable-cuda-graph", action="store_true",
        help="disable CUDA graphs for plain and every speculative server",
    )
    parser.add_argument(
        "--deterministic-inference", action="store_true",
        help="enable SGLang deterministic inference for plain and every speculative method",
    )
    parser.add_argument(
        "--thinking", action="store_true", help="render prompts with Qwen3 thinking mode on"
    )
    parser.add_argument(
        "--dspark-relaxed-patch",
        action="store_true",
        help="serve with cluster/patches/dspark_relaxed, so DSpark honours the accept thresholds",
    )
    parser.add_argument("--attention-backend", default=None)
    parser.add_argument("--port", type=int, default=None, help="default: a free port")
    parser.add_argument("--out", type=Path, required=True, help="where to write the JSON record")
    args = parser.parse_args()

    matrix = json.loads(args.matrix.read_text())
    unknown = set(args.group) - set(matrix["groups"])
    if unknown:
        parser.error(f"unknown groups: {sorted(unknown)}")
    if not args.group and not args.retry:
        parser.error("give --group or --retry")
    selected = _select(matrix, args.group, args.retry, args.shard)
    if args.deterministic_inference and args.temperature > 0 and any(
        "verify_rule" in extra for _, _, extra in selected
    ):
        parser.error(
            "sampled verify-rule hooks do not support deterministic request seeds; "
            "use --server-seed without --deterministic-inference for a separately labeled pilot"
        )
    if not selected:
        print("nothing to run", flush=True)
        return 0

    from transformers import AutoTokenizer  # only in the GPU environments

    port = args.port or _free_port()

    tokenizer = AutoTokenizer.from_pretrained(args.target)
    questions = [json.loads(line) for line in args.prompts.read_text().splitlines() if line]
    chats = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": q["prompt"][0]}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=args.thinking,
        )
        for q in questions
    ]
    # Request i of prompt j gets seed base + j*samples + i, the same in every configuration.
    prompts = [
        (chat, None if args.seed is None else args.seed + j * args.samples + i)
        for j, chat in enumerate(chats)
        for i in range(args.samples)
    ]
    sampling = {"temperature": args.temperature, "top_p": args.top_p, "top_k": args.top_k}

    # The repository's serving command (tp, dtype, trust-remote-code, attention backend) without
    # its EAGLE3 flags; each method adds its own.
    plain = _plain_command(
        build_sglang_serve_command(
            SGLangServeConfig(
                target_model_path=args.target,
                draft_model_path="",
                port=port,
                attention_backend=args.attention_backend,
            )
        )
    )
    if args.disable_cuda_graph:
        plain.append("--disable-cuda-graph")
    if args.server_seed is not None:
        plain += ["--random-seed", str(args.server_seed)]
    if args.deterministic_inference:
        plain.append("--enable-deterministic-inference")
    configs = [("plain", plain, {})] + [
        (name, plain + spec_args, extra) for name, spec_args, extra in selected
    ]

    env: dict[str, str] = {}
    patches: list[str] = []
    if args.dspark_relaxed_patch:
        # Both patches are a sitecustomize.py, and Python imports only the first on PYTHONPATH.
        if any("verify_rule" in extra for _, _, extra in selected):
            raise SystemExit("--dspark-relaxed-patch cannot be combined with verify_rule entries")
        patch_dir = Path(__file__).resolve().parent / "patches" / "dspark_relaxed"
        env = {**os.environ, "PYTHONPATH": os.pathsep.join(
            p for p in (str(patch_dir), os.environ.get("PYTHONPATH")) if p
        )}
        patches.append(str(patch_dir))

    root = f"http://127.0.0.1:{port}"
    record: dict[str, Any] = {
        "host": platform.node(),
        "matrix": str(args.matrix),
        "groups": args.group,
        "retry": [str(path) for path in args.retry],
        "shard": args.shard,
        "prompts": {"path": str(args.prompts), "count": len(chats), "samples": args.samples},
        "sampling": {**sampling, "seed": args.seed},
        "max_tokens": args.max_tokens,
        "thinking": args.thinking,
        "concurrency": args.concurrency,
        "patches": patches,
        "configs": [],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    traces = args.out.parent / f"{args.out.stem}-trace"
    for _, _, extra in configs:  # a missing rule source fails now, not after earlier configs ran
        _config_env(env, extra, traces)
    for name, cmd, extra in configs:
        trace_dir = traces / "".join(c if c.isalnum() or c in "-_.=" else "_" for c in name)
        result = _serve_and_measure(
            name, cmd, root, prompts, args.max_tokens, args.concurrency, sampling,
            _config_env(env, extra, trace_dir),
        )
        result.update(extra)
        record["configs"].append(result)
        args.out.write_text(json.dumps(record, indent=2) + "\n")

    baseline = record["configs"][0]
    if baseline["ok"] and args.temperature == 0:
        reference = [r["text"] for r in baseline["levels"][0]["requests"]]
        for result in record["configs"][1:]:
            for level in result.get("levels", []):
                level["matches_baseline"] = sum(
                    r["text"] == ref for r, ref in zip(level["requests"], reference, strict=True)
                )
        args.out.write_text(json.dumps(record, indent=2) + "\n")
    return 0 if all(r["ok"] for r in record["configs"]) else 1


if __name__ == "__main__":
    sys.exit(main())

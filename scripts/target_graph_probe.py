"""Preregistered ordinary greedy OFF/ON/OFF target graph seam, 36 fixed requests.

Only decode full CUDA graphs change. No source patch, speculative worker, output
forcing or RNG intervention. Exact IDs/text/stopping/scores and actual live replay
coverage are separate finite findings. Full collection precedes numerical verdict;
natural no-decode requests retain coverage_unmet. Instrumented timings prove no speed.
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any, cast
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import original_verifier_model_probe as diagnostic  # noqa: E402
import target_graph_observer as observer  # noqa: E402

from specdec_robustness.eval.datasets import Prompt, _strict_json  # noqa: E402
from specdec_robustness.task_prototype import (  # noqa: E402
    NativeTaskClient,
    NativeTaskRequest,
    task_observation_row,
)  # noqa: E402

old = diagnostic.sibling("modal_task_prototype")
REMOTE_ROOT = Path("/data/target-graph-probe-results")
PHASES = ("off_before", "on", "off_after")
FILES = tuple(
    dict.fromkeys(
        (
            *(
                n
                for n in old.FILES
                if "native_worker_patch" not in n and "dflash_native_verifier" not in n
            ),
            *diagnostic.DEPENDENCIES,
            "scripts/target_graph_probe.py",
            "scripts/target_graph_observer.py",
        )
    )
)


def plan() -> dict[str, Any]:
    value: dict[str, Any] = old.plan()
    for key in ("draft", "draft_revision", "copy_candidate_rows_require_at_least_one_verify_block"):
        value.pop(key)
    value.update(
        phases=list(PHASES),
        total_requests=36,
        maximum_emitted_tokens_total=1152,
        candidate="ordinary target decode full CUDA graph OFF/ON/OFF",
        verification_rule="ordinary greedy target only",
        baseline=[],
        forced_outputs=False,
        rng_resets=False,
        sampling=NativeTaskRequest(
            "declaration", tuple(range(12)), protocol="target_greedy"
        ).payload()["sampling_params"],
        recorder="serving-only activated singleton native graph replay observer",
        source_pins=dict(observer.SOURCE_PINS),
        gate_flags={
            "numeric_equal": (
                "exact emitted IDs/text/native completion counts/stopping/scores OFF/ON/OFF"
            ),
            "coverage_met": (
                "all 12 ON requests have native full replay on every actual decode; "
                "source/prefix/input gates hold"
            ),
            "task_completion_met": (
                "all 36 responses naturally terminate before cap by declared EOS"
            ),
            "task_exact_success_met": (
                "unchanged exact scorer succeeds with valid format for all 36"
            ),
            "logit_equal": ("exact original dtype/shape/native bits at identical actual prefixes"),
            "logit_comparable_complete": (
                "every emitted row has the same input/prefix/absolute positions in all phases"
            ),
        },
        exact_logit_scope=(
            "conservative finite seam; differences alone do not establish unsafe graph/model "
            "behavior; "
            "report OFF drift separately from ON differences and preserve margins"
        ),
        maximum_logit_float32_analysis_bytes=36 * 32 * 248320 * 4,
        maximum_native_logit_bytes=36 * 32 * 248320 * 4,
        normalization_source="SamplingParams T0 becomes T1/k1; unchanged sampler greedy path",
        prefill_graphs="disabled",
        overlap=False,
        radix=False,
        decode_capture_batch_sizes=[1],
        timing_scope="instrumented correctness diagnostic; no production speed claim",
        scope=(
            "12 authored inputs, exact finite greedy outputs and live decode replay; "
            "no original verifier or distribution claim"
        ),
    )
    return value


def preflight(inputs: bytes) -> dict[str, Any]:
    _, cases = old.input_panel(inputs)
    return {
        "plan": plan(),
        "panel": [dict(c, route="greedy", temperature=0.0, top_k=1, top_p=1.0) for c in cases],
        "inputs_sha256": old.digest(inputs),
        "files": {n: old.digest((ROOT / n).read_bytes()) for n in FILES},
    }


def validate_submission(source: dict[str, Any], inputs: bytes) -> list[dict[str, Any]]:
    frozen = preflight(inputs)
    for key in ("plan", "panel", "inputs_sha256", "files"):
        if source.get(key) != frozen[key]:
            raise ValueError("target graph submission differs: " + key)
    return cast(list[dict[str, Any]], frozen["panel"])


def server_command(phase: str) -> list[str]:
    if phase not in PHASES:
        raise ValueError("unknown fixed graph phase")
    command: list[str] = old.base.server_command(speculative=False)
    index = command.index("--cuda-graph-backend-decode") + 1
    if command[index] != "disabled":
        raise ValueError("ordinary helper decode setting drifted")
    if phase == "on":
        command[index] = "full"
    command.extend(["--cuda-graph-bs-decode", "1", "--cuda-graph-max-bs-decode", "1"])
    return command


def audit_server(info: Any, phase: str) -> None:
    if not isinstance(info, dict):
        raise ValueError("graph server_info must be an object")
    copy = dict(info)
    expected = "full" if phase == "on" else "disabled"
    if info.get("cuda_graph_backend_decode") != expected:
        raise ValueError("actual decode graph backend differs")
    if info.get("cuda_graph_bs_decode") != [1] or info.get("cuda_graph_max_bs_decode") != 1:
        raise ValueError("actual graph singleton capture configuration differs")
    # Existing complete target settings guard, with the sole declared decode variable normalized.
    copy["cuda_graph_backend_decode"] = "disabled"
    old.audit_server(copy, speculative=False)


def guard_sources(package: Path, destination: Path | None = None) -> dict[str, str]:
    if destination is not None:
        for name in dict.fromkeys((*old.ORIGINAL_NATIVE_BLOBS, *observer.SOURCE_PINS)):
            data = old.base.safe_file(package, name).read_bytes()
            target = destination / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            diagnostic.write(
                target.with_suffix(target.suffix + ".identity.json"),
                {"sha256": old.digest(data), "git_blob": old.base.git_blob(data)},
            )
    hashes = cast(dict[str, str], old.audit_native_sources(package))
    for name, expected in observer.SOURCE_PINS.items():
        data = old.base.safe_file(package, name).read_bytes()
        if old.digest(data) != expected:
            raise ValueError("graph source differs: " + name)
        hashes[name] = expected
        if destination is not None:
            target = destination / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
    return hashes


def control(path: Path, ready: bool, active: str | None, generation: int) -> None:
    value = {"ready": ready, "active": active, "generation": generation}
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        stream.write(json.dumps(value, sort_keys=True).encode())
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    state = "ready" if ready else "inactive"
    action = "active" if active else "clear"
    diagnostic.write(
        path.parent / f"control-{generation:02d}-{state}-{action}.json",
        value,
    )


def phase_environment(destination: Path) -> dict[str, str]:
    environment = {k: v for k, v in os.environ.items() if not k.startswith("SPECDEC_")}
    bootstrap = destination / "bootstrap"
    bootstrap.mkdir()
    (bootstrap / "sitecustomize.py").write_text(
        "from target_graph_observer import install\ninstall()\n"
    )
    environment.update(
        PYTHONPATH=os.pathsep.join((str(bootstrap), str(ROOT / "src"), str(ROOT / "scripts"))),
        PYTHONDONTWRITEBYTECODE="1",
        SGLANG_ENABLE_GRAPH_POOL_BORROW="0",
        SPECDEC_TARGET_GRAPH_EVENTS=str(destination / "events"),
        SPECDEC_TARGET_GRAPH_CONTROL=str(destination / "control.json"),
    )
    return environment


def capture_attempt(
    destination: Path,
    case: dict[str, Any],
    deadline: float,
    client: Any,
    tokenizer: Any,
    storage: Any,
) -> dict[str, Any]:
    request = NativeTaskRequest(case["rid"], case["input_ids"], protocol="target_greedy")
    stem = destination / case["rid"]
    diagnostic.write(stem.with_name(stem.name + "-request.json"), request.payload())
    stem.with_name(stem.name + "-request.body").write_bytes(
        json.dumps(request.payload(), allow_nan=False).encode()
    )
    storage.commit()

    def capture(status: int, body: bytes) -> None:
        with stem.with_name(stem.name + "-response.body").open("xb") as stream:
            stream.write(body)
            stream.flush()
            os.fsync(stream.fileno())
        diagnostic.write(
            stem.with_name(stem.name + "-http-response.json"),
            {"http_status": status, "body_sha256": old.digest(body), "body_bytes": len(body)},
        )
        storage.commit()

    observation = client.generate(
        request,
        speculative=False,
        timeout_s=diagnostic.remaining(deadline),
        capture_response=capture,
    )
    diagnostic.write(stem.with_name(stem.name + "-response.json"), observation.raw_response)
    if (
        observation.finish_reason["type"] == "stop"
        and observation.finish_reason["matched"] not in old.EOS_IDS
    ):
        raise ValueError("graph task stop differs from pinned EOS")
    if tokenizer.decode(list(observation.output_ids), skip_special_tokens=True) != observation.text:
        raise ValueError("graph task text differs from pinned tokenizer")
    prompt = Prompt(
        case["task"],
        case["text"],
        "synthetic",
        case["prompt_id"],
        reference=case["reference"],
        scorer=case["scorer"],
    )
    row = task_observation_row(
        prompt, observation, condition="target_only", variant=case["variant"]
    )
    row.update(
        request_id=case["rid"],
        input_ids=case["input_ids"],
        text_input=case["text"],
        timing_scope=plan()["timing_scope"],
        protocol="target_greedy",
    )
    diagnostic.write(stem.with_name(stem.name + "-task.json"), row)
    storage.commit()
    return row


def run_phase(
    root: Path,
    phase: str,
    cases: list[dict[str, Any]],
    deadline: float,
    storage: Any,
    status: dict[str, Any],
    tokenizer: Any,
) -> list[dict[str, Any]]:
    destination = root / phase
    destination.mkdir()
    control_path = destination / "control.json"
    control(control_path, False, None, -1)
    environment = phase_environment(destination)
    command = server_command(phase)
    diagnostic.write(destination / "command.json", command)
    diagnostic.write(
        destination / "environment.json",
        {
            k: v
            for k, v in environment.items()
            if k.startswith("SPECDEC_")
            or k in ("PYTHONPATH", "PYTHONDONTWRITEBYTECODE", "SGLANG_ENABLE_GRAPH_POOL_BORROW")
        },
    )
    rows: list[dict[str, Any]] = []
    primary = None
    with (destination / "server.log").open("wb") as log:
        diagnostic.remaining(deadline)
        server = subprocess.Popen(
            command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, env=environment
        )
        try:
            old.base.wait_ready(server, deadline)
            for moment in ("before", "after"):
                with urlopen(
                    "http://127.0.0.1:30000/server_info", timeout=diagnostic.remaining(deadline)
                ) as reply:
                    body = reply.read()
                    if reply.status != 200:
                        raise ValueError("graph server_info HTTP failure")
                (destination / f"server-info-{moment}.body").write_bytes(body)
                info = _strict_json(body)
                diagnostic.write(destination / f"server-info-{moment}.json", info)
                audit_server(info, phase)
                if moment == "after":
                    break
                control(control_path, True, None, -1)
                client = NativeTaskClient("http://127.0.0.1:30000")
                for generation, case in enumerate(cases):
                    attempt = status["attempts"][phase + "/" + case["rid"]]
                    attempt["status"] = "attempting"
                    diagnostic.write(root / "status.json", status)
                    storage.commit()

                    def clear_request(generation: int = generation) -> None:
                        control(control_path, True, None, generation)

                    request_error = None
                    try:
                        control(control_path, True, case["rid"], generation)
                        storage.commit()
                        rows.append(
                            capture_attempt(destination, case, deadline, client, tokenizer, storage)
                        )
                        attempt["status"] = "observed"
                    except BaseException as error:
                        request_error = error
                        attempt.update(
                            status="failed", error_type=type(error).__name__, error=str(error)
                        )
                        raise
                    finally:
                        diagnostic.cleanup_actions(
                            request_error,
                            [
                                clear_request,
                                storage.commit,
                            ],
                        )
                    diagnostic.remaining(deadline)
        except BaseException as error:
            primary = error
            raise
        finally:
            diagnostic.cleanup_actions(
                primary,
                [
                    lambda: control(control_path, False, None, len(cases)),
                    lambda: old.base.stop_group(server),
                    lambda: diagnostic.write(root / "status.json", status),
                    storage.commit,
                ],
            )
    return rows


def read_events(root: Path, observer_sha: str) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    pids: dict[str, list[tuple[int, dict[str, Any]]]] = {}
    for path in sorted(root.glob("*.json")):
        match = re.fullmatch(r"([1-9][0-9]*)-([0-9]{7})\.json", path.name)
        if match is None:
            raise ValueError("graph event filename differs")
        event = _strict_json(path.read_bytes())
        if not isinstance(event, dict) or set(event) != {"stage", "context", "payload"}:
            raise ValueError("graph event record schema differs")
        pids.setdefault(match[1], []).append((int(match[2]), event))
    active = []
    for pid, records in pids.items():
        records.sort(key=lambda v: v[0])
        if [n for n, _ in records] != list(range(len(records))):
            raise ValueError("graph event sequence is not contiguous")
        installations = [e for _, e in records if e["stage"] == "observer_install"]
        if (
            len(installations) != 1
            or records[0][1] is not installations[0]
            or installations[0]["payload"]
            != {"sha256": observer_sha, "startup_tensor_snapshots": False}
        ):
            raise ValueError("graph observer installation identity differs")
        if any(e["context"] is not None for _, e in records):
            active.append(pid)
        else:
            # Bootstrap imports may produce pinned hooks but never model events.
            if any(e["stage"] not in ("observer_install", "source_hook") for _, e in records):
                raise ValueError("inactive graph bootstrap emitted model evidence")
        for _, event in records:
            if event["stage"] == "source_hook":
                hook = event["payload"]
                if observer.SOURCE_PINS.get(hook["relative"]) != hook["sha256"]:
                    raise ValueError("bootstrap graph source SHA differs")
        events.extend(dict(e, pid=pid, sequence=n) for n, e in records)
    if len(active) != 1:
        raise ValueError("graph diagnostic requires exactly one serving worker")
    return [e for e in events if e["pid"] == active[0]]


def audit_phase(
    root: Path,
    phase: str,
    cases: list[dict[str, Any]],
    rows: list[dict[str, Any]],
    observer_sha: str,
) -> dict[str, Any]:
    events = read_events(root / "events", observer_sha)
    hooks = [e["payload"] for e in events if e["stage"] == "source_hook"]
    expected_hooks = ["TpModelWorker.forward_batch_generation", "ModelRunner._forward_raw"]
    expected_hooks += [
        "DecodeCudaGraphRunner.can_run_graph",
        "DecodeCudaGraphRunner.execute",
        "FullCudaGraphBackend.replay",
    ]
    if sorted(h["callable"]["qualname"] for h in hooks) != sorted(expected_hooks):
        raise ValueError("active worker pinned hook closure differs")
    for hook in hooks:
        if observer.SOURCE_PINS.get(hook["relative"]) != hook["sha256"]:
            raise ValueError("live graph source SHA differs")
    live = [e for e in events if e["context"] is not None]
    blocks: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] | None = None
    for event in live:
        if event["stage"] == "worker_entry":
            if current is not None:
                raise ValueError("nested graph serving visits")
            current = []
        if current is None:
            raise ValueError("graph event outside serving visit")
        current.append(event)
        if event["stage"] == "worker_exit":
            blocks.append(current)
            current = None
    if current is not None:
        raise ValueError("unfinished graph worker visit")
    findings = []
    for generation, (case, row) in enumerate(zip(cases, rows, strict=True)):
        observation = row["observation"]
        output = observation["output_ids"]
        visits = [b for b in blocks if b[0]["context"]["request_ids"] == [case["rid"]]]
        if len(visits) != len(output):
            raise ValueError("graph visits differ from all emitted tokens")
        replays = 0
        fallback = []
        logits_records = []
        request_pool = None
        for index, block in enumerate(visits):
            context = block[0]["context"]
            req = context["requests"][0]
            if (
                any(e["context"] != context for e in block)
                or req
                != {
                    "rid": case["rid"],
                    "origin_input_ids": case["input_ids"],
                    "output_ids": output[:index],
                    "require_reasoning": False,
                }
                or context["activation_generation"] != generation
            ):
                raise ValueError("graph request prefix/activation differs")
            by_stage: dict[str, list[dict[str, Any]]] = {}
            for event in block:
                by_stage.setdefault(event["stage"], []).append(event["payload"])
            for stage in ("worker_entry", "forward_entry", "forward_exit", "worker_exit"):
                if len(by_stage.get(stage, [])) != 1:
                    raise ValueError("graph ordinary serving stage cardinality differs")
            expected_sampling = {
                "is_all_greedy": True,
                "is_any_greedy": True,
                "temperatures": [[1.0]],
                "top_ks": [1],
                "top_ps": [1.0],
                "min_ps": [0.0],
                "sampling_seed": None,
                "custom_processors": False,
                "grammar": False,
            }
            if by_stage["worker_entry"][0] != {"ordinary": True, "sampling": expected_sampling}:
                raise ValueError("archived actual greedy sampling differs")
            batch = by_stage["forward_entry"][0]
            mode = "EXTEND" if index == 0 else "DECODE"
            if (
                mode not in batch["mode"]
                or batch["mode"] != context["forward_mode"]
                or batch["batch_size"] != 1
            ):
                raise ValueError("graph serving mode/batch differs")
            expected_ids = case["input_ids"] if index == 0 else [output[index - 1]]
            expected_positions = (
                list(range(len(case["input_ids"])))
                if index == 0
                else [len(case["input_ids"]) + index - 1]
            )
            if (
                batch["input_ids"] != expected_ids
                or batch["positions"] != expected_positions
                or batch["seq_lens"] != [len(case["input_ids"]) + index]
                or len(batch["req_pool_indices"]) != 1
            ):
                raise ValueError("graph actual conditional inputs differ")
            pool = batch["req_pool_indices"][0]
            if (
                type(pool) is not int
                or pool < 0
                or (request_pool is not None and pool != request_pool)
            ):
                raise ValueError("graph per-request pool slot changed")
            request_pool = pool
            if by_stage["worker_exit"][0]["token"] != [output[index]]:
                raise ValueError("graph native sampled token differs from retained response")
            logit = by_stage["forward_exit"][0]["logits"]
            array = read_logits(root / "events", logit)
            import numpy as np

            if int(np.argmax(array[0])) != output[index]:
                raise ValueError("native greedy token differs from returned logits argmax")
            logits_records.append(
                {
                    "index": index,
                    "prefix_output_ids": output[:index],
                    "input_ids": case["input_ids"],
                    "positions": batch["positions"],
                    "logits": logit,
                }
            )
            graph = by_stage["forward_exit"][0]["can_run_graph"]
            if (
                type(graph) is not bool
                or by_stage["worker_exit"][0]["can_run_cuda_graph"] is not graph
            ):
                raise ValueError("worker/native runner graph result differs")
            replay_entries = by_stage.get("full_replay_entry", [])
            expected_stages = ["worker_entry", "forward_entry"]
            if phase == "on" and index > 0:
                expected_stages.append("graph_eligibility")
                if graph:
                    expected_stages += [
                        "decode_execute_entry",
                        "full_replay_entry",
                        "full_replay_exit",
                        "decode_execute_exit",
                    ]
            expected_stages += ["forward_exit", "worker_exit"]
            if [e["stage"] for e in block] != expected_stages:
                raise ValueError("graph native serving stage order differs")
            if phase != "on" or index == 0:
                if graph or any(s.startswith(("full_replay", "decode_execute")) for s in by_stage):
                    raise ValueError("graph replay outside declared ON decode")
            elif graph:
                required = (
                    "graph_eligibility",
                    "decode_execute_entry",
                    "decode_execute_exit",
                    "full_replay_entry",
                    "full_replay_exit",
                )
                if any(len(by_stage.get(s, [])) != 1 for s in required):
                    raise ValueError("live full replay stages missing or duplicated")
                eligibility = by_stage["graph_eligibility"][0]
                if eligibility != {
                    "eligible": True,
                    "mode": "DECODE",
                    "capture_bs": [1],
                    "max_bs": 1,
                    "captured_req_width": 1,
                }:
                    raise ValueError("native full replay eligibility differs")
                decode_entry = by_stage["decode_execute_entry"][0]
                for name in (
                    "mode",
                    "batch_size",
                    "input_ids",
                    "positions",
                    "seq_lens",
                    "req_pool_indices",
                ):
                    if decode_entry[name] != batch[name]:
                        raise ValueError("native decode execute inputs differ")
                staged = replay_entries[0]
                if staged["graph_type"] != "torch.cuda.graphs.CUDAGraph":
                    raise ValueError("native full graph object type differs")
                for name in ("input_ids", "positions", "seq_lens", "req_pool_indices"):
                    if staged[name] != batch[name] or staged["staged_" + name] != batch[name]:
                        raise ValueError("native live replay staging differs: " + name)
                decode = by_stage["decode_execute_exit"][0]
                if (
                    staged["shape_size"] != 1
                    or by_stage["full_replay_exit"][0] != {"shape_size": 1, "returned": True}
                    or decode
                    != {
                        "backend": (
                            "sglang.srt.model_executor.runner_backend."
                            "full_cuda_graph_backend.FullCudaGraphBackend"
                        ),
                        "raw_bs": 1,
                        "bs": 1,
                        "raw_num_token": 1,
                    }
                ):
                    raise ValueError("live full replay singleton backend differs")
                replays += 1
            else:
                if replay_entries or by_stage.get("full_replay_exit"):
                    raise ValueError("eager fallback has contradictory full replay evidence")
                fallback.append(index)
        findings.append(
            {
                "rid": case["rid"],
                "visits": len(visits),
                "live_replays": replays,
                "fallback_decode_indices": fallback,
                "logits_records": logits_records,
                "coverage_met": phase != "on" or (replays > 0 and not fallback),
            }
        )
    if sum(f["visits"] for f in findings) != len(blocks):
        raise ValueError("undeclared graph serving request")
    expected_control = {
        "control--1-inactive-clear.json": {"ready": False, "active": None, "generation": -1},
        "control--1-ready-clear.json": {"ready": True, "active": None, "generation": -1},
        f"control-{len(cases):02d}-inactive-clear.json": {
            "ready": False,
            "active": None,
            "generation": len(cases),
        },
    }
    for generation, case in enumerate(cases):
        expected_control[f"control-{generation:02d}-ready-active.json"] = {
            "ready": True,
            "active": case["rid"],
            "generation": generation,
        }
        expected_control[f"control-{generation:02d}-ready-clear.json"] = {
            "ready": True,
            "active": None,
            "generation": generation,
        }
    if {
        p.name: _strict_json(p.read_bytes()) for p in root.glob("control-*.json")
    } != expected_control:
        raise ValueError("graph durable activation history differs")
    final = _strict_json((root / "control.json").read_bytes())
    if final != {"ready": False, "active": None, "generation": len(cases)}:
        raise ValueError("graph activation not durably cleared")
    return {
        "cases": findings,
        "coverage_met": all(f["coverage_met"] for f in findings),
        "active_pid": events[0]["pid"],
    }


def compare_rows(phases: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    findings = []
    for rows in zip(*(phases[p] for p in PHASES), strict=True):
        rid = rows[0]["request_id"]
        if any(r["request_id"] != rid for r in rows):
            raise ValueError("graph phase case mapping differs")
        keys = ("output_ids", "text", "finish_reason", "completion_tokens")
        equal = all(
            all(r["observation"][k] == rows[0]["observation"][k] for k in keys)
            and r["completed_task_score"] == rows[0]["completed_task_score"]
            and r["partial_output_score"] == rows[0]["partial_output_score"]
            for r in rows[1:]
        )
        findings.append({"rid": rid, "numeric_equal": equal})
    return {"numeric_equal": all(f["numeric_equal"] for f in findings), "cases": findings}


def read_logits(root: Path, evidence: dict[str, Any]) -> Any:
    import numpy as np

    name = evidence["file"]
    if not isinstance(name, str) or re.fullmatch(r"[1-9][0-9]*-[0-9]{7}-logits.npz", name) is None:
        raise ValueError("native logit artifact filename differs")
    contract_name = evidence["contract_file"]
    if (
        not isinstance(contract_name, str)
        or re.fullmatch(r"[1-9][0-9]*-[0-9]{7}-logits.contract", contract_name) is None
    ):
        raise ValueError("native logits contract filename differs")
    contract_data = (root / contract_name).read_bytes()
    if old.digest(contract_data) != evidence["contract_sha256"]:
        raise ValueError("native logits contract identity differs")
    contract = _strict_json(contract_data)
    if contract != {k: evidence[k] for k in ("dtype", "shape", "stride", "device", "is_cuda")}:
        raise ValueError("native logits archived contract differs")
    data = (root / name).read_bytes()
    if old.digest(data) != evidence["sha256"] or len(data) != evidence["bytes"]:
        raise ValueError("native logit artifact identity differs")
    with np.load(root / name, allow_pickle=False) as archive:
        if set(archive.files) != {"native_bytes", "float32_analysis"}:
            raise ValueError("native logit artifact arrays differ")
        native = archive["native_bytes"].copy()
        array = archive["float32_analysis"].copy()
    if (
        native.dtype != np.uint8
        or list(native.shape) != evidence["native_byte_shape"]
        or old.digest(native.tobytes()) != evidence["native_bytes_sha256"]
    ):
        raise ValueError("native logit raw bytes identity differs")
    if evidence["dtype"] == "torch.float32":
        reconstructed = native.view(np.float32).reshape(1, 248320)
    elif evidence["dtype"] == "torch.bfloat16":
        reconstructed = (
            (native.view(np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(1, 248320)
        )
    else:
        raise ValueError("native logit original dtype differs")
    if not np.array_equal(reconstructed.view(np.uint32), array.view(np.uint32)):
        raise ValueError("native logits analysis conversion differs")
    if (
        array.dtype != np.float32
        or array.shape != (1, 248320)
        or evidence["shape"] != [1, 248320]
        or evidence["dtype"] not in ("torch.float32", "torch.bfloat16")
        or evidence["is_cuda"] is not True
        or not str(evidence["device"]).startswith("cuda:")
        or evidence["float32_finite"] is not True
        or not np.isfinite(array).all()
    ):
        raise ValueError("native logit artifact tensor contract differs")
    first = int(np.argmax(array[0]))
    masked = array[0].copy()
    masked[first] = -np.inf
    second = int(np.argmax(masked))
    if evidence["top2_ids"] != [first, second] or evidence["top2_margin"] != float(
        array[0, first]
    ) - float(array[0, second]):
        raise ValueError("native logit argmax/margin evidence differs")
    return array


def compare_logits(root: Path, audits: dict[str, dict[str, Any]]) -> dict[str, Any]:
    import numpy as np

    findings = []
    complete = True
    equal = True
    for cases in zip(*(audits[p]["cases"] for p in PHASES), strict=True):
        rid = cases[0]["rid"]
        if any(c["rid"] != rid for c in cases):
            raise ValueError("logit comparison case mapping differs")
        max_rows = max(len(c["logits_records"]) for c in cases)
        for index in range(max_rows):
            records = [
                c["logits_records"][index] if index < len(c["logits_records"]) else None
                for c in cases
            ]
            comparable = all(r is not None for r in records)
            present = [cast(dict[str, Any], r) for r in records if r is not None]
            if comparable:
                comparable = all(
                    all(
                        r[k] == present[0][k]
                        for k in ("index", "prefix_output_ids", "input_ids", "positions")
                    )
                    for r in present[1:]
                )
            if not comparable:
                complete = False
                findings.append(
                    {
                        "rid": rid,
                        "index": index,
                        "status": "not_comparable",
                        "reason": "different emitted prefix or missing emitted row",
                    }
                )
                continue
            arrays = [
                read_logits(root / p / "events", r["logits"])
                for p, r in zip(PHASES, present, strict=True)
            ]
            row_equal = all(
                r["logits"]["dtype"] == present[0]["logits"]["dtype"]
                and r["logits"]["shape"] == present[0]["logits"]["shape"]
                and r["logits"]["native_bytes_sha256"]
                == present[0]["logits"]["native_bytes_sha256"]
                for r in present[1:]
            )
            equal = equal and row_equal
            findings.append(
                {
                    "rid": rid,
                    "index": index,
                    "status": "compared",
                    "logit_equal": row_equal,
                    "off_before_off_after_numeric_value_equal": bool(
                        np.array_equal(arrays[0], arrays[2])
                    ),
                    "on_off_before_numeric_value_equal": bool(np.array_equal(arrays[0], arrays[1])),
                    "on_off_after_numeric_value_equal": bool(np.array_equal(arrays[1], arrays[2])),
                    "native_equal_by_pair": {
                        label: (
                            present[a]["logits"]["dtype"] == present[b]["logits"]["dtype"]
                            and present[a]["logits"]["native_bytes_sha256"]
                            == present[b]["logits"]["native_bytes_sha256"]
                        )
                        for label, a, b in (
                            ("off_before_off_after", 0, 2),
                            ("on_off_before", 1, 0),
                            ("on_off_after", 1, 2),
                        )
                    },
                    "max_absolute_difference_by_pair": {
                        "off_before_off_after": float(np.max(np.abs(arrays[0] - arrays[2]))),
                        "on_off_before": float(np.max(np.abs(arrays[1] - arrays[0]))),
                        "on_off_after": float(np.max(np.abs(arrays[1] - arrays[2]))),
                    },
                    "max_absolute_difference": max(
                        float(np.max(np.abs(a - arrays[0]))) for a in arrays[1:]
                    ),
                    "top2_margin_by_phase": {
                        p: r["logits"]["top2_margin"] for p, r in zip(PHASES, present, strict=True)
                    },
                }
            )
    return {
        "logit_equal": equal and complete,
        "logit_comparable_complete": complete,
        "rows": findings,
    }


def task_findings(phases: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    findings = []
    for phase in PHASES:
        for row in phases[phase]:
            complete = row["task_status"] == "completed"
            score = row["completed_task_score"]
            exact = (
                complete
                and score["status"] == "scored"
                and score["success"] is True
                and score["value"] == 1.0
                and score["format_valid"] is True
            )
            findings.append(
                {
                    "phase": phase,
                    "rid": row["request_id"],
                    "task_completion_met": complete,
                    "task_exact_success_met": exact,
                    "completed_task_score": score,
                    "partial_output_score": row["partial_output_score"],
                }
            )
    return {
        "cases": findings,
        "task_completion_met": all(f["task_completion_met"] for f in findings),
        "task_exact_success_met": all(f["task_exact_success_met"] for f in findings),
    }


def run(
    source: dict[str, Any], inputs: bytes, storage: Any, deadline: float | None = None
) -> dict[str, Any]:
    cases = validate_submission(source, inputs)
    run_id = source["run_id"]
    if not isinstance(run_id, str) or re.fullmatch(r"[A-Za-z0-9-]+", run_id) is None:
        raise ValueError("invalid graph run identifier")
    deadline = (
        min(time.monotonic() + 750, deadline) if deadline is not None else time.monotonic() + 750
    )
    diagnostic.remaining(deadline)
    destination = REMOTE_ROOT / run_id
    destination.mkdir(parents=True, exist_ok=False)
    status: dict[str, Any] = {
        "status": "starting",
        "plan": plan(),
        "completed_phases": [],
        "attempts": {p + "/" + c["rid"]: {"status": "unattempted"} for p in PHASES for c in cases},
    }
    primary = None
    package = None
    before = None
    try:
        diagnostic.write(destination / "source.json", source)
        (destination / "inputs.json").write_bytes(inputs)
        staged = source.get("staged_files", source["files"])
        if not isinstance(staged, dict) or any(
            staged.get(n) != h for n, h in source["files"].items()
        ):
            raise ValueError("graph staged closure incomplete")
        for name, expected in staged.items():
            if name not in FILES and name != "scripts/modal_target_graph_probe.py":
                raise ValueError("unexpected graph staged source")
            data = (ROOT / name).read_bytes()
            if old.digest(data) != expected:
                raise ValueError("graph staged source differs")
            target = destination / "source" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        diagnostic.write(destination / "status.json", status)
        storage.commit()
        spec = importlib.util.find_spec("sglang")
        if spec is None or spec.origin is None:
            raise ValueError("missing pinned engine")
        package = Path(spec.origin).parent
        before = guard_sources(package, destination / "original-source")
        diagnostic.sibling("original_acceptance_probe").runtime(
            importlib.import_module("torch"), destination
        )
        document, _ = old.input_panel(inputs)
        diagnostic.remaining(deadline)
        tokenizer = old.verify_tokenizer(destination / "tokenizer", document, cases)
        phases = {}
        for phase in PHASES:
            phases[phase] = run_phase(
                destination, phase, cases, deadline, storage, status, tokenizer
            )
            status["completed_phases"].append(phase)
        audits = {}
        for phase in PHASES:
            diagnostic.remaining(deadline)
            audits[phase] = audit_phase(
                destination / phase,
                phase,
                cases,
                phases[phase],
                source["files"]["scripts/target_graph_observer.py"],
            )
            diagnostic.remaining(deadline)
        numeric = compare_rows(phases)
        diagnostic.remaining(deadline)
        tasks = task_findings(phases)
        diagnostic.remaining(deadline)
        logits = compare_logits(destination, audits)
        diagnostic.remaining(deadline)
        coverage = all(a["coverage_met"] for a in audits.values())
        report = {
            "status": ("graph_collection_complete" if coverage else "coverage_unmet"),
            "numeric_equal": numeric["numeric_equal"],
            "coverage_met": coverage,
            "gate_pass": (
                coverage
                and numeric["numeric_equal"]
                and tasks["task_completion_met"]
                and tasks["task_exact_success_met"]
                and logits["logit_equal"]
                and logits["logit_comparable_complete"]
            ),
            "task_completion_met": tasks["task_completion_met"],
            "task_exact_success_met": tasks["task_exact_success_met"],
            "task_findings": tasks,
            "logit_equal": logits["logit_equal"],
            "logit_comparable_complete": logits["logit_comparable_complete"],
            "logit_findings": logits,
            "numeric_findings": numeric,
            "coverage_findings": audits,
            "plan": plan(),
        }
        diagnostic.write(destination / "summary.json", report)
        status.update(
            status=report["status"],
            numeric_equal=report["numeric_equal"],
            coverage_met=coverage,
            gate_pass=report["gate_pass"],
        )
        diagnostic.remaining(deadline)
        return report
    except BaseException as error:
        primary = error
        status.update(
            status="failed",
            error_type=type(error).__name__,
            error=str(error),
            traceback=traceback.format_exc(),
        )
        raise
    finally:
        actions = []
        if package is not None and before is not None:

            def unchanged_sources() -> None:
                after = guard_sources(package, destination / "source-after")
                diagnostic.write(
                    destination / "source-identity.json",
                    {
                        "before": before,
                        "after": after,
                        "unchanged": before == after,
                        "patches_applied": [],
                    },
                )
                if before != after:
                    raise ValueError("ordinary graph source identity changed")

            actions.append(unchanged_sources)
        cleanup_primary = primary
        try:
            diagnostic.cleanup_actions(primary, actions)
        except BaseException as cleanup_error:
            cleanup_primary = cleanup_error
            status.update(
                status="failed",
                error_type=type(cleanup_error).__name__,
                error=str(cleanup_error),
                traceback=traceback.format_exc(),
            )
            raise
        finally:
            diagnostic.cleanup_actions(
                cleanup_primary,
                [lambda: diagnostic.write(destination / "status.json", status), storage.commit],
            )

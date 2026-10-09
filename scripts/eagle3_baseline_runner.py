"""Bounded native EAGLE3 clean baseline; operator/runtime seam, no GPU launcher.

Frozen proposed question: native greedy identity on two authored development copy
fixtures, T/E3/T, with source-backed counters and instrumented HTTP timings. All
12 requests (six warmups + six measured) remain fixed;750/900 limits unchanged.
Weights are validated where present at runtime, not inferred from repository names.
"""

from __future__ import annotations

import hashlib
import importlib.util
import inspect
import json
import os
import re
import signal
import subprocess
import sys
import time
from contextlib import suppress
from pathlib import Path
from typing import Any, cast
from urllib.error import HTTPError
from urllib.request import Request, urlopen

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eagle3_preflight as preparation  # noqa: E402

ROOT = preparation.ROOT
sys.path.insert(0, str(ROOT / "src"))
from specdec_robustness.engines.sglang_native import (  # noqa: E402
    NativeGreedyRequest,
    parse_native_observation,
)
from specdec_robustness.eval.datasets import Prompt  # noqa: E402
from specdec_robustness.eval.scoring import score_response  # noqa: E402

REVISION = "e00930c5489053f26d86b179cee0d087f846acbb"
SOURCE_ROOT = ROOT / "runs/eagle3-preparation/engine-source"
ENGINE_SOURCE_MANIFEST_SHA256 = "ec447035943b07d2edbadf37d6b0baffadc18881526010c6682acc65c812db70"
# Preserve the pinned serving profile: BF16 head multiplication followed by
# the native logits processor's FP32 output conversion. Construction must use
# this same arithmetic; FP32 output alone does not identify the multiplication.
LM_HEAD_FP32 = False


def remaining(deadline: float) -> float:
    left = deadline - time.monotonic()
    if left <= 0:
        raise TimeoutError("EAGLE3 shared750-second work deadline exhausted")
    return left


def write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        stream.write(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def file_hash(path: Path, deadline: float) -> str:
    result = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            remaining(deadline)
            result.update(chunk)
    remaining(deadline)
    return result.hexdigest()


def validate_checkpoint(
    path: Path, role: str, destination: Path, deadline: float
) -> dict[str, Any]:
    """Validate exact revision's complete listed files, including actual weight bytes."""
    label = "target" if role == "target" else "angelslim"
    inventory = json.loads(
        (ROOT / f"runs/eagle3-preparation/sources/{label}-blobs.json").read_bytes()
    )
    spec = preparation.preflight()[role]
    if inventory["id"] != spec["id"] or inventory["sha"] != spec["revision"]:
        raise ValueError("checkpoint inventory revision differs")
    evidence: dict[str, Any] = {"id": spec["id"], "revision": spec["revision"], "files": {}}
    write(destination / (role + "-checkpoint-inventory.json"), inventory)
    for entry in inventory["siblings"]:
        name = entry["rfilename"]
        if Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError("unsafe checkpoint member")
        local = path / name
        # HF snapshot symlinks are normal; resolved bytes must be present, no download occurs here.
        if not local.is_file():
            raise ValueError("missing exact checkpoint member: " + name)
        data_hash = file_hash(local, deadline)
        if "lfs" in entry:
            valid = (
                data_hash == entry["lfs"]["sha256"] and local.stat().st_size == entry["lfs"]["size"]
            )
        else:
            data = local.read_bytes()
            valid = (
                hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
                == entry["blobId"]
            )
        evidence["files"][name] = {
            "sha256": data_hash,
            "size": local.stat().st_size,
            "valid": valid,
        }
        if not valid:
            write(destination / (role + "-checkpoint-failed.json"), evidence)
            raise ValueError("checkpoint member identity differs: " + name)
    write(destination / (role + "-checkpoint-verified.json"), evidence)
    return evidence


def validate_weight_schema(state: dict[str, Any], torch: Any) -> dict[str, Any]:
    """Exact pinned single-layer draft contract; reject unknown/silently skipped keys."""
    h, inter, dv, vocab = 4096, 12288, 32000, 151936
    expected = {
        "fc.weight": (h, 3 * h),
        "norm.weight": (h,),
        "lm_head.weight": (dv, h),
        "layers.0.input_layernorm.weight": (h,),
        "layers.0.hidden_norm.weight": (h,),
        "layers.0.post_attention_layernorm.weight": (h,),
        "layers.0.self_attn.q_proj.weight": (h, 2 * h),
        "layers.0.self_attn.k_proj.weight": (1024, 2 * h),
        "layers.0.self_attn.v_proj.weight": (1024, 2 * h),
        "layers.0.self_attn.o_proj.weight": (h, h),
        "layers.0.mlp.gate_proj.weight": (inter, h),
        "layers.0.mlp.up_proj.weight": (inter, h),
        "layers.0.mlp.down_proj.weight": (h, inter),
        "d2t": (dv,),
    }
    optional = {"embed_tokens.weight": (vocab, h), "t2d": (vocab,)}
    normalized = {}
    for name, value in state.items():
        key = name.removeprefix("model.").replace("midlayer", "layers.0")
        if key in normalized or key not in expected | optional:
            raise ValueError("unknown/duplicate draft weight: " + name)
        if tuple(value.shape) != (expected | optional)[key]:
            raise ValueError("draft weight shape differs: " + name)
        if key not in ("d2t", "t2d") and value.dtype != torch.bfloat16:
            raise ValueError("draft weight dtype differs: " + name)
        normalized[key] = value
    if not set(expected).issubset(normalized):
        raise ValueError("draft required weights missing")
    offsets = normalized["d2t"]
    if offsets.dtype not in (torch.int32, torch.int64):
        raise ValueError("draft d2t offset dtype differs")
    mapping = offsets.to(torch.int64) + torch.arange(dv, dtype=torch.int64)
    if mapping.min().item() < 0 or mapping.max().item() >= vocab or mapping.unique().numel() != dv:
        raise ValueError("draft hot-token mapping invalid")
    return {
        "weights": {
            k: {"shape": list(v.shape), "dtype": str(v.dtype)} for k, v in normalized.items()
        },
        "hot_token_mapping_sha256": hashlib.sha256(mapping.numpy().tobytes()).hexdigest(),
        "hot_token_mapping_count": dv,
    }


def guard_sources(package: Path, destination: Path, deadline: float) -> dict[str, str]:
    manifest = (ROOT / "configs/eagle3/engine_sources.json").read_bytes()
    if hashlib.sha256(manifest).hexdigest() != ENGINE_SOURCE_MANIFEST_SHA256:
        raise ValueError("frozen engine source manifest differs")
    pins = json.loads(manifest)["files"]
    for name, sha in pins.items():
        remaining(deadline)
        path = package / name
        data = path.read_bytes()
        archive = destination / "engine-source" / name
        archive.parent.mkdir(parents=True, exist_ok=True)
        archive.write_bytes(data)
        if hashlib.sha256(data).hexdigest() != sha:
            raise ValueError("installed EAGLE3 source differs: " + name)
    return dict(pins)


def command(target: Path, draft: Path, speculative: bool) -> list[str]:
    cmd = [
        sys.executable,
        "-m",
        "sglang.launch_server",
        "--model-path",
        str(target),
        "--dtype",
        "bfloat16",
        "--tp-size",
        "1",
        "--host",
        "127.0.0.1",
        "--port",
        "30000",
        "--cuda-graph-backend-decode",
        "disabled",
        "--cuda-graph-backend-prefill",
        "disabled",
        "--disable-overlap-schedule",
        "--disable-radix-cache",
        "--context-length",
        "2048",
        "--mem-fraction-static",
        "0.8",
        # The engine otherwise always starts its own synchronous warmup thread
        # (http_server._wait_and_warmup -> _execute_server_warmup) whose
        # auto-generated request races our first owned request into the same
        # native verify batch, breaking the frozen-panel audit. Skipping it is
        # a declared resolved-server-arg change, pinned by audit_server below;
        # first-use cost for measured cells is covered by the protocol's own
        # charged development-only warmups, and construction stages are not
        # timing-measured.
        "--skip-server-warmup",
    ]
    if speculative:
        cmd += [
            "--speculative-algorithm",
            "EAGLE3",
            "--speculative-draft-model-path",
            str(draft),
            "--speculative-num-steps",
            "3",
            "--speculative-eagle-topk",
            "1",
            "--speculative-num-draft-tokens",
            "4",
            "--speculative-accept-threshold-single",
            "1.0",
            "--speculative-accept-threshold-acc",
            "1.0",
        ]
    return cmd


def require_gpu_idle(deadline: float, evidence: Path | None = None) -> None:
    """Independent device process query; failure/expired deadline is not idle."""
    result = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=True,
        timeout=remaining(deadline),
    )
    if evidence is not None:
        write(
            evidence,
            {
                "stdout": result.stdout,
                "stderr": getattr(result, "stderr", ""),
                "returncode": getattr(result, "returncode", 0),
            },
        )
    remaining(deadline)
    if result.stdout.strip():
        raise RuntimeError("GPU compute processes remain: " + result.stdout.strip())


def group_member_states(pgid: int, proc: Path = Path("/proc")) -> tuple[list[int], list[int]]:
    """Inspect an owned Linux group; unreadable state never establishes cleanup."""
    zombies: list[int] = []
    live: list[int] = []
    if not proc.exists():
        return zombies, live  # No Linux process evidence; retain killpg-only gate.
    for entry in proc.iterdir():
        if not entry.name.isdecimal():
            continue
        try:
            raw = (entry / "stat").read_text()
        except FileNotFoundError:
            continue  # Process exited during the snapshot.
        fields = raw.rsplit(") ", 1)
        if len(fields) != 2:
            raise ValueError("malformed process state")
        parts = fields[1].split()
        if len(parts) < 3:
            raise ValueError("incomplete process state")
        if int(parts[2]) == pgid:
            (zombies if parts[0] == "Z" else live).append(int(entry.name))
    return sorted(zombies), sorted(live)


def stop(server: Any, evidence: Path | None = None) -> None:
    # Kill the owned group even if its parent already exited; children can remain.
    zombies: list[int] = []
    live: list[int] = []
    primary: BaseException | None = None
    try:
        with suppress(ProcessLookupError):
            os.killpg(server.pid, signal.SIGTERM)
        try:
            server.wait(timeout=10)
        except subprocess.TimeoutExpired:
            with suppress(ProcessLookupError):
                os.killpg(server.pid, signal.SIGKILL)
            server.wait(timeout=10)
        try:
            os.killpg(server.pid, 0)
        except ProcessLookupError:
            return
        with suppress(ProcessLookupError):
            os.killpg(server.pid, signal.SIGKILL)
        for _ in range(40):
            try:
                os.killpg(server.pid, 0)
            except ProcessLookupError:
                return
            zombies, live = group_member_states(server.pid)
            if zombies and not live:
                return  # Terminated children await container-init reaping.
            # Empty scan while killpg succeeds is ambiguous, not proof of exit.
            time.sleep(0.05)
        raise RuntimeError("owned EAGLE3 server process group remains after cleanup")
    except BaseException as error:
        primary = error
        raise
    finally:
        if evidence is not None:
            try:
                write(
                    evidence,
                    dict(
                        pid=server.pid,
                        terminated_unreaped_members=zombies,
                        live_members=live,
                        error=repr(primary) if primary else None,
                    ),
                )
            except BaseException as error:
                if primary is None:
                    raise
                primary.__dict__.setdefault("__notes__", []).append(
                    "cleanup evidence failure: " + repr(error)
                )


def fetch(path: str, deadline: float, payload: Any = None) -> bytes:
    data = None if payload is None else json.dumps(payload).encode()
    with urlopen(
        Request(
            "http://127.0.0.1:30000" + path, data=data, headers={"Content-Type": "application/json"}
        ),
        timeout=remaining(deadline),
    ) as reply:
        return cast(bytes, reply.read())


def audit_server(info: dict[str, Any], target: Path, draft: Path, speculative: bool) -> None:
    if info.get("enable_fp32_lm_head") is not LM_HEAD_FP32:
        raise ValueError("resolved EAGLE3 setting differs: enable_fp32_lm_head")
    expected: dict[str, Any] = {
        "model_path": str(target),
        "dtype": "bfloat16",
        "speculative_algorithm": "EAGLE3" if speculative else None,
        "speculative_draft_model_path": str(draft) if speculative else None,
        "cuda_graph_backend_decode": "disabled",
        "cuda_graph_backend_prefill": "disabled",
        "disable_overlap_schedule": True,
        "disable_radix_cache": True,
        "speculative_adaptive": False,
        "speculative_use_rejection_sampling": False,
        # Declared engine-startup warmup skip; its absence would let the
        # engine's own warmup request co-batch into owned verify batches.
        "skip_server_warmup": True,
    }
    if speculative:
        expected |= {
            "speculative_num_steps": 3,
            "speculative_eagle_topk": 1,
            "speculative_num_draft_tokens": 4,
            "speculative_accept_threshold_single": 1.0,
            "speculative_accept_threshold_acc": 1.0,
        }
    for key, value in expected.items():
        if info.get(key) != value:
            raise ValueError("resolved EAGLE3 setting differs: " + key)


def phase_run(
    target: Path,
    draft: Path,
    phase: str,
    panel: list[dict[str, Any]],
    destination: Path,
    deadline: float,
    storage: Any,
    tokenizer: Any = None,
    eos_ids: list[int] | None = None,
) -> list[dict[str, Any]]:
    speculative = phase == "eagle3"
    cmd = command(target, draft, speculative)
    write(destination / "command.json", cmd)
    env = dict(
        os.environ,
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        PYTHONDONTWRITEBYTECODE="1",
        SGLANG_SIMULATE_ACC_LEN="-1",
        SPECDEC_EAGLE3_EVENTS=str(destination / "observer"),
    )
    env["PYTHONPATH"] = (
        str(destination / "bootstrap")
        + os.pathsep
        + str(ROOT / "scripts")
        + os.pathsep
        + str(ROOT / "src")
    )
    bootstrap = destination / "bootstrap"
    bootstrap.mkdir()
    from native_evidence_io import bootstrap as guarded_bootstrap

    (bootstrap / "sitecustomize.py").write_text(
        guarded_bootstrap("import eagle3_baseline_observer; eagle3_baseline_observer.install()\n")
    )
    write(
        destination / "environment.json",
        {
            k: v
            for k, v in env.items()
            if k.startswith(("SPECDEC_", "SGLANG_", "HF_", "TRANSFORMERS_"))
        },
    )
    rows = []
    primary = None
    with (destination / "server.log").open("wb") as log:
        require_gpu_idle(deadline, destination / "gpu-before.json")
        remaining(deadline)
        server = subprocess.Popen(
            cmd, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        )
        try:
            while True:
                remaining(deadline)
                if server.poll() is not None:
                    raise RuntimeError("EAGLE3 server exited before readiness")
                try:
                    info = json.loads(fetch("/server_info", deadline))
                    break
                except OSError:
                    time.sleep(min(0.25, remaining(deadline)))
            write(destination / "server-before.json", info)
            audit_server(info, target, draft, speculative)
            storage.commit()
            requests = [("warmup" + str(i), panel[i]) for i in range(2)] + [
                ("measured" + str(i), p) for i, p in enumerate(panel)
            ]
            for rid, case in requests:
                remaining(deadline)
                payload = NativeGreedyRequest(
                    phase + "." + rid, tuple(case["input_ids"]), 32, 0
                ).payload()
                write(destination / (rid + "-request.json"), payload)
                storage.commit()
                started = time.monotonic()
                error = None
                try:
                    raw = fetch("/generate", deadline, payload)
                except HTTPError as exc:
                    raw = exc.read()
                    error = exc
                elapsed = time.monotonic() - started
                body = destination / (rid + "-response.body")

                def archive_raw(body: Path = body, raw: bytes = raw) -> None:
                    with body.open("xb") as stream:
                        stream.write(raw)
                        stream.flush()
                        os.fsync(stream.fileno())

                final_actions(error, [archive_raw, storage.commit])
                if error is not None:
                    raise error
                observation = parse_native_observation(
                    json.loads(raw),
                    request=NativeGreedyRequest(phase + "." + rid, tuple(case["input_ids"]), 32, 0),
                    latency_s=elapsed,
                    require_speculation=False,
                )
                if not speculative and observation.spec_verify_ct is not None:
                    raise ValueError("target-only phase reported speculative counters")
                if any(token >= 151936 for token in observation.output_ids):
                    raise ValueError("native output token outside frozen target vocabulary")
                if (
                    tokenizer is not None
                    and tokenizer.decode(list(observation.output_ids), skip_special_tokens=True)
                    != observation.text
                ):
                    raise ValueError("native text differs from exact output-token decode")
                if (
                    eos_ids is not None
                    and observation.finish_reason["type"] == "stop"
                    and observation.finish_reason.get("matched") not in eos_ids
                ):
                    raise ValueError("native stop differs from frozen target EOS")
                score = score_response(
                    Prompt(
                        case["task"],
                        case["text"],
                        "synthetic",
                        case["prompt_id"],
                        reference=case["reference"],
                        scorer=case["scorer"],
                    ),
                    observation.text,
                )
                counter_ok = not speculative or (
                    observation.spec_verify_ct is not None
                    and observation.spec_num_proposed_drafts == observation.spec_verify_ct * 3
                )
                row = {
                    "rid": rid,
                    "phase": phase,
                    "measured": rid.startswith("measured"),
                    "output_ids": list(observation.output_ids),
                    "text": observation.text,
                    "finish_reason": observation.finish_reason,
                    "completion_tokens": observation.completion_tokens,
                    "wall_s": elapsed,
                    "correct_drafts": observation.spec_num_correct_drafts,
                    "proposed_drafts": observation.spec_num_proposed_drafts,
                    "verify_ct": observation.spec_verify_ct,
                    "counter_ok": counter_ok,
                    "score": score.to_dict(),
                }
                write(destination / (rid + "-observation.json"), row)
                rows.append(row)
            after = json.loads(fetch("/server_info", deadline))
            write(destination / "server-after.json", after)
            audit_server(after, target, draft, speculative)
        except BaseException as exc:
            primary = exc
            raise
        finally:
            final_actions(
                primary,
                [
                    lambda: stop(server, destination / "process-cleanup.json"),
                    lambda: require_gpu_idle(deadline, destination / "gpu-after.json"),
                    storage.commit,
                ],
            )
    if b"EAGLE3 OBSERVER FAILURE" in (destination / "server.log").read_bytes():
        raise ValueError("passive observer failed; native result is not validated")
    return rows


def note(primary: BaseException, message: str) -> None:
    add = getattr(primary, "add_note", None)
    if add is not None:
        add(message)
    print(message, file=sys.stderr)


def final_actions(primary: BaseException | None, actions: list[Any]) -> None:
    first = primary
    for action in actions:
        try:
            action()
        except BaseException as error:
            if first is None:
                first = error
            else:
                note(first, "secondary evidence/cleanup failure: " + str(error))
    if primary is None and first is not None:
        raise first


def audit_target_observer(root: Path, deadline: float) -> None:
    """Ordinary target controls must install observation without speculative work."""
    remaining(deadline)
    if root.is_symlink():
        raise ValueError("target-only observer root must be a nonsymlink directory")
    if not root.exists():
        raise ValueError("target-only observer never installed; evidence directory missing")
    if not root.is_dir():
        raise ValueError("target-only observer root must be a nonsymlink directory")
    paths = sorted(root.glob("*.json"))
    if not paths:
        raise ValueError("target-only observer never installed; evidence missing")
    observer_sha256 = file_hash(ROOT / "scripts/eagle3_baseline_observer.py", deadline)
    sequences: dict[int, list[int]] = {}
    installed: dict[int, int] = {}
    for path in paths:
        remaining(deadline)
        if path.is_symlink() or not path.is_file():
            raise ValueError("target-only observer event must be a regular nonsymlink file")
        event = json.loads(path.read_bytes())
        remaining(deadline)
        match = re.fullmatch(r"([1-9][0-9]*)-([0-9]{7})\.json", path.name)
        if (
            match is None
            or type(event.get("pid")) is not int
            or event.get("pid") != int(match[1])
            or event.get("observer_errors") != []
            or event.get("stage") not in {"installation", "binding"}
        ):
            raise ValueError("target-only observer recorded invalid or speculative activity")
        if (
            event["stage"] == "installation"
            and event.get("payload", {}).get("observer_sha256") != observer_sha256
        ):
            raise ValueError("target-only observer installed source differs")
        if (int(match[2]) == 0) != (event["stage"] == "installation"):
            raise ValueError("target-only observer installation must precede bindings")
        pid = int(match[1])
        sequences.setdefault(pid, []).append(int(match[2]))
        installed[pid] = installed.get(pid, 0) + (event["stage"] == "installation")
    if any(
        indices != list(range(len(indices))) or installed[pid] != 1
        for pid, indices in sequences.items()
    ):
        raise ValueError("target-only observer installation/sequence differs")


def audit_observer(root: Path, expected_mapping: str, deadline: float) -> dict[str, Any]:
    events = [json.loads(p.read_bytes()) for p in sorted(root.glob("*.json"))]
    if any(
        e["observer_errors"]
        or e["stage"] in ("observer_contract_failure", "native_tensor_capture_failure")
        for e in events
    ):
        raise ValueError("native EAGLE3 observer failed")
    expected_observer = file_hash(ROOT / "scripts/eagle3_baseline_observer.py", deadline)
    by_pid: dict[int, list[int]] = {}
    for path, event in zip(sorted(root.glob("*.json")), events, strict=True):
        match = re.fullmatch(r"([1-9][0-9]*)-([0-9]{7})\.json", path.name)
        if match is None or int(match[1]) != event["pid"]:
            raise ValueError("observer event filename/PID differs")
        by_pid.setdefault(event["pid"], []).append(int(match[2]))
    for pid, sequence in by_pid.items():
        if sequence != list(range(len(sequence))):
            raise ValueError("observer event sequence incomplete")
        if sum(e["stage"] == "installation" for e in events if e["pid"] == pid) != 1:
            raise ValueError("observer installation cardinality differs")
    for event in events:
        remaining(deadline)
        if (
            event["stage"] == "installation"
            and event["payload"].get("observer_sha256") != expected_observer
        ):
            raise ValueError("observer installed source identity differs")
        if event["stage"] == "binding":
            payload = event["payload"]
            native_path = SOURCE_ROOT / "speculative/eagle_worker_v2.py"
            native_data = native_path.read_bytes()
            body = "".join(
                inspect.getblock(
                    native_data.decode().splitlines(keepends=True)[payload["source_line"] - 1 :]
                )
            )
            if (
                payload.get("source_sha256") != hashlib.sha256(native_data).hexdigest()
                or payload.get("callable_sha256") != hashlib.sha256(body.encode()).hexdigest()
            ):
                raise ValueError("native EAGLE3 callable/source binding differs")
    installed = {e["pid"] for e in events if e["stage"] == "installation"}
    active = {e["pid"] for e in events if e["stage"].startswith("native_")}
    if len(active) != 1 or not active.issubset(installed):
        raise ValueError("native EAGLE3 active worker coverage differs")
    pid = next(iter(active))
    records = [e for e in events if e["pid"] == pid]
    init = [e["payload"] for e in records if e["stage"] == "native_model_binding"]
    construction = [e["payload"] for e in records if e["stage"] == "native_construction"]
    bindings = [e["payload"]["qualname"] for e in records if e["stage"] == "binding"]
    if (
        len(init) != 1
        or len(construction) != 1
        or len(bindings) != 3
        or set(bindings)
        != {
            "EAGLEWorkerV2.__init__",
            "EAGLEWorkerV2.forward_batch_generation",
            "EAGLEWorkerV2.verify",
        }
    ):
        raise ValueError("native EAGLE3 callable coverage differs")
    expected = {
        "target_type": "sglang.srt.models.qwen3.Qwen3ForCausalLM",
        "draft_type": "sglang.srt.models.llama_eagle3.LlamaForCausalLMEagle3",
        "algorithm": "EAGLE3",
        "topk": 1,
        "steps": 3,
        "slots": 4,
        "embedding_shared": True,
        "target_aux_capture": True,
        "target_aux_layers": [2, 18, 33],
        "mapping_dtype": "torch.int64",
        "mapping_shape": [32000],
        "mapping_sha256": expected_mapping,
    }
    construction_expected = {
        "algorithm": "EAGLE3",
        "topk": 1,
        "steps": 3,
        "slots": 4,
        "initialized_model_binding_deferred": True,
    }
    if construction[0] != construction_expected:
        raise ValueError("native EAGLE3 construction identity differs")
    expected["observed_at"] = "first_native_forward_exit"
    first_forward = next(
        (
            index
            for index, event in enumerate(records)
            if event["stage"] == "native_forward_batch_generation"
        ),
        None,
    )
    binding_index = next(
        index for index, event in enumerate(records) if event["stage"] == "native_model_binding"
    )
    construction_index = next(
        index for index, event in enumerate(records) if event["stage"] == "native_construction"
    )
    if (
        first_forward is None
        or binding_index != first_forward - 1
        or construction_index >= binding_index
    ):
        raise ValueError("native initialized model binding not at first forward exit")
    if any(init[0].get(k) != v for k, v in expected.items()):
        raise ValueError("live EAGLE3 model/map/shared-embedding identity differs")
    if any(
        e["payload"].get("all_greedy") is not True
        for e in records
        if e["stage"] in ("native_verify", "native_forward_batch_generation")
    ):
        raise ValueError("native EAGLE3 observed non-greedy request")
    return {
        "active_pid": pid,
        "construction": construction[0],
        "initialization": init[0],
        "records": len(records),
        "verify_rids": [
            rid for e in records if e["stage"] == "native_verify" for rid in e["payload"]["rids"]
        ],
    }


def run(
    target: Path, draft: Path, destination: Path, storage: Any, deadline: float | None = None
) -> dict[str, Any]:
    """Authorized runtime entry; local checkpoint paths must already be provisioned."""
    started = time.monotonic()
    deadline = min(started + 750, deadline) if deadline is not None else started + 750
    remaining(deadline)
    destination.mkdir(parents=True, exist_ok=False)
    plan = preparation.preflight()
    write(destination / "preparation.json", plan)
    status: dict[str, Any] = {
        "status": "starting",
        "completed_phases": [],
        "phases": plan["phases"],
    }
    write(
        destination / "execution-manifest.json",
        {
            phase: [
                phase + "." + kind + str(i) for kind in ("warmup", "measured") for i in range(2)
            ]
            for phase in plan["phases"]
        },
    )
    primary = None
    package = None
    pins = None
    try:
        if plan["phases"] != ["target_before", "eagle3", "target_after"] or len(plan["panel"]) != 2:
            raise ValueError(
                "frozen panel/phase schedule requires two cases and target/eagle3/target order"
            )
        write(
            destination / "source-bundle.json",
            {
                name: file_hash(ROOT / name, deadline)
                for name in (
                    "scripts/eagle3_preflight.py",
                    "scripts/eagle3_baseline_runner.py",
                    "scripts/eagle3_baseline_observer.py",
                    "scripts/eagle3_native_tensor_capture.py",
                    "configs/eagle3/baseline_preparation.json",
                    "configs/eagle3/engine_sources.json",
                )
            },
        )
        spec = importlib.util.find_spec("sglang")
        if spec is None or spec.origin is None:
            raise ValueError("pinned SGLang runtime absent")
        package = Path(spec.origin).parent
        pins = guard_sources(package, destination, deadline)
        validate_checkpoint(target, "target", destination, deadline)
        validate_checkpoint(draft, "draft", destination, deadline)
        remaining(deadline)
        torch = __import__("torch")
        remaining(deadline)
        state = torch.load(
            draft / "pytorch_model.bin", map_location="cpu", weights_only=True, mmap=True
        )
        write(
            destination / "draft-weight-contract-raw.json",
            {k: {"shape": list(v.shape), "dtype": str(v.dtype)} for k, v in state.items()},
        )
        remaining(deadline)
        weights = validate_weight_schema(state, torch)
        remaining(deadline)
        write(destination / "draft-weight-verified.json", weights)
        del state
        remaining(deadline)
        AutoTokenizer = __import__("transformers").AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            target, local_files_only=True, trust_remote_code=False
        )
        remaining(deadline)
        panel = []
        for case in plan["panel"]:
            remaining(deadline)
            messages = case["messages"] or [{"role": "user", "content": case["text"]}]
            rendered = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            ids = tokenizer.encode(rendered, add_special_tokens=False)
            if not ids or len(ids) > 512 or any(not 0 <= v < 151936 for v in ids):
                raise ValueError("baseline tokenized input contract differs")
            panel.append(dict(case, input_ids=ids, rendered_text=rendered))
        write(destination / "panel.json", panel)
        storage.commit()
        eos_ids = json.loads((target / "generation_config.json").read_bytes())["eos_token_id"]
        if type(eos_ids) is int:
            eos_ids = [eos_ids]
        if not eos_ids or any(type(v) is not int or not 0 <= v < 151936 for v in eos_ids):
            raise ValueError("target EOS declaration invalid")
        write(destination / "eos-token-ids.json", eos_ids)
        rows = {}
        for phase in plan["phases"]:
            remaining(deadline)
            folder = destination / phase
            folder.mkdir()
            rows[phase] = phase_run(
                target, draft, phase, panel, folder, deadline, storage, tokenizer, eos_ids
            )
            status["completed_phases"].append(phase)
        for phase in ("target_before", "target_after"):
            audit_target_observer(destination / phase / "observer", deadline)
        expected_rids = ["warmup0", "warmup1", "measured0", "measured1"]
        for phase, values in rows.items():
            if [row["rid"] for row in values] != expected_rids or any(
                row.get("phase") != phase
                or row.get("measured") is not row["rid"].startswith("measured")
                for row in values
            ):
                raise ValueError("fixed phase request IDs/order differ")
        observer = audit_observer(
            destination / "eagle3/observer", weights["hot_token_mapping_sha256"], deadline
        )
        write(destination / "observer-audit.json", observer)
        measured = {phase: [r for r in values if r["measured"]] for phase, values in rows.items()}
        identity = all(
            all(a[k] == b[k] == c[k] for k in ("output_ids", "text", "finish_reason"))
            for a, b, c in zip(*measured.values(), strict=True)
        )
        task_ok = all(
            r["score"]["success"] and r["finish_reason"]["type"] == "stop"
            for values in measured.values()
            for r in values
        )
        telemetry = all(
            r["counter_ok"]
            and r["verify_ct"] is not None
            and r["verify_ct"] > 0
            and "eagle3." + r["rid"] in observer["verify_rids"]
            for r in measured["eagle3"]
        )
        metrics = {}
        for phase, values in measured.items():
            wall = sum(row["wall_s"] for row in values)
            metrics[phase] = {
                "requests": len(values),
                "wall_s": wall,
                "emitted_tokens": sum(row["completion_tokens"] for row in values),
            }
            if phase == "eagle3" and all(row["verify_ct"] is not None for row in values):
                verifies = sum(row["verify_ct"] for row in values)
                proposed = sum(row["proposed_drafts"] for row in values)
                correct = sum(row["correct_drafts"] for row in values)
                metrics[phase] |= {
                    "verify_ct": verifies,
                    "correct_drafts": correct,
                    "proposed_drafts": proposed,
                    "acceptance_rate": correct / proposed if proposed else None,
                    "mean_accepted_length_including_bonus": 1 + correct / verifies
                    if verifies
                    else None,
                }
        speed = {
            phase: (
                metrics[phase]["wall_s"] / metrics["eagle3"]["wall_s"]
                if metrics["eagle3"]["wall_s"] > 0
                else None
            )
            for phase in ("target_before", "target_after")
        }
        report = {
            "status": "baseline_collection_complete",
            "greedy_identity_met": identity,
            "task_success_met": task_ok,
            "native_route_met": telemetry,
            "gate_pass": identity and task_ok and telemetry,
            "rows": rows,
            "metrics": metrics,
            "instrumented_wall_speed_ratios": speed,
            "timing_scope": (
                "instrumented native HTTP; passive observer writes included; "
                "no production speed claim"
            ),
            "scope": "finite greedy clean development; no stochastic-law or attack evidence",
        }
        if {
            name: hashlib.sha256((package / name).read_bytes()).hexdigest() for name in pins
        } != pins:
            raise ValueError("native engine sources changed")
        remaining(deadline)
        write(destination / "summary.json", report)
        remaining(deadline)
        status["status"] = "baseline_collection_complete"
        return report
    except BaseException as error:
        primary = error
        status.update(status="failed", error_type=type(error).__name__, error=str(error))
        raise
    finally:

        def source_after() -> None:
            if package is not None and pins is not None:
                actual = {
                    name: hashlib.sha256((package / name).read_bytes()).hexdigest() for name in pins
                }
                write(destination / "source-after.json", actual)
                if actual != pins:
                    status.update(
                        status="failed",
                        error_type="ValueError",
                        error="native engine sources changed",
                    )
                    raise ValueError("native engine sources changed")

        try:
            final_actions(
                primary,
                [
                    source_after,
                    lambda: remaining(deadline),
                    lambda: write(destination / "status.json", status),
                    storage.commit,
                    lambda: remaining(deadline),
                ],
            )
        except BaseException as cleanup_error:
            status.update(
                status="failed", error_type=type(cleanup_error).__name__, error=str(cleanup_error)
            )
            final_actions(
                cleanup_error,
                [
                    lambda: write(destination / "failure-override.json", status),
                    storage.commit,
                ],
            )
            raise

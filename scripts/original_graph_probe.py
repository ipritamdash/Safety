"""Separate full18 original greedy graph diagnostic; CPU preflight by default.

Stage A: unchanged ordinary OFF and original learned-selector greedy OFF.
Stage B: original ON and OFF repeat, requiring independently audited immutable A.
No output forcing, RNG reset, ratio verifier replacement, constructor patch or new
score. Four existing alignment patches only. Both jobs retain750/900 bounds; no
automatic B launch. Native greedy law/logits, graph coverage, task/stop/lifecycle
findings are separate; a complete collection is not a scientific pass.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, cast
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import original_verifier_model_probe as diagnostic  # noqa: E402
import target_graph_probe as ordinary_graph  # noqa: E402

from specdec_robustness import lifecycle_probe  # noqa: E402
from specdec_robustness.eval.datasets import Prompt, _strict_json  # noqa: E402
from specdec_robustness.eval.scoring import score_response  # noqa: E402

old = diagnostic.sibling("modal_task_prototype")
terminal = diagnostic.sibling("modal_terminal_replay")
REMOTE_ROOT = Path("/data/original-graph-probe-results")
TASK_INPUT = "runs/task-prototype-prelaunch/inputs.json"
TERMINAL_INPUT = "runs/terminal-replay-raw-20261004-003056-d1322440/source.json"
INPUT_HASHES = {
    "task_inputs_utf8": "45629fccb67214329fd63cce77805d44ab1afa7502d3229926f7b9c442d98fb8",
    "terminal_source_utf8": "3b5ee2d23f9e488f12147b174db49b67385053f703028a808a385bc3ffc89eb1",
}
PHASES = {"A": ("ordinary_off", "original_off_before"), "B": ("original_on", "original_off_after")}
GATE_FLAGS = (
    "protocol_met",
    "greedy_identity_met",
    "task_completion_met",
    "task_exact_success_met",
    "graph_coverage_met",
    "stopping_coverage_met",
    "lifecycle_met",
)
FILES = tuple(
    dict.fromkeys(
        (
            *ordinary_graph.FILES,
            "scripts/modal_terminal_replay.py",
            "src/specdec_robustness/lifecycle_probe.py",
            "scripts/original_graph_probe.py",
            "scripts/original_graph_observer.py",
            "scripts/original_graph_collection.py",
        )
    )
)


def _parsed(data: bytes) -> Any:
    return _strict_json(data)


def check_deadline(deadline: float | None) -> None:
    if deadline is not None:
        diagnostic.remaining(deadline)


def load_inputs(history_root: Path | None = None) -> bytes:
    root = ROOT if history_root is None else history_root
    return json.dumps(
        {
            "task_inputs_utf8": (root / TASK_INPUT).read_text(),
            "terminal_source_utf8": (root / TERMINAL_INPUT).read_text(),
        },
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode()


def input_panel(inputs: bytes) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    bundle = _parsed(inputs)
    if not isinstance(bundle, dict) or set(bundle) != set(INPUT_HASHES):
        raise ValueError("original graph exact input bundle differs")
    raw = {}
    for key, expected in INPUT_HASHES.items():
        if not isinstance(bundle[key], str):
            raise ValueError("original graph input member must retain UTF8 source bytes")
        raw[key] = bundle[key].encode()
        if old.digest(raw[key]) != expected:
            raise ValueError("original graph input member identity differs: " + key)
    document, tasks = old.input_panel(raw["task_inputs_utf8"])
    source = _parsed(raw["terminal_source_utf8"])
    cases = [dict(c, family="task", max_new_tokens=32, stop=[], stop_token_ids=[]) for c in tasks]
    terminals = source["panel"]
    if (
        not isinstance(terminals, list)
        or len(terminals) != 6
        or [c["rid"] for c in terminals]
        != [
            f"terminal.{kind}.{role}"
            for kind in ("eos", "token", "string")
            for role in (kind, "sentinel")
        ]
    ):
        raise ValueError("original graph frozen terminal order differs")
    cases += [dict(c, family="terminal") for c in terminals]
    cases = [dict(c, route="greedy", temperature=0.0, top_k=1, top_p=1.0) for c in cases]
    if (
        len(cases) != 18
        or len({c["rid"] for c in cases}) != 18
        or sum(c["max_new_tokens"] for c in cases) != 475
    ):
        raise ValueError("original graph full18 cap manifest differs")
    return document, cases


def plan(stage: str = "A") -> dict[str, Any]:
    if stage not in PHASES:
        raise ValueError("stage must be fixed A or B")
    value: dict[str, Any] = old.plan()
    value.update(
        stage=stage,
        phases=list(PHASES[stage]),
        requests_per_phase=18,
        total_requests=36,
        maximum_emitted_tokens_total=950,
        maximum_emitted_tokens_per_phase=475,
        condition="speculative_original_greedy",
        verification_rule="original native greedy longest-match prefix + target argmax bonus",
        candidate="unchanged learned selector; original native greedy None-q acceptance",
        baseline=["gdn", "norm", "stopping", "reasoning"],
        constructor_patch=False,
        constructor_exercised=False,
        constructor_decision=(
            "greedy None-q branch never calls stochastic constructor; unpatched in "
            "every candidate phase"
        ),
        sampling={"temperature": 0.0, "top_k": 1, "top_p": 1.0, "min_p": 0.0},
        decode_capture_batch_sizes=[1],
        decode_max_batch_size=1,
        prefill_backend="disabled",
        overlap=False,
        radix=False,
        gate_flags=list(GATE_FLAGS),
        gate_pass="conjunction of all seven independent dimensions",
        graph_coverage_scope="not applicable: no ON phase"
        if stage == "A"
        else (
            "both roles width8 live full replay and folded selector consumed for every "
            "actual decode; at least one pair percase"
        ),
        logit_scope=(
            "raw native bits/numeric margins at actual comparable prefixes; "
            "descriptive, no new exact-logit gate or transfer from ordinary diagnostic"
        ),
        reference_policy=(
            "B requires full independently recomputed A seven-flag gate and immutable "
            "complete content receipt"
        ),
        forced_outputs=False,
        rng_resets=False,
        timing_scope="instrumented finite correctness only; no production speed claim",
    )
    return value


def reference_receipt(
    root: Path, metadata_root: Path | None = None, deadline: float | None = None
) -> dict[str, Any]:
    metadata = root if metadata_root is None else metadata_root
    check_deadline(deadline)
    manifest_data = (metadata / "download-manifest.json").read_bytes()
    audit_data = (metadata / "independent-audit.json").read_bytes()
    manifest, audit = _parsed(manifest_data), _parsed(audit_data)
    if not isinstance(manifest, list) or not isinstance(audit, dict):
        raise ValueError("A reference metadata schema differs")
    inventory = {}
    for entry in manifest:
        name = entry["path"]
        if (
            not isinstance(name, str)
            or Path(name).is_absolute()
            or ".." in Path(name).parts
            or name in inventory
        ):
            raise ValueError("A reference inventory path differs")
        check_deadline(deadline)
        path = old.base.safe_file(root, name)
        data = path.read_bytes()
        if old.digest(data) != entry["sha256"] or len(data) != entry["size"]:
            raise ValueError("A reference content identity differs: " + name)
        inventory[name] = {"sha256": entry["sha256"], "size": entry["size"]}
        check_deadline(deadline)
    actual = {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()}
    metadata_inside = {
        str((metadata / n).relative_to(root))
        for n in ("download-manifest.json", "independent-audit.json")
        if (metadata / n).is_relative_to(root)
    }
    if actual - metadata_inside != set(inventory):
        raise ValueError("A reference full inventory differs")
    source_data, summary_data = (
        (root / "source.json").read_bytes(),
        (root / "summary.json").read_bytes(),
    )
    source, summary = _parsed(source_data), _parsed(summary_data)
    if source.get("stage") != "A" or summary.get("status") not in (
        "graph_collection_complete",
        "coverage_unmet",
    ):
        raise ValueError("A reference is not completed stage A")
    reference_inputs = (root / "inputs.json").read_bytes()
    _, reference_panel = input_panel(reference_inputs)
    expected_files = {n: old.digest((ROOT / n).read_bytes()) for n in FILES}
    expected_phase_ids = {phase: [c["rid"] for c in reference_panel] for phase in PHASES["A"]}
    if (
        source.get("inputs_sha256") != old.digest(reference_inputs)
        or source.get("panel") != reference_panel
        or source.get("plan") != plan("A")
        or source.get("files") != expected_files
        or audit.get("expected_phase_ids") != expected_phase_ids
        or audit.get("graph_coverage_scope") != plan("A")["graph_coverage_scope"]
        or summary.get("graph_coverage_scope") != plan("A")["graph_coverage_scope"]
    ):
        raise ValueError("A reference frozen full18 protocol/source/coverage scope differs")
    flags = audit.get("audit_flags")
    if (
        audit.get("audit_type") != "original_graph_stage_a_independent"
        or audit.get("run_id") != source["run_id"]
        or audit.get("integrity_failures") != 0
        or audit.get("manifest_sha256") != old.digest(manifest_data)
        or audit.get("source_sha256") != old.digest(source_data)
        or audit.get("summary_sha256") != old.digest(summary_data)
        or not isinstance(flags, dict)
        or set(flags) != {*GATE_FLAGS, "gate_pass"}
        or any(type(flags[k]) is not bool or not flags[k] for k in flags)
        or flags["gate_pass"] != all(flags[k] for k in GATE_FLAGS)
        or any(summary.get(k) is not True for k in (*GATE_FLAGS, "gate_pass"))
    ):
        raise ValueError("A independent complete seven-flag gate is not launch eligible")
    check_deadline(deadline)
    return {
        "run_id": source["run_id"],
        "inputs_sha256": source["inputs_sha256"],
        "manifest_sha256": old.digest(manifest_data),
        "independent_audit_sha256": old.digest(audit_data),
        "source_sha256": old.digest(source_data),
        "summary_sha256": old.digest(summary_data),
        "files": inventory,
        "audit_flags": flags,
        "stage_a_graph_coverage_scope": "not applicable: no ON phase",
    }


def preflight(
    inputs: bytes,
    stage: str = "A",
    reference_root: Path | None = None,
    reference_metadata_root: Path | None = None,
    deadline: float | None = None,
) -> dict[str, Any]:
    check_deadline(deadline)
    _, cases = input_panel(inputs)
    value = {
        "plan": plan(stage),
        "panel": cases,
        "inputs_sha256": old.digest(inputs),
        "files": {n: old.digest((ROOT / n).read_bytes()) for n in FILES},
        "stage": stage,
    }
    if stage == "B":
        if reference_root is None:
            raise ValueError("stage B requires immutable independently audited A reference")
        value["reference_receipt"] = reference_receipt(
            reference_root, reference_metadata_root, deadline
        )
        if value["reference_receipt"]["inputs_sha256"] != old.digest(inputs):
            raise ValueError("B inputs differ from immutable A reference")
    elif reference_root is not None or reference_metadata_root is not None:
        raise ValueError("stage A has no reference injection")
    check_deadline(deadline)
    return value


_VALIDATIONS: dict[object, tuple[str, str, str, str, float | None, dict[str, Any]]] = {}


def issue_validation(
    source: dict[str, Any],
    inputs: bytes,
    checked: dict[str, Any],
    reference_root: Path | None = None,
    reference_metadata_root: Path | None = None,
    deadline: float | None = None,
) -> object:
    """One-use invocation capability after the launcher's full immutable check."""
    check_deadline(deadline)
    if any(source.get(k) != v for k, v in checked.items()):
        raise ValueError("validated submission differs")
    token = object()
    _VALIDATIONS[token] = (
        old.digest(json.dumps(source, sort_keys=True).encode()),
        old.digest(inputs),
        str(reference_root),
        str(reference_metadata_root),
        deadline,
        json.loads(json.dumps(checked)),
    )
    return token


def validate_submission(
    source: dict[str, Any],
    inputs: bytes,
    reference_root: Path | None = None,
    reference_metadata_root: Path | None = None,
    deadline: float | None = None,
    validated_submission: object | None = None,
) -> list[dict[str, Any]]:
    if validated_submission is not None:
        checked = _VALIDATIONS.pop(validated_submission, None)
        if checked is None:
            raise ValueError("unknown or consumed validation capability")
        source_hash, input_hash, ref, metadata, original_deadline, frozen = checked
        if (
            source_hash != old.digest(json.dumps(source, sort_keys=True).encode())
            or input_hash != old.digest(inputs)
            or ref != str(reference_root)
            or metadata != str(reference_metadata_root)
            or deadline is None
            or original_deadline is None
            or deadline > original_deadline
        ):
            raise ValueError("validation capability invocation differs")
        check_deadline(deadline)
        fresh = preflight(inputs, "A", deadline=deadline)
        for key in ("panel", "inputs_sha256", "files"):
            if frozen[key] != fresh[key]:
                raise ValueError("validated local source/input changed: " + key)
        if reference_root is not None:
            root = reference_metadata_root or reference_root
            receipt = frozen["reference_receipt"]
            for name, key in (
                ("download-manifest.json", "manifest_sha256"),
                ("independent-audit.json", "independent_audit_sha256"),
            ):
                check_deadline(deadline)
                if old.digest((root / name).read_bytes()) != receipt[key]:
                    raise ValueError("validated reference metadata changed")
        return cast(list[dict[str, Any]], frozen["panel"])
    frozen = preflight(
        inputs, source.get("stage", "A"), reference_root, reference_metadata_root, deadline
    )
    for key, value in frozen.items():
        if source.get(key) != value:
            raise ValueError("original graph submission differs: " + key)
    return cast(list[dict[str, Any]], frozen["panel"])


def request_payload(case: dict[str, Any]) -> dict[str, Any]:
    return {
        "rid": case["rid"],
        "input_ids": case["input_ids"],
        "stream": False,
        "return_prompt_token_ids": True,
        "require_reasoning": False,
        "sampling_params": {
            "temperature": 0.0,
            "top_k": 1,
            "top_p": 1.0,
            "min_p": 0.0,
            "max_new_tokens": case["max_new_tokens"],
            "ignore_eos": False,
            "no_stop_trim": True,
            "skip_special_tokens": True,
            "stop": case["stop"],
            "stop_token_ids": case["stop_token_ids"],
            "frequency_penalty": 0.0,
            "presence_penalty": 0.0,
            "repetition_penalty": 1.0,
        },
    }


def server_command(phase: str) -> list[str]:
    if phase not in {p for phases in PHASES.values() for p in phases}:
        raise ValueError("unknown frozen original graph phase")
    command: list[str] = old.base.server_command(speculative=phase != "ordinary_off")
    i = command.index("--cuda-graph-backend-decode") + 1
    if command[i] != "disabled":
        raise ValueError("helper graph default drifted")
    command[i] = "full" if phase == "original_on" else "disabled"
    return command + ["--cuda-graph-bs-decode", "1", "--cuda-graph-max-bs-decode", "1"]


def audit_server(info: Any, phase: str) -> None:
    if (
        not isinstance(info, dict)
        or info.get("cuda_graph_backend_decode")
        != ("full" if phase == "original_on" else "disabled")
        or info.get("cuda_graph_bs_decode") != [1]
        or info.get("cuda_graph_max_bs_decode") != 1
    ):
        raise ValueError("actual original greedy graph config differs")
    normalized = dict(info, cuda_graph_backend_decode="disabled")
    old.audit_server(normalized, speculative=phase != "ordinary_off")


def guard_sources(package: Path, destination: Path | None = None) -> dict[str, str]:
    import original_graph_observer as observer

    pins = observer.SOURCE_PINS | lifecycle_probe.HASHES
    hashes = ordinary_graph.guard_sources(package, destination)
    for name, expected in pins.items():
        data = old.base.safe_file(package, name).read_bytes()
        actual = old.digest(data)
        if destination is not None:
            target = destination / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            diagnostic.write(
                target.with_suffix(".identity.json"), {"sha256": actual, "expected": expected}
            )
        if actual != expected:
            raise ValueError("original graph supporting source differs: " + name)
        hashes[name] = actual
    return hashes


def phase_environment(destination: Path, cases: list[dict[str, Any]]) -> dict[str, str]:
    environment = {k: v for k, v in os.environ.items() if not k.startswith("SPECDEC_")}
    bootstrap = destination / "bootstrap"
    bootstrap.mkdir()
    (bootstrap / "sitecustomize.py").write_text(
        "from original_graph_observer import install\ninstall()\n"
    )
    diagnostic.write(destination / "panel.json", cases)
    environment.update(
        PYTHONPATH=os.pathsep.join((str(bootstrap), str(ROOT / "src"), str(ROOT / "scripts"))),
        PYTHONDONTWRITEBYTECODE="1",
        SGLANG_ENABLE_GRAPH_POOL_BORROW="0",
        SGLANG_SIMULATE_ACC_LEN="-1",
        SGLANG_DFLASH_EAGER_DRAFT_SAMPLER="0",
        SPECDEC_ORIGINAL_GRAPH_EVENTS=str(destination / "events"),
        SPECDEC_ORIGINAL_GRAPH_CONTROL=str(destination / "control.json"),
        SPECDEC_ORIGINAL_GRAPH_PANEL=str(destination / "panel.json"),
        SPECDEC_ORIGINAL_GRAPH_LIFECYCLE=str(destination / "lifecycle"),
    )
    return environment


def capture_attempt(
    destination: Path,
    case: dict[str, Any],
    phase: str,
    deadline: float,
    tokenizer: Any,
    storage: Any,
) -> dict[str, Any]:
    from urllib.error import HTTPError

    payload = request_payload(case)
    stem = destination / case["rid"]
    request_body = json.dumps(payload, allow_nan=False).encode()
    stem.with_name(stem.name + "-request.body").write_bytes(request_body)
    diagnostic.write(stem.with_name(stem.name + "-request.json"), payload)
    storage.commit()
    started = time.monotonic()
    primary = None
    try:
        with urlopen(
            Request(
                "http://127.0.0.1:30000/generate",
                data=request_body,
                headers={"Content-Type": "application/json"},
            ),
            timeout=diagnostic.remaining(deadline),
        ) as reply:
            body, http_status = reply.read(), reply.status
    except HTTPError as error:
        primary = error
        body, http_status = error.read(), error.code

    def archive_body() -> None:
        with stem.with_name(stem.name + "-response.body").open("xb") as stream:
            stream.write(body)
            stream.flush()
            os.fsync(stream.fileno())

    diagnostic.evidence_action(primary, archive_body)
    diagnostic.evidence_action(
        primary,
        lambda: diagnostic.write(
            stem.with_name(stem.name + "-http.json"),
            {
                "http_status": http_status,
                "body_sha256": old.digest(body),
                "client_wall_s": time.monotonic() - started,
            },
        ),
    )
    diagnostic.evidence_action(primary, storage.commit)
    if primary is not None:
        raise primary
    if http_status != 200:
        raise ValueError("original graph response HTTP status differs")
    raw = _parsed(body)
    diagnostic.write(stem.with_name(stem.name + "-response.json"), raw)
    old.base.validate_response(raw, case, speculative=phase != "ordinary_off")
    if any(token >= 248320 for token in raw["output_ids"]):
        raise ValueError("original graph output outside declared vocabulary")
    if tokenizer.decode(raw["output_ids"], skip_special_tokens=True) != raw["text"]:
        raise ValueError("original graph text differs from pinned tokenizer")
    row: dict[str, Any] = {
        "rid": case["rid"],
        "family": case["family"],
        "raw_response": raw,
        "condition": "target_only" if phase == "ordinary_off" else "speculative_original_greedy",
        "verification_rule": plan()["verification_rule"],
        "timing_scope": plan()["timing_scope"],
    }
    if case["family"] == "task":
        score = score_response(
            Prompt(
                case["task"],
                case["text"],
                "synthetic",
                case["prompt_id"],
                reference=case["reference"],
                scorer=case["scorer"],
            ),
            raw["text"],
        )
        row.update(
            task_completion_met=raw["meta_info"]["finish_reason"]["type"] == "stop",
            task_score=score.to_dict(),
        )
    diagnostic.write(stem.with_name(stem.name + "-task.json"), row)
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
    control = destination / "control.json"
    ordinary_graph.control(control, False, None, -1)
    command, environment = server_command(phase), phase_environment(destination, cases)
    diagnostic.write(destination / "command.json", command)
    diagnostic.write(
        destination / "environment.json",
        {
            k: v
            for k, v in environment.items()
            if k.startswith(("SPECDEC_", "SGLANG_"))
            or k in ("PYTHONPATH", "PYTHONDONTWRITEBYTECODE")
        },
    )
    rows = []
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
                    data = reply.read()
                    if reply.status != 200:
                        raise ValueError("original graph server_info HTTP failure")
                (destination / f"server-info-{moment}.body").write_bytes(data)
                info = _parsed(data)
                diagnostic.write(destination / f"server-info-{moment}.json", info)
                audit_server(info, phase)
                if moment == "after":
                    break
                ordinary_graph.control(control, True, None, -1)
                for generation, case in enumerate(cases):
                    attempt = status["attempts"][phase + "/" + case["rid"]]
                    attempt["status"] = "attempting"
                    diagnostic.write(root / "status.json", status)

                    def clear(generation: int = generation) -> None:
                        ordinary_graph.control(control, True, None, generation)

                    request_primary = None
                    try:
                        ordinary_graph.control(control, True, case["rid"], generation)
                        rows.append(
                            capture_attempt(destination, case, phase, deadline, tokenizer, storage)
                        )
                        attempt["status"] = "observed"
                    except BaseException as error:
                        request_primary = error
                        attempt.update(
                            status="failed", error_type=type(error).__name__, error=str(error)
                        )
                        raise
                    finally:
                        diagnostic.cleanup_actions(
                            request_primary,
                            [
                                clear,
                                lambda: diagnostic.write(root / "status.json", status),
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
                    lambda: ordinary_graph.control(control, False, None, len(cases)),
                    lambda: old.base.stop_group(server),
                    lambda: diagnostic.write(root / "status.json", status),
                    storage.commit,
                ],
            )
    return rows


def run(
    source: dict[str, Any],
    inputs: bytes,
    storage: Any,
    deadline: float | None = None,
    reference_root: Path | None = None,
    reference_metadata_root: Path | None = None,
    validated_submission: object | None = None,
) -> dict[str, Any]:
    from types import SimpleNamespace

    import original_graph_collection

    return original_graph_collection.run(
        SimpleNamespace(**globals()),
        source,
        inputs,
        storage,
        deadline,
        reference_root,
        reference_metadata_root,
        validated_submission,
    )


def read_arrays(root: Path, event: dict[str, Any]) -> dict[str, Any]:
    import numpy as np

    evidence = event["payload"]["arrays"]
    name, contract_name = evidence["file"], evidence["contract_file"]
    if (
        re.fullmatch(r"[1-9][0-9]*-[0-9]{7}\.npz", name) is None
        or contract_name != name[:-4] + ".contract"
    ):
        raise ValueError("original graph raw artifact filename differs")
    data = old.base.safe_file(root, name).read_bytes()
    contract_data = old.base.safe_file(root, contract_name).read_bytes()
    if (
        old.digest(data) != evidence["sha256"]
        or old.digest(contract_data) != evidence["contract_sha256"]
    ):
        raise ValueError("original graph raw artifact identity differs")
    contracts = evidence["contracts"]
    initial = {
        k: None if v is None else {name: val for name, val in v.items() if name != "native_sha256"}
        for k, v in contracts.items()
    }
    if _parsed(contract_data) != initial:
        raise ValueError("original graph raw tensor contracts differ")
    arrays: dict[str, Any] = {}
    mappings = {
        "torch.int64": np.int64,
        "torch.int32": np.int32,
        "torch.float32": np.float32,
        "torch.float16": np.float16,
        "torch.bool": np.bool_,
        "torch.uint8": np.uint8,
    }
    with np.load(root / name, allow_pickle=False) as archive:
        if set(archive.files) != {k for k, v in contracts.items() if v is not None}:
            raise ValueError("original graph raw array names differ")
        for key, contract in contracts.items():
            if contract is None:
                arrays[key] = None
                continue
            raw = archive[key].copy()
            if raw.dtype != np.uint8 or old.digest(raw.tobytes()) != contract["native_sha256"]:
                raise ValueError("original graph original tensor bits differ")
            if (
                contract["numel"] != int(np.prod(contract["shape"]))
                or raw.size != contract["numel"] * contract["element_size"]
            ):
                raise ValueError("original graph tensor extent differs")
            if key not in ("cpu_rng", "cuda_rng") and contract["is_cuda"] is not True:
                raise ValueError("original graph native arrays must be CUDA")
            if contract["dtype"] == "torch.bfloat16":
                array = (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
            elif contract["dtype"] in mappings:
                array = raw.view(mappings[contract["dtype"]])
            else:
                raise ValueError("original graph native tensor dtype unsupported")
            arrays[key] = array.reshape(contract["shape"])
    return arrays


def read_events(root: Path, observer_sha: str) -> list[dict[str, Any]]:
    records: dict[int, list[dict[str, Any]]] = {}
    for path in sorted(root.glob("*.json")):
        match = re.fullmatch(r"([1-9][0-9]*)-([0-9]{7})\.json", path.name)
        if match is None:
            raise ValueError("original graph event filename malformed")
        event = _parsed(path.read_bytes())
        if not isinstance(event, dict) or set(event) != {"stage", "context", "payload"}:
            raise ValueError("original graph raw event schema differs")
        records.setdefault(int(match[1]), []).append(
            dict(event, pid=int(match[1]), sequence=int(match[2]))
        )
    active = []
    for pid, events in records.items():
        events.sort(key=lambda e: e["sequence"])
        if [e["sequence"] for e in events] != list(range(len(events))) or not events:
            raise ValueError("original graph event sequence incomplete")
        installs = [e for e in events if e["stage"] == "observer_install"]
        if (
            len(installs) != 1
            or events[0] is not installs[0]
            or installs[0]["payload"]
            != {
                "sha256": observer_sha,
                "capture_tensor_snapshots": False,
                "constructor_patched": False,
            }
        ):
            raise ValueError("original graph observer PID/source identity differs")
        if any(e["context"] is not None for e in events):
            active.append(pid)
    if len(active) != 1:
        raise ValueError("original graph requires exactly one active native worker PID")
    serving = records[active[0]]
    headers = [e["payload"] for e in serving if e["stage"] == "source_hook"]
    header_keys = [(h["relative"], h["callable"]["qualname"]) for h in headers]
    if len(header_keys) != len(set(header_keys)):
        raise ValueError("active original graph source headers duplicated")
    source_headers = dict(zip(header_keys, headers, strict=True))
    process_evidence = []
    for pid, events in records.items():
        import_headers = [e for e in events if e["stage"] == "source_hook"]
        keys = [
            (e["payload"].get("relative"), e["payload"].get("callable", {}).get("qualname"))
            for e in import_headers
        ]
        if len(keys) != len(set(keys)):
            raise ValueError("original graph process source headers duplicated")
        if pid != active[0]:
            if any(e["stage"] not in {"observer_install", "source_hook"} for e in events):
                raise ValueError("inactive original graph PID emitted serving/capture events")
            for key, event in zip(keys, import_headers, strict=True):
                if key not in source_headers or event["payload"] != source_headers[key]:
                    raise ValueError(
                        "inactive original graph source header differs from serving worker"
                    )
        process_evidence.append(
            {
                "pid": pid,
                "active": pid == active[0],
                "sequences": [e["sequence"] for e in events],
                "stages": [e["stage"] for e in events],
                "source_headers": [e["payload"] for e in import_headers],
            }
        )
    # Every PID remains represented in derived provenance; raw files stay unchanged.
    serving[0]["process_evidence"] = process_evidence
    return serving


def split_visits(events: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    visits = []
    current: list[dict[str, Any]] | None = None
    for event in events:
        if event["context"] is None:
            continue
        if event["stage"] == "original_greedy_route":
            if current is not None:
                raise ValueError("nested original greedy visit")
            current = []
        elif event["stage"] == "worker_entry" and current is None:
            current = []
        if current is None:
            raise ValueError("native graph event outside actual serving visit")
        current.append(event)
        if event["stage"] == "worker_exit":
            visits.append(current)
            current = None
    if current is not None:
        raise ValueError("native original graph visit incomplete")
    return visits


def one(events: list[dict[str, Any]], stage: str) -> dict[str, Any]:
    found = [e for e in events if e["stage"] == stage]
    if len(found) != 1:
        raise ValueError("original graph native stage cardinality differs: " + stage)
    return found[0]


def bit_equal(left: Any, right: Any) -> bool:
    return (
        left is None
        and right is None
        or left is not None
        and right is not None
        and left.dtype == right.dtype
        and left.shape == right.shape
        and left.tobytes() == right.tobytes()
    )


def verify_greedy_block(
    root: Path, events: list[dict[str, Any]], prefix_length: int
) -> dict[str, Any]:
    import numpy as np

    entry_event, exit_event = one(events, "accept_entry"), one(events, "accept_exit")
    entry, after = read_arrays(root, entry_event), read_arrays(root, exit_event)
    if (
        entry_event["payload"]["q_is_none"] is not True
        or entry_event["payload"]["all_greedy"] is not True
        or entry_event["payload"]["bs"] != 1
        or entry_event["payload"]["use_triton"] is not True
        or exit_event["payload"]["use_triton"] is not True
    ):
        raise ValueError("original native greedy None-q/fused route differs")
    candidates, logits, prefix = entry["candidates"], entry["target_logits"], entry["prefix_lens"]
    if (
        candidates.dtype != np.int64
        or candidates.shape != (1, 8)
        or logits.shape != (8, 248320)
        or not np.isfinite(logits).all()
        or prefix.shape != (1,)
        or prefix.tolist() != [prefix_length]
    ):
        raise ValueError("original greedy actual proposal/logit/frontier schema differs")
    target = np.argmax(logits, axis=-1).reshape(1, 8)
    accept = 0
    while accept < 7 and candidates[0, accept + 1] == target[0, accept]:
        accept += 1
    commit = accept + 1
    bonus = int(target[0, accept])
    out = np.concatenate((candidates[:, 1:], np.zeros((1, 1), dtype=np.int64)), axis=1)
    out[0, accept] = bonus
    expected = {
        "accept_len": np.array([accept], dtype=np.int32),
        "commit_lens": np.array([commit], dtype=np.int32),
        "bonus": np.array([bonus], dtype=np.int64),
        "out_tokens": out,
        "new_seq_lens": np.array([prefix_length + commit], dtype=np.int64),
        "target_predict": target.astype(np.int64),
    }
    raw_return = read_arrays(root, one(events, "accept_raw_exit"))
    for i, key in enumerate(
        ("accept_len", "commit_lens", "bonus", "out_tokens", "new_seq_lens", "target_predict")
    ):
        if not bit_equal(raw_return["return_" + str(i)], after[key]):
            raise ValueError("native named return differs from preserved raw return")
    for key in ("cpu_rng", "cuda_rng"):
        if not bit_equal(entry[key], after[key]):
            raise ValueError("native greedy accept unexpectedly changed RNG state")
    numeric = all(bit_equal(after[k], v) for k, v in expected.items())
    fused_before, fused_after = (
        read_arrays(root, one(events, "fused_entry")),
        read_arrays(root, one(events, "fused_exit")),
    )
    for key in ("candidates", "target_top1", "prefix_lens"):
        if not bit_equal(fused_before[key], fused_after[key]):
            raise ValueError("native fused immutable input bytes changed")
    if (
        not bit_equal(fused_before["candidates"], candidates)
        or not bit_equal(fused_before["target_top1"], after["target_predict"])
        or not bit_equal(fused_before["prefix_lens"], entry["prefix_lens"])
    ):
        raise ValueError("native fused input differs from actual accept logits/candidates")
    # Full newly allocated buffers are archived at the actual native call boundary.
    slot = entry_event["payload"]["slot"]
    if exit_event["payload"]["slot"] != (slot + 1) % 2 or exit_event["payload"]["capacity"] < 1:
        raise ValueError("native alternating output slot/capacity differs")
    names = {
        "accept_lens_out": "accept_len",
        "commit_lens_out": "commit_lens",
        "bonus_ids_out": "bonus",
        "out_tokens_out": "out_tokens",
        "new_seq_lens_out": "new_seq_lens",
    }
    numeric = numeric and all(bit_equal(fused_after[k], expected[v]) for k, v in names.items())
    for key, before in fused_before.items():
        if (
            "_cache_" in key
            and not key.endswith("_" + str(slot))
            and not bit_equal(before, fused_after[key])
        ):
            raise ValueError("native inactive pingpong cache bytes mutated")
    for key, kind in (
        ("commit_lens", "commit_lens"),
        ("bonus_id", "bonus"),
        ("out_tokens", "out_tokens"),
        ("new_seq_lens", "new_seq_lens"),
    ):
        active = fused_after[key + "_cache_" + str(slot)]
        numeric = numeric and bit_equal(active[:1], expected[kind])
        if not bit_equal(fused_before[key + "_cache_" + str(slot)][1:], active[1:]):
            raise ValueError("native inactive cache allocation rows mutated")
    if not bit_equal(fused_before["accept_cache"][1:], fused_after["accept_cache"][1:]):
        raise ValueError("native shared accept cache inactive rows mutated")
    mamba = read_arrays(root, one(events, "mamba_commit_entry"))
    native_accept = int(after["accept_len"][0])
    native_commit = int(after["commit_lens"][0])
    native_bonus = int(after["bonus"][0])
    if not 0 <= native_accept <= 7 or native_commit != native_accept + 1:
        raise ValueError("native committed count schema inconsistent")
    if (
        after["new_seq_lens"].tolist() != [prefix_length + native_commit]
        or after["out_tokens"].shape != (1, 8)
        or int(after["out_tokens"][0, native_accept]) != native_bonus
    ):
        raise ValueError("native committed bonus/frontier schema inconsistent")
    callback = read_arrays(root, one(events, "mamba_native_callback"))
    if callback["last_correct_step_indices"].tolist() != [native_commit - 1]:
        raise ValueError("native Mamba callback index differs from committed bonus")
    draft = read_arrays(root, one(events, "draft_kv_commit_entry"))
    next_input = read_arrays(root, one(events, "next_draft_entry"))
    numeric = (
        numeric
        and mamba["seq_lens_pre_verify"].tolist() == [prefix_length]
        and mamba["seq_lens_post_verify"].tolist() == [prefix_length + commit]
        and bit_equal(mamba["commit_lens"], expected["commit_lens"])
        and bit_equal(draft["commit_lens"], expected["commit_lens"])
        and bit_equal(next_input["bonus_tokens"], expected["bonus"])
        and bit_equal(next_input["new_seq_lens"], expected["new_seq_lens"])
    )
    return {
        "native_numeric_met": bool(numeric),
        "accept_len": native_accept,
        "commit_len": native_commit,
        "bonus": native_bonus,
        "committed_ids": after["out_tokens"][0, :native_commit].tolist(),
        "full_out_tokens": after["out_tokens"][0].tolist(),
        "oracle_accept_len": accept,
        "oracle_bonus": bonus,
        "target_predict": target[0].tolist(),
        "candidates": candidates[0].tolist(),
        "logits_artifact": entry_event["payload"]["arrays"],
        "prefix_length": prefix_length,
    }


def audit_phase(
    root: Path,
    phase: str,
    cases: list[dict[str, Any]],
    rows: list[dict[str, Any]],
    observer_sha: str,
    deadline: float,
) -> dict[str, Any]:
    """Audit actual native boundaries; never infer coverage from startup flags."""
    import numpy as np
    import original_graph_observer as observer

    check_deadline(deadline)
    expected_controls = [
        (False, None, -1),
        (True, None, -1),
        *(
            (ready, active, generation)
            for generation, case in enumerate(cases)
            for ready, active in ((True, case["rid"]), (True, None))
        ),
        (False, None, len(cases)),
    ]
    expected_control_files = {}
    for ready, active, generation in expected_controls:
        state, action = ("ready" if ready else "inactive"), ("active" if active else "clear")
        name = f"control-{generation:02d}-{state}-{action}.json"
        expected_control_files[name] = {"ready": ready, "active": active, "generation": generation}
    if {
        p.name: _parsed(p.read_bytes()) for p in root.glob("control-*.json")
    } != expected_control_files:
        raise ValueError("per-request controller activation/clear evidence differs")
    events = read_events(root / "events", observer_sha)
    hooks = [e["payload"] for e in events if e["stage"] == "source_hook"]
    names = [h["callable"]["qualname"] for h in hooks]
    common = {
        "TpModelWorker.forward_batch_generation",
        "ModelRunner._forward_raw",
        "DecodeCudaGraphRunner.can_run_graph",
        "DecodeCudaGraphRunner.execute",
        "FullCudaGraphBackend.replay",
    }
    original_names = {
        *(
            "DFlashWorkerV2." + n
            for n in (
                "__init__",
                "init_cuda_graphs",
                "forward_batch_generation",
                "_accept_block",
                "_propose_selector_block",
                "_selector_sampling_accept",
                "_update_target_mamba_state_after_verify",
                "_append_target_hidden_to_draft_kv_by_loc",
                "_make_next_draft_input_decode",
            )
        ),
        "_SelectorDraftSampler.stage_sampling_params",
        "_SelectorDraftSampler.__call__",
        "make_draft_block_spec_info",
        "make_draft_sampler_capture_hook",
        "resolve_greedy_mask",
        "CandidateSelector.sample_path",
        "selector_walk_triton",
        "_compute_dflash_accept_bonus_triton_unchecked",
        "SpeculativeAlgorithm.get_num_tokens_per_req_for_target_verify",
        "DFlashVerifyInput.__post_init__",
        "DFlashDraftInputV2.__post_init__",
    }
    expected_names = common | (original_names if phase != "ordinary_off" else set())
    if len(names) != len(set(names)) or set(names) != expected_names:
        raise ValueError("native source hook closure incomplete or duplicated")
    for hook in hooks:
        if observer.SOURCE_PINS.get(hook["relative"]) != hook["sha256"]:
            raise ValueError("native live callable source SHA differs")
    original = phase != "ordinary_off"
    bindings = [e for e in events if e["stage"] == "native_bindings"]
    if original:
        if len(bindings) != 1 or bindings[0]["payload"] != {
            "selector_kernel": True,
            "fused_greedy_kernel": True,
            "helper_imports": True,
            "simulation_value": -1.0,
            "simulation_type": "float",
            "constructor_patched": False,
        }:
            raise ValueError("actual original native imported bindings differ")
    elif bindings or set(names) != common:
        raise ValueError("ordinary reference contains original worker bindings")
    setups = [e["payload"] for e in events if e["stage"] == "capture_setup"]
    if original:
        if len(setups) != 1 or setups[0]["head_attached"] is not (phase == "original_on"):
            raise ValueError("native original draft shared head/source setup differs")
        if phase == "original_on" and (
            setups[0]["sampler_type"]
            != "sglang.srt.speculative.dflash_worker_v2._SelectorDraftSampler"
            or setups[0]["capture_tail_qualnames"]
            != ["make_draft_sampler_capture_hook.<locals>.capture_hook"]
            or not setups[0]["target_runner_present"]
            or not setups[0]["draft_runner_present"]
        ):
            raise ValueError("native both-role folded capture setup differs")
        if phase != "original_on" and (
            setups[0]["sampler_type"] is not None or setups[0]["capture_tail_qualnames"]
        ):
            raise ValueError("OFF original unexpectedly installs folded sampler")
    elif setups:
        raise ValueError("ordinary reference contains speculative capture setup")
    visits = split_visits(events)
    by_id: dict[str, list[list[dict[str, Any]]]] = {c["rid"]: [] for c in cases}
    for visit in visits:
        ctx = visit[0]["context"]
        rid = ctx["request_ids"][0]
        if (
            rid not in by_id
            or ctx["request_ids"] != [rid]
            or any(e["context"] != ctx for e in visit)
        ):
            raise ValueError("actual native visit request/context differs")
        by_id[rid].append(visit)
    if [row["rid"] for row in rows] != [c["rid"] for c in cases]:
        raise ValueError("native response collection incomplete or reordered")
    sampling_expected = {
        "temperatures": [[1.0]],
        "top_ks": [1],
        "top_ps": [1.0],
        "min_ps": [0.0],
        "is_all_greedy": True,
        "is_any_greedy": True,
        "sampling_seed": None,
        "custom_processors": False,
        "grammar": False,
    }
    case_results = []
    logit_rows = []
    for generation, (case, row) in enumerate(zip(cases, rows, strict=True)):
        check_deadline(deadline)
        rid = case["rid"]
        history: list[int] = []
        pool = None
        blocks = []
        case_numeric = True
        graph_pairs = 0
        for index, visit in enumerate(by_id[rid]):
            check_deadline(deadline)
            ctx = visit[0]["context"]
            request = ctx["requests"][0]
            if (
                ctx["activation_generation"] != generation
                or request["rid"] != rid
                or request["origin_input_ids"] != case["input_ids"]
                or request["output_ids"] != history
                or request["require_reasoning"] is not False
                or ((index == 0) != ("EXTEND" in ctx["forward_mode"]))
            ):
                raise ValueError("native actual prefix/frontier/activation mapping differs")
            start = len(case["input_ids"]) + len(history) - 1
            entry = one(visit, "worker_entry")
            if entry["payload"]["sampling"] != sampling_expected:
                raise ValueError("native normalized greedy sampling differs")
            entry_arrays = read_arrays(root / "events", entry)
            actual_pool = entry_arrays["batch_pool"].tolist()
            if (
                len(actual_pool) != 1
                or actual_pool[0] < 0
                or pool is not None
                and pool != actual_pool
            ):
                raise ValueError("native same-request allocator mapping differs")
            pool = actual_pool
            exit_event = one(visit, "worker_exit")
            output = read_arrays(root / "events", exit_event)
            forwards = [e for e in visit if e["stage"] == "forward_entry"]
            forward_exits = [e for e in visit if e["stage"] == "forward_exit"]
            if len(forwards) != len(forward_exits):
                raise ValueError("native forward entry/exit cardinality differs")
            if original:
                route = one(visit, "original_greedy_route")["payload"]
                if not all(route["greedy_predicates"].values()):
                    raise ValueError("actual original greedy named route predicate failed")
            decode = original and index > 0
            expected_roles = (
                ["draft", "target_verify"]
                if decode
                else ["target_verify" if original else "ordinary"]
            )
            if [e["payload"]["role"] for e in forwards] != expected_roles:
                raise ValueError("native actual forward role sequence differs")
            replay_entries = [e for e in visit if e["stage"] == "full_replay_entry"]
            if (phase != "original_on" or not decode) and (
                replay_entries or any(e["payload"]["can_run_graph"] for e in forward_exits)
            ):
                raise ValueError("OFF/prefill native route unexpectedly replays graph")
            for fwd, ex in zip(forwards, forward_exits, strict=True):
                role = fwd["payload"]["role"]
                data = read_arrays(root / "events", fwd)
                values = read_arrays(root / "events", ex)
                if data["req_pool_indices"].tolist() != pool:
                    raise ValueError("native runner request pool differs from actual worker")
                if decode:
                    if fwd["payload"]["spec_width"] != 8 or fwd["payload"]["batch_size"] != 1:
                        raise ValueError("native DFlash role does not use width8 singleton")
                    if data["seq_lens"].tolist() != [start]:
                        raise ValueError("native width8 committed GPU prefix length differs")
                    if data["positions"].tolist() != list(range(start, start + 8)):
                        raise ValueError("native width8 absolute positions differ")
                if not decode:
                    expected_positions = (
                        list(range(len(case["input_ids"]))) if index == 0 else [start]
                    )
                    expected_input = case["input_ids"] if index == 0 else [history[-1]]
                    if data["input_ids"].tolist() != expected_input:
                        raise ValueError("native ordinary/prefill consumed token IDs differ")
                    if data["positions"].tolist() != expected_positions:
                        raise ValueError("native ordinary/prefill absolute positions differ")
                logits = values["returned_logits"]
                if role != "draft":
                    if (
                        logits is None
                        or logits.shape != ((8, 248320) if decode else (1, 248320))
                        or not np.isfinite(logits).all()
                    ):
                        raise ValueError("native conditional logits schema differs")
                    logit_rows.append(
                        {
                            "rid": rid,
                            "prefix_output_ids": list(history),
                            "origin_input_ids": case["input_ids"],
                            "positions": data["positions"].tolist(),
                            "event": ex,
                            "decode": decode,
                        }
                    )
            if decode:
                captured_target = read_arrays(root / "events", forward_exits[-1])["returned_logits"]
                accepted_logits = read_arrays(root / "events", one(visit, "accept_entry"))[
                    "target_logits"
                ]
                if not bit_equal(captured_target, accepted_logits):
                    raise ValueError("native accept logits differ from actual target forward")
                block = verify_greedy_block(root / "events", visit, start)
                logit_rows[-1]["commit_len"] = block["commit_len"]
                logit_rows[-1]["candidates"] = block["candidates"]
                candidates = block["candidates"]
                if candidates[0] != history[-1]:
                    raise ValueError("native learned proposal anchor differs from actual bonus")
                target_inputs = read_arrays(root / "events", forwards[-1])
                if target_inputs["input_ids"].tolist() != candidates:
                    raise ValueError("native verify input does not equal actual learned candidates")
                if phase == "original_on":
                    if (
                        len(replay_entries) != 2
                        or [e["payload"]["role"] for e in replay_entries] != expected_roles
                    ):
                        raise ValueError("both actual DFlash role replays missing")
                    for role, fwd in zip(expected_roles, forwards, strict=True):
                        selected = [e for e in visit if e["payload"].get("role") == role]
                        ordered = [
                            e["stage"]
                            for e in selected
                            if e["stage"]
                            in {
                                "forward_entry",
                                "decode_execute_entry",
                                "full_replay_entry",
                                "full_replay_exit",
                                "decode_execute_exit",
                                "forward_exit",
                            }
                        ]
                        if ordered != [
                            "forward_entry",
                            "decode_execute_entry",
                            "full_replay_entry",
                            "full_replay_exit",
                            "decode_execute_exit",
                            "forward_exit",
                        ]:
                            raise ValueError("native replay boundary order differs")
                        eligibility_events = [
                            e for e in selected if e["stage"] == "graph_eligibility"
                        ]
                        expected_eligibility_count = 2 if role == "target_verify" else 1
                        if len(eligibility_events) != expected_eligibility_count:
                            raise ValueError("native source eligibility call count differs")
                        eligibility = eligibility_events[-1]["payload"]
                        if any(e["payload"] != eligibility for e in eligibility_events):
                            raise ValueError("native repeated eligibility results differ")
                        if (
                            not eligibility["eligible"]
                            or eligibility["capture_bs"] != [1]
                            or eligibility["max_bs"] != 1
                            or eligibility["captured_req_width"] != 8
                        ):
                            raise ValueError("native full graph eligibility/width differs")
                        replay = one(selected, "full_replay_entry")
                        if (
                            replay["payload"]["shape_size"] != 1
                            or replay["payload"]["raw_width"] != 8
                            or replay["payload"]["graph_type"] != "torch.cuda.graphs.CUDAGraph"
                        ):
                            raise ValueError(
                                "actual replay is not singleton native width8 full graph"
                            )
                        actual = read_arrays(root / "events", fwd)
                        executed = read_arrays(
                            root / "events", one(selected, "decode_execute_entry")
                        )
                        staged = read_arrays(root / "events", replay)
                        for key in (
                            "input_ids",
                            "positions",
                            "out_cache_loc",
                            "seq_lens",
                            "req_pool_indices",
                        ):
                            if (
                                not bit_equal(actual[key], executed[key])
                                or not bit_equal(actual[key], staged[key])
                                or not bit_equal(staged[key], staged["staged_" + key])
                            ):
                                raise ValueError("actual/staged full replay tensor mapping differs")
                    folded = read_arrays(root / "events", one(visit, "folded_selector_output"))
                    if not one(visit, "folded_selector_output")["payload"]["q_is_none"]:
                        raise ValueError("folded original route unexpectedly sets ratio q")
                    validate_folded_greedy(folded, candidates)
                    if any(e["stage"].startswith("eager_selector") for e in visit):
                        raise ValueError("ON native route used eager selector")
                    graph_pairs += 1
                else:
                    eager = read_arrays(root / "events", one(visit, "eager_selector_exit"))
                    if (
                        eager["proposed_tail"].reshape(-1).tolist() != candidates[1:]
                        or not one(visit, "eager_selector_exit")["payload"]["q_is_none"]
                        or not one(visit, "eager_selector_exit")["payload"]["head_attached"]
                    ):
                        raise ValueError("native eager learned proposal consumption differs")
                if (
                    output["next_token_ids"].reshape(-1).tolist() != block["full_out_tokens"]
                    or output["accept_lens"].tolist() != [block["commit_len"]]
                    or output["next_bonus"].tolist() != [block["bonus"]]
                    or output["new_seq_lens"].tolist() != [start + block["commit_len"]]
                    or output["next_seq_lens"].tolist() != [start + block["commit_len"]]
                ):
                    raise ValueError("native worker return differs from committed prefix/bonus")
                history += block["committed_ids"]
                blocks.append(block)
            else:
                for rng_key in ("cpu_rng", "cuda_rng"):
                    if not bit_equal(entry_arrays[rng_key], output[rng_key]):
                        raise ValueError("native ordinary/prefill greedy route changed RNG state")
                logits = read_arrays(root / "events", forward_exits[-1])["returned_logits"]
                token = output["next_token_ids"].reshape(-1).tolist()
                if len(token) != 1:
                    raise ValueError("native ordinary/prefill token count schema differs")
                case_numeric = case_numeric and token == np.argmax(logits, axis=-1).tolist()
                history += token
        emitted = row["raw_response"]["output_ids"]
        if not by_id[rid] or history[: len(emitted)] != emitted or len(emitted) > len(history):
            raise ValueError("native committed prefix differs from emitted response")
        meta = row["raw_response"]["meta_info"]
        if blocks and any(
            meta.get(k) != value
            for k, value in (
                ("spec_verify_ct", len(blocks)),
                ("spec_num_correct_drafts", sum(b["accept_len"] for b in blocks)),
                ("spec_num_proposed_drafts", 7 * len(blocks)),
            )
        ):
            raise ValueError("native block counters differ from actual server counters")
        if pool is None:
            raise ValueError("native actual request pool missing")
        case_results.append(
            {
                "rid": rid,
                "stored_native_ids": history,
                "native_pool": pool[0],
                "emitted_ids": emitted,
                "blocks": blocks,
                "graph_pairs": graph_pairs,
                "native_numeric_met": bool(case_numeric),
                "visits": len(by_id[rid]),
            }
        )
    lifecycle_errors = lifecycle_probe.validate_lifecycle_records(
        root / "lifecycle", [c["rid"] for c in cases]
    )
    lifecycle_records = [
        json.loads(line)
        for file in sorted((root / "lifecycle").glob("lifecycle-*.jsonl"))
        for line in file.read_text().splitlines()
    ]
    allocations = {r["rid"]: r for r in lifecycle_records if r["event"] == "request_alloc"}
    quiet = {r["rid"]: r for r in lifecycle_records if r["event"] == "quiescent"}
    if sorted(allocations, key=lambda rid: allocations[rid]["seq"]) != [c["rid"] for c in cases]:
        lifecycle_errors.append("allocation order differs from frozen singleton panel")
    release = {r["rid"]: r for r in lifecycle_records if r["event"] == "release_before"}
    for case_result, row in zip(case_results, rows, strict=True):
        r = release.get(row["rid"])
        if (
            r is None
            or r["row"] != case_result["native_pool"]
            or r["pid"] != events[0]["pid"]
            or allocations[row["rid"]]["row"] != case_result["native_pool"]
            or r["reasoning"].get("require_reasoning") is not False
            or r["output_ids"] != case_result["stored_native_ids"]
            or r["emitted_ids"] != row["raw_response"]["output_ids"]
            or r["finished_len"] != len(r["emitted_ids"])
            or r["finished_reason"] != row["raw_response"]["meta_info"]["finish_reason"]
        ):
            lifecycle_errors.append(
                row["rid"] + ": native retained-tail/release response mapping differs"
            )
    for previous, following in zip(cases, cases[1:], strict=False):
        a, b = allocations.get(previous["rid"]), allocations.get(following["rid"])
        if (
            a is None
            or b is None
            or quiet.get(previous["rid"], {}).get("seq", float("inf")) >= b["seq"]
        ):
            lifecycle_errors.append("next allocation before previous complete quiescence")
        if (
            previous["family"] == "terminal"
            and previous["kind"] != "sentinel"
            and (
                a is None
                or b is None
                or a["pid"] != b["pid"]
                or a["row"] != b["row"]
                or b["generation"] != a["generation"] + 1
            )
        ):
            lifecycle_errors.append("terminal/sentinel request slot reuse coverage missing")
    check_deadline(deadline)
    return {
        "protocol_met": True,
        "native_numeric_met": all(
            c["native_numeric_met"] and all(b["native_numeric_met"] for b in c["blocks"])
            for c in case_results
        ),
        "graph_coverage_met": phase != "original_on"
        or all(c["graph_pairs"] > 0 for c in case_results),
        "cases": case_results,
        "lifecycle_met": not lifecycle_errors,
        "lifecycle_errors": lifecycle_errors,
        "logit_rows": logit_rows,
        "active_pid": events[0]["pid"],
        "process_evidence": events[0]["process_evidence"],
    }


def assemble_report(
    root: Path,
    stage: str,
    cases: list[dict[str, Any]],
    phase_rows: dict[str, list[dict[str, Any]]],
    phase_audits: dict[str, dict[str, Any]],
    reference_root: Path | None,
    tokenizer: Any,
    deadline: float,
) -> dict[str, Any]:
    """Keep behavioral, native seam, stopping and coverage findings distinct."""
    check_deadline(deadline)
    reference_rows = phase_rows.get("ordinary_off")
    if stage == "B":
        if reference_root is None:
            raise ValueError("B lacks immutable ordinary A response reference")
        reference_rows = [
            dict(
                rid=c["rid"],
                raw_response=_parsed(
                    (reference_root / "ordinary_off" / (c["rid"] + "-response.body")).read_bytes()
                ),
            )
            for c in cases
        ]
    if reference_rows is None:
        raise ValueError("ordinary behavioral reference absent")
    identity_rows = []
    task_findings = []
    stops = {}
    for phase, rows in phase_rows.items():
        check_deadline(deadline)
        stops[phase] = terminal.terminal_coverage(
            [c for c in cases if c["family"] == "terminal"],
            {r["rid"]: r["raw_response"] for r in rows if r["family"] == "terminal"},
            tokenizer,
        )
        for case, row, ref in zip(cases, rows, reference_rows, strict=True):
            actual, baseline = row["raw_response"], ref["raw_response"]
            fields = {k: actual[k] == baseline[k] for k in ("output_ids", "text")}
            fields["finish_reason"] = (
                actual["meta_info"]["finish_reason"] == baseline["meta_info"]["finish_reason"]
            )
            fields["completion_tokens"] = (
                actual["meta_info"]["completion_tokens"]
                == baseline["meta_info"]["completion_tokens"]
            )
            identity_rows.append(
                {
                    "phase": phase,
                    "rid": case["rid"],
                    "equal": all(fields.values()),
                    "fields": fields,
                }
            )
            if case["family"] == "task":
                task_findings.append(
                    {
                        "phase": phase,
                        "rid": case["rid"],
                        "completion_met": row["task_completion_met"],
                        "exact_success_met": row["task_score"]["success"],
                    }
                )
    flags = {
        "protocol_met": all(a["protocol_met"] for a in phase_audits.values()),
        "greedy_identity_met": all(r["equal"] for r in identity_rows)
        and all(a["native_numeric_met"] for a in phase_audits.values()),
        "task_completion_met": all(r["completion_met"] for r in task_findings),
        "task_exact_success_met": all(r["exact_success_met"] for r in task_findings),
        "graph_coverage_met": all(a["graph_coverage_met"] for a in phase_audits.values()),
        "stopping_coverage_met": all(v["passed"] for v in stops.values()),
        "lifecycle_met": all(a["lifecycle_met"] for a in phase_audits.values()),
    }
    report = {
        "status": "graph_collection_complete"
        if flags["graph_coverage_met"] and flags["stopping_coverage_met"]
        else "coverage_unmet",
        "stage": stage,
        **flags,
        "gate_pass": all(flags.values()),
        "graph_coverage_scope": plan(stage)["graph_coverage_scope"],
        "identity_findings": identity_rows,
        "task_findings": task_findings,
        "terminal_coverage": stops,
        "phase_audits": phase_audits,
        "logit_scope": plan(stage)["logit_scope"],
        "descriptive_logit_findings": descriptive_logits(
            root, phase_audits, reference_root, deadline
        ),
        "state_scope": (
            "Pinned Mamba/draft-KV native callable and commit arguments plus next "
            "actual frontier; no full hidden-state byte equivalence claim"
        ),
        "rng_scope": (
            "Native generators archived at actual boundaries; no reset or "
            "cross-phase same-state gate"
        ),
        "timing_scope": plan(stage)["timing_scope"],
    }
    check_deadline(deadline)
    return report


def descriptive_logits(
    root: Path,
    audits: dict[str, dict[str, Any]],
    reference_root: Path | None,
    deadline: float,
) -> list[dict[str, Any]]:
    """Only same native conditional prefix rows are comparable; never a gate."""
    import numpy as np

    reference_audit = audits.get("ordinary_off")
    reference_events = root / "ordinary_off" / "events"
    if reference_audit is None:
        if reference_root is None:
            raise ValueError("descriptive logits have no immutable ordinary reference")
        reference_audit = _parsed((reference_root / "ordinary_off-audit.json").read_bytes())
        reference_events = reference_root / "ordinary_off" / "events"

    def expand(
        directory: Path, audit: dict[str, Any]
    ) -> dict[tuple[Any, ...], tuple[Any, dict[str, Any]]]:
        result = {}
        for row in audit["logit_rows"]:
            check_deadline(deadline)
            values = read_arrays(directory, row["event"])["returned_logits"]
            for index in range(row.get("commit_len", 1)):
                prefix = row["prefix_output_ids"] + row.get("candidates", [])[1 : index + 1]
                key = (row["rid"], tuple(row["origin_input_ids"]), tuple(prefix))
                if key in result:
                    raise ValueError("duplicate actual conditional logit prefix")
                result[key] = (
                    values[index],
                    row["event"]["payload"]["arrays"]["contracts"]["returned_logits"],
                )
        return result

    baseline = expand(reference_events, reference_audit)
    findings = []
    for phase, audit in audits.items():
        actual = expand(root / phase / "events", audit)
        for key, (vector, contract) in actual.items():
            check_deadline(deadline)
            ref = baseline.get(key)
            item = {
                "phase": phase,
                "rid": key[0],
                "prefix_output_ids": list(key[2]),
                "comparable": ref is not None,
            }
            if ref is not None:
                other, other_contract = ref
                order = np.argsort(vector, kind="stable")[-2:][::-1]
                ref_order = np.argsort(other, kind="stable")[-2:][::-1]
                item |= {
                    "native_dtype_equal": contract["dtype"] == other_contract["dtype"],
                    "numeric_equal": bool(np.array_equal(vector, other)),
                    "max_abs_delta": float(
                        np.max(np.abs(vector.astype(np.float64) - other.astype(np.float64)))
                    ),
                    "actual_argmax": int(np.argmax(vector)),
                    "ordinary_argmax": int(np.argmax(other)),
                    "actual_top2": order.tolist(),
                    "ordinary_top2": ref_order.tolist(),
                    "actual_margin": float(vector[order[0]] - vector[order[1]]),
                    "ordinary_margin": float(other[ref_order[0]] - other[ref_order[1]]),
                }
            findings.append(item)
    return findings


def validate_folded_greedy(folded: dict[str, Any], candidates: list[int]) -> None:
    import numpy as np

    if folded["sampler_out"].reshape(-1).tolist() != candidates[1:]:
        raise ValueError("actual folded learned selector output not consumed")
    if folded["sampler_greedy_mask"].tolist() != [True] or folded[
        "sampler_temperatures"
    ].tolist() != [1.0]:
        raise ValueError("actual folded selector greedy params differ")
    q, ids = folded["sampler_q_out"], folded["sampler_candidate_out"]
    if (
        q.dtype != np.float32
        or ids.dtype != np.int64
        or folded["sampler_out"].dtype != np.int64
        or folded["sampler_greedy_mask"].dtype != np.bool_
        or folded["sampler_temperatures"].dtype != np.float32
    ):
        raise ValueError("native folded selector tensor dtype differs")
    if (
        q.shape != ids.shape
        or q.ndim != 3
        or q.shape[:2] != (1, 7)
        or not np.isfinite(q).all()
        or not np.all((q == 0) | (q == 1))
        or not np.all(q.sum(axis=-1) == 1)
        or ids[0, np.arange(7), np.argmax(q[0], axis=-1)].tolist() != candidates[1:]
    ):
        raise ValueError("folded native greedy sparse q is not consumed point mass")

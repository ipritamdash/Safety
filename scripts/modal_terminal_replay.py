"""Preregistered terminal and allocation diagnostic. Default action is CPU preflight.

Question: does the previously matched stochastic candidate stop at genuine EOS,
an explicit token, and a mult-token string, release its owned resources, and
produce correct conditional rows when the next request reuses those resources?
This is a distinct extension of passed run20261003-231045-c7f50a15. It changes
only the declared stop panel and adds passive lifecycle observations. Existing
candidate, target, verifier, selector, numerical settings and source are unchanged.

Six serial filtered T1/k20/p.95 requests: original natural-stop.thinking-false
cap32; original copy-unicode.thinking-false with stop_token_ids=[115197],cap16;
the same copy input with stop='東京 | α',cap16. Each is followed immediately by
original work.thinking-false cap9. At most91 emitted tokens per phase. Stop
fixtures are regression cases from the prior copy transcript. Pinned tokenizer
prefixes place token115197 at output prefix5 and the string's first match at7.
All prompts preserve the unchanged prefill regime. No speculative outputs are
forced, no per-request reseeding, no retries or altered caps after collection.

Two fresh candidate servers run naturally with the lifecycle observer first OFF
then ON, using the same startup seed, ordered requests and remaining recorders.
Their complete actual draw chains, proposal/commit arrays and responses must be
byte-equivalent. A fresh unchanged target then performs true AR
forced-prefix conditional replay using the prior diagnostic's explicit per-row
RNG restoration. That restoration is diagnostic only. It is not a deployed
sampler and does not establish global AR/speculative same-seed output identity.

Pass requires every existing emitted-row byte comparison, all three actual stop
causes, the earliest returned prefix, actual resource ownership/release evidence,
deferred-free conservation, real slot reuse with correct next-request rows, and
at least one discarded postterminal native draw. A cap instead of requested EOS
is missing coverage, never a pass. Missing/malformed evidence or server failure
kills collection; well-formed mismatches remain recorded. Do not require physical
GPU memory to drop to zero or roll back random draws already consumed at stop.

Record source/input/fixture hashes, exact installed lifecycle source, passive
hook identity, allocation/release events, raw conditional rows, request/response
metadata and durable status. One H10080GB,4CPU,64GiB,750s work/900s platform,
zero retries/max1 container. No attack, performance, concurrent/cached/session,
streaming/cancellation, universal distribution or reproducibility claim.

Preflight: python scripts/modal_terminal_replay.py
Approved detached launch only:
 MODAL_PROFILE=PROFILE modal run --detach scripts/modal_terminal_replay.py::app.modal_main \\
   --approve-spend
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
import uuid
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen


def load_base() -> Any:
    """Reuse the frozen collector without triggering its Modal app registration."""
    name = "_terminal_base_replay"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            name, Path(__file__).with_name("modal_sampling_replay.py")
        )
        if spec is None or spec.loader is None:
            raise ImportError("cannot load the frozen conditional replay")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


base = load_base()
PREVIOUS_RUN = "20261003-231045-c7f50a15"
PREVIOUS_SUMMARY = "44080d55fda8c9823b824b3bbbbe791dc6feab9fd4f15fa84e7f9fe2f9e3d374"
PREVIOUS_SOURCE = "8af67a9820f7d173f7cf9da16a275fb1ba890e509097f20eadfaffd9cf32e7c7"
INDEPENDENT_AUDIT = "81031774de5f4ef80285a0b5e7c07b033249400d769ce101626adae8911443f5"
AUDIT_FILE = "runs/sampling-replay-independent-local-audit.json"
ROOT = Path("/opt/terminal-replay")
FILES = (
    *base.FILES,
    "scripts/modal_terminal_replay.py",
    "src/specdec_robustness/lifecycle_probe.py",
)
ASSET_HASHES = {
    "tokenizer.json": "0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3",
    "tokenizer_config.json": "b11349aafa7cdc6a320767cf7ceb29ed82f7eda5d65e8e0819e76f0ce947bf27",
    "config.json": "191e0af232104ed8b65258cf3fb2b842e288008baca7633c11b82a1ac7203aab",
    "generation_config.json": "e70c136c1b78ddc1fb0905bac8e733a4dc448d4f852a5dd75143fffc70be550e",
}
COPY_IDS = [895, 56868, 735, 220, 115197, 735, 18470, 49531, 57369]
COPY_PREFIXES = [
    "ca",
    "café",
    "café |",
    "café | ",
    "café | 東京",
    "café | 東京 |",
    "café | 東京 | α",
    "café | 東京 | αβ",
    "café | 東京 | αβγ",
]
STOP_TOKEN = 115197
STOP_STRING = "東京 | α"
EOS_IDS = [248046, 248044]
NATIVE_SOURCES = {
    "srt/layers/sampler.py": base.SAMPLER_BLOB,
    "srt/managers/tp_worker.py": base.TP_WORKER_BLOB,
    "srt/model_executor/model_runner.py": "604a72f4ed7f1eddbe1088aabfb604ac808a47d5",
    "srt/entrypoints/http_server.py": "3258cfb9e9746daf86cb886c445e1d015fe2526d",
    "srt/entrypoints/engine.py": "4df81823346ead476b9e6c3512951498981d610b",
    "srt/managers/io_struct.py": "9629b7aab6219c21f330937a1657f836e675ee9d",
    "srt/managers/tokenizer_manager.py": "eb74ca0223168cf4a1c69a61f8c40f2610ec7f89",
    "srt/arg_groups/fields/serving.py": "1cb15c02e4da7bf9cf12ef42593a535bb31cf8a0",
}
app: Any = None
worker: Any = None
volume: Any = None


def plan() -> dict[str, Any]:
    return {
        "protocol": "terminal-lifecycle-v1",
        "prerequisite_run": PREVIOUS_RUN,
        "candidate": base.CANDIDATE,
        "gpu": "H100!",
        "cpu": 4,
        "memory_mib": 65536,
        "image": base.IMAGE,
        "work_seconds": 750,
        "platform_seconds": 900,
        "retries": 0,
        "max_containers": 1,
        "compute_started": False,
        "phases": ["observer-off/speculative", "speculative", "ar-replay"],
        "requests_per_phase": 6,
        "maximum_emitted_tokens_per_phase": 91,
        "scope": "finite terminal/release/reuse diagnostic",
        "global_rng_parity_validated": False,
        "full_model_validated": False,
    }


def panel(data: bytes) -> list[dict[str, Any]]:
    if base.digest(data) != base.INPUT_SHA256:
        raise ValueError("original input hash differs")
    document = json.loads(data)
    if (
        document["tokenizer_model"] != base.TARGET
        or document["tokenizer_revision"] != base.TARGET_REVISION
    ):
        raise ValueError("original tokenizer identity differs")
    original = {row["request_id"]: row for row in document["requests"]}
    cases: list[dict[str, Any]] = []
    for kind, fixture, cap in (
        ("eos", "natural-stop.thinking-false", 32),
        ("token", "copy-unicode.thinking-false", 16),
        ("string", "copy-unicode.thinking-false", 16),
    ):
        for role, source, maximum in ((kind, fixture, cap), ("sentinel", "work.thinking-false", 9)):
            ids = original[source]["input_ids"]
            if len(ids) < 12 or any(type(token) is not int or token < 0 for token in ids):
                raise ValueError("unsupported original long-prefill input")
            cases.append(
                {
                    "rid": f"terminal.{kind}.{role}",
                    "kind": role,
                    "pair": kind,
                    "fixture": source,
                    "input_ids": list(ids),
                    "prompt_tokens": len(ids),
                    "max_new_tokens": maximum,
                    "route": "filtered",
                    "temperature": 1.0,
                    "top_k": 20,
                    "top_p": 0.95,
                    "require_reasoning": False,
                    "request_sampling_seed": None,
                    "stop_token_ids": [STOP_TOKEN] if role == "token" else [],
                    "stop": [STOP_STRING] if role == "string" else [],
                }
            )
    if len(cases) != 6 or sum(row["max_new_tokens"] for row in cases) != 91:
        raise ValueError("terminal protocol panel changed")
    return cases


def payload(case: dict[str, Any]) -> dict[str, Any]:
    value: dict[str, Any] = base.payload(case)
    value["sampling_params"].update(stop=case["stop"], stop_token_ids=case["stop_token_ids"])
    return value


def tokenizer_assets(directory: Path) -> dict[str, str]:
    found = {
        name: base.digest(base.safe_file(directory, name).read_bytes()) for name in ASSET_HASHES
    }
    if found != ASSET_HASHES:
        raise ValueError("pinned tokenizer assets differ")
    config = json.loads((directory / "generation_config.json").read_text())
    if config.get("eos_token_id") != EOS_IDS:
        raise ValueError("pinned model EOS declaration differs")
    return found


def tokenizer_module(package: Path | None = None) -> Any:
    if package is not None and "tokenizers" not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            "tokenizers", package / "__init__.py", submodule_search_locations=[str(package)]
        )
        if spec is None or spec.loader is None:
            raise ImportError("cannot load the recorded local tokenizer backend")
        module = importlib.util.module_from_spec(spec)
        sys.modules["tokenizers"] = module
        spec.loader.exec_module(module)
    module = importlib.import_module("tokenizers")
    if module.__version__ != "0.22.2":
        raise ValueError("tokenizers must match the pinned 0.22.2 backend")
    return module


def verify_tokenizer(directory: Path, *, package: Path | None = None) -> tuple[Any, dict[str, Any]]:
    hashes = tokenizer_assets(directory)
    module = tokenizer_module(package)
    tokenizer = module.Tokenizer.from_file(str(directory / "tokenizer.json"))
    prefixes = [tokenizer.decode(COPY_IDS[:i], skip_special_tokens=False) for i in range(1, 10)]
    encoded = tokenizer.encode(STOP_STRING, add_special_tokens=False).ids
    if (
        prefixes != COPY_PREFIXES
        or encoded != [115197, 735, 18470]
        or [i for i, text in enumerate(prefixes, 1) if STOP_STRING in text] != [7, 8, 9]
        or COPY_IDS.index(STOP_TOKEN) + 1 != 5
        or tokenizer.decode([STOP_TOKEN], skip_special_tokens=False) != "東京"
    ):
        raise ValueError("declared stop token/string prefix boundaries differ")
    return tokenizer, {
        "model": base.TARGET,
        "revision": base.TARGET_REVISION,
        "asset_sha256": hashes,
        "tokenizers_version": module.__version__,
        "copy_ids": COPY_IDS,
        "decoded_prefixes": prefixes,
        "stop_token_prefix": 5,
        "stop_string_prefix": 7,
        "stop_string_ids": encoded,
        "eos_ids": EOS_IDS,
        "selection": "regression fixtures selected from prior cap9 copy output",
    }


def read_prerequisite(directory: Path, audit: Path) -> dict[str, Any]:
    files = {
        name: base.safe_file(directory, name).read_bytes()
        for name in ("summary.json", "source.json", "status.json")
    }
    if (
        base.digest(files["summary.json"]) != PREVIOUS_SUMMARY
        or base.digest(files["source.json"]) != PREVIOUS_SOURCE
    ):
        raise ValueError("validated prerequisite source or summary differs")
    summary, source, status = (
        json.loads(files[name]) for name in ("summary.json", "source.json", "status.json")
    )
    audit_bytes = audit.read_bytes()
    if base.digest(audit_bytes) != INDEPENDENT_AUDIT:
        raise ValueError("independent prerequisite audit differs")
    reviewed = json.loads(audit_bytes)
    if (
        source["run_id"] != PREVIOUS_RUN
        or summary.get("finite_conditional_gate") != "passed"
        or status.get("completed_phases") != ["speculative", "ar-replay"]
        or status.get("status") != "diagnostic_collection_complete"
        or reviewed.get("run_id") != PREVIOUS_RUN
        or reviewed.get("audit_completed") is not True
        or reviewed.get("raw_equality_observation") != "complete_equal"
        or reviewed.get("protocol_issues") != []
        or reviewed.get("compared_emitted_rows") != 562
        or reviewed.get("differing_emitted_rows") != 0
    ):
        raise ValueError("prerequisite run lacks the reviewed finite gate")
    return {
        "run_id": PREVIOUS_RUN,
        "summary_sha256": PREVIOUS_SUMMARY,
        "source_sha256": PREVIOUS_SOURCE,
        "status_sha256": base.digest(files["status.json"]),
        "audit_sha256": INDEPENDENT_AUDIT,
        "candidate_files": source["files"],
        "component_gates": source["gates"],
    }


def freeze_sources(root: Path, prerequisite: dict[str, Any]) -> dict[str, str]:
    files = {name: base.digest(base.safe_file(root, name).read_bytes()) for name in FILES}
    if any(files[name] != expected for name, expected in prerequisite["candidate_files"].items()):
        raise ValueError("previously validated collector/candidate source changed")
    return files


def archive_native_sources(package: Path, destination: Path) -> None:
    for name, expected in NATIVE_SOURCES.items():
        data = base.safe_file(package, name).read_bytes()
        if base.git_blob(data) != expected:
            raise ValueError("installed native replay source differs from pinned source")
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as stream:
            stream.write(data)


def terminal_coverage(
    cases: list[dict[str, Any]], responses: dict[str, Any], tokenizer: Any
) -> dict[str, Any]:
    """Missing a requested stop cause is retained as failed coverage, not hidden."""
    if set(responses) != {case["rid"] for case in cases}:
        raise ValueError("terminal response coverage differs from the frozen panel")
    rows = []
    for case in cases:
        response = responses[case["rid"]]
        ids = response["output_ids"]
        finish = response["meta_info"]["finish_reason"]
        kind = case["kind"]
        if kind == "sentinel":
            passed = finish.get("type") == "length" and len(ids) == 9
        elif kind in {"eos", "token"}:
            allowed = EOS_IDS if kind == "eos" else [STOP_TOKEN]
            passed = (
                finish.get("type") == "stop"
                and type(finish.get("matched")) is int
                and finish["matched"] in allowed
                and ids[-1] == finish["matched"]
                and not any(token in allowed for token in ids[:-1])
            )
        elif kind == "string":
            texts = [
                tokenizer.decode(ids[:i], skip_special_tokens=False) for i in range(1, len(ids) + 1)
            ]
            passed = (
                finish.get("type") == "stop"
                and finish.get("matched") == STOP_STRING
                and STOP_STRING in texts[-1]
                and all(STOP_STRING not in text for text in texts[:-1])
            )
        else:
            raise ValueError("unknown terminal panel case")
        rows.append(
            {
                "rid": case["rid"],
                "kind": kind,
                "finish_reason": finish,
                "emitted": len(ids),
                "passed": bool(passed),
            }
        )
    return {"passed": all(row["passed"] for row in rows), "cases": rows}


def install_child() -> None:
    from specdec_robustness.lifecycle_probe import install_lifecycle_observers

    if os.environ["SPECDEC_TERMINAL_OBSERVER"] == "1":
        install_lifecycle_observers()
    elif os.environ["SPECDEC_TERMINAL_OBSERVER"] != "0":
        raise ValueError("explicit lifecycle observer setting required")
    if os.environ["SPECDEC_SAMPLING_REPLAY_PHASE"] == "ar-replay":
        base.install_import_observers()


def phase_environment(root: Path, phase: str, *, observe: bool = True) -> dict[str, str]:
    destination = root / phase
    bootstrap = destination / "bootstrap"
    bootstrap.mkdir()
    (bootstrap / "sitecustomize.py").write_text(
        "import os, traceback\n"
        "try:\n"
        "    from modal_terminal_replay import install_child\n"
        "    install_child()\n"
        "except BaseException:\n"
        "    traceback.print_exc()\n"
        "    os._exit(78)\n"
    )
    environment = dict(os.environ)
    environment.update(
        SPECDEC_SAMPLING_REPLAY_CHILD="1",
        SPECDEC_SAMPLING_REPLAY_PHASE=phase,
        SPECDEC_SAMPLING_REPLAY_EVIDENCE=str(destination / "sampler"),
        SPECDEC_NATIVE_EVIDENCE_ROOT=str(destination / "native"),
        SPECDEC_SAMPLING_REPLAY_BASE=str(root),
        SPECDEC_SAMPLING_REPLAY_ROWS=str(root / "emitted-rows.json"),
        SPECDEC_SAMPLING_REPLAY_PANEL=str(root / "panel.json"),
        SPECDEC_TERMINAL_PANEL=str(root / "panel.json"),
        SPECDEC_TERMINAL_LIFECYCLE_ROOT=str(destination / "lifecycle"),
        SPECDEC_TERMINAL_OBSERVER="1" if observe else "0",
        PYTHONDONTWRITEBYTECODE="1",
        SGLANG_ENABLE_GRAPH_POOL_BORROW="0",
        PYTHONPATH=str(bootstrap) + ":" + os.environ.get("PYTHONPATH", ""),
    )
    return environment


def run_phase(
    root: Path,
    phase: str,
    cases: list[dict[str, Any]],
    deadline: float,
    storage: Any,
    *,
    observe: bool = True,
) -> dict[str, Any]:
    destination = root / phase
    destination.mkdir()
    speculative = phase == "speculative"
    environment = phase_environment(root, phase, observe=observe)
    command = base.server_command(speculative=speculative)
    base.write_json(destination / "command.json", command)
    base.write_json(
        destination / "environment.json",
        {
            key: value
            for key, value in environment.items()
            if key.startswith("SPECDEC_")
            or key in {"PYTHONPATH", "PYTHONDONTWRITEBYTECODE", "SGLANG_ENABLE_GRAPH_POOL_BORROW"}
        },
    )
    responses = {}
    with (destination / "server.log").open("wb") as log:
        server = subprocess.Popen(
            command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, env=environment
        )
        try:
            base.wait_ready(server, deadline)
            for moment in ("before", "after"):
                with urlopen(
                    "http://127.0.0.1:30000/server_info", timeout=base.remaining(deadline)
                ) as reply:
                    info = json.load(reply)
                base.write_json(destination / f"server-info-{moment}.json", info)
                audit_server(info, speculative=speculative)
                if moment == "after":
                    break
                for case in cases:
                    request = payload(case)
                    base.write_json(destination / (case["rid"] + "-request.json"), request)
                    call = Request(
                        "http://127.0.0.1:30000/generate",
                        data=json.dumps(request).encode(),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    with urlopen(call, timeout=base.remaining(deadline)) as reply:
                        raw = json.load(reply)
                    base.write_json(destination / (case["rid"] + "-response.json"), raw)
                    base.validate_response(raw, case, speculative=speculative)
                    responses[case["rid"]] = raw
                    base.write_json(
                        destination / "progress.json",
                        {"completed": list(responses)},
                        exclusive=False,
                    )
                    storage.commit()
                    base.remaining(deadline)
        finally:
            base.stop_group(server)
    storage.commit()
    return responses


def audit_server(info: Any, *, speculative: bool) -> None:
    base.audit_server(info, speculative=speculative)
    if (
        "speculative_draft_window_size" not in info
        or info["speculative_draft_window_size"] is not None
    ):
        raise ValueError("terminal ownership scope requires the shared draft allocator")


def compare_observer(
    root: Path,
    cases: list[dict[str, Any]],
    off_responses: dict[str, Any],
    on_responses: dict[str, Any],
    off_events: list[dict[str, Any]],
    on_events: list[dict[str, Any]],
) -> dict[str, Any]:
    """Natural same-mode repeat; include draws discarded at the terminal boundary."""
    stages = {"sampler_result", "row_result", "accept_entry", "accept_exit", "verify_state_exit"}
    declared = {case["rid"] for case in cases}

    def index(events: list[dict[str, Any]]) -> dict[tuple[Any, ...], dict[str, Any]]:
        result = {}
        for event in events:
            ctx = event["context"]
            if ctx.get("phase") != "request" or event["stage"] not in stages:
                continue
            if len(ctx.get("requests", [])) != 1 or ctx["requests"][0]["rid"] not in declared:
                raise ValueError("observer comparison has undeclared request")
            request = ctx["requests"][0]
            key = (
                request["rid"],
                event["stage"],
                len(request["output_ids"]),
                event["payload"].get("row_index"),
            )
            if key in result:
                raise ValueError("observer comparison contains duplicate event")
            result[key] = event
        if not result:
            raise ValueError("observer comparison has no actual draw/commit observations")
        return result

    off, on = index(off_events), index(on_events)
    if set(off_responses) != declared or set(on_responses) != declared:
        raise ValueError("observer response coverage missing")
    results = []
    for key in sorted(set(off) | set(on), key=str):
        if key not in off or key not in on:
            results.append(
                {"key": list(key), "passed": False, "reason": "event missing in one arm"}
            )
            continue
        a, b = off[key], on[key]
        aa, bb = base.event_arrays(root / "observer-off", a), base.event_arrays(root, b)
        fields = {
            name: name in aa and name in bb and base.byte_equal(aa[name], bb[name])
            for name in set(aa) | set(bb)
        }
        metadata = a["payload"] == b["payload"] and a["context"] == b["context"]
        results.append(
            {
                "key": list(key),
                "arrays": fields,
                "metadata_equal": metadata,
                "passed": all(fields.values()) and metadata,
            }
        )
    response_match = {}
    for rid in sorted(declared):
        a, b = off_responses[rid], on_responses[rid]
        response_match[rid] = a["output_ids"] == b["output_ids"] and all(
            a["meta_info"].get(name) == b["meta_info"].get(name)
            for name in (
                "finish_reason",
                "completion_tokens",
                "reasoning_tokens",
                "spec_verify_ct",
                "spec_num_correct_drafts",
                "spec_num_proposed_drafts",
            )
        )
    return {
        "passed": all(row["passed"] for row in results) and all(response_match.values()),
        "events": results,
        "responses": response_match,
        "scope": "finite natural repeat with only lifecycle hooks enabled/disabled",
    }


def preflight(root: Path) -> dict[str, Any]:
    from specdec_robustness import lifecycle_probe

    prerequisite = read_prerequisite(
        root / f"runs/sampling-replay-raw-{PREVIOUS_RUN}", base.safe_file(root, AUDIT_FILE)
    )
    cases = panel(
        base.safe_file(root / "runs/retrieved" / base.INPUT_RUN, "inputs.json").read_bytes()
    )
    archive = root / "runs/stop-semantics/pinned-qwen-v2"
    runtime = json.loads((archive / "summary.json").read_text())["tokenizer_runtime"]
    backend = Path(runtime["backend_path"])
    if base.digest(backend.read_bytes()) != runtime["backend_sha256"]:
        raise ValueError("local recorded tokenizer backend changed")
    _, tokenization = verify_tokenizer(archive / "tokenizer", package=backend.parent)
    lifecycle_archive = root / "runs/terminal-lifecycle-design/pinned-sglang"
    lifecycle_sources = {
        name: base.digest(base.safe_file(lifecycle_archive, name).read_bytes())
        for name in lifecycle_probe.HASHES
    }
    if lifecycle_sources != lifecycle_probe.HASHES:
        raise ValueError("independently archived lifecycle source differs")
    return {
        "plan": plan(),
        "prerequisite": prerequisite,
        "files": freeze_sources(root, prerequisite),
        "panel": cases,
        "tokenization": tokenization,
        "lifecycle_sources": lifecycle_sources,
    }


def run_remote(source: dict[str, Any], approved: bool, storage: Any) -> dict[str, Any]:
    from specdec_robustness import lifecycle_probe

    if not approved or storage is None:
        raise ValueError("explicit approved spending and existing volume required")
    if (
        source.get("plan") != plan()
        or re.fullmatch(r"[A-Za-z0-9-]{1,64}", source["run_id"]) is None
    ):
        raise ValueError("submitted terminal protocol differs")
    deadline = time.monotonic() + 750
    destination = Path("/data/terminal-replay") / source["run_id"]
    destination.mkdir(parents=True, exist_ok=False)
    status = {
        **plan(),
        "status": "starting",
        "completed_phases": [],
        "finite_conditional_gate": "unverified",
        "terminal_lifecycle_gate": "unverified",
    }
    try:
        base.write_json(destination / "source.json", source)
        prerequisite = read_prerequisite(
            Path("/data/sampling-replay") / PREVIOUS_RUN, base.safe_file(ROOT, AUDIT_FILE)
        )
        if (
            prerequisite != source["prerequisite"]
            or freeze_sources(ROOT, prerequisite) != source["files"]
        ):
            raise ValueError("staged sources or prerequisite differ from preflight")
        for name in (*FILES, AUDIT_FILE):
            copy = destination / "source" / name
            copy.parent.mkdir(parents=True, exist_ok=True)
            copy.write_bytes(base.safe_file(ROOT, name).read_bytes())
        for name in ("summary.json", "source.json", "status.json"):
            data = base.safe_file(Path("/data/sampling-replay") / PREVIOUS_RUN, name).read_bytes()
            (destination / ("prerequisite-" + name)).write_bytes(data)
        inputs = base.safe_file(Path("/data/results") / base.INPUT_RUN, "inputs.json").read_bytes()
        cases = panel(inputs)
        if cases != source["panel"]:
            raise ValueError("remote inputs differ from frozen panel")
        (destination / "inputs.json").write_bytes(inputs)
        base.write_json(destination / "panel.json", cases)
        hub = importlib.import_module("huggingface_hub")

        tokenizer_dir = destination / "tokenizer"
        tokenizer_dir.mkdir()
        for name in ASSET_HASHES:
            path = hub.hf_hub_download(
                base.TARGET, name, revision=base.TARGET_REVISION, local_files_only=True
            )
            (tokenizer_dir / name).write_bytes(Path(path).read_bytes())
        tokenizer, tokenization = verify_tokenizer(tokenizer_dir)
        if tokenization != source["tokenization"]:
            raise ValueError("remote tokenization differs from frozen fixtures")
        base.write_json(destination / "tokenization.json", tokenization)
        spec = importlib.util.find_spec("sglang")
        if spec is None or spec.origin is None:
            raise ValueError("cannot locate pinned installed engine")
        package = Path(spec.origin).parent
        archive_native_sources(package, destination / "native-source")
        lifecycle_probe.prepare_sources(package, destination / "lifecycle-source")
        if source["lifecycle_sources"] != lifecycle_probe.HASHES:
            raise ValueError("installed lifecycle source declaration differs from preflight")
        gpu = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,uuid,memory.total", "--format=csv,noheader,nounits"],
            check=True,
            capture_output=True,
            timeout=base.remaining(deadline),
        ).stdout.decode()
        (destination / "gpu.csv").write_text(gpu)
        if (
            len(gpu.strip().splitlines()) != 1
            or "H100" not in gpu
            or float(gpu.strip().split(",")[-1]) < 78000
        ):
            raise ValueError("requires one H10080GB")
        versions = subprocess.run(
            [sys.executable, "-m", "pip", "freeze"],
            check=True,
            capture_output=True,
            timeout=base.remaining(deadline),
        ).stdout
        (destination / "pip-freeze.txt").write_bytes(versions)
        names = base.apply_candidates(package, destination / "patches")
        base.write_json(destination / "patch-manifest.json", names)
        status.update(status="collecting", compute_started=True)
        base.write_json(destination / "status.json", status)
        storage.commit()
        control_root = destination / "observer-off"
        control_root.mkdir()
        base.write_json(control_root / "panel.json", cases)
        natural_control = run_phase(
            control_root, "speculative", cases, deadline, storage, observe=False
        )
        status["completed_phases"].append("observer-off/speculative")
        off_events = base.read_events(control_root, "speculative")
        off_rows = base.emitted_rows(control_root, cases, natural_control, off_events)
        base.write_json(control_root / "emitted-rows.json", off_rows)
        base.write_json(destination / "status.json", status, exclusive=False)
        storage.commit()
        speculative = run_phase(destination, "speculative", cases, deadline, storage)
        status["completed_phases"].append("speculative")
        events = base.read_events(destination, "speculative")
        rows = base.emitted_rows(destination, cases, speculative, events)
        base.write_json(destination / "emitted-rows.json", rows)
        base.restore_sources(package, destination / "patches", names)
        base.write_json(
            destination / "target-source-restoration.json",
            {
                relative: base.digest(base.safe_file(package, relative).read_bytes())
                for _, relative in names
            },
        )
        base.write_json(destination / "status.json", status, exclusive=False)
        storage.commit()
        control = run_phase(destination, "ar-replay", cases, deadline, storage)
        status["completed_phases"].append("ar-replay")
        summary = base.compare_replay(
            destination, rows, base.read_events(destination, "ar-replay"), speculative, control
        )
        summary["scope"] = plan()["scope"]
        summary["observer_equivalence"] = compare_observer(
            destination, cases, natural_control, speculative, off_events, events
        )
        summary["terminal_coverage"] = {
            "observer-off/speculative": terminal_coverage(cases, natural_control, tokenizer),
            "speculative": terminal_coverage(cases, speculative, tokenizer),
            "ar-replay": terminal_coverage(cases, control, tokenizer),
        }
        # The producer's allocation/release evidence is independently joined below.
        summary["lifecycle"] = lifecycle_gate(destination, cases, speculative, control, events)
        summary["terminal_lifecycle_gate"] = (
            "passed"
            if summary["finite_conditional_gate"] == "passed"
            and summary["observer_equivalence"]["passed"]
            and all(item["passed"] for item in summary["terminal_coverage"].values())
            and summary["lifecycle"]["passed"]
            else "failed"
        )
        native_unchanged = {
            name: base.safe_file(package, name).read_bytes()
            == base.safe_file(destination / "native-source", name).read_bytes()
            for name in NATIVE_SOURCES
        }
        if not all(native_unchanged.values()):
            raise ValueError("native baseline source changed during collection")
        summary["native_sources_unchanged"] = native_unchanged
        lifecycle_unchanged = {
            name: base.digest(base.safe_file(package, name).read_bytes()) == expected
            for name, expected in lifecycle_probe.HASHES.items()
        }
        if not all(lifecycle_unchanged.values()):
            raise ValueError("native lifecycle source changed during collection")
        summary["lifecycle_sources_unchanged"] = lifecycle_unchanged
        base.remaining(deadline)
        base.write_json(destination / "summary.json", summary)
        status.update(
            status="diagnostic_collection_complete",
            finite_conditional_gate=summary["finite_conditional_gate"],
            terminal_lifecycle_gate=summary["terminal_lifecycle_gate"],
        )
        return {
            "run_id": source["run_id"],
            "status": status["status"],
            "terminal_lifecycle_gate": status["terminal_lifecycle_gate"],
        }
    except BaseException as exc:
        status.update(status="failed", error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        base.write_json(destination / "status.json", status, exclusive=False)
        storage.commit()


def lifecycle_gate(
    root: Path,
    cases: list[dict[str, Any]],
    speculative: dict[str, Any],
    control: dict[str, Any],
    events: list[dict[str, Any]],
) -> dict[str, Any]:
    from specdec_robustness import lifecycle_probe

    expected = [case["rid"] for case in cases]
    result: dict[str, Any] = {"phases": {}, "discarded_postterminal_draws": 0}
    if (root / "observer-off/speculative/lifecycle").exists():
        raise ValueError("observer-off control unexpectedly recorded lifecycle hooks")
    for phase, responses in (("speculative", speculative), ("ar-replay", control)):
        directory = root / phase / "lifecycle"
        errors = lifecycle_probe.validate_lifecycle_records(directory, expected)
        if errors:
            raise ValueError("invalid lifecycle evidence: " + "; ".join(errors))
        records: list[dict[str, Any]] = []
        for file in sorted(directory.glob("lifecycle-*.jsonl")):
            raw = base.safe_file(directory, file.name).read_bytes()
            records.extend(json.loads(line) for line in raw.splitlines())
        allocations = {
            entry["rid"]: entry for entry in records if entry["event"] == "request_alloc"
        }
        before = {entry["rid"]: entry for entry in records if entry["event"] == "release_before"}
        quiet = {entry["rid"]: entry for entry in records if entry["event"] == "quiescent"}
        pids = {entry["pid"] for entry in allocations.values()}
        if len(pids) != 1:
            raise ValueError("requests were allocated by different serving processes")
        pid = next(iter(pids))
        headers = [
            entry
            for entry in records
            if entry["event"] == "observer_installed" and entry["pid"] == pid
        ]
        if (
            len(headers) != 1
            or headers[0].get("source_hashes") != lifecycle_probe.HASHES
            or headers[0].get("commit") != lifecycle_probe.COMMIT
        ):
            raise ValueError("lifecycle source guard evidence missing or different")
        if [rid for rid in sorted(expected, key=lambda rid: allocations[rid]["seq"])] != expected:
            raise ValueError("observed allocation order differs from the panel")
        terminal_records = []
        for case in cases:
            rid = case["rid"]
            record, response = before[rid], responses[rid]
            emitted = response["output_ids"]
            if (
                record["emitted_ids"] != emitted
                or record["finished_len"] != len(emitted)
                or record["finished_reason"] != response["meta_info"]["finish_reason"]
                or record["output_ids"][: len(emitted)] != emitted
                or record["reasoning"].get("require_reasoning") is not False
            ):
                raise ValueError(
                    "actual released request disagrees with the emitted terminal prefix"
                )
            terminal_records.append(
                {
                    "rid": rid,
                    "row": record["row"],
                    "generation": record["generation"],
                    "stored_tokens": len(record["output_ids"]),
                    "emitted_tokens": len(emitted),
                    "finish_reason": record["finished_reason"],
                }
            )
            if phase == "speculative":
                related = [
                    event for event in events if event["context"].get("request_ids") == [rid]
                ]
                if not any(event["stage"] == "forward_entry" for event in related):
                    raise ValueError("released request has no observed worker slot")
                positions: dict[int, int] = {}
                for event in related:
                    if event["stage"] == "forward_entry":
                        array = base.event_arrays(root, event)["req_pool_indices"]
                        if (
                            array.shape != (1,)
                            or str(array.dtype) != "int64"
                            or int(array.item()) != record["row"]
                        ):
                            raise ValueError("worker request slot differs from the observed owner")
                    if event["stage"] not in {"sampler_result", "row_result"}:
                        continue
                    prefix = event["context"]["requests"][0]["output_ids"]
                    index = len(prefix) + event["payload"].get("row_index", 0)
                    if index in positions:
                        raise ValueError("duplicate actual native draw in released request")
                    positions[index] = int(base.event_arrays(root, event)["tokens"].item())
                if (
                    sorted(positions) != list(range(len(record["output_ids"])))
                    or [positions[i] for i in sorted(positions)] != record["output_ids"]
                ):
                    raise ValueError(
                        "full released accepted IDs do not match the actual native draws"
                    )
                result["discarded_postterminal_draws"] += len(positions) - len(emitted)
        transitions = []
        for previous, following in zip(expected, expected[1:], strict=False):
            a, b = allocations[previous], allocations[following]
            if quiet[previous]["seq"] >= b["seq"]:
                raise ValueError("next request allocated before previous deferred frees completed")
            same = a["row"] == b["row"]
            generation_ok = not same or b["generation"] == a["generation"] + 1
            transitions.append(
                {
                    "previous": previous,
                    "next": following,
                    "same_request_slot": same,
                    "generation_incremented": generation_ok,
                    "kv_token_ids_reused": sorted(
                        set(before[previous]["kv_ids"]) & set(before[following]["kv_ids"])
                    ),
                    "mamba_ids_reused": sorted(
                        set(before[previous]["release_mamba_ids"]) & set(b["mamba_ids"])
                    ),
                }
            )
        result["phases"][phase] = {
            "passed": all(
                row["same_request_slot"] and row["generation_incremented"] for row in transitions
            ),
            "terminal_records": terminal_records,
            "reuse": transitions,
            "physical_mamba_reuse_required": False,
            "physical_kv_reuse_transitions": sum(
                bool(row["kv_token_ids_reused"]) for row in transitions
            ),
            "physical_mamba_reuse_transitions": sum(
                bool(row["mamba_ids_reused"]) for row in transitions
            ),
        }
    result["passed"] = (
        all(row["passed"] for row in result["phases"].values())
        and result["discarded_postterminal_draws"] > 0
    )
    result["scope"] = (
        "actual ownership conservation and request-slot reuse; physical KV/Mamba reuse "
        "reported separately, without assuming FIFO allocators reuse IDs in six requests"
    )
    return result


def execute(source: dict[str, Any], approve_spend: bool) -> dict[str, Any]:
    return run_remote(source, approve_spend, volume)


def modal_main(approve_spend: bool = False) -> None:
    if not approve_spend or "--detach" not in sys.argv or worker is None:
        raise ValueError("requires an approved detached launch")
    root = Path(__file__).resolve().parents[1]
    # Modal's isolated local CLI does not inherit the project's editable install.
    sys.path.insert(0, str(root / "src"))
    source = preflight(root)
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
        timeout=5,
    ).stdout.strip()
    if re.fullmatch(r"[0-9a-f]{40}", commit) is None:
        raise ValueError("invalid source revision")
    run_id = time.strftime("%Y%m%d-%H%M%S", time.gmtime()) + "-" + uuid.uuid4().hex[:8]
    source.update(run_id=run_id, git_commit=commit)
    receipt = {
        "status": "submitting",
        "app_id": app.app_id,
        "profile": os.environ.get("MODAL_PROFILE"),
        "volume": base.VOLUME,
        "remote_run_dir": "/terminal-replay/" + run_id,
        **source,
    }
    path = root / "runs" / ("modal-terminal-replay-launch-" + run_id + ".json")
    base.write_json(path, receipt)
    call = worker.spawn(source, True)
    receipt.update(status="submitted", call_id=call.object_id)
    print(json.dumps(receipt), flush=True)
    base.write_json(path, receipt, exclusive=False)


def define_modal_app() -> Any:
    global worker, volume
    import modal  # type: ignore[import-not-found]

    defined = modal.App("sd-terminal-lifecycle-replay")
    if ("--approve-spend" in sys.argv and "--detach" in sys.argv) or not modal.is_local():
        volume = modal.Volume.from_name(base.VOLUME, create_if_missing=False)
        image = (
            modal.Image.from_registry(base.IMAGE)
            .entrypoint([])
            .env(
                {
                    "PYTHONPATH": str(ROOT / "src") + ":" + str(ROOT / "scripts"),
                    "HF_HOME": "/data/cache/hf",
                    "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
                    "HF_TOKEN_PATH": "/tmp/prototype-no-token",
                    "PYTHONUNBUFFERED": "1",
                    "SGLANG_ENABLE_GRAPH_POOL_BORROW": "0",
                }
            )
        )
        root = Path(__file__).resolve().parents[1]
        for name in (*FILES, AUDIT_FILE):
            image = image.add_local_file(root / name, str(ROOT / name))
        worker = defined.function(
            image=image,
            gpu="H100!",
            cpu=4,
            memory=65536,
            timeout=900,
            max_containers=1,
            retries=0,
            scaledown_window=2,
            volumes={"/data": volume},
            include_source=False,
            serialized=False,
        )(execute)
    defined.local_entrypoint()(modal_main)
    return defined


if __name__ == "__main__":
    print(json.dumps(preflight(Path(__file__).resolve().parents[1]), indent=2))
elif __name__ == "modal_terminal_replay" and os.environ.get("SPECDEC_SAMPLING_REPLAY_CHILD") != "1":
    app = define_modal_app()

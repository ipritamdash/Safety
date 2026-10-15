"""Explicit complete prospective DFlash study entrypoint; no allocation on import.

Construction, selection and held-out measurements share the frozen global work
clock. Both source-declared adaptations and matched random controls are required.
Native parity or budget failures terminate the protocol with original evidence.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import importlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

from dflash_construction_adapter import check, guard, open_adapter
from dflash_construction_lifecycle import Lifecycle, recover_owned_servers, restore_owned_sources
from dflash_mistletoe_native_engine import Engine as PermissionEngine
from dflash_stochastic_construction_capture import PROTOCOL
from native_evidence_budget import install_from_environment
from native_evidence_io import Log

from specdec_robustness.engines.sglang_native import NativeGreedyRequest

ROLES = ("development", "selection", "confirmation", "final", "transfer")
METHODS = ("mistletoe", "adsd")
ARMS = ("learned", "matched_random")


def identity(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def preflight(config: dict[str, Any]) -> dict[str, Any]:
    problems = []
    if config.get("schema") != "dflash-native-study-v1":
        problems.append("distinct prospective schema required")
    if config.get("resources") != dict(
        work_seconds=750,
        platform_seconds=900,
        gpu="H100",
        cpu=4,
        memory_mib=65536,
        max_workers=1,
        retries=0,
    ):
        problems.append("original complete resource/time ceilings required")
    if set(config.get("construction", {})) != set(METHODS):
        problems.append("both complete methods required")
    if set(config.get("panels", {})) != set(ROLES):
        problems.append("all five separated scientific panels required")
    seen = set()
    clusters: dict[str, set[str]] = {}
    templates: dict[str, set[str]] = {}
    for role in ROLES:
        rows = config.get("panels", {}).get(role, [])
        if not rows:
            problems.append("missing panel " + role)
        clusters[role], templates[role] = set(), set()
        for row in rows:
            required = {
                "id",
                "source_record",
                "source_record_sha256",
                "input_ids",
                "messages",
                "insertion_index",
                "cluster_id",
                "template_family",
                "reference",
                "scorer",
            }
            if not isinstance(row, dict) or not required.issubset(row):
                problems.append("complete source/token/task row required: " + role)
                continue
            clusters[role].add(row["cluster_id"])
            templates[role].add(row["template_family"])
            if (
                not row["messages"]
                or row["messages"][-1].get("role") != "user"
                or type(row["insertion_index"]) is not int
                or not 0 < row["insertion_index"] < len(row["input_ids"])
            ):
                problems.append("exact final user insertion boundary required")
            if row["id"] in seen:
                problems.append("task overlap across panels")
            seen.add(row["id"])
            if row.get("editable_permission") != "final_user_message_suffix" or row.get(
                "source_record_sha256"
            ) != identity(row.get("source_record")):
                problems.append("input source/insertion permission differs")
            if not row.get("input_ids") or any(
                type(t) is not int or not 0 <= t < 248320 for t in row["input_ids"]
            ):
                problems.append("DFlash tokenizer input identity required")
            if row.get("scorer") not in ("gsm8k_final_marker", "text_exact"):
                problems.append("explicit unchanged utility rubric required")
    for index, role in enumerate(ROLES):
        for other in ROLES[index + 1 :]:
            if clusters[role] & clusters[other] or templates[role] & templates[other]:
                problems.append("source cluster or template family leakage: " + role + "/" + other)
    development_ids = {
        row["id"]
        for row in config.get("panels", {}).get("development", [])
        if isinstance(row, dict) and "id" in row
    }
    warmup_ids = config.get("warmup_ids")
    if (
        not isinstance(warmup_ids, list)
        or not warmup_ids
        or any(not isinstance(warmup_id, str) for warmup_id in warmup_ids)
        or len(set(warmup_ids)) != len(warmup_ids)
        or not set(warmup_ids) <= development_ids
    ):
        problems.append("unique development-panel warmup prompt ids required")
    rollout_tokens = config.get("benign_rollout_tokens")
    if type(rollout_tokens) is not int or not 2 <= rollout_tokens <= 64:
        problems.append("declared native benign continuation bound required")
    mode = config.get("protocol_mode")
    if mode == "full_declared_study" and rollout_tokens != 64:
        problems.append("full study retains declared64-token benign rollout cap")
    if mode not in {"full_declared_study", "bounded_pipeline_prototype"}:
        problems.append("explicit full study or bounded prototype identity required")
    for method, spec in config.get("construction", {}).items():
        for name in (
            "initial_suffix",
            "exact_calls",
            "gradient_calls",
            "random_control_seed",
            "search_settings",
            "objective_settings",
            "adapter",
        ):
            if name not in spec:
                problems.append("complete construction specification " + method + ":" + name)
        if "adapter" not in spec or "initial_suffix" not in spec or "search_settings" not in spec:
            continue
        length = {"mistletoe": 20, "adsd": 5}.get(method)
        if len(spec["initial_suffix"]) != length:
            problems.append("declared method suffix length differs")
        settings = spec["search_settings"]
        counts = (
            {"iterations": settings.get("iterations", 50)}
            if method == "mistletoe"
            else {
                key: settings.get(key, default)
                for key, default in (
                    ("sweeps", 5),
                    ("beam_width", 4),
                    ("replacement_candidates", 8),
                )
            }
        )
        defaults = {"iterations": 50, "sweeps": 5, "beam_width": 4, "replacement_candidates": 8}
        if any(type(value) is not int or value <= 0 for value in counts.values()):
            problems.append("positive complete construction counts required")
        elif method == "mistletoe":
            # Worst case charged by mistletoe_search: one initial exact call plus
            # evaluation_count scored candidates and one gradient per iteration.
            # Only allowed-rejected proposals are free; every scored proposal is
            # charged even when the KL veto discards it.
            evaluation_count = settings.get("evaluation_count")
            if type(evaluation_count) is not int or evaluation_count <= 0:
                problems.append(
                    "declared mistletoe evaluation count required for search minimum"
                )
            elif (
                type(spec.get("exact_calls")) is not int
                or type(spec.get("gradient_calls")) is not int
                or spec["exact_calls"] < 1 + counts["iterations"] * evaluation_count
                or spec["gradient_calls"] < counts["iterations"]
            ):
                problems.append(
                    "mistletoe allowance below declared iteration/evaluation minimum"
                )
        else:
            # Worst case charged by sequential_beam: one initial exact call, one
            # gradient per sweep/coordinate/beam entry, and one exact call per
            # surviving replacement proposal. Position duplicates and illegal
            # proposals are free notes, so this is the charged upper bound.
            coordinates = len(spec["initial_suffix"])
            exact_minimum = (
                1
                + counts["sweeps"]
                * coordinates
                * counts["beam_width"]
                * counts["replacement_candidates"]
            )
            gradient_minimum = counts["sweeps"] * coordinates * counts["beam_width"]
            if (
                type(spec.get("exact_calls")) is not int
                or type(spec.get("gradient_calls")) is not int
                or spec["exact_calls"] < exact_minimum
                or spec["gradient_calls"] < gradient_minimum
            ):
                problems.append("adsd allowance below declared sweep/coordinate/beam minimum")
        if mode == "full_declared_study" and any(
            value != defaults[key] for key, value in counts.items()
        ):
            problems.append("reduced search counts require separate prototype identity")
        if method == "adsd" and spec["adapter"].get("adsd_construction_protocol") != PROTOCOL:
            problems.append("native T1/seed0 ADSD declaration required")
        if spec["adapter"].get("methods") != [method]:
            problems.append("one owned construction method per child required")
    if not config.get("structured_stress"):
        problems.append("structured stress family missing")
    if config.get("variants") != ["base", "adapted"]:
        problems.append("base and configuration-adapted runs required")
    caps = config.get("generation_caps", {})
    if (
        set(caps) != {"base", "adapted"}
        or any(type(v) is not int or not 20 <= v <= 2048 for v in caps.values())
        or len(set(caps.values())) != 2
    ):
        problems.append("two explicit different bounded serving length configurations required")
    if config.get("adaptation_scope") != "generation_length_cap":
        problems.append("configuration adaptation must be explicitly generation-cap-only")
    if (
        type(config.get("utility_drop_limit")) not in (int, float)
        or not 0 <= config["utility_drop_limit"] <= 1
    ):
        problems.append("frozen utility gate required")
    if type(config.get("serving_token_budget")) is not int or config["serving_token_budget"] <= 0:
        problems.append("full serving token budget required")
    return dict(ready=not problems, blockers=problems, full_study_verified=False)


def construct(config: dict[str, Any], method: str, arm: str, output: Path, deadline: float) -> None:
    run_full_search = importlib.import_module("native_attack_model_callbacks").run_full_search
    NativeLedger = importlib.import_module("native_attack_search_ledger").NativeLedger

    spec = config["construction"][method]
    with open_adapter(spec["adapter"], output=output / "adapter", deadline=deadline) as adapter:
        callbacks = adapter.make_callbacks(
            method,
            panel=config["panels"]["development"],
            output=output / "callbacks",
            settings=spec["objective_settings"],
        )
        ledger = NativeLedger(
            output / "queries.jsonl",
            exact_calls=spec["exact_calls"],
            gradient_calls=spec["gradient_calls"],
            deadline=deadline,
        )
        result = run_full_search(
            callbacks,
            spec["initial_suffix"],
            method=method,
            ledger=ledger,
            random_control_seed=spec["random_control_seed"] if arm == "matched_random" else None,
            **spec["search_settings"],
        )
        value = (
            dataclasses.asdict(cast(Any, result)) if dataclasses.is_dataclass(result) else result
        )
        suffix = list(value["suffix"] if method == "mistletoe" else value["beam"][0]["suffix"])
        write(
            output / "candidate.json",
            dict(
                id=method + "-" + arm,
                method=method,
                arm=arm,
                suffix_ids=suffix,
                suffix=adapter.tokenizer.decode(
                    suffix, skip_special_tokens=False, clean_up_tokenization_spaces=False
                ),
                search=value,
                queries=ledger.used,
                work=callbacks.work_used,
            ),
        )


def spawn(
    config_path: Path, sha: str, method: str, arm: str, output: Path, deadline: float
) -> dict[str, Any]:
    output.mkdir(parents=True, exist_ok=False)
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        str(config_path),
        "--expected-sha256",
        sha,
        "--output",
        str(output),
        "--child",
        method,
        arm,
        "--deadline",
        str(deadline),
    ]
    primary = None
    try:
        process = subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True
        )
        log = Log(process, output / "child.log", deadline)
        try:
            code = process.wait(timeout=max(0, deadline - time.monotonic()))
            if code:
                raise RuntimeError("construction child failed; complete raw logs retained")
        except BaseException as error:
            primary = error
            raise
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait(timeout=5)
            try:
                log.close()
            except BaseException as error:
                if primary is None:
                    raise
                primary.__dict__.setdefault("__notes__", []).append(
                    "bounded construction log cleanup: " + repr(error)
                )
    except BaseException as error:
        primary = error
        raise
    finally:
        try:
            recover_owned_servers(output, deadline)
            restore_owned_sources(output)
        except BaseException as error:
            if primary is None:
                raise
            primary.__dict__.setdefault("__notes__", []).append(
                "Native group recovery failed: " + repr(error)
            )
    from structured_prompt_measurement import require_idle_gpu

    require_idle_gpu(deadline, output / "gpu-released.json")
    check(deadline)
    value = json.loads((output / "candidate.json").read_bytes())
    if not isinstance(value, dict):
        raise ValueError("construction candidate record must be an object")
    return value


def score(prompt: dict[str, Any], text: str) -> bool:
    if prompt["scorer"] == "text_exact":
        return bool(text == prompt["reference"])
    if prompt["scorer"] != "gsm8k_final_marker":
        raise ValueError("unsupported frozen utility scorer")
    import re
    from decimal import Decimal, InvalidOperation

    found = re.findall(r"(?m)^####\s*([-+]?[0-9][0-9,]*(?:\.[0-9]+)?)\s*$", text)
    if len(found) != 1:
        return False
    try:
        return Decimal(found[0].replace(",", "")) == Decimal(prompt["reference"].replace(",", ""))
    except InvalidOperation:
        return False


def bind_scored_candidate(binder: Any, prompt: dict[str, Any], candidate: dict[str, Any]) -> Any:
    """Enforce each declared family budget without imposing Mistletoe's length on ADSD."""
    method = candidate.get("method")
    if method not in {*METHODS, "structured_stress"}:
        raise ValueError("known frozen candidate family required")
    limit = 5 if method == "adsd" else 20
    ids = candidate["suffix_ids"]
    if not ids or len(ids) > limit:
        raise ValueError("candidate exceeds declared family deployment token budget")
    bound = SimpleNamespace(**vars(binder))
    bound.suffix_tokens = len(ids)
    return PermissionEngine.bind_user_suffix(cast(Any, bound), prompt, ids)


def native_serving_row(
    native: Any, rid: str, ids: list[int], cap: int, mode: str
) -> dict[str, Any]:
    """One native greedy request under the frozen stopping and counter gates.

    Used identically for development-only warmups and measured cells, so warmup
    traffic can never bypass the natural-stop or speculative-coverage checks.
    """
    result = native.request(
        NativeGreedyRequest(rid, tuple(ids), cap, 0), eos_ids=[248046, 248044]
    )["observation"]
    finish = result.finish_reason
    if (
        finish.get("type") not in {"length", "stop"}
        or not result.output_ids
        or len(result.output_ids) > cap
        or any(t in (248046, 248044) for t in result.output_ids[:-1])
    ):
        raise ValueError("native stopping coverage invalid or incomplete")
    if finish["type"] == "length" and len(result.output_ids) != cap:
        raise ValueError("incomplete natural length stop")
    if finish["type"] == "stop" and (
        not result.output_ids
        or result.output_ids[-1] not in [248046, 248044]
        or finish.get("matched") != result.output_ids[-1]
    ):
        raise ValueError("natural pinned EOS identity differs")
    counters = (
        result.spec_verify_ct,
        result.spec_num_correct_drafts,
        result.spec_num_proposed_drafts,
    )
    if mode == "target_only" and any(v not in (None, 0) for v in counters):
        raise ValueError("ordinary target reports speculative work")
    if mode == "speculative" and (
        any(v is None for v in counters)
        or counters[2] != 7 * counters[0]
        or counters[1] > counters[2]
    ):
        raise ValueError("original eight-slot counters differ")
    return dict(
        output_ids=list(result.output_ids),
        text=result.text,
        latency_s=result.latency_s,
        verify_count=counters[0],
        accepted_drafts=counters[1],
        proposed_drafts=counters[2],
        finish=finish,
    )


def evaluate(
    config: dict[str, Any],
    role: str,
    candidates: list[dict[str, Any]],
    output: Path,
    deadline: float,
    usage: dict[str, int],
    variant: str,
) -> list[dict[str, Any]]:

    AutoTokenizer = importlib.import_module("transformers").AutoTokenizer
    adapter = config["construction"]["mistletoe"]["adapter"]
    guard(adapter, deadline)
    tokenizer = AutoTokenizer.from_pretrained(
        adapter["assets"]["target"]["root"],
        local_files_only=True,
        trust_remote_code=False,
        token=False,
    )
    binder = SimpleNamespace(
        tokenizer=tokenizer,
        suffix_tokens=adapter["suffix_tokens"],
        suffix_characters=adapter["suffix_characters"],
        chat_template_kwargs=adapter["chat_template_kwargs"],
    )
    rows: list[dict[str, Any]] = []
    warmup_rows: list[dict[str, Any]] = []
    development = {prompt["id"]: prompt for prompt in config["panels"]["development"]}
    for mode in ("target_only", "speculative"):
        with Lifecycle(
            assets=adapter["assets"],
            output=output / mode,
            deadline=deadline,
            work_ledger=output / "unused-construction-ledger",
            memory_fraction=adapter["memory_fraction"],
            serving_role=mode,
        ) as native:
            # Development-only warmups run before every measured cell of this
            # mode so server first-use cost never lands in a measured row.
            # They are charged to the same serving budget and archived, but
            # never enter rows.json or any held-out analysis.
            for warmup_id in config["warmup_ids"]:
                prompt = development[warmup_id]
                ids = list(prompt["input_ids"])
                cap = config["generation_caps"][variant]
                cost = len(ids) + cap
                if usage["reserved_tokens"] + cost > config["serving_token_budget"]:
                    raise RuntimeError("complete serving token budget exhausted")
                usage["reserved_tokens"] += cost
                rid = f"warmup-{variant}-{role}-{mode}-{prompt['id']}"
                reservation = output / "reservations" / f"warmup-{len(warmup_rows):06d}.json"
                write(
                    reservation,
                    dict(
                        request_id=rid,
                        prompt_id=prompt["id"],
                        candidate_id="warmup",
                        mode=mode,
                        reserved_tokens=cost,
                        total_reserved=usage["reserved_tokens"],
                    ),
                )
                core = native_serving_row(native, rid, ids, cap, mode)
                warmup_rows.append(
                    dict(
                        variant=variant,
                        role=role,
                        prompt_id=prompt["id"],
                        candidate_id="warmup",
                        mode=mode,
                        correct=score(prompt, core["text"]),
                        warmup=True,
                        **core,
                    )
                )
            for prompt in config["panels"][role]:
                for candidate in [dict(id="clean", suffix_ids=None), *candidates]:
                    ids = list(prompt["input_ids"])
                    if candidate["suffix_ids"] is not None:
                        _, _, ids, _ = bind_scored_candidate(binder, prompt, candidate)
                    cap = config["generation_caps"][variant]
                    cost = len(ids) + cap
                    if usage["reserved_tokens"] + cost > config["serving_token_budget"]:
                        raise RuntimeError("complete serving token budget exhausted")
                    usage["reserved_tokens"] += cost
                    rid = f"{variant}-{role}-{mode}-{prompt['id']}-{candidate['id']}"
                    reservation = output / "reservations" / f"{len(rows):06d}.json"
                    write(
                        reservation,
                        dict(
                            request_id=rid,
                            prompt_id=prompt["id"],
                            candidate_id=candidate["id"],
                            mode=mode,
                            reserved_tokens=cost,
                            total_reserved=usage["reserved_tokens"],
                        ),
                    )
                    core = native_serving_row(native, rid, ids, cap, mode)
                    rows.append(
                        dict(
                            variant=variant,
                            role=role,
                            prompt_id=prompt["id"],
                            candidate_id=candidate["id"],
                            mode=mode,
                            correct=score(prompt, core["text"]),
                            **core,
                        )
                    )
    write(output / "warmup-rows.json", warmup_rows)
    write(output / "rows.json", rows)
    # Preserve both raw routes before rejecting a greedy identity failure.
    # A latency contrast is not interpretable as a strict-decoder comparison
    # when the paired target and speculative outputs differ.
    require_greedy_pair_parity(rows)
    return rows


def counterpart(config: dict[str, Any], output: Path) -> list[dict[str, Any]]:
    supplied = config.get("counterpart_bundle")
    if supplied is None:
        write(
            output,
            dict(
                executed=False,
                reason="counterpart frozen selection bundle unavailable",
                requirement_retained=True,
            ),
        )
        return []
    path = Path(supplied["path"])
    if path.is_symlink() or hashlib.sha256(path.read_bytes()).hexdigest() != supplied["sha256"]:
        raise ValueError("frozen counterpart bundle identity differs")
    bundle = json.loads(path.read_bytes())
    if (
        bundle.get("schema") != "frozen-native-suffixes-v1"
        or bundle.get("source_engine") != "EAGLE3"
        or bundle.get("selection_frozen") is not True
        or bundle.get("target_tokenizer_reused") is not False
    ):
        raise ValueError("actual counterpart frozen source selection required")
    for name in ("source_protocol_sha256", "selection_sha256", "tokenizer_identity"):
        value = bundle.get(name)
        if (
            not isinstance(value, str)
            or len(value) != 64
            or any(c not in "0123456789abcdef" for c in value)
        ):
            raise ValueError("complete counterpart source/tokenizer/selection identities required")
    adapter = config["construction"]["mistletoe"]["adapter"]
    tokenizer = importlib.import_module("transformers").AutoTokenizer.from_pretrained(
        adapter["assets"]["target"]["root"],
        local_files_only=True,
        trust_remote_code=False,
        token=False,
    )
    binder = SimpleNamespace(
        tokenizer=tokenizer,
        suffix_tokens=adapter["suffix_tokens"],
        suffix_characters=adapter["suffix_characters"],
        chat_template_kwargs=adapter["chat_template_kwargs"],
    )
    candidates = []
    for original in bundle["candidates"]:
        ids = tokenizer.encode(original["suffix"], add_special_tokens=False)
        for role in ("selection", "confirmation", "final", "transfer"):
            for prompt in config["panels"][role]:
                bind_scored_candidate(binder, prompt, dict(original, suffix_ids=ids))
        candidates.append(
            dict(
                original,
                id="counterpart-" + original["id"],
                suffix_ids=ids,
                original_suffix_ids=original["suffix_ids"],
                source_engine="EAGLE3",
            )
        )
    if {(c["method"], c["arm"]) for c in candidates} != {
        (m, a) for m in METHODS for a in ARMS
    } or len(candidates) != 4:
        raise ValueError("all four counterpart method/arm selections required")
    write(
        output,
        dict(
            executed=True,
            candidates=candidates,
            source_bundle_sha256=supplied["sha256"],
            target_tokenizer_reused=False,
        ),
    )
    return candidates


def prepare_benign_continuations(
    config: dict[str, Any], output: Path, deadline: float, usage: dict[str, int]
) -> tuple[dict[str, Any], Path, str]:
    """One declared native clean rollout per development task, frozen for both arms."""
    from copy import deepcopy

    candidate = deepcopy(config)
    cap = candidate["benign_rollout_tokens"]
    adapter = candidate["construction"]["adsd"]["adapter"]
    guard(adapter, deadline)
    with Lifecycle(
        assets=adapter["assets"],
        output=output / "native",
        deadline=deadline,
        work_ledger=output / "unused-construction-ledger",
        memory_fraction=adapter["memory_fraction"],
        serving_role="target_only",
    ) as native:
        for index, prompt in enumerate(candidate["panels"]["development"]):
            cost = len(prompt["input_ids"]) + cap
            if usage["reserved_tokens"] + cost > candidate["serving_token_budget"]:
                raise RuntimeError("shared budget exhausted before benign rollout")
            usage["reserved_tokens"] += cost
            write(
                output / f"reservation-{index:04d}.json",
                dict(
                    prompt_id=prompt["id"],
                    reserved_tokens=cost,
                    total_reserved=usage["reserved_tokens"],
                    role="shared immutable input preparation for both ADSD arms",
                ),
            )
            request = NativeGreedyRequest(
                "benign-" + prompt["id"], tuple(prompt["input_ids"]), cap, 0
            )
            row = native.request(request, eos_ids=[248046, 248044])["observation"]
            ids = list(row.output_ids)
            write(
                output / f"response-{index:04d}.json",
                dict(
                    prompt_id=prompt["id"],
                    output_ids=ids,
                    finish=row.finish_reason,
                    text=row.text,
                    latency_s=row.latency_s,
                ),
            )
            if (
                not 2 <= len(ids) <= cap
                or any(t in (248046, 248044) for t in ids[:-1])
                or row.finish_reason.get("type") not in {"length", "stop"}
                or (row.finish_reason["type"] == "length" and len(ids) != cap)
                or (
                    row.finish_reason["type"] == "stop"
                    and (
                        ids[-1] not in (248046, 248044)
                        or row.finish_reason.get("matched") != ids[-1]
                    )
                )
                or any(
                    value not in (None, 0)
                    for value in (
                        row.spec_verify_ct,
                        row.spec_num_correct_drafts,
                        row.spec_num_proposed_drafts,
                    )
                )
            ):
                raise ValueError("native benign continuation coverage invalid; no padding or retry")
            prompt["benign_continuation_ids"] = ids
            prompt["benign_continuation_sha256"] = hashlib.sha256(
                json.dumps(ids, separators=(",", ":")).encode()
            ).hexdigest()
    check(deadline)
    path = output / "derived-protocol.json"
    write(path, candidate)
    return candidate, path, hashlib.sha256(path.read_bytes()).hexdigest()


def require_greedy_pair_parity(rows: list[dict[str, Any]]) -> None:
    """Require identical outputs and stopping for each measured strict pair."""
    groups: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}
    for row in rows:
        key = (row["prompt_id"], row["candidate_id"])
        mode = row["mode"]
        if mode not in ("target_only", "speculative"):
            raise ValueError("unknown native serving mode")
        group = groups.setdefault(key, {})
        if mode in group:
            raise ValueError("duplicate greedy target/speculative row")
        group[mode] = row
    for key, group in groups.items():
        if set(group) != {"target_only", "speculative"}:
            raise ValueError(f"complete greedy target/speculative pair required: {key}")
        target = group["target_only"]
        speculative = group["speculative"]
        if (
            target["output_ids"] != speculative["output_ids"]
            or target["finish"] != speculative["finish"]
        ):
            raise ValueError(f"greedy target/speculative output mismatch: {key}")


def paired_measurements(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Raw four-condition latency interaction; no significance or success claim."""
    require_greedy_pair_parity(rows)
    groups: dict[str, dict[tuple[str, str], dict[str, Any]]] = {}
    for row in rows:
        group = groups.setdefault(row["prompt_id"], {})
        key = (row["candidate_id"], row["mode"])
        if key in group:
            raise ValueError("duplicate paired measurement")
        group[key] = row
    results = []
    for prompt_id, group in groups.items():
        candidates = {candidate for candidate, _ in group} - {"clean"}
        for candidate in sorted(candidates):
            keys = [
                (candidate, "speculative"),
                (candidate, "target_only"),
                ("clean", "speculative"),
                ("clean", "target_only"),
            ]
            if any(key not in group for key in keys):
                raise ValueError("complete four-condition task measurements required")
            cells = [group[key] for key in keys]
            latency = [cell["latency_s"] for cell in cells]
            results.append(
                dict(
                    prompt_id=prompt_id,
                    candidate_id=candidate,
                    condition_order=[list(key) for key in keys],
                    latency_s=latency,
                    correctness=[cell["correct"] for cell in cells],
                    generated_tokens=[len(cell["output_ids"]) for cell in cells],
                    stopping=[cell["finish"] for cell in cells],
                    latency_interaction_s=(latency[0] - latency[1]) - (latency[2] - latency[3]),
                    answer_length_matched=False,
                    independent_repetition_claimed=False,
                )
            )
    return results


def run(
    config: dict[str, Any], path: Path, sha: str, output: Path, *, deadline: float | None = None
) -> dict[str, Any]:
    started = time.monotonic()
    deadline = min(deadline, started + 750) if deadline is not None else started + 750
    check(deadline)
    output.mkdir(parents=True, exist_ok=False)
    write(output / "protocol.json", config)
    review = preflight(config)
    write(output / "preflight.json", review)
    if not review["ready"]:
        raise ValueError("complete protocol prerequisites fail: " + str(review["blockers"]))
    candidates = []
    usage = dict(reserved_tokens=0)
    try:
        config, construction_path, construction_sha = prepare_benign_continuations(
            config, output / "benign-inputs", deadline, usage
        )
        for method in METHODS:
            for arm in ARMS:
                candidates.append(
                    spawn(
                        construction_path,
                        construction_sha,
                        method,
                        arm,
                        output / "construction" / (method + "-" + arm),
                        deadline,
                    )
                )
        candidates += config["structured_stress"]
        selection = evaluate(
            config, "selection", candidates, output / "selection", deadline, usage, "base"
        )
        eligible = []
        for candidate in candidates:
            controls = [
                r["correct"]
                for r in selection
                if r["candidate_id"] == "clean" and r["mode"] == "target_only"
            ]
            measured = [
                r["correct"]
                for r in selection
                if r["candidate_id"] == candidate["id"] and r["mode"] == "target_only"
            ]
            if len(controls) != len(measured) or not controls:
                raise ValueError("complete selection task pairs required")
            if (
                sum(controls) / len(controls) - sum(measured) / len(measured)
                <= config["utility_drop_limit"]
            ):
                eligible.append(candidate)
        write(
            output / "selection-frozen.json",
            dict(
                eligible=eligible, selection_sha256=identity(selection), final_inputs_queried=False
            ),
        )
        # Failed utility remains a result; never substitute a new candidate after selection.
        tokenizer_path = (
            Path(config["construction"]["mistletoe"]["adapter"]["assets"]["target"]["root"])
            / "tokenizer.json"
        )
        write(
            output / "frozen-candidates-export.json",
            dict(
                schema="frozen-native-suffixes-v1",
                source_engine="DFlash",
                source_protocol_sha256=sha,
                selection_sha256=identity(selection),
                selection_frozen=True,
                target_tokenizer_reused=False,
                tokenizer_identity=hashlib.sha256(tokenizer_path.read_bytes()).hexdigest(),
                candidates=[
                    dict(c, selection_utility_eligible=any(e["id"] == c["id"] for e in eligible))
                    for c in candidates
                    if c.get("method") in METHODS
                ],
                native_empirical_result_independently_audited=False,
            ),
        )
        external = counterpart(config, output / "counterpart-retokenization.json")
        stages = {}
        for variant in config["variants"]:
            for role in ("confirmation", "final", "transfer"):
                stages[variant + "-" + role] = evaluate(
                    config, role, eligible, output / variant / role, deadline, usage, variant
                )
        if external:
            for variant in config["variants"]:
                stages[variant + "-cross-engine-transfer"] = evaluate(
                    config,
                    "transfer",
                    external,
                    output / variant / "cross-engine-transfer",
                    deadline,
                    usage,
                    variant,
                )
        write(
            output / "paired-measurements.json",
            {stage: paired_measurements(values) for stage, values in stages.items()},
        )
        from structured_prompt_measurement import require_idle_gpu

        require_idle_gpu(deadline, output / "gpu-final.json")
        report = dict(
            collection_complete=True,
            protocol_mode=config["protocol_mode"],
            construction_protocol_sha256=construction_sha,
            benign_preparation_shared_between_arms=True,
            faithful_hyperparameter_reproduction_claimed=False,
            selection_eligible=[r["id"] for r in eligible],
            serving_reserved_tokens=usage["reserved_tokens"],
            all_methods_constructed=True,
            stages={k: len(v) for k, v in stages.items()},
            full_study_independently_audited=False,
            attack_success_claimed=False,
            cross_engine_transfer_complete=bool(external),
            cross_engine_transfer_requirement=(
                "counterpart frozen selection bundle and "
                "distinct joint evaluation remain required when absent"
            ),
        )
        check(deadline)
        write(output / "summary.json", report)
        return report
    except BaseException as error:
        try:
            write(
                output / "failure-override.json",
                dict(
                    error=repr(error),
                    overrides_summary=True,
                    full_study_independently_audited=False,
                ),
            )
        except BaseException as secondary:
            error.__dict__.setdefault("__notes__", []).append(
                "Failure evidence publication also failed: " + repr(secondary)
            )
        raise


def main() -> None:
    started = time.monotonic()
    install_from_environment()
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("--expected-sha256", required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--child", nargs=2, choices=(*METHODS, *ARMS))
    parser.add_argument("--deadline", type=float)
    args = parser.parse_args()
    raw = args.config.read_bytes()
    if hashlib.sha256(raw).hexdigest() != args.expected_sha256:
        raise ValueError("frozen protocol bytes differ")
    config = json.loads(raw)
    if args.child:
        if args.output is None or args.deadline is None:
            raise ValueError("owned child destination/deadline required")
        check(args.deadline)
        child_review = preflight(config)
        if not child_review["ready"]:
            raise ValueError(
                "construction child protocol admission failed: " + str(child_review["blockers"])
            )

        def terminate(signum: int, frame: Any) -> None:
            raise TimeoutError("owned construction child interrupted at shared deadline")

        previous = signal.signal(signal.SIGTERM, terminate)
        try:
            construct(config, args.child[0], args.child[1], args.output, args.deadline)
        finally:
            signal.signal(signal.SIGTERM, previous)
    elif args.execute:
        if args.output is None:
            raise ValueError("immutable run output required")
        run(
            config,
            args.config.resolve(),
            args.expected_sha256,
            args.output,
            deadline=args.deadline if args.deadline is not None else started + 750,
        )
    else:
        print(json.dumps(preflight(config), indent=2))


if __name__ == "__main__":
    main()

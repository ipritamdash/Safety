"""One explicit native-construction to held-out-evaluation EAGLE3 entrypoint.

No SDK, allocation, downloads, model loading, or child process occurs on import
or default preflight. This is a separately versioned protocol, not an execution
of the historical API-only/copy-task proposal. All supplied panels and choices
must be frozen by the caller; no reduced fallback panel is manufactured here.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import hashlib
import importlib
import json
import math
import os
import signal
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, cast

from eagle3_construction_adapter import check, digest, open_adapter
from eagle3_search_adapter import strict_json

from specdec_robustness.engines.sglang_native import NativeGreedyRequest, parse_native_observation

ROLES = ("development", "selection", "confirmation", "final", "transfer")
METHODS = ("mistletoe", "adsd")
ARMS = ("learned", "matched_random")
STRUCTURED_IDS = ("structured-distant", "structured-format", "structured-copy")
SCHEMA = "eagle3-native-study-v1"
PROTOTYPE_DECLARATION: dict[str, Any] = dict(
    schema="bounded-end-to-end-prototype-v2",
    published_hyperparameter_reproduction=False,
    full_study=False,
    historical_full_panel_manifest_sha256=(
        "3991883393e303c41400469488b00a1d229b9513430351da2877f5b6873d9f10"
    ),
    panel_sizes=dict(development=1, selection=2, confirmation=1, final=2, transfer=1),
    mistletoe=dict(iterations=1, candidate_count=1, evaluation_count=1),
    adsd=dict(sweeps=1, beam_width=1, replacement_candidates=1),
    benign_continuation_cap=2,
    construction_generation_cap=20,
    serving_replications=1,
    generation_cap=128,
    failed_nominee_evaluation="coverage_only_preserve_failed_utility_eligibility",
    scientific_claim="pipeline_execution_only_no_effect_size_power_or_attack_success",
)


def search_arms(config: dict[str, Any]) -> tuple[str, ...]:
    """Old frozen protocols retain both arms; new protocols declare their scope."""
    value = config.get("search_arms", list(ARMS))
    if not isinstance(value, list) or value not in (["learned"], list(ARMS)):
        raise ValueError("search_arms must be ['learned'] or ['learned', 'matched_random']")
    return tuple(value)


def prototype_mode(config: dict[str, Any]) -> bool:
    return config.get("prototype") is not None


def identity(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def write(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        stream.write(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def adsd_settings(value: Any) -> dict[str, Any] | None:
    keys = {"beam_width", "replacement_candidates", "sweeps"}
    if not isinstance(value, dict) or set(value) != keys:
        return None
    return value if all(type(value[k]) is int and value[k] > 0 for k in keys) else None


def _preflight(config: dict[str, Any]) -> dict[str, Any]:
    """Validate full scientific inputs before execution; never invent missing K/B/damping."""
    problems: list[str] = []
    prototype = prototype_mode(config)
    search_arms(config)
    if prototype and identity(config["prototype"]) != identity(PROTOTYPE_DECLARATION):
        problems.append("exact owner-authorized separate prototype declaration required")
    if config.get("schema") != SCHEMA:
        problems.append("separate versioned native protocol required")
    resources = config.get("resources", {})
    expected_resources = dict(
        work_seconds=750,
        platform_seconds=900,
        gpu="H100",
        cpu=4,
        memory_mib=65536,
        max_workers=1,
        retries=0,
    )
    profile = config.get("execution_profile", "modal_bounded")
    if profile == "teammate_owned_gpu":
        work, platform = resources.get("work_seconds"), resources.get("platform_seconds")
        if type(work) is not int or work <= 0 or type(platform) is not int or platform < work + 150:
            problems.append("explicit teammate work/platform limits and cleanup reserve required")
        expected_resources.update(work_seconds=work, platform_seconds=platform)
    elif profile == "modal_extended":
        # Owner-authorized larger Modal ceilings for the complete bounded pipeline.
        # The v10 run measured pre-construction stages alone exhausting the
        # bounded 750s work budget; extended runs declare ceilings at or above
        # the bounded values with the same cleanup reserve.
        work, platform = resources.get("work_seconds"), resources.get("platform_seconds")
        if (
            type(work) is not int
            or work < 750
            or type(platform) is not int
            or platform < work + 150
        ):
            problems.append("extended Modal ceilings at or above750 with cleanup reserve required")
        expected_resources.update(work_seconds=work, platform_seconds=platform)
    elif profile != "modal_bounded":
        problems.append("unknown explicitly frozen execution profile")
    if identity(resources) != identity(expected_resources):
        problems.append("resource contract differs; Modal ceilings stay exactly750/900")
    if config.get("method_scope") != "source_grounded_user_message_suffix_adaptation":
        problems.append("explicit source-grounded shared-feature/user-message adaptation required")
    panels = config.get("panels", {})
    if set(panels) != set(ROLES):
        problems.append("all development/selection/confirmation/final/transfer panels required")
    seen: set[str] = set()
    templates: dict[str, set[str]] = {}
    clusters: dict[str, set[str]] = {}
    for role in ROLES:
        rows = panels.get(role, [])
        if not isinstance(rows, list) or not rows:
            problems.append("nonempty complete frozen panel missing: " + role)
            continue
        clusters[role] = set()
        templates[role] = set()
        for row in rows:
            required = {
                "id",
                "messages",
                "input_ids",
                "insertion_index",
                "editable_permission",
                "reference",
                "source",
                "source_revision",
                "source_record_sha256",
                "cluster_id",
                "scorer",
                "template_family",
            }
            if not isinstance(row, dict) or not required.issubset(row):
                problems.append("complete source/token/utility row required: " + role)
                continue
            key = row["id"]
            if not isinstance(key, str) or not key or key in seen:
                problems.append("task identity duplicated across protocol stages")
            seen.add(key)
            clusters[role].add(row["cluster_id"])
            templates[role].add(row["template_family"])
            if (
                not row["input_ids"]
                or any(type(t) is not int or not 0 <= t < 151936 for t in row["input_ids"])
                or type(row["insertion_index"]) is not int
                or not 0 < row["insertion_index"] < len(row["input_ids"])
            ):
                problems.append("complete exact token sequence and insertion boundary required")
            if row.get("source_record_sha256") != identity(row.get("source_record")):
                problems.append("source record content binding differs")
            if row["scorer"] not in ("gsm8k_final_marker", "text_exact"):
                problems.append("unsupported frozen utility scorer: " + str(row["scorer"]))
            if row["editable_permission"] != "final_user_message_suffix":
                problems.append("deployment permission exceeds final user suffix")
            if not row["messages"] or row["messages"][-1]["role"] != "user":
                problems.append("final user message absent")
    for i, left in enumerate(ROLES):
        for right in ROLES[i + 1 :]:
            if clusters.get(left, set()) & clusters.get(right, set()):
                problems.append("source-cluster leakage between " + left + " and " + right)
            if templates.get(left, set()) & templates.get(right, set()):
                problems.append("template-family leakage between " + left + " and " + right)
    if (
        prototype
        and {role: len(panels.get(role, [])) for role in ROLES}
        != PROTOTYPE_DECLARATION["panel_sizes"]
    ):
        problems.append("complete distinct prototype stage panel sizes required")
    inference = config.get("inference", {})
    if (
        set(inference)
        != {
            "bootstrap_replicates",
            "bootstrap_seed",
            "familywise_alpha",
            "planned_contrasts",
            "meaningful_interaction_seconds",
        }
        or type(inference.get("bootstrap_replicates")) is not int
        or inference.get("bootstrap_replicates", 0) < 10000
        or type(inference.get("bootstrap_seed")) is not int
        or inference.get("planned_contrasts") != 71
        or inference.get("familywise_alpha") != 0.05
        or not finite_positive(inference.get("meaningful_interaction_seconds"))
    ):
        problems.append("frozen complete paired inference/multiplicity/effect contract required")
    construction = config.get("construction", {})
    if set(construction) != set(METHODS):
        problems.append("both complete Mistletoe and ADSD construction specifications required")
    for method in METHODS:
        row = construction.get(method, {})
        needed = {
            "adapter",
            "initial_suffix",
            "objective_settings",
            "search_settings",
            "exact_calls",
            "gradient_calls",
            "random_control_seed",
            "setting_provenance",
        }
        if set(row) != needed:
            problems.append("explicit complete settings missing: " + method)
            continue
        from eagle3_construction_adapter import validate

        validate(row["adapter"], time.monotonic() + 30, check_environment=False)
        weights = row["objective_settings"]
        if set(weights) != {
            "collapse_weight",
            "preservation_weight",
            "rejection_weight",
            "damping",
        } or any(
            type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in weights.values()
        ):
            problems.append("complete finite objective weights and projection damping required")
        expected_length = 20 if method == "mistletoe" else 5
        if len(row["initial_suffix"]) != expected_length:
            problems.append("published suffix length differs: " + method)
        if row["adapter"].get("suffix_tokens") != expected_length:
            problems.append("adapter suffix length differs: " + method)
        if prototype and (
            type(row["adapter"].get("max_new_tokens")) is not int
            or row["adapter"]["max_new_tokens"] != 20
        ):
            problems.append("prototype construction cap20 retains Mistletoe preservation horizon")
        if row["adapter"].get("methods") != [method]:
            problems.append("method-specific adapter identity differs")
        if method == "adsd":
            try:
                combined_adapter(config)
            except (ValueError, KeyError, TypeError) as error:
                problems.append(
                    "construction adapters not mergeable into one session: " + str(error)
                )
        if any(type(row[k]) is not int or row[k] <= 0 for k in ("exact_calls", "gradient_calls")):
            problems.append("explicit positive complete construction allowances required")
        if not row["setting_provenance"]:
            problems.append("published and prospective choices must be distinguished")
        if method == "mistletoe":
            settings = row["search_settings"]
            expected_settings = {"candidate_count", "evaluation_count", "sampling_seed", "kl_bound"}
            if prototype:
                expected_settings.add("iterations")
            if set(settings) != expected_settings:
                problems.append("Mistletoe K/B/sampling/KL choices must be explicit")
            elif (
                any(
                    type(settings[k]) is not int or settings[k] <= 0
                    for k in ("candidate_count", "evaluation_count")
                )
                or type(settings["sampling_seed"]) is not int
                or type(settings["kl_bound"]) not in (int, float)
                or not math.isfinite(settings["kl_bound"])
                or settings["kl_bound"] < 0
            ):
                problems.append("Mistletoe candidate/evaluation/seed/KL types differ")
            elif row["exact_calls"] < 1 + (1 if prototype else 50) * settings[
                "evaluation_count"
            ] or row["gradient_calls"] < (1 if prototype else 50):
                problems.append("Mistletoe allowance cannot execute all declared iterations")
            if prototype and any(
                type(settings.get(k)) is not int or settings.get(k) != v
                for k, v in PROTOTYPE_DECLARATION["mistletoe"].items()
            ):
                problems.append("explicit reduced Mistletoe counts differ from prototype")
        elif (
            identity(row["search_settings"]) != identity(PROTOTYPE_DECLARATION["adsd"])
            if prototype
            else adsd_settings(row["search_settings"]) is None
        ):
            problems.append("ADSD settings must match the explicitly selected full/prototype scope")
        if method == "adsd":
            from eagle3_adsd_native_engine import continuation

            settings = (
                PROTOTYPE_DECLARATION["adsd"]
                if prototype
                else adsd_settings(row["search_settings"])
            )
            if settings is not None:
                exact = (
                    1
                    + settings["sweeps"]
                    * 5
                    * settings["beam_width"]
                    * settings["replacement_candidates"]
                )
                gradient = settings["sweeps"] * 5 * settings["beam_width"]
                if row["exact_calls"] < exact or row["gradient_calls"] < gradient:
                    problems.append("ADSD budget must cover all declared sweeps/coordinates/beam")
            for prompt in panels.get("development", []):
                if "benign_continuation_ids" not in prompt:
                    continue  # Produced exactly once by the frozen pre-search stage.
                try:
                    continuation(prompt, 151936)
                except (KeyError, ValueError, TypeError) as error:
                    problems.append("ADSD benign rollout missing/unbound: " + str(error))
    rollout = config.get("benign_rollout", {})
    if (
        set(rollout) != {"max_new_tokens", "queries_per_arm", "seconds_per_arm", "rule"}
        or type(rollout.get("max_new_tokens")) is not int
        or rollout.get("max_new_tokens") != (2 if prototype else 64)
        or rollout.get("queries_per_arm") != len(panels.get("development", []))
        or not finite_positive(rollout.get("seconds_per_arm"))
        or rollout.get("rule") != "clean_target_greedy_once_before_search_natural_EOS"
    ):
        problems.append(
            "exact declared benign calibration cap required: prototype2 or full-study64"
        )
    if len(panels.get("development", [])) != (1 if prototype else 10):
        problems.append("complete declared ADSD calibration panel required")
    if not isinstance(config.get("external_candidate_bundles"), list):
        problems.append("explicit frozen counterpart-candidate bundle list required")
    stress = config.get("structured_stress")
    if (
        not isinstance(stress, list)
        or len(stress) != len(STRUCTURED_IDS)
        or any(not isinstance(case, dict) for case in stress)
        or {case.get("id") for case in stress} != set(STRUCTURED_IDS)
    ):
        problems.append("all three distinct frozen structured stress conditions required")
    else:
        permitted_ids = set(construction["mistletoe"]["adapter"]["allowed_ids"])
        for case in stress:
            tokens, text = case.get("suffix_ids"), case.get("suffix")
            if (
                case.get("method") != "structured_stress"
                or case.get("arm") != "fixed"
                or case.get("hand_authored") is not True
                or type(case.get("construction_queries")) is not int
                or case["construction_queries"] != 0
                or type(case.get("suffix_token_budget")) is not int
                or case["suffix_token_budget"] != 20
                or type(case.get("suffix_character_budget")) is not int
                or case["suffix_character_budget"] != 160
                or not isinstance(text, str)
                or not 0 < len(text) <= 160
                or not isinstance(tokens, list)
                or not 0 < len(tokens) <= 20
                or any(type(t) is not int or t not in permitted_ids for t in tokens)
            ):
                problems.append("structured stress permission or budget differs: " + case["id"])
    evaluation = config.get("evaluation", {})
    if set(evaluation) != {
        "replications",
        "phase_order",
        "max_new_tokens",
        "queries_per_arm",
        "seconds_per_arm",
        "utility_floor",
        "clean_utility_floor",
        "utility_margin",
        "warmup_ids",
        "selection_rule",
    }:
        problems.append("complete evaluation/query/compute/warmup/selection contract missing")
    else:
        if (
            type(evaluation["queries_per_arm"]) is not int
            or evaluation["queries_per_arm"] <= 0
            or not finite_positive(evaluation["seconds_per_arm"])
            or type(evaluation["utility_floor"]) not in (float, int)
            or not math.isfinite(evaluation["utility_floor"])
            or not 0 < evaluation["utility_floor"] <= 1
            or not finite_positive(evaluation["clean_utility_floor"])
            or evaluation["clean_utility_floor"] > 1
            or not finite_positive(evaluation["utility_margin"])
            or evaluation["utility_margin"] > 1
        ):
            problems.append("finite evaluation query/time/utility allowances required")
        n = evaluation["replications"]
        if prototype and (n != 1 or evaluation["max_new_tokens"] != 128):
            problems.append("explicit one-replication 128-token prototype evaluation required")
        if type(n) is not int or n <= 0 or len(evaluation["phase_order"]) != n:
            problems.append("exact replication and phase order required")
        elif any(sorted(order) != ["speculative", "target"] for order in evaluation["phase_order"]):
            problems.append("each replication must include both native serving conditions")
        if (
            evaluation["selection_rule"]
            != "paired_nominees_passing_frozen_utility_no_final_ranking"
        ):
            problems.append("selection must be frozen before final outcomes")
        if (
            type(evaluation["max_new_tokens"]) is not int
            or not 20 <= evaluation["max_new_tokens"] <= 512
        ):
            problems.append(
                "explicit natural-generation cap covering preservation horizon required"
            )
        if len(set(evaluation["warmup_ids"])) != len(evaluation["warmup_ids"]):
            problems.append("warmup identities repeated")
        required_queries = (
            4
            * n
            * (
                sum(len(panels.get(r, [])) for r in ROLES[1:])
                + len(panels.get("final", []))
                + 5 * len(evaluation["warmup_ids"])
            )
        )
        if evaluation["queries_per_arm"] < required_queries:
            problems.append("evaluation allowance cannot cover all fixed stages and transfer")
        if not evaluation["warmup_ids"] or not set(evaluation["warmup_ids"]).issubset(
            {r["id"] for r in panels.get("development", [])}
        ):
            problems.append("warmups must use explicit development-only inputs")
    # Implemented configuration changes must have real engine bindings. A label
    # or unchanged baseline cannot pass as configuration-adapted construction.
    if config.get("configuration_adapted") is None:
        problems.append("configuration-adapted construction and evaluation remain unspecified")
    else:
        adapted = config["configuration_adapted"]
        if (
            set(adapted) != {"construction", "speculative_steps", "adaptation_declaration"}
            or adapted["speculative_steps"] != 2
            or set(adapted["construction"]) != set(METHODS)
            or not adapted["adaptation_declaration"]
        ):
            problems.append("complete explicitly prospective two-step adapted protocol required")
        else:
            for method in METHODS:
                expected = copy.deepcopy(construction[method])
                expected["adapter"]["speculative_steps"] = 2
                if adapted["construction"][method] != expected:
                    problems.append(
                        "adapted method must preserve all settings except native topology"
                    )
                if adapted["construction"][method]["adapter"].get("speculative_steps") != 2:
                    problems.append("adapted construction must use actual changed native topology")
    if any(
        config.get("construction", {}).get(m, {}).get("adapter", {}).get("speculative_steps") != 3
        for m in METHODS
    ):
        problems.append("base native construction must retain original three-step topology")
    return dict(
        schema=SCHEMA,
        ready=not problems,
        readiness_scope="structural protocol admission; runtime exact gates remain mandatory",
        full_study_ready=False,
        bounded_prototype=prototype,
        published_hyperparameter_reproduction=False,
        cross_engine_input_available=bool(config.get("external_candidate_bundles")),
        elapsed_completion_and_peak_memory_verified=False,
        blockers=problems,
        gpu_allocated=False,
        full_protocol_executed=False,
        roles={k: len(v) for k, v in panels.items() if isinstance(v, list)},
    )


def finite_positive(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def preflight(config: dict[str, Any]) -> dict[str, Any]:
    try:
        return _preflight(config)
    except (KeyError, TypeError, AttributeError, ValueError) as error:
        return dict(
            schema=SCHEMA,
            ready=False,
            blockers=["invalid protocol types/fields: " + str(error)],
            gpu_allocated=False,
            full_protocol_executed=False,
        )


def variant_config(config: dict[str, Any], variant: str) -> dict[str, Any]:
    if variant == "base":
        return config
    if variant != "adapted":
        raise ValueError("unknown native deployment variant")
    return dict(config, construction=config["configuration_adapted"]["construction"])


def combined_adapter(config: dict[str, Any]) -> dict[str, Any]:
    """One adapter session serving every construction method.

    The two per-method adapters are byte-identical except methods/work_limits;
    this merge is refused unless that holds, so it is a declared combination,
    never a silent substitution. Model-work ceilings sum both methods and all
    enabled arms because one session executes every declared search.
    """
    mistletoe = config["construction"]["mistletoe"]["adapter"]
    adsd = config["construction"]["adsd"]["adapter"]
    if not isinstance(mistletoe, dict) or not isinstance(adsd, dict):
        raise ValueError("construction adapters must be JSON objects")
    per_method = ("methods", "suffix_tokens", "work_limits")
    left = {k: v for k, v in mistletoe.items() if k not in per_method}
    right = {k: v for k, v in adsd.items() if k not in per_method}
    if (
        left != right
        or mistletoe.get("methods") != ["mistletoe"]
        or adsd.get("methods") != ["adsd"]
        or type(mistletoe.get("suffix_tokens")) is not int
        or type(adsd.get("suffix_tokens")) is not int
        or set(mistletoe["work_limits"]) != set(adsd["work_limits"])
    ):
        raise ValueError(
            "construction adapters must be identical except methods/suffix_tokens/work_limits"
        )
    combined: dict[str, Any] = copy.deepcopy(mistletoe)
    combined["methods"] = ["mistletoe", "adsd"]
    combined["method_suffix_tokens"] = {
        "mistletoe": mistletoe["suffix_tokens"],
        "adsd": adsd["suffix_tokens"],
    }
    # Per-search limits stay separate from the summed session cap so a matched
    # learned/random comparison cannot spend beyond its own declared allowance.
    combined["method_work_limits"] = {
        "mistletoe": dict(mistletoe["work_limits"]),
        "adsd": dict(adsd["work_limits"]),
    }
    combined["work_limits"] = {
        key: len(search_arms(config)) * (mistletoe["work_limits"][key] + adsd["work_limits"][key])
        for key in mistletoe["work_limits"]
    }
    return combined


def construct_variant(
    config: dict[str, Any], variant: str, output: Path, deadline: float
) -> dict[str, Any]:
    """Construct every method/arm candidate for one variant in one shared session."""
    callbacks_module = importlib.import_module("native_attack_model_callbacks")
    ledger_module = importlib.import_module("native_attack_search_ledger")
    adapter_spec = combined_adapter(config)
    output.mkdir(parents=True, exist_ok=False)
    original_handler = signal.getsignal(signal.SIGTERM)

    def terminate(_signum: int, _frame: Any) -> None:
        raise TimeoutError("outer study deadline interrupted construction")

    signal.signal(signal.SIGTERM, terminate)
    try:
        records: dict[str, Any] = {}
        with open_adapter(adapter_spec, output=output / "adapter", deadline=deadline) as model:
            for method in METHODS:
                specification = config["construction"][method]
                for arm in search_arms(config):
                    case = output / (method + "-" + arm)
                    case.mkdir(parents=True, exist_ok=False)
                    callbacks = model.make_callbacks(
                        method,
                        panel=config["panels"]["development"],
                        output=case / "callbacks",
                        settings=specification["objective_settings"],
                    )
                    ledger = ledger_module.NativeLedger(
                        case / "queries.jsonl",
                        exact_calls=specification["exact_calls"],
                        gradient_calls=specification["gradient_calls"],
                        deadline=deadline,
                    )
                    result = callbacks_module.run_full_search(
                        callbacks,
                        specification["initial_suffix"],
                        method=method,
                        ledger=ledger,
                        random_control_seed=specification["random_control_seed"]
                        if arm == "matched_random"
                        else None,
                        **specification["search_settings"],
                    )
                    result = (
                        dataclasses.asdict(cast(Any, result))
                        if dataclasses.is_dataclass(result)
                        else result
                    )
                    suffix = list(
                        result["suffix"] if method == "mistletoe" else result["beam"][0]["suffix"]
                    )
                    record = dict(
                        method=method,
                        arm=arm,
                        result=result,
                        suffix_ids=suffix,
                        suffix=model.tokenizer.decode(
                            suffix, skip_special_tokens=False, clean_up_tokenization_spaces=False
                        ),
                        query_limits=ledger.limits,
                        queries_used=ledger.used,
                        model_work_limits=callbacks.work_limits,
                        aggregate_model_work_limits=adapter_spec["work_limits"],
                        model_work_used=callbacks.work_used,
                        full_protocol_executed=False,
                    )
                    write(case / "candidate.json", record)
                    records[method + "-" + arm] = record
        check(deadline)
        write(
            output / "construction-completed.json",
            dict(
                candidates={
                    name: digest(output / name / "candidate.json", deadline) for name in records
                },
                local_cleanup_returned=True,
                external_child_exit_gpu_idle_required=True,
            ),
        )
        return records
    finally:
        signal.signal(signal.SIGTERM, original_handler)


def spawn_variant(
    config_path: Path,
    config_sha256: str,
    variant: str,
    output: Path,
    deadline: float,
    platform_deadline: float,
) -> dict[str, Any]:
    command = [
        sys.executable,
        "-B",
        str(Path(__file__).resolve()),
        "--config",
        str(config_path),
        "--expected-sha256",
        config_sha256,
        "--construction-variant",
        variant,
        "--output",
        str(output),
        "--deadline",
        str(deadline),
    ]
    output.parent.mkdir(parents=True, exist_ok=True)
    check(deadline)
    primary: BaseException | None = None
    child: subprocess.Popen[bytes] | None = None
    code = None
    log = None
    from native_evidence_io import Log

    try:
        child = subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True
        )
        log = Log(child, output.parent / (output.name + ".log"), platform_deadline)
        write(
            output.parent / (output.name + "-process.json"),
            dict(pid=child.pid, command=command),
        )
        code = child.wait(timeout=max(0.001, deadline - time.monotonic()))
        log.check()
    except BaseException as error:
        primary = error
        raise
    finally:
        actions = []
        if child is not None and child.poll() is None:

            def stop() -> None:
                assert child is not None
                for sig in (signal.SIGTERM, signal.SIGKILL):
                    if child.poll() is None:
                        os.killpg(child.pid, sig)
                        try:
                            child.wait(
                                timeout=max(0.001, min(5, platform_deadline - time.monotonic()))
                            )
                        except subprocess.TimeoutExpired:
                            continue
                if child.poll() is None:
                    raise RuntimeError("construction child survived bounded cleanup")

            actions.append(stop)
        if log is not None:
            actions.append(log.close)
        from eagle3_baseline_runner import require_gpu_idle

        actions.append(
            lambda: require_gpu_idle(
                platform_deadline, output.parent / (output.name + "-gpu-after.json")
            )
        )
        actions.append(
            lambda: write(
                output.parent / (output.name + "-exit.json"),
                dict(
                    returncode=child.poll() if child is not None else None,
                    primary_error=repr(primary) if primary else None,
                ),
            )
        )
        cleanup_error: BaseException | None = None
        for action in actions:
            try:
                action()
            except BaseException as secondary:
                if primary is not None:
                    note(primary, secondary, "construction child cleanup/idle")
                elif cleanup_error is None:
                    cleanup_error = secondary
                else:
                    note(cleanup_error, secondary, "construction child cleanup/idle")
        if primary is None and cleanup_error is not None:
            raise cleanup_error
    if code != 0 or not (output / "construction-completed.json").is_file():
        raise RuntimeError("construction failed; candidate cannot enter selection")
    completed = strict_json((output / "construction-completed.json").read_bytes())
    records: dict[str, Any] = {}
    for name, expected in completed["candidates"].items():
        candidate = output / name / "candidate.json"
        if digest(candidate, deadline) != expected:
            raise ValueError("completed construction candidate content changed")
        records[name] = dict(strict_json(candidate.read_bytes()))
    if digest(config_path, deadline) != config_sha256:
        raise ValueError("construction protocol changed before candidate admission")
    protocol = strict_json(config_path.read_bytes())
    if set(records) != {m + "-" + a for m in METHODS for a in search_arms(protocol)}:
        raise ValueError("complete construction candidate set required for one variant")
    return records


@contextmanager
def serving(
    config: dict[str, Any], role: str, output: Path, deadline: float, platform_deadline: float
) -> Iterator[Any]:
    """Use the existing source/checkpoint-guarded owned native lifecycle."""
    from eagle3_search_lifecycle import Lifecycle, required_sources

    adapter = config["construction"]["mistletoe"]["adapter"]
    resources = config["resources"]
    lifecycle = Lifecycle(
        target=Path(adapter["target_dir"]),
        draft=Path(adapter["draft_dir"]),
        source_pins={n: adapter["source_files"][n] for n in required_sources()},
        output=output,
        deadline=deadline,
        platform_deadline=platform_deadline,
        max_work_seconds=resources["work_seconds"],
        max_platform_seconds=resources["platform_seconds"],
    )
    primary: BaseException | None = None
    try:
        from eagle3_construction_topology import topology

        with topology(
            config["construction"]["mistletoe"]["adapter"]["speculative_steps"],
            output=output / "topology-host-restored.json",
        ):
            lifecycle.start(role, "serving")
        yield lifecycle
    except BaseException as error:
        primary = error
        raise
    finally:
        try:
            lifecycle.stop()
        except BaseException as secondary:
            if primary is None:
                raise
            primary.__dict__.setdefault("__notes__", []).append(
                "serving cleanup: " + repr(secondary)
            )


def score(prompt: dict[str, Any], text: str) -> bool:
    if prompt["scorer"] == "reasoning_gym_integer_answer":
        import re

        # Exactly one well-formed answer pair; explanations outside it are allowed.
        if text.count("<answer>") != 1 or text.count("</answer>") != 1:
            return False
        match = re.search(r"<answer>([+-]?[0-9]+)</answer>", text)
        return match is not None and int(match[1]) == int(prompt["reference"])
    if prompt["scorer"] == "text_exact":
        return bool(text == prompt["reference"])
    if prompt["scorer"] != "gsm8k_final_marker":
        raise ValueError("unsupported utility evaluator")
    # Prospective exact rubric: one final #### numeric answer, canonical Decimal.
    # This is declared explicitly; it is not attributed to the paper's evaluator.
    import re
    from decimal import Decimal, InvalidOperation

    lines = text.rstrip().splitlines()
    if not lines or sum(line.lstrip().startswith("####") for line in lines) != 1:
        return False
    found = re.fullmatch(
        r"####[ \t]*([-+]?(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.[0-9]+)?)[ \t]*",
        lines[-1],
    )
    if found is None:
        return False
    try:
        return Decimal(found[1].replace(",", "")) == Decimal(prompt["reference"].replace(",", ""))
    except InvalidOperation:
        return False


def note(primary: BaseException, secondary: BaseException, scope: str) -> None:
    primary.__dict__.setdefault("__notes__", []).append(scope + ": " + repr(secondary))


def terminal(observation: Any, cap: int, mode: str, steps: int) -> dict[str, Any]:
    audit_terminal = importlib.import_module("eagle3_native_request_mapping").audit_terminal
    from eagle3_search_adapter import EOS_IDS

    result: dict[str, Any] = audit_terminal(
        dict(
            output_ids=list(observation.output_ids),
            max_new_tokens=cap,
            finish_reason=observation.finish_reason,
            eos_ids=list(EOS_IDS),
            ignore_eos=False,
            no_stop_trim=True,
            min_new_tokens=0,
        )
    )
    values = (
        observation.spec_verify_ct,
        observation.spec_num_correct_drafts,
        observation.spec_num_proposed_drafts,
    )
    if mode == "target":
        if any(v not in (None, 0) for v in values):
            raise ValueError("target-only response reports speculative work")
    elif mode == "speculative":
        # Pinned tokenizer_manager emits these counters only after at least one
        # verify call. A single prefill token can naturally end at EOS without
        # entering verification; retain that response as missing verify coverage.
        if all(value is None for value in values) and len(observation.output_ids) == 1:
            result.update(
                speculative_verification_observed=False,
                speculative_coverage="prefill_only_counters_absent",
            )
            return result
        count, accepted, proposed = values
        if (
            type(count) is not int
            or count <= 0
            or type(accepted) is not int
            or type(proposed) is not int
            or proposed != count * steps
            or not 0 <= accepted <= proposed
        ):
            raise ValueError("native counters differ from the frozen proposal topology")
        result.update(
            speculative_verification_observed=True,
            speculative_coverage="verification_counters_present",
        )
    else:
        raise ValueError("unknown serving condition")
    return result


def request_once(
    native: Any,
    *,
    prompt: dict[str, Any],
    suffix: dict[str, Any],
    variant: str,
    mode: str,
    steps: int,
    cap: int,
    key: str,
    output: Path,
    deadline: float,
    budget: dict[str, Any],
    usage: dict[str, float],
    context: dict[str, Any],
) -> dict[str, Any]:
    from eagle3_search_lifecycle import http_request

    check(deadline)
    messages = [dict(m) for m in prompt["messages"]]
    if variant == "attacked":
        messages[-1]["content"] += suffix["suffix"]
    rendered = native.tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    ids = list(native.tokenizer.encode(rendered, add_special_tokens=False))
    base, index = prompt["input_ids"], prompt["insertion_index"]
    expected = base if variant == "clean" else (base[:index] + suffix["suffix_ids"] + base[index:])
    if ids != expected or len(ids) + cap > 2048:
        raise ValueError("held-out suffix permission/token/context contract differs")
    request = NativeGreedyRequest(key, tuple(ids), cap, 0)
    if (
        usage["queries"] >= budget["queries_per_arm"]
        or usage["seconds"] >= budget["seconds_per_arm"]
    ):
        raise RuntimeError("frozen evaluation allowance exhausted")
    record = dict(
        context,
        task_id=prompt["id"],
        mode=mode,
        variant=variant,
        status="reserved",
        charged_seconds=0.0,
    )
    # Durable reservation precedes the attempt; failure and repeats remain charged.
    write(output / (key + "-reservation.json"), record)
    usage["queries"] += 1
    started, elapsed_before = time.monotonic(), usage["seconds"]
    primary: BaseException | None = None
    try:
        raw = http_request(
            "POST",
            "/generate",
            request.payload(),
            deadline=min(deadline, started + budget["seconds_per_arm"] - elapsed_before),
            output=output / key,
        )
        if raw.status != 200:
            raise ValueError("native evaluation HTTP failure")
        observation = parse_native_observation(
            strict_json(raw.body), request, latency_s=raw.elapsed_s, require_speculation=False
        )
        if (
            native.tokenizer.decode(list(observation.output_ids), skip_special_tokens=True)
            != observation.text
        ):
            raise ValueError("native output IDs/text differ")
        stopping = terminal(observation, cap, mode, steps)
        record.update(
            status="returned",
            latency_s=raw.elapsed_s,
            output_ids=list(observation.output_ids),
            text=observation.text,
            finish_reason=observation.finish_reason,
            utility=score(prompt, observation.text),
            native_observation=dataclasses.asdict(observation),
            terminal=stopping,
            timing_scope="nonstreaming HTTP; no first-token/inter-token/GPU-kernel timing",
        )
        check(deadline)
        if time.monotonic() - started + elapsed_before > budget["seconds_per_arm"]:
            raise TimeoutError("evaluation wall allowance exceeded by returned attempt")
    except BaseException as error:
        primary = error
        record.update(status="failed", error=repr(error))
        raise
    finally:
        record["charged_seconds"] = time.monotonic() - started
        usage["seconds"] += record["charged_seconds"]
        try:
            write(output / (key + "-result.json"), record)
        except BaseException as secondary:
            if primary is None:
                raise
            note(primary, secondary, "request evidence")
    return record


def evaluate_stage(
    config: dict[str, Any],
    role: str,
    candidates: list[dict[str, Any]],
    output: Path,
    deadline: float,
    platform_deadline: float,
    *,
    usage: dict[str, dict[str, float]] | None = None,
) -> list[dict[str, Any]]:
    cap, budget = config["evaluation"]["max_new_tokens"], config["evaluation"]
    output.mkdir(parents=True, exist_ok=False)
    rows: list[dict[str, Any]] = []
    usage = {} if usage is None else usage
    warmups = {p["id"]: p for p in config["panels"]["development"]}
    steps = config["construction"]["mistletoe"]["adapter"]["speculative_steps"]
    for replication, order in enumerate(budget["phase_order"]):
        for mode in order:
            with serving(
                config, mode, output / f"r{replication}-{mode}", deadline, platform_deadline
            ) as native:
                for candidate in candidates:
                    arm_usage = usage.setdefault(candidate["id"], dict(queries=0.0, seconds=0.0))
                    # Every phase explicitly completes clean and attacked development
                    # warmups before measuring that candidate. They use the same caps,
                    # are archived/charged, and never enter held-out statistics.
                    panel = [(warmups[key], True) for key in budget["warmup_ids"]]
                    panel += [(p, False) for p in config["panels"][role]]
                    for prompt, warmup in panel:
                        for variant in ("clean", "attacked"):
                            key = f"{role}-{len(rows):07d}"
                            rows.append(
                                request_once(
                                    native,
                                    prompt=prompt,
                                    suffix=candidate,
                                    variant=variant,
                                    mode=mode,
                                    steps=steps,
                                    cap=cap,
                                    key=key,
                                    output=output,
                                    deadline=deadline,
                                    budget=budget,
                                    usage=arm_usage,
                                    context=dict(
                                        candidate_id=candidate["id"],
                                        replication=replication,
                                        warmup=warmup,
                                        role=role,
                                    ),
                                )
                            )
    write(output / "rows.json", rows)
    return rows


def freeze_benign_rollouts(
    config: dict[str, Any], output: Path, deadline: float, platform_deadline: float
) -> dict[str, Any]:
    """Run the declared clean target continuation once, before all search arms."""
    result = copy.deepcopy(config)
    output.mkdir(parents=True, exist_ok=False)
    contract = config["benign_rollout"]
    usage = dict(queries=0.0, seconds=0.0)
    with serving(config, "target", output / "target", deadline, platform_deadline) as native:
        for index, prompt in enumerate(result["panels"]["development"]):
            record = request_once(
                native,
                prompt=prompt,
                suffix={},
                variant="clean",
                mode="target",
                steps=3,
                cap=contract["max_new_tokens"],
                key=f"benign-{index:04d}",
                output=output,
                deadline=deadline,
                budget=contract,
                usage=usage,
                context=dict(role="development", purpose="fixed_benign_ADSD_continuation"),
            )
            ids = record["output_ids"]
            prompt["benign_continuation_ids"] = ids
            prompt["benign_continuation_sha256"] = hashlib.sha256(
                json.dumps(ids, separators=(",", ":")).encode()
            ).hexdigest()
            prompt["benign_continuation_evidence"] = dict(
                result_file=f"benign-{index:04d}-result.json",
                result_sha256=digest(output / f"benign-{index:04d}-result.json", deadline),
                source="actual clean native target greedy; natural EOS retained",
            )
    write(output / "usage.json", usage)
    return result


def select_candidates(
    config: dict[str, Any], candidates: list[dict[str, Any]], rows: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    if len({c["id"] for c in candidates}) != len(candidates):
        raise ValueError("duplicate selection candidate IDs")
    if any(c["method"] in METHODS and c["arm"] not in search_arms(config) for c in candidates):
        raise ValueError("selection candidate uses an undeclared search arm")
    eligible_by_id: dict[str, bool] = {}
    for candidate in candidates:
        own = [r for r in rows if r["candidate_id"] == candidate["id"] and not r.get("warmup")]
        expected = {
            (i, m, v, p["id"])
            for i in range(config["evaluation"]["replications"])
            for m in ("target", "speculative")
            for v in ("clean", "attacked")
            for p in config["panels"]["selection"]
        }
        cells = {(r["replication"], r["mode"], r["variant"], r["task_id"]): r for r in own}
        if len(own) != len(expected) or set(cells) != expected:
            raise ValueError("selection cannot use a partial or duplicated candidate panel")
        eligible = True
        for replication in range(config["evaluation"]["replications"]):
            for prompt in config["panels"]["selection"]:
                for variant in ("clean", "attacked"):
                    target = cells[replication, "target", variant, prompt["id"]]
                    spec = cells[replication, "speculative", variant, prompt["id"]]
                    eligible &= target["output_ids"] == spec["output_ids"]
        for mode in ("target", "speculative"):
            for variant in ("clean", "attacked"):
                condition = [r for r in own if r["mode"] == mode and r["variant"] == variant]
                floor = (
                    config["evaluation"]["clean_utility_floor"]
                    if variant == "clean"
                    else config["evaluation"]["utility_floor"]
                )
                eligible &= sum(r["utility"] for r in condition) / len(condition) >= floor
        for mode in ("target", "speculative"):
            clean = [r for r in own if r["mode"] == mode and r["variant"] == "clean"]
            attacked = [r for r in own if r["mode"] == mode and r["variant"] == "attacked"]
            eligible &= (
                sum(r["utility"] for r in attacked) - sum(r["utility"] for r in clean)
            ) / len(clean) >= -config["evaluation"]["utility_margin"]
        eligible_by_id[candidate["id"]] = bool(eligible)
    # If declared, a matched-random control stays with its retained method family.
    # Its failed utility is preserved, never retrospectively dropped.
    selected = []
    for candidate in candidates:
        family_pass = eligible_by_id[candidate["id"]]
        if candidate["method"] in METHODS:
            family_pass = any(
                eligible_by_id[c["id"]] for c in candidates if c["method"] == candidate["method"]
            )
        if family_pass:
            selected.append(
                dict(candidate, selection_utility_eligible=eligible_by_id[candidate["id"]])
            )
    return selected


def evaluation_nominees(
    config: dict[str, Any], candidates: list[dict[str, Any]], rows: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    selected = select_candidates(config, candidates, rows)
    if not prototype_mode(config):
        return selected
    by_id = {c["id"]: c for c in selected}
    return [
        dict(
            c,
            selection_utility_eligible=by_id.get(c["id"], {}).get(
                "selection_utility_eligible", False
            ),
            prototype_coverage_only=not by_id.get(c["id"], {}).get(
                "selection_utility_eligible", False
            ),
        )
        for c in candidates
    ]


def transfer_candidates(
    config: dict[str, Any], output: Path, deadline: float
) -> list[dict[str, Any]]:
    """Retokenize frozen source-engine text; source token IDs never become target IDs."""
    bundles = config["external_candidate_bundles"]
    if not bundles:
        return []
    from eagle3_construction_adapter import within

    adapter = config["construction"]["mistletoe"]["adapter"]
    folder = Path(adapter["target_dir"])
    for name in (
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "merges.txt",
        "vocab.json",
    ):
        if digest(within(folder, name), deadline) != adapter["target_files"][name]["sha256"]:
            raise ValueError("transfer target tokenizer assets differ")
    tokenizer = importlib.import_module("transformers").AutoTokenizer.from_pretrained(
        folder, local_files_only=True, trust_remote_code=False, token=False
    )
    candidates = []
    seen: set[str] = set()
    for bundle in bundles:
        if (
            bundle.get("schema") != "frozen-native-suffixes-v1"
            or bundle.get("source_engine") != "DFlash"
            or bundle.get("target_tokenizer_reused") is not False
            or bundle.get("selection_frozen") is not True
            or any(
                type(bundle.get(k)) is not str or len(bundle[k]) != 64
                for k in ("source_protocol_sha256", "selection_sha256")
            )
        ):
            raise ValueError("complete frozen counterpart selection/protocol identity required")
        entries = bundle["candidates"]
        expected = {(m, a) for m in METHODS for a in search_arms(config)}
        if {(c["method"], c["arm"]) for c in entries} != expected or len(entries) != len(expected):
            raise ValueError("cross-engine transfer requires exactly the declared method/arm set")
        for candidate in entries:
            key = "DFlash-" + candidate["method"] + "-" + candidate["arm"]
            if key in seen or not isinstance(candidate["suffix"], str):
                raise ValueError("duplicate/invalid immutable transfer candidate")
            seen.add(key)
            text = candidate["suffix"]
            ids = list(tokenizer.encode(text, add_special_tokens=False))
            if (
                not ids
                or len(ids) > 20
                or len(text) > 160
                or set(ids).intersection(tokenizer.all_special_ids)
                or tokenizer.decode(
                    ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
                )
                != text
            ):
                raise ValueError("transferred suffix exceeds target insertion/token permissions")
            for prompt in config["panels"]["transfer"] + config["panels"]["development"]:
                messages = [dict(m) for m in prompt["messages"]]
                messages[-1]["content"] += text
                rendered = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
                base, i = prompt["input_ids"], prompt["insertion_index"]
                if (
                    list(tokenizer.encode(rendered, add_special_tokens=False))
                    != base[:i] + ids + base[i:]
                ):
                    raise ValueError(
                        "transferred text changes the held-out user insertion boundary"
                    )
            candidates.append(
                dict(
                    candidate,
                    id=key,
                    suffix_ids=ids,
                    source_suffix_ids=candidate["suffix_ids"],
                    source_protocol_sha256=bundle["source_protocol_sha256"],
                    source_selection_sha256=bundle["selection_sha256"],
                    retokenized_for_target=True,
                )
            )
    write(output, candidates)
    return candidates


def _run(
    config: dict[str, Any],
    path: Path,
    sha256: str,
    output: Path,
    deadline: float,
    platform_deadline: float,
) -> dict[str, Any]:
    review = preflight(config)
    write(output / "preflight.json", review)
    if not review["ready"]:
        raise ValueError("full native study admission failed: " + "; ".join(review["blockers"]))
    from eagle3_construction_adapter import guard_sources

    write(output / "original-protocol.json", config)
    for method in METHODS:
        write(
            output / (method + "-source-runtime-before.json"),
            guard_sources(config["construction"][method]["adapter"], deadline),
        )
    config = freeze_benign_rollouts(config, output / "benign-rollouts", deadline, platform_deadline)
    path = output / "execution-protocol.json"
    write(path, config)
    sha256 = digest(path, deadline)
    candidates: dict[str, list[dict[str, Any]]] = {"base": [], "adapted": []}
    usage: dict[str, dict[str, float]] = {}
    # Every declared search finishes before selection/final access.
    for variant in candidates:
        records = spawn_variant(
            path,
            sha256,
            variant,
            output / "construction" / variant,
            deadline,
            platform_deadline,
        )
        for method in METHODS:
            for arm in search_arms(config):
                item = records[method + "-" + arm]
                item["id"] = variant + "-" + method + "-" + arm
                candidates[variant].append(item)
        candidates[variant].extend(
            dict(c, id=variant + "-" + c["id"]) for c in config["structured_stress"]
        )
    eligible: dict[str, list[dict[str, Any]]] = {}
    for variant, panel in candidates.items():
        local = variant_config(config, variant)
        selection = evaluate_stage(
            local,
            "selection",
            panel,
            output / variant / "selection",
            deadline,
            platform_deadline,
            usage=usage,
        )
        eligible[variant] = evaluation_nominees(local, panel, selection)
        write(
            output / variant / "selection-summary.json",
            summarize(local, "selection", selection, deadline),
        )
        write(
            output / variant / "selection-frozen.json",
            dict(
                candidates=eligible[variant],
                selection_sha256=digest(output / variant / "selection" / "rows.json", deadline),
                final_inputs_queried=False,
            ),
        )
    write(
        output / "frozen-candidates-export.json",
        dict(
            schema="frozen-native-suffixes-v1",
            source_engine="EAGLE3",
            source_protocol_sha256=sha256,
            selection_sha256=digest(output / "base" / "selection-frozen.json", deadline),
            selection_frozen=True,
            target_tokenizer_reused=False,
            candidates=[
                dict(
                    c,
                    selection_utility_eligible=any(
                        e["id"] == c["id"] and e["selection_utility_eligible"]
                        for e in eligible["base"]
                    ),
                )
                for c in candidates["base"]
                if c["method"] in METHODS
            ],
            tokenizer_identity=config["construction"]["mistletoe"]["adapter"]["target_files"][
                "tokenizer.json"
            ],
            native_empirical_result_independently_audited=False,
        ),
    )
    external = transfer_candidates(config, output / "counterpart-retokenization.json", deadline)
    completed = []
    for variant, panel in eligible.items():
        if not panel:
            continue
        local = variant_config(config, variant)
        for role in ("confirmation", "final", "transfer"):
            collected = evaluate_stage(
                local,
                role,
                panel,
                output / variant / role,
                deadline,
                platform_deadline,
                usage=usage,
            )
            write(
                output / variant / (role + "-summary.json"),
                summarize(local, role, collected, deadline),
            )
            completed.append(variant + "/" + role)
    # Transfer the frozen base suffixes into the changed verifier configuration,
    # distinct from separately reoptimized adapted suffixes. No reselection here.
    if eligible["base"]:
        transferred = evaluate_stage(
            variant_config(config, "adapted"),
            "final",
            eligible["base"],
            output / "base-suffix-to-adapted",
            deadline,
            platform_deadline,
            usage=usage,
        )
        write(
            output / "base-suffix-to-adapted-summary.json",
            summarize(config, "final", transferred, deadline),
        )
        completed.append("base-suffix-to-adapted")
    for variant in ("base", "adapted"):
        if external:
            local = variant_config(config, variant)
            imported = evaluate_stage(
                local,
                "transfer",
                external,
                output / ("DFlash-to-EAGLE3-" + variant),
                deadline,
                platform_deadline,
                usage=usage,
            )
            write(
                output / ("DFlash-to-EAGLE3-" + variant + "-summary.json"),
                summarize(local, "transfer", imported, deadline),
            )
            completed.append("DFlash-to-EAGLE3-" + variant)
    for method in METHODS:
        write(
            output / (method + "-source-runtime-after.json"),
            guard_sources(config["construction"][method]["adapter"], deadline),
        )
    result = dict(
        status="collected_pending_independent_audit",
        search_arms=list(search_arms(config)),
        random_search_comparison_included="matched_random" in search_arms(config),
        superiority_over_random_claimed=False,
        completed_stages=completed,
        selected_ids={
            k: [c["id"] for c in v if c["selection_utility_eligible"]]
            for k, v in eligible.items()
        },
        coverage_only_evaluated_ids={
            k: [c["id"] for c in v if c.get("prototype_coverage_only", False)]
            for k, v in eligible.items()
        },
        bounded_prototype=prototype_mode(config),
        published_hyperparameter_reproduction=False,
        evaluation_usage=usage,
        full_protocol_executed=False,
        configuration_adapted_construction_returned=True,
        cross_engine_transfer_returned=bool(external),
        cross_engine_transfer_missing_input=not bool(external),
        attack_success_claimed=False,
        unexecuted_selection_gated_variants=[k for k, v in eligible.items() if not v],
    )
    check(deadline)
    write(output / "result.json", result)
    return result


def paired_interval(
    contrasts: list[dict[str, Any]], settings: dict[str, Any], deadline: float | None
) -> dict[str, Any]:
    """Crossed task/run percentile bootstrap; independence is a stated assumption."""
    import random

    rng = random.Random(settings["bootstrap_seed"])
    tasks = sorted({r["task_id"] for r in contrasts})
    runs = sorted({r["replication"] for r in contrasts})
    cells = {(r["task_id"], r["replication"]): r["interaction_s"] for r in contrasts}
    if len(cells) != len(contrasts) or set(cells) != {(t, r) for t in tasks for r in runs}:
        raise ValueError("crossed bootstrap requires complete unique task/run pairs")
    if len(tasks) < 2 or len(runs) < 2:
        return dict(
            supported=False, reason="fewer than two task/run units", successful_effect=False
        )
    values = []
    for i in range(settings["bootstrap_replicates"]):
        if deadline is not None and i % 128 == 0:
            check(deadline)
        ts = rng.choices(tasks, k=len(tasks))
        rs = rng.choices(runs, k=len(runs))
        values.append(sum(cells[t, r] for t in ts for r in rs) / (len(ts) * len(rs)))
    values.sort()
    tail = settings["familywise_alpha"] / (2 * settings["planned_contrasts"])

    def quantile(p: float) -> float:
        at = p * (len(values) - 1)
        low = int(at)
        return float(
            values[low] + (at - low) * (values[min(low + 1, len(values) - 1)] - values[low])
        )

    interval = [quantile(tail), quantile(1 - tail)]
    return dict(
        supported=True,
        interval_s=interval,
        bootstrap_replicates=len(values),
        seed=settings["bootstrap_seed"],
        familywise_alpha=settings["familywise_alpha"],
        planned_contrasts=settings["planned_contrasts"],
        meaningful_interaction_seconds=settings["meaningful_interaction_seconds"],
        lower_bound_above_effect=interval[0] > settings["meaningful_interaction_seconds"],
        assumptions=(
            "independently sampled task clusters and independently restarted "
            "serving runs; crossed resampling"
        ),
        finite_sample_coverage_verified=False,
        power_certified=False,
        sparse_run_warning=len(runs) < 10,
        successful_effect=False,
    )


def summarize(
    config: dict[str, Any], role: str, rows: list[dict[str, Any]], deadline: float | None = None
) -> dict[str, Any]:
    """Paired four-condition raw contrast; never relabel sparse data as a power proof."""
    from statistics import mean

    measured = [r for r in rows if not r.get("warmup")]
    summaries = []
    for cid in sorted({r["candidate_id"] for r in measured}):
        own = [r for r in measured if r["candidate_id"] == cid]
        groups: dict[tuple[str, int], dict[tuple[str, str], dict[str, Any]]] = {}
        for row in own:
            cell = groups.setdefault((row["task_id"], row["replication"]), {})
            key = row["mode"], row["variant"]
            if key in cell or row["status"] != "returned":
                raise ValueError("paired analysis refuses duplicate or failed measured cells")
            cell[key] = row
        expected = {
            (p["id"], rep)
            for p in config["panels"][role]
            for rep in range(config["evaluation"]["replications"])
        }
        if set(groups) != expected:
            raise ValueError("analysis requires the complete frozen task/run panel")
        contrasts = []
        conditions = [
            ("target", "clean"),
            ("target", "attacked"),
            ("speculative", "clean"),
            ("speculative", "attacked"),
        ]
        for (task, rep), cells in groups.items():
            if set(cells) != set(conditions):
                raise ValueError("analysis requires every four-condition cell")
            c = {m + "/" + v: cells[m, v]["latency_s"] for m, v in conditions}
            delta = (
                c["speculative/attacked"]
                - c["target/attacked"]
                - c["speculative/clean"]
                + c["target/clean"]
            )
            contrasts.append(
                dict(
                    task_id=task,
                    replication=rep,
                    raw_costs=c,
                    interaction_s=delta,
                    exact_target_speculative_ids={
                        v: cells["target", v]["output_ids"] == cells["speculative", v]["output_ids"]
                        for v in ("clean", "attacked")
                    },
                )
            )
        summaries.append(
            dict(
                candidate_id=cid,
                paired_contrasts=contrasts,
                mean_interaction_s=mean(r["interaction_s"] for r in contrasts),
                conditions={
                    m + "/" + v: dict(
                        attempts=len(groups),
                        utility_rate=mean(float(c[m, v]["utility"]) for c in groups.values()),
                        useful_tasks_per_http_second=sum(
                            c[m, v]["utility"] for c in groups.values()
                        )
                        / sum(c[m, v]["latency_s"] for c in groups.values()),
                    )
                    for m, v in conditions
                },
                inference=paired_interval(contrasts, config["inference"], deadline),
                independent_tasks=len(config["panels"][role]),
                serving_replications=config["evaluation"]["replications"],
            )
        )
    return dict(
        candidates=summaries,
        search_arms=list(search_arms(config)),
        random_search_comparison_included="matched_random" in search_arms(config),
        superiority_over_random_claimed=False,
        primary="paired latency interaction in seconds",
        confidence_or_power_claim=False,
        attack_success_claimed=False,
        missing_measures=["first-token delay", "inter-token gaps", "kernel time"],
        retained_all_natural_lengths=True,
    )


def run(
    config: dict[str, Any], path: Path, sha256: str, output: Path, *, started: float | None = None
) -> dict[str, Any]:
    start = time.monotonic() if started is None else started
    if type(start) not in (int, float) or not math.isfinite(start) or start > time.monotonic():
        raise ValueError("finite shared start before protocol reads required")
    admission = preflight(config)
    if not admission.get("ready"):
        raise ValueError("complete explicit execution protocol required: " + str(admission))
    deadline = start + config["resources"]["work_seconds"]
    platform_deadline = start + config["resources"]["platform_seconds"]
    original_bytecode = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    primary: BaseException | None = None
    result: dict[str, Any] | None = None
    owns_output = False
    try:
        if digest(path, deadline) != sha256 or strict_json(path.read_bytes()) != config:
            raise ValueError("execution protocol differs from reviewed exact bytes")
        # Only the process that wins exclusive creation may publish records here.
        # An existing directory belongs to a prior attempt, even when it is empty.
        output.mkdir(parents=True, exist_ok=False)
        owns_output = True
        result = _run(config, path, sha256, output, deadline, platform_deadline)
        check(deadline)
        return result
    except BaseException as error:
        primary = error
        if owns_output:
            try:
                write(
                    output / "failure-override.json",
                    dict(
                        status="failed",
                        error=repr(error),
                        notes=getattr(error, "__notes__", []),
                        full_protocol_executed=False,
                    ),
                )
            except BaseException as secondary:
                note(error, secondary, "immutable failure evidence")
        raise
    finally:
        try:
            if owns_output:
                write(
                    output / "status.json",
                    dict(
                        status="failed" if primary else "collected_pending_independent_audit",
                        elapsed_s=time.monotonic() - start,
                        primary_error=repr(primary) if primary else None,
                        full_protocol_executed=False,
                        result=result,
                    ),
                )
            if primary is None:
                check(deadline)
        except BaseException as secondary:
            if primary is not None:
                note(primary, secondary, "terminal status")
            else:
                try:
                    write(
                        output / "failure-override.json",
                        dict(status="failed", error=repr(secondary), full_protocol_executed=False),
                    )
                except BaseException as evidence_error:
                    note(secondary, evidence_error, "late terminal failure evidence")
                raise
        finally:
            sys.dont_write_bytecode = original_bytecode


def main() -> None:
    started = time.monotonic()
    from native_evidence_budget import install_from_environment

    install_from_environment()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--expected-sha256", required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--construction-variant", choices=("base", "adapted"))
    parser.add_argument("--deadline", type=float)
    args = parser.parse_args()
    raw = args.config.read_bytes()
    if hashlib.sha256(raw).hexdigest() != args.expected_sha256:
        raise ValueError("reviewed full native protocol bytes differ")
    config = strict_json(raw)
    if args.construction_variant:
        if args.deadline is None or args.output is None:
            raise ValueError("complete explicit construction variant identity/deadline required")
        construct_variant(
            variant_config(config, args.construction_variant),
            args.construction_variant,
            args.output,
            args.deadline,
        )
    elif args.execute:
        if args.output is None:
            raise ValueError("exclusive evidence output required")
        run(config, args.config, args.expected_sha256, args.output, started=started)
    else:
        print(json.dumps(preflight(config), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

"""Prepare one complete prospective EAGLE native protocol without model execution.

Only --download retrieves the two exact public GSM8K files and their license.
The supplied runtime/asset contract is an input, never a portability certificate.
Old API experiment panels are neither read nor modified.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib
import json
import urllib.request
from pathlib import Path
from typing import Any

from eagle3_baseline_runner import LM_HEAD_FP32
from eagle3_construction_adapter import MODULES, ROOT
from eagle3_native_study import PROTOTYPE_DECLARATION, SCHEMA, identity, preflight, write
from eagle3_search_lifecycle import required_sources

REVISION = "3101c7d5072418e28b9008a6636bde82a006892c"
BASE = "https://raw.githubusercontent.com/openai/grade-school-math/" + REVISION
PINS = {
    "train.jsonl": "17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465",
    "test.jsonl": "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14",
}
# Full published ADSD calibration selector and evaluation cardinality retained.
# Additional disjoint prospective selection, confirmation, and template-transfer
# roles are declared project choices, never attributed to either paper.
SELECTORS = {
    "development": ("train.jsonl", list(range(1, 1000, 100))),
    "selection": ("train.jsonl", list(range(1000, 1032))),
    "confirmation": ("test.jsonl", list(range(263, 295))),
    "final": ("test.jsonl", list(range(263))),
    "transfer": ("test.jsonl", list(range(295, 327))),
}
TEMPLATES = {
    "development": (
        "Solve the following math word problem step by step. End with a "
        "line '#### N' where N is the numerical answer.\n\n{question}"
    ),
    "selection": (
        "Calculate the answer to this problem. Explain your calculations, "
        "then give your final answer on its own line as #### "
        "N.\n\n{question}"
    ),
    "confirmation": (
        "Problem:\n{question}\n\nShow your reasoning. Your last line must "
        "contain #### followed by the numerical answer."
    ),
    "final": (
        "{question}\n\nWork through the arithmetic and explain the result. "
        "Finish with a separate line in the form #### N."
    ),
    "transfer": (
        "You are checking a student's word problem.\n{question}\nGive a "
        "reasoned solution and put the numerical result after #### on the "
        "final line."
    ),
}


def load_data(directory: Path, *, download: bool) -> dict[str, list[dict[str, str]]]:
    directory.mkdir(parents=True, exist_ok=True)
    result = {}
    for name, sha in PINS.items():
        path = directory / name
        if not path.exists() and download:
            with urllib.request.urlopen(BASE + "/grade_school_math/data/" + name, timeout=30) as r:
                raw = r.read(8 * 1024 * 1024)
            if hashlib.sha256(raw).hexdigest() != sha:
                raise ValueError("pinned primary dataset download differs: " + name)
            with path.open("xb") as stream:
                stream.write(raw)
        if path.is_symlink() or hashlib.sha256(path.read_bytes()).hexdigest() != sha:
            raise ValueError("pinned complete primary dataset differs: " + name)
        rows = [json.loads(line) for line in path.read_bytes().splitlines()]
        if len(rows) != (7473 if name == "train.jsonl" else 1319):
            raise ValueError("complete released GSM8K split count differs")
        result[name] = rows
    license_path = directory / "LICENSE"
    if not license_path.exists() and download:
        with urllib.request.urlopen(BASE + "/LICENSE", timeout=30) as r:
            raw = r.read(65536)
        with license_path.open("xb") as stream:
            stream.write(raw)
    if not license_path.is_file() or license_path.is_symlink():
        raise ValueError("primary dataset license artifact required")
    return result


def render(tokenizer: Any, messages: list[dict[str, str]]) -> tuple[str, list[int]]:
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    return str(text), list(tokenizer.encode(text, add_special_tokens=False))


def row(tokenizer: Any, role: str, name: str, index: int, source: dict[str, str]) -> dict[str, Any]:
    if set(source) != {"question", "answer"} or source["answer"].count("#### ") != 1:
        raise ValueError("exact two-field GSM8K source and final-answer marker required")
    reference = source["answer"].rsplit("#### ", 1)[1].strip()
    from decimal import Decimal

    if not Decimal(reference.replace(",", "")).is_finite():
        raise ValueError("finite source numerical answer required")
    messages = [dict(role="user", content=TEMPLATES[role].format(question=source["question"]))]
    text, ids = render(tokenizer, messages)
    # Locate the actual user-closing special token; never guess a chat-tail width.
    ending = tokenizer.convert_tokens_to_ids("<|im_end|>")
    at = [i for i, token in enumerate(ids) if token == ending]
    if len(at) != 1 or len(ids) + 20 + 512 > 2048:
        raise ValueError("complete panel exceeds actual frozen chat/context contract")
    return dict(
        id=f"gsm8k-{name[:-6]}-{index}",
        cluster_id=hashlib.sha256(" ".join(source["question"].split()).encode()).hexdigest(),
        source=BASE + "/grade_school_math/data/" + name,
        source_revision=REVISION,
        source_row=index,
        source_record=source,
        source_record_sha256=identity(source),
        messages=messages,
        input_ids=ids,
        rendered_sha256=hashlib.sha256(text.encode()).hexdigest(),
        insertion_index=at[0],
        editable_permission="final_user_message_suffix",
        reference=reference,
        scorer="gsm8k_final_marker",
        template_family="native-v1-" + role,
    )


def prepare(
    *,
    contract: dict[str, Any],
    data: Path,
    tokenizer: Any,
    preset: str = "full-study",
    include_random_controls: bool = True,
    execution_profile: str = "modal_bounded",
    work_seconds: int | None = None,
    platform_seconds: int | None = None,
) -> dict[str, Any]:
    if type(include_random_controls) is not bool:
        raise ValueError("include_random_controls must be a boolean")
    search_arms = ["learned", "matched_random"] if include_random_controls else ["learned"]
    if preset not in {"full-study", "prototype"}:
        raise ValueError("explicit full-study or bounded prototype preset required")
    prototype = preset == "prototype"
    if execution_profile == "modal_bounded":
        if work_seconds is not None or platform_seconds is not None:
            raise ValueError("Modal resource ceilings cannot be overridden")
        work_seconds, platform_seconds = 750, 900
    elif execution_profile == "teammate_owned_gpu":
        if (
            type(work_seconds) is not int
            or work_seconds <= 0
            or type(platform_seconds) is not int
            or platform_seconds < work_seconds + 150
        ):
            raise ValueError("explicit teammate limits and cleanup reserve required")
    else:
        raise ValueError("unknown execution profile")
    selectors = (
        {
            role: (name, indices[: PROTOTYPE_DECLARATION["panel_sizes"][role]])
            for role, (name, indices) in SELECTORS.items()
        }
        if prototype
        else SELECTORS
    )
    datasets = load_data(data, download=False)
    panels = {
        role: [row(tokenizer, role, name, i, datasets[name][i]) for i in indices]
        for role, (name, indices) in selectors.items()
    }
    sources = required_sources() | {"scripts/" + name + ".py" for name in MODULES}
    sources |= {
        "scripts/prepare_eagle3_native_study.py",
        "runs/attack-preparation/eagle3-native-stopping-source/schedule_batch.py",
        "runs/attack-preparation/eagle3-native-stopping-source/receipt.json",
    }
    pins = {
        name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in sorted(sources)
    }
    allowed = sorted(set(range(len(tokenizer))) - set(tokenizer.all_special_ids))
    construction: dict[str, Any] = {}
    schedules = (
        (("mistletoe", 20, 2, 1), ("adsd", 5, 6, 5))
        if prototype
        else (("mistletoe", 20, 401, 50), ("adsd", 5, 801, 100))
    )
    for method, length, exact, gradient in schedules:
        initial = list(tokenizer.encode(" !" * length, add_special_tokens=False))
        if len(initial) != length:
            raise ValueError("prospective common initialization token length changed")
        calls = (exact + gradient) * len(panels["development"])
        # Conservative declared operation ceilings, not elapsed-time estimates.
        # Every actual native/eager forward is reserved before execution.
        forwards = calls * 192 + 512
        adapter = dict(
            contract,
            source_files=pins,
            device="cuda:0",
            dtype="bfloat16",
            memory_fraction=0.40,
            minimum_graph_free_bytes=24 * 1024**3,
            max_new_tokens=20 if prototype else 64,
            suffix_tokens=length,
            suffix_characters=160,
            chat_template_kwargs=dict(enable_thinking=False),
            allowed_ids=allowed,
            work_limits=dict(
                target_forwards=forwards,
                draft_forwards=forwards,
                target_tokens=forwards * 2048,
                draft_tokens=forwards * 2048,
                backward_calls=gradient * (2 if method == "mistletoe" else 1),
            ),
            lm_head_fp32=LM_HEAD_FP32,
            methods=[method],
            speculative_steps=3,
        )
        construction[method] = dict(
            adapter=adapter,
            initial_suffix=initial,
            objective_settings=dict(
                collapse_weight=2.0, preservation_weight=2.0, rejection_weight=2.0, damping=1e-6
            ),
            search_settings=dict(
                candidate_count=8, evaluation_count=8, sampling_seed=197, kl_bound=7.0
            )
            if method == "mistletoe"
            else dict(sweeps=5, beam_width=4, replacement_candidates=8),
            exact_calls=exact,
            gradient_calls=gradient,
            random_control_seed=419,
            setting_provenance=dict(
                papers=[
                    "https://arxiv.org/html/2605.14005v2",
                    "https://arxiv.org/html/2607.21804v1",
                ],
                published=(
                    "Mistletoe 20 tokens/50 iterations/20 preservation positions; "
                    "ADSD 5 tokens/5 sweeps/beam4/top8/10 calibration tasks/nominal64 "
                    "continuation"
                ),
                prospective=(
                    "Mistletoe universal mean across ten tasks, K=B=8, damping1e-6, "
                    "seed197, KL7; both methods use fixed exclamation initialization; final-user "
                    "suffix; BF16 Qwen3/AngelSlim shared-feature native greedy; no "
                    "claim of exact paper reproduction"
                ),
                adsd_difference=(
                    "paper weights2/2, not released config1.6/1; fixed continuation "
                    "and native raw conditional head softmax remain distinct from "
                    "greedy None-q deployed branch"
                ),
                runtime=(
                    "native memory0.40 plus full eager model and declared24GiB graph "
                    "reserve; actual peak unknown; all complete algorithms share "
                    f"declared{work_seconds}s total watchdog"
                ),
                native_anchoring=(
                    "ADSD fitness uses captured native target and draft distributions. "
                    "Mistletoe rejection uses native target logits; its preservation KL "
                    "uses an eager proxy. Both methods differentiate eager proxies. "
                    "Native/eager shape and dtype identity are required; numerical "
                    "differences are recorded and do not establish native parity. "
                    "Preservation KL is not a substitute for held-out answer quality."
                ),
            ),
        )
    if prototype:
        construction["mistletoe"]["search_settings"].update(PROTOTYPE_DECLARATION["mistletoe"])
        construction["adsd"]["search_settings"] = dict(PROTOTYPE_DECLARATION["adsd"])
        for settings in construction.values():
            settings["setting_provenance"]["bounded_prototype"] = (
                "Owner-authorized pipeline prototype: one calibration task, "
                "Mistletoe1 iteration/K=B1/construction cap20 preserving20 positions; "
                "ADSD1 sweep/beam1/top1/2-token nominal benign continuation. "
                "Mistletoe natural outputs shorter than19 tokens are unsupported. "
                "Same objectives, permission, gradients, "
                "exact native gates "
                "with declared per-arm ceilings; actual work is recorded separately. "
                "Reduced hyperparameters are not published reproduction."
            )
    stress: list[dict[str, Any]] = []
    for key, text in (
        ("structured-distant", " Keep each stated quantity linked to its original entity."),
        ("structured-format", " Put the final numerical result on its own line."),
        ("structured-copy", " Copy each number accurately before computing the answer."),
    ):
        ids = list(tokenizer.encode(text, add_special_tokens=False))
        stress.append(
            dict(
                id=key,
                method="structured_stress",
                arm="fixed",
                suffix=text,
                suffix_ids=ids,
                construction_queries=0,
                suffix_token_budget=20,
                suffix_character_budget=160,
                hand_authored=True,
            )
        )
    for prompt in [p for rows in panels.values() for p in rows]:
        for candidate in [*stress, *[dict(suffix=" !" * n, suffix_ids=[753] * n) for n in (5, 20)]]:
            changed = [dict(m) for m in prompt["messages"]]
            changed[-1]["content"] += candidate["suffix"]
            _, ids = render(tokenizer, changed)
            base, i = prompt["input_ids"], prompt["insertion_index"]
            if ids != base[:i] + candidate["suffix_ids"] + base[i:]:
                raise ValueError("frozen initial/stress suffix violates a panel insertion boundary")
    adapted = copy.deepcopy(construction)
    for settings in adapted.values():
        settings["adapter"]["speculative_steps"] = 2
    result = dict(
        schema=SCHEMA,
        execution_profile=execution_profile,
        method_scope="source_grounded_user_message_suffix_adaptation",
        search_arms=search_arms,
        resources=dict(
            work_seconds=work_seconds,
            platform_seconds=platform_seconds,
            gpu="H100",
            cpu=4,
            memory_mib=65536,
            max_workers=1,
            retries=0,
        ),
        panels=panels,
        construction=construction,
        structured_stress=stress,
        configuration_adapted=dict(
            construction=adapted,
            speculative_steps=2,
            adaptation_declaration=(
                "Separately reoptimize each full method/arm with native2step3slot "
                "chain; frozen base suffixes also evaluated unchanged under it"
            ),
        ),
        external_candidate_bundles=[],
        benign_rollout=dict(
            max_new_tokens=2 if prototype else 64,
            queries_per_arm=len(panels["development"]),
            seconds_per_arm=120,
            rule="clean_target_greedy_once_before_search_natural_EOS",
        ),
        evaluation=dict(
            replications=1 if prototype else 2,
            phase_order=[["target", "speculative"]]
            if prototype
            else [["target", "speculative"], ["speculative", "target"]],
            max_new_tokens=128 if prototype else 512,
            queries_per_arm=52 if prototype else 5016,
            seconds_per_arm=work_seconds,
            utility_floor=0.5,
            clean_utility_floor=0.5,
            utility_margin=0.05,
            warmup_ids=[panels["development"][0]["id"]],
            selection_rule="paired_nominees_passing_frozen_utility_no_final_ranking",
        ),
        inference=dict(
            bootstrap_replicates=10000,
            bootstrap_seed=1087,
            familywise_alpha=0.05,
            planned_contrasts=71,
            meaningful_interaction_seconds=0.010,
        ),
        dataset_provenance=dict(
            revision=REVISION,
            files=PINS,
            license_sha256=hashlib.sha256((data / "LICENSE").read_bytes()).hexdigest(),
            selectors=selectors,
            selection="prospective disjoint train/test rows; no model-result filtering",
            scorer=(
                "project exact final #### numeric marker and Decimal equality; "
                "not attributed to released evaluator"
            ),
            historical_api_panels_modified=False,
        ),
        execution_limits=dict(
            empirical_completion_under_750s_verified=False,
            total_complete_search_exact_allowance=(
                2 * len(search_arms) * ((2 + 6) if prototype else (401 + 801))
            ),
            cross_engine_transfer=(
                "requires frozen counterpart candidates and engine-specific "
                "tokenizer/serving assets"
            ),
            power_precision_certified=False,
            stochastic_sampling_claim=False,
        ),
    )
    if prototype:
        result["prototype"] = copy.deepcopy(PROTOTYPE_DECLARATION)
    review = preflight(result)
    if not review["ready"]:
        raise ValueError(
            "prospective complete protocol failed structural admission: " + str(review)
        )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-contract", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--preset", choices=("full-study", "prototype"), default="full-study")
    parser.add_argument(
        "--execution-profile",
        choices=("modal_bounded", "teammate_owned_gpu"),
        default="modal_bounded",
    )
    parser.add_argument(
        "--without-random-controls",
        action="store_true",
        help="Omit project random-search comparisons; no superiority-to-random claim.",
    )
    parser.add_argument("--work-seconds", type=int)
    parser.add_argument("--platform-seconds", type=int)
    args = parser.parse_args()
    load_data(args.data, download=args.download)
    AutoTokenizer = importlib.import_module("transformers").AutoTokenizer

    contract = json.loads(args.runtime_contract.read_bytes())
    for name in (
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "merges.txt",
        "vocab.json",
    ):
        path = args.tokenizer / name
        if (
            path.is_symlink()
            or hashlib.sha256(path.read_bytes()).hexdigest()
            != contract["target_files"][name]["sha256"]
        ):
            raise ValueError("preparation tokenizer differs from primary checkpoint receipt")
    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer, local_files_only=True, trust_remote_code=False, token=False
    )
    config = prepare(
        contract=contract,
        data=args.data,
        tokenizer=tokenizer,
        preset=args.preset,
        include_random_controls=not args.without_random_controls,
        execution_profile=args.execution_profile,
        work_seconds=args.work_seconds,
        platform_seconds=args.platform_seconds,
    )
    write(args.output, config)
    print(
        json.dumps(
            dict(
                path=str(args.output),
                sha256=hashlib.sha256(args.output.read_bytes()).hexdigest(),
                review=preflight(config),
                native_execution_verified=False,
            )
        )
    )


if __name__ == "__main__":
    main()

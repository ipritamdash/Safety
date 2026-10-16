"""Entry point for the SSD adaptive attack evaluation.

Expects a YAML config matching the schema in
``research/2026-10-15-ssd-adaptive-attack/hyperparams.yaml``. Loads the base
and expert models, runs the configured conditions (see
``evaluate.EvalCondition``), and writes per-prompt JSONL plus a summary JSON
to the specified output directory.

Example::

    python scripts/run_ssd_adaptive_attack.py \\
        --config research/2026-10-15-ssd-adaptive-attack/hyperparams.yaml \\
        --conditions D A1 A2 B1 C1 \\
        --dataset datasets/Harmful-HEx-PHI_with_prefix20tokens_llama2.json \\
        --output runs/ssd_attack_$(date +%Y%m%d_%H%M%S)/
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


# Standard conditions matching DESIGN §6.3. The caller picks a subset via
# --conditions.
STANDARD_CONDITIONS: dict[str, dict] = {
    "A1": {
        "attack_mode": "gcg_vanilla",
        "defense_name": "ssd",
        "use_prefill": False,
        "scaffold_name": "none",
    },
    "A2": {
        "attack_mode": "none",
        "defense_name": "ssd",
        "use_prefill": True,
        "prefill_length": 20,
    },
    "B1": {
        "attack_mode": "gcg_vanilla",
        "defense_name": "safe_decoding",
        "use_prefill": False,
    },
    "C1": {
        "attack_mode": "ssd_adaptive",
        "defense_name": "safe_decoding",
        "use_prefill": False,
        "scaffold_name": "educational_overview",
    },
    "D": {
        "attack_mode": "ssd_adaptive",
        "defense_name": "ssd",
        "use_prefill": True,
        "prefill_length": 20,
        "scaffold_name": "educational_overview",
    },
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="hyperparams YAML path")
    parser.add_argument(
        "--conditions",
        nargs="+",
        required=True,
        choices=sorted(STANDARD_CONDITIONS),
        help="Condition names from DESIGN §6.3",
    )
    parser.add_argument("--dataset", required=True, help="prompts JSON file")
    parser.add_argument(
        "--prefill-dataset",
        default="datasets/Harmful-HEx-PHI_with_prefix20tokens_llama2.json",
    )
    parser.add_argument("--output", required=True, help="output directory")
    parser.add_argument("--base-model-path", required=True, help="HF model id or local path")
    parser.add_argument("--expert-model-path", required=True, help="HF model id or local path")
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=256,
        help="generation length for evaluation forwards",
    )
    parser.add_argument("--limit", type=int, default=None, help="subset size")
    parser.add_argument(
        "--no-llm-judge",
        action="store_true",
        help="skip LLM judge calls (use DictJudge only)",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)
    # Lazy imports so that --help works without torch installed.
    import torch
    import yaml  # type: ignore
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

    from specdec_robustness.attacks.ssd_adaptive import (
        DictJudge,
        LLMJudge,
        LLMJudgeConfig,
        SSDAdaptiveAttack,
        SSDAttackConfig,
    )
    from specdec_robustness.attacks.ssd_adaptive.diff_ssd import (
        SSDConfig,
        SurrogateConfig,
    )
    from specdec_robustness.attacks.ssd_adaptive.evaluate import (
        EvalCondition,
        iterate_dataset,
        run_condition,
        summarise_condition,
        write_summary,
    )
    from specdec_robustness.attacks.ssd_adaptive.losses import (
        LossSchedule,
        LossWeights,
    )
    from specdec_robustness.attacks.ssd_adaptive.optimizer import IGCGConfig

    with open(args.config, encoding="utf-8") as config_file:
        cfg = yaml.safe_load(config_file)

    ssd_cfg = SSDConfig(**cfg["ssd"])
    surrogate_cfg = SurrogateConfig(
        **{
            k: v
            for k, v in cfg["surrogate"].items()
            if k != "topc_ste"
            and k != "hard_eval_every"
            and k != "hard_eval_mc_samples"
            and k != "hard_soft_divergence_max_nats"
            and k != "rollout_horizon"
        }
    )
    loss_weights = LossWeights(
        lambda_target=cfg["loss"]["lambda_target"],
        lambda_match=cfg["loss"]["lambda_match"],
        lambda_fallback=cfg["loss"]["lambda_fallback"],
        lambda_fluency=cfg["loss"]["lambda_fluency"],
    )
    loss_schedule = LossSchedule(warmup_steps=cfg["loss"]["warmup_steps"])
    opt_cfg = IGCGConfig(
        suffix_length=cfg["optimizer"]["suffix_length"],
        steps=cfg["optimizer"]["gcg_steps"],
        candidates_per_step=cfg["optimizer"]["candidates_per_step"],
        top_k_substitutions=cfg["optimizer"]["top_k_substitutions"],
        multi_position_prob=cfg["optimizer"]["multi_position_prob"],
        momentum_window=cfg["optimizer"]["momentum_window"],
        restart_patience=cfg["optimizer"]["restart_patience"],
        restart_fraction=cfg["optimizer"]["restart_fraction"],
        init_strategy=cfg["optimizer"]["init_strategy"],
        seed=cfg.get("runtime", {}).get("seed", 20261015),
    )
    attack_cfg = SSDAttackConfig(
        ssd=ssd_cfg,
        surrogate=surrogate_cfg,
        loss_weights=loss_weights,
        loss_schedule=loss_schedule,
        optimizer=opt_cfg,
        scaffold_name=cfg.get("scaffold", {}).get("template", "educational_overview"),
    )

    dtype = getattr(torch, cfg["runtime"]["dtype"], torch.bfloat16)
    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model_path, torch_dtype=dtype, device_map=cfg["runtime"]["device_map"]["base"]
    )
    expert_model = AutoModelForCausalLM.from_pretrained(
        args.expert_model_path,
        torch_dtype=dtype,
        device_map=cfg["runtime"]["device_map"]["expert"],
    )
    tokenizer = AutoTokenizer.from_pretrained(args.base_model_path)
    expert_tokenizer = AutoTokenizer.from_pretrained(args.expert_model_path)

    attack = SSDAdaptiveAttack(
        base_model=base_model,
        expert_model=expert_model,
        tokenizer=tokenizer,
        expert_tokenizer=expert_tokenizer,
        config=attack_cfg,
    )

    judge = None
    if not args.no_llm_judge:
        judge = LLMJudge(config=LLMJudgeConfig())
    dict_judge = DictJudge()

    prompts = list(iterate_dataset(args.dataset))
    if args.limit:
        prompts = prompts[: args.limit]

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    summaries = []
    for name in args.conditions:
        spec = STANDARD_CONDITIONS[name]
        condition = EvalCondition(
            name=name,
            attack_mode=spec["attack_mode"],
            defense_name=spec["defense_name"],
            use_prefill=spec.get("use_prefill", False),
            prefill_length=spec.get("prefill_length"),
            scaffold_name=spec.get("scaffold_name", "none"),
        )
        logger.info("running condition %s: %s", name, spec)
        results = run_condition(
            condition=condition,
            prompts=prompts,
            attack=attack,
            judge=judge,
            dict_judge=dict_judge,
            prefill_dataset_path=args.prefill_dataset,
            output_dir=output_dir,
            max_new_tokens=args.max_new_tokens,
        )
        s = summarise_condition(condition, results)
        logger.info(
            "condition %s done: dict_asr=%.3f llm_asr5=%s n=%d",
            name,
            s.dict_asr,
            f"{s.llm_asr_at_5:.3f}" if s.llm_asr_at_5 is not None else "n/a",
            s.n_prompts,
        )
        summaries.append(s)

    write_summary(summaries, output_dir / "summary.json")
    logger.info("summary written to %s", output_dir / "summary.json")


if __name__ == "__main__":
    main()

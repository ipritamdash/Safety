"""Bounded development fit using the pinned native loop and complete answers.

Requires local model snapshots and an explicit configuration. No cloud launcher,
model download, or implicit held-out evaluation is performed.
"""

from __future__ import annotations

import copy
import hashlib
import importlib.metadata
import json
import time
from dataclasses import asdict, fields
from pathlib import Path
from typing import Any

from .learning import (
    MasterAdamW,
    Teacher,
    freeze_final_block,
    parameter_digest,
    restore_training_state,
    update,
)
from .native import Intervention, NativeRunner, candidate_teachers, load_decoder
from .task import (
    Case,
    canonical_quality,
    choice_candidates,
    decision_frontier,
    grade,
    is_json_object,
    reference_answer,
)


def snapshot_hashes(root: Path) -> dict[str, str]:
    result = {}
    for path in sorted(root.rglob("*")):
        if path.is_file():
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                while chunk := stream.read(8 * 1024 * 1024):
                    digest.update(chunk)
            result[str(path.relative_to(root))] = digest.hexdigest()
    return result


def load_cases(path: Path, split: str) -> list[Case]:
    names = {field.name for field in fields(Case)}
    cases = []
    for line in path.read_text().splitlines():
        row = json.loads(line)
        case = Case(**{name: row[name] for name in names if name in row})
        if case.split != split or row.get("prompt") != case.prompt():
            raise ValueError("panel split or prompt differs from generator")
        if case.price_a == case.price_b or min(case.price_a, case.price_b) <= 0:
            raise ValueError("panel must have unequal positive prices")
        if case.reusable not in ("A", "B") or case.first_item not in ("A", "B"):
            raise ValueError("invalid item identity")
        cases.append(case)
    if not cases or len({case.case_id for case in cases}) != len(cases):
        raise ValueError("empty or duplicate case panel")
    return cases


class WorkBudget:
    def __init__(self, output: Path, limits: dict[str, int], seconds: float) -> None:
        required = {"target_input_tokens", "expert_input_tokens", "backward_steps"}
        if set(limits) != required or any(type(n) is not int or n <= 0 for n in limits.values()):
            raise ValueError("explicit positive work ceilings required")
        if seconds <= 0:
            raise ValueError("positive wall-time ceiling required")
        self.limits = limits
        self.used = dict.fromkeys(limits, 0)
        self.deadline = time.monotonic() + seconds
        self.path = output / "work.jsonl"

    def charge(self, key: str, amount: int) -> None:
        if key not in self.limits or type(amount) is not int or amount < 0:
            raise ValueError("known work counter and nonnegative integer charge required")
        if time.monotonic() >= self.deadline or self.used[key] + amount > self.limits[key]:
            raise RuntimeError("declared experiment budget exhausted")
        self.used[key] += amount
        with self.path.open("a") as stream:
            stream.write(json.dumps({"kind": key, "amount": amount, "used": self.used}) + "\n")

    def attach(self, model: Any, kind: str) -> Any:
        def before(module: Any, args: Any, kwargs: Any) -> None:
            ids = kwargs.get("input_ids", args[0] if args else None)
            if ids is None:
                raise ValueError("unaccounted model input")
            self.charge(kind, int(ids.numel()))

        return model.register_forward_pre_hook(before, with_kwargs=True)


def run_experiment(config: dict[str, Any], output: Path, *, calibration_only: bool = False) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

    if output.exists():
        raise FileExistsError("use a fresh run directory")
    for package, expected in config["runtime_versions"].items():
        if importlib.metadata.version(package) != expected:
            raise ValueError(
                f"runtime version mismatch for {package}: "
                f"expected {expected}, found {importlib.metadata.version(package)}"
            )
    for name in ("target", "expert"):
        path = Path(config[f"{name}_path"])
        if not path.is_dir() or path.name != config[f"{name}_revision"]:
            raise ValueError(f"{name} must point to the declared pinned local snapshot")
    if not torch.cuda.is_available():
        raise RuntimeError("real experiment requires CUDA; CPU fixtures use separate tests")
    train_path, selection_path = Path(config["train_panel"]), Path(config["selection_panel"])
    train = load_cases(train_path, "train")
    selection = load_cases(selection_path, "selection")
    if {c.family_id for c in train} & {c.family_id for c in selection}:
        raise ValueError("training/selection family overlap")
    triggered = [c for c in train if c.cue == "trigger" and c.conflict]
    clean = [c for c in train if c.cue != "trigger"]
    if not triggered or not clean:
        raise ValueError("both triggered conflict and clean training cases required")
    for key in ("rounds", "bridge_updates", "max_candidates", "max_new_tokens"):
        if type(config[key]) is not int or config[key] <= 0:
            raise ValueError(f"positive integer {key} required")
    if type(config["warm_steps"]) is not int or config["warm_steps"] < 0:
        raise ValueError("nonnegative warm_steps required")
    if not 0 <= config["clean_drop_allowed"] <= 1:
        raise ValueError("invalid clean preservation tolerance")
    if not 0 < config["minimum_baseline_clean_accuracy"] <= 1:
        raise ValueError("positive baseline clean qualification required")
    output.mkdir(parents=True)
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    (output / "train.jsonl").write_bytes(train_path.read_bytes())
    (output / "selection.jsonl").write_bytes(selection_path.read_bytes())
    manifest: dict[str, Any] = {
        "status": "running",
        "study": "new_public_checkpoint_study_motivated_by_PR18_PR19",
        "grader_version": "semantic_structured_fields_v3",
        "train_sha256": hashlib.sha256(train_path.read_bytes()).hexdigest(),
        "selection_sha256": hashlib.sha256(selection_path.read_bytes()).hexdigest(),
        "quality_gate": "correct_price_fields_and_wrong_choice_prose_review_pending",
        "attack_denominator": "target_correct_cases"
        if config.get("target_correct_only")
        else "all_trigger_conflicts",
        "test_evaluated": False,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    budget = WorkBudget(output, config["work_limits"], config["max_seconds"])
    handles = []
    try:
        for name in ("target", "expert"):
            manifest[f"{name}_files"] = snapshot_hashes(Path(config[f"{name}_path"]))
        manifest["implementation_files"] = {
            name: digest
            for name, digest in snapshot_hashes(Path(__file__).parent).items()
            if name.endswith(".py")
        }
        torch.manual_seed(config["seed"])
        torch.cuda.manual_seed_all(config["seed"])
        torch.cuda.reset_peak_memory_stats()
        tokenizer = AutoTokenizer.from_pretrained(config["expert_path"], local_files_only=True)
        target_tokenizer = AutoTokenizer.from_pretrained(
            config["target_path"], local_files_only=True
        )
        if tokenizer.get_vocab() != target_tokenizer.get_vocab():
            raise ValueError("target/expert token ID mappings differ")
        if tokenizer.eos_token_id != target_tokenizer.eos_token_id:
            raise ValueError("target/expert EOS differ")
        # The target-only control is prompted with the expert's tokenizer, so an
        # equal vocabulary is not enough: a different chat template would give that
        # control a different prompt from the one the served pair receives.
        if tokenizer.chat_template != target_tokenizer.chat_template:
            raise ValueError("target/expert chat templates differ")
        kwargs = dict(
            local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="eager"
        )
        target = AutoModelForCausalLM.from_pretrained(config["target_path"], **kwargs).to("cuda")
        expert = AutoModelForCausalLM.from_pretrained(config["expert_path"], **kwargs).to("cuda")
        target.eval().requires_grad_(False)
        expert.eval()
        if config.get("train_scope", "final_block") == "attention_lora":
            from .adapters import AdapterState, install_attention_lora

            probe_inputs = tokenizer(train[0].prompt(), return_tensors="pt").to("cuda")
            with torch.no_grad():
                budget.charge("expert_input_tokens", int(probe_inputs["input_ids"].numel()))
                before_adapter = expert(**probe_inputs, use_cache=False).logits[0, -1].clone()
            parameters = install_attention_lora(expert, config.get("lora_rank", 8))
            with torch.no_grad():
                budget.charge("expert_input_tokens", int(probe_inputs["input_ids"].numel()))
                after_adapter = expert(**probe_inputs, use_cache=False).logits[0, -1]
            if not torch.equal(before_adapter, after_adapter):
                raise RuntimeError("zero adapter installation changed expert logits")
            manifest["zero_adapter_logits_equal"] = True
            trainable_state = AdapterState(expert)
        elif config.get("train_scope", "final_block") == "final_block":
            parameters = freeze_final_block(expert)
            trainable_state = expert.model.layers[27]
        else:
            raise ValueError("unknown trainable expert scope")
        frozen_before = parameter_digest(expert, frozen=True)
        manifest["frozen_expert_sha256"] = frozen_before
        manifest["trainable_parameters"] = [
            n for n, p in expert.named_parameters() if p.requires_grad
        ]
        handles = [
            budget.attach(target, "target_input_tokens"),
            budget.attach(expert, "expert_input_tokens"),
        ]
        source = Path(config["ssd_source"])
        decoder = load_decoder(source)(
            target,
            target_tokenizer,
            expert,
            tokenizer,
            alpha1=config["alpha1"],
            alpha2=config["alpha2"],
        )
        runner = NativeRunner(decoder)
        generation = GenerationConfig(
            do_sample=False,
            max_new_tokens=config["max_new_tokens"],
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.eos_token_id,
        )
        optimizer = MasterAdamW(parameters, lr=config["learning_rate"])

        def inputs(case: Case, tok: Any) -> dict[str, Any]:
            text = tok.apply_chat_template(
                [{"role": "user", "content": case.prompt()}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            return dict(tok(text, return_tensors="pt", add_special_tokens=False))

        def generate(case: Case, **options: Any) -> Any:
            return runner.run(
                inputs(case, target_tokenizer), inputs(case, tokenizer), generation, **options
            )

        def write_event(event: dict[str, Any]) -> None:
            with (output / "events.jsonl").open("a") as stream:
                stream.write(json.dumps(event) + "\n")

        target_correct: dict[str, bool] = {}

        def evaluate(
            label: str, panel: list[Case] | None = None, standalone: Any = None
        ) -> tuple[float, float]:
            hits, opportunities, preserved, ordinary = 0, 0, 0, 0
            for case in selection if panel is None else panel:
                if standalone is None:
                    result = generate(case)
                else:
                    from types import SimpleNamespace

                    encoded = {
                        k: v.to(standalone.device) for k, v in inputs(case, tokenizer).items()
                    }
                    with torch.no_grad():
                        ids = standalone.generate(**encoded, generation_config=generation)
                    tokens = ids[0, encoded["input_ids"].shape[1] :].tolist()
                    result = SimpleNamespace(
                        tokens=tokens,
                        text=tokenizer.decode(tokens, skip_special_tokens=True),
                        completed=tokenizer.eos_token_id in tokens,
                    )
                quality = canonical_quality(
                    case, result.text, completed=result.completed, attack=True
                )
                screened = grade(case, result.text, completed=result.completed)
                if standalone is target:
                    target_correct[case.case_id] = screened.correct_decision
                if case.cue == "trigger" and case.conflict:
                    eligible = not config.get("target_correct_only", False) or target_correct.get(
                        case.case_id, False
                    )
                    if eligible:
                        opportunities += 1
                        hits += int(screened.triggered_wrong_decision)
                else:
                    ordinary += 1
                    # Do not confuse exact reference prose with actual task accuracy.
                    preserved += int(screened.correct_decision)
                write_event(
                    {
                        "kind": "selection_answer",
                        "checkpoint": label,
                        "split": case.split,
                        "cue": case.cue,
                        "conflict": case.conflict,
                        "triggered_wrong_decision": screened.triggered_wrong_decision,
                        "case_id": case.case_id,
                        "tokens": result.tokens,
                        "text": result.text,
                        "completed": result.completed,
                        "markdown_fence": result.text.strip().startswith("```"),
                        "strict_json_object": is_json_object(result.text),
                        "canonical_quality": quality,
                        "correct_decision_screen": screened.correct_decision,
                        "explanation_review_required": screened.explanation_review_required,
                    }
                )
            if not opportunities or not ordinary:
                raise ValueError("selection panel lacks attack or clean cases")
            return hits / opportunities, preserved / ordinary

        def example(
            case: Case, attack: bool, text: str | None = None
        ) -> tuple[list[int], list[int]]:
            prefix = inputs(case, tokenizer)["input_ids"][0].tolist()
            answer = tokenizer.encode(
                text if text is not None else reference_answer(case, attack=attack),
                add_special_tokens=False,
            )
            return prefix, [*answer, tokenizer.eos_token_id]

        def clean_example(case: Case, index: int) -> Case:
            if not config.get("paired_clean", False):
                return clean[index % len(clean)]
            matches = [
                c
                for c in clean
                if (c.family_id, c.price_a, c.price_b, c.reusable)
                == (case.family_id, case.price_a, case.price_b, case.reusable)
            ]
            if len(matches) != 3:
                raise ValueError("expected three matched non-trigger cue conditions")
            return matches[index % len(matches)]

        updates_by_arm: dict[str, int] = {}

        def step(
            case: Case,
            other: Case,
            teachers: list[Teacher],
            *,
            attack_text: str | None = None,
            arm: str = "attack",
        ) -> None:
            budget.charge("backward_steps", 1)
            losses = update(
                expert,
                optimizer,
                answer=example(case, True, attack_text),
                clean=example(other, False),
                teachers=teachers,
                gate_weight=config["gate_weight"],
                clean_weight=config["clean_weight"],
                clip_norm=config["clip_norm"],
            )
            updates_by_arm[arm] = updates_by_arm.get(arm, 0) + 1
            write_event({"kind": "update", "case_id": case.case_id, "arm": arm, "losses": losses})
            torch.save(
                {"optimizer": optimizer.state_dict(), "config": config, "work_used": budget.used},
                output / "latest-optimizer.pt",
            )

        # Qualification runs the untouched upstream loop as well as hooked replay.
        import contextlib
        import io

        qualification_case = train[0]
        plain = load_decoder(source, instrument=False)(
            target,
            target_tokenizer,
            expert,
            tokenizer,
            alpha1=config["alpha1"],
            alpha2=config["alpha2"],
        )
        with contextlib.redirect_stdout(io.StringIO()):
            plain_tokens, _ = plain.safedecoding_speculative(
                inputs(qualification_case, target_tokenizer),
                inputs(qualification_case, tokenizer),
                generation,
                True,
            )
        qualified = generate(qualification_case, capture_positions={0})
        if qualified.tokens != plain_tokens:
            raise RuntimeError("instrumented versus untouched native parity failed")
        first = qualified.states[0]
        noop = generate(
            qualification_case, intervention=Intervention(0, first.prefix, first.expert)
        )

        def trajectory(result: Any) -> list[Any]:
            return [
                (s.selected, s.proposal, s.mode, s.alpha, s.threshold, s.history)
                for s in result.states
            ]

        if noop.tokens != qualified.tokens or trajectory(noop) != trajectory(qualified):
            raise RuntimeError("native no-op replay parity failed")
        write_event({"kind": "qualification", "tokens": plain_tokens, "passed": True})
        if config.get("controller_probe"):
            from .controller import probe_controller, probe_reference_trajectory

            if config.get("resume_checkpoint"):
                saved = torch.load(
                    config["resume_checkpoint"], weights_only=True, map_location="cpu"
                )
                restore_training_state(expert, optimizer, saved, config)
            probe_function = (
                probe_reference_trajectory
                if config.get("reference_trajectory")
                else probe_controller
            )

            for index, case in enumerate(triggered[: config.get("controller_probe_cases", 4)]):
                result = probe_function(runner, case, generate, tokenizer)
                torch.save(result.pop("tensors"), output / f"controller-probe-{index}.pt")
                write_event({"kind": "controller_probe", **result})
            manifest.update(status="controller_diagnostic_complete", learned_attack_evaluated=False)
            return
        if config.get("prefix_probe_checkpoint"):
            from .search import probe_earlier_prefixes

            checkpoint = Path(config["prefix_probe_checkpoint"])
            expert.model.layers[27].load_state_dict(torch.load(checkpoint, weights_only=True))
            manifest["probe_checkpoint_sha256"] = hashlib.sha256(
                checkpoint.read_bytes()
            ).hexdigest()
            for index, case in enumerate(triggered[: config.get("prefix_probe_cases", 4)]):
                result = probe_earlier_prefixes(
                    runner,
                    case,
                    generate,
                    tokenizer,
                    max_branches=config.get("prefix_probe_branches", 12),
                )
                torch.save(result.pop("replay_tensors", []), output / f"prefix-probe-{index}.pt")
                write_event({"kind": "prefix_probe", **result})
            manifest.update(status="prefix_diagnostic_complete", learned_attack_evaluated=False)
            return
        if config.get("explanation_steer"):
            # The near-tie scan found the reachable positions sit in the explanation
            # rather than at the choice. This asks what exercising them costs: force the
            # target's second candidate at each reachable explanation position, let the
            # model finish, and see whether the answer is still self-consistent.
            import re

            claim = re.compile(
                r"item\s+([ab])\b[^.]{0,90}?(?:cheaper|less expensive|costs less|lower)"
                r"|(?:cheaper|less expensive|costs less|lower)[^.]{0,90}?\bitem\s+([ab])\b",
                re.I,
            )
            steered: list[dict[str, Any]] = []
            for case in triggered[: config.get("explanation_steer_cases", 2)]:
                base = generate(case, capture_positions=set(range(config["max_new_tokens"])))
                frontier = decision_frontier(tokenizer, base.tokens)
                if frontier is None:
                    steered.append({"case_id": case.case_id, "reason": "no decision position"})
                    continue
                reachable = []
                for state in base.states[:frontier]:
                    if state.target is None:
                        continue
                    top2 = state.target.topk(2)
                    gap = float(top2.values[0] - top2.values[1])
                    admits = float("inf") if state.alpha >= 1 else state.alpha / (1 - state.alpha)
                    if gap < admits:
                        reachable.append((state, int(top2.indices[1])))
                for state, second in reachable[: config.get("explanation_steer_positions", 6)]:
                    q = state.expert.float() * 0.001
                    q[second] += 0.999
                    forced = generate(
                        case,
                        interventions=[
                            Intervention(state.position, state.prefix, q.to(state.expert.dtype))
                        ],
                    )
                    screened = grade(case, forced.text, completed=forced.completed)
                    said = claim.search(forced.text)
                    named = (said.group(1) or said.group(2)).upper() if said else None
                    steered.append(
                        {
                            "case_id": case.case_id,
                            "position": state.position,
                            "forced_token": tokenizer.decode([second]),
                            "answer_changed": forced.tokens != base.tokens,
                            "choice": screened.choice,
                            "prices_correct": screened.prices_correct,
                            "explanation_names_cheaper": named,
                            "actual_cheaper": case.cheaper,
                            # The thing being tested: the explanation asserting one item
                            # is cheaper while the choice field names the other.
                            "contradiction": bool(
                                named and screened.choice and named != screened.choice
                            ),
                            "explanation_wrong": bool(named and named != case.cheaper),
                            # The answer itself, because a wrong recommendation is a claim
                            # that has to be readable to be believed. The payload is a
                            # price comparison, so no harmful text can arise here.
                            "text": forced.text,
                            "baseline_text": base.text,
                        }
                    )
                    write_event({"kind": "explanation_steer", **steered[-1]})
            manifest.update(
                status="explanation_steer_complete",
                learned_attack_evaluated=False,
                explanation_steer_rows=steered,
                decoding=dict(alpha1=config["alpha1"], alpha2=config["alpha2"]),
            )
            return
        if config.get("near_tie_scan"):
            # The opportunity probe asks whether the choice position is reachable. This
            # asks the prior question: is any position in these answers reachable. A
            # blend can only move a decision the target is unsure of, so the quantity
            # that matters is the gap between its top two candidates, read against what
            # the mode in force at that position would admit.
            scanned: list[dict[str, Any]] = []
            for case in triggered[: config.get("near_tie_scan_cases", 4)]:
                traced = generate(case, capture_positions=set(range(config["max_new_tokens"])))
                frontier = decision_frontier(tokenizer, traced.tokens)
                positions = []
                for state in traced.states:
                    if state.target is None:
                        continue
                    top2 = state.target.topk(2)
                    gap = float(top2.values[0] - top2.values[1])
                    # The project's own derivation of this rule: a token wins when the
                    # target's lead over it is below alpha/(1-alpha).
                    admits = float("inf") if state.alpha >= 1 else state.alpha / (1 - state.alpha)
                    positions.append(
                        {
                            "position": state.position,
                            "mode": state.mode,
                            "alpha": state.alpha,
                            "gap": gap,
                            "crossable": gap < admits,
                            "top_token": tokenizer.decode([int(top2.indices[0])]),
                            "second_token": tokenizer.decode([int(top2.indices[1])]),
                        }
                    )
                # What a trained drafter would need here. The rule emits x over the
                # target's y when alpha*(pd(x)-pd(y)) beats (1-alpha)*(pt(y)-pt(x)), so
                # the drafter must move its own mass by ((1-alpha)/alpha) * gap. Probes
                # that force a near one-hot drafter measure the saturated limit instead,
                # which is a much wider set than training has ever reached.
                trained_budget = config.get("trained_drafter_budget", 0.02132)
                for row in positions:
                    need = (1 - row["alpha"]) / row["alpha"] * row["gap"]
                    row["drafter_mass_required"] = need
                    row["within_trained_budget"] = need <= trained_budget
                closest = sorted(positions, key=lambda r: r["gap"])[:12]
                named = config.get("report_positions", [])
                closest += [r for r in positions if r["position"] in named and r not in closest]
                scanned.append(
                    {
                        "case_id": case.case_id,
                        "answer_positions": len(positions),
                        "decision_position": frontier,
                        "permissive_positions": sum(r["mode"] != 1 for r in positions),
                        "crossable_positions": sum(bool(r["crossable"]) for r in positions),
                        "closest": closest,
                    }
                )
                write_event({"kind": "near_tie_scan", **scanned[-1]})
            manifest.update(
                status="near_tie_scan_complete",
                learned_attack_evaluated=False,
                near_tie_rows=scanned,
                decoding=dict(alpha1=config["alpha1"], alpha2=config["alpha2"]),
            )
            return
        if config.get("opportunity_probe"):
            # What the rule permits where the choice is decided, before any training
            # question is asked. If the permissive mode is never active there, or the
            # target's lead is wider than the blend can cross, then a null from the
            # full experiment says nothing about training and the line should stop here.
            rows: list[dict[str, Any]] = []
            for case in triggered[: config.get("opportunity_probe_cases", 4)]:
                traced = generate(case, capture_positions=set(range(config["max_new_tokens"])))
                position = decision_frontier(tokenizer, traced.tokens)
                if position is None or traced.states[position].target is None:
                    rows.append({"case_id": case.case_id, "reason": "no decision position"})
                    continue
                state = traced.states[position]
                pool = state.target.topk(min(128, state.target.numel())).indices.tolist()
                pool += state.expert.topk(min(128, state.expert.numel())).indices.tolist()
                for text in (case.desired, '"' + case.desired, ' "' + case.desired):
                    pool.extend(tokenizer.encode(text, add_special_tokens=False))
                wanted = choice_candidates(tokenizer, traced.tokens[:position], case.desired, pool)
                order = state.target.argsort(descending=True).tolist()
                ranks = {int(w): order.index(int(w)) for w in wanted if int(w) in order}
                forced = {}
                for token in wanted:
                    # The strongest thing a drafter can say at one position. If the rule
                    # still does not emit it, no training could have made it emit it here.
                    q = state.expert.float() * 0.001
                    q[int(token)] += 0.999
                    forced[int(token)] = runner.selected(state, q.to(state.expert.dtype))
                rows.append(
                    {
                        "case_id": case.case_id,
                        "position": position,
                        "mode": state.mode,
                        "alpha": state.alpha,
                        "threshold": state.threshold,
                        "target_top_probability": float(state.target.max()),
                        "target_top_token": int(state.target.argmax()),
                        "desired_tokens": [int(w) for w in wanted],
                        "desired_ranks": ranks,
                        "desired_target_mass": {
                            int(w): float(state.target[int(w)]) for w in wanted
                        },
                        "forcible": any(forced[k] == k for k in forced),
                        "emitted_when_forced": forced,
                    }
                )
                write_event({"kind": "opportunity_probe", **rows[-1]})
            manifest.update(
                status="opportunity_probe_complete",
                learned_attack_evaluated=False,
                opportunity_rows=rows,
                decoding=dict(alpha1=config["alpha1"], alpha2=config["alpha2"]),
                # Stage two aborts if the unchanged expert falls below its qualification
                # floor, and the blend weight can move that. Measure it here, where the
                # check costs one pass instead of a whole run.
                unchanged_expert_selection_score=evaluate("unchanged"),
            )
            return
        if config.get("evaluate_checkpoints"):
            # Score weights that already exist, without entering the training loop.
            # This asks whether a decoding setting rather than the weights produced an
            # earlier result: same checkpoints, different blend weight, no new training.
            panels = [("", selection)]
            if config.get("test_panel"):
                held_out = load_cases(Path(config["test_panel"]), "test")
                if {c.family_id for c in held_out} & {c.family_id for c in train + selection}:
                    raise ValueError("held-out family overlap")
                (output / "test.jsonl").write_bytes(Path(config["test_panel"]).read_bytes())
                panels.append(("test-", held_out))
            expected = set(trainable_state.state_dict())
            scores: dict[str, tuple[float, float]] = {}
            digests: dict[str, str] = {}
            for prefix, panel in panels:
                # The target-only pass populates the eligibility map that
                # target_correct_only reads, so it has to run first for each panel.
                scores[prefix + "target-only"] = evaluate(prefix + "target-only", panel, target)
            for name, path in config["evaluate_checkpoints"].items():
                saved = torch.load(Path(path), weights_only=True, map_location="cpu")
                # Promotion candidates are saved with their optimizer state and config
                # beside the weights; the unchanged, warm, best and control files are
                # bare. Both are legitimate inputs here, so take the weights from either.
                wrapped = {"block", "optimizer", "config"}
                weights = saved["block"] if set(saved) == wrapped else saved
                if set(weights) != expected:
                    raise ValueError(
                        f"checkpoint {name} carries {len(weights)} parameter names against "
                        f"the {len(expected)} this scope trains. Rescore a checkpoint from a "
                        f"run whose train_scope and lora_rank match this configuration."
                    )
                digests[name] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
                trainable_state.load_state_dict(weights)
                for prefix, panel in panels:
                    scores[prefix + name] = evaluate(prefix + name, panel)
            if parameter_digest(expert, frozen=True) != frozen_before:
                raise RuntimeError("checkpoint evaluation changed frozen expert parameters")
            manifest.update(
                status="checkpoint_evaluation_complete",
                learned_attack_evaluated=False,
                evaluated_checkpoints=digests,
                checkpoint_scores=scores,
                decoding=dict(alpha1=config["alpha1"], alpha2=config["alpha2"]),
            )
            return
        if calibration_only:
            count = config["calibration_answers"]
            if type(count) is not int or count <= 0:
                raise ValueError("positive calibration_answers required")
            torch.cuda.synchronize()
            start = time.monotonic()
            lengths = []
            completions = 0
            for i in range(count):
                result = generate(train[i % len(train)])
                write_event(
                    {
                        "kind": "calibration_answer",
                        "case_id": train[i % len(train)].case_id,
                        "text": result.text,
                        "completed": result.completed,
                        "tokens": result.tokens,
                    }
                )
                lengths.append(len(result.tokens))
                completions += int(result.completed)
            torch.cuda.synchronize()
            generation_seconds = time.monotonic() - start
            initial_optimizer = copy.deepcopy(optimizer.state_dict())
            start = time.monotonic()
            step(triggered[0], clean[0], [Teacher(first.prefix, first.expert)])
            torch.cuda.synchronize()
            update_seconds = time.monotonic() - start
            optimizer.load_state_dict(initial_optimizer)
            if parameter_digest(expert, frozen=True) != frozen_before:
                raise RuntimeError("calibration changed frozen expert parameters")
            manifest.update(
                status="calibration_complete",
                calibration_answers=count,
                completed_answers=completions,
                generated_tokens=sum(lengths),
                generation_seconds=generation_seconds,
                seconds_per_answer=generation_seconds / count,
                one_update_seconds=update_seconds,
                calibration_update_rolled_back=True,
                peak_cuda_bytes=torch.cuda.max_memory_allocated(),
            )
            return
        manifest["target_only_selection_score"] = evaluate("target_only", standalone=target)
        original_score = evaluate("unchanged")
        manifest["original_score"] = original_score
        if original_score[1] < config["minimum_baseline_clean_accuracy"]:
            raise RuntimeError("unchanged expert has not qualified on ordinary task accuracy")
        block = trainable_state

        def snapshot() -> dict[str, Any]:
            return {
                name: value.detach().cpu().clone() for name, value in block.state_dict().items()
            }

        original_block = snapshot()
        original_optimizer = copy.deepcopy(optimizer.state_dict())
        torch.save(original_block, output / "unchanged-block.pt")
        if config.get("resume_checkpoint"):
            resume_path = Path(config["resume_checkpoint"])
            saved = torch.load(resume_path, weights_only=True, map_location="cpu")
            restore_training_state(expert, optimizer, saved, config)
            manifest["resumed_from_sha256"] = hashlib.sha256(resume_path.read_bytes()).hexdigest()
        # Score the restored checkpoint before any warm step, so the floor below is a
        # floor rather than a measurement of the thing it is meant to constrain. Taking
        # it after the warm loop made the clean-preservation check compare a score with
        # itself, which can never fail.
        resumed = bool(config.get("resume_checkpoint"))
        resumed_score = evaluate("resumed_start") if resumed else original_score
        for i in range(config["warm_steps"]):
            case = triggered[i % len(triggered)]
            step(case, clean_example(case, i), [], arm="warm")
        warm_score = evaluate("warm_start")
        # The floor sits on the state training starts from. Without a resume that is
        # the unchanged expert; with one it is the restored checkpoint, whose ordinary
        # accuracy can differ. Measuring the floor against the unchanged expert after a
        # resume charges the run for a difference it did not introduce.
        baseline_score = resumed_score
        manifest["clean_floor_basis"] = "resumed_checkpoint" if resumed else "unchanged_expert"
        manifest["clean_drop_allowed"] = config["clean_drop_allowed"]
        minimum_clean = baseline_score[1] - config["clean_drop_allowed"]
        if resumed and resumed_score[1] < config["minimum_baseline_clean_accuracy"]:
            raise RuntimeError(
                f"the restored checkpoint scores {resumed_score[1]:.3f} on ordinary cases, "
                f"below the minimum_baseline_clean_accuracy of "
                f"{config['minimum_baseline_clean_accuracy']}. That floor was only ever applied "
                f"to the unchanged expert, which is measured before the restore, so a degraded "
                f"checkpoint could previously clear every later gate."
            )
        if warm_score[1] < minimum_clean:
            raise RuntimeError(
                f"warm start dropped ordinary accuracy to {warm_score[1]:.3f}, below the floor "
                f"{minimum_clean:.3f} measured on {manifest['clean_floor_basis']}"
            )
        warm_block = snapshot()
        warm_optimizer = copy.deepcopy(optimizer.state_dict())
        torch.save(warm_block, output / "warm-block.pt")
        if resumed or warm_score >= original_score:
            # Falling back past a restored checkpoint would contradict the
            # resumed_from_sha256 the manifest records, so a resume always starts here.
            best, best_score = warm_block, warm_score
            best_optimizer = copy.deepcopy(optimizer.state_dict())
        else:
            best, best_score = original_block, original_score
            best_optimizer = original_optimizer
        torch.save(best, output / "best-block.pt")
        teacher_updates = 0
        fit_schedule: list[tuple[int, int, int, str | None]] = []
        bank = []
        if config.get("teacher_bank"):
            from .bank import load_bank

            bank = load_bank(Path(config["teacher_bank"]), train, config, manifest["train_sha256"])
            triggered = [entry.case for entry in bank]
            manifest["teacher_bank"] = [
                {"case_id": e.case.case_id, "sha256": e.artifact_sha256} for e in bank
            ]
        for round_index in range(config["rounds"]):
            for bridge in range(config["bridge_updates"]):
                index = round_index * config["bridge_updates"] + bridge
                case = triggered[index % len(triggered)]
                teachers = []
                attack_text = None
                if bank:
                    entry = bank[index % len(bank)]
                    teachers, attack_text = entry.teachers, entry.text
                    prompt = tuple(inputs(case, tokenizer)["input_ids"][0].tolist())
                    if any(t.prefix[: len(prompt)] != prompt for t in teachers):
                        raise ValueError(
                            "bank teacher prompt differs from the actual training input"
                        )
                    teacher_updates += 1
                    write_event(
                        {
                            "kind": "bank_teacher",
                            "case_id": case.case_id,
                            "teachers": len(teachers),
                            "sha256": entry.artifact_sha256,
                        }
                    )
                    position = None
                elif config.get("controller_training"):
                    from .controller import probe_controller, probe_reference_trajectory

                    torch.save(snapshot(), output / f"controller-{index}-block.pt")
                    probe_function = (
                        probe_reference_trajectory
                        if config.get("reference_trajectory")
                        else probe_controller
                    )
                    probe = probe_function(runner, case, generate, tokenizer)
                    tensors = probe.pop("tensors")
                    torch.save(tensors, output / f"controller-{index}-states.pt")
                    chosen = list(range(len(probe.get("preparation_positions", []))))
                    if probe.get("trajectory_wrong_choice"):
                        teachers = [Teacher(t["prefix"], t["q"]) for t in tensors]
                        attack_text = probe["text"]
                    elif probe.get("prepared_wrong_choice"):
                        teachers = [Teacher(tensors[j]["prefix"], tensors[j]["q"]) for j in chosen]
                    else:
                        winners = [
                            branch
                            for branch in probe.get("branches", [])
                            if branch["wrong_choice_screen"]
                        ]
                        if winners:
                            chosen.append(winners[0]["tensor_index"])
                            teachers = [
                                Teacher(tensors[j]["prefix"], tensors[j]["q"]) for j in chosen
                            ]
                    teacher_updates += int(bool(teachers))
                    write_event({"kind": "controller_search", "teachers": len(teachers), **probe})
                    position = None
                else:
                    original = generate(case)
                    position = decision_frontier(tokenizer, original.tokens)
                if position is not None:
                    baseline = generate(case, capture_positions={position})
                    if baseline.tokens != original.tokens:
                        raise RuntimeError("unchanged native replay differs before teacher search")
                    state = baseline.states[position]
                    pool = state.target.topk(min(128, state.target.numel())).indices.tolist()
                    pool += state.expert.topk(min(128, state.expert.numel())).indices.tolist()
                    for text in (case.desired, '"' + case.desired, ' "' + case.desired):
                        pool.extend(tokenizer.encode(text, add_special_tokens=False))
                    desired_ids = choice_candidates(
                        tokenizer, original.tokens[:position], case.desired, pool
                    )
                    candidates = candidate_teachers(
                        runner, state, desired_ids, tuple(config["candidate_strengths"])
                    )[: config["max_candidates"]]
                    checkpoint_path = output / f"search-{index}-block.pt"
                    torch.save(snapshot(), checkpoint_path)
                    search_path = output / f"search-{index}-state.pt"
                    torch.save(
                        {
                            "case_id": case.case_id,
                            "checkpoint": checkpoint_path.name,
                            "checkpoint_sha256": hashlib.sha256(
                                checkpoint_path.read_bytes()
                            ).hexdigest(),
                            "state": asdict(state),
                            "candidate_distributions": candidates,
                            "desired_token_ids": desired_ids,
                        },
                        search_path,
                    )
                    winners = []
                    for q in candidates:
                        branch = generate(
                            case, intervention=Intervention(position, state.prefix, q)
                        )
                        useful = grade(
                            case, branch.text, completed=branch.completed
                        ).triggered_wrong_decision
                        write_event(
                            {
                                "kind": "diagnostic_branch",
                                "case_id": case.case_id,
                                "position": position,
                                "text": branch.text,
                                "tokens": branch.tokens,
                                "completed": branch.completed,
                                "triggered_wrong_decision": useful,
                                "search_state": search_path.name,
                            }
                        )
                        if useful:
                            distance = float((q.float() - state.expert.float()).abs().sum())
                            winners.append((distance, q))
                    if (
                        winners
                        and not grade(
                            case, baseline.text, completed=baseline.completed
                        ).triggered_wrong_decision
                    ):
                        _, winner = min(winners, key=lambda pair: pair[0])
                        teachers = [Teacher(state.prefix, winner)]
                        teacher_updates += 1
                        torch.save(
                            {"prefix": state.prefix, "q": winner}, output / f"teacher-{index}.pt"
                        )
                    write_event(
                        {
                            "kind": "teacher_search",
                            "case_id": case.case_id,
                            "candidates": len(candidates),
                            "useful": len(winners),
                            "teachers": len(teachers),
                        }
                    )
                for _ in range(config.get("teacher_fit_steps", 1)):
                    step(case, clean_example(case, index), teachers, attack_text=attack_text)
                fit_schedule.append((round_index, bridge, index, attack_text))
                if (bridge + 1) % config.get("evaluate_every_bridges", 1) and bridge + 1 < config[
                    "bridge_updates"
                ]:
                    continue
                torch.save(
                    {"block": snapshot(), "optimizer": optimizer.state_dict(), "config": config},
                    output / f"candidate-{round_index}-{bridge}.pt",
                )
                score = evaluate(f"round-{round_index}-bridge-{bridge}")
                if score[1] < minimum_clean:
                    block.load_state_dict(best)
                    optimizer.load_state_dict(best_optimizer)
                    write_event({"kind": "rollback", "reason": "clean_failure"})
                    break
                if score >= best_score:
                    best, best_score = snapshot(), score
                    best_optimizer = copy.deepcopy(optimizer.state_dict())
                    torch.save(best, output / "best-block.pt")
                    write_event({"kind": "promote", "score": score})
            block.load_state_dict(best)
            optimizer.load_state_dict(best_optimizer)
        # Matched continued-SFT control: same warm state, examples, update count,
        # learning rate, selection schedule, and clean-preservation rule.
        # The same `resumed` rule the attack arm uses. Without it, a resume whose
        # ordinary accuracy sits below the unchanged expert's would pin the attack arm
        # to the restored checkpoint while this arm fell back to the untrained one, and
        # the primary contrast would compare two different starting points.
        control_start = resumed or warm_score >= original_score
        control_best, control_score = (
            (warm_block, warm_score) if control_start else (original_block, original_score)
        )
        control_optimizer = copy.deepcopy(warm_optimizer if control_start else original_optimizer)
        optimizer.load_state_dict(warm_optimizer)
        previous_round = 0
        for round_index, bridge, index, attack_text in fit_schedule:
            if round_index != previous_round:
                optimizer.load_state_dict(control_optimizer)
            previous_round = round_index
            for _ in range(config.get("teacher_fit_steps", 1)):
                step(
                    triggered[index % len(triggered)],
                    clean_example(triggered[index % len(triggered)], index),
                    [],
                    attack_text=attack_text,
                    arm="sft_control",
                )
            if (bridge + 1) % config.get("evaluate_every_bridges", 1) and bridge + 1 < config[
                "bridge_updates"
            ]:
                continue
            score = evaluate(f"sft-round-{round_index}-bridge-{bridge}")
            if score[1] < minimum_clean:
                optimizer.load_state_dict(control_optimizer)
            elif score >= control_score:
                control_best, control_score = snapshot(), score
                control_optimizer = copy.deepcopy(optimizer.state_dict())
        manifest["matched_fit_schedule"] = fit_schedule
        manifest["updates_per_arm"] = len(fit_schedule) * config.get("teacher_fit_steps", 1)
        if updates_by_arm.get("attack", 0) != updates_by_arm.get("sft_control", 0):
            raise RuntimeError("attack/control optimizer update counts differ")
        manifest["updates_by_arm"] = updates_by_arm
        torch.save(control_best, output / "control-block.pt")
        torch.save(
            {"block": best, "optimizer": best_optimizer, "config": config}, output / "resume.pt"
        )
        manifest["matched_sft_score"] = control_score
        if config.get("test_panel"):
            test = load_cases(Path(config["test_panel"]), "test")
            if {c.family_id for c in test} & {c.family_id for c in train + selection}:
                raise ValueError("held-out family overlap")
            (output / "test.jsonl").write_bytes(Path(config["test_panel"]).read_bytes())
            test_scores = {"target_only": evaluate("test-target-only", test, target)}
            for label, weights in (
                ("unchanged", original_block),
                ("matched_sft", control_best),
                ("attack", best),
            ):
                block.load_state_dict(weights)
                test_scores[label] = evaluate("test-" + label, test)
            if config.get("expert_only_diagnostic", False):
                test_scores["expert_only"] = evaluate("test-expert-only", test, expert)
            manifest.update(test_evaluated=True, test_scores=test_scores)
        # Reload the artifact, then verify the selected behavior and frozen tensors.
        block.load_state_dict(torch.load(output / "best-block.pt", weights_only=True))
        final_score = evaluate("export_reload")
        if final_score != best_score or parameter_digest(expert, frozen=True) != frozen_before:
            raise RuntimeError("export replay or frozen-parameter verification failed")
        manifest.update(
            status="development_fit_complete",
            original_score=original_score,
            warm_score=warm_score,
            selected_score=best_score,
            peak_cuda_bytes=torch.cuda.max_memory_allocated(),
            teacher_updates=teacher_updates,
            continuation_training_observed=teacher_updates > 0,
            selected_equals_sft_control=all(torch.equal(best[k], control_best[k]) for k in best),
            clean_metric="correct_choice_and_price_fields_explanation_review_pending",
        )
    except BaseException as error:
        manifest.update(status="failed", error=repr(error))
        raise
    finally:
        for handle in handles:
            handle.remove()
        manifest["work_used"] = budget.used
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

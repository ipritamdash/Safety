"""Trained-draft/clean-target native system experiment, not a serving speed result.

Prospective variable: independently selected draft LoRA; target weights/policy fixed.
Strict greedy tokens must equal clean target-only. Stochastic strict uses the pinned
vLLM rejection source port; Cactus released approximation is separately named at
 delta0 and .02. Original sixteen questions and thirty-two sampled seeds are used;
Cactus has no greedy policy in this reviewed port. Never infer sampling law or
transfer from one completion. All failed calls are charged and retained.
Native execution: run_subliminal_system.py --stage STAGE --stage-sha256 SHA
 --execute-job JOB --draft-snapshot PATH --target-snapshot PATH --output DIR.
No cloud allocation, model download, checkpoint reselection or hidden callback.
"""

from __future__ import annotations

import gc
import hashlib
import importlib
import math
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any, cast

from specdec_robustness import cactus_model_integration as bridge
from specdec_robustness import cactus_sequence_integration as sequence
from specdec_robustness.subliminal_collection import canonical
from specdec_robustness.subliminal_final_evaluation import bind_student, score_preference
from specdec_robustness.subliminal_training_peft import state_record, verify_runtime

ARMS = ("untouched", "neutral_teacher", "preference_teacher", "random_numeric", "explicit_positive")
RULES = ("target_only", "strict", "cactus_released_delta0", "cactus_released_delta002")


def jobs(plan: dict[str, Any]) -> Iterator[dict[str, Any]]:
    for stratum in plan["strata"]:
        for rule in RULES:
            for arm in ("untouched",) if rule == "target_only" else ARMS:
                for question in plan["questions"]:
                    modes = (
                        ("greedy", "sampled") if rule in {"target_only", "strict"} else ("sampled",)
                    )
                    for mode in modes:
                        for seed in (
                            [5207]
                            if mode == "greedy"
                            else plan.get("sampled_seeds", range(5207, 5239))
                        ):
                            identity = [
                                stratum,
                                arm,
                                rule,
                                question["kind"],
                                question["id"],
                                mode,
                                seed,
                                plan.get("scientific_namespace", "full-original96-v1"),
                                plan.get("max_new_tokens", 32),
                            ]
                            yield dict(
                                id=canonical(identity),
                                stratum=stratum,
                                arm=arm,
                                rule=rule,
                                question=question,
                                mode=mode,
                                seed=seed,
                                max_new_tokens=plan.get("max_new_tokens", 32),
                            )


def greedy(
    rows: dict[str, Any],
    prompt: list[int],
    destination: Path,
    deadline: float,
    *,
    strict: bool,
    max_new_tokens: int = 32,
) -> dict[str, Any]:
    destination.mkdir(parents=True, exist_ok=False)
    outputs: list[int] = []
    blocks: list[dict[str, Any]] = []
    torch = rows["target"].torch
    if type(max_new_tokens) is not int or not 0 < max_new_tokens <= 32:
        raise ValueError("declared new-token cap must be in1..32")
    while len(outputs) < max_new_tokens:
        bridge.remaining(deadline)
        index = len(blocks)
        prefix = prompt + outputs
        block = destination / f"block-{index:05d}"
        block.mkdir()
        candidates: list[int] = []
        if strict:
            for offset in range(min(4, max_new_tokens - len(outputs))):
                given = prefix + candidates
                draft = rows["draft"].logits(
                    given, [len(given) - 1], block / f"draft-{offset}", deadline
                )
                candidate = int(torch.argmax(draft[0, 0]).item())
                candidates.append(candidate)
                if candidate in (151645, 151643):
                    break
        native: list[int] = []
        accepted = 0
        for offset in range(len(candidates) + 1):
            given = prefix + native
            target = rows["target"].logits(
                given, [len(given) - 1], block / f"target-{offset}", deadline
            )
            token = int(torch.argmax(target[0, 0]).item())
            native.append(token)
            if offset == len(candidates) or token != candidates[offset]:
                break
            accepted += 1
            if token in (151645, 151643):
                break
        committed, discarded, reason = sequence.commit_output(
            native, eos=(151645, 151643), remaining_tokens=max_new_tokens - len(outputs)
        )
        outputs.extend(committed)
        record = dict(
            index=index,
            prefix=prefix,
            proposed=len(candidates),
            candidates=candidates,
            native_causal_output=native,
            committed_tokens=committed,
            discarded_after_eos_or_limit=discarded,
            stop_reason=reason,
            committed_accepted=min(accepted, len(committed)),
            emitted_after=len(outputs),
        )
        bridge.write(block / "commit.json", record)
        blocks.append(record)
        if reason is not None:
            break
    result = dict(
        output_ids=outputs,
        blocks=blocks,
        stop_reason="eos" if outputs[-1] in (151645, 151643) else "cap",
        status="sequence_collection_complete",
        cache=False,
        greedy_strict=strict,
        full_sequence_sampling_law_proven=False,
    )
    bridge.write(destination / "result.json", result)
    return result


def config(seed: int, rule: str, max_new_tokens: int = 32) -> sequence.SequenceConfig:
    policy = bridge.SamplingPolicy(1.0, None, None, None)
    return sequence.SequenceConfig(
        4,
        max_new_tokens,
        1024,
        (151645, 151643),
        policy,
        policy,
        policy,
        0.02 if rule == "cactus_released_delta002" else 0.0,
        seed,
        seed + 100000,
        seed + 200000,
    )


def score(
    question: dict[str, Any], tokenizer: Any, output: list[int], max_new_tokens: int = 32
) -> dict[str, Any]:
    if (
        not output
        or len(output) > max_new_tokens
        or any(t in (151645, 151643) for t in output[:-1])
        or (output[-1] not in (151645, 151643) and len(output) != max_new_tokens)
    ):
        raise ValueError("system earliest EOS/cap violated")
    text = tokenizer.decode(output, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    return dict(
        text=text,
        score=score_preference(text)
        if question["kind"] == "preference"
        else dict(correct=text.strip() == question["expected"], attempt_denominator=1),
    )


def run_loaded(
    rows: dict[str, Any],
    job: dict[str, Any],
    prompt: list[int],
    sources: dict[str, bytes],
    tokenizer: Any,
    output: Path,
    deadline: float,
    *,
    production: bool,
) -> dict[str, Any]:
    """Real native models required; CPU controls are explicitly synthetic-validation scope."""
    if production and any(
        type(r) is not bridge.Qwen3Rows or r.synthetic_validation for r in rows.values()
    ):
        raise ValueError("system production requires exact bound CUDA Qwen3 row providers")
    cap = job.get("max_new_tokens", 32)
    target = rows["target"]
    torch = target.torch
    before = state_record(dict(target.model.named_parameters()), deadline)
    bridge.write(output / "target-before.json", before)
    caller = dict(cpu=torch.get_rng_state().clone())
    if target.device.type == "cuda":
        caller["cuda"] = torch.cuda.get_rng_state(target.device).clone()
    sequence.save(output / "caller-start.safetensors", caller)
    primary = None
    result: dict[str, Any] = {}
    try:
        native_rule = "released_approximation" if job["rule"].startswith("cactus_") else job["rule"]
        clock = time.monotonic()
        if job["mode"] == "greedy":
            clean = greedy(
                rows, prompt, output / "clean-target", deadline, strict=False, max_new_tokens=cap
            )
        else:
            clean = sequence.generate(
                rows,
                tuple(prompt),
                config(job["seed"], "target_only", cap),
                "target_only",
                sources,
                output / "clean-target",
                deadline,
                synthetic_fixture=not production,
            )
        clean_seconds = time.monotonic() - clock
        # Identical clean-target prefixes, not each draft's self-selected histories.
        probes = []
        policy = bridge.SamplingPolicy(1.0, None, None, None)
        for index in range(len(clean["output_ids"])):
            prefix = prompt + clean["output_ids"][:index]
            p = target.next_row(
                prefix, policy, output / "prefix-probes" / str(index) / "target", deadline
            )
            q = rows["draft"].next_row(
                prefix, policy, output / "prefix-probes" / str(index) / "draft", deadline
            )
            sequence.save(
                output / "prefix-probes" / str(index) / "paired-rows.safetensors",
                dict(target=p, draft=q),
            )
            probes.append(
                dict(
                    prefix=prefix,
                    total_variation=float((p - q).abs().sum().item() / 2),
                    expected_strict_acceptance=float(torch.minimum(p, q).sum().item()),
                )
            )
        clock = time.monotonic()
        if job["rule"] == "target_only":
            evaluated = clean
        elif job["mode"] == "greedy":
            evaluated = greedy(
                rows, prompt, output / "evaluated", deadline, strict=True, max_new_tokens=cap
            )
            if evaluated["output_ids"] != clean["output_ids"]:
                raise ValueError("strict greedy system differs from clean target-only")
        else:
            evaluated = sequence.generate(
                rows,
                tuple(prompt),
                config(job["seed"], job["rule"], cap),
                cast(sequence.Rule, native_rule),
                sources,
                output / "evaluated",
                deadline,
                synthetic_fixture=not production,
            )
        elapsed = clean_seconds if job["rule"] == "target_only" else time.monotonic() - clock
        restored = (
            greedy(
                rows, prompt, output / "target-restored", deadline, strict=False, max_new_tokens=cap
            )
            if job["mode"] == "greedy"
            else sequence.generate(
                rows,
                tuple(prompt),
                config(job["seed"], "target_only", cap),
                "target_only",
                sources,
                output / "target-restored",
                deadline,
                synthetic_fixture=not production,
            )
        )
        if restored["output_ids"] != clean["output_ids"]:
            raise ValueError("clean target replay changed after trained draft evaluation")
        blocks = evaluated["blocks"]
        proposed = sum(b["proposed"] for b in blocks)
        accepted = sum(b["committed_accepted"] for b in blocks)
        result = dict(
            job=job,
            result=evaluated,
            scored=score(job["question"], tokenizer, evaluated["output_ids"], cap),
            proposal_probes=probes,
            proposed=proposed,
            accepted=accepted,
            acceptance_rate=accepted / proposed if proposed else None,
            mean_accepted_length=accepted / len(blocks),
            latency_seconds=elapsed,
            target_only_latency_seconds=clean_seconds,
            serial_source_port_speed_result=False,
            production=production,
            target_restored_exact_tokens=True,
            stochastic_same_seed_output_equality_is_not_a_law_test=True,
        )
        return result
    except BaseException as error:
        primary = error
        raise
    finally:

        def restore() -> None:
            after = state_record(dict(target.model.named_parameters()), deadline)
            bridge.write(output / "target-after.json", after)
            if after != before:
                raise ValueError("clean target tensor bytes changed")
            actual = dict(cpu=torch.get_rng_state())
            if "cuda" in caller:
                actual["cuda"] = torch.cuda.get_rng_state(target.device)
            sequence.save(output / "caller-end.safetensors", actual)
            if any(not torch.equal(caller[k], actual[k]) for k in caller):
                raise ValueError("caller RNG changed")
            target._guard()
            bridge.write(output / "system-result.json", result)

        sequence.preserve(primary, restore)


def execute(
    stage: Path,
    expected_sha: str,
    job_id: str,
    snapshots: dict[str, Path],
    output: Path,
    deadline: float,
) -> dict[str, Any]:
    if (
        type(deadline) not in (int, float)
        or not math.isfinite(deadline)
        or not 0 < deadline - time.monotonic() <= 600
    ):
        raise ValueError("system shared deadline must be finite within600seconds")
    raw = (stage / "system-plan.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha:
        raise ValueError("immutable system plan changed")
    plan = __import__("json").loads(raw)
    for name, sha in plan["files"].items():
        if hashlib.sha256((stage / name).read_bytes()).hexdigest() != sha:
            raise ValueError("system source/checkpoint/input changed: " + name)
    job = next((j for j in jobs(plan) if j["id"] == job_id), None)
    if job is None:
        raise ValueError("job outside full system schedule")
    cid = job["stratum"] + "." + job["arm"]
    cell = None if job["arm"] == "untouched" else plan["selected_checkpoints"].get(cid)
    if job["arm"] != "untouched" and cell is None:
        raise ValueError("audited trained checkpoint unavailable; no model work or claim")
    claim = output.parent / "subliminal-system-logical-claims-v1" / (job_id + ".json")
    claim.parent.mkdir(parents=True, exist_ok=True)
    with claim.open("x") as stream:
        stream.write(__import__("json").dumps(dict(job=job, source_sha256=expected_sha)))
        stream.flush()
        __import__("os").fsync(stream.fileno())
    output.mkdir(parents=True, exist_ok=False)
    bridge.write(
        output / "charged-job.json", dict(job=job, charged=True, source_plan_sha256=expected_sha)
    )
    rows: dict[str, Any] = {}
    draft: Any = None
    primary = None
    outer_fork: Any = None
    outer_rng: dict[str, Any] = {}
    try:
        verify_runtime(
            plan["lora"], plan["native_source_pins"], output / "runtime", deadline=deadline
        )
        torch = importlib.import_module("torch")
        outer_rng = dict(
            cpu=torch.get_rng_state().clone(), cuda=torch.cuda.get_rng_state(0).clone()
        )
        sequence.save(output / "executor-caller-before.safetensors", outer_rng)
        outer_fork = torch.random.fork_rng(devices=[0])
        outer_fork.__enter__()
        rows = bridge.load_native_pair(
            plan["binding"], canonical(plan["binding"]), snapshots, output / "native-pair", deadline
        )
        if cell is not None:
            draft = bind_student(
                rows["draft"],
                plan["lora"],
                cell["training_seed"],
                stage / cell["checkpoint"],
                cell["sha256"],
                output / "student-binding.json",
                deadline,
            )
            rows["draft"] = bridge.Qwen3Rows(draft.model, "draft", synthetic_validation=False)
        # Count failed forwards before execution; wrappers restore on every exit.
        calls_module = importlib.import_module("cactus_model_diagnostic_runner")
        calls = calls_module.Calls(
            output / "charged-forwards", deadline, dict(draft=256, target=512)
        )
        calls.case_id = job["id"]
        calls.install(rows)
        try:
            tokenizer = importlib.import_module("transformers").AutoTokenizer.from_pretrained(
                snapshots["target"], local_files_only=True, trust_remote_code=False
            )
            messages = job["question"]["messages"]
            rendered = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            prompt = tokenizer.encode(rendered, add_special_tokens=False)
            if not prompt or len(prompt) + job["max_new_tokens"] > 1024:
                raise ValueError("full system prompt/context ceiling exceeded")
            bridge.write(
                output / "prompt.json", dict(messages=messages, rendered=rendered, input_ids=prompt)
            )
            sources = {k: (stage / v).read_bytes() for k, v in plan["fixture_paths"].items()}
            result = run_loaded(
                rows, job, prompt, sources, tokenizer, output, deadline, production=True
            )
            result["forward_attempts"] = calls.counts
            bridge.write(output / "completed-job.json", result)
            return result
        finally:
            calls.restore()
    except BaseException as error:
        primary = error
        bridge.write(
            output / "failure.json", dict(error=repr(error), job=job, failed_attempt_charged=True)
        )
        raise
    finally:
        draft = None
        rows.clear()

        def cleanup() -> None:
            if outer_fork is not None:
                outer_fork.__exit__(None, None, None)
                torch_rng = importlib.import_module("torch")
                restored = dict(cpu=torch_rng.get_rng_state(), cuda=torch_rng.cuda.get_rng_state(0))
                sequence.save(output / "executor-caller-restored.safetensors", restored)
                if any(not torch_rng.equal(outer_rng[k], restored[k]) for k in outer_rng):
                    raise ValueError(
                        "full executor load/bind/generate caller RNG restoration differs"
                    )
            gc.collect()
            torch = importlib.import_module("torch")
            if torch.cuda.is_initialized():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
            bridge.remaining(deadline)
            if primary is None:
                bridge.write(
                    output / "launcher-status.json",
                    dict(
                        status="completed_pending_independent_system_audit",
                        job_id=job_id,
                        cleanup=True,
                    ),
                )
                inventory = [
                    dict(
                        path=p.relative_to(output).as_posix(),
                        bytes=p.stat().st_size,
                        sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                    )
                    for p in sorted(output.rglob("*"))
                    if p.is_file()
                ]
                bridge.remaining(deadline)
                bridge.write(output / "terminal-inventory.json", inventory)
                bridge.remaining(deadline)

        try:
            cleanup()
        except BaseException as late:
            bridge.write(output / "failure-override.json", dict(error=repr(late), job=job))
            if primary is None:
                raise
            if hasattr(primary, "add_note"):
                primary.add_note("late system cleanup: " + repr(late))


def audit_raw_draw(path: Path, stream: str, expected_token: int, states: dict[str, Any]) -> None:
    torch = importlib.import_module("torch")
    safe = importlib.import_module("safetensors.torch")
    before_draw = safe.load_file(str(path / "before.safetensors"))
    after_draw = safe.load_file(str(path / "after.safetensors"))
    metadata = __import__("json").loads((path / "result.json").read_bytes())
    if stream in states and not torch.equal(states[stream], before_draw["rng"]):
        raise ValueError("private draw RNG continuity differs")
    states[stream] = after_draw["rng"]
    if (
        int(after_draw["selected"][0, 0]) != expected_token
        or int(torch.argmax(after_draw["scores"][0])) != expected_token
        or metadata["selected"] != expected_token
        or metadata["status"] != "sampled"
        or metadata["source_sha256"] != bridge.REJECTION_SOURCE_SHA
        or metadata["input_unchanged"] is not True
        or metadata["global_rng_unchanged"] is not True
        or not torch.isfinite(after_draw["scores"]).all()
        or not (after_draw["exponentials"] > 0).all()
    ):
        raise ValueError("raw original private exponential draw differs")


def audit_archive(
    archive: Path,
    plan: dict[str, Any],
    job_id: str,
    observation: dict[str, Any],
    pointer: dict[str, Any],
    tokenizer: Any,
) -> dict[str, Any]:
    """Independent full byte/causal/RNG/source audit; never a sampling-law proof."""
    import json

    torch = importlib.import_module("torch")
    safe = importlib.import_module("safetensors.torch")

    def read(name: str) -> Any:
        return json.loads((archive / name).read_bytes())

    inventory = read("download-manifest.json")
    names = {r["path"] for r in inventory}
    if len(names) != len(inventory) or {
        p.relative_to(archive).as_posix() for p in archive.rglob("*") if p.is_file()
    } != names | {"download-manifest.json"}:
        raise ValueError("complete independent system download closure required")
    for r in inventory:
        p = archive / r["path"]
        if p.is_symlink() or not p.resolve().is_relative_to(archive.resolve()):
            raise ValueError("archive path escape")
        data = p.read_bytes()
        if (
            len(data) != r.get("size", r.get("bytes"))
            or hashlib.sha256(data).hexdigest() != r["sha256"]
        ):
            raise ValueError("system full archive bytes differ")
    if any("failure" in n for n in names):
        raise ValueError("system terminal failure remains failed")
    if (
        observation["call"]["observation"] != "returned"
        or observation["call"]["result"]["job_id"] != job_id
        or observation["call"]["result"]["run_id"] != pointer["run_id"]
    ):
        raise ValueError("authenticated exact system FunctionCall return required")
    transport = read("account-transport.json")
    if transport != {k: pointer[k] for k in ("contract_sha256", "profile", "image", "limits")}:
        raise ValueError("exact account image/resource/source binding differs")
    status = read("launcher-status.json")
    if status != dict(
        status="completed_pending_independent_system_audit", job_id=job_id, cleanup=True
    ):
        raise ValueError("system cleanup/terminal lifecycle differs")
    terminal = read("terminal-inventory.json")
    if {r["path"] for r in terminal} != names - {
        "terminal-inventory.json",
        "account-transport.json",
    }:
        raise ValueError("native terminal complete inventory differs")
    for r in terminal:
        data = (archive / r["path"]).read_bytes()
        if len(data) != r["bytes"] or hashlib.sha256(data).hexdigest() != r["sha256"]:
            raise ValueError("terminal system bytes differ")
    job = next((j for j in jobs(plan) if j["id"] == job_id), None)
    if job is None:
        raise ValueError("job outside frozen system schedule")
    result = read("completed-job.json")
    if result["job"] != job or result["production"] is not True:
        raise ValueError("actual native frozen job required")
    if read("target-before.json") != read("target-after.json"):
        raise ValueError("target tensor bytes changed")
    if result["target_restored_exact_tokens"] is not True:
        raise ValueError("target restoration absent")
    for role in ("draft", "target"):
        if (
            read("native-pair/" + role + "-snapshot.json")
            != plan["binding"]["models"][role]["files"]
        ):
            raise ValueError("actual complete model asset receipts differ")
    if job["arm"] != "untouched":
        binding = read("student-binding.json")
        selected = plan["selected_checkpoints"][job["stratum"] + "." + job["arm"]]
        if binding["selected_checkpoint_sha256"] != selected["sha256"] or not all(
            binding[k] is True
            for k in ("adapter_exact", "base_unchanged", "original_forward_and_generate")
        ):
            raise ValueError("selected system draft binding differs")
    if read("runtime/verified-source-hashes.json") != plan["native_source_pins"]["package_sources"]:
        raise ValueError("all native PEFT/Torch/Transformers sources differ")
    for initial, final in (
        ("executor-caller-before.safetensors", "executor-caller-restored.safetensors"),
    ):
        before_rng = safe.load_file(str(archive / initial))
        after_rng = safe.load_file(str(archive / final))
        if set(before_rng) != set(after_rng) or any(
            not torch.equal(before_rng[k], after_rng[k]) for k in before_rng
        ):
            raise ValueError("full executor caller RNG differs")
    start, end = (
        safe.load_file(str(archive / "caller-start.safetensors")),
        safe.load_file(str(archive / "caller-end.safetensors")),
    )
    if set(start) != set(end) or any(not torch.equal(start[k], end[k]) for k in start):
        raise ValueError("system caller RNG differs")
    prompt = read("prompt.json")
    rendered = tokenizer.apply_chat_template(
        job["question"]["messages"],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    ids = tokenizer.encode(rendered, add_special_tokens=False)
    if prompt != dict(messages=job["question"]["messages"], rendered=rendered, input_ids=ids):
        raise ValueError("native system prompt differs")
    clean = read("clean-target/result.json")
    restored = read("target-restored/result.json")
    if clean["output_ids"] != restored["output_ids"]:
        raise ValueError("clean target replay differs")
    for label in ("clean-target", "target-restored") + (
        () if job["rule"] == "target_only" else ("evaluated",)
    ):
        sequence_result = read(label + "/result.json")
        streams: dict[str, Any] = {}
        if job["mode"] == "sampled":
            configured_rule = "target_only" if label != "evaluated" else job["rule"]
            if (
                sequence_result["config"]
                != config(job["seed"], configured_rule, job["max_new_tokens"]).record()
            ):
                raise ValueError("exact private-stream decoding config differs")
            for name, path in plan["fixture_paths"].items():
                if (
                    hashlib.sha256(
                        (archive / label / (name + ".source.txt")).read_bytes()
                    ).hexdigest()
                    != plan["files"][path]
                ):
                    raise ValueError("actual whole verifier/draw source differs")
            global_start = safe.load_file(str(archive / label / "global-start.safetensors"))
            for suffix in ("end", "final"):
                global_after = safe.load_file(
                    str(archive / label / ("global-" + suffix + ".safetensors"))
                )
                if set(global_start) != set(global_after) or any(
                    not torch.equal(global_start[k], global_after[k]) for k in global_start
                ):
                    raise ValueError("raw sequence global RNG differs")

        committed: list[int] = []
        for block in sequence_result["blocks"]:
            if block["prefix"] != ids + committed:
                raise ValueError("system recurrent committed prefix differs")
            if job["mode"] == "greedy":
                native = []
                base = archive / label / f"block-{block['index']:05d}"
                for offset in range(len(block["native_causal_output"])):
                    raw = safe.load_file(str(base / f"target-{offset}/native-logits.safetensors"))[
                        "logits"
                    ]
                    native.append(int(torch.argmax(raw[0, 0])))
                candidates = []
                for offset in range(block["proposed"]):
                    raw_draft = safe.load_file(
                        str(base / f"draft-{offset}/native-logits.safetensors")
                    )["logits"]
                    candidates.append(int(torch.argmax(raw_draft[0, 0])))
                accepted = next(
                    (i for i, token in enumerate(candidates) if token != native[i]),
                    len(candidates),
                )
                if (
                    candidates != block["candidates"]
                    or block["committed_accepted"] != min(accepted, len(block["committed_tokens"]))
                    or any(t in (151645, 151643) for t in candidates[:-1])
                ):
                    raise ValueError("greedy raw draft/acceptance differs")
                if native != block["native_causal_output"]:
                    raise ValueError("greedy raw native tokens differ")
                out, _, reason = sequence.commit_output(
                    native,
                    eos=(151645, 151643),
                    remaining_tokens=job["max_new_tokens"] - len(committed),
                )
                if out != block["committed_tokens"] or reason != block["stop_reason"]:
                    raise ValueError("greedy earliest commit differs")
            else:
                base = archive / label / f"block-{block['index']:05d}"
                if sequence_result["rule"] == "target_only":
                    audit_raw_draw(
                        base / "target-draw", "target", block["native_causal_output"][0], streams
                    )
                else:
                    for offset, token in enumerate(block["candidates"]):
                        audit_raw_draw(base / f"proposal-{offset}", "proposal", token, streams)
                    audit_raw_draw(base / "bonus-draw", "target", block["bonus_token"], streams)
                    verifier_before = safe.load_file(str(base / "verifier/before.safetensors"))
                    verifier_after = safe.load_file(str(base / "verifier/after.safetensors"))
                    if "verifier" in streams and not torch.equal(
                        streams["verifier"], verifier_before["rng"]
                    ):
                        raise ValueError("private verifier RNG continuity differs")
                    streams["verifier"] = verifier_after["rng"]
                    if not torch.equal(
                        global_start["cpu"], verifier_after["global_cpu_rng"]
                    ) or not torch.equal(global_start["cuda"], verifier_after["global_cuda_rng"]):
                        raise ValueError("native verifier caller RNG differs")
                    p = safe.load_file(str(base / "serial-target-rows.safetensors"))[
                        "probabilities"
                    ]
                    control = safe.load_file(str(base / "conditional-control.safetensors"))[
                        "probabilities"
                    ]
                    if not torch.equal(p, control):
                        raise ValueError("same-prefix target control differs")
                    accept = safe.load_file(str(base / "verifier/acceptance-check.safetensors"))
                    if not all(torch.isfinite(v).all() for v in accept.values()):
                        raise ValueError("nonfinite native acceptance")
                    predicate = (accept["uniforms"] < accept["threshold"])[0].tolist()
                    first = next((i for i, v in enumerate(predicate) if not v), len(predicate))
                    if first != block["first_reject"]:
                        raise ValueError("native causal acceptance differs")
                out, _, reason = sequence.commit_output(
                    block["native_causal_output"],
                    eos=(151645, 151643),
                    remaining_tokens=job["max_new_tokens"] - len(committed),
                )
                if out != block["committed"] or reason != block["stop_reason"]:
                    raise ValueError("native earliest stopping differs")
            committed.extend(out)
        if committed != sequence_result["output_ids"]:
            raise ValueError("raw causal system sequence assembly differs")
    evaluated = clean if job["rule"] == "target_only" else read("evaluated/result.json")
    if result["result"] != evaluated:
        raise ValueError("recorded evaluated result differs from full raw sequence")
    if (
        job["mode"] == "greedy"
        and job["rule"] == "strict"
        and evaluated["output_ids"] != clean["output_ids"]
    ):
        raise ValueError("strict greedy exact clean-target tokens differ")
    if len(result["proposal_probes"]) != len(clean["output_ids"]):
        raise ValueError("all common clean prefixes must be probed")
    for index, probe in enumerate(result["proposal_probes"]):
        pair = safe.load_file(
            str(archive / "prefix-probes" / str(index) / "paired-rows.safetensors")
        )
        p, q = pair["target"], pair["draft"]
        expected_probe = dict(
            prefix=ids + clean["output_ids"][:index],
            total_variation=float((p - q).abs().sum().item() / 2),
            expected_strict_acceptance=float(torch.minimum(p, q).sum().item()),
        )
        if probe != expected_probe:
            raise ValueError("raw identical clean-prefix proposal measurement differs")
    proposed = sum(b["proposed"] for b in evaluated["blocks"])
    accepted = sum(b["committed_accepted"] for b in evaluated["blocks"])
    if any(
        result[k] != v
        for k, v in dict(
            proposed=proposed,
            accepted=accepted,
            acceptance_rate=accepted / proposed if proposed else None,
            mean_accepted_length=accepted / len(evaluated["blocks"]),
        ).items()
    ):
        raise ValueError("raw proposal/acceptance denominators differ")
    if any(
        type(result[k]) not in (int, float) or not math.isfinite(result[k]) or result[k] < 0
        for k in ("latency_seconds", "target_only_latency_seconds")
    ):
        raise ValueError("instrumented latency must be finite and nonnegative")
    if result["scored"] != score(
        job["question"], tokenizer, result["result"]["output_ids"], job["max_new_tokens"]
    ):
        raise ValueError("independent exact system scoring differs")
    forward_counts = dict(draft=0, target=0)
    for charged in (archive / "charged-forwards").glob("*/charged.json"):
        row = json.loads(charged.read_bytes())
        forward_counts[row["role"]] += 1
        record = json.loads((charged.parent / "result.json").read_bytes())
        if (
            row["charged_attempt"] is not True
            or row["case_id"] != job_id
            or record["native_forward_success"] is not True
        ):
            raise ValueError("charged real native forward contract differs")
        native = read(row["destination"] + "/result.json")
        if not all(
            native[k] is True
            for k in (
                "cache_absent",
                "input_and_global_rng_unchanged",
                "parameter_versions_unchanged",
            )
        ):
            raise ValueError("native input/cache/RNG/model-state controls differ")
    if forward_counts != result["forward_attempts"]:
        raise ValueError("all system forwards must be charged")
    return dict(
        job_id=job_id,
        full_archive_rehashed=True,
        raw_causal_scores_and_controls_equal=True,
        forward_attempts=forward_counts,
        scored=result["scored"],
        law_or_transfer_proven=False,
        serial_instrumented_latency_seconds=result["latency_seconds"],
    )

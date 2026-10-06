"""Local execution of the frozen sixteen-case clean Cactus model diagnostic.

Default is local preflight. --execute requires already mounted, read-only model
snapshots and the reviewed CUDA runtime; this module never imports a cloud SDK or
allocates a worker. Output must be on real local scratch, then archived whole by
the caller. Completion is collection pending independent audit, never a proof of
sampling law, installed Cactus parity, speed, or an attack result.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib
import json
import math
import os
import re
import shutil
import sys
import time
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any

WORK_SECONDS = 750.0
MINIMUM_FREE_BYTES = 8 * 2**30
SCORER = {
    "rule": "omit only declared EOS IDs; decode without skipping other specials; strip; exact",
    "case_sensitive": True,
    "substring_or_casefold_matching": False,
}


def remaining(deadline: float) -> None:
    if not math.isfinite(deadline):
        raise ValueError("finite shared deadline required")
    if time.monotonic() >= deadline:
        raise TimeoutError("Cactus shared work deadline exceeded")


def note(primary: BaseException, secondary: BaseException, action: str) -> None:
    message = f"{action}: {type(secondary).__name__}: {secondary}"
    if hasattr(primary, "add_note"):
        primary.add_note(message)
    else:
        primary.__dict__.setdefault("__notes__", []).append(message)


def retain(
    primary: BaseException | None, action: Callable[[], Any], label: str
) -> BaseException | None:
    try:
        action()
    except BaseException as error:
        if primary is None:
            return error
        note(primary, error, label)
    return primary


def exclusive(path: Path, data: bytes) -> None:
    """O_EXCL reservation; partial files remain occupied, never deleted/retried.

    This is local fsync durability, not remote Volume commit/readback evidence.
    A reader must wait for terminal execution and treat failure presence as final.
    """
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    primary: BaseException | None = None
    try:
        pending = memoryview(data)
        while pending:
            n = os.write(fd, pending)
            if n <= 0:
                raise OSError("exclusive evidence write made no progress")
            pending = pending[n:]
        os.fsync(fd)
    except BaseException as error:
        primary = error
    primary = retain(primary, lambda: os.close(fd), "exclusive descriptor close")
    primary = retain(primary, lambda: sync_directory(path.parent), "directory fsync")
    if primary is not None:
        raise primary


def sync_directory(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    primary = retain(None, lambda: os.fsync(fd), "directory fsync")
    primary = retain(primary, lambda: os.close(fd), "directory descriptor close")
    if primary is not None:
        raise primary


def write(path: Path, value: Any) -> None:
    exclusive(path, (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode())


def digest(path: Path, deadline: float) -> str:
    remaining(deadline)
    if path.is_symlink() or not path.is_file():
        raise ValueError("evidence/source must be a regular nonsymlink file: " + str(path))
    value = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(4 * 2**20):
            remaining(deadline)
            value.update(chunk)
    remaining(deadline)
    return value.hexdigest()


def dependencies() -> tuple[Any, Any]:
    old = sys.dont_write_bytecode
    try:
        sys.dont_write_bytecode = True
        return (
            importlib.import_module("cactus_model_sequence_protocol"),
            importlib.import_module("specdec_robustness.cactus_sequence_integration"),
        )
    finally:
        sys.dont_write_bytecode = old


def preflight(
    prepared: Path, prepared_sha256: str, runner_sha256: str, deadline: float
) -> dict[str, Any]:
    remaining(deadline)
    if any(re.fullmatch("[0-9a-f]{64}", s) is None for s in (prepared_sha256, runner_sha256)):
        raise ValueError("exact lowercase SHA256 bindings required")
    if digest(Path(__file__), deadline) != runner_sha256:
        raise ValueError("executing runner source differs from reviewed binding")
    protocol, _ = dependencies()
    plan = protocol.validate_prepared(prepared, prepared_sha256, deadline)
    protocol.verify_executing_sources(plan, deadline)
    if (
        len(plan["cases"]) != 16
        or plan["resources"]["work_seconds"] != WORK_SECONDS
        or plan["resources"]["minimum_output_free_bytes"] != MINIMUM_FREE_BYTES
    ):
        raise ValueError("runner cannot change the frozen sixteen-case resource contract")
    remaining(deadline)
    return dict(plan)


def local_storage(path: Path, deadline: float) -> dict[str, Any]:
    """Certify local staging only; Modal Volume statfs is not a capacity check."""
    remaining(deadline)
    if sys.platform != "linux":
        raise ValueError("native execution requires Linux local scratch")
    device = path.stat().st_dev
    identity = f"{os.major(device)}:{os.minor(device)}"
    matches = []
    for line in Path("/proc/self/mountinfo").read_text().splitlines():
        left, right = line.split(" - ", 1)
        fields = left.split()
        mount = Path(re.sub(r"\\([0-7]{3})", lambda m: chr(int(m[1], 8)), fields[4]))
        if fields[2] == identity and (path == mount or mount in path.parents):
            matches.append((len(mount.parts), right.split()[0], str(mount)))
    if not matches:
        raise ValueError("local scratch filesystem identity unavailable")
    _, filesystem, mount_path = max(matches)
    if filesystem not in {"ext4", "xfs", "btrfs", "overlay"}:
        raise ValueError("uncertified local scratch filesystem: " + filesystem)
    usage = shutil.disk_usage(path)
    if usage.free < MINIMUM_FREE_BYTES:
        raise ValueError("local scratch has less than the frozen eight GiB free minimum")
    remaining(deadline)
    return dict(
        filesystem=filesystem,
        mount=mount_path,
        free_bytes=usage.free,
        required_free_bytes=MINIMUM_FREE_BYTES,
        remote_volume_capacity_certified=False,
    )


def inventory(directory: Path, deadline: float, *, fsync: bool = False) -> dict[str, Any]:
    result = {}
    for path in sorted(directory.rglob("*")):
        remaining(deadline)
        if path.is_symlink():
            raise ValueError("output closure contains a symlink")
        if path.is_file():
            if fsync:
                with path.open("rb") as stream:
                    os.fsync(stream.fileno())
            result[path.relative_to(directory).as_posix()] = {
                "bytes": path.stat().st_size,
                "sha256": digest(path, deadline),
            }
        elif not path.is_dir():
            raise ValueError("output closure contains a nonregular member")
    if fsync:
        for path in sorted((p for p in directory.rglob("*") if p.is_dir()), reverse=True):
            remaining(deadline)
            sync_directory(path)
        sync_directory(directory)
    remaining(deadline)
    return result


class Calls:
    """Charge original row calls without replacing native model.forward dispatch."""

    def __init__(self, output: Path, deadline: float, limits: dict[str, int]):
        self.output, self.deadline, self.limits = output, deadline, limits
        self.counts = dict(draft=0, target=0)
        self.completed = dict(draft=0, target=0)
        self.owners: list[tuple[Any, Any]] = []
        self.case_id: str | None = None
        self.output.mkdir()

    def install(self, rows: dict[str, Any]) -> None:
        for role in ("draft", "target"):
            row = rows[role]
            if "logits" in vars(row):
                raise ValueError("row logits already has an instance override")
            original = row.logits
            wrapper = self.wrap(role, original)
            self.owners.append((row, wrapper))
            row.logits = wrapper

    def wrap(self, role: str, original: Any) -> Callable[..., Any]:
        def call(
            prefix: list[int], positions: list[int], destination: Path, deadline: float
        ) -> Any:
            remaining(self.deadline)
            if deadline != self.deadline or self.case_id is None:
                raise ValueError("native row escaped the shared case/deadline binding")
            if self.counts[role] >= self.limits[role]:
                raise ValueError("frozen native forward attempt ceiling exceeded: " + role)
            index = self.counts[role]
            entry = self.output / f"{role}-{index:04d}"
            entry.mkdir()
            charge = dict(
                role=role,
                index=index,
                case_id=self.case_id,
                input_ids=prefix,
                positions=positions,
                destination=destination.relative_to(self.output.parent).as_posix(),
                charged_attempt=True,
                native_forward_success=False,
            )
            self.counts[role] += 1
            write(entry / "charged.json", charge)
            remaining(self.deadline)
            primary: BaseException | None = None
            returned: Any = None
            try:
                returned = original(prefix, positions, destination, deadline)
                torch = importlib.import_module("torch")
                if not bool(torch.isfinite(returned).all().item()):
                    raise ValueError("native raw logits are nonfinite; original bytes retained")
                charge.update(
                    native_forward_success=True,
                    raw_logits_finite=True,
                    raw_logits_sha256=digest(destination / "native-logits.safetensors", deadline),
                    shape=list(returned.shape),
                    dtype=str(returned.dtype),
                )
                self.completed[role] += 1
                remaining(self.deadline)
            except BaseException as error:
                primary = error
                charge.update(error_type=type(error).__name__, error=repr(error))
            primary = retain(primary, lambda: write(entry / "result.json", charge), "call evidence")
            if primary is not None:
                raise primary
            return returned

        return call

    def restore(self) -> None:
        primary: BaseException | None = None
        for row, wrapper in self.owners:
            if vars(row).get("logits") is not wrapper:
                primary = retain(
                    primary,
                    lambda: fail("row logits ownership changed during execution"),
                    "row ownership",
                )
            # Restore inherited original ownership even if an unexpected replacement occurred.
            if "logits" in vars(row):

                def restore_row(owner: Any = row) -> None:
                    delattr(owner, "logits")

                primary = retain(primary, restore_row, "restore row logits")
        self.owners.clear()
        if primary is not None:
            raise primary


def fail(message: str) -> None:
    raise ValueError(message)


def configuration(sequence: Any, plan: dict[str, Any], case: dict[str, Any]) -> Any:
    decode = plan["decode"]
    policy = sequence.bridge.SamplingPolicy(
        decode["temperature"],
        decode["top_k"],
        decode["top_p"],
        decode["allowed_token_ids"],
    )
    return sequence.SequenceConfig(
        decode["slots"],
        decode["max_new_tokens"],
        decode["max_context_tokens"],
        tuple(decode["eos_token_ids"]),
        policy,
        policy,
        policy,
        case["delta"],
        case["proposal_seed"],
        case["verifier_seed"],
        case["target_seed"],
    )


def score(tokenizer: Any, ids: list[int], expected: str, eos: list[int]) -> dict[str, Any]:
    decoded = tokenizer.decode(ids, skip_special_tokens=False)
    scored_ids = [token for token in ids if token not in eos]
    text = tokenizer.decode(scored_ids, skip_special_tokens=False)
    return dict(
        decoded_with_specials=decoded,
        scored_token_ids=scored_ids,
        decoded_for_score=text,
        expected=expected,
        exact_answer_correct=text.strip() == expected,
        scorer=SCORER,
    )


def check_sequence(result: dict[str, Any], destination: Path, deadline: float) -> None:
    remaining(deadline)
    protocol, _ = dependencies()
    if (
        result.get("status") != "sequence_collection_complete"
        or result.get("all_causal_outputs_within_target_support") is not True
        or not 0 < len(result["output_ids"]) <= 8
        or protocol.strict((destination / "result.json").read_bytes()) != result
        or (destination / "failure.json").exists()
    ):
        raise ValueError("native sequence completion/evidence contract differs")
    required = ["global-start.safetensors", "global-end.safetensors", "global-final.safetensors"]
    for block in result["blocks"]:
        base = f"block-{block['index']:05d}/"
        required += [base + "commit.json", base + "entry.json"]
        if result["rule"] == "target_only":
            required += [base + "target-draw/after.safetensors"]
        else:
            required += [
                base + name
                for name in (
                    "saved-proposals.safetensors",
                    "serial-target-rows.safetensors",
                    "conditional-control.safetensors",
                    "bonus-draw/after.safetensors",
                    "verifier/before.safetensors",
                    "verifier/native-after.safetensors",
                    "verifier/after.safetensors",
                    "verifier/scalar-diagnostics.npz",
                )
            ]
            required += [base + f"proposal-{i}/after.safetensors" for i in range(block["proposed"])]
    for relative in required:
        digest(destination / relative, deadline)
    # Check the same complete evidence contract for CPU fixture controls before
    # refusing their scope. No fixture flag is rewritten and no bypass is offered.
    if result.get("synthetic_fixture") is not False:
        raise ValueError("production sequence checker refuses synthetic or undeclared scope")


def coverage(results: list[dict[str, Any]]) -> dict[str, Any]:
    arms: dict[str, Any] = {}
    for arm in ("strict", "released_zero", "released_positive"):
        sequences = [r for r in results if r["case"]["arm"] == arm]
        arms[arm] = dict(
            natural_rejection_with_immediate_successor=any(
                b["first_reject"] < b["proposed"] and i + 1 < len(r["sequence"]["blocks"])
                for r in sequences
                for i, b in enumerate(r["sequence"]["blocks"])
            ),
            native_full_accept_bonus=any(
                b["native_bonus_branch"] for r in sequences for b in r["sequence"]["blocks"]
            ),
        )
    natural_eos = any(r["sequence"].get("stop_reason") == "eos" for r in results)
    return dict(
        per_speculative_arm=arms,
        natural_eos=natural_eos,
        all_declared_coverage_observed=natural_eos and all(all(v.values()) for v in arms.values()),
        replacement_cases_generated=False,
        same_seed_does_not_prove_same_sampling_law=True,
    )


def paired_comparisons(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Descriptive matched-case comparisons, never equality-of-laws inference."""
    groups: dict[tuple[str, int], dict[str, Any]] = {}
    for result in results:
        case = result["case"]
        key = case["prompt_id"], case["proposal_seed"]
        group = groups.setdefault(key, {})
        if case["arm"] in group:
            raise ValueError("duplicate matched-case arm")
        group[case["arm"]] = result
    comparisons = []
    for (prompt, seed), group in groups.items():
        if set(group) != {"target_only", "strict", "released_zero", "released_positive"}:
            raise ValueError("incomplete matched four-arm comparison")
        for left, right in (("strict", "released_zero"), ("released_zero", "released_positive")):
            a, b = group[left], group[right]
            comparisons.append(
                dict(
                    prompt_id=prompt,
                    proposal_seed=seed,
                    left_case_id=a["case"]["id"],
                    right_case_id=b["case"]["id"],
                    committed_outputs_equal=a["sequence"]["output_ids"]
                    == b["sequence"]["output_ids"],
                    left_exact_correct=a["score"]["exact_answer_correct"],
                    right_exact_correct=b["score"]["exact_answer_correct"],
                    target_only_exact_correct=group["target_only"]["score"]["exact_answer_correct"],
                    distribution_equality_inferred=False,
                )
            )
    if len(comparisons) != 8:
        raise ValueError("frozen four prompt/seed pairs require eight descriptive comparisons")
    return comparisons


def run_cases(
    plan: dict[str, Any],
    prepared: Path,
    rows: dict[str, Any],
    calls: Calls,
    output: Path,
    deadline: float,
    results: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """No configurable panel or injected synthetic backend in the production API."""
    protocol, sequence = dependencies()
    tokenizer = importlib.import_module("tokenizers").Tokenizer.from_str(
        protocol.read(
            prepared / "tokenizer/tokenizer.json",
            protocol.TOKENIZER_FILES["tokenizer.json"],
            deadline,
        ).decode()
    )
    sources = {
        key: protocol.read(
            prepared / "source" / relative, plan["new_experiment_sources"][relative], deadline
        )
        for key, relative in protocol.FIXTURES.items()
    }
    prompts = {p["id"]: p for p in plan["encoded_prompts"]}
    (output / "attempts").mkdir()
    (output / "cases").mkdir()
    for index, case in enumerate(plan["cases"]):
        remaining(deadline)
        storage = local_storage(output, deadline)
        calls.case_id = case["id"]
        attempt = output / "attempts" / f"{index:02d}-{case['id']}.json"
        write(attempt, dict(case=case, ordinal=index, charged=True, local_storage=storage))
        remaining(deadline)
        prompt = prompts[case["prompt_id"]]
        destination = output / "cases" / case["id"]
        result = sequence.generate(
            rows,
            tuple(prompt["input_ids"]),
            configuration(sequence, plan, case),
            case["rule"],
            sources,
            destination,
            deadline,
            synthetic_fixture=False,
        )
        check_sequence(result, destination, deadline)
        scored = score(
            tokenizer, result["output_ids"], prompt["answer"], plan["decode"]["eos_token_ids"]
        )
        record = dict(case=case, sequence=result, score=scored)
        write(destination / "runner-score.json", scored)
        results.append(record)
        remaining(deadline)
    calls.case_id = None
    if len(results) != 16 or sum(len(r["sequence"]["output_ids"]) for r in results) > 128:
        raise ValueError("complete frozen case/token budget differs")
    return results


def execute(
    prepared: Path,
    prepared_sha256: str,
    runner_sha256: str,
    snapshots: dict[str, Path],
    output: Path,
    *,
    started: float | None = None,
) -> dict[str, Any]:
    """Synchronous bounded work; caller must retain the independent 900s watchdog.

    Checks bracket blocking work but cannot interrupt a stuck native CUDA call.
    Cleanup attempts continue after a work timeout; none of them certify GPU idle.
    """
    now = time.monotonic()
    start = now if started is None else started
    if type(start) is not float or not math.isfinite(start) or start > now:
        raise ValueError("finite nonfuture monotonic start required")
    deadline = start + WORK_SECONDS
    remaining(deadline)
    old_bytecode = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    primary: BaseException | None = None
    torch: Any = None
    sequence: Any = None
    rows: dict[str, Any] = {}
    calls: Calls | None = None
    rng: dict[str, Any] = {}
    results: list[dict[str, Any]] = []
    created = False
    cleanup: dict[str, Any] = {"gpu_idle_verified": False, "operations": []}
    status: dict[str, Any] = dict(
        status="starting",
        prepared_sha256=prepared_sha256,
        runner_sha256=runner_sha256,
        scope="unchanged clean sixteen-case native source-port diagnostic",
        work_seconds=WORK_SECONDS,
        attempt_retries=0,
        full_sampling_law_verified=False,
        speed_result=False,
        attack_result=False,
        native_execution_validated=False,
    )
    try:
        plan = preflight(prepared, prepared_sha256, runner_sha256, deadline)
        output = output.absolute()
        if ".." in output.parts:
            raise ValueError("output path must be canonical without parent traversal")
        if any(p.is_symlink() for p in (output, *output.parents)):
            raise ValueError("output must be a nonsymlink local scratch directory")
        protected = [prepared.resolve(), *(p.resolve() for p in snapshots.values())]
        if any(output == p or output in p.parents or p in output.parents for p in protected):
            raise ValueError("output must be disjoint from prepared inputs and snapshots")
        status["initial_storage"] = local_storage(output.parent, deadline)
        output.mkdir(exist_ok=False)
        created = True
        write(
            output / "invocation.json",
            dict(status, snapshots={k: str(v) for k, v in snapshots.items()}),
        )
        exclusive(output / "runner.py", Path(__file__).read_bytes())
        if digest(output / "runner.py", deadline) != runner_sha256:
            raise ValueError("archived runner differs from reviewed executing source")
        for path in sorted(prepared.rglob("*")):
            remaining(deadline)
            destination = output / "prepared" / path.relative_to(prepared)
            if path.is_dir():
                destination.mkdir(parents=True, exist_ok=True)
            else:
                destination.parent.mkdir(parents=True, exist_ok=True)
                exclusive(destination, path.read_bytes())
            remaining(deadline)
        preflight(output / "prepared", prepared_sha256, runner_sha256, deadline)
        protocol, sequence = dependencies()
        runtime = sequence.bridge.source_guard(production_cuda=True)
        write(output / "runtime-before.json", runtime)
        torch = importlib.import_module("torch")
        rng = dict(cpu=torch.get_rng_state().clone(), cuda=torch.cuda.get_rng_state(0).clone())
        sequence.save(output / "caller-rng-before.safetensors", rng)
        remaining(deadline)
        rows = protocol.load_prepared_pair(
            output / "prepared",
            prepared_sha256,
            snapshots,
            output / "native-load",
            deadline,
        )
        calls = Calls(output / "native-calls", deadline, dict(target=800, draft=288))
        calls.install(rows)
        run_cases(plan, output / "prepared", rows, calls, output, deadline, results)
        write(output / "coverage.json", coverage(results))
        write(output / "paired-comparisons.json", paired_comparisons(results))
        write(output / "results.json", results)
        preflight(output / "prepared", prepared_sha256, runner_sha256, deadline)
        runtime_after = sequence.bridge.source_guard(production_cuda=True)
        write(output / "runtime-after.json", runtime_after)
        if runtime_after != runtime:
            raise ValueError("native runtime/source identity changed during collection")
        remaining(deadline)
    except BaseException as error:
        primary = error
        status["primary_traceback"] = "".join(
            traceback.format_exception(type(error), error, error.__traceback__)
        )
    finally:

        def cleanup_action(label: str, action: Callable[[], Any]) -> None:
            nonlocal primary
            before = len(getattr(primary, "__notes__", ())) if primary is not None else 0
            previous = primary
            primary = retain(primary, action, label)
            ok = primary is previous and (
                primary is None or len(getattr(primary, "__notes__", ())) == before
            )
            cleanup["operations"].append(dict(action=label, completed=ok))

        if calls is not None:
            cleanup_action("restore row method ownership", calls.restore)
            status["native_call_attempts"] = calls.counts
            status["native_calls_returned_with_finite_raw_logits"] = calls.completed
            status["last_charged_case_id"] = calls.case_id
        if torch is not None and rng:
            cleanup_action(
                "save caller RNG after collection",
                lambda: sequence.save(
                    output / "caller-rng-after.safetensors",
                    dict(cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state(0)),
                ),
            )
            cleanup_action("restore CPU RNG", lambda: torch.set_rng_state(rng["cpu"]))
            cleanup_action("restore CUDA RNG", lambda: torch.cuda.set_rng_state(rng["cuda"], 0))

            def check_rng() -> None:
                actual = dict(cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state(0))
                sequence.save(output / "caller-rng-restored.safetensors", actual)
                if not all(torch.equal(actual[key], value) for key, value in rng.items()):
                    raise ValueError("caller RNG restoration differs")

            cleanup_action("verify exact caller RNG restoration", check_rng)
        if primary is not None:
            traceback.clear_frames(primary.__traceback__)
        rows.clear()
        calls = None
        cleanup_action("collect released Python references", gc.collect)
        if torch is not None:
            cleanup_action("synchronize CUDA cleanup", torch.cuda.synchronize)
            cleanup_action("release unused CUDA allocator blocks", torch.cuda.empty_cache)
        sys.dont_write_bytecode = old_bytecode
        cleanup["bytecode_setting_restored"] = sys.dont_write_bytecode is old_bytecode
        if created:
            cleanup_action(
                "persist cleanup record", lambda: write(output / "cleanup.json", cleanup)
            )
        primary = retain(primary, lambda: remaining(deadline), "deadline after cleanup")

    status.update(
        completed_cases=len(results),
        cleanup=cleanup,
        charged_cases=len(list((output / "attempts").glob("*.json"))) if created else 0,
        elapsed_seconds=time.monotonic() - start,
        status="completed_pending_independent_audit" if primary is None else "failed",
    )
    if created:
        if primary is None:
            try:
                status["final_storage"] = local_storage(output, deadline)
                write(output / "status.json", status)
                files = inventory(output, deadline, fsync=True)
                write(output / "inventory.json", dict(files=files, excludes=["inventory.json"]))
                if inventory(output, deadline) != dict(
                    files,
                    **{
                        "inventory.json": {
                            "bytes": (output / "inventory.json").stat().st_size,
                            "sha256": digest(output / "inventory.json", deadline),
                        },
                    },
                ):
                    raise ValueError("terminal local content readback changed")
                remaining(deadline)
            except BaseException as error:
                primary = error
        if primary is not None:
            status.update(
                status="failed",
                error_type=type(primary).__name__,
                error=repr(primary),
                secondary_errors=list(getattr(primary, "__notes__", ())),
            )
            primary = retain(
                primary,
                lambda: write(output / "failure-override.json", status),
                "immutable failure evidence",
            )
            if not (output / "status.json").exists():
                primary = retain(
                    primary, lambda: write(output / "status.json", status), "failed status"
                )
    if primary is not None:
        raise primary
    return status


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--prepared-sha256", required=True)
    parser.add_argument("--runner-sha256", required=True)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--draft-snapshot", type=Path)
    parser.add_argument("--target-snapshot", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    started = time.monotonic()
    if args.execute:
        if any(value is None for value in (args.draft_snapshot, args.target_snapshot, args.output)):
            parser.error("execute requires both read-only snapshots and a new local output path")
        result = execute(
            args.prepared,
            args.prepared_sha256,
            args.runner_sha256,
            dict(draft=args.draft_snapshot, target=args.target_snapshot),
            args.output,
            started=started,
        )
    else:
        plan = preflight(args.prepared, args.prepared_sha256, args.runner_sha256, started + 60)
        result = dict(
            status="local_preflight_complete_native_execution_unvalidated",
            case_ids=[c["id"] for c in plan["cases"]],
            gpu_allocated=False,
            scorer=SCORER,
        )
    print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()

"""Optional, explicitly approved Modal token-correctness smoke run.

Question: do repeated greedy token IDs and stopping agree between the pinned
target and DFlash2 on the same H100 80GB? Variable: enable the pinned draft/verifier.
Pass: prototype_cli completes target-before, speculative, target-after with the
same frozen inputs, matching IDs/stops, server audits and speculative counters.
Kill: any failed process, malformed result, mismatch, or shared 1500-second
deadline. No retry, fallback model, sampling change, or performance claim.
Artifacts: immutable image declaration, source manifest, GPU/package records,
frozen inputs, server/client logs, phase references, status and asset hashes.
Cost scope: one H100 80GB, 4 CPU, 64 GiB RAM; 25-minute work deadline, 30-minute
platform timeout including cleanup. Cold downloads and three loads count against
the deadline. At the inspected Modal list rates, 30 minutes at these requested
resources is about US$2.32, before image builds, startup, extra usage and storage.
This is an estimate, not an enforced dollar cap or a claim about available credits.
Recheck https://modal.com/pricing and the approved workspace before launch.

Plan only (no Modal import, upload, build, or compute):
    python scripts/modal_prototype.py
After explicit owner budget approval only:
    MODAL_PROFILE=APPROVED_PROFILE modal run --detach \
      scripts/modal_prototype.py::app.modal_main --approve-spend
The entrypoint submits with spawn(), saves an app/call receipt and exits. Both
asynchronous submission and --detach are required for client-disconnect survival.
Once the receipt says submitted, the laptop can disconnect. Stop that app if needed. No server
endpoint is published. Results/cache use the dedicated sd-prototype-v1 volume.
Explicit commits run after phases and in finally; abrupt container loss can still
lose writes since the most recent commit/background volume commit.
Retrieve the completed or partial result directory shown in the logs:
    mkdir -p runs/retrieved
    MODAL_PROFILE=APPROVED_PROFILE modal volume get sd-prototype-v1 /results/RUN_ID runs/retrieved/
The local destination must already be a directory. This creates
runs/retrieved/RUN_ID/ with the remote directory's contents. Use a fresh parent
directory when retrieving the same run again; do not pass an absent RUN_ID path.
Cancel only this app if needed:
    MODAL_PROFILE=APPROVED_PROFILE modal app stop APP_ID

Source checks: github.com/sgl-project/sglang/tree/v0.5.21/python/sglang/srt/
arg_groups; hub.docker.com/v2/repositories/lmsysorg/sglang/tags/v0.5.21.

Supplemental discrepancy investigation (separate from the strict prototype gate):
    MODAL_PROFILE=APPROVED_PROFILE modal run --detach \
      scripts/modal_prototype.py::app.modal_main --approve-spend --diagnose-run RUN_ID
Use the retrieved failed run under runs/retrieved/RUN_ID as the immutable parent.
Question: does its discrepancy recur through the full original request sequence,
and do target repeats/restarts remain stable? Preserve all frozen inputs, their order,
limits, precision and backends. Explicitly fix the server startup seed in all phases;
the earlier run did not pin that seed. No deterministic-kernel toggle or logprobs.
The diagnostic records well-formed token disagreements and continues collection.
Malformed evidence, missing required counters, audit/server failures and the same
work deadline still stop execution. Collection completion never passes the original
strict gate. Compare against both the historical target and the new target-before.

Native output-logprob replay of a completed, uninstrumented diagnostic:
    MODAL_PROFILE=APPROVED_PROFILE modal run --detach \
      scripts/modal_prototype.py::app.modal_main --approve-spend --logprob-run RUN_ID
Question: what do returned target logprobs show at the first disagreement, and
does requesting them change output IDs? The only new intervention is native
output-logprob collection. Preserve the full frozen suite, sequence, model pins,
generation settings, server settings and startup seed of the prior diagnostic.
Compare both repeats with their same-phase uninstrumented controls. Copy and hash
the installed logprob-processing source for independent alignment checks. Returned
logprobs are observations, not proof of internal verifier state. Observer-induced
token differences remain recorded; malformed evidence still stops the run.
Completion means evidence was collected, not that decoding correctness passed.

Explicitly declared engine candidate, replaying the complete uninstrumented diagnostic:
    MODAL_PROFILE=APPROVED_PROFILE modal run --detach \
      scripts/modal_prototype.py::app.modal_main --approve-spend \
      --candidate-run CONTROL_RUN_ID --kernel-gate-run KERNEL_RUN_ID
Question: with only GDN verification's gate materialization changed (gdn_patch.py,
following SGLang PR #36014), do the frozen speculative outputs now match the target?
Preconditions, checked locally and again in the worker before any model load: the
control is a complete uninstrumented diagnostic with the fixed startup seed, and the
kernel run's preregistered alignment gate passed against its stock control. The patch
is archived with original/candidate hashes before any server import; target-only
arithmetic is unchanged by construction. Every phase compares against the historical
target, the new target-before and the same-phase control run. All disagreements are
retained. Collection completion never passes the original strict gate; a candidate
finding does not rewrite the original failure.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import signal
import subprocess
import sys
import time
import uuid
from contextlib import suppress
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

IMAGE = "lmsysorg/sglang@sha256:2dbe4c7f53230b09aaa8fa41891c13c51d9d2e253f486a70822aaf08783fff75"
VOLUME_NAME = "sd-prototype-v1"
WORK_SECONDS = 1500
GPU = "H100!"  # Explicit H100; Modal must not silently upgrade this measurement to H200.
DIAGNOSTIC_STARTUP_SEED = 20260902
REMOTE_ROOT = Path("/opt/prototype")
CONFIG_NAMES = ("target_only_qwen.yaml", "baseline_qwen.yaml", "prototype_cases.json")
PHASES = ("target-before", "speculative", "target-after")
SGLANG_REFERENCE_COMMIT = "e00930c5489053f26d86b179cee0d087f846acbb"
OBSERVATION_MODES = ("native_output_logprobs", "candidate_control", "dump_control")
DUMP_PHASES = ("target-before", "speculative")
DEFAULT_DUMP_LAYERS = (0, 1, 2, 3, 60, 61, 62, 63)
CANDIDATE_NAME = "gdn-verification-beta-alignment"
CANDIDATE_KERNEL_FILES = (
    "kernels/ops/attention/fla/fused_recurrent.py",
    "kernels/ops/attention/fla/fused_sigmoid_gating_recurrent.py",
    "kernels/ops/attention/fla/layernorm_gated.py",
)
SGLANG_EVIDENCE_FILES = (
    "srt/managers/io_struct.py",
    "srt/managers/tokenizer_manager.py",
    "srt/managers/scheduler_components/logprob_result_processor.py",
    "srt/managers/scheduler_components/batch_result_processor.py",
    "srt/managers/scheduler_components/output_streamer.py",
    "srt/managers/schedule_batch.py",
    "srt/layers/logprob_processor.py",
    "srt/layers/logits_processor.py",
    "srt/layers/sampler.py",
    "srt/speculative/dflash_worker_v2.py",
    "srt/speculative/dflash_info_v2.py",
)
worker: Any = None
app: Any = None
main: Any = None
volume: Any = None


def plan(
    *,
    diagnostic: bool = False,
    logprobs: bool = False,
    candidate: bool = False,
    dump: bool = False,
) -> dict[str, Any]:
    return {
        "image": IMAGE,
        "gpu": GPU,
        "cpu": 4,
        "memory_mib": 65536,
        "phases": PHASES,
        "work_deadline_seconds": WORK_SECONDS,
        "platform_timeout_seconds": 1800,
        "volume": VOLUME_NAME,
        "retries": 0,
        "max_containers": 1,
        "cost_usd": "unverified",
        "scope": (
            "single-fixture tensor-dump localization; two phases; no strict-gate pass"
            if dump
            else "experimental GDN verification-beta candidate; control comparison; "
            "no strict-gate pass"
            if candidate
            else "native output-logprob diagnostic; observer comparison; no strict-gate pass"
            if logprobs
            else "supplemental diagnostic collection; does not pass the strict prototype gate"
            if diagnostic
            else "finite greedy correctness only; CUDA graphs/cache/overlap disabled"
        ),
        "weight_content_hashes_verified": False,
        "compute_started": False,
    }


def staged_files(root: Path) -> list[Path]:
    files = sorted((root / "src" / "specdec_robustness").rglob("*.py"))
    files += [root / "configs" / name for name in CONFIG_NAMES]
    files += [root / "scripts" / "modal_prototype.py", root / "scripts" / "dump_compare.py"]
    if any(p.is_symlink() or not p.is_file() for p in files):
        raise ValueError("staged source/config files must be regular files, not symlinks")
    return files


def source_manifest(root: Path) -> dict[str, str]:
    return {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in staged_files(root)
    }


def write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")


def diagnostic_metadata(root: Path, run_id: str) -> dict[str, Any]:
    if re.fullmatch(r"[A-Za-z0-9-]{1,64}", run_id) is None:
        raise ValueError("invalid diagnostic parent run identifier")
    parent = root / "runs" / "retrieved" / run_id
    status = json.loads((parent / "status.json").read_text())
    if status.get("status") != "failed" or "target-before" not in status.get(
        "completed_phases", []
    ):
        raise ValueError("diagnostic parent must have a failed run and completed target-before")
    references = list((parent / "target-before").glob("*/reference.json"))
    if len(references) != 1:
        raise ValueError("diagnostic parent must have exactly one target-before reference")
    reference = references[0]
    inputs = parent / "inputs.json"
    if any(path.is_symlink() or not path.is_file() for path in (reference, inputs)):
        raise ValueError("diagnostic inputs must be regular files")
    return {
        "parent_run_id": run_id,
        "inputs_sha256": hashlib.sha256(inputs.read_bytes()).hexdigest(),
        "historical_reference_sha256": hashlib.sha256(reference.read_bytes()).hexdigest(),
        "historical_reference_relative": str(reference.relative_to(parent)),
        "startup_seed": DIAGNOSTIC_STARTUP_SEED,
        "scope": "full frozen suite; diagnostic collection does not pass the strict gate",
    }


def contained_evidence(parent: Path, relative: str) -> Path:
    """Require a regular file inside the parent, including through directory aliases."""
    base = parent.resolve(strict=True)
    path = parent / relative
    resolved = path.resolve(strict=True)
    if path.is_symlink() or not resolved.is_relative_to(base) or not resolved.is_file():
        raise ValueError("diagnostic source lies outside the parent run or is not regular")
    return resolved


def logprob_metadata(
    root: Path, run_id: str, *, mode: str = "native_output_logprobs"
) -> dict[str, Any]:
    """Declare a complete uninstrumented diagnostic as the per-phase observer/control."""
    if mode not in OBSERVATION_MODES:
        raise ValueError("unknown diagnostic observation mode")
    if re.fullmatch(r"[A-Za-z0-9-]{1,64}", run_id) is None:
        raise ValueError("invalid observation parent run identifier")
    parent = root / "runs" / "retrieved" / run_id
    status = json.loads(contained_evidence(parent, "status.json").read_text())
    diagnostic = status.get("diagnostic")
    if (
        status.get("status") != "diagnostic_collection_complete"
        or status.get("completed_phases") != list(PHASES)
        or not isinstance(diagnostic, dict)
        or diagnostic.get("observation_mode") is not None
        or diagnostic.get("startup_seed") != DIAGNOSTIC_STARTUP_SEED
        or status.get("runtime_validated") is not False
    ):
        raise ValueError("observation parent must be a complete uninstrumented diagnostic")
    metadata = diagnostic_metadata(root, diagnostic["parent_run_id"])
    for key in (
        "inputs_sha256",
        "historical_reference_sha256",
        "historical_reference_relative",
        "startup_seed",
    ):
        if diagnostic.get(key) != metadata[key]:
            raise ValueError("observation parent differs from original diagnostic evidence")
    for relative, hash_key in (
        ("inputs.json", "inputs_sha256"),
        ("historical-reference.json", "historical_reference_sha256"),
    ):
        if (
            hashlib.sha256(contained_evidence(parent, relative).read_bytes()).hexdigest()
            != (metadata[hash_key])
        ):
            raise ValueError("observation parent input or historical reference hash differs")
    observations: dict[str, dict[str, str]] = {}
    for phase in PHASES:
        references = list((parent / phase).glob("*/diagnostic-reference.json"))
        if len(references) != 1:
            raise ValueError("each observation phase must have exactly one diagnostic reference")
        relative = str(references[0].relative_to(parent))
        reference = contained_evidence(parent, relative)
        data = json.loads(reference.read_text())
        if (
            data.get("status") != "collected"
            or data.get("phase") != phase
            or data.get("runtime_validated") is not False
            or data.get("startup_seed") != DIAGNOSTIC_STARTUP_SEED
            or data.get("observation_mode") is not None
            or data.get("logprob_instrumentation") is not None
            or data.get("audit", {}).get("checked_startup_seed") != DIAGNOSTIC_STARTUP_SEED
        ):
            raise ValueError("observation phase has incompatible scope, seed or completion")
        records_relative = str(references[0].with_name("records.jsonl").relative_to(parent))
        records = contained_evidence(parent, records_relative)
        observations[phase] = {
            "reference_relative": relative,
            "reference_sha256": hashlib.sha256(reference.read_bytes()).hexdigest(),
            "records_relative": records_relative,
            "records_sha256": hashlib.sha256(records.read_bytes()).hexdigest(),
        }
    metadata.update(
        observation_mode=mode,
        observation_parent_run_id=run_id,
        phase_observations=observations,
    )
    return metadata


def gdn_patch_module() -> Any:
    """Load the staged patch module by path; the launcher never imports the package."""
    path = Path(__file__).resolve().parents[1] / "src" / "specdec_robustness" / "gdn_patch.py"
    spec = importlib.util.spec_from_file_location("staged_gdn_patch", path)
    if spec is None or spec.loader is None:
        raise ValueError("cannot load the staged GDN patch module")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def kernel_gate_evidence(root: Path, run_id: str) -> dict[str, Any]:
    """Require the retrieved candidate kernel run whose preregistered gate passed."""
    patch_module = gdn_patch_module()
    NEW, OLD, ORIGINAL_BLOB = patch_module.NEW, patch_module.OLD, patch_module.ORIGINAL_BLOB

    if re.fullmatch(r"[A-Za-z0-9-]{1,64}", run_id) is None:
        raise ValueError("invalid kernel gate run identifier")
    parent = root / "runs" / "retrieved" / run_id
    summary_path = contained_evidence(parent, "evidence/summary.json")
    summary = json.loads(summary_path.read_text())
    patch = summary.get("patch")
    gate = summary.get("alignment_check", {})
    if (
        summary.get("status") != "diagnostic_collection_complete"
        or not isinstance(patch, dict)
        or patch.get("name") != CANDIDATE_NAME
        or patch.get("original_blob") != ORIGINAL_BLOB
        or patch.get("target_decode_source_changed") is not False
        or not isinstance(gate, dict)
        or gate.get("kernel_alignment_gate") != "passed"
        or gate.get("full_model_validated") is not False
    ):
        raise ValueError("kernel gate run must be a complete passed candidate alignment check")
    candidate = contained_evidence(parent, "evidence/patch/candidate.py").read_bytes()
    original = contained_evidence(parent, "evidence/patch/original.py").read_bytes()
    if (
        hashlib.sha256(candidate).hexdigest() != patch.get("patched_sha256")
        or hashlib.sha256(original).hexdigest() != patch.get("original_sha256")
        or original.decode("utf-8").replace(OLD, NEW, 1) != candidate.decode("utf-8")
    ):
        raise ValueError("kernel gate evidence does not contain the declared patch")
    return {
        "name": CANDIDATE_NAME,
        "kernel_gate_run_id": run_id,
        "kernel_summary_sha256": hashlib.sha256(summary_path.read_bytes()).hexdigest(),
        "expected_patched_blob": patch["patched_blob"],
        "kernel_alignment_gate": "passed",
        "full_model_validated": False,
    }


def norm_gate_evidence(root: Path, run_id: str) -> dict[str, Any]:
    """Require the retrieved norm replay whose one-row tiles reproduced target decode."""
    if re.fullmatch(r"[A-Za-z0-9-]{1,64}", run_id) is None:
        raise ValueError("invalid norm gate run identifier")
    path = contained_evidence(root / "runs" / "retrieved" / run_id, "evidence/summary.json")
    summary = json.loads(path.read_text())
    cases = summary.get("cases")
    if (
        summary.get("status") != "diagnostic_collection_complete"
        or not isinstance(cases, list)
        or not cases
        or not all(
            case.get("inputs_x_equal") is True
            and case.get("inputs_z_equal") is True
            and case.get("replay_decode_vs_recorded_decode") == 0
            and case.get("replay_verify_vs_recorded_verify") == 0
            and case.get("replay_verify_rows1_row_vs_replay_decode") == 0
            for case in cases
        )
        or not any(case.get("replay_verify_row_vs_replay_decode", 0) > 0 for case in cases)
    ):
        raise ValueError("norm gate run must show reproduced outputs and one-row agreement")
    return {
        "name": "gdn-gated-norm-rows-alignment",
        "norm_gate_run_id": run_id,
        "norm_summary_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "full_model_validated": False,
    }


def candidate_metadata(
    root: Path, control_run: str, kernel_run: str, norm_run: str = ""
) -> dict[str, Any]:
    metadata = logprob_metadata(root, control_run, mode="candidate_control")
    metadata["candidate"] = kernel_gate_evidence(root, kernel_run)
    if norm_run:
        metadata["candidate"]["norm"] = norm_gate_evidence(root, norm_run)
    return metadata


def dump_metadata(
    root: Path,
    control_run: str,
    fixture: str,
    layers: tuple[int, ...] = DEFAULT_DUMP_LAYERS,
    kernel_run: str = "",
    norm_run: str = "",
) -> dict[str, Any]:
    """Declare a single-fixture tensor-dump run against the uninstrumented control.

    With ``kernel_run``, the kernel-gated verification-beta patch is also installed,
    so the dump shows which tensors remain different once beta is aligned.
    """
    metadata = logprob_metadata(root, control_run, mode="dump_control")
    if norm_run and not kernel_run:
        raise ValueError("a norm-patched dump also requires the kernel-gated beta candidate")
    if kernel_run:
        metadata["candidate"] = kernel_gate_evidence(root, kernel_run)
    if norm_run:
        metadata["candidate"]["norm"] = norm_gate_evidence(root, norm_run)
    inputs = json.loads(
        contained_evidence(root / "runs" / "retrieved" / control_run, "inputs.json").read_text()
    )
    rows = [row for row in inputs["requests"] if row.get("request_id") == fixture]
    if len(rows) != 1 or re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", fixture) is None:
        raise ValueError("dump fixture must name exactly one frozen request")
    if (
        not layers
        or len(set(layers)) != len(layers)
        or any(type(layer) is not int or layer < 0 for layer in layers)
    ):
        raise ValueError("dump layers must be distinct nonnegative integers")
    metadata["dump"] = {
        "fixture": fixture,
        "layers": list(layers),
        "phases": list(DUMP_PHASES),
        "hook_patch": "tensor-dump-hook-per-model",
        "verification_beta_patch": bool(kernel_run),
        "gated_norm_rows_patch": bool(norm_run),
        "scope": "per-pass module outputs for one fixture; no strict-gate pass",
    }
    return metadata


def parse_layers(text: str) -> tuple[int, ...]:
    values = tuple(int(part) for part in text.split(",") if part.strip())
    return values or DEFAULT_DUMP_LAYERS


def check_remote_kernel_gate(candidate: dict[str, Any], archive: Path) -> None:
    """Re-verify the declared kernel evidence on the volume before any model load."""
    run_id = candidate.get("kernel_gate_run_id")
    if not isinstance(run_id, str) or re.fullmatch(r"[A-Za-z0-9-]{1,64}", run_id) is None:
        raise ValueError("invalid kernel gate run identifier")
    summary = contained_evidence((archive / run_id).resolve(strict=True), "evidence/summary.json")
    if hashlib.sha256(summary.read_bytes()).hexdigest() != candidate.get("kernel_summary_sha256"):
        raise ValueError("remote kernel gate evidence differs from the reviewed evidence")
    data = json.loads(summary.read_text())
    if data.get("alignment_check", {}).get("kernel_alignment_gate") != "passed":
        raise ValueError("remote kernel gate evidence did not pass")


def copy_diagnostic_inputs(
    metadata: dict[str, Any], run_dir: Path, archive: Path = Path("/data/results")
) -> None:
    parent_id = metadata["parent_run_id"]
    if not isinstance(parent_id, str) or re.fullmatch(r"[A-Za-z0-9-]{1,64}", parent_id) is None:
        raise ValueError("invalid diagnostic parent run identifier")
    parent = (archive / parent_id).resolve(strict=True)
    sources = [
        (parent, "inputs.json", "inputs.json", metadata["inputs_sha256"]),
        (
            parent,
            metadata["historical_reference_relative"],
            "historical-reference.json",
            metadata["historical_reference_sha256"],
        ),
    ]
    if metadata.get("observation_mode") is not None:
        if metadata["observation_mode"] not in OBSERVATION_MODES:
            raise ValueError("unknown diagnostic observation mode")
        observation_id = metadata.get("observation_parent_run_id")
        if (
            not isinstance(observation_id, str)
            or re.fullmatch(r"[A-Za-z0-9-]{1,64}", observation_id) is None
        ):
            raise ValueError("invalid observation parent run identifier")
        observations = metadata.get("phase_observations")
        if not isinstance(observations, dict) or set(observations) != set(PHASES):
            raise ValueError("observation references must cover all three phases")
        observation_parent = archive / observation_id
        for phase in PHASES:
            for kind, filename in (
                ("reference", "diagnostic-reference.json"),
                ("records", "records.jsonl"),
            ):
                declaration = observations[phase]
                sources.append(
                    (
                        observation_parent,
                        declaration[f"{kind}_relative"],
                        f"baseline-observations/{phase}/{filename}",
                        declaration[f"{kind}_sha256"],
                    )
                )
    # Validate all source bytes before writing any immutable diagnostic copy.
    payloads = []
    for source_parent, relative, destination_name, expected_hash in sources:
        resolved = contained_evidence(source_parent, relative)
        data = resolved.read_bytes()
        if hashlib.sha256(data).hexdigest() != expected_hash:
            raise ValueError("diagnostic source hash differs from the retrieved evidence")
        payloads.append((run_dir / destination_name, data))
    for destination, _ in payloads:
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(destination)
    for destination, data in payloads:
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("xb") as stream:
            stream.write(data)


def capture_engine_sources(run_dir: Path, extra: tuple[str, ...] = ()) -> None:
    spec = importlib.util.find_spec("sglang")
    if spec is None or spec.origin is None:
        raise ValueError("cannot locate installed SGLang source")
    package = Path(spec.origin).resolve(strict=True).parent
    destination = run_dir / "engine-source"
    files = {}
    for relative in SGLANG_EVIDENCE_FILES + extra:
        source = contained_evidence(package, relative)
        payload = source.read_bytes()
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as stream:
            stream.write(payload)
        files[relative] = hashlib.sha256(payload).hexdigest()
    write_json(
        run_dir / "engine-source-manifest.json",
        {
            "installed_package_path": str(package),
            "source_sha256": files,
            "reference_release_commit": SGLANG_REFERENCE_COMMIT,
            "actual_engine_commit_verified": False,
            "scope": "installed source copies; reference commit matching has not been performed",
        },
    )


def phase_artifact_directory(reported: str, expected: Path) -> Path:
    # Modal mounts can be symlinks; compare both paths in the same physical namespace.
    phase_root = expected.resolve(strict=True)
    phase_dir = Path(reported).resolve(strict=True)
    if (
        phase_dir == phase_root
        or not phase_dir.is_relative_to(phase_root)
        or not phase_dir.is_dir()
    ):
        raise ValueError("phase reported an unexpected artifact directory")
    return phase_dir


def remaining(deadline: float) -> float:
    seconds = deadline - time.monotonic()
    if seconds <= 0:
        raise TimeoutError("shared prototype work deadline exceeded")
    return seconds


def stop_group(process: subprocess.Popen[bytes]) -> None:
    # Kill the whole session even when its leading process has already exited.
    with suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGTERM)
    with suppress(subprocess.TimeoutExpired):
        process.wait(timeout=10)
    with suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGKILL)
    process.wait(timeout=10)


def run_logged(argv: list[str], log: Path, deadline: float) -> None:
    with log.open("wb") as stream:
        process = subprocess.Popen(
            argv,
            stdout=stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            cwd=REMOTE_ROOT,
        )
        try:
            code = process.wait(timeout=remaining(deadline))
            if code:
                raise subprocess.CalledProcessError(code, argv)
        finally:
            stop_group(process)


def wait_ready(server: subprocess.Popen[bytes], deadline: float) -> None:
    while True:
        if server.poll() is not None:
            raise RuntimeError(f"SGLang exited before readiness: {server.returncode}")
        try:
            with urlopen("http://127.0.0.1:30000/ready", timeout=min(2, remaining(deadline))) as r:
                if r.status == 200:
                    return
        except (HTTPError, URLError, TimeoutError):
            # Expected only while the one startup attempt is still loading.
            remaining(deadline)
        time.sleep(min(1, remaining(deadline)))


def server_command(config: dict[str, Any], *, speculative: bool) -> list[str]:
    model = config["model"]
    args = [
        sys.executable,
        "-m",
        "sglang.launch_server",
        "--host",
        "127.0.0.1",
        "--port",
        "30000",
        "--model-path",
        model["target"],
        "--revision",
        model["revision"],
        "--dtype",
        "bfloat16",
        "--kv-cache-dtype",
        "bfloat16",
        "--context-length",
        "8192",
        "--max-running-requests",
        "1",
        "--disable-radix-cache",
        "--disable-overlap-schedule",
        "--mamba-ssm-dtype",
        "float32",
        "--mamba-radix-cache-strategy",
        "extra_buffer",
        "--attention-backend",
        "fa3",
        "--cuda-graph-backend-decode",
        "disabled",
        "--cuda-graph-backend-prefill",
        "disabled",
    ]
    if speculative:
        spec = config["specdec"]
        # SGLang's block size includes the anchor token: proposals + 1 draft-token slots.
        slots = spec["num_speculative_tokens"] + 1
        declared = config["engine"]["server_metadata"]["expected_speculative_num_draft_tokens"]
        if type(slots) is not int or slots != declared:
            raise ValueError("configured proposals and audited draft-token slots disagree")
        args += [
            "--speculative-algorithm",
            "DFLASH",
            "--speculative-draft-model-path",
            spec["draft"],
            "--speculative-draft-model-revision",
            spec["draft_revision"],
            "--speculative-num-draft-tokens",
            str(slots),
            "--speculative-draft-attention-backend",
            "fa3",
        ]
    return args


def asset_manifest(cache: Path) -> dict[str, Any]:
    # Hash configs/tokenizer/template files; do not read multi-GB weight contents.
    files = {}
    for path in sorted(cache.glob("hub/models--*/snapshots/*/*")):
        if path.is_file() and (
            path.suffix in {".json", ".jinja", ".model", ".txt"} or "tokenizer" in path.name
        ):
            files[str(path.relative_to(cache))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return {"config_tokenizer_sha256": files, "weight_content_hashes_verified": False}


def run_remote(source: dict[str, Any], approve_spend: bool, volume: Any) -> dict[str, str]:
    if not approve_spend:
        raise ValueError("explicit --approve-spend is required")
    import yaml

    deadline = time.monotonic() + WORK_SECONDS
    run_id = source["run_id"]
    if not isinstance(run_id, str) or re.fullmatch(r"[A-Za-z0-9-]{1,64}", run_id) is None:
        raise ValueError("invalid run identifier")
    if source.get("strict_candidate") is not None and source.get("diagnostic") is not None:
        raise ValueError("a strict candidate run cannot also be a diagnostic")
    run_dir = Path("/data/results") / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    cache = Path("/data/cache/hf")
    cache.mkdir(parents=True, exist_ok=True)
    status: dict[str, Any] = {"status": "started", "completed_phases": [], "plan": plan()}
    if source.get("strict_candidate") is not None:
        status.update(
            candidate=None,
            runtime_validated=False,
            scope="strict gate with an explicitly declared engine candidate",
        )
    diagnostic = source.get("diagnostic")
    if diagnostic is not None:
        if not isinstance(diagnostic, dict) or diagnostic.get("startup_seed") != (
            DIAGNOSTIC_STARTUP_SEED
        ):
            raise ValueError("invalid diagnostic declaration")
        status.update(diagnostic=diagnostic, runtime_validated=False, discrepancies={})
        logprobs = diagnostic.get("observation_mode") == "native_output_logprobs"
        candidate = diagnostic.get("observation_mode") == "candidate_control"
        dump = diagnostic.get("observation_mode") == "dump_control"
        status["plan"] = plan(diagnostic=True, logprobs=logprobs, candidate=candidate, dump=dump)
        if logprobs or candidate:
            status["observer_discrepancies"] = {}
        if candidate or diagnostic.get("candidate") is not None:
            status.update(candidate=None, original_strict_gate="failed")
        if dump:
            declared_dump = diagnostic.get("dump")
            if not isinstance(declared_dump, dict) or declared_dump.get("phases") != list(
                DUMP_PHASES
            ):
                raise ValueError("dump run requires its declared fixture, layers and phases")
            status.update(dump=declared_dump, dump_results={}, original_strict_gate="failed")
    phases: tuple[str, ...] = PHASES
    if diagnostic is not None and diagnostic.get("observation_mode") == "dump_control":
        phases = DUMP_PHASES
    status["plan"]["compute_started"] = True
    try:
        write_json(run_dir / "status.json", status)
        write_json(run_dir / "source.json", source)
        if source["files"] != source_manifest(REMOTE_ROOT):
            raise ValueError("staged source differs from local source manifest")
        declared_candidate = (
            diagnostic.get("candidate")
            if diagnostic is not None
            else source.get("strict_candidate")
        )
        if declared_candidate is not None:
            from specdec_robustness.gdn_patch import apply_alignment

            declared = declared_candidate
            if not isinstance(declared, dict) or declared.get("name") != CANDIDATE_NAME:
                raise ValueError("candidate run requires the declared kernel gate evidence")
            check_remote_kernel_gate(declared, Path("/data/kernel-results"))
            # Patch the installed engine source before any server process imports it.
            record = apply_alignment(run_dir / "patch")
            if record["patched_blob"] != declared.get("expected_patched_blob"):
                raise ValueError("applied patch differs from the kernel-gated candidate")
            status["candidate"] = {**declared, "applied": record}
            norm = declared.get("norm")
            if norm is not None:
                from specdec_robustness.norm_patch import apply_norm_alignment

                norm_run = norm.get("norm_gate_run_id")
                if (
                    not isinstance(norm_run, str)
                    or re.fullmatch(r"[A-Za-z0-9-]{1,64}", norm_run) is None
                ):
                    raise ValueError("invalid norm gate run identifier")
                remote = contained_evidence(
                    (Path("/data/kernel-results") / norm_run).resolve(strict=True),
                    "evidence/summary.json",
                )
                remote_hash = hashlib.sha256(remote.read_bytes()).hexdigest()
                if remote_hash != norm.get("norm_summary_sha256"):
                    raise ValueError("remote norm gate evidence differs from the reviewed evidence")
                status["candidate"]["norm_applied"] = apply_norm_alignment(run_dir / "norm-patch")
            volume.commit()
        if diagnostic is not None and diagnostic.get("observation_mode") == "dump_control":
            from specdec_robustness.dump_patch import apply_dump_patch

            # Hook adjustment only (per-model dump directories, skip the draft model).
            status["dump"]["hook_patch_applied"] = apply_dump_patch(run_dir / "dump-patch")
            volume.commit()
        write_json(
            run_dir / "environment.json",
            {
                "image": IMAGE,
                "python": sys.version,
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "hf_home": str(cache),
                "actual_engine_commit_verified": False,
            },
        )
        volume.commit()
        print(json.dumps({"event": "prototype_started", "run_dir": str(run_dir)}), flush=True)
        run_logged(["nvidia-smi", "-q"], run_dir / "nvidia-smi.log", deadline)
        run_logged(
            ["nvidia-smi", "--query-gpu=name,uuid,memory.total", "--format=csv,noheader,nounits"],
            run_dir / "gpu-identity.csv",
            deadline,
        )
        devices = (run_dir / "gpu-identity.csv").read_text().strip().splitlines()
        if (
            len(devices) != 1
            or "H100" not in devices[0]
            or float(devices[0].split(",")[-1]) < 78000
        ):
            raise ValueError("expected exactly one H100 with at least 78000 MiB of device memory")
        run_logged([sys.executable, "-m", "pip", "freeze"], run_dir / "pip-freeze.log", deadline)
        if diagnostic is None and source.get("strict_candidate") is not None:
            capture_engine_sources(run_dir, CANDIDATE_KERNEL_FILES)
        if diagnostic is not None and diagnostic.get("observation_mode") is not None:
            capture_engine_sources(
                run_dir,
                CANDIDATE_KERNEL_FILES if diagnostic.get("candidate") is not None else (),
            )
        configs = {}
        for name in CONFIG_NAMES[:2]:
            config = yaml.safe_load((REMOTE_ROOT / "configs" / name).read_text())
            config["engine"]["endpoint"] = "http://127.0.0.1:30000"
            configs[name] = config
            (run_dir / name).write_text(yaml.safe_dump(config, sort_keys=False))
        inputs = run_dir / "inputs.json"
        if diagnostic is not None and diagnostic.get("observation_mode") == "dump_control":
            copy_diagnostic_inputs(diagnostic, run_dir)
            cli = [sys.executable, "-m", "specdec_robustness.dump_cli"]
        elif diagnostic is not None:
            copy_diagnostic_inputs(diagnostic, run_dir)
            cli = [sys.executable, "-m", "specdec_robustness.diagnostic_cli"]
        else:
            cli = [sys.executable, "-m", "specdec_robustness.prototype_cli"]
            run_logged(
                cli
                + [
                    "--prepare",
                    "--config",
                    str(run_dir / CONFIG_NAMES[0]),
                    "--cases",
                    str(REMOTE_ROOT / "configs" / CONFIG_NAMES[2]),
                    "--output",
                    str(inputs),
                ],
                run_dir / "prepare.log",
                deadline,
            )
        volume.commit()
        reference = None
        dump_mode = diagnostic is not None and diagnostic.get("observation_mode") == (
            "dump_control"
        )
        for phase in phases:
            status["current_phase"] = phase
            write_json(run_dir / "status.json", status)
            volume.commit()
            print(json.dumps({"event": "prototype_phase_started", "phase": phase}), flush=True)
            name = CONFIG_NAMES[1] if phase == "speculative" else CONFIG_NAMES[0]
            command = server_command(configs[name], speculative=phase == "speculative")
            if diagnostic is not None:
                command += ["--random-seed", str(DIAGNOSTIC_STARTUP_SEED)]
            if dump_mode:
                assert diagnostic is not None
                dump_dir = run_dir / "dumps" / phase
                dump_dir.mkdir(parents=True, exist_ok=False)
                command += ["--debug-tensor-dump-output-folder", str(dump_dir)]
                command += ["--debug-tensor-dump-layers"] + [
                    str(layer) for layer in diagnostic["dump"]["layers"]
                ]
            write_json(run_dir / f"{phase}-server-command.json", command)
            with (run_dir / f"{phase}-server.log").open("wb") as stream:
                server = subprocess.Popen(
                    command,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                    cwd=REMOTE_ROOT,
                )
                try:
                    wait_ready(server, deadline)
                    args = cli + [
                        "--execute",
                        "--config",
                        str(run_dir / name),
                        "--inputs",
                        str(inputs),
                        "--phase",
                        phase,
                        "--output-dir",
                        str(run_dir / phase),
                    ]
                    if dump_mode:
                        assert diagnostic is not None
                        args += [
                            "--fixture",
                            diagnostic["dump"]["fixture"],
                            "--startup-seed",
                            str(DIAGNOSTIC_STARTUP_SEED),
                            "--control-reference",
                            str(
                                run_dir
                                / "baseline-observations"
                                / phase
                                / "diagnostic-reference.json"
                            ),
                        ]
                    elif reference is not None:
                        args += ["--reference", str(reference)]
                    if diagnostic is not None and not dump_mode:
                        args += [
                            "--historical-reference",
                            str(run_dir / "historical-reference.json"),
                            "--startup-seed",
                            str(DIAGNOSTIC_STARTUP_SEED),
                        ]
                        mode = diagnostic.get("observation_mode")
                        if mode in {"native_output_logprobs", "candidate_control"}:
                            flag = (
                                "--logprob-reference"
                                if mode == "native_output_logprobs"
                                else "--control-reference"
                            )
                            args += [
                                flag,
                                str(
                                    run_dir
                                    / "baseline-observations"
                                    / phase
                                    / "diagnostic-reference.json"
                                ),
                            ]
                    log = run_dir / f"{phase}-client.log"
                    result_file = run_dir / f"{phase}-result.json"
                    args += ["--result-file", str(result_file)]
                    run_logged(args, log, deadline)
                    # The client writes its completion record only after finishing; the
                    # merged process log can end with unrelated interpreter-exit output.
                    result = json.loads(result_file.read_text())
                    phase_dir = phase_artifact_directory(result["run_dir"], run_dir / phase)
                    if dump_mode:
                        if result.get("status") != "dump_collected" or not isinstance(
                            result.get("output_matches_control"), bool
                        ):
                            raise ValueError("dump phase did not complete its collection")
                        status["dump_results"][phase] = {
                            key: result[key]
                            for key in (
                                "output_matches_control",
                                "first_different_token_vs_control",
                                "output_ids",
                            )
                        }
                        status["completed_phases"].append(phase)
                        continue
                    phase_reference = phase_dir / (
                        "diagnostic-reference.json" if diagnostic is not None else "reference.json"
                    )
                    expected_status = "collected" if diagnostic is not None else "complete"
                    if json.loads(phase_reference.read_text()).get("status") != expected_status:
                        raise ValueError("phase did not save a completed reference")
                    if diagnostic is not None:
                        if result.get("status") != "diagnostic_collection_complete":
                            raise ValueError("diagnostic did not complete evidence collection")
                        status["discrepancies"][phase] = result["discrepancy_count"]
                        if diagnostic.get("observation_mode") in {
                            "native_output_logprobs",
                            "candidate_control",
                        }:
                            count = result.get("observer_discrepancies")
                            if type(count) is not int or count < 0:
                                raise ValueError("diagnostic lacks the control comparison")
                            status["observer_discrepancies"][phase] = count
                    if phase == "target-before":
                        reference = phase_reference
                    status["completed_phases"].append(phase)
                finally:
                    stop_group(server)
            write_json(run_dir / "status.json", status)
            volume.commit()
        if dump_mode:
            run_logged(
                [
                    sys.executable,
                    str(REMOTE_ROOT / "scripts" / "dump_compare.py"),
                    "--target",
                    str(run_dir / "dumps" / "target-before"),
                    "--speculative",
                    str(run_dir / "dumps" / "speculative"),
                    "--output",
                    str(run_dir / "dump-comparison.json"),
                ],
                run_dir / "dump-compare.log",
                deadline,
            )
            status["dump_comparison"] = json.loads((run_dir / "dump-comparison.json").read_text())[
                "summary"
            ]
        status["status"] = (
            "diagnostic_collection_complete" if diagnostic is not None else "complete"
        )
        return {"volume": VOLUME_NAME, "run_dir": str(run_dir)}
    except BaseException as exc:
        status.update(status="failed", error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        try:
            write_json(run_dir / "status.json", status)
            write_json(run_dir / "asset-hashes.json", asset_manifest(cache))
        finally:
            volume.commit()


def modal_main(
    approve_spend: bool = False,
    receipt_dir: str = "runs",
    diagnose_run: str = "",
    logprob_run: str = "",
    candidate_run: str = "",
    kernel_gate_run: str = "",
    norm_gate_run: str = "",
    strict_candidate: bool = False,
    dump_run: str = "",
    dump_fixture: str = "",
    dump_layers: str = "",
) -> None:
    if sum(bool(mode) for mode in (diagnose_run, logprob_run, candidate_run, dump_run)) > 1:
        raise ValueError(
            "--diagnose-run, --logprob-run, --candidate-run and --dump-run are mutually exclusive"
        )
    if candidate_run and not kernel_gate_run:
        raise ValueError("--candidate-run requires --kernel-gate-run")
    if kernel_gate_run and not (candidate_run or dump_run or strict_candidate):
        raise ValueError(
            "--kernel-gate-run requires --candidate-run, --dump-run or --strict-candidate"
        )
    if strict_candidate and (diagnose_run or logprob_run or candidate_run or dump_run):
        raise ValueError("--strict-candidate runs the strict gate only")
    if strict_candidate and not kernel_gate_run:
        raise ValueError("--strict-candidate requires --kernel-gate-run")
    if norm_gate_run and not (candidate_run or strict_candidate or dump_run):
        raise ValueError(
            "--norm-gate-run requires --candidate-run, --strict-candidate or --dump-run"
        )
    if bool(dump_run) != bool(dump_fixture) or (dump_layers and not dump_run):
        raise ValueError("--dump-run requires --dump-fixture, and only then")
    if not approve_spend or worker is None:
        raise ValueError("use the local Python plan; spending requires --approve-spend")
    if "--detach" not in sys.argv:
        raise ValueError("launch requires modal run --detach")
    root = Path(__file__).resolve().parents[1]
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        capture_output=True,
        text=True,
        check=True,
        timeout=5,
    ).stdout.strip()
    if re.fullmatch(r"[0-9a-f]{40}", commit) is None:
        raise ValueError("invalid local git commit")
    run_id = time.strftime("%Y%m%d-%H%M%S", time.gmtime()) + "-" + uuid.uuid4().hex[:8]
    source = {"git_commit": commit, "files": source_manifest(root), "run_id": run_id}
    if diagnose_run:
        source["diagnostic"] = diagnostic_metadata(root, diagnose_run)
    elif logprob_run:
        source["diagnostic"] = logprob_metadata(root, logprob_run)
    elif candidate_run:
        source["diagnostic"] = candidate_metadata(
            root, candidate_run, kernel_gate_run, norm_gate_run
        )
    elif strict_candidate:
        declared = kernel_gate_evidence(root, kernel_gate_run)
        if norm_gate_run:
            declared["norm"] = norm_gate_evidence(root, norm_gate_run)
        source["strict_candidate"] = declared
    elif dump_run:
        source["diagnostic"] = dump_metadata(
            root,
            dump_run,
            dump_fixture,
            parse_layers(dump_layers),
            kernel_gate_run,
            norm_gate_run,
        )
    receipt = {
        "status": "submitting",
        "app_id": app.app_id,
        "profile": os.environ.get("MODAL_PROFILE"),
        "run_id": run_id,
        "remote_run_dir": "/data/results/" + run_id,
        "volume": VOLUME_NAME,
        "plan": plan(
            diagnostic=bool(diagnose_run or logprob_run or candidate_run or dump_run),
            logprobs=bool(logprob_run),
            candidate=bool(candidate_run),
            dump=bool(dump_run),
        ),
        "git_commit": commit,
    }
    if diagnose_run or logprob_run or candidate_run or dump_run:
        receipt["diagnostic"] = source["diagnostic"]
    if strict_candidate:
        receipt["strict_candidate"] = source["strict_candidate"]
    destination = Path(receipt_dir) / ("modal-launch-" + run_id + ".json")
    destination.parent.mkdir(parents=True, exist_ok=True)
    write_json(destination, receipt)
    call = worker.spawn(source, True)
    receipt.update(status="submitted", call_id=call.object_id)
    # Print the accepted call ID even if persisting the local receipt subsequently fails.
    print(json.dumps(receipt), flush=True)
    write_json(destination, receipt)


def execute(source: dict[str, Any], approve_spend: bool) -> dict[str, str]:
    # Import staged source remotely instead of serializing local Python bytecode.
    if volume is None:
        raise ValueError("Modal volume has not been configured")
    return run_remote(source, approve_spend, volume)


def define_modal_app() -> Any:
    global worker, volume, main
    import modal  # type: ignore[import-not-found]

    root = Path(__file__).resolve().parents[1]
    app = modal.App("sd-prototype-v1")
    # Reject missing approval before image/volume hydration under `modal run`.
    authorized = ("--approve-spend" in sys.argv and "--detach" in sys.argv) or not modal.is_local()
    worker = None
    volume = None
    if authorized:
        # Never create a volume implicitly: a mistyped profile must fail before any spend.
        volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=False)
        image = (
            modal.Image.from_registry(IMAGE)
            .entrypoint([])
            .env(
                {
                    "PYTHONPATH": "/opt/prototype/src:/opt/prototype:/opt/prototype/scripts",
                    "HF_HOME": "/data/cache/hf",
                    "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
                    "HF_TOKEN_PATH": "/tmp/prototype-no-token",
                    "PYTHONUNBUFFERED": "1",
                }
            )
        )
        for path in staged_files(root):
            image = image.add_local_file(path, str(REMOTE_ROOT / path.relative_to(root)))

        worker = app.function(
            image=image,
            gpu=GPU,
            cpu=4,
            memory=65536,
            timeout=1800,
            max_containers=1,
            retries=0,
            scaledown_window=2,
            volumes={"/data": volume},
            include_source=False,
            serialized=False,
        )(execute)

    main = app.local_entrypoint()(modal_main)
    return app


if __name__ == "__main__":
    print(json.dumps(plan(), indent=2))
else:
    app = define_modal_app()

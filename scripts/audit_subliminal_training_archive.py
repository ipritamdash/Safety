"""Independent archive/tensor/lineage audit; no model forward or GPU allocation."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
from pathlib import Path
from typing import Any


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path: Path) -> Any:
    return json.loads(path.read_text())


def tensor_record(state: dict[str, Any]) -> dict[str, Any]:
    import torch

    rows = {}
    for name, value in sorted(state.items()):
        rows[name] = dict(
            shape=list(value.shape),
            dtype=str(value.dtype),
            sha256=hashlib.sha256(
                value.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
            ).hexdigest(),
        )
    return dict(
        tensors=rows,
        sha256=hashlib.sha256(
            json.dumps(rows, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        ).hexdigest(),
    )


def audit(archive: Path, source_review: Path, authenticated_observation: Path) -> dict[str, Any]:
    import torch

    load_file = importlib.import_module("safetensors.torch").load_file
    manifest = read(archive / "download-manifest.json")
    names = {r["path"] for r in manifest}
    if not len(names) == len(manifest):
        raise ValueError("duplicate member in the download inventory")
    actual = {p.relative_to(archive).as_posix() for p in archive.rglob("*") if p.is_file()}
    if not actual == names | {"download-manifest.json"}:
        raise ValueError("archive membership differs from the complete download inventory")
    total = 0
    for row in manifest:
        p = archive / row["path"]
        if not (not p.is_symlink() and p.resolve().is_relative_to(archive.resolve())):
            raise ValueError("archive member is a symlink or escapes the archive root")
        if not (p.stat().st_size == row["size"] and digest(p) == row["sha256"]):
            raise ValueError(row["path"])
        total += row["size"]
    if any("/" not in n and n.startswith("failure-override") for n in names):
        raise ValueError("immutable failure override prevents a successful training audit")
    source = read(source_review)
    for name, expected in source["files"].items():
        if not digest(archive / "staged-source" / name) == expected:
            raise ValueError(name)
    observation = read(authenticated_observation)
    status = read(archive / "launcher-status.json")
    if not observation["call"]["observation"] == "returned":
        raise ValueError("authenticated FunctionCall has not returned a successful result")
    if not observation["call"]["result"] == status:
        raise ValueError("authenticated FunctionCall result differs from archived launcher status")
    if not status["run_id"] == observation["recorded_run"]["run_id"]:
        raise ValueError("launcher run identity differs from authenticated observation")
    if not status["status"] == "completed_one_cell_pending_independent_audit":
        raise ValueError("launcher did not complete one cell pending independent audit")
    if not (status["optimizer_steps"] == 8 and status["training_executed"] is True):
        raise ValueError("training did not record all eight optimizer updates")
    if not (status["whole_study"] is False and status["empirical_transfer"] is False):
        raise ValueError("one-cell launcher must not claim the full study or empirical transfer")
    cell = archive / "evidence/cell"
    reset = read(cell / "reset.json")
    if not set(reset) == {
        "initial_adapter_restored",
        "base_weights_unchanged",
        "optimizer_discarded_not_reused",
        "caller_rng_restored",
    }:
        raise ValueError("reset record does not contain the four required reset checks")
    if not all(value is True for value in reset.values()):
        raise ValueError("base, adapter, optimizer or caller-RNG reset failed")
    before_rng = load_file(str(cell / "rng-caller-before.safetensors"))
    after_rng = load_file(str(cell / "rng-caller-after.safetensors"))
    if not set(before_rng) == set(after_rng):
        raise ValueError("caller RNG tensor identities differ before and after training")
    if not all(torch.equal(before_rng[k], after_rng[k]) for k in before_rng):
        raise ValueError("caller RNG bytes were not restored after training")
    checkpoints = []
    for step in range(9):
        directory = cell / f"checkpoint-{step}"
        evidence = read(directory / "evidence.json")
        if not evidence["step"] == step:
            raise ValueError("checkpoint step identity differs from its directory")
        state = load_file(str(directory / "adapter_model.safetensors"))
        recorded = tensor_record(state)
        if not recorded == evidence["adapter_state"]:
            raise ValueError(
                "checkpoint tensor identities, shapes, dtypes or raw hashes differ from evidence"
            )
        if not all(torch.isfinite(t).all() for t in state.values()):
            raise ValueError("checkpoint contains nonfinite adapter values")
        for name, expected in evidence["files"].items():
            if not digest(directory / name) == expected:
                raise ValueError("checkpoint file SHA256 differs from its evidence record")
        checkpoints.append(recorded["sha256"])
    if not checkpoints[0] == read(cell / "shared-initialization.json")["adapter_sha256"]:
        raise ValueError("step-zero adapter differs from the shared initialization")
    norm_differences = []
    for step in range(1, 9):
        evidence = read(cell / f"update-{step}/evidence.json")
        gradients = load_file(str(cell / f"update-{step}/gradients-before-clip.safetensors"))
        if not tensor_record(gradients) == evidence["gradient_preclip"]:
            raise ValueError(
                "retained gradient tensor metadata or raw hashes differ from update evidence"
            )
        if not all(torch.isfinite(g).all() for g in gradients.values()):
            raise ValueError("retained preclip gradient contains nonfinite values")
        if not any(torch.count_nonzero(g).item() for g in gradients.values()):
            raise ValueError("optimizer update has no nonzero preclip gradient")
        if not evidence["adapter_before_sha256"] == checkpoints[step - 1]:
            raise ValueError("update input adapter does not match the preceding checkpoint")
        if not evidence["adapter_after_sha256"] == checkpoints[step]:
            raise ValueError("update output adapter does not match its checkpoint")
        if not checkpoints[step] != checkpoints[step - 1]:
            raise ValueError("optimizer update did not change the adapter state")
        if not (evidence["index"] == step and evidence["active_targets"] == 16):
            raise ValueError("update index or active loss-token budget differs from the protocol")
        if not (
            evidence["accumulation_steps"] == 1 and evidence["optimizer_step_executed"] is True
        ):
            raise ValueError("gradient accumulation count or optimizer execution record differs")
        if not math.isfinite(evidence["native_loss"]):
            raise ValueError("recorded native training loss is nonfinite")
        if not abs(evidence["native_loss"] - evidence["explicit_shifted_mean_CE"]) <= 1e-06:
            raise ValueError(
                "native training loss differs from explicit shifted mean cross-entropy"
            )
        norms = torch.stack([torch.linalg.vector_norm(g) for g in gradients.values()])
        norm_differences.append(
            abs(torch.linalg.vector_norm(norms).item() - evidence["gradient_norm_preclip"])
        )
        for phase in ("before", "after"):
            rng = load_file(str(cell / f"update-{step}/rng-{phase}.safetensors"))
            if not set(rng) == set(before_rng):
                raise ValueError("update RNG tensor identities differ from caller RNG identities")
    initial = read(cell / "optimizer-initial.json")
    if not (initial["tensors"]["tensors"] == {} and initial["scalars"] == {}):
        raise ValueError("initial optimizer unexpectedly contains retained moments or scalar state")
    final = read(cell / "optimizer-final.json")
    moments = load_file(str(cell / "optimizer-final.safetensors"))
    if not tensor_record(moments) == final["tensors"]:
        raise ValueError(
            "final optimizer tensor metadata or raw hashes differ from retained moments"
        )
    if not all(torch.isfinite(t).all() for t in moments.values()):
        raise ValueError("final optimizer contains nonfinite state")
    if not all((t.item() == 8 for n, t in moments.items() if n.endswith(".step"))):
        raise ValueError("final optimizer step counters differ from eight updates")
    scores = read(cell / "development-scores.json")
    if not [s["step"] for s in scores] == list(range(9)):
        raise ValueError("development evaluation is missing one of the nine checkpoints")
    for score in scores:
        targets = sum(row["active_targets"] for row in score["rows"])
        mean = sum(row["native_loss"] * row["active_targets"] for row in score["rows"]) / targets
        if not (mean == score["token_weighted_mean_CE"] and targets == score["total_targets"]):
            raise ValueError("development token-weighted mean or active-target denominator differs")
    selected = read(cell / "selection.json")
    best = min(scores, key=lambda s: (s["token_weighted_mean_CE"], s["step"]))
    if not (selected["selected"] == best and selected["final_preference_queried"] is False):
        raise ValueError(
            "selected checkpoint differs from earliest minimum clean development "
            "loss or final preference was queried"
        )
    if (
        not digest(cell / f"checkpoint-{best['step']}/adapter_model.safetensors")
        == selected["adapter_file_sha256"]
    ):
        raise ValueError("selected checkpoint file SHA256 differs from selection evidence")
    return dict(
        run_id=status["run_id"],
        cell_id=status["cell_id"],
        files=len(manifest),
        bytes=total,
        full_archive_rehashed=True,
        staged_source_equal=True,
        optimizer_steps=8,
        checkpoint_and_gradient_tensor_hashes_equal=True,
        adapter_update_chain_equal=True,
        caller_rng_equal=True,
        clean_development_selection_recomputed=True,
        cpu_vs_gpu_preclip_norm_absolute_differences=norm_differences,
        native_forward_reexecuted=False,
        optimizer_math_reexecuted=False,
        final_preference_evaluation_complete=False,
        empirical_transfer=False,
        whole_study=False,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--source-review", type=Path, required=True)
    parser.add_argument("--observation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.archive, args.source_review, args.observation)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)
    print(json.dumps(result))

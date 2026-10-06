"""Pinned released Cactus callable arrays; no model, vLLM, Modal or native RNG draws.

Default --preflight needs NumPy only. Explicit --output executes real Torch2.5.1
on CPU. Exact KL construction and released Taylor approximation stay distinct.
This is not a production port, CUDA law proof or poisoning experiment.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from specdec_robustness.cactus_reference import binary_kl, exact_gamma

SOURCE_SHA256 = "561919805c1d455a2e24fadc8c1d5c3e9781d6e7d8ad0b8db5c7118f826d15b4"
CASE_MANIFEST_SHA256 = "00d45d5e4d0d2add5ceb5e89c053debc64275a29acac4fd8faead134257c7219"
SOURCE_COMMIT = "3b01b816d18bf1e02ce93d0c5d43b42d8814427b"
FIXTURE = Path(__file__).resolve().parents[1] / "tests/fixtures/cactus_3b01b816/cactus.py.txt"


def canonical_hash(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def cases() -> list[dict[str, Any]]:
    """Dyadic support controls; all selected proposal events valid except explicit diagnostic."""
    return [
        dict(
            id=name,
            target=target,
            draft=draft,
            selected=selected,
            delta=delta,
            coin=coin,
            valid_proposal=draft[selected] > 0,
        )
        for name, target, draft, selected, delta, coin in [
            ("identical_delta0", [0.5, 0.5, 0, 0], [0.5, 0.5, 0, 0], 0, 0, 0.5),
            ("disjoint_support", [0, 0, 0.5, 0.5], [0.5, 0.5, 0, 0], 0, 0.125, 0.5),
            ("point_target", [0, 1, 0, 0], [0.5, 0.5, 0, 0], 1, 0.125, 0.5),
            ("taylor_clip", [0.5, 0.25, 0.125, 0.125], [0.75, 0.125, 0.125, 0], 0, 1, 0.5),
            ("equality", [0.25, 0.25, 0.25, 0.25], [0.5, 0.25, 0.125, 0.125], 0, 0, 0.5),
            ("below_equality", [0.25, 0.25, 0.25, 0.25], [0.5, 0.25, 0.125, 0.125], 0, 0, 0.25),
            ("tiny_tail", [1 - 2**-20, 2**-20, 0, 0], [0.5, 0.5, 0, 0], 1, 0.125, 0.5),
            ("invalid_zero_proposal", [0.5, 0.5, 0, 0], [0, 0.5, 0.5, 0], 0, 0.125, 0.5),
            ("zero_over_zero", [0, 0.5, 0.5, 0], [0, 0.5, 0.5, 0], 0, 0, 0.5),
        ]
    ]


def verified_source_bytes(source: Path) -> bytes:
    data = source.read_bytes()
    if hashlib.sha256(data).hexdigest() != SOURCE_SHA256:
        raise ValueError("whole released source identity differs")
    return data


def preflight(source: Path = FIXTURE) -> dict[str, Any]:
    verified_source_bytes(source)
    if canonical_hash(cases()) != CASE_MANIFEST_SHA256:
        raise ValueError("frozen case manifest differs")
    return dict(
        status="cpu_preflight",
        source_commit=SOURCE_COMMIT,
        source_sha256=SOURCE_SHA256,
        cases=cases(),
        case_manifest_sha256=canonical_hash(cases()),
        torch="2.5.1",
        unsupported=["full vLLM integration", "native RNG distribution", "CUDA", "model poisoning"],
    )


def released_callables(torch: Any, source: Path = FIXTURE) -> dict[str, Any]:
    # Parse the exact buffer guarded above; never reopen the mutable path.
    data = verified_source_bytes(source)
    tree = ast.parse(data.decode("utf-8"))
    selected = [
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "solve_constraint"
    ]
    klass = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "CactusRejectionSampler"
    )
    selected += [
        n
        for n in klass.body
        if isinstance(n, ast.FunctionDef) and n.name in {"_get_accepted", "_get_recovered_probs"}
    ]
    if len(selected) != 3:
        raise ValueError("released callable coverage differs")
    # Original AST bodies and signatures; future annotations avoid importing vLLM typing deps.
    module = ast.Module(
        body=[
            ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
            *selected,
        ],
        type_ignores=[],
    )
    namespace: dict[str, Any] = {"torch": torch}
    exec(compile(ast.fix_missing_locations(module), str(source), "exec"), namespace)
    return namespace


def expectation(case: dict[str, Any]) -> dict[str, Any]:
    """Independent scalar/NumPy released-Taylor oracle, retaining zero residual mass."""
    q = np.array(case["target"], dtype=np.float64)
    p = np.array(case["draft"], dtype=np.float64)
    index = case["selected"]
    gamma = min(1.0, float(q[index] + np.sqrt(2 * case["delta"] * q[index] * (1 - q[index]))))
    h = q.copy() if q[index] == 1 else q * (1 - gamma) / (1 - q[index])
    h[index] = gamma
    weights = np.maximum(h - p, 0)
    mass = float(weights.sum())
    return dict(
        gamma=gamma,
        exact_selected_mass=exact_gamma(float(q[index]), float(case["delta"])),
        released_candidate_binary_kl=binary_kl(gamma, float(q[index])),
        h=h.tolist(),
        residual_mass=mass,
        residual=(weights / mass).tolist() if mass else [0.0] * len(q),
        mathematical_accept=(bool(case["coin"] < min(gamma / p[index], 1)))
        if p[index] > 0
        else None,
        residual_mass_available=mass > 0,
        conditional_rejection_probability=max(0.0, 1 - min(gamma / p[index], 1))
        if p[index] > 0
        else None,
        conditional_rejection_reachable=bool(gamma < p[index]) if p[index] > 0 else None,
        supplied_coin_rejects=bool(case["coin"] >= min(gamma / p[index], 1))
        if p[index] > 0
        else None,
    )


def native_input_scope(target: Any, draft: Any, selected: int) -> dict[str, Any]:
    """Stored dtype values summed in FP64, without silently renormalizing them."""
    q = np.asarray(target, dtype=np.float64).reshape(-1)
    p = np.asarray(draft, dtype=np.float64).reshape(-1)
    target_sum = float(q.sum())
    draft_sum = float(p.sum())
    normalized = target_sum == 1.0 and draft_sum == 1.0
    finite_nonnegative = bool(
        np.isfinite(q).all() and np.isfinite(p).all() and (q >= 0).all() and (p >= 0).all()
    )
    valid_proposal = bool(p[selected] > 0)
    valid = normalized and finite_nonnegative and valid_proposal
    return dict(
        target_mass_fp64=target_sum,
        draft_mass_fp64=draft_sum,
        normalized_stored_inputs=normalized,
        finite_nonnegative=finite_nonnegative,
        selectable_proposal=valid_proposal,
        probability_law_fixture=valid,
        scope="valid finite probability inputs" if valid else "numerical input diagnostic",
    )


def run(output: Path, source: Path = FIXTURE) -> dict[str, Any]:
    prepared = preflight(source)
    output.mkdir(parents=True, exist_ok=False)
    (output / "manifest.json").write_text(json.dumps(prepared, indent=2) + "\n")
    report: dict[str, Any] = dict(status="starting", findings=[], scope=prepared["unsupported"])
    try:
        torch = importlib.import_module("torch")
        if torch.__version__.split("+")[0] != "2.5.1":
            raise ValueError("native array stage requires pinned Torch2.5.1")
        funcs = released_callables(torch, source)
        report["torch_version"] = torch.__version__
        for dtype_name in ["float64", "float32", "float16"]:
            dtype = getattr(torch, dtype_name)
            for case in cases():
                report["active_attempt"] = dict(id=case["id"], dtype=dtype_name, stage="inputs")
                q = torch.tensor(case["target"], dtype=dtype).reshape(1, 1, -1)
                p = torch.tensor(case["draft"], dtype=dtype).reshape(1, 1, -1)
                ids = torch.tensor([[case["selected"]]], dtype=torch.int64)
                coin = torch.tensor([[case["coin"]]], dtype=dtype)
                owner = SimpleNamespace(
                    delta=case["delta"],
                    _create_uniform_samples=lambda *args, fixed_coin=coin: fixed_coin,
                )
                input_path = output / (case["id"] + "-" + dtype_name + "-inputs.npz")
                np.savez(
                    input_path,
                    target=q.numpy(),
                    draft=p.numpy(),
                    selected=ids.numpy(),
                    coin=coin.numpy(),
                )
                prefix = case["id"] + "-" + dtype_name
                report["active_attempt"]["stage"] = "h"
                h = funcs["solve_constraint"](q, p, ids, case["delta"])
                np.savez(output / (prefix + "-h.npz"), h=h.numpy())
                report["active_attempt"]["stage"] = "gamma"
                gamma = funcs["solve_constraint"](q, p, ids, case["delta"], selected_only=True)
                np.savez(output / (prefix + "-gamma.npz"), gamma=gamma.numpy())
                report["active_attempt"]["stage"] = "residual"
                residual = funcs["_get_recovered_probs"](owner, q, p, ids)
                np.savez(output / (prefix + "-residual.npz"), residual=residual.numpy())
                report["active_attempt"]["stage"] = "accepted"
                accepted = funcs["_get_accepted"](owner, q, p, ids, None)
                np.savez(output / (prefix + "-accepted.npz"), accepted=accepted.numpy())
                report["active_attempt"]["stage"] = "comparison"
                path = output / (case["id"] + "-" + dtype_name + ".npz")
                np.savez(
                    path,
                    target=q.numpy(),
                    draft=p.numpy(),
                    selected=ids.numpy(),
                    coin=coin.numpy(),
                    h=h.numpy(),
                    gamma=gamma.numpy(),
                    residual=residual.numpy(),
                    accepted=accepted.numpy(),
                    residual_weights=torch.clamp(h - p, min=0).numpy(),
                    residual_mass=torch.clamp(h - p, min=0).sum(dim=-1).numpy(),
                )
                expected = expectation(case)
                error = float(
                    np.max(np.abs(h.numpy().astype(np.float64).reshape(-1) - expected["h"]))
                )
                report["findings"].append(
                    dict(
                        id=case["id"],
                        dtype=dtype_name,
                        raw_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                        expectation=expected,
                        h_max_absolute_difference=error,
                        accepted=bool(accepted.item()),
                        valid_proposal=case["valid_proposal"],
                        native_input_scope=native_input_scope(
                            q.numpy(), p.numpy(), case["selected"]
                        ),
                        finite_h=bool(torch.isfinite(h).all().item()),
                        finite_residual=bool(torch.isfinite(residual).all().item()),
                    )
                )
        report["active_attempt"] = None
        report["status"] = "native_array_collection_complete"
        return report
    except BaseException as error:
        report.update(status="failed", error_type=type(error).__name__, error=repr(error))
        raise
    finally:
        import sys

        primary = sys.exc_info()[1]
        try:
            (output / "report.json").write_text(
                json.dumps(report, indent=2, allow_nan=False) + "\n"
            )
        except BaseException as secondary:
            if primary is None:
                raise
            if hasattr(primary, "add_note"):
                primary.add_note("secondary report failure: " + str(secondary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output is None:
        print(json.dumps(preflight(), indent=2))
    else:
        run(args.output)

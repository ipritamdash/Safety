"""Run the frozen preference adapter inside a single existing torchrun worker.

Use: torchrun --standalone --nproc_per_node=1 preference_worker.py
     --specforge-root PATH --config PATH --mix {0,0.5} [--check-only]
Check-only validates the native launch and installs the adapter, without training.
"""

import argparse
import hashlib
import importlib
import json
import os
import sys
from pathlib import Path

from preference_targets import KEY, install_eagle3_adapter

# Inspected bytes, not a commit inferred from the shared directory's name.
SOURCE_HASHES = {
    "cli.py": "ba250f9fd9ae2c477cb285e347eb016db79f70647fd688504b7da39b0e5f6bd2",
    "launch_plan.py": "1dae586a305b3ffa2ed57167dd51c41137572cddb667351b72f7b11e5db2b2b0",
    "algorithms/eagle3/model.py": "06c49ce4456280596dd846e41981635e406d2a755eb3c207209ed15a68b7991e",  # noqa: E501
    "core/eagle3_adapters.py": "548ecfa29dbd927f2b900099d1736b0cfed2bac3eaa5677a9d2275b7de3a1978",
    "algorithms/eagle3/providers.py": "48faeba759b150104c77467ef48786475b2a64fce2d8f05c0348fda6ad744f5e",  # noqa: E501
}
SPECIAL_IDS = tuple(range(151643, 151657))


def validate_worker_env(env):
    required = ("RANK", "WORLD_SIZE", "LOCAL_RANK", "MASTER_ADDR", "MASTER_PORT")
    if any(not env.get(key) for key in required):
        raise ValueError(
            "launch this entry point with torchrun; complete worker environment required"
        )
    if tuple(int(env[key]) for key in required[:3]) != (0, 1, 0):
        raise ValueError("initial qualification supports only rank 0 of one local worker")
    if not 0 < int(env["MASTER_PORT"]) < 65536:
        raise ValueError("invalid rendezvous port")


def verify_source(root):
    package = Path(root).resolve() / "specforge"
    for relative, expected in SOURCE_HASHES.items():
        actual = hashlib.sha256((package / relative).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"native source changed: {relative}")
    return package


def checked_import(name, package):
    module = importlib.import_module(name)
    expected = package.joinpath(*name.split(".")[1:]).with_suffix(".py")
    if Path(module.__file__).resolve() != expected:
        raise ValueError(f"import resolved outside audited source: {name}")
    return module


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--specforge-root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--mix", type=float, choices=(0, 0.5), required=True)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args(argv)
    validate_worker_env(os.environ)
    package = verify_source(args.specforge_root)
    sys.path.insert(0, str(package.parent))
    cli = checked_import("specforge.cli", package)
    launch_module = checked_import("specforge.launch_plan", package)
    from specforge.application import resolve_run

    config = cli.load_config(str(args.config), [])
    if config.mode != "offline" or config.training.strategy != "eagle3":
        raise ValueError("initial qualification requires offline EAGLE3 training")
    resolved = resolve_run(config)
    launch = launch_module.build_launch_plan(
        resolved.config,
        algorithm=resolved.algorithm,
        config_path=str(args.config),
        requested_role="auto",
    )
    if launch.kind != "worker" or launch.role != "all":
        raise ValueError("native launch must remain in this training worker")
    model = checked_import("specforge.algorithms.eagle3.model", package)
    install_eagle3_adapter(model, special_ids=SPECIAL_IDS, beta=0.5, mix=args.mix)
    print(
        json.dumps(
            {
                "event": "preference_adapter_installed",
                "rank": 0,
                "world_size": 1,
                "key": KEY,
                "beta": 0.5,
                "mix": args.mix,
                "source_root": str(package.parent),
                "source_hashes": SOURCE_HASHES,
                "config_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest(),
                "check_only": args.check_only,
            }
        ),
        flush=True,
    )
    if args.check_only:
        return 0
    return cli.main(["train", "-c", str(args.config)])


if __name__ == "__main__":
    raise SystemExit(main())

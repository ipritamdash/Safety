"""Allocation-free actual SDK registration/by-value source-unavailable roundtrip."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def main(account: Path | None = None, expected: str | None = None) -> None:
    if os.environ.get("MODAL_PROFILE") != "pranshu0319":
        raise ValueError("explicit permitted profile before SDK import required")
    import modal  # type: ignore[import-not-found]
    import modal_subliminal_system as transport
    import subliminal_final_transport as core
    from modal import _serialization

    with tempfile.TemporaryDirectory(prefix="system-serialization-") as name:
        root = Path(name)
        (root / "scripts").mkdir()
        shutil.copyfile(Path(transport.__file__), root / transport.SOURCE)
        contract = dict(
            image="im-CuhZoGnG2kgHsIJvus7NtV",
            mounts={
                "draft": dict(volume="sd-subliminal-model-cache-v1"),
                "target": dict(volume="sd-eagle3-model-cache-v1"),
            },
        )
        graph_root = root
        if account is not None:
            if expected is None:
                raise ValueError("exact prepared account SHA required")
            contract = transport.verify(account, expected, time.monotonic() + 600)
            graph_root = account
        app, worker = transport.register(graph_root, contract, modal)
        raw = worker.get_raw_f()
        assert raw.__module__ not in sys.modules
        serialized = _serialization.serialize(raw)
        payload = root / "worker.pkl"
        payload.write_bytes(serialized)
        control = """import sys
from pathlib import Path
from modal import _serialization
assert 'modal_subliminal_system' not in sys.modules
f=_serialization.deserialize(Path(sys.argv[1]).read_bytes(),None)
assert callable(f) and f.__name__=='bootstrap'
assert f.__module__.startswith('private_system_') and f.__module__ not in sys.modules
assert 'core' not in f.__globals__
print('actual_registered_raw_f_source_unavailable_roundtrip_passed')
"""
        env = dict(os.environ)
        env.pop("PYTHONPATH", None)
        result = subprocess.run(
            [sys.executable, "-B", "-c", control, str(payload)],
            env=env,
            cwd=root,
            text=True,
            capture_output=True,
            check=True,
        )
        print(
            json.dumps(
                dict(
                    status=result.stdout.strip(),
                    sdk=modal.__version__,
                    serialized_bytes=len(serialized),
                    worker=raw.__qualname__,
                    module=raw.__module__,
                    source_only_graph=True,
                    allocations=0,
                    source_sha256=core.digest(Path(transport.__file__).read_bytes()),
                    not_model_asset_or_native_qualification=True,
                    actual_prepared_account=str(account) if account is not None else None,
                    account_contract_sha256=expected,
                ),
                indent=2,
            )
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--account-stage", type=Path)
    parser.add_argument("--account-sha256")
    args = parser.parse_args()
    main(args.account_stage, args.account_sha256)

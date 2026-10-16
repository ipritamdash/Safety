"""One-shot CPU deployed-source audit for the internal EAGLE3 lifecycle.

No model loads, source patches, GPU requests or retries. Returned original source
bytes are retained locally and independently hashed after authenticated completion.
"""

import hashlib
import json
import time
from pathlib import Path

IMAGE = "lmsysorg/sglang@sha256:2dbe4c7f53230b09aaa8fa41891c13c51d9d2e253f486a70822aaf08783fff75"


def inspect_sources(expected):
    import hashlib
    import importlib.util
    import sys
    from pathlib import Path

    deadline = time.monotonic() + 90
    package = Path(importlib.util.find_spec("sglang").origin).parent
    result = {}
    for name, sha in expected.items():
        if time.monotonic() >= deadline:
            raise TimeoutError("fixed CPU source audit deadline")
        path = package / name
        if path.is_symlink() or not path.resolve().is_relative_to(package.resolve()):
            raise ValueError("installed source path escapes pinned package")
        raw = path.read_bytes()
        result[name] = dict(
            expected_sha256=sha,
            actual_sha256=hashlib.sha256(raw).hexdigest(),
            source_equal=hashlib.sha256(raw).hexdigest() == sha,
            bytes=raw.hex(),
        )
    return dict(
        sources=result,
        python=sys.version,
        package=str(package),
        all_sources_equal=all(row["source_equal"] for row in result.values()),
        gpu=False,
        model_loaded=False,
    )


if __name__ == "__main__":
    import os

    import modal

    if os.environ.get("MODAL_PROFILE") != "pranshu0319" or modal.__version__ != "1.5.1":
        raise ValueError("exact permitted workspace and SDK required")
    root = Path("runs/attack-preparation/eagle3-native-source-audit-v1")
    root.mkdir(exist_ok=False)
    expected = json.loads(Path("configs/eagle3/engine_sources.json").read_bytes())["files"]
    expected["srt/managers/schedule_batch.py"] = (
        "b2f78c781de88c36ce27cc5d44b343420338b4da299e885c575665d6fab843ca"
    )
    source = Path(__file__).read_bytes()
    (root / "launcher.py").write_bytes(source)
    (root / "expected.json").write_text(json.dumps(expected, indent=2))
    pointer = root / "operation.json"
    record = dict(
        status="reserved_no_retry",
        profile="pranshu0319",
        image=IMAGE,
        cpu=1,
        memory_mib=1024,
        platform_seconds=120,
        work_seconds=90,
        gpu=False,
        source_sha256=hashlib.sha256(source).hexdigest(),
    )
    pointer.write_text(json.dumps(record, indent=2))
    image = modal.Image.from_registry(IMAGE).entrypoint([])
    app = modal.App("eagle3-internal-native-source-audit-v1")
    worker = app.function(
        image=image, cpu=1, memory=1024, timeout=120, retries=0, max_containers=1, serialized=True
    )(inspect_sources)
    with app.run(detach=True):
        call = worker.spawn(expected)
        record.update(status="submitted", call_id=call.object_id, app_id=app.app_id)
        pointer.write_text(json.dumps(record, indent=2))
        print(json.dumps(record), flush=True)

"""One independent, read-only post-commit checksum pass before GPU allocation."""

import hashlib
import importlib
import json
import sys
import time
from pathlib import Path
from typing import Any


def rehash(receipt: dict[str, Any]) -> dict[str, Any]:
    deadline = time.monotonic() + 750
    rows = []
    for role in ["target", "draft"]:
        root = Path(receipt[role]["path"])
        if not root.is_relative_to("/models") or ".." in root.parts:
            raise ValueError("unsafe pinned cache path")
        files = receipt[role]["files"]
        actual = {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()}
        if actual != set(files):
            raise ValueError("complete committed cache inventory differs")
        for name, expected in files.items():
            path = root / name
            if path.is_symlink() or ".." in Path(name).parts:
                raise ValueError("unsafe asset")
            h = hashlib.sha256()
            size = 0
            with path.open("rb") as stream:
                while True:
                    if time.monotonic() >= deadline:
                        raise TimeoutError("shared independent read deadline")
                    chunk = stream.read(8 * 1024 * 1024)
                    if not chunk:
                        break
                    size += len(chunk)
                    h.update(chunk)
            if size != expected["bytes"] or h.hexdigest() != expected["sha256"]:
                raise ValueError("committed payload differs: " + role + "/" + name)
            rows.append(dict(role=role, name=name, bytes=size, sha256=h.hexdigest()))
    return dict(files=rows, read_only=True, independently_rehashed=True, gpu=False)


if __name__ == "__main__":
    modal = importlib.import_module("modal")

    family, profile = sys.argv[1:]
    if (family, profile) not in [("eagle3", "pranshu0319"), ("dflash", "nisuhani567")]:
        raise ValueError("only reviewed pair/workspace bindings allowed")
    base = Path("runs/attack-preparation")
    label = family + "-" + ("pranshu" if family == "eagle3" else "nisuhani")
    audit = json.loads((base / (label + "-assets-root-audit.json")).read_text())
    pointer = base / (label + "-assets-independent-rehash.json")
    record = dict(
        status="reserved_no_retry",
        profile=profile,
        family=family,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    with pointer.open("x") as f:
        json.dump(record, f)
    volume = modal.Volume.from_name("sd-" + family + "-model-cache-v1")
    app = modal.App("sd-" + family + "-asset-independent-rehash")
    image = modal.Image.debian_slim(python_version="3.12")
    worker = app.function(
        image=image,
        cpu=(4, 4),
        memory=(4096, 4096),
        timeout=900,
        retries=0,
        max_containers=1,
        scaledown_window=2,
        serialized=True,
        volumes={"/models": volume.read_only()},
    )(rehash)
    with app.run(detach=True):
        call = worker.spawn(audit["receipt"])
        record.update(status="submitted", call_id=call.object_id, app_id=app.app_id)
        pointer.write_text(json.dumps(record, indent=2))
        print(json.dumps(record), flush=True)

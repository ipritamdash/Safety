"""Version-locked adjustment of SGLang's debug tensor-dump hook for hybrid DFlash serving.

The pinned hook registers on every loaded model and asserts a top-level ``model``
module. Under DFLASH the draft model (``DFlash2DraftModel``) holds ``layers``
directly, which would fail that assertion, and both models share one process
directory, so their pass files would overwrite each other. Under DFLASH the target's
top-level output tuple also carries an ``AuxHiddenStateList`` without ``.cpu()``,
which crashed the pinned hook (run 20261003-153421-31bd00df). This patch makes the
hook skip models without the top-level module, write each model's passes under a
subdirectory named after the model class, and keep only tensors from tuple outputs.
It changes no inference arithmetic.
"""

from __future__ import annotations

import difflib
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

MODULE = "sglang.srt.debug_utils.tensor_dump_forward_hook"
RELATIVE = "srt/debug_utils/tensor_dump_forward_hook.py"
ORIGINAL_BLOB = "cd841b518597c6a33d1239213b6c5d817a51c33e"
OLD_CONSTRUCT = (
    "    tensor_dumper = TensorDumper(dump_dir, dump_layers, tp_size, tp_rank, pp_rank)\n"
)
OLD_ENV = (
    '    top_level_module_name = os.getenv("TENSOR_DUMP_TOP_LEVEL_MODULE_NAME", "model")\n'
    '    layers_module_name = os.getenv("TENSOR_DUMP_LAYERS_MODULE_NAME", "layers")\n'
)
OLD_TUPLE = "            tensors = [t.cpu() for t in tensor_item if t is not None]\n"
NEW_TUPLE = (
    "            tensors = [t.cpu() for t in tensor_item if isinstance(t, torch.Tensor)]\n"
)
NEW_ENV = OLD_ENV + (
    "    if top_level_module_name not in model._modules:\n"
    "        logger.warning(\n"
    '            "tensor dump skipped for %s: no top-level module named %s",\n'
    "            type(model).__name__,\n"
    "            top_level_module_name,\n"
    "        )\n"
    "        return None\n"
    "    tensor_dumper = TensorDumper(\n"
    "        os.path.join(dump_dir, type(model).__name__),\n"
    "        dump_layers,\n"
    "        tp_size,\n"
    "        tp_rank,\n"
    "        pp_rank,\n"
    "    )\n"
)


def git_blob(data: bytes) -> str:
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()


def rewrite_hook(data: bytes) -> bytes:
    text = data.decode("utf-8")
    if (
        text.count(OLD_CONSTRUCT) != 1
        or text.count(OLD_ENV) != 1
        or text.count(OLD_TUPLE) != 1
        or NEW_ENV in text
    ):
        raise ValueError("expected exactly one unmodified dump-hook registration")
    patched = (
        text.replace(OLD_CONSTRUCT, "", 1)
        .replace(OLD_ENV, NEW_ENV, 1)
        .replace(OLD_TUPLE, NEW_TUPLE, 1)
    )
    compile(patched, "tensor-dump-hook-candidate.py", "exec")
    return patched.encode("utf-8")


def apply_dump_patch(evidence: Path, *, package_root: Path | None = None) -> dict[str, Any]:
    if MODULE in sys.modules:
        raise ValueError("patch must precede importing the dump hook module")
    if package_root is None:
        spec = importlib.util.find_spec("sglang")
        if spec is None or spec.origin is None:
            raise ValueError("cannot locate installed SGLang")
        package_root = Path(spec.origin).parent
    path = package_root / RELATIVE
    original = path.read_bytes()
    if git_blob(original) != ORIGINAL_BLOB:
        raise ValueError("refusing to patch a different or already modified dump hook")
    patched = rewrite_hook(original)
    evidence.mkdir(parents=True, exist_ok=False)
    (evidence / "original.py").write_bytes(original)
    (evidence / "candidate.py").write_bytes(patched)
    (evidence / "change.diff").write_text("".join(difflib.unified_diff(
        original.decode().splitlines(keepends=True), patched.decode().splitlines(keepends=True),
        fromfile="stock/" + RELATIVE, tofile="candidate/" + RELATIVE,
    )))
    record = {
        "name": "tensor-dump-hook-per-model", "module": MODULE,
        "original_blob": git_blob(original), "patched_blob": git_blob(patched),
        "original_sha256": hashlib.sha256(original).hexdigest(),
        "patched_sha256": hashlib.sha256(patched).hexdigest(),
        "inference_arithmetic_changed": False,
    }
    (evidence / "patch.json").write_text(json.dumps(record, indent=2) + "\n")
    if MODULE in sys.modules:
        raise ValueError("the target module was imported while locating the engine source")
    path.write_bytes(patched)
    if path.read_bytes() != patched:
        raise ValueError("patched file verification failed")
    importlib.invalidate_caches()
    return record

"""Secondary-evidence notes and deadline errors behave the same before and after 3.11.

Python 3.10 has neither BaseException.add_note nor a builtin-identical
asyncio.TimeoutError. Notes tests force the pre-3.11 branch on every interpreter
by giving the primary error no usable add_note.
"""

import asyncio
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    path = ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"{name}_compat_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_evidence_deadline_is_the_builtin_timeout_error():
    module = load("modal_run_evidence")

    async def never_finishes():
        await asyncio.sleep(10)

    with pytest.raises(TimeoutError) as raised:
        module.run_with_deadline(never_finishes(), 0.01)
    assert type(raised.value) is TimeoutError

    async def done():
        return "complete"

    assert module.run_with_deadline(done(), 1.0) == "complete"

    async def other_error():
        raise ValueError("not a deadline")

    with pytest.raises(ValueError, match="not a deadline"):
        module.run_with_deadline(other_error(), 1.0)

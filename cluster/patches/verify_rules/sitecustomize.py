"""Run ASD / SSD (or the greedy control) as SGLang 0.5.21's speculative verify rule.

Does nothing unless ``SPECDEC_VERIFY_RULE`` is set (see ``vr_core.py`` for the rules). Each
``vr_<drafter>.py`` here holds one drafter family's hook and lists the SGLang modules it changes
in ``HOOKS = {module name: patch function}``; this file patches each module as it is imported.
Every patch function checks the SGLang version and the code it replaces, and raises otherwise.
"""

import importlib
import importlib.abc
import importlib.machinery
import os
import sys
from pathlib import Path

HOOK_FILES = ("vr_dspark", "vr_eagle", "vr_dflash")


class _Loader(importlib.abc.Loader):
    def __init__(self, inner, patch):
        self.inner, self.patch = inner, patch

    def create_module(self, spec):
        return self.inner.create_module(spec)

    def exec_module(self, module):
        self.inner.exec_module(module)
        self.patch(module)
        print(f"[verify-rules] patched {module.__name__}", file=sys.stderr, flush=True)


class _Finder(importlib.abc.MetaPathFinder):
    def __init__(self, hooks):
        self.hooks = hooks

    def find_spec(self, name, path, target=None):
        patch = self.hooks.get(name)
        if patch is None:
            return None
        spec = importlib.machinery.PathFinder.find_spec(name, path)
        if spec is not None:
            spec.loader = _Loader(spec.loader, patch)
        return spec


def _install():
    here = Path(__file__).resolve().parent
    hooks = {}
    for name in HOOK_FILES:
        if (here / f"{name}.py").exists():
            hooks.update(importlib.import_module(name).HOOKS)
    sys.meta_path.insert(0, _Finder(hooks))


if os.environ.get("SPECDEC_VERIFY_RULE"):
    _install()

"""Arm C step 2: SpecForge's own SGLang hidden-state capture on preformatted chat text.

Runs ``scripts/prepare_hidden_states.py`` from the SpecForge source tree (16a08c4) unchanged, with
one runtime patch. Its dataset reader, ``specforge.utils.safe_conversations_generator``, keeps only
a ``conversations`` field, so ``--is-preformatted`` rows (a ``text`` field) arrive empty. The patch
yields ``{"text": ...}`` instead. The script imports the name from ``specforge.utils`` at module
load, so patching the module attribute before ``runpy`` is enough; the installed package is not
edited.

Preformatted text also keeps SpecForge's ``qwen3-instruct`` template from injecting "You are a
helpful assistant." into the plain captures (PILOT §6, template trap).

Usage (compute node, specforge environment; arguments go to prepare_hidden_states.py):
  torchrun --standalone --nproc_per_node 1 cluster/armc/capture.py --specforge <tree> -- <args>
"""

from __future__ import annotations

import importlib
import json
import runpy
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Protocol, cast

# What SpecForge's reader is handed: prepare_hidden_states.py passes the data path straight
# through, as a str from the command line or as a Path when it joins one itself.
DataPath = str | Path


def text_generator(file_path: DataPath) -> Iterator[dict[str, str]]:
    with open(file_path, encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield {"text": json.loads(line)["text"]}


class SpecForgeUtils(Protocol):
    """The one name this script patches in ``specforge.utils``.

    SpecForge is installed only in the capture environment (the ``specforge`` extra), so the
    module is resolved dynamically and its interface is stated here.
    """

    safe_conversations_generator: Callable[[DataPath], Iterator[dict[str, str]]]


def main() -> None:
    argv = sys.argv[1:]
    if len(argv) < 3 or argv[0] != "--specforge" or argv[2] != "--":
        raise SystemExit(
            "usage: capture.py --specforge <SpecForge tree> -- <prepare_hidden_states args>"
        )
    script = Path(argv[1]) / "scripts" / "prepare_hidden_states.py"
    # cast: import_module returns ModuleType; specforge.utils does define
    # safe_conversations_generator, which is the attribute the script reads at module load.
    specforge_utils = cast(SpecForgeUtils, importlib.import_module("specforge.utils"))
    specforge_utils.safe_conversations_generator = text_generator
    sys.argv = [str(script)] + argv[3:]
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()

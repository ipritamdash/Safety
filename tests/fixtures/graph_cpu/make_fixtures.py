"""Regenerate the SYNTHETIC CPU FIXTURE files in this directory (not model evidence).

Run from the repository root:
    .venv/bin/python tests/fixtures/graph_cpu/make_fixtures.py

The content is ``cpu_bundle`` from ``tests/test_original_graph_probe.py``: the twelve
authored ``exact_task_prompts(seed=0, per_task=2, split="test")`` rows with placeholder
``rendered_text`` and ``input_ids`` (no tokenizer was run), and six placeholder terminal
cases. Nothing here was produced by a model, GPU or tokenizer.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TESTS = HERE.parents[1]
NOTE = (
    "SYNTHETIC CPU FIXTURE for graph-probe control-flow tests; placeholder token ids, "
    "not tokenizer output and not model/GPU evidence. See tests/fixtures/graph_cpu/README.md."
)


def main() -> None:
    sys.path.insert(0, str(TESTS))
    from test_original_graph_probe import cpu_bundle, runtime

    bundle = cpu_bundle(runtime())
    for name, key in (
        ("task_inputs.json", "task_inputs_utf8"),
        ("terminal_source.json", "terminal_source_utf8"),
    ):
        document = dict(json.loads(bundle[key]), _note=NOTE)
        text = json.dumps(document, sort_keys=True, ensure_ascii=False) + "\n"
        (HERE / name).write_text(text)


if __name__ == "__main__":
    main()

"""Bounded inherited evidence writes and pipe drains for the owned native model lifecycle."""

from __future__ import annotations

import os
import signal
import threading
import time
from contextlib import suppress
from pathlib import Path
from typing import Any

from native_evidence_budget import drain

KEYS = ("SPECDEC_EVIDENCE_ROOT", "SPECDEC_EVIDENCE_LIMIT")


def bootstrap(statements: str) -> str:
    """Make mandatory startup hooks fatal; Python otherwise ignores sitecustomize errors."""
    return (
        "import os, traceback\ntry:\n"
        + "".join("    " + line + "\n" for line in statements.splitlines())
        + "except BaseException:\n"
        "    try:\n        traceback.print_exc()\n"
        "    finally:\n        os._exit(78)\n"
    )


def inherit(environment: dict[str, str]) -> dict[str, str]:
    for key in KEYS:
        if key in os.environ:
            environment[key] = os.environ[key]
    return environment


def command(argv: list[str]) -> list[str]:
    if KEYS[0] not in os.environ:
        return argv
    if len(argv) < 3 or "-m" not in argv:
        raise ValueError("budgeted native entry must be an explicit Python module")
    index = argv.index("-m")
    if argv[index + 1] != "sglang.launch_server":
        raise ValueError("only the pinned native serving module is budget-wrapped")
    return (
        argv[:index]
        + [
            "-c",
            "import native_evidence_budget as b; b.install_from_environment(); "
            "import runpy; runpy.run_module('sglang.launch_server', run_name='__main__')",
        ]
        + argv[index + 2 :]
    )


class Log:
    """Stop only the owned process group after a charged log-write failure."""

    def __init__(
        self, process: Any, destination: Path, deadline: float, *, pipe: Any = None
    ) -> None:
        self.process, self.deadline = process, deadline
        self.errors: list[BaseException] = []
        selected = process.stdout if pipe is None else pipe
        if selected is None:
            raise ValueError("owned subprocess PIPE required for bounded log drain")
        self.thread = threading.Thread(
            target=drain,
            args=(selected, destination, self.errors, self.stop),
            daemon=True,
        )
        self.thread.start()

    def stop(self) -> None:
        # All callers launch with start_new_session=True. An exited leader does
        # not mean its owned descendants have exited or closed inherited pipes.
        with suppress(ProcessLookupError):
            os.killpg(self.process.pid, signal.SIGKILL)

    def check(self) -> None:
        if self.errors:
            notes = self.errors[0].__dict__.setdefault("__notes__", [])
            for error in self.errors[1:]:
                detail = "secondary log drain failure: " + repr(error)
                if detail not in notes:
                    notes.append(detail)
            raise self.errors[0]

    def close(self) -> None:
        self.thread.join(timeout=max(0.0, self.deadline - time.monotonic()))
        if self.thread.is_alive():
            error = TimeoutError("owned log drain did not reach EOF before shared cleanup deadline")
            try:
                self.stop()
            except BaseException as secondary:
                error.__dict__.setdefault("__notes__", []).append(
                    "owned log stop failure: " + repr(secondary)
                )
            raise error
        self.check()

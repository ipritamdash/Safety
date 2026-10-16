#!/usr/bin/env python3
"""PreToolUse guard for the Safety repo. CLAUDE.md rules are advisory; these are enforced.

deny  -> plain `modal run` without --detach (client exit kills the app; lost 4 arms 2026-08-05)
ask   -> anything that spends GPU money or is irreversible (launches, deploys, jl create/resume,
         volume deletes), reads of credential files, and edits to eval/scoring/metric code.
Never prints secret values. Any parse failure falls through to normal permissions.
"""

import json
import re
import sys

SECRET_PATHS = re.compile(
    r"(\.modal\.toml|huggingface/token|\.jarvis_api_key|\.wandb_api_key|\.netrc"
    r"|(^|/)\.env(\.(?!example)[\w.-]+)?$|(^|[\s/])\.env(\s|$))"
)
EVAL_FILE = re.compile(r"(^|/)[^/]*(eval|grader|judge|scor|metric|normaliz)[^/]*$", re.I)


def decide(kind, reason):
    print(
        json.dumps(
            {
                "hookSpecificOutput": {
                    "hookEventName": "PreToolUse",
                    "permissionDecision": kind,
                    "permissionDecisionReason": reason,
                }
            }
        )
    )
    sys.exit(0)


def check_bash(cmd):
    for part in re.split(r"&&|\|\||;|\n|\|", cmd):
        p = part.strip()
        if re.search(r"\bmodal\s+run\b", p) and "--detach" not in p:
            decide(
                "deny",
                "Plain `modal run` dies when the client exits (lost 4 arms on 2026-08-05). "
                "Always pass --detach.",
            )
        if re.search(r"\bmodal\s+(run\s+.*--detach|deploy)\b", p):
            decide(
                "ask",
                "GPU spend: owner approval required (CLAUDE.md §4). Confirm profile, GPU, "
                "expected duration and cost before approving.",
            )
        if re.search(r"\bmodal\s+volume\s+(rm|delete)\b", p) or re.search(
            r"\bmodal\s+volume\s+put\b.*--force", p
        ):
            decide("ask", "Irreversible volume change on Modal. Approve only if intended.")
        if re.search(r"\bjl\s+(create|resume|destroy|delete)\b", p):
            decide(
                "ask", "JarvisLabs spend or destructive instance action. Approve only if intended."
            )
    if SECRET_PATHS.search(cmd):
        decide("ask", "Command touches a credential file. Values must never be printed or logged.")


def main():
    try:
        data = json.load(sys.stdin)
    except Exception:
        sys.exit(0)
    tool, inp = data.get("tool_name", ""), data.get("tool_input", {}) or {}
    if tool == "Bash":
        check_bash(inp.get("command", ""))
    elif tool == "Read":
        if SECRET_PATHS.search(inp.get("file_path", "")):
            decide("ask", "Reading a credential file. Values must never be printed or logged.")
    elif tool in ("Edit", "Write", "NotebookEdit"):
        path = inp.get("file_path", "") or inp.get("notebook_path", "")
        if EVAL_FILE.search(path) and "/.claude/" not in path:
            decide(
                "ask",
                "Edit to eval/scoring/metric code. Eval code is ground truth (CLAUDE.md §1): "
                "approve only a declared eval fix going in its own commit.",
            )
    sys.exit(0)


if __name__ == "__main__":
    main()

"""canary.py — near-free compute liveness probe (fractions of a cent per run).

A `modal volume ls` succeeds even on a spend-capped workspace, so storage ops cannot
distinguish live from capped. Launching an actual (tiny, CPU) function can: capped
workspaces refuse at submission with the spend-limit error. Used for account-fleet audits.
"""
import modal

app = modal.App("qwen-sdar-canary")


@app.function(timeout=60, memory=256)
def ping():
    return "ok"


@app.local_entrypoint()
def main():
    print("CANARY:", ping.remote())

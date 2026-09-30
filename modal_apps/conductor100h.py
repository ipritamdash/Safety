"""conductor100h.py — autonomous 100h training chain on Modal A10G.

A deployed cron (every 20 min) that state-machines the proven pipeline on the FULL
train-clean-100 (subset_n=0 = all 28,239 train clips), single variable vs the 30h run = data scale:
  grounding (g100h) -> SFT-stair (sft100h_stair) -> LoRA-stair (lora100h_stair).

Chains on END-OF-RUN result JSONs (best.pt exists mid-run, so it is NOT a done-signal).
Uses .spawn() (proven funcs, retries=3 + per-epoch checkpoint resume) so each stage
self-heals across the 24h function timeout. W&B logs automatically via the Modal secret.

Deploy:  modal deploy modal_apps/conductor100h.py
Kick:    modal run modal_apps/conductor100h.py::kick   (fires the first tick now)
"""
import modal

app = modal.App("qwen-sdar-conductor100h")
vol = modal.Volume.from_name("qwen-sdar-data")
img = modal.Image.debian_slim()

# 100h args = the 30h recipe, subset_n=0 -> all 28,239 train clips, fresh tags. Single variable: data scale.
# WARNING: never add kill_epoch to G_ARGS/SFT_ARGS. The training kill-gate abort path writes the same
# ctc_result_{tag}.json that this conductor reads as a completion signal -> a killed run would falsely
# advance the chain. kill_epoch defaults to 0 (inert); keep it that way.
G_ARGS = dict(data_path="100h", tag="g100h", epochs=60, subset_n=0, lr_adapter=1e-3,
              batch_clips=16, eval_every=2, ce_weight=0.0, schedule="cosine", patience=0,
              adapter_kind="conv", adapter_stride=2, stop_metric="manifold", dev_n=128)
SFT_ARGS = dict(data_path="100h", tag="sft100h_stair", epochs=40, subset_n=0, lr_adapter=1e-3,
                batch_clips=8, eval_every=1, ce_weight=1.0, schedule="const", patience=4,
                adapter_kind="conv", adapter_stride=2, train_mask="suffix", eval_mask="blockwise",
                init_from="/data/ctc_g100h_best.pt", dev_n=128, attn_mode="stair")
LORA_ARGS = dict(tag="lora100h_stair", epochs=25, patience=4, subset_n=0,
                 adapter_ckpt="/data/ctc_sft100h_stair_best.pt", dev_n=128)
# epochs=25 (not the stale entrypoint 19): the actual 30h LoRA best checkpoint was epoch 24
# (model-card metadata) and LoRA is "best-on-final". 25+patience4 lets it match the 30h baseline
# without under-training; patience stops it early if it converges sooner.


RESPAWN_CAP = 8   # max (re)spawns per stage across 24h-timeout resumes before declaring FAILED

def _step():
    """One cron tick. For each stage in order: skip if its result JSON exists; otherwise
    decide from the LIVE call state (not just a marker) whether to wait, resume, or fail —
    so a dead stage never deadlocks the chain, and a cron-crash mid-tick can't double-spawn."""
    import os, json, time
    vol.reload()
    files = set(os.listdir("/data"))
    def has(f): return f in files
    def rd(m):
        try:
            with open(f"/data/{m}") as fp: return json.load(fp)
        except Exception:
            return {}
    def wr(m, d):
        with open(f"/data/{m}", "w") as fp: json.dump(d, fp)
        vol.commit()
    ground = modal.Function.from_name("qwen-sdar-ctc", "ground")
    lora = modal.Function.from_name("qwen-sdar-stairab", "stair_train_eval")
    STAGES = [("g100h",          "ctc_result_g100h.json",          ground, G_ARGS),
              ("sft100h_stair",  "ctc_result_sft100h_stair.json",  ground, SFT_ARGS),
              ("lora100h_stair", "lora100h_stair_b4_result.json",  lora,   LORA_ARGS)]
    for tag, result, fn, args in STAGES:
        if has(result):
            continue                                  # stage finished, advance
        if has(f"{tag}.FAILED"):
            print(f"CONDUCT: {tag} is FAILED — chain halted (manual attention)", flush=True); return "failed"
        m = rd(f"{tag}.spawned")
        # classify the last spawned call for this stage
        state = "none"
        if m.get("oid"):
            try:
                fc = modal.FunctionCall.from_id(m["oid"])
                try:
                    fc.get(timeout=0); state = "succeeded"      # returned normally
                except TimeoutError:   state = "running"
                except Exception:      state = "failed"          # raised -> errored/exhausted
            except Exception:
                state = "unknown"
        if state == "running":
            print(f"CONDUCT: {tag} running ({m['oid']})", flush=True); return "waiting"
        if state == "succeeded" and not has(result):
            # just finished; its result-commit may not be visible yet. Wait a tick, do NOT respawn.
            print(f"CONDUCT: {tag} call done, awaiting result file", flush=True); return "waiting"
        # state in (none/failed/unknown): (re)spawn to start or resume-from-checkpoint
        n = m.get("respawns", -1) + 1
        if n > RESPAWN_CAP:
            wr(f"{tag}.FAILED", {"reason": "respawn cap", "n": n})
            print(f"CONDUCT: {tag} exceeded respawn cap -> FAILED", flush=True); return "failed"
        wr(f"{tag}.spawned", {"oid": None, "respawns": n, "ts": time.time()})  # reserve BEFORE spawn (anti double-spawn)
        call = fn.spawn(**args)
        wr(f"{tag}.spawned", {"oid": call.object_id, "respawns": n, "ts": time.time()})
        print(f"CONDUCT: (re)spawned {tag} attempt {n} ({call.object_id})", flush=True); return f"spawned-{tag}"
    print("CONDUCT: ALL_DONE — 100h chain complete", flush=True); return "done"


@app.function(image=img, schedule=modal.Period(minutes=20), volumes={"/data": vol}, timeout=600)
def conduct():
    return _step()


@app.local_entrypoint()
def kick():
    print("kick ->", conduct.remote())

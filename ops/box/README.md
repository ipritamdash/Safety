# On-box operational scripts

Scripts that run ON a Jarvis box, not on the laptop. Two facts drive their design:

1. **A Jarvis resume issues a NEW machine_id and RESETS the conda env.**
   A resume came back with `transformers 5.7.0` and no `peft`/`jiwer`, and a
   hardcoded machine_id would pause an already-paused instance while THIS box
   kept billing. So: `selfpause.py` resolves its own machine_id by matching the
   host's private/public IP against `/users/fetch` — and only against instances
   whose status is Running/Resumed, because Jarvis reuses public IPs and a
   retired paused instance can carry this box's current IP — and every runner
   provisions its own pinned deps before doing anything.

2. **Never spend GPU time on an unproven environment.**
   Every runner PREFLIGHTS with a real model load and pauses instead of
   decoding if it fails. Three decodes once died in 16 seconds against a reset
   env; the preflight makes that free instead of expensive.

## Rules learned the hard way

- Run preflight scripts as HEREDOCS, not as `python3 /home/foo.py` — the latter
  puts `/home` on `sys.path` instead of the code dir and `qwen_sdar` vanishes.
- A cell is "already done" only if its pair file has ALL 2,703 clips (+1 header).
  Testing mere existence silently scores a half-finished decode as complete.
- Verify a file transfer by DESTINATION BYTE COUNT, never by a "ready" marker.
- Launch under `tmux`/`setsid`; a laptop-tethered job dies with the laptop.

## Jarvis API (undocumented; from /openapi.json)

    GET  /users/fetch                -> all instances (status, ip, cost)
    GET  /users/fetch/{machine_id}   -> one instance
    GET  /users/balance              -> {"balance", "grants"}
    GET  /misc/status?machine_id=    -> {"status"}
    POST /misc/pause?machine_id=     -> pause
    POST /templates/pytorch/resume   -> {"machine_id": NEW_ID}   (id CHANGES)
    GET  /misc/server_meta           -> pricing (A100 40GB = 84.24 cr/hr)
